"""Stdlib-only download, SHA-256, safe archive extraction, ELF64, and stamp helpers.

Consolidates security-critical and caching primitives used by `fetch.py` and
`images.py` (modeled on `rix/scripts/lib/fetch_utils.py`):
  - Portable `curl` downloads with atomic `.part` replacement and cleanup
  - Streaming SHA-256 verification and Alpine `latest-releases.yaml` parsing
  - Pure-Python concatenated gzip stream decompression + path-traversal-safe
    tar extraction (rejecting `..`, absolute paths, symlink parents, and
    escaping symlink targets; filtering APK control metadata automatically)
  - Pure-Python ELF64 little-endian header inspection & `e_machine` validation
  - Deterministic content-hash `.stamp` computation for incremental rebuilds
"""

from __future__ import annotations

import hashlib
import io
import os
import posixpath
import stat
import struct
import subprocess
import tarfile
import zlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

__all__ = (
    "ElfInfo",
    "FetchError",
    "compute_inputs_digest",
    "extract_apk_multistream",
    "extract_apkindex_from_tar_gz",
    "fetch_url",
    "inspect_elf64",
    "is_apk_control_member",
    "iter_gzip_streams",
    "parse_minirootfs_release",
    "read_stamp_fields",
    "resolve_in_sysroot",
    "safe_extract_tar",
    "sha256_file",
    "stamp_matches",
    "validate_symlink_target",
    "verify_elf64",
    "write_stamp_fields",
)

PT_INTERP = 3


class FetchError(RuntimeError):
    """Raised when downloading, extracting, or verifying guest Linux artifacts fails."""


@dataclass(frozen=True)
class ElfInfo:
    """Parsed ELF64 little-endian header metadata."""

    e_type: int
    e_machine: int
    pt_interp: str | None
    is_static: bool
    size: int = 0


# ---------------------------------------------------------------------------
# Portable Atomic Downloads & SHA-256 Verification
# ---------------------------------------------------------------------------


def fetch_url(url: str, dest: Path | str, *, retries: int = 5) -> Path:
    """Download `url` atomically into `dest` using portable `curl` flags.

    Omits `--retry-all-errors` (curl >= 7.71 only) so older Linux distros work
    out of the box, removes partial downloads on failure, and surfaces mirror
    override hints.
    """
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    cmd = [
        "curl",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        str(retries),
        "--retry-delay",
        "2",
        "--connect-timeout",
        "15",
        url,
        "-o",
        str(part_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        part_path.unlink(missing_ok=True)
        raise FetchError(
            f"Failed to execute curl for {url}: {exc}. Ensure `curl` is installed."
        ) from exc

    if proc.returncode != 0:
        part_path.unlink(missing_ok=True)
        detail = (proc.stderr or proc.stdout or "").strip()
        raise FetchError(
            f"Download failed (curl exit {proc.returncode}) for {url}: {detail}\n"
            "Hint: check network connectivity, or override mirrors via "
            "ALPINE_MIRROR / DEBIAN_MIRROR."
        )

    os.replace(part_path, dest_path)
    return dest_path


def sha256_file(path: Path | str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_minirootfs_release(
    yaml_text: str, *, require_sha256: bool = True
) -> tuple[str, str]:
    """Extract `(filename, sha256)` for `alpine-minirootfs` from `latest-releases.yaml`."""
    # Handle both `- flavor: ...` (inline item) and `-\n  flavor: ...` blocks.
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in yaml_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "-" or stripped.startswith("- "):
            if current:
                blocks.append(current)
            rest = stripped[1:].strip()
            current = [rest] if rest else []
        else:
            current.append(stripped)
    if current:
        blocks.append(current)

    for lines in blocks:
        kv: dict[str, str] = {}
        for line in lines:
            if ":" in line:
                key, val = line.split(":", 1)
                kv[key.strip()] = val.strip().strip('"').strip("'")

        filename = kv.get("file", "")
        is_minirootfs = (
            kv.get("flavor") == "alpine-minirootfs"
            or ("alpine-minirootfs-" in filename and filename.endswith(".tar.gz"))
        )
        if is_minirootfs and filename.endswith(".tar.gz"):
            digest = kv.get("sha256", "").lower()
            if require_sha256 and (
                len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise FetchError(
                    f"Missing or invalid sha256 for {filename!r} in latest-releases.yaml"
                )
            return filename, digest

    raise FetchError("alpine-minirootfs tarball not found in latest-releases.yaml")


# ---------------------------------------------------------------------------
# Safe Tar & Multi-Stream Gzip Alpine APK Extraction
# ---------------------------------------------------------------------------


def is_apk_control_member(rel_path: str) -> bool:
    """Return `True` for top-level Alpine APK signature/control metadata entries."""
    top = rel_path.split("/", 1)[0]
    return top in (".PKGINFO", ".trigger") or top.startswith(
        (".SIGN.", ".post-", ".pre-")
    )


def _normalize_tar_member_name(name: str, *, strip_components: int = 0) -> str | None:
    """Validate and normalize a tar member path, rejecting absolutes and `..` traversal."""
    if "\x00" in name:
        raise FetchError(f"Unsafe tar member path containing NUL: {name!r}")
    if name.startswith("/"):
        raise FetchError(f"Absolute tar member path rejected: {name!r}")

    rel = name
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.rstrip("/")
    if not rel or rel == ".":
        return None

    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise FetchError(f"Unsafe tar member path: {name!r}")

    if strip_components > 0:
        if len(parts) <= strip_components:
            return None
        parts = parts[strip_components:]

    return "/".join(parts)


def _assert_within_stage(stage_real: str, path: str) -> None:
    """Ensure `path` resolves strictly inside `stage_real`."""
    real = os.path.realpath(path)
    if real != stage_real and not real.startswith(stage_real + os.sep):
        raise FetchError(f"Tar entry escapes staging dir: {path} -> {real}")


def _ensure_safe_parent(stage_real: str, rel: str) -> str:
    """Create parent directories for `rel` inside `stage_real`, refusing symlink parents."""
    cur = stage_real
    for part in rel.split("/")[:-1]:
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            raise FetchError(f"Refused to traverse symlink parent: {cur}")
        if os.path.exists(cur):
            _assert_within_stage(stage_real, cur)
        else:
            os.mkdir(cur)
            _assert_within_stage(stage_real, cur)
    return cur


def validate_symlink_target(
    rel: str,
    linkname: str,
    *,
    allow_absolute: bool = True,
) -> None:
    """Validate that symlink `rel -> linkname` cannot escape the guest rootfs."""
    if not linkname or "\x00" in linkname:
        raise FetchError(f"Invalid empty/NUL symlink target for {rel!r}")

    if linkname.startswith("/"):
        if not allow_absolute:
            raise FetchError(
                f"Disallowed absolute symlink target: {rel} -> {linkname}"
            )
        depth = 0
        for part in linkname.split("/"):
            if part in ("", "."):
                continue
            depth = depth - 1 if part == ".." else depth + 1
            if depth < 0:
                raise FetchError(
                    f"Absolute symlink escapes rootfs: {rel} -> {linkname}"
                )
        return

    norm = posixpath.normpath(posixpath.join(posixpath.dirname(rel), linkname))
    if norm == ".." or norm.startswith("../"):
        raise FetchError(f"Relative symlink escapes rootfs: {rel} -> {linkname}")


def safe_extract_tar(
    tar_file_or_stream: Path | str | IO[bytes],
    stage_dir: Path | str,
    *,
    allow_dev_nodes: bool = False,
    allow_abs_symlinks: bool = True,
    strip_components: int = 0,
    member_filter: Callable[[str, tarfile.TarInfo], str | None] | None = None,
) -> None:
    """Safely extract a tar archive or byte stream into `stage_dir`.

    Enforces path-traversal rejection, symlink parent checks, chroot-safe
    symlink target validation, device-node filtering, and deferred hardlinks.
    """
    stage_path = Path(stage_dir)
    stage_path.mkdir(parents=True, exist_ok=True)
    stage_real = os.path.realpath(str(stage_path))

    if isinstance(tar_file_or_stream, (str, Path)):
        opener = tarfile.open(str(tar_file_or_stream), "r:*")
    else:
        opener = tarfile.open(fileobj=tar_file_or_stream, mode="r:*")

    deferred_hardlinks: list[tuple[str, str]] = []

    try:
        with opener as tf:
            for member in tf.getmembers():
                rel = _normalize_tar_member_name(
                    member.name, strip_components=strip_components
                )
                if rel is None:
                    continue

                if not allow_dev_nodes and (
                    member.isdev()
                    or member.ischr()
                    or member.isblk()
                    or member.isfifo()
                    or (rel.startswith("dev/") and not member.isdir())
                ):
                    continue

                if member_filter is not None:
                    mapped = member_filter(rel, member)
                    if mapped is None:
                        continue
                    mapped_norm = _normalize_tar_member_name(mapped)
                    if mapped_norm is None:
                        continue
                    rel = mapped_norm

                _ensure_safe_parent(stage_real, rel)
                dest = os.path.join(stage_real, rel)

                if member.isdir():
                    if os.path.islink(dest):
                        raise FetchError(f"Symlink collides with directory: {rel}")
                    os.makedirs(dest, exist_ok=True)
                    _assert_within_stage(stage_real, dest)
                elif member.issym():
                    validate_symlink_target(
                        rel, member.linkname, allow_absolute=allow_abs_symlinks
                    )
                    if os.path.lexists(dest):
                        os.unlink(dest)
                    os.symlink(member.linkname, dest)
                elif member.islnk():
                    target_rel = _normalize_tar_member_name(
                        member.linkname, strip_components=strip_components
                    )
                    if target_rel is None:
                        raise FetchError(
                            f"Invalid hardlink target {member.linkname!r} for {rel}"
                        )
                    if member_filter is not None:
                        mapped_target = member_filter(target_rel, member)
                        if mapped_target is None:
                            continue
                        mapped_target_norm = _normalize_tar_member_name(mapped_target)
                        if mapped_target_norm is None:
                            raise FetchError(
                                f"Invalid mapped hardlink target {member.linkname!r} for {rel}"
                            )
                        target_rel = mapped_target_norm
                    deferred_hardlinks.append((rel, target_rel))
                elif member.isfile():
                    if os.path.lexists(dest):
                        os.unlink(dest)
                    src_fh = tf.extractfile(member)
                    if src_fh is None:
                        raise FetchError(
                            f"Failed to read regular tar member: {member.name!r}"
                        )
                    with open(dest, "wb") as out:
                        while True:
                            chunk = src_fh.read(65536)
                            if not chunk:
                                break
                            out.write(chunk)
                    os.chmod(dest, member.mode & 0o777)
    except tarfile.TarError as exc:
        raise FetchError(f"Corrupt tar archive: {exc}") from exc

    for link_rel, target_rel in deferred_hardlinks:
        _ensure_safe_parent(stage_real, link_rel)
        dst = os.path.join(stage_real, link_rel)
        src = os.path.join(stage_real, target_rel)
        _assert_within_stage(stage_real, os.path.dirname(dst))
        _assert_within_stage(stage_real, src)
        if os.path.islink(src) or not os.path.isfile(src):
            raise FetchError(
                f"Hardlink target missing: {target_rel!r} for {link_rel!r}"
            )
        if os.path.lexists(dst):
            os.unlink(dst)
        os.link(src, dst)


def iter_gzip_streams(archive_path: Path | str) -> list[bytes]:
    """Decompress every concatenated gzip member in `archive_path`."""
    path = Path(archive_path)
    buf = path.read_bytes()
    if not buf:
        raise FetchError(f"Empty gzip archive: {path}")

    streams: list[bytes] = []
    while buf:
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            raw = decomp.decompress(buf) + decomp.flush()
        except zlib.error as exc:
            raise FetchError(f"Corrupt gzip stream in {path}: {exc}") from exc
        if not decomp.eof:
            raise FetchError(f"Truncated gzip stream in {path}")
        buf = decomp.unused_data
        if raw and any(raw):
            streams.append(raw)
    return streams


def extract_apk_multistream(
    apk_path: Path | str,
    stage_dir: Path | str,
    *,
    allow_dev_nodes: bool = False,
    allow_abs_symlinks: bool = True,
    member_filter: Callable[[str, tarfile.TarInfo], str | None] | None = None,
) -> None:
    """Safely extract a multi-stream gzip Alpine `.apk` archive into `stage_dir`.

    Automatically skips Alpine APK signature/control metadata (`.PKGINFO`,
    `.SIGN.*`, `.trigger`, `.pre-*`, `.post-*`) and fails loudly on corrupt
    streams or path traversal attempts.
    """

    def _apk_filter(rel: str, member: tarfile.TarInfo) -> str | None:
        if is_apk_control_member(rel):
            return None
        if member_filter is not None:
            return member_filter(rel, member)
        return rel

    for raw in iter_gzip_streams(apk_path):
        safe_extract_tar(
            io.BytesIO(raw),
            stage_dir,
            allow_dev_nodes=allow_dev_nodes,
            allow_abs_symlinks=allow_abs_symlinks,
            member_filter=_apk_filter,
        )


def extract_apkindex_from_tar_gz(index_tar_gz: Path | str) -> str:
    """Extract the `APKINDEX` text payload from a single- or multi-stream `APKINDEX.tar.gz`."""
    path = Path(index_tar_gz)
    for raw in iter_gzip_streams(path):
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                for member in tf.getmembers():
                    norm = member.name.lstrip("./")
                    if norm == "APKINDEX" and member.isfile():
                        fh = tf.extractfile(member)
                        if fh is not None:
                            return fh.read().decode("utf-8", errors="replace")
        except tarfile.TarError as exc:
            raise FetchError(f"Corrupt APKINDEX tar stream in {path}: {exc}") from exc
    raise FetchError(f"APKINDEX member not found inside {path}")


# ---------------------------------------------------------------------------
# Pure-Python ELF64 Inspection & Chroot-Safe Sysroot Lookup
# ---------------------------------------------------------------------------


def resolve_in_sysroot(
    root: Path | str,
    rel_path: str,
    *,
    max_hops: int = 16,
) -> Path | None:
    """Resolve `rel_path` strictly inside `root` without escaping to the host filesystem."""
    if not rel_path or "\x00" in rel_path:
        return None

    root_real = os.path.realpath(str(root))
    pending: deque[str] = deque(p for p in rel_path.split("/") if p)
    resolved_parts: list[str] = []
    hops = 0

    while pending:
        part = pending.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if not resolved_parts:
                return None
            resolved_parts.pop()
            continue

        candidate = os.path.join(root_real, *resolved_parts, part)
        if os.path.islink(candidate):
            hops += 1
            if hops > max_hops:
                return None
            try:
                target = os.readlink(candidate)
            except OSError:
                return None
            if not target or "\x00" in target:
                return None
            target_parts = [p for p in target.split("/") if p]
            if target.startswith("/"):
                resolved_parts.clear()
            for tpart in reversed(target_parts):
                pending.appendleft(tpart)
            continue

        resolved_parts.append(part)

    final_path = os.path.join(root_real, *resolved_parts) if resolved_parts else root_real
    real_final = os.path.realpath(final_path)
    if real_final != root_real and not real_final.startswith(root_real + os.sep):
        return None
    if not os.path.isfile(real_final):
        return None
    return Path(real_final)


def inspect_elf64(path: Path | str) -> ElfInfo:
    """Parse ELF64 little-endian header fields (`e_type`, `e_machine`, `PT_INTERP`)."""
    file_path = Path(path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise FetchError(f"Failed to read ELF file {file_path}: {exc}") from exc

    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise FetchError(f"{file_path} is not an ELF file")
    if data[4] != 2 or data[5] != 1:
        raise FetchError(f"{file_path} must be ELF64 little-endian")

    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)

    interp: str | None = None
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if e_phentsize < 56 or off + 56 > len(data):
            raise FetchError(f"{file_path} has truncated program header {i}")
        p_type, _p_flags, p_offset, _p_vaddr, _p_paddr, p_filesz, _p_memsz = (
            struct.unpack_from("<IIQQQQQ", data, off)
        )
        if p_offset + p_filesz > len(data):
            raise FetchError(f"{file_path} program header {i} exceeds file length")
        if p_type == PT_INTERP:
            raw_interp = data[p_offset : p_offset + p_filesz].rstrip(b"\x00")
            try:
                interp = raw_interp.decode("ascii")
            except UnicodeDecodeError as exc:
                raise FetchError(f"{file_path} has non-ASCII PT_INTERP") from exc
            break

    return ElfInfo(
        e_type=e_type,
        e_machine=e_machine,
        pt_interp=interp,
        is_static=(interp is None),
        size=len(data),
    )


def verify_elf64(
    path: Path | str,
    *,
    expect_machine: int,
    arch_label: str,
    forbid_interp: bool = False,
) -> ElfInfo:
    """Validate that `path` is an ELF64 binary matching `expect_machine`."""
    info = inspect_elf64(path)
    if info.e_machine != expect_machine:
        raise FetchError(
            f"{path} e_machine={info.e_machine}, expected {arch_label} ({expect_machine})"
        )
    if forbid_interp and info.pt_interp is not None:
        raise FetchError(
            f"{path} unexpectedly has PT_INTERP={info.pt_interp!r} (expected static binary)"
        )
    return info


# ---------------------------------------------------------------------------
# Deterministic Content-Hash `.stamp` Helpers
# ---------------------------------------------------------------------------


def _hash_record(digest: Any, tag: str, data: bytes) -> None:
    tag_bytes = tag.encode("utf-8")
    digest.update(len(tag_bytes).to_bytes(4, "little"))
    digest.update(tag_bytes)
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(data)


def _hash_file_contents(digest: Any, label: str, path: Path, *, include_mode: bool) -> None:
    if path.is_symlink():
        _hash_record(digest, f"SYMLINK:{label}", os.readlink(path).encode("utf-8"))
        return
    if not path.is_file():
        _hash_record(digest, f"MISSING:{label}", b"")
        return

    st = path.stat()
    if include_mode:
        mode_bytes = stat.S_IMODE(st.st_mode).to_bytes(4, "little")
        _hash_record(digest, f"MODE:{label}", mode_bytes)

    label_bytes = f"FILE:{label}".encode("utf-8")
    digest.update(len(label_bytes).to_bytes(4, "little"))
    digest.update(label_bytes)
    digest.update(st.st_size.to_bytes(8, "little"))
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)


def compute_inputs_digest(
    tag: str,
    *,
    kv: Mapping[str, str] | None = None,
    files: Sequence[Path] = (),
    dirs: Sequence[Path] = (),
    cached_files: Sequence[Path] = (),
) -> str:
    """Compute a deterministic SHA-256 fingerprint over build parameters, scripts, and assets."""
    digest = hashlib.sha256()
    _hash_record(digest, "TAG", tag.encode("utf-8"))

    if kv:
        for key in sorted(kv.keys()):
            _hash_record(digest, f"KV:{key}", str(kv[key]).encode("utf-8"))

    for file_path in sorted(files, key=lambda p: p.as_posix()):
        _hash_file_contents(digest, file_path.name, file_path, include_mode=False)

    for dir_path in sorted(dirs, key=lambda p: p.as_posix()):
        if not dir_path.is_dir():
            _hash_record(digest, f"MISSING_DIR:{dir_path.name}", b"")
            continue
        for root, dirnames, filenames in os.walk(dir_path):
            dirnames.sort()
            filenames.sort()
            cur = Path(root)
            for name in filenames:
                fp = cur / name
                rel = fp.relative_to(dir_path).as_posix()
                _hash_file_contents(
                    digest, f"{dir_path.name}/{rel}", fp, include_mode=True
                )

    for cached in sorted(cached_files, key=lambda p: p.name):
        if cached.is_file():
            meta = f"{cached.name}:{cached.stat().st_size}".encode("utf-8")
            _hash_record(digest, "CACHED", meta)
        else:
            _hash_record(digest, "CACHED_MISSING", cached.name.encode("utf-8"))

    return digest.hexdigest()


def read_stamp_fields(stamp_path: Path) -> dict[str, str]:
    """Read `key=value` lines from `stamp_path`, returning `{}` if absent/unreadable."""
    if not stamp_path.is_file():
        return {}
    fields: dict[str, str] = {}
    try:
        for raw in stamp_path.read_text(encoding="utf-8").splitlines():
            if "=" in raw:
                k, v = raw.split("=", 1)
                fields[k.strip()] = v.strip()
    except OSError:
        return {}
    return fields


def write_stamp_fields(stamp_path: Path, fields: Mapping[str, str]) -> None:
    """Atomically write `key=value` metadata lines to `stamp_path`."""
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp_path.with_name(f"{stamp_path.name}.tmp")
    lines = [f"{k}={fields[k]}" for k in sorted(fields.keys())]
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, stamp_path)


def stamp_matches(stamp_path: Path, expected_fields: Mapping[str, str]) -> bool:
    """Return `True` iff `stamp_path` exists and matches all `expected_fields`."""
    actual = read_stamp_fields(stamp_path)
    return bool(actual) and all(actual.get(k) == v for k, v in expected_fields.items())
