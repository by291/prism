"""Download & assemble Debian 6.12 multi-board Linux + BusyBox + ext4 images."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import lzma
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from .env import (
    ASSETS_DIR,
    PtyRunner,
    build_prism_cmd,
    build_qemu_cmd,
    default_linux_dir,
    default_prism_bin,
    resolve_bios,
)

DEFAULT_DEBIAN_MIRROR = os.environ.get(
    "DEBIAN_MIRROR", "https://deb.debian.org/debian"
)
DEFAULT_DEBIAN_SUITE = os.environ.get("DEBIAN_SUITE", "trixie")

# Curated Debian Trixie (`riscv64`) packages backing the lightweight initramfs:
# `linux-image-6.12.*-riscv64` (multi-board kernel: `ARCH_VIRT` + `ARCH_SIFIVE`),
# `busybox-static`, and `e2fsprogs` with its exact `Pre-Depends` runtime libraries.
DEBIAN_INITRAMFS_PACKAGES = (
    "busybox-static",
    "e2fsprogs",
    "libc6",
    "libext2fs2t64",
    "libblkid1",
    "libuuid1",
    "libcom-err2",
    "libss2",
)

# Seed packages combined with Debian `Essential: yes` to form the minimal
# zero-systemd Debian Trixie CLI rootfs (`apt`, `dpkg`, `glibc`, `bash`,
# `iproute2`, `e2fsprogs`, TLS trust store, and BusyBox PID 1 / DHCP).
DEBIAN_ROOTFS_SEEDS = (
    "apt",
    "busybox-static",
    "ca-certificates",
    "debian-archive-keyring",
    "e2fsprogs",
    "iproute2",
)

# Root feature modules resolved automatically via `modules.dep`, `modules.softdep`,
# `modules.alias`, and `modules.builtin` (built-in drivers are skipped cleanly).
ROOT_KERNEL_MODULES = (
    "ext4",
    "crc32c",
    "af_packet",
    "virtio_mmio",
    "virtio_pci",
    "virtio_blk",
    "virtio_rng",
    "virtio_console",
    "virtio_net",
    "virtiofs",
    "virtio_gpu",
    "evdev",
    "virtio_input",
    "virtio_snd",
    "sifive",
    "gpio_sifive",
)

_KERNEL_PKG_RE = re.compile(r"^linux-image-6\.12\.[0-9]+(?:\+deb[0-9]+)?-riscv64$")

# Lightweight X11 + JWM desktop stack installed natively into `desktop.ext4`
# via Debian Trixie (`riscv64`) `apt-get install --no-install-recommends`.
DESKTOP_PACKAGES = (
    "xserver-xorg-core",
    "xinit",
    "xserver-xorg-input-evdev",
    "jwm",
    "xterm",
    "fonts-dejavu-core",
    "x11-xserver-utils",
    "x11-apps",
    "pcmanfm",
    "alsa-utils",
)

_HOST_MKE2FS_CANDIDATES = (
    "mke2fs",
    "/opt/homebrew/opt/e2fsprogs/sbin/mke2fs",
    "/usr/local/opt/e2fsprogs/sbin/mke2fs",
    "/sbin/mke2fs",
)

_DEBIAN_PRIORITY_RANK = {
    "required": 0,
    "important": 1,
    "standard": 2,
    "optional": 3,
    "extra": 4,
}

# Packages avoided when selecting among alternative dependencies or virtual
# package providers so the persistent rootfs remains zero-systemd and boots
# cleanly through lightweight BusyBox PID 1.
_AVOIDED_INIT_PROVIDERS = frozenset(
    {
        "systemd",
        "systemd-sysv",
        "sysvinit-core",
        "runit-init",
    }
)


def find_host_mke2fs() -> str | None:
    """Return path to host `mke2fs` if installed, else `None`."""
    for candidate in _HOST_MKE2FS_CANDIDATES:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _download(url: str, dest: Path, *, quiet: bool = False) -> None:
    """Atomically download `url` to `dest` via `curl` with retries."""
    part = dest.with_name(dest.name + ".part")
    flags = "-fsSL" if quiet else "-fSL"
    subprocess.run(["curl", flags, "--retry", "3", "-o", str(part), url], check=True)
    os.replace(part, dest)


def _download_debs_parallel(
    base_url: str,
    pool_paths: dict[str, str],
    debs_dir: Path,
    *,
    force: bool,
    max_workers: int = 6,
) -> dict[str, Path]:
    """Download missing Debian `.deb` files into `debs_dir` concurrently."""
    resolved: dict[str, Path] = {}
    to_download: list[tuple[str, Path]] = []

    for logical_name, rel_pool_path in pool_paths.items():
        filename = Path(rel_pool_path).name
        dest = debs_dir / filename
        resolved[logical_name] = dest
        if force or not dest.is_file():
            to_download.append((f"{base_url}/{rel_pool_path}", dest))

    cached_count = len(resolved) - len(to_download)
    if cached_count:
        print(f"  -> Reusing {cached_count} cached .deb package(s) in {debs_dir}")
    if to_download:
        print(
            f"  -> Downloading {len(to_download)} Debian package(s) "
            f"(up to {max_workers} concurrent)"
        )
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_download, url, dest, quiet=True)
                for url, dest in to_download
            ]
            for fut in futures:
                fut.result()

    return resolved


def _decompress_or_copy(src: Path, dst: Path) -> None:
    """Decompress gzip input to `dst`, or copy verbatim if uncompressed."""
    with src.open("rb") as f:
        is_gzip = f.read(2) == b"\x1f\x8b"
    if is_gzip:
        with gzip.open(src, "rb") as src_f, dst.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
    else:
        shutil.copyfile(src, dst)


def _create_zero_image(path: Path, size_mb: int) -> None:
    """Allocate a zero-filled raw disk image of `size_mb` MiB."""
    zero_mib = b"\x00" * (1024 * 1024)
    with path.open("wb") as f:
        for _ in range(size_mb):
            f.write(zero_mib)


def _pack_initramfs(root_dir: Path, out_gz: Path) -> None:
    """Pack `root_dir` into a deterministic `newc` cpio.gz initramfs."""
    rel_paths = ["."]
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        filenames.sort()
        rel_dir = Path(dirpath).relative_to(root_dir)
        for name in dirnames + filenames:
            rel_paths.append(f"./{(rel_dir / name).as_posix()}")
    rel_paths.sort()

    cpio = subprocess.run(
        ["cpio", "-o", "-H", "newc", "--quiet"],
        cwd=root_dir,
        input=("\n".join(rel_paths) + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        check=True,
    )
    with gzip.open(out_gz, "wb", compresslevel=9) as gz:
        gz.write(cpio.stdout)


def parse_debian_index(index_text: str) -> dict[str, dict[str, str]]:
    """Parse a Debian `Packages` file into `pkg_name -> metadata_fields`."""
    entries: dict[str, dict[str, str]] = {}
    cur: dict[str, str] = {}

    for raw in index_text.splitlines():
        if not raw.strip():
            pkg = cur.get("Package")
            if pkg and "Filename" in cur:
                entries[pkg] = cur
            cur = {}
            continue
        if raw[0].isspace():
            continue
        if ": " in raw:
            key, val = raw.split(": ", 1)
            cur[key] = val.strip()

    if cur.get("Package") and "Filename" in cur:
        entries[cur["Package"]] = cur

    return entries


def parse_debian_packages(
    index_text: str,
    wanted: tuple[str, ...] = DEBIAN_INITRAMFS_PACKAGES,
) -> dict[str, str]:
    """Resolve `logical_pkg -> pool/.../*.deb` from a Debian `Packages` index.

    Returns `"linux-image"` mapped to the active Debian 6.12 `riscv64` kernel
    `.deb` path (preferring the version pinned by meta-package
    `linux-image-riscv64`, falling back to the highest matching
    `linux-image-6.12.*-riscv64` stanza), plus every package in `wanted`.
    """
    entries = parse_debian_index(index_text)
    return _resolve_kernel_and_tools_from_index(entries, wanted)


def _resolve_kernel_and_tools_from_index(
    entries: dict[str, dict[str, str]],
    wanted: tuple[str, ...] = DEBIAN_INITRAMFS_PACKAGES,
) -> dict[str, str]:
    """Select active 6.12 kernel and `wanted` packages from a parsed Debian index."""
    kernel_pkg: str | None = None
    meta = entries.get("linux-image-riscv64")
    if meta and "Depends" in meta:
        for dep in meta["Depends"].split(","):
            cand = dep.strip().split()[0]
            if _KERNEL_PKG_RE.match(cand) and cand in entries:
                kernel_pkg = cand
                break

    if kernel_pkg is None:
        kernel_candidates = [pkg for pkg in entries if _KERNEL_PKG_RE.match(pkg)]
        if not kernel_candidates:
            raise RuntimeError(
                "no linux-image-6.12.*-riscv64 package found in Debian Packages index"
            )
        kernel_candidates.sort(
            key=lambda p: tuple(int(tok) for tok in re.findall(r"\d+", p))
        )
        kernel_pkg = kernel_candidates[-1]

    missing = [pkg for pkg in wanted if pkg not in entries]
    if missing:
        raise RuntimeError(f"packages missing from Debian Packages index: {missing}")

    resolved: dict[str, str] = {"linux-image": entries[kernel_pkg]["Filename"]}
    for pkg in wanted:
        resolved[pkg] = entries[pkg]["Filename"]
    return resolved


def resolve_debian_closure(
    entries: dict[str, dict[str, str]],
    seeds: tuple[str, ...] = DEBIAN_ROOTFS_SEEDS,
    *,
    include_essential: bool = True,
) -> dict[str, str]:
    """Compute the transitive `Pre-Depends` + `Depends` closure for a Debian rootfs.

    Selects all `Essential: yes` packages (when `include_essential=True`) plus
    `seeds`, then expands `Pre-Depends` and `Depends` clauses transitively.
    Virtual packages (`Provides:`) and `|` alternatives prefer non-systemd
    candidates and higher Debian `Priority` (`required` -> `important` ->
    `standard` -> `optional`) for deterministic, minimal closures.
    """
    provides: dict[str, list[str]] = {}
    for pkg, meta in entries.items():
        raw_prov = meta.get("Provides", "")
        if not raw_prov:
            continue
        for item in raw_prov.split(","):
            toks = item.strip().split()
            if toks:
                vname = toks[0].split(":")[0]
                provides.setdefault(vname, []).append(pkg)

    def _provider_sort_key(pkg_name: str) -> tuple[int, int, str]:
        avoided = 1 if pkg_name in _AVOIDED_INIT_PROVIDERS else 0
        prio = _DEBIAN_PRIORITY_RANK.get(
            entries[pkg_name].get("Priority", "optional"), 5
        )
        return (avoided, prio, pkg_name)

    for vname in provides:
        provides[vname].sort(key=_provider_sort_key)

    selected: set[str] = set()
    queue: deque[str] = deque()

    def _add(pkg_name: str) -> None:
        if pkg_name not in selected:
            selected.add(pkg_name)
            queue.append(pkg_name)

    if include_essential:
        for pkg in sorted(entries):
            meta = entries[pkg]
            if pkg in _AVOIDED_INIT_PROVIDERS:
                continue
            if meta.get("Essential") == "yes" or meta.get("Priority") == "required":
                _add(pkg)

    missing_seeds = [seed for seed in seeds if seed not in entries]
    if missing_seeds:
        raise RuntimeError(
            f"seed packages missing from Debian Packages index: {missing_seeds}"
        )
    for seed in seeds:
        _add(seed)

    while queue:
        pkg = queue.popleft()
        meta = entries[pkg]
        for field in ("Pre-Depends", "Depends"):
            raw_deps = meta.get(field, "")
            if not raw_deps:
                continue
            for clause in raw_deps.split(","):
                alts = []
                for alt in clause.split("|"):
                    toks = alt.strip().split()
                    if toks:
                        alts.append(toks[0].split(":")[0])
                if not alts:
                    continue

                # Skip clause if any real or virtual alternative is already chosen.
                if any(
                    alt in selected
                    or any(prov in selected for prov in provides.get(alt, ()))
                    for alt in alts
                ):
                    continue

                # Prefer the first non-systemd real package, then highest-priority
                # non-systemd virtual provider, falling back to any real/virtual match.
                chosen: str | None = None
                for alt in alts:
                    if alt in entries and alt not in _AVOIDED_INIT_PROVIDERS:
                        chosen = alt
                        break
                if chosen is None:
                    for alt in alts:
                        for prov in provides.get(alt, ()):
                            if prov not in _AVOIDED_INIT_PROVIDERS:
                                chosen = prov
                                break
                        if chosen is not None:
                            break
                if chosen is None:
                    for alt in alts:
                        if alt in entries:
                            chosen = alt
                            break
                        provs = provides.get(alt, ())
                        if provs:
                            chosen = provs[0]
                            break

                if chosen is None:
                    raise RuntimeError(
                        f"unresolvable Debian dependency '{clause.strip()}' "
                        f"required by '{pkg}'"
                    )
                _add(chosen)

    return {pkg: entries[pkg]["Filename"] for pkg in sorted(selected)}


def normalize_mod_name(name: str) -> str:
    """Canonicalize Linux kernel module names (`-` and `_` are equivalent)."""
    return name.strip().replace("-", "_")


def _module_stem(rel_path: str) -> str:
    """Strip `.ko`, `.ko.xz`, `.ko.gz`, or `.ko.zst` suffix and return stem."""
    base = Path(rel_path).name
    for suffix in (".ko.xz", ".ko.gz", ".ko.zst", ".ko"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return Path(base).stem


def _read_elf64_modinfo(ko_bytes: bytes) -> list[str]:
    """Extract null-separated key=value strings from an ELF64 `.modinfo` section."""
    if len(ko_bytes) < 64 or ko_bytes[:4] != b"\x7fELF" or ko_bytes[4] != 2:
        return []
    endian = "<" if ko_bytes[5] == 1 else ">"
    e_shoff = struct.unpack_from(f"{endian}Q", ko_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", ko_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return []
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    if shstr_hdr + 40 > len(ko_bytes):
        return []
    shstr_off, shstr_sz = struct.unpack_from(f"{endian}QQ", ko_bytes, shstr_hdr + 24)
    shstr = ko_bytes[shstr_off : shstr_off + shstr_sz]
    for i in range(e_shnum):
        hdr = e_shoff + i * e_shentsize
        if hdr + 40 > len(ko_bytes):
            break
        sh_name = struct.unpack_from(f"{endian}I", ko_bytes, hdr)[0]
        if sh_name >= len(shstr):
            continue
        nul = shstr.find(b"\x00", sh_name)
        sec_name = shstr[sh_name : nul if nul != -1 else len(shstr)]
        if sec_name == b".modinfo":
            sh_off, sh_sz = struct.unpack_from(f"{endian}QQ", ko_bytes, hdr + 24)
            raw = ko_bytes[sh_off : sh_off + sh_sz]
            return [s.decode("utf-8", "replace") for s in raw.split(b"\x00") if s]
    return []


def _read_module_bytes(path: Path) -> bytes:
    """Return decompressed `.ko` ELF bytes for a `.ko`, `.ko.xz`, or `.ko.gz` path."""
    name = path.name
    if name.endswith(".xz"):
        with lzma.open(path, "rb") as f:
            return f.read()
    if name.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def _parse_softdep_pre(spec: str) -> list[str]:
    """Parse `pre:` module names from a `modules.softdep` or `.modinfo` softdep string."""
    pre_list: list[str] = []
    in_pre = False
    for tok in spec.split():
        if tok == "pre:":
            in_pre = True
        elif tok.endswith(":"):
            in_pre = False
        elif in_pre:
            pre_list.append(normalize_mod_name(tok))
    return pre_list


def resolve_kernel_modules(
    modules_dir: Path,
    root_modules: tuple[str, ...] = ROOT_KERNEL_MODULES,
) -> list[Path]:
    """Resolve `root_modules` into exact topological load order.

    Reads `modules.builtin` plus either:
      1. `modules.dep`, `modules.softdep`, and `modules.alias` when present, or
      2. ELF64 `.modinfo` sections directly from `.ko`/`.ko.xz`/`.ko.gz` files
         (used by Debian `linux-image-*.deb` packages, which run `depmod` only
         during `postinst`).

    Built-in drivers (`modules.builtin`) are skipped automatically; `softdep`
    `pre:` prerequisites (e.g., `ext4` -> `crypto-crc32c` -> `crc32c_generic`)
    and hard dependencies are emitted in strict DFS post-order.
    """
    builtin_set: set[str] = set()
    builtin_file = modules_dir / "modules.builtin"
    if builtin_file.is_file():
        for line in builtin_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                builtin_set.add(normalize_mod_name(_module_stem(line)))

    dep_file = modules_dir / "modules.dep"
    use_dep_files = dep_file.is_file()

    dep_by_name: dict[str, tuple[str, list[str]]] = {}
    softdep_pre: dict[str, list[str]] = {}
    alias_map: dict[str, list[str]] = {}
    file_by_name: dict[str, Path] = {}
    modinfo_cache: dict[str, tuple[list[str], list[str]]] = {}
    alias_index_loaded = False

    if use_dep_files:
        for line in dep_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            lhs, rhs = line.split(":", 1)
            rel = lhs.strip()
            deps = [tok.strip() for tok in rhs.split() if tok.strip()]
            dep_by_name[normalize_mod_name(_module_stem(rel))] = (rel, deps)

        softdep_file = modules_dir / "modules.softdep"
        if softdep_file.is_file():
            for line in softdep_file.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and parts[0] == "softdep":
                    mod_norm = normalize_mod_name(parts[1])
                    pre_list = _parse_softdep_pre(parts[2])
                    if pre_list:
                        softdep_pre.setdefault(mod_norm, []).extend(pre_list)

        alias_file = modules_dir / "modules.alias"
        if alias_file.is_file():
            for line in alias_file.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[0] == "alias":
                    alias_key, target = parts[1], parts[2]
                    if not any(ch in alias_key for ch in "*?["):
                        alias_map.setdefault(normalize_mod_name(alias_key), []).append(
                            normalize_mod_name(target)
                        )
    else:
        for p in sorted(modules_dir.rglob("*.ko*")):
            if p.is_file() and (
                p.name.endswith(".ko")
                or p.name.endswith(".ko.xz")
                or p.name.endswith(".ko.gz")
            ):
                file_by_name[normalize_mod_name(_module_stem(p.name))] = p

    def _ensure_modinfo_aliases() -> None:
        nonlocal alias_index_loaded
        if alias_index_loaded or use_dep_files:
            return
        alias_index_loaded = True
        # Scan lightweight `kernel/crypto` and `kernel/lib` modules for exact
        # `alias=` entries (e.g., `crypto-crc32c` -> `crc32c_generic`).
        for sub in ("kernel/crypto", "kernel/lib"):
            sub_dir = modules_dir / sub
            if not sub_dir.is_dir():
                continue
            for p in sorted(sub_dir.rglob("*.ko*")):
                if not p.is_file():
                    continue
                target_norm = normalize_mod_name(_module_stem(p.name))
                for entry in _read_elf64_modinfo(_read_module_bytes(p)):
                    if entry.startswith("alias="):
                        alias_key = entry[6:]
                        if not any(ch in alias_key for ch in "*?["):
                            alias_map.setdefault(normalize_mod_name(alias_key), []).append(
                                target_norm
                            )

    def _get_modinfo_deps(norm: str) -> tuple[list[str], list[str]]:
        if norm not in modinfo_cache:
            hard_deps: list[str] = []
            pre_deps: list[str] = []
            for entry in _read_elf64_modinfo(_read_module_bytes(file_by_name[norm])):
                if entry.startswith("depends="):
                    for dep in entry[8:].split(","):
                        if dep.strip():
                            hard_deps.append(normalize_mod_name(dep))
                elif entry.startswith("softdep="):
                    pre_deps.extend(_parse_softdep_pre(entry[8:]))
            modinfo_cache[norm] = (hard_deps, pre_deps)
        return modinfo_cache[norm]

    ordered: list[Path] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def _has_module(norm: str) -> bool:
        return (norm in dep_by_name) if use_dep_files else (norm in file_by_name)

    def _visit_name(name: str, *, required: bool) -> None:
        norm = normalize_mod_name(name)
        if norm in builtin_set or norm in visited or norm in visiting:
            return

        if not _has_module(norm):
            _ensure_modinfo_aliases()
            targets = alias_map.get(norm, [])
            if targets:
                if any(t in builtin_set for t in targets):
                    return
                for t in targets:
                    if _has_module(t):
                        _visit_name(t, required=required)
                        return
            if required:
                raise RuntimeError(
                    f"kernel module '{name}' not found under {modules_dir}"
                )
            return

        visiting.add(norm)
        if use_dep_files:
            rel_path, dep_rels = dep_by_name[norm]
            pre_deps = softdep_pre.get(norm, [])
            hard_deps = [_module_stem(d) for d in dep_rels]
            mod_path = modules_dir / rel_path
        else:
            hard_deps, pre_deps = _get_modinfo_deps(norm)
            mod_path = file_by_name[norm]

        # Resolve `softdep` `pre:` hooks first (best-effort for optional backends).
        for pre_mod in pre_deps:
            _visit_name(pre_mod, required=False)

        # Resolve hard dependencies in order before emitting this module.
        for dep_name in hard_deps:
            _visit_name(dep_name, required=True)

        visiting.remove(norm)
        visited.add(norm)
        ordered.append(mod_path)

    for mod in root_modules:
        _visit_name(mod, required=False)

    return ordered


def write_modprobe_index(
    target_mod_dir: Path,
    ordered_modules: list[Path],
) -> int:
    """Decompress `ordered_modules` into `target_mod_dir` and generate
    standard `modules.dep` and `modules.alias` indexes for BusyBox `modprobe`.

    Because BusyBox `modprobe` parses `modules.dep` and `modules.alias` (not
    `modules.softdep`), `softdep pre:` prerequisites such as `crypto-crc32c` ->
    `crc32c_generic` are folded directly into each module's `modules.dep`
    dependency list in standard `depmod` reverse-topological order (leaf
    dependencies last).
    """
    target_mod_dir.mkdir(parents=True, exist_ok=True)

    ko_files: dict[str, Path] = {}
    raw_modinfo: dict[str, list[str]] = {}
    alias_to_norm: dict[str, list[str]] = {}

    for src in ordered_modules:
        stem = _module_stem(src.name)
        norm = normalize_mod_name(stem)
        ko_name = f"{stem}.ko"
        dst = target_mod_dir / ko_name
        _decompress_module(src, dst)
        ko_files[norm] = dst
        entries = _read_elf64_modinfo(dst.read_bytes())
        raw_modinfo[norm] = entries
        for entry in entries:
            if entry.startswith("alias="):
                alias_key = entry[6:]
                if not any(ch in alias_key for ch in "*?["):
                    alias_to_norm.setdefault(normalize_mod_name(alias_key), []).append(norm)

    # Resolve direct hard + `softdep pre:` dependencies for each staged module.
    direct_deps: dict[str, list[str]] = {}
    for norm, entries in raw_modinfo.items():
        deps: list[str] = []
        for entry in entries:
            if entry.startswith("depends="):
                for tok in entry[8:].split(","):
                    dep_norm = normalize_mod_name(tok)
                    if dep_norm and dep_norm in ko_files and dep_norm not in deps:
                        deps.append(dep_norm)
            elif entry.startswith("softdep="):
                for pre_norm in _parse_softdep_pre(entry[8:]):
                    targets = [pre_norm] if pre_norm in ko_files else alias_to_norm.get(pre_norm, [])
                    for target in targets:
                        if target in ko_files and target not in deps:
                            deps.append(target)
        direct_deps[norm] = deps

    # Standard `depmod` order: `mod.ko: <deps in reverse load order>` so
    # BusyBox `modprobe` loads deepest leaf dependencies first.
    dep_lines: list[str] = []
    alias_lines: list[str] = []
    for norm, dst in ko_files.items():
        closure: list[str] = []
        seen: set[str] = set()

        def _collect(cur: str) -> None:
            for dep in direct_deps.get(cur, ()):
                if dep in seen or dep == norm:
                    continue
                seen.add(dep)
                _collect(dep)
                closure.append(dep)

        _collect(norm)
        # `closure` is in DFS post-order (leaves first); reverse so deepest
        # leaves appear last on the `modules.dep` line (matching `depmod`).
        dep_names = " ".join(ko_files[d].name for d in reversed(closure))
        dep_lines.append(f"{dst.name}: {dep_names}" if dep_names else f"{dst.name}:")

        for entry in raw_modinfo[norm]:
            if entry.startswith("alias="):
                alias_lines.append(f"alias {entry[6:]} {norm}")

    (target_mod_dir / "modules.dep").write_text(
        "\n".join(dep_lines) + ("\n" if dep_lines else ""),
        encoding="utf-8",
    )
    (target_mod_dir / "modules.alias").write_text(
        "\n".join(alias_lines) + ("\n" if alias_lines else ""),
        encoding="utf-8",
    )
    return len(ko_files)


def _extract_deb(deb: Path, dest_dir: Path, scratch_dir: Path) -> None:
    """Extract a Debian `.deb` archive via POSIX `ar x` and `tar -xf`."""
    ar_stage = scratch_dir / f"deb_{deb.stem}"
    ar_stage.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ar", "x", str(deb)], cwd=ar_stage, check=True)
    data_tars = sorted(ar_stage.glob("data.tar*"))
    if not data_tars:
        raise RuntimeError(f"data.tar.* not found inside Debian package '{deb}'")
    subprocess.run(["tar", "-xf", str(data_tars[0]), "-C", str(dest_dir)], check=True)


def _decompress_module(src: Path, dst: Path) -> None:
    """Decompress `.ko.xz` / `.ko.gz` or copy raw `.ko` to `dst`."""
    name = src.name
    if name.endswith(".xz"):
        with lzma.open(src, "rb") as src_f, dst.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
    elif name.endswith(".gz"):
        with gzip.open(src, "rb") as src_f, dst.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
    else:
        shutil.copyfile(src, dst)


def _copy_entry_preserving_symlink(src: Path, dst: Path) -> None:
    """Copy a file or symlink from `src` to `dst`, replacing any existing target."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.is_symlink():
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)


def _fetch_debian_index(
    work_dir: Path,
    debian_mirror: str,
    debian_suite: str,
) -> dict[str, dict[str, str]]:
    """Download and parse the Debian `Packages.gz` index for `riscv64`."""
    base_url = debian_mirror.rstrip("/")
    index_url = f"{base_url}/dists/{debian_suite}/main/binary-riscv64/Packages.gz"
    print(f"==> Fetching Debian {debian_suite} (riscv64) Packages index from {index_url}")
    packages_gz = work_dir / "Packages.gz"
    _download(index_url, packages_gz)
    with gzip.open(packages_gz, "rt", encoding="utf-8", errors="replace") as f:
        index_text = f.read()
    return parse_debian_index(index_text)


def _resolve_debs(
    debs_dir: Path,
    work_dir: Path,
    debian_mirror: str,
    debian_suite: str,
    *,
    rebuild_initramfs: bool,
    force: bool,
) -> tuple[dict[str, Path], dict[str, dict[str, str]] | None]:
    """Download or locate cached Debian Trixie (`riscv64`) initramfs `.deb` packages."""
    resolved: dict[str, Path] = {}

    if rebuild_initramfs and not force:
        print(f"==> Rebuilding initramfs offline from cached .debs in {debs_dir}")
        patterns: dict[str, str] = {"linux-image": "linux-image-6.12.*-riscv64_*.deb"}
        for pkg in DEBIAN_INITRAMFS_PACKAGES:
            patterns[pkg] = f"{pkg}_*.deb"
        for logical_name, pat in patterns.items():
            matches = sorted(
                debs_dir.glob(pat),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not matches:
                raise RuntimeError(
                    f"cached Debian package for '{logical_name}' ({pat}) not found in {debs_dir} "
                    "(run without --rebuild-initramfs to download)"
                )
            print(f"  -> Using cached {matches[0].name}")
            resolved[logical_name] = matches[0]
        return resolved, None

    debian_index = _fetch_debian_index(work_dir, debian_mirror, debian_suite)
    pool_paths = _resolve_kernel_and_tools_from_index(
        debian_index, DEBIAN_INITRAMFS_PACKAGES
    )
    resolved = _download_debs_parallel(
        debian_mirror.rstrip("/"), pool_paths, debs_dir, force=force
    )
    return resolved, debian_index


def _assemble_kernel_and_initramfs(
    debs: dict[str, Path], work_dir: Path, out_dir: Path
) -> Path:
    """Extract unified Debian 6.12 `Image`, resolved modules + `load.list`, and BusyBox."""
    print("==> Extracting Debian 6.12 multi-board kernel Image and resolving modules")
    kernel_stage = work_dir / "kernel"
    initramfs_root = work_dir / "initramfs_root"
    deb_scratch = work_dir / "deb_scratch"
    kernel_stage.mkdir()
    deb_scratch.mkdir()

    for sub in (
        "bin",
        "dev",
        "etc",
        "lib/modules",
        "lib/riscv64-linux-gnu",
        "mnt",
        "mnt/host",
        "newroot",
        "proc",
        "sbin",
        "sys",
        "tmp",
        "usr/lib/riscv64-linux-gnu",
    ):
        (initramfs_root / sub).mkdir(parents=True, exist_ok=True)
    (initramfs_root / "tmp").chmod(0o1777)

    _extract_deb(debs["linux-image"], kernel_stage, deb_scratch)
    boot_dir = kernel_stage / "boot"
    kernel_candidates = sorted(boot_dir.glob("vmlinuz-6.12.*")) + sorted(
        boot_dir.glob("vmlinux-6.12.*")
    )
    if not kernel_candidates:
        raise RuntimeError(
            f"failed to locate boot/vmlinuz-6.12.* inside {debs['linux-image']}"
        )
    # Debian ships `vmlinuz-6.12.*` as gzipped `Image.gz` or uncompressed `Image`.
    _decompress_or_copy(kernel_candidates[0], out_dir / "Image")

    # Locate `{usr/,}lib/modules/<kver>/` (handles Debian Trixie `usrmerge`,
    # with or without pre-generated `modules.dep`).
    mod_version_dirs = sorted(
        p
        for base in (kernel_stage / "usr" / "lib" / "modules", kernel_stage / "lib" / "modules")
        if base.is_dir()
        for p in base.iterdir()
        if p.is_dir()
        and (
            (p / "modules.dep").is_file()
            or (p / "modules.builtin").is_file()
            or (p / "modules.order").is_file()
        )
    )
    if not mod_version_dirs:
        raise RuntimeError(
            f"failed to locate kernel modules directory under {debs['linux-image']}"
        )
    modules_dir = mod_version_dirs[0]

    ordered_modules = resolve_kernel_modules(modules_dir, ROOT_KERNEL_MODULES)
    kver = modules_dir.name
    mod_count = write_modprobe_index(
        initramfs_root / "lib" / "modules" / kver, ordered_modules
    )
    print(
        f"  -> Indexed {mod_count} loadable kernel modules for modprobe/modalias "
        f"under /lib/modules/{kver}"
    )

    print("==> Assembling initramfs.cpio.gz")
    bb_stage = work_dir / "busybox"
    bb_stage.mkdir()
    _extract_deb(debs["busybox-static"], bb_stage, deb_scratch)
    bb_src: Path | None = None
    for candidate in (
        bb_stage / "usr" / "bin" / "busybox",
        bb_stage / "bin" / "busybox",
        bb_stage / "bin" / "busybox.static",
    ):
        if candidate.is_file():
            bb_src = candidate
            break
    if bb_src is None:
        raise RuntimeError(f"busybox binary not found in {debs['busybox-static']}")
    bb_dst = initramfs_root / "bin" / "busybox"
    shutil.copyfile(bb_src, bb_dst)
    bb_dst.chmod(0o755)

    # Extract `e2fsprogs` and its runtime shared libraries into a staging root,
    # then copy multiarch libraries and tools cleanly into `initramfs_root`
    # without turning `initramfs_root/lib` into a `usrmerge` symlink.
    tools_stage = work_dir / "e2fs_stage"
    tools_stage.mkdir()
    for pkg, deb_path in debs.items():
        if pkg not in ("linux-image", "busybox-static"):
            _extract_deb(deb_path, tools_stage, deb_scratch)

    for sbin_dir in (tools_stage / "usr" / "sbin", tools_stage / "sbin"):
        if not sbin_dir.is_dir():
            continue
        for entry in sorted(sbin_dir.iterdir()):
            if entry.name in (
                "e2fsck",
                "fsck.ext2",
                "fsck.ext3",
                "fsck.ext4",
                "mke2fs",
                "mkfs.ext2",
                "mkfs.ext3",
                "mkfs.ext4",
            ):
                dst = initramfs_root / "sbin" / entry.name
                _copy_entry_preserving_symlink(entry, dst)
                if not dst.is_symlink():
                    dst.chmod(0o755)

    # Copy glibc dynamic linker (`/lib/ld-linux-riscv64-lp64d.so.1`) and all
    # `riscv64-linux-gnu` shared libraries into standard search directories.
    for ld_dir in (tools_stage / "usr" / "lib", tools_stage / "lib"):
        if not ld_dir.is_dir():
            continue
        for entry in sorted(ld_dir.glob("ld-linux-riscv64*.so*")):
            _copy_entry_preserving_symlink(entry, initramfs_root / "lib" / entry.name)

    for lib_dir in (
        tools_stage / "usr" / "lib" / "riscv64-linux-gnu",
        tools_stage / "lib" / "riscv64-linux-gnu",
    ):
        if not lib_dir.is_dir():
            continue
        for entry in sorted(lib_dir.iterdir()):
            if entry.is_dir():
                continue
            _copy_entry_preserving_symlink(
                entry, initramfs_root / "lib" / "riscv64-linux-gnu" / entry.name
            )
            _copy_entry_preserving_symlink(
                entry, initramfs_root / "usr" / "lib" / "riscv64-linux-gnu" / entry.name
            )
            _copy_entry_preserving_symlink(entry, initramfs_root / "lib" / entry.name)

    # Copy guest init + udhcpc script from `scripts/linux_assets/initramfs/`.
    init_assets = ASSETS_DIR / "initramfs"
    for rel in ("init", "etc/udhcpc.script"):
        dst = initramfs_root / rel
        shutil.copyfile(init_assets / rel, dst)
        dst.chmod(0o755)

    _pack_initramfs(initramfs_root, out_dir / "initramfs.cpio.gz")
    return initramfs_root


def _build_disk_ext4(
    work_dir: Path,
    out_dir: Path,
    disk_mb: int,
    host_mke2fs: str | None,
    bios: Path | None,
) -> None:
    """Create and seed `disk.ext4` using host `mke2fs` or guest self-bootstrap."""
    print(f"==> Creating {disk_mb} MiB ext4 disk image ({out_dir / 'disk.ext4'})")
    disk_tmp = work_dir / "disk.ext4"
    _create_zero_image(disk_tmp, disk_mb)

    if host_mke2fs:
        seed_dir = work_dir / "ext4_seed"
        seed_dir.mkdir()
        (seed_dir / "seed.txt").write_text("prism-ext4-seed\n", encoding="utf-8")
        subprocess.run(
            [host_mke2fs, "-q", "-t", "ext4", "-d", str(seed_dir), "-F", str(disk_tmp)],
            check=True,
        )
    else:
        resolved_bios = resolve_bios(bios, out_dir)
        if resolved_bios is None or not resolved_bios.is_file():
            raise RuntimeError(
                "neither host mke2fs nor OpenSBI BIOS found to format disk.ext4; "
                "install e2fsprogs or pass --bios <fw_dynamic.bin>"
            )

        prism_bin = default_prism_bin()
        if prism_bin.is_file() and os.access(prism_bin, os.X_OK):
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                bios=resolved_bios,
                kernel=out_dir / "Image",
                initrd=out_dir / "initramfs.cpio.gz",
                disk=disk_tmp,
                net_mode=None,
            )
            print("  -> Formatting disk.ext4 via guest Linux in prism-rv")
        elif shutil.which("qemu-system-riscv64"):
            cmd = build_qemu_cmd(
                bios=resolved_bios,
                kernel=out_dir / "Image",
                initrd=out_dir / "initramfs.cpio.gz",
                disk=disk_tmp,
                enable_net=False,
            )
            print("  -> Formatting disk.ext4 via guest Linux in qemu-system-riscv64")
        else:
            raise RuntimeError(
                "build prism-rv or install e2fsprogs to format disk.ext4"
            )

        with PtyRunner(cmd) as runner:
            pos = runner.wait_for(b"\n# ", timeout=30.0)
            runner.send(
                "mke2fs -q -t ext4 -F /dev/vda && "
                "mount -t ext4 /dev/vda /mnt && "
                "echo prism-ext4-seed > /mnt/seed.txt && "
                "sync && umount /mnt && "
                "echo __MKFS''_OK__ || echo __MKFS''_FAIL__"
            )
            runner.wait_for(b"\n__MKFS_OK__", timeout=30.0, start_pos=pos)
            rc = runner.shutdown(timeout=10.0)
            if rc != 0:
                raise RuntimeError(
                    f"guest exited with status {rc} while formatting disk.ext4"
                )

    shutil.move(str(disk_tmp), str(out_dir / "disk.ext4"))


_DEBIAN_BOOTSTRAP_SCRIPT = """\
#!/bin/sh
set -eu

export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export DEBIAN_FRONTEND=noninteractive
export LC_ALL=C

# 1. Format and mount the target case-sensitive ext4 image on /mnt.
/sbin/mke2fs -q -t ext4 -F /dev/vda
mount -t ext4 /dev/vda /mnt

# 2. Initialize base dpkg/apt state directories (base-files provides the
#    Debian Trixie usrmerge symlinks bin/sbin/lib -> usr/* when unpacked first).
mkdir -p \\
  /mnt/usr/bin /mnt/usr/sbin /mnt/usr/lib /mnt/etc /mnt/etc/apt \\
  /mnt/var/lib/dpkg/info /mnt/var/lib/dpkg/updates /mnt/var/lib/dpkg/triggers \\
  /mnt/var/cache/apt/archives/partial /mnt/var/lib/apt/lists/partial \\
  /mnt/var/log /mnt/dev/pts /mnt/proc /mnt/sys /mnt/run /mnt/tmp \\
  /mnt/mnt/host /mnt/root
chmod 1777 /mnt/tmp
: >/mnt/var/lib/dpkg/status

# 3. Extract every closure .deb via BusyBox dpkg-deb so real Debian dpkg,
#    libc6, dash, bash, coreutils, and perl-base can run inside chroot.
mkdir -p /debs
mount -t virtiofs debs /debs
while IFS= read -r deb; do
  [ -n "$deb" ] || continue
  busybox dpkg-deb -x "/debs/$deb" /mnt
done </stage/pkg.list
umount /debs

# Ensure usrmerge symlinks, /bin/sh, and base passwd/group tables exist.
[ -e /mnt/bin ] || ln -s usr/bin /mnt/bin
[ -e /mnt/sbin ] || ln -s usr/sbin /mnt/sbin
[ -e /mnt/lib ] || ln -s usr/lib /mnt/lib
[ -e /mnt/usr/bin/sh ] || ln -sf dash /mnt/usr/bin/sh
if [ ! -f /mnt/etc/passwd ] && [ -f /mnt/usr/share/base-passwd/passwd.master ]; then
  cp /mnt/usr/share/base-passwd/passwd.master /mnt/etc/passwd
fi
if [ ! -f /mnt/etc/group ] && [ -f /mnt/usr/share/base-passwd/group.master ]; then
  cp /mnt/usr/share/base-passwd/group.master /mnt/etc/group
fi

# Prevent maintainer scripts from launching background services inside chroot.
printf '#!/bin/sh\\nexit 101\\n' >/mnt/usr/sbin/policy-rc.d
chmod 0755 /mnt/usr/sbin/policy-rc.d

# 4. Run real Debian dpkg --unpack + --configure -a inside chroot so dpkg
#    metadata, ldconfig cache, and ca-certificates are 100% consistent.
mkdir -p /mnt/debs
mount -t proc proc /mnt/proc
mount -t sysfs sysfs /mnt/sys
mount -o bind /dev /mnt/dev
mount -t virtiofs debs /mnt/debs

DEB_PATHS=""
while IFS= read -r deb; do
  [ -n "$deb" ] || continue
  DEB_PATHS="$DEB_PATHS /debs/$deb"
done </stage/pkg.list

chroot /mnt /usr/bin/dpkg --force-depends --unpack $DEB_PATHS
chroot /mnt /usr/bin/dpkg --configure -a

umount /mnt/debs
umount /mnt/dev
umount /mnt/sys
umount /mnt/proc
rmdir /mnt/debs
rm -f /mnt/usr/sbin/policy-rc.d

# 5. Copy kernel modules, udhcpc hook, and prism-rv guest config overlays
#    while resetting ownership to root:root (VirtIO-fs exposes host UIDs).
if [ -d /stage/modules ]; then
  mkdir -p /mnt/usr/lib/modules
  cp -a /stage/modules/. /mnt/usr/lib/modules/
  chown -R 0:0 /mnt/usr/lib/modules
fi
cp /stage/udhcpc.script /mnt/etc/udhcpc.script
chmod 0755 /mnt/etc/udhcpc.script
chown 0:0 /mnt/etc/udhcpc.script

cp -a /stage/overlay/. /mnt/
(
  cd /stage/overlay
  find . | while IFS= read -r rel; do
    [ "$rel" = "." ] && continue
    chown -h 0:0 "/mnt/$rel"
  done
)

# Remove default root dotfiles from base-files so /etc/profile controls PS1.
rm -f /mnt/root/.profile /mnt/root/.bashrc

# 6. Wire lightweight BusyBox PID 1, power/reboot applets, DHCP, and modprobe.
for cmd in init poweroff reboot halt udhcpc; do
  ln -sf /usr/bin/busybox "/mnt/usr/sbin/$cmd"
done
if [ ! -e /mnt/usr/sbin/modprobe ]; then
  ln -sf /usr/bin/busybox /mnt/usr/sbin/modprobe
fi

sync
umount /mnt
"""


def _build_debian_base_ext4(
    work_dir: Path,
    out_dir: Path,
    debs_dir: Path,
    initramfs_root: Path,
    debian_index: dict[str, dict[str, str]],
    *,
    image_name: str,
    stage_subdir: str,
    overlay_dir: Path | None,
    debian_mirror: str,
    debian_suite: str,
    size_mb: int,
    force: bool,
    bios: Path | None,
) -> Path:
    """Bootstrap a zero-systemd Debian Trixie ext4 image natively inside prism-rv.

    Extracting Debian packages inside the Linux guest via `VirtIO-fs` onto a
    real case-sensitive ext4 filesystem avoids host `root` requirements and
    macOS APFS case-insensitivity collisions (e.g., `ncurses-base` terminfo).
    """
    resolved_bios = resolve_bios(bios, out_dir)
    prism_bin = default_prism_bin()
    if resolved_bios is None or not resolved_bios.is_file():
        raise RuntimeError(
            f"OpenSBI firmware not found (required to bootstrap Debian {image_name} inside prism-rv)"
        )
    if not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
        raise RuntimeError(
            f"prism-rv binary not found at '{prism_bin}' "
            f"(build it first before bootstrapping {image_name})"
        )

    base_url = debian_mirror.rstrip("/")
    closure_pool = resolve_debian_closure(debian_index, DEBIAN_ROOTFS_SEEDS)
    print(
        f"==> Resolved Debian {debian_suite} (riscv64) minimal rootfs closure: "
        f"{len(closure_pool)} packages (zero systemd)"
    )
    closure_debs = _download_debs_parallel(
        base_url, closure_pool, debs_dir, force=force
    )

    stage = work_dir / stage_subdir
    overlay_stage = stage / "overlay"
    stage.mkdir(parents=True, exist_ok=True)
    overlay_stage.mkdir(parents=True, exist_ok=True)

    # Emit ordered `.deb` filenames (consumed by `bootstrap.sh` over VirtIO-fs),
    # unpacking `base-files` first so its `usrmerge` symlinks (`bin`/`sbin`/`lib`)
    # are established before any remaining packages extract.
    ordered_pkgs = sorted(closure_debs, key=lambda p: (0 if p == "base-files" else 1, p))
    pkg_filenames = [closure_debs[pkg].name for pkg in ordered_pkgs]
    (stage / "pkg.list").write_text("\n".join(pkg_filenames) + "\n", encoding="utf-8")

    # Stage kernel modules and udhcpc hook from the freshly assembled initramfs.
    src_mods = initramfs_root / "lib" / "modules"
    if src_mods.is_dir():
        shutil.copytree(src_mods, stage / "modules", dirs_exist_ok=True)
    udhcpc_dst = stage / "udhcpc.script"
    shutil.copyfile(initramfs_root / "etc" / "udhcpc.script", udhcpc_dst)
    udhcpc_dst.chmod(0o755)

    # Copy base CLI rootfs configs first, then apply optional desktop overlay.
    asset_layers = [ASSETS_DIR / "rootfs"]
    if overlay_dir is not None:
        asset_layers.append(overlay_dir)

    for layer in asset_layers:
        for src in layer.rglob("*"):
            if src.is_file():
                dst = overlay_stage / src.relative_to(layer)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                if src.stat().st_mode & 0o111:
                    dst.chmod(0o755)

    # Configure APT against the requested Debian mirror and suite.
    apt_dir = overlay_stage / "etc" / "apt"
    apt_dir.mkdir(parents=True, exist_ok=True)
    (apt_dir / "sources.list").write_text(
        f"deb {base_url} {debian_suite} main\n",
        encoding="utf-8",
    )

    bootstrap_sh = stage / "bootstrap.sh"
    bootstrap_sh.write_text(_DEBIAN_BOOTSTRAP_SCRIPT, encoding="utf-8")
    bootstrap_sh.chmod(0o755)

    print(
        f"==> Bootstrapping Debian {debian_suite} {image_name} "
        f"({size_mb} MiB) natively inside prism-rv + VirtIO-fs"
    )
    img_tmp = work_dir / image_name
    _create_zero_image(img_tmp, size_mb)

    cmd = build_prism_cmd(
        prism_bin=prism_bin,
        bios=resolved_bios,
        kernel=out_dir / "Image",
        initrd=out_dir / "initramfs.cpio.gz",
        cmdline="console=ttyS0 earlycon=sbi",
        ram_mb=512,
        smp=4,
        disk=img_tmp,
        net_mode=None,
        shares=[f"{debs_dir}:debs:ro", f"{stage}:stage:ro"],
        console="uart",
    )

    with PtyRunner(cmd) as runner:
        pos = runner.wait_for(b"\n# ", timeout=90.0)
        runner.send(
            "mkdir -p /stage && mount -t virtiofs stage /stage && "
            "sh /stage/bootstrap.sh && umount /stage && "
            "echo __ROOTFS''_OK__ || echo __ROOTFS''_FAIL__"
        )
        out_pos = runner.wait_for(b"__ROOTFS_", timeout=300.0, start_pos=pos)
        runner.wait_for(b"# ", timeout=30.0, start_pos=out_pos)
        if b"__ROOTFS_OK__" not in runner.buf[pos:]:
            tail = runner.buf[max(0, len(runner.buf) - 2500) :].decode(
                "utf-8", errors="replace"
            )
            raise RuntimeError(f"failed to bootstrap Debian {image_name}:\n{tail}")

        rc = runner.shutdown(timeout=20.0)
        if rc != 0:
            raise RuntimeError(
                f"guest exited with status {rc} while bootstrapping {image_name}"
            )

    return img_tmp


def _build_rootfs_ext4(
    work_dir: Path,
    out_dir: Path,
    debs_dir: Path,
    initramfs_root: Path,
    debian_index: dict[str, dict[str, str]],
    *,
    debian_mirror: str,
    debian_suite: str,
    rootfs_mb: int,
    force: bool,
    bios: Path | None,
) -> None:
    """Build minimal zero-systemd Debian Trixie CLI `rootfs.ext4`."""
    rootfs_tmp = _build_debian_base_ext4(
        work_dir,
        out_dir,
        debs_dir,
        initramfs_root,
        debian_index,
        image_name="rootfs.ext4",
        stage_subdir="rootfs_stage",
        overlay_dir=None,
        debian_mirror=debian_mirror,
        debian_suite=debian_suite,
        size_mb=rootfs_mb,
        force=force,
        bios=bios,
    )
    shutil.move(str(rootfs_tmp), str(out_dir / "rootfs.ext4"))


def _build_desktop_ext4(
    work_dir: Path,
    out_dir: Path,
    debs_dir: Path,
    initramfs_root: Path,
    debian_index: dict[str, dict[str, str]],
    *,
    debian_mirror: str,
    debian_suite: str,
    desktop_mb: int,
    force: bool,
    bios: Path | None,
) -> None:
    """Build standalone Debian Trixie X11/JWM `desktop.ext4` via native `apt-get`."""
    resolved_bios = resolve_bios(bios, out_dir)
    prism_bin = default_prism_bin()
    if resolved_bios is None or not resolved_bios.is_file():
        raise RuntimeError(
            "OpenSBI firmware not found (required to install Debian desktop packages inside prism-rv)"
        )
    if not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
        raise RuntimeError(
            f"prism-rv binary not found at '{prism_bin}' (build it first before fetch --desktop)"
        )

    desktop_tmp = _build_debian_base_ext4(
        work_dir,
        out_dir,
        debs_dir,
        initramfs_root,
        debian_index,
        image_name="desktop.ext4",
        stage_subdir="desktop_stage",
        overlay_dir=ASSETS_DIR / "desktop",
        debian_mirror=debian_mirror,
        debian_suite=debian_suite,
        size_mb=desktop_mb,
        force=force,
        bios=resolved_bios,
    )

    # Boot the freshly bootstrapped `desktop.ext4` headless inside `prism-rv` with
    # user-mode NAT networking to install the native riscv64 X11 + JWM packages.
    pkg_list = " ".join(DESKTOP_PACKAGES)
    print(
        f"==> Provisioning Debian {debian_suite} X11 + JWM desktop packages "
        f"inside prism-rv ({pkg_list})"
    )
    cmd = build_prism_cmd(
        prism_bin=prism_bin,
        bios=resolved_bios,
        kernel=out_dir / "Image",
        initrd=out_dir / "initramfs.cpio.gz",
        cmdline="console=ttyS0 earlycon=sbi root=/dev/vda",
        ram_mb=512,
        smp=4,
        disk=desktop_tmp,
        net_mode="user",
        console="uart",
    )

    with PtyRunner(cmd) as runner:
        pos = runner.wait_for(b"prism-rv:~# ", timeout=60.0)
        runner.send(
            "printf '#!/bin/sh\\nexit 101\\n' >/usr/sbin/policy-rc.d && "
            "chmod 0755 /usr/sbin/policy-rc.d && "
            "DEBIAN_FRONTEND=noninteractive apt-get update && "
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends {pkg_list} && "
            "rm -f /usr/sbin/policy-rc.d && "
            "apt-get clean && rm -rf /var/lib/apt/lists/* && "
            "(command -v fc-cache >/dev/null 2>&1 && fc-cache -f || true) && "
            "ln -sf /usr/bin/busybox /usr/sbin/init && "
            "test -x /usr/bin/Xorg && test -x /usr/bin/jwm && "
            "sync && echo __DESKTOP''_OK__ || echo __DESKTOP''_FAIL__"
        )
        out_pos = runner.wait_for(b"__DESKTOP_", timeout=600.0, start_pos=pos)
        runner.wait_for(b"# ", timeout=30.0, start_pos=out_pos)
        if b"__DESKTOP_OK__" not in runner.buf[pos:]:
            tail = runner.buf[max(0, len(runner.buf) - 2500) :].decode(
                "utf-8", errors="replace"
            )
            raise RuntimeError(f"failed to install desktop packages in guest:\n{tail}")

        rc = runner.shutdown(timeout=20.0)
        if rc != 0:
            raise RuntimeError(
                f"guest exited with status {rc} after provisioning desktop.ext4"
            )

    shutil.move(str(desktop_tmp), str(out_dir / "desktop.ext4"))


def run_fetch(
    *,
    out_dir: Path,
    debian_mirror: str = DEFAULT_DEBIAN_MIRROR,
    debian_suite: str = DEFAULT_DEBIAN_SUITE,
    disk_mb: int = 8,
    rootfs: bool = False,
    rootfs_mb: int = 512,
    desktop: bool = False,
    desktop_mb: int = 1024,
    bios: Path | None = None,
    rebuild_initramfs: bool = False,
    force: bool = False,
) -> int:
    """Execute the full Debian Trixie Linux artifact download & assembly pipeline."""
    required_tools = (
        ["ar", "tar", "cpio"]
        if (rebuild_initramfs and not rootfs and not desktop)
        else ["curl", "ar", "tar", "cpio"]
    )
    for tool in required_tools:
        if not shutil.which(tool):
            print(f"error: required tool '{tool}' not found in PATH.", file=sys.stderr)
            return 1

    base_ready = all(
        (out_dir / f).is_file() for f in ("Image", "initramfs.cpio.gz", "disk.ext4")
    )
    if (
        not force
        and not rebuild_initramfs
        and base_ready
        and (not rootfs or (out_dir / "rootfs.ext4").is_file())
        and (not desktop or (out_dir / "desktop.ext4").is_file())
    ):
        print(
            f"==> Linux artifacts already present in {out_dir} "
            "(pass --rebuild-initramfs or --force to rebuild)."
        )
        return 0

    debs_dir = out_dir / "debs"
    out_dir.mkdir(parents=True, exist_ok=True)
    debs_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="prism-rv-fetch-linux.") as td:
        work_dir = Path(td)
        debs, debian_index = _resolve_debs(
            debs_dir,
            work_dir,
            debian_mirror,
            debian_suite,
            rebuild_initramfs=rebuild_initramfs,
            force=force,
        )
        initramfs_root = _assemble_kernel_and_initramfs(debs, work_dir, out_dir)

        need_disk = force or not (out_dir / "disk.ext4").is_file()
        need_rootfs = rootfs and (force or not (out_dir / "rootfs.ext4").is_file())
        need_desktop = desktop and (force or not (out_dir / "desktop.ext4").is_file())

        if (
            rebuild_initramfs
            and not force
            and not need_rootfs
            and not need_desktop
            and not need_disk
        ):
            print(f"==> Preserving existing {out_dir / 'disk.ext4'}")
        else:
            host_mke2fs = find_host_mke2fs()
            if need_disk:
                _build_disk_ext4(work_dir, out_dir, disk_mb, host_mke2fs, bios)
            if (need_rootfs or need_desktop) and debian_index is None:
                debian_index = _fetch_debian_index(
                    work_dir, debian_mirror, debian_suite
                )
            if need_rootfs:
                assert debian_index is not None
                _build_rootfs_ext4(
                    work_dir,
                    out_dir,
                    debs_dir,
                    initramfs_root,
                    debian_index,
                    debian_mirror=debian_mirror,
                    debian_suite=debian_suite,
                    rootfs_mb=rootfs_mb,
                    force=force,
                    bios=bios,
                )
            if need_desktop:
                assert debian_index is not None
                _build_desktop_ext4(
                    work_dir,
                    out_dir,
                    debs_dir,
                    initramfs_root,
                    debian_index,
                    debian_mirror=debian_mirror,
                    debian_suite=debian_suite,
                    desktop_mb=desktop_mb,
                    force=force,
                    bios=bios,
                )

    print("==> Ready:")
    for name in ("Image", "initramfs.cpio.gz", "disk.ext4", "rootfs.ext4", "desktop.ext4"):
        p = out_dir / name
        if p.is_file():
            print(f"  {p} ({p.stat().st_size / (1024 * 1024):.1f} MiB)")
    if (out_dir / "desktop.ext4").is_file():
        print(
            "==> Launch graphical Debian Trixie X11/JWM desktop with: "
            "./scripts/linux.py run --desktop --vnc 5900,password=prism"
        )
    if (out_dir / "rootfs.ext4").is_file():
        print(
            "==> Launch persistent Debian Trixie rootfs with: "
            "./scripts/linux.py run --rootfs"
        )
    print("==> Launch interactive Linux (virt) with: ./scripts/linux.py run")
    print(
        "==> Launch interactive Linux (sifive_u) with: "
        "./scripts/linux.py run --machine sifive_u --smp 3"
    )
    return 0


def add_fetch_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "fetch",
        help="Download & assemble Debian Trixie 6.12 multi-board Linux + ext4 images.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=default_linux_dir(prefer_existing=False),
        help="Output directory (default: tmp/linux).",
    )
    p.add_argument(
        "--debian-mirror",
        default=DEFAULT_DEBIAN_MIRROR,
        help="Debian mirror base URL (default: https://deb.debian.org/debian).",
    )
    p.add_argument(
        "--debian-suite",
        default=DEFAULT_DEBIAN_SUITE,
        help="Debian suite for kernel, initramfs, and ext4 rootfs images (default: trixie).",
    )
    p.add_argument(
        "--disk-mb", type=int, default=8, help="Size of disk.ext4 in MiB (default: 8)."
    )
    p.add_argument(
        "--rootfs",
        action="store_true",
        help="Also build persistent CLI Debian Trixie rootfs.ext4 (zero systemd).",
    )
    p.add_argument(
        "--rootfs-mb",
        type=int,
        default=512,
        help="Size of rootfs.ext4 in MiB (default: 512).",
    )
    p.add_argument(
        "--desktop",
        action="store_true",
        help="Also build standalone graphical Debian Trixie X11 + JWM desktop.ext4.",
    )
    p.add_argument(
        "--desktop-mb",
        type=int,
        default=1024,
        help="Size of desktop.ext4 in MiB (default: 1024).",
    )
    p.add_argument(
        "--bios", type=Path, help="OpenSBI firmware for guest ext4 self-bootstrap."
    )
    p.add_argument(
        "--rebuild-initramfs",
        action="store_true",
        help="Rebuild initramfs offline from cached Debian .debs.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-download packages and rebuild all artifacts.",
    )
    p.set_defaults(handler=cmd_fetch)


def cmd_fetch(args: argparse.Namespace) -> int:
    try:
        return run_fetch(
            out_dir=args.out_dir,
            debian_mirror=args.debian_mirror,
            debian_suite=args.debian_suite,
            disk_mb=args.disk_mb,
            rootfs=args.rootfs,
            rootfs_mb=args.rootfs_mb,
            desktop=args.desktop,
            desktop_mb=args.desktop_mb,
            bios=args.bios,
            rebuild_initramfs=args.rebuild_initramfs,
            force=args.force,
        )
    except (RuntimeError, subprocess.CalledProcessError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
