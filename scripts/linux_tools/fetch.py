"""Download & assemble upstream Alpine RISC-V Linux + BusyBox + ext4 images.

The default pipeline targets QEMU `virt` using lightweight Alpine Linux
(`linux-lts`, `alpine-minirootfs`, and `apk` for `--rootfs`/`--desktop`) with
hardware-driven `modalias` + BusyBox `modprobe` module coldplug.

Pass `--sifive` to additionally assemble `Image-sifive` and
`initramfs-sifive.cpio.gz` from Debian Trixie's `linux-image-6.12.*-riscv64`
kernel (which enables `CONFIG_ARCH_SIFIVE` and `CONFIG_SERIAL_SIFIVE`,
disabled in Alpine's `linux-lts`) for `--machine sifive_u`.
"""

from __future__ import annotations

import argparse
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
    DEFAULT_ARM64_CMDLINE,
    DEFAULT_CMDLINE,
    PtyRunner,
    build_prism_cmd,
    build_qemu_cmd,
    default_linux_dir,
    default_prism_bin,
    resolve_bios,
)

DEFAULT_MIRROR = os.environ.get(
    "ALPINE_MIRROR", "https://dl-cdn.alpinelinux.org/alpine"
)
DEFAULT_BRANCH = os.environ.get("ALPINE_BRANCH", "v3.21")

DEFAULT_DEBIAN_MIRROR = os.environ.get(
    "DEBIAN_MIRROR", "https://deb.debian.org/debian"
)
DEFAULT_DEBIAN_SUITE = os.environ.get("DEBIAN_SUITE", "trixie")

ALPINE_PACKAGES = (
    "linux-lts",
    "busybox-static",
    "musl",
    "e2fsprogs",
    "e2fsprogs-libs",
    "libblkid",
    "libuuid",
    "libcom_err",
    "libeconf",
)

# Root feature modules for `virt` resolved automatically via `modules.dep`,
# `modules.softdep`, `modules.alias`, and `modules.builtin` (built-in drivers
# are skipped cleanly).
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
)

# Feature modules for `sifive_u` (`macb` GEM Ethernet, `spi_sifive` + `spi_nor`
# QSPI0 NOR Flash + `mmc_spi`/`mmc_block` QSPI2 SD card, `pwm_sifive`, `ext4`,
# and `af_packet`), loaded on demand via `modalias`/`modprobe`.
SIFIVE_KERNEL_MODULES = (
    "ext4",
    "crc32c",
    "af_packet",
    "sifive",
    "gpio_sifive",
    "macb",
    "spi_sifive",
    "spi_nor",
    "mmc_spi",
    "of_mmc_spi",
    "mmc_block",
    "pwm_sifive",
)

_KERNEL_PKG_RE = re.compile(r"^linux-image-6\.12\.[0-9]+(?:\+deb[0-9]+)?-riscv64$")

# Lightweight X11 + JWM desktop stack installed natively into `desktop.ext4`
# via Alpine `main` + `community` (`riscv64`) repositories.
DESKTOP_PACKAGES = (
    "xorg-server",
    "xinit",
    "xf86-input-evdev",
    "jwm",
    "xterm",
    "font-dejavu",
    "xsetroot",
    "xeyes",
    "xclock",
    "xcalc",
    "pcmanfm",
    "alsa-utils",
)

_HOST_MKE2FS_CANDIDATES = (
    "mke2fs",
    "/opt/homebrew/opt/e2fsprogs/sbin/mke2fs",
    "/usr/local/opt/e2fsprogs/sbin/mke2fs",
    "/sbin/mke2fs",
)

_ALPINE_METADATA_PATTERNS = (
    ".SIGN.*",
    ".PKGINFO",
    ".pre-install",
    ".post-install",
    ".pre-upgrade",
    ".post-upgrade",
    ".trigger",
)


def parse_apkindex(index_text: str, wanted: tuple[str, ...]) -> dict[str, str]:
    """Resolve `pkg -> '<pkg>-<ver>.apk'` from an Alpine `APKINDEX` file."""
    versions: dict[str, str] = {}
    cur_pkg: str | None = None
    cur_ver: str | None = None

    for raw in index_text.splitlines():
        if not raw:
            if cur_pkg and cur_ver:
                versions[cur_pkg] = cur_ver
            cur_pkg = cur_ver = None
        elif raw.startswith("P:"):
            cur_pkg = raw[2:]
        elif raw.startswith("V:"):
            cur_ver = raw[2:]
    if cur_pkg and cur_ver:
        versions[cur_pkg] = cur_ver

    missing = [pkg for pkg in wanted if pkg not in versions]
    if missing:
        raise RuntimeError(f"packages missing from APKINDEX: {missing}")

    return {pkg: f"{pkg}-{versions[pkg]}.apk" for pkg in wanted}


def parse_minirootfs_filename(yaml_text: str) -> str:
    """Extract the `alpine-minirootfs-*.tar.gz` filename from `latest-releases.yaml`."""
    for line in yaml_text.splitlines():
        stripped = line.strip()
        if (
            stripped.startswith("file:")
            and "alpine-minirootfs-" in stripped
            and stripped.endswith(".tar.gz")
        ):
            return stripped.split(":", 1)[1].strip()
    raise RuntimeError("alpine-minirootfs tarball not found in latest-releases.yaml")


def parse_debian_kernel_package(index_text: str) -> str:
    """Resolve the active Debian 6.12 `riscv64` kernel `.deb` pool path.

    Prefers the version pinned by meta-package `linux-image-riscv64` and falls
    back to the highest matching `linux-image-6.12.*-riscv64` stanza.
    """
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

    meta = entries.get("linux-image-riscv64")
    if meta and "Depends" in meta:
        for dep in meta["Depends"].split(","):
            cand = dep.strip().split()[0]
            if _KERNEL_PKG_RE.match(cand) and cand in entries:
                return entries[cand]["Filename"]

    kernel_candidates = [pkg for pkg in entries if _KERNEL_PKG_RE.match(pkg)]
    if not kernel_candidates:
        raise RuntimeError(
            "no linux-image-6.12.*-riscv64 package found in Debian Packages index"
        )
    kernel_candidates.sort(
        key=lambda p: tuple(int(tok) for tok in re.findall(r"\d+", p))
    )
    return entries[kernel_candidates[-1]]["Filename"]


def find_host_mke2fs() -> str | None:
    """Return path to host `mke2fs` if installed, else `None`."""
    for candidate in _HOST_MKE2FS_CANDIDATES:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _download(url: str, dest: Path) -> None:
    """Atomically download `url` to `dest` via `curl` with retries."""
    part = dest.with_name(dest.name + ".part")
    subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(part), url], check=True)
    os.replace(part, dest)


def _extract_apk(apk: Path, dest_dir: Path) -> None:
    """Extract an Alpine APK (concatenated gzip streams may emit harmless tar warnings)."""
    subprocess.run(
        ["tar", "-xzf", str(apk), "-C", str(dest_dir)],
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _extract_deb(deb: Path, dest_dir: Path, scratch_dir: Path) -> None:
    """Extract a Debian `.deb` archive via POSIX `ar x` and `tar -xf`."""
    ar_stage = scratch_dir / f"deb_{deb.stem}"
    ar_stage.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ar", "x", str(deb)], cwd=ar_stage, check=True)
    data_tars = sorted(ar_stage.glob("data.tar*"))
    if not data_tars:
        raise RuntimeError(f"data.tar.* not found inside Debian package '{deb}'")
    subprocess.run(["tar", "-xf", str(data_tars[0]), "-C", str(dest_dir)], check=True)


def _decompress_or_copy(src: Path, dst: Path) -> None:
    """Unpack gzip or Linux EFI zboot (`zimg`) kernel images to `dst`, or copy verbatim."""
    raw_hdr = src.read_bytes()[:64]
    if raw_hdr[:2] == b"\x1f\x8b":
        with gzip.open(src, "rb") as src_f, dst.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
    elif len(raw_hdr) >= 0x20 and raw_hdr[4:8] == b"zimg":
        payload_off, payload_size = struct.unpack_from("<II", raw_hdr, 0x08)
        comp = raw_hdr[0x18:0x20].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        raw = src.read_bytes()
        payload = raw[payload_off : payload_off + payload_size]
        if comp == "gzip":
            dst.write_bytes(gzip.decompress(payload))
        elif comp in ("", "none"):
            dst.write_bytes(payload)
        else:
            raise RuntimeError(f"unsupported Linux EFI zboot compression '{comp}' in {src}")
    else:
        shutil.copyfile(src, dst)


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
      1. `modules.dep`, `modules.softdep`, and `modules.alias` when present
         (Alpine `linux-lts`), or
      2. ELF64 `.modinfo` sections directly from `.ko`/`.ko.xz`/`.ko.gz` files
         (Debian `linux-image-*.deb`, which runs `depmod` only during `postinst`).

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
                            alias_map.setdefault(
                                normalize_mod_name(alias_key), []
                            ).append(target_norm)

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
                    alias_to_norm.setdefault(normalize_mod_name(alias_key), []).append(
                        norm
                    )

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
                    targets = (
                        [pre_norm]
                        if pre_norm in ko_files
                        else alias_to_norm.get(pre_norm, [])
                    )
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


def _locate_modules_version_dir(kernel_stage: Path) -> Path:
    """Find `{usr/,}lib/modules/<kver>/` inside an extracted kernel package."""
    candidates = sorted(
        p
        for base in (
            kernel_stage / "usr" / "lib" / "modules",
            kernel_stage / "lib" / "modules",
        )
        if base.is_dir()
        for p in base.iterdir()
        if p.is_dir()
        and (
            (p / "modules.dep").is_file()
            or (p / "modules.builtin").is_file()
            or (p / "modules.order").is_file()
        )
    )
    if not candidates:
        raise RuntimeError(
            f"failed to locate kernel modules directory under {kernel_stage}"
        )
    return candidates[0]


def _extract_alpine_busybox(bb_apk: Path, work_dir: Path, dst: Path) -> None:
    """Extract the static BusyBox binary from Alpine `busybox-static` APK."""
    bb_stage = work_dir / "busybox_stage"
    if bb_stage.exists():
        shutil.rmtree(bb_stage)
    bb_stage.mkdir()
    _extract_apk(bb_apk, bb_stage)
    bb_src = bb_stage / "bin" / "busybox.static"
    if not bb_src.is_file():
        bb_src = bb_stage / "bin" / "busybox"
    if not bb_src.is_file():
        raise RuntimeError(f"busybox binary not found in {bb_apk}")
    shutil.copyfile(bb_src, dst)
    dst.chmod(0o755)


def _resolve_apks(
    apks_dir: Path,
    work_dir: Path,
    repo_url: str,
    *,
    rebuild_initramfs: bool,
    force: bool,
) -> dict[str, Path]:
    """Download or locate cached Alpine APKs for every required package."""
    resolved: dict[str, Path] = {}

    if rebuild_initramfs and not force:
        print(f"==> Rebuilding Alpine initramfs offline from cached APKs in {apks_dir}")
        for pkg in ALPINE_PACKAGES:
            matches = sorted(
                apks_dir.glob(f"{pkg}-[0-9]*.apk"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not matches:
                raise RuntimeError(
                    f"cached APK for '{pkg}' not found in {apks_dir} "
                    "(run without --rebuild-initramfs to download)"
                )
            print(f"  -> Using cached {matches[0].name}")
            resolved[pkg] = matches[0]
        return resolved

    print(f"==> Fetching Alpine APKINDEX from {repo_url}")
    index_tar = work_dir / "APKINDEX.tar.gz"
    _download(f"{repo_url}/APKINDEX.tar.gz", index_tar)
    subprocess.run(
        ["tar", "-xzf", str(index_tar), "-C", str(work_dir), "APKINDEX"], check=True
    )
    filenames = parse_apkindex(
        (work_dir / "APKINDEX").read_text(encoding="utf-8", errors="replace"),
        ALPINE_PACKAGES,
    )

    for pkg, filename in filenames.items():
        dest = apks_dir / filename
        if force or not dest.is_file():
            print(f"  -> Downloading {filename}")
            _download(f"{repo_url}/{filename}", dest)
        else:
            print(f"  -> Using cached {filename}")
        resolved[pkg] = dest
    return resolved


def _resolve_sifive_kernel_deb(
    debs_dir: Path,
    work_dir: Path,
    debian_mirror: str,
    debian_suite: str,
    *,
    rebuild_initramfs: bool,
    force: bool,
) -> Path:
    """Download or locate the cached Debian 6.12 kernel `.deb` for `sifive_u`."""
    if rebuild_initramfs and not force:
        matches = sorted(
            debs_dir.glob("linux-image-6.12.*-riscv64_*.deb"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            print(f"  -> Using cached {matches[0].name} for sifive_u")
            return matches[0]

    base_url = debian_mirror.rstrip("/")
    index_url = f"{base_url}/dists/{debian_suite}/main/binary-riscv64/Packages.gz"
    print(
        f"==> Fetching Debian {debian_suite} (riscv64) kernel index for sifive_u from {index_url}"
    )
    packages_gz = work_dir / "Packages.gz"
    _download(index_url, packages_gz)
    with gzip.open(packages_gz, "rt", encoding="utf-8", errors="replace") as f:
        index_text = f.read()

    rel_pool_path = parse_debian_kernel_package(index_text)
    filename = Path(rel_pool_path).name
    dest = debs_dir / filename
    if force or not dest.is_file():
        print(f"  -> Downloading {filename}")
        _download(f"{base_url}/{rel_pool_path}", dest)
    else:
        print(f"  -> Using cached {filename}")
    return dest


def _assemble_alpine_kernel_and_initramfs(
    apks: dict[str, Path], work_dir: Path, out_dir: Path
) -> Path:
    """Extract Alpine `Image`, indexed VirtIO modules, BusyBox, and `initramfs.cpio.gz`."""
    print("==> Extracting Alpine linux-lts kernel Image and resolving modules")
    kernel_stage = work_dir / "kernel"
    initramfs_root = work_dir / "initramfs_root"
    kernel_stage.mkdir()

    for sub in (
        "bin",
        "dev",
        "etc",
        "lib/modules",
        "mnt",
        "mnt/host",
        "newroot",
        "proc",
        "sbin",
        "sys",
        "tmp",
    ):
        (initramfs_root / sub).mkdir(parents=True, exist_ok=True)
    (initramfs_root / "tmp").chmod(0o1777)

    _extract_apk(apks["linux-lts"], kernel_stage)
    vmlinuz = kernel_stage / "boot" / "vmlinuz-lts"
    if not vmlinuz.is_file():
        raise RuntimeError(
            f"failed to extract boot/vmlinuz-lts from {apks['linux-lts']}"
        )
    # Alpine ships `vmlinuz-lts` as gzipped `Image.gz`; OpenSBI expects raw `Image`.
    _decompress_or_copy(vmlinuz, out_dir / "Image")

    modules_dir = _locate_modules_version_dir(kernel_stage)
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
    _extract_alpine_busybox(
        apks["busybox-static"], work_dir, initramfs_root / "bin" / "busybox"
    )

    for pkg, apk_path in apks.items():
        if pkg not in ("linux-lts", "busybox-static"):
            _extract_apk(apk_path, initramfs_root)

    for pattern in _ALPINE_METADATA_PATTERNS:
        for meta in initramfs_root.glob(pattern):
            meta.unlink(missing_ok=True)

    # Copy guest init + udhcpc script from `scripts/linux_assets/initramfs/`.
    init_assets = ASSETS_DIR / "initramfs"
    for rel in ("init", "etc/udhcpc.script"):
        dst = initramfs_root / rel
        shutil.copyfile(init_assets / rel, dst)
        dst.chmod(0o755)

    _pack_initramfs(initramfs_root, out_dir / "initramfs.cpio.gz")
    return initramfs_root


def _assemble_sifive_kernel_and_initramfs(
    kernel_deb: Path,
    apks: dict[str, Path],
    work_dir: Path,
    out_dir: Path,
) -> None:
    """Extract Debian 6.12 `Image-sifive` and assemble `initramfs-sifive.cpio.gz`."""
    print("==> Extracting Debian 6.12 kernel Image-sifive for sifive_u")
    kernel_stage = work_dir / "sifive_kernel"
    initramfs_root = work_dir / "sifive_initramfs_root"
    deb_scratch = work_dir / "sifive_deb_scratch"
    kernel_stage.mkdir()
    deb_scratch.mkdir()

    for sub in (
        "bin",
        "dev",
        "etc",
        "lib/modules",
        "mnt",
        "newroot",
        "proc",
        "sbin",
        "sys",
        "tmp",
    ):
        (initramfs_root / sub).mkdir(parents=True, exist_ok=True)
    (initramfs_root / "tmp").chmod(0o1777)

    _extract_deb(kernel_deb, kernel_stage, deb_scratch)
    boot_dir = kernel_stage / "boot"
    kernel_candidates = sorted(boot_dir.glob("vmlinuz-6.12.*")) + sorted(
        boot_dir.glob("vmlinux-6.12.*")
    )
    if not kernel_candidates:
        raise RuntimeError(f"failed to locate boot/vmlinuz-6.12.* inside {kernel_deb}")
    _decompress_or_copy(kernel_candidates[0], out_dir / "Image-sifive")

    modules_dir = _locate_modules_version_dir(kernel_stage)
    ordered_modules = resolve_kernel_modules(modules_dir, SIFIVE_KERNEL_MODULES)
    kver = modules_dir.name
    mod_count = write_modprobe_index(
        initramfs_root / "lib" / "modules" / kver, ordered_modules
    )
    print(
        f"  -> Indexed {mod_count} loadable sifive_u module(s) under /lib/modules/{kver}"
    )

    print("==> Assembling initramfs-sifive.cpio.gz")
    _extract_alpine_busybox(
        apks["busybox-static"], work_dir, initramfs_root / "bin" / "busybox"
    )
    for pkg, apk_path in apks.items():
        if pkg not in ("linux-lts", "busybox-static"):
            _extract_apk(apk_path, initramfs_root)
    for pattern in _ALPINE_METADATA_PATTERNS:
        for meta in initramfs_root.glob(pattern):
            meta.unlink(missing_ok=True)

    init_assets = ASSETS_DIR / "initramfs"
    for rel in ("init", "etc/udhcpc.script"):
        dst = initramfs_root / rel
        shutil.copyfile(init_assets / rel, dst)
        dst.chmod(0o755)

    _pack_initramfs(initramfs_root, out_dir / "initramfs-sifive.cpio.gz")


def _build_disk_ext4(
    work_dir: Path,
    out_dir: Path,
    disk_mb: int,
    host_mke2fs: str | None,
    bios: Path | None,
    *,
    arch: str = "riscv64",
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
        resolved_bios = resolve_bios(bios, out_dir) if arch == "riscv64" else None
        if arch == "riscv64" and (resolved_bios is None or not resolved_bios.is_file()):
            raise RuntimeError(
                "neither host mke2fs nor OpenSBI BIOS found to format disk.ext4; "
                "install e2fsprogs or pass --bios <fw_dynamic.bin>"
            )

        qemu_bin = "qemu-system-aarch64" if arch == "aarch64" else "qemu-system-riscv64"
        prism_bin = default_prism_bin()
        if prism_bin.is_file() and os.access(prism_bin, os.X_OK):
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                arch=arch,
                bios=resolved_bios,
                kernel=out_dir / "Image",
                initrd=out_dir / "initramfs.cpio.gz",
                disk=disk_tmp,
                net_mode=None,
            )
            print(f"  -> Formatting disk.ext4 via guest Linux ({arch}) in prism")
        elif shutil.which(qemu_bin):
            cmd = build_qemu_cmd(
                arch=arch,
                bios=resolved_bios,
                kernel=out_dir / "Image",
                initrd=out_dir / "initramfs.cpio.gz",
                disk=disk_tmp,
                enable_net=False,
            )
            print(f"  -> Formatting disk.ext4 via guest Linux ({arch}) in {qemu_bin}")
        else:
            raise RuntimeError(
                "build prism or install e2fsprogs to format disk.ext4"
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


def _stage_and_format_alpine_image(
    work_dir: Path,
    out_dir: Path,
    apks_dir: Path,
    initramfs_root: Path,
    *,
    arch: str = "riscv64",
    image_name: str,
    stage_subdir: str,
    overlay_dir: Path | None,
    enable_community_repo: bool,
    mirror: str,
    branch: str,
    size_mb: int,
    force: bool,
    host_mke2fs: str | None,
    bios: Path | None,
) -> Path:
    """Download Alpine minirootfs, overlay guest configs, and build an ext4 image."""
    releases_url = f"{mirror.rstrip('/')}/{branch}/releases/{arch}"
    print(
        f"==> Resolving official Alpine {branch} ({arch}) minirootfs from {releases_url}"
    )
    latest_yaml = work_dir / f"latest-releases-{stage_subdir}.yaml"
    _download(f"{releases_url}/latest-releases.yaml", latest_yaml)
    tar_name = parse_minirootfs_filename(
        latest_yaml.read_text(encoding="utf-8", errors="replace")
    )

    minirootfs_tar = apks_dir / tar_name
    if force or not minirootfs_tar.is_file():
        print(f"  -> Downloading {tar_name}")
        _download(f"{releases_url}/{tar_name}", minirootfs_tar)
    else:
        print(f"  -> Using cached {tar_name}")

    print(
        f"==> Staging persistent Alpine image ({size_mb} MiB -> {out_dir / image_name})"
    )
    stage = work_dir / stage_subdir
    stage.mkdir()
    subprocess.run(["tar", "-xzf", str(minirootfs_tar), "-C", str(stage)], check=True)
    for sub in ("lib/modules", "etc/init.d", "mnt/host", "run", "dev/pts", "var/log"):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    (stage / "tmp").chmod(0o1777)

    src_mods = initramfs_root / "lib" / "modules"
    dst_mods = stage / "lib" / "modules"
    if src_mods.is_dir():
        shutil.copytree(src_mods, dst_mods, dirs_exist_ok=True)
    udhcpc_dst = stage / "etc" / "udhcpc.script"
    shutil.copyfile(initramfs_root / "etc" / "udhcpc.script", udhcpc_dst)
    udhcpc_dst.chmod(0o755)

    # Copy base CLI rootfs configs first, then apply optional desktop overlay.
    asset_layers = [ASSETS_DIR / "rootfs"]
    if overlay_dir is not None:
        asset_layers.append(overlay_dir)

    for layer in asset_layers:
        for src in layer.rglob("*"):
            if src.is_file():
                dst = stage / src.relative_to(layer)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                if src.stat().st_mode & 0o111:
                    dst.chmod(0o755)

    if enable_community_repo:
        base_mirror = mirror.rstrip("/")
        repos_text = (
            f"{base_mirror}/{branch}/main\n"
            f"{base_mirror}/{branch}/community\n"
        )
        (stage / "etc" / "apk" / "repositories").write_text(
            repos_text, encoding="utf-8"
        )

    img_tmp = work_dir / image_name
    _create_zero_image(img_tmp, size_mb)

    if host_mke2fs:
        subprocess.run(
            [host_mke2fs, "-q", "-t", "ext4", "-d", str(stage), "-F", str(img_tmp)],
            check=True,
        )
    else:
        resolved_bios = resolve_bios(bios, out_dir) if arch == "riscv64" else None
        prism_bin = default_prism_bin()
        if (arch == "riscv64" and (resolved_bios is None or not resolved_bios.is_file())) or not (
            prism_bin.is_file() and os.access(prism_bin, os.X_OK)
        ):
            raise RuntimeError(
                "host mke2fs not found and prism/firmware unavailable for VirtIO-fs rootfs bootstrap"
            )

        print(f"  -> Formatting and populating {image_name} via prism + VirtIO-fs")
        cmd = build_prism_cmd(
            prism_bin=prism_bin,
            arch=arch,
            bios=resolved_bios,
            kernel=out_dir / "Image",
            initrd=out_dir / "initramfs.cpio.gz",
            disk=img_tmp,
            net_mode=None,
            shares=[f"{stage}:stage:ro"],
        )
        with PtyRunner(cmd) as runner:
            pos = runner.wait_for(b"\n# ", timeout=90.0)
            runner.send(
                "mke2fs -q -t ext4 -F /dev/vda && "
                "mount -t ext4 /dev/vda /mnt && "
                "mkdir -p /stage && mount -t virtiofs stage /stage && "
                "cp -a /stage/. /mnt/ && "
                "sync && umount /stage && umount /mnt && "
                "echo __ROOTFS''_OK__ || echo __ROOTFS''_FAIL__"
            )
            runner.wait_for(b"\n__ROOTFS_OK__", timeout=120.0, start_pos=pos)
            rc = runner.shutdown(timeout=15.0)
            if rc != 0:
                raise RuntimeError(
                    f"guest exited with status {rc} while building {image_name}"
                )

    return img_tmp


def _build_rootfs_ext4(
    work_dir: Path,
    out_dir: Path,
    apks_dir: Path,
    initramfs_root: Path,
    *,
    arch: str = "riscv64",
    mirror: str,
    branch: str,
    rootfs_mb: int,
    force: bool,
    host_mke2fs: str | None,
    bios: Path | None,
) -> None:
    """Download Alpine minirootfs and assemble minimal CLI `rootfs.ext4`."""
    rootfs_tmp = _stage_and_format_alpine_image(
        work_dir,
        out_dir,
        apks_dir,
        initramfs_root,
        arch=arch,
        image_name="rootfs.ext4",
        stage_subdir="rootfs_stage",
        overlay_dir=None,
        enable_community_repo=False,
        mirror=mirror,
        branch=branch,
        size_mb=rootfs_mb,
        force=force,
        host_mke2fs=host_mke2fs,
        bios=bios,
    )
    shutil.move(str(rootfs_tmp), str(out_dir / "rootfs.ext4"))


def _build_desktop_ext4(
    work_dir: Path,
    out_dir: Path,
    apks_dir: Path,
    initramfs_root: Path,
    *,
    arch: str = "riscv64",
    mirror: str,
    branch: str,
    desktop_mb: int,
    force: bool,
    host_mke2fs: str | None,
    bios: Path | None,
) -> None:
    """Build standalone Alpine X11/JWM graphical `desktop.ext4` via native `apk add`."""
    resolved_bios = resolve_bios(bios, out_dir) if arch == "riscv64" else None
    prism_bin = default_prism_bin()
    if arch == "riscv64" and (resolved_bios is None or not resolved_bios.is_file()):
        raise RuntimeError(
            "OpenSBI firmware not found (required to install Alpine desktop packages inside prism)"
        )
    if not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
        raise RuntimeError(
            f"prism binary not found at '{prism_bin}' (build it first before fetch --desktop)"
        )

    desktop_tmp = _stage_and_format_alpine_image(
        work_dir,
        out_dir,
        apks_dir,
        initramfs_root,
        arch=arch,
        image_name="desktop.ext4",
        stage_subdir="desktop_stage",
        overlay_dir=ASSETS_DIR / "desktop",
        enable_community_repo=True,
        mirror=mirror,
        branch=branch,
        size_mb=desktop_mb,
        force=force,
        host_mke2fs=host_mke2fs,
        bios=resolved_bios,
    )

    # Boot the freshly staged `desktop.ext4` headless inside `prism` with
    # user-mode NAT networking to install the native X11 + JWM packages.
    pkg_list = " ".join(DESKTOP_PACKAGES)
    print(f"==> Provisioning Alpine X11 + JWM desktop packages inside prism ({pkg_list})")
    base_cmdline = DEFAULT_ARM64_CMDLINE if arch == "aarch64" else DEFAULT_CMDLINE
    cmd = build_prism_cmd(
        prism_bin=prism_bin,
        arch=arch,
        bios=resolved_bios,
        kernel=out_dir / "Image",
        initrd=out_dir / "initramfs.cpio.gz",
        cmdline=f"{base_cmdline} root=/dev/vda",
        ram_mb=512,
        smp=4,
        disk=desktop_tmp,
        net_mode="user",
        console="uart",
    )

    with PtyRunner(cmd) as runner:
        pos = runner.wait_for(b"prism:~# ", timeout=60.0)
        runner.send(
            f"apk update && apk add --no-cache {pkg_list} && "
            "fc-cache -f && "
            "test -x /usr/bin/Xorg && test -x /usr/bin/jwm && "
            "sync && echo __DESKTOP''_OK__ || echo __DESKTOP''_FAIL__"
        )
        out_pos = runner.wait_for(b"__DESKTOP_", timeout=360.0, start_pos=pos)
        runner.wait_for(b"# ", timeout=30.0, start_pos=out_pos)
        if b"__DESKTOP_OK__" not in runner.buf[pos:]:
            tail = runner.buf[max(0, len(runner.buf) - 2000) :].decode(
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
    arch: str = "riscv64",
    out_dir: Path | None = None,
    mirror: str = DEFAULT_MIRROR,
    branch: str = DEFAULT_BRANCH,
    debian_mirror: str = DEFAULT_DEBIAN_MIRROR,
    debian_suite: str = DEFAULT_DEBIAN_SUITE,
    disk_mb: int = 8,
    rootfs: bool = False,
    rootfs_mb: int = 256,
    desktop: bool = False,
    desktop_mb: int = 512,
    sifive: bool = False,
    bios: Path | None = None,
    rebuild_initramfs: bool = False,
    force: bool = False,
) -> int:
    """Execute the Linux artifact download & image assembly pipeline."""
    if arch == "aarch64" and sifive:
        print("error: --sifive is only supported for --arch riscv64.", file=sys.stderr)
        return 1
    if out_dir is None:
        out_dir = default_linux_dir(prefer_existing=False, arch=arch)
    required_tools = ["tar", "cpio"]
    if not rebuild_initramfs:
        required_tools.append("curl")
    if sifive:
        required_tools.append("ar")
    for tool in required_tools:
        if not shutil.which(tool):
            print(f"error: required tool '{tool}' not found in PATH.", file=sys.stderr)
            return 1

    base_ready = all(
        (out_dir / f).is_file() for f in ("Image", "initramfs.cpio.gz", "disk.ext4")
    )
    sifive_ready = all(
        (out_dir / f).is_file()
        for f in ("Image-sifive", "initramfs-sifive.cpio.gz")
    )
    if (
        not force
        and not rebuild_initramfs
        and base_ready
        and (not rootfs or (out_dir / "rootfs.ext4").is_file())
        and (not desktop or (out_dir / "desktop.ext4").is_file())
        and (not sifive or sifive_ready)
    ):
        print(
            f"==> Linux artifacts already present in {out_dir} "
            "(pass --rebuild-initramfs or --force to rebuild)."
        )
        return 0

    apks_dir = out_dir / "apks"
    debs_dir = out_dir / "debs"
    out_dir.mkdir(parents=True, exist_ok=True)
    apks_dir.mkdir(parents=True, exist_ok=True)
    if sifive:
        debs_dir.mkdir(parents=True, exist_ok=True)

    repo_url = f"{mirror.rstrip('/')}/{branch}/main/{arch}"

    with tempfile.TemporaryDirectory(prefix="prism-fetch-linux.") as td:
        work_dir = Path(td)
        apks = _resolve_apks(
            apks_dir,
            work_dir,
            repo_url,
            rebuild_initramfs=rebuild_initramfs,
            force=force,
        )
        initramfs_root = _assemble_alpine_kernel_and_initramfs(apks, work_dir, out_dir)

        need_disk = force or not (out_dir / "disk.ext4").is_file()
        need_rootfs = rootfs and (force or not (out_dir / "rootfs.ext4").is_file())
        need_desktop = desktop and (force or not (out_dir / "desktop.ext4").is_file())
        need_sifive = sifive and (force or rebuild_initramfs or not sifive_ready)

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
                _build_disk_ext4(work_dir, out_dir, disk_mb, host_mke2fs, bios, arch=arch)
            if need_rootfs:
                _build_rootfs_ext4(
                    work_dir,
                    out_dir,
                    apks_dir,
                    initramfs_root,
                    arch=arch,
                    mirror=mirror,
                    branch=branch,
                    rootfs_mb=rootfs_mb,
                    force=force,
                    host_mke2fs=host_mke2fs,
                    bios=bios,
                )
            if need_desktop:
                _build_desktop_ext4(
                    work_dir,
                    out_dir,
                    apks_dir,
                    initramfs_root,
                    arch=arch,
                    mirror=mirror,
                    branch=branch,
                    desktop_mb=desktop_mb,
                    force=force,
                    host_mke2fs=host_mke2fs,
                    bios=bios,
                )

        if need_sifive:
            sifive_deb = _resolve_sifive_kernel_deb(
                debs_dir,
                work_dir,
                debian_mirror,
                debian_suite,
                rebuild_initramfs=rebuild_initramfs,
                force=force,
            )
            _assemble_sifive_kernel_and_initramfs(
                sifive_deb, apks, work_dir, out_dir
            )

    print("==> Ready:")
    for name in (
        "Image",
        "initramfs.cpio.gz",
        "disk.ext4",
        "rootfs.ext4",
        "desktop.ext4",
        "Image-sifive",
        "initramfs-sifive.cpio.gz",
    ):
        p = out_dir / name
        if p.is_file():
            print(f"  {p} ({p.stat().st_size / (1024 * 1024):.1f} MiB)")
    if (out_dir / "desktop.ext4").is_file():
        print(
            "==> Launch graphical Alpine X11/JWM desktop with: "
            "./scripts/linux.py run --desktop --vnc 5900,password=prism"
        )
    if (out_dir / "rootfs.ext4").is_file():
        print(
            "==> Launch persistent Alpine rootfs with: ./scripts/linux.py run --rootfs"
        )
    if (out_dir / "Image-sifive").is_file():
        print(
            "==> Launch interactive Linux (sifive_u) with: "
            "./scripts/linux.py run --machine sifive_u --smp 3"
        )
    arch_flag = " --arch aarch64" if arch == "aarch64" else ""
    print(f"==> Launch interactive Linux (virt) with: ./scripts/linux.py run{arch_flag}")
    return 0


def add_fetch_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "fetch",
        help="Download & assemble Alpine Linux + ext4 images (riscv64 or aarch64).",
    )
    p.add_argument(
        "--arch",
        choices=("riscv64", "aarch64"),
        default="riscv64",
        help="Guest architecture: riscv64 (default) or aarch64.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: tmp/linux for riscv64, tmp/linux-arm64 for aarch64).",
    )
    p.add_argument(
        "--mirror", default=DEFAULT_MIRROR, help="Alpine mirror base URL."
    )
    p.add_argument(
        "--branch",
        default=DEFAULT_BRANCH,
        help="Alpine branch (default: v3.21).",
    )
    p.add_argument(
        "--debian-mirror",
        default=DEFAULT_DEBIAN_MIRROR,
        help="Debian mirror base URL for --sifive kernel (default: https://deb.debian.org/debian).",
    )
    p.add_argument(
        "--debian-suite",
        default=DEFAULT_DEBIAN_SUITE,
        help="Debian suite for --sifive kernel (default: trixie).",
    )
    p.add_argument(
        "--disk-mb", type=int, default=8, help="Size of disk.ext4 in MiB (default: 8)."
    )
    p.add_argument(
        "--rootfs",
        action="store_true",
        help="Also build persistent CLI Alpine rootfs.ext4.",
    )
    p.add_argument(
        "--rootfs-mb",
        type=int,
        default=256,
        help="Size of rootfs.ext4 in MiB (default: 256).",
    )
    p.add_argument(
        "--desktop",
        action="store_true",
        help="Also build standalone graphical Alpine X11 + JWM desktop.ext4.",
    )
    p.add_argument(
        "--desktop-mb",
        type=int,
        default=512,
        help="Size of desktop.ext4 in MiB (default: 512).",
    )
    p.add_argument(
        "--sifive",
        action="store_true",
        help="Also build Debian 6.12 Image-sifive + initramfs-sifive.cpio.gz for --machine sifive_u.",
    )
    p.add_argument(
        "--bios", type=Path, help="OpenSBI firmware for guest ext4 self-bootstrap."
    )
    p.add_argument(
        "--rebuild-initramfs",
        action="store_true",
        help="Rebuild initramfs offline from cached packages.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-download packages and rebuild all artifacts.",
    )
    p.set_defaults(handler=cmd_fetch)


def cmd_fetch(args: argparse.Namespace) -> int:
    try:
        out_dir = (
            args.out_dir
            if args.out_dir is not None
            else default_linux_dir(prefer_existing=False, arch=args.arch)
        )
        return run_fetch(
            arch=args.arch,
            out_dir=out_dir,
            mirror=args.mirror,
            branch=args.branch,
            debian_mirror=args.debian_mirror,
            debian_suite=args.debian_suite,
            disk_mb=args.disk_mb,
            rootfs=args.rootfs,
            rootfs_mb=args.rootfs_mb,
            desktop=args.desktop,
            desktop_mb=args.desktop_mb,
            sifive=args.sifive,
            bios=args.bios,
            rebuild_initramfs=args.rebuild_initramfs,
            force=args.force,
        )
    except (RuntimeError, subprocess.CalledProcessError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
