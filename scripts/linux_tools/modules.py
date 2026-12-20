"""Kernel module dependency resolution and BusyBox `modprobe` index generation.

Supports both:
  1. Pre-built `depmod` trees (`modules.dep`, `modules.softdep`, `modules.alias`,
     `modules.builtin`) shipped by Alpine `linux-lts`, and
  2. Raw `.ko`/`.ko.xz`/`.ko.gz` ELF64 `.modinfo` scanning for Debian
     `linux-image-*.deb` packages (which run `depmod` only during `postinst`).
"""

from __future__ import annotations

import gzip
import lzma
import shutil
import struct
from pathlib import Path

# Root feature modules for `virt` and `q35` resolved automatically via
# `modules.dep`, `modules.softdep`, `modules.alias`, and `modules.builtin`
# (absent or built-in drivers are skipped cleanly).
ROOT_KERNEL_MODULES = (
    "ext4",
    "crc32c",
    "crc32c_intel",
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
    "hid",
    "hid_generic",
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


def normalize_mod_name(name: str) -> str:
    """Canonicalize Linux kernel module names (`-` and `_` are equivalent)."""
    return name.strip().replace("-", "_")


def module_stem(rel_path: str) -> str:
    """Strip `.ko`, `.ko.xz`, `.ko.gz`, or `.ko.zst` suffix and return stem."""
    base = Path(rel_path).name
    for suffix in (".ko.xz", ".ko.gz", ".ko.zst", ".ko"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return Path(base).stem


def decompress_module(src: Path, dst: Path) -> None:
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


def read_module_bytes(path: Path) -> bytes:
    """Return decompressed `.ko` ELF bytes for a `.ko`, `.ko.xz`, or `.ko.gz` path."""
    name = path.name
    if name.endswith(".xz"):
        with lzma.open(path, "rb") as f:
            return f.read()
    if name.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def read_elf64_modinfo(ko_bytes: bytes) -> list[str]:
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


def parse_softdep_pre(spec: str) -> list[str]:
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


def locate_modules_version_dir(kernel_stage: Path) -> Path:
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


def resolve_kernel_modules(
    modules_dir: Path,
    root_modules: tuple[str, ...] = ROOT_KERNEL_MODULES,
) -> list[Path]:
    """Resolve `root_modules` into exact topological load order.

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
                builtin_set.add(normalize_mod_name(module_stem(line)))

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
            dep_by_name[normalize_mod_name(module_stem(rel))] = (rel, deps)

        softdep_file = modules_dir / "modules.softdep"
        if softdep_file.is_file():
            for line in softdep_file.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and parts[0] == "softdep":
                    mod_norm = normalize_mod_name(parts[1])
                    pre_list = parse_softdep_pre(parts[2])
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
                file_by_name[normalize_mod_name(module_stem(p.name))] = p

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
                target_norm = normalize_mod_name(module_stem(p.name))
                for entry in read_elf64_modinfo(read_module_bytes(p)):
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
            for entry in read_elf64_modinfo(read_module_bytes(file_by_name[norm])):
                if entry.startswith("depends="):
                    for dep in entry[8:].split(","):
                        if dep.strip():
                            hard_deps.append(normalize_mod_name(dep))
                elif entry.startswith("softdep="):
                    pre_deps.extend(parse_softdep_pre(entry[8:]))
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
            hard_deps = [module_stem(d) for d in dep_rels]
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
        stem = module_stem(src.name)
        norm = normalize_mod_name(stem)
        ko_name = f"{stem}.ko"
        dst = target_mod_dir / ko_name
        decompress_module(src, dst)
        ko_files[norm] = dst
        entries = read_elf64_modinfo(dst.read_bytes())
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
                for pre_norm in parse_softdep_pre(entry[8:]):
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
