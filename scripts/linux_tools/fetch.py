"""Download & assemble upstream Alpine/Debian Linux + BusyBox + ext4 images.

The default pipeline targets QEMU `virt` (`riscv64`/`aarch64`) or `q35`
(`x86_64`) using Alpine Linux (`linux-lts`, `alpine-minirootfs`, and `apk` for
`--rootfs`/`--desktop`) with hardware-driven `modalias` + BusyBox `modprobe`
module coldplug.

Pass `--sifive` (on `riscv64`) to additionally assemble `Image-sifive` and
`initramfs-sifive.cpio.gz` from Debian Trixie's `linux-image-6.12.*-riscv64`
kernel (`CONFIG_ARCH_SIFIVE` + `CONFIG_SERIAL_SIFIVE`) for `--machine sifive_u`.

Kernel module dependency resolution lives in `modules.py`, and ext4 disk /
rootfs / desktop image creation lives in `images.py`.
"""

from __future__ import annotations

import argparse
import gzip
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
    SUPPORTED_ARCHES,
    default_host_arch,
    default_linux_dir,
    get_arch_profile,
    normalize_arch,
)
from .fetch_utils import (
    FetchError,
    compute_inputs_digest,
    extract_apk_multistream,
    extract_apkindex_from_tar_gz,
    fetch_url,
    parse_minirootfs_release,
    read_stamp_fields,
    sha256_file,
    stamp_matches,
    verify_elf64,
    write_stamp_fields,
)
from .images import (
    DESKTOP_PACKAGES,
    build_desktop_ext4,
    build_disk_ext4,
    build_rootfs_ext4,
    find_host_mke2fs,
)
from .modules import (
    ROOT_KERNEL_MODULES,
    SIFIVE_KERNEL_MODULES,
    locate_modules_version_dir,
    normalize_mod_name,
    resolve_kernel_modules,
    write_modprobe_index,
)

__all__ = (
    "ALPINE_PACKAGES",
    "DEFAULT_BRANCH",
    "DEFAULT_DEBIAN_MIRROR",
    "DEFAULT_DEBIAN_SUITE",
    "DEFAULT_MIRROR",
    "DESKTOP_PACKAGES",
    "ROOT_KERNEL_MODULES",
    "SIFIVE_KERNEL_MODULES",
    "add_fetch_parser",
    "cmd_fetch",
    "find_host_mke2fs",
    "normalize_mod_name",
    "parse_apkindex",
    "parse_debian_kernel_package",
    "parse_minirootfs_filename",
    "resolve_kernel_modules",
    "run_fetch",
    "write_modprobe_index",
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

_KERNEL_PKG_RE = re.compile(r"^linux-image-6\.12\.[0-9]+(?:\+deb[0-9]+)?-riscv64$")

_LINUX_TOOLS_DIR = Path(__file__).resolve().parent
_BASE_SCRIPT_FILES = (
    _LINUX_TOOLS_DIR / "fetch.py",
    _LINUX_TOOLS_DIR / "fetch_utils.py",
    _LINUX_TOOLS_DIR / "modules.py",
)
_IMAGE_SCRIPT_FILES = (
    *_BASE_SCRIPT_FILES,
    _LINUX_TOOLS_DIR / "images.py",
)

_INITRAMFS_DIRS = (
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
    filename, _digest = parse_minirootfs_release(yaml_text, require_sha256=False)
    return filename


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


def _download(url: str, dest: Path) -> None:
    """Atomically download `url` to `dest` via portable `curl` with retries."""
    fetch_url(url, dest)


def _extract_apk(apk: Path, dest_dir: Path) -> None:
    """Safely extract a multi-stream gzip Alpine APK without leaking control metadata."""
    extract_apk_multistream(apk, dest_dir, allow_dev_nodes=False)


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


def _extract_alpine_busybox(
    bb_apk: Path, work_dir: Path, dst: Path, *, arch: str
) -> None:
    """Extract and ELF64-verify the static BusyBox binary from Alpine `busybox-static`."""
    profile = get_arch_profile(arch)
    bb_stage = work_dir / "busybox_stage"
    if bb_stage.exists():
        shutil.rmtree(bb_stage)
    bb_stage.mkdir()
    _extract_apk(bb_apk, bb_stage)
    bb_src = bb_stage / "bin" / "busybox.static"
    if not bb_src.is_file():
        bb_src = bb_stage / "bin" / "busybox"
    if not bb_src.is_file():
        raise FetchError(f"busybox binary not found in {bb_apk}")
    verify_elf64(
        bb_src,
        expect_machine=profile.elf_machine,
        arch_label=profile.name,
        forbid_interp=True,
    )
    shutil.copyfile(bb_src, dst)
    dst.chmod(0o755)


def _find_cached_apks(apks_dir: Path) -> dict[str, Path] | None:
    """Return cached APK paths for all `ALPINE_PACKAGES`, or `None` if any is missing."""
    resolved: dict[str, Path] = {}
    for pkg in ALPINE_PACKAGES:
        matches = sorted(
            apks_dir.glob(f"{pkg}-[0-9]*.apk"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            return None
        resolved[pkg] = matches[0]
    return resolved


def _resolve_apks(
    apks_dir: Path,
    work_dir: Path,
    repo_url: str,
    *,
    rebuild_initramfs: bool,
    force: bool,
) -> dict[str, Path]:
    """Download or locate cached Alpine APKs for every required package."""
    if rebuild_initramfs and not force:
        print(f"==> Rebuilding Alpine initramfs offline from cached APKs in {apks_dir}")
        cached = _find_cached_apks(apks_dir)
        if cached is None:
            for pkg in ALPINE_PACKAGES:
                if not list(apks_dir.glob(f"{pkg}-[0-9]*.apk")):
                    raise FetchError(
                        f"cached APK for '{pkg}' not found in {apks_dir} "
                        "(run without --rebuild-initramfs to download)"
                    )
        assert cached is not None
        for path in cached.values():
            print(f"  -> Using cached {path.name}")
        return cached

    print(f"==> Fetching Alpine APKINDEX from {repo_url}")
    index_tar = work_dir / "APKINDEX.tar.gz"
    _download(f"{repo_url}/APKINDEX.tar.gz", index_tar)
    index_text = extract_apkindex_from_tar_gz(index_tar)
    filenames = parse_apkindex(index_text, ALPINE_PACKAGES)

    resolved: dict[str, Path] = {}
    for pkg, filename in filenames.items():
        dest = apks_dir / filename
        if force or not dest.is_file():
            print(f"  -> Downloading {filename}")
            _download(f"{repo_url}/{filename}", dest)
        else:
            print(f"  -> Using cached {filename}")
        resolved[pkg] = dest
    return resolved


def _resolve_minirootfs_tar(
    apks_dir: Path,
    work_dir: Path,
    *,
    arch: str,
    mirror: str,
    branch: str,
    force: bool,
) -> Path:
    """Download, SHA-256 verify, and cache the official Alpine minirootfs tarball."""
    releases_url = f"{mirror.rstrip('/')}/{branch}/releases/{arch}"
    print(
        f"==> Resolving official Alpine {branch} ({arch}) minirootfs from {releases_url}"
    )
    latest_yaml = work_dir / "latest-releases.yaml"
    if not latest_yaml.is_file():
        _download(f"{releases_url}/latest-releases.yaml", latest_yaml)
    tar_name, expected_sha256 = parse_minirootfs_release(
        latest_yaml.read_text(encoding="utf-8", errors="replace"),
        require_sha256=True,
    )

    minirootfs_tar = apks_dir / tar_name
    if force or not minirootfs_tar.is_file():
        print(f"  -> Downloading {tar_name}")
        _download(f"{releases_url}/{tar_name}", minirootfs_tar)
    else:
        print(f"  -> Using cached {tar_name}")

    got_sha256 = sha256_file(minirootfs_tar)
    if got_sha256 != expected_sha256:
        minirootfs_tar.unlink(missing_ok=True)
        raise FetchError(
            f"SHA-256 mismatch for {tar_name}: got {got_sha256}, expected {expected_sha256}"
        )
    print(f"  -> SHA-256 verified ({got_sha256[:16]}...)")
    return minirootfs_tar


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


def _finalize_initramfs(
    initramfs_root: Path,
    apks: dict[str, Path],
    work_dir: Path,
    out_gz: Path,
    *,
    arch: str,
) -> None:
    """Populate BusyBox, userland APKs, guest init scripts, and pack `cpio.gz`."""
    print(f"==> Assembling {out_gz.name}")
    _extract_alpine_busybox(
        apks["busybox-static"], work_dir, initramfs_root / "bin" / "busybox", arch=arch
    )
    for pkg, apk_path in apks.items():
        if pkg not in ("linux-lts", "busybox-static"):
            _extract_apk(apk_path, initramfs_root)

    init_assets = ASSETS_DIR / "initramfs"
    for rel in ("init", "etc/udhcpc.script"):
        dst = initramfs_root / rel
        shutil.copyfile(init_assets / rel, dst)
        dst.chmod(0o755)

    _pack_initramfs(initramfs_root, out_gz)


def _init_initramfs_skeleton(initramfs_root: Path) -> None:
    """Create the standard root directory layout for a guest initramfs."""
    for sub in _INITRAMFS_DIRS:
        (initramfs_root / sub).mkdir(parents=True, exist_ok=True)
    (initramfs_root / "tmp").chmod(0o1777)


def _assemble_alpine_kernel_and_initramfs(
    apks: dict[str, Path], work_dir: Path, out_dir: Path, *, arch: str
) -> Path:
    """Extract Alpine `Image`, indexed VirtIO modules, BusyBox, and `initramfs.cpio.gz`."""
    print("==> Extracting Alpine linux-lts kernel Image and resolving modules")
    kernel_stage = work_dir / "kernel"
    initramfs_root = work_dir / "initramfs_root"
    kernel_stage.mkdir()
    _init_initramfs_skeleton(initramfs_root)

    _extract_apk(apks["linux-lts"], kernel_stage)
    vmlinuz = kernel_stage / "boot" / "vmlinuz-lts"
    if not vmlinuz.is_file():
        raise FetchError(
            f"failed to extract boot/vmlinuz-lts from {apks['linux-lts']}"
        )
    # Alpine ships `vmlinuz-lts` as gzipped `Image.gz`, EFI zboot `zimg`,
    # or x86_64 bzImage (MZ PE stub without `zimg`, copied verbatim).
    _decompress_or_copy(vmlinuz, out_dir / "Image")

    modules_dir = locate_modules_version_dir(kernel_stage)
    ordered_modules = resolve_kernel_modules(modules_dir, ROOT_KERNEL_MODULES)
    kver = modules_dir.name
    mod_count = write_modprobe_index(
        initramfs_root / "lib" / "modules" / kver, ordered_modules
    )
    print(
        f"  -> Indexed {mod_count} loadable kernel modules for modprobe/modalias "
        f"under /lib/modules/{kver}"
    )

    _finalize_initramfs(
        initramfs_root, apks, work_dir, out_dir / "initramfs.cpio.gz", arch=arch
    )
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
    _init_initramfs_skeleton(initramfs_root)

    _extract_deb(kernel_deb, kernel_stage, deb_scratch)
    boot_dir = kernel_stage / "boot"
    kernel_candidates = sorted(boot_dir.glob("vmlinuz-6.12.*")) + sorted(
        boot_dir.glob("vmlinux-6.12.*")
    )
    if not kernel_candidates:
        raise FetchError(f"failed to locate boot/vmlinuz-6.12.* inside {kernel_deb}")
    _decompress_or_copy(kernel_candidates[0], out_dir / "Image-sifive")

    modules_dir = locate_modules_version_dir(kernel_stage)
    ordered_modules = resolve_kernel_modules(modules_dir, SIFIVE_KERNEL_MODULES)
    kver = modules_dir.name
    mod_count = write_modprobe_index(
        initramfs_root / "lib" / "modules" / kver, ordered_modules
    )
    print(
        f"  -> Indexed {mod_count} loadable sifive_u module(s) under /lib/modules/{kver}"
    )

    _finalize_initramfs(
        initramfs_root,
        apks,
        work_dir,
        out_dir / "initramfs-sifive.cpio.gz",
        arch="riscv64",
    )


def _compute_base_stamp(arch: str, branch: str) -> dict[str, str]:
    """Compute content-hash stamp covering Alpine base Image + initramfs inputs."""
    digest = compute_inputs_digest(
        "prism-base-v1",
        kv={
            "arch": arch,
            "branch": branch,
            "packages": ",".join(ALPINE_PACKAGES),
            "modules": ",".join(ROOT_KERNEL_MODULES),
        },
        files=_BASE_SCRIPT_FILES,
        dirs=(ASSETS_DIR / "initramfs",),
    )
    return {"branch": branch, "digest": digest}


def _compute_rootfs_stamp(
    arch: str, branch: str, rootfs_mb: int, base_digest: str
) -> dict[str, str]:
    digest = compute_inputs_digest(
        "prism-rootfs-v1",
        kv={
            "arch": arch,
            "branch": branch,
            "rootfs_mb": str(rootfs_mb),
            "base_digest": base_digest,
        },
        files=_IMAGE_SCRIPT_FILES,
        dirs=(ASSETS_DIR / "rootfs",),
    )
    return {"branch": branch, "digest": digest}


def _compute_desktop_stamp(
    arch: str, branch: str, desktop_mb: int, base_digest: str
) -> dict[str, str]:
    digest = compute_inputs_digest(
        "prism-desktop-v1",
        kv={
            "arch": arch,
            "branch": branch,
            "desktop_mb": str(desktop_mb),
            "desktop_pkgs": ",".join(DESKTOP_PACKAGES),
            "base_digest": base_digest,
        },
        files=_IMAGE_SCRIPT_FILES,
        dirs=(ASSETS_DIR / "rootfs", ASSETS_DIR / "desktop"),
    )
    return {"branch": branch, "digest": digest}


def _compute_sifive_stamp(
    branch: str, debian_suite: str, base_digest: str
) -> dict[str, str]:
    digest = compute_inputs_digest(
        "prism-sifive-v1",
        kv={
            "branch": branch,
            "debian_suite": debian_suite,
            "modules": ",".join(SIFIVE_KERNEL_MODULES),
            "base_digest": base_digest,
        },
        files=_BASE_SCRIPT_FILES,
        dirs=(ASSETS_DIR / "initramfs",),
    )
    return {"branch": branch, "debian_suite": debian_suite, "digest": digest}


def run_fetch(
    *,
    arch: str | None = None,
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
    canon_arch = normalize_arch(arch) if arch is not None else default_host_arch()
    profile = get_arch_profile(canon_arch)
    arch = profile.name
    if arch != "riscv64" and sifive:
        print("error: --sifive is only supported for --arch riscv64.", file=sys.stderr)
        return 1
    if out_dir is None:
        out_dir = default_linux_dir(prefer_existing=False, arch=arch)

    base_stamp_path = out_dir / ".prism-base.stamp"
    rootfs_stamp_path = out_dir / ".prism-rootfs.stamp"
    desktop_stamp_path = out_dir / ".prism-desktop.stamp"
    sifive_stamp_path = out_dir / ".prism-sifive.stamp"

    expected_base = _compute_base_stamp(arch, branch)
    expected_rootfs = _compute_rootfs_stamp(arch, branch, rootfs_mb, expected_base["digest"])
    expected_desktop = _compute_desktop_stamp(
        arch, branch, desktop_mb, expected_base["digest"]
    )
    expected_sifive = _compute_sifive_stamp(branch, debian_suite, expected_base["digest"])

    base_files_ready = all(
        (out_dir / f).is_file() for f in ("Image", "initramfs.cpio.gz", "disk.ext4")
    )
    sifive_files_ready = all(
        (out_dir / f).is_file()
        for f in ("Image-sifive", "initramfs-sifive.cpio.gz")
    )

    base_up_to_date = base_files_ready and stamp_matches(base_stamp_path, expected_base)
    rootfs_up_to_date = (out_dir / "rootfs.ext4").is_file() and stamp_matches(
        rootfs_stamp_path, expected_rootfs
    )
    desktop_up_to_date = (out_dir / "desktop.ext4").is_file() and stamp_matches(
        desktop_stamp_path, expected_desktop
    )
    sifive_up_to_date = sifive_files_ready and stamp_matches(
        sifive_stamp_path, expected_sifive
    )

    if (
        not force
        and not rebuild_initramfs
        and base_up_to_date
        and (not rootfs or rootfs_up_to_date)
        and (not desktop or desktop_up_to_date)
        and (not sifive or sifive_up_to_date)
    ):
        print(
            f"==> Linux artifacts up to date in {out_dir} "
            "(pass --rebuild-initramfs or --force to rebuild)."
        )
        return 0

    apks_dir = out_dir / "apks"
    debs_dir = out_dir / "debs"
    out_dir.mkdir(parents=True, exist_ok=True)
    apks_dir.mkdir(parents=True, exist_ok=True)
    if sifive:
        debs_dir.mkdir(parents=True, exist_ok=True)

    # When assets/scripts changed on the same Alpine branch and all APKs are
    # already cached locally, rebuild offline without hitting the network.
    prev_base = read_stamp_fields(base_stamp_path)
    same_branch = not prev_base or prev_base.get("branch") == branch
    offline_apks = (
        not force
        and same_branch
        and (rebuild_initramfs or _find_cached_apks(apks_dir) is not None)
    )

    required_tools = ["cpio"]
    if not offline_apks or rootfs or desktop:
        required_tools.append("curl")
    if sifive:
        required_tools.extend(["ar", "tar"])
    for tool in dict.fromkeys(required_tools):
        if not shutil.which(tool):
            print(f"error: required tool '{tool}' not found in PATH.", file=sys.stderr)
            return 1

    repo_url = f"{mirror.rstrip('/')}/{branch}/main/{arch}"

    with tempfile.TemporaryDirectory(prefix="prism-fetch-linux.") as td:
        work_dir = Path(td)
        apks = _resolve_apks(
            apks_dir,
            work_dir,
            repo_url,
            rebuild_initramfs=offline_apks,
            force=force,
        )
        initramfs_root = _assemble_alpine_kernel_and_initramfs(
            apks, work_dir, out_dir, arch=arch
        )

        need_disk = force or not (out_dir / "disk.ext4").is_file()
        need_rootfs = rootfs and (force or not rootfs_up_to_date)
        need_desktop = desktop and (force or not desktop_up_to_date)
        need_sifive = sifive and (force or rebuild_initramfs or not sifive_up_to_date)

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
                build_disk_ext4(work_dir, out_dir, disk_mb, host_mke2fs, bios, arch=arch)

            if need_rootfs or need_desktop:
                minirootfs_tar = _resolve_minirootfs_tar(
                    apks_dir,
                    work_dir,
                    arch=arch,
                    mirror=mirror,
                    branch=branch,
                    force=force,
                )
                if need_rootfs:
                    build_rootfs_ext4(
                        work_dir,
                        out_dir,
                        minirootfs_tar,
                        initramfs_root,
                        arch=arch,
                        mirror=mirror,
                        branch=branch,
                        rootfs_mb=rootfs_mb,
                        host_mke2fs=host_mke2fs,
                        bios=bios,
                    )
                    write_stamp_fields(rootfs_stamp_path, expected_rootfs)
                if need_desktop:
                    build_desktop_ext4(
                        work_dir,
                        out_dir,
                        minirootfs_tar,
                        initramfs_root,
                        arch=arch,
                        mirror=mirror,
                        branch=branch,
                        desktop_mb=desktop_mb,
                        host_mke2fs=host_mke2fs,
                        bios=bios,
                    )
                    write_stamp_fields(desktop_stamp_path, expected_desktop)

        write_stamp_fields(base_stamp_path, expected_base)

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
            write_stamp_fields(sifive_stamp_path, expected_sifive)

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
    arch_flag = f" --arch {arch}" if arch != "riscv64" else ""
    if (out_dir / "desktop.ext4").is_file():
        print(
            "==> Launch graphical Alpine X11/JWM desktop with: "
            f"./scripts/linux.py run{arch_flag} --desktop --vnc 5900,password=prism"
        )
    if (out_dir / "rootfs.ext4").is_file():
        print(
            "==> Launch persistent Alpine rootfs with: "
            f"./scripts/linux.py run{arch_flag} --rootfs"
        )
    if (out_dir / "Image-sifive").is_file():
        print(
            "==> Launch interactive Linux (sifive_u) with: "
            "./scripts/linux.py run --machine sifive_u --smp 3"
        )
    print(
        f"==> Launch interactive Linux ({profile.default_machine}) with: "
        f"./scripts/linux.py run{arch_flag}"
    )
    return 0


def add_fetch_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "fetch",
        help="Download & assemble Alpine Linux + ext4 images (riscv64, aarch64, or x86_64).",
    )
    p.add_argument(
        "--arch",
        type=normalize_arch,
        choices=SUPPORTED_ARCHES,
        default=None,
        help=(
            "Guest architecture: riscv64, aarch64 (alias: arm64), or x86_64 "
            "(alias: amd64; default: host ISA)."
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: tmp/linux, tmp/linux-arm64, or tmp/linux-x86_64).",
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
        arch = normalize_arch(args.arch) if args.arch is not None else default_host_arch()
        out_dir = (
            args.out_dir
            if args.out_dir is not None
            else default_linux_dir(prefer_existing=False, arch=arch)
        )
        return run_fetch(
            arch=arch,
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
