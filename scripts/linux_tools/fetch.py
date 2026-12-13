"""Download & assemble upstream Alpine RISC-V Linux + BusyBox + ext4 images."""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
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

DEFAULT_MIRROR = os.environ.get(
    "ALPINE_MIRROR", "https://dl-cdn.alpinelinux.org/alpine"
)
DEFAULT_BRANCH = os.environ.get("ALPINE_BRANCH", "v3.21")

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

VIRTIO_MODULES = (
    "virtio_ring",
    "virtio",
    "virtio_mmio",
    "virtio_pci_modern_dev",
    "virtio_pci_legacy_dev",
    "virtio_pci",
    "virtio_blk",
    "virtio-rng",
    "virtio_console",
    "af_packet",
    "failover",
    "net_failover",
    "virtio_net",
    "fuse",
    "virtiofs",
    "virtio_dma_buf",
    "virtio-gpu",
    "evdev",
    "virtio_input",
    "soundcore",
    "snd",
    "snd-timer",
    "snd-pcm",
    "virtio_snd",
)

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
        print(f"==> Rebuilding initramfs offline from cached APKs in {apks_dir}")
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


def _assemble_kernel_and_initramfs(
    apks: dict[str, Path], work_dir: Path, out_dir: Path
) -> Path:
    """Extract `Image`, VirtIO modules, BusyBox, and `scripts/linux_assets/initramfs`."""
    print("==> Extracting Linux kernel Image and VirtIO modules")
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

    modules_root = kernel_stage / "lib" / "modules"
    for mod in VIRTIO_MODULES:
        candidates = list(modules_root.rglob(f"{mod}.ko.gz")) + list(
            modules_root.rglob(f"{mod}.ko")
        )
        if not candidates:
            raise RuntimeError(
                f"kernel module '{mod}' not found in {apks['linux-lts']}"
            )
        _decompress_or_copy(
            candidates[0], initramfs_root / "lib" / "modules" / f"{mod}.ko"
        )

    print("==> Assembling initramfs.cpio.gz")
    bb_stage = work_dir / "busybox"
    bb_stage.mkdir()
    _extract_apk(apks["busybox-static"], bb_stage)
    bb_src = bb_stage / "bin" / "busybox.static"
    if not bb_src.is_file():
        bb_src = bb_stage / "bin" / "busybox"
    if not bb_src.is_file():
        raise RuntimeError(f"busybox binary not found in {apks['busybox-static']}")
    bb_dst = initramfs_root / "bin" / "busybox"
    shutil.copyfile(bb_src, bb_dst)
    bb_dst.chmod(0o755)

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


def _stage_and_format_alpine_image(
    work_dir: Path,
    out_dir: Path,
    apks_dir: Path,
    initramfs_root: Path,
    *,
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
    releases_url = f"{mirror.rstrip('/')}/{branch}/releases/riscv64"
    print(
        f"==> Resolving official Alpine {branch} (riscv64) minirootfs from {releases_url}"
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

    for ko in (initramfs_root / "lib" / "modules").glob("*.ko"):
        shutil.copyfile(ko, stage / "lib" / "modules" / ko.name)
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
        resolved_bios = resolve_bios(bios, out_dir)
        prism_bin = default_prism_bin()
        if (
            resolved_bios is None
            or not resolved_bios.is_file()
            or not (prism_bin.is_file() and os.access(prism_bin, os.X_OK))
        ):
            raise RuntimeError(
                "host mke2fs not found and prism-rv/OpenSBI unavailable for VirtIO-fs rootfs bootstrap"
            )

        print(f"  -> Formatting and populating {image_name} via prism-rv + VirtIO-fs")
        cmd = build_prism_cmd(
            prism_bin=prism_bin,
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
    mirror: str,
    branch: str,
    desktop_mb: int,
    force: bool,
    host_mke2fs: str | None,
    bios: Path | None,
) -> None:
    """Build standalone X11/JWM graphical `desktop.ext4` via native `apk add` in prism-rv."""
    resolved_bios = resolve_bios(bios, out_dir)
    prism_bin = default_prism_bin()
    if resolved_bios is None or not resolved_bios.is_file():
        raise RuntimeError(
            "OpenSBI firmware not found (required to install Alpine desktop packages inside prism-rv)"
        )
    if not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
        raise RuntimeError(
            f"prism-rv binary not found at '{prism_bin}' (build it first before fetch --desktop)"
        )

    desktop_tmp = _stage_and_format_alpine_image(
        work_dir,
        out_dir,
        apks_dir,
        initramfs_root,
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

    # Boot the freshly staged `desktop.ext4` headless inside `prism-rv` with
    # user-mode NAT networking to install the native riscv64 X11 + JWM packages.
    pkg_list = " ".join(DESKTOP_PACKAGES)
    print(f"==> Provisioning X11 + JWM desktop packages inside prism-rv ({pkg_list})")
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
    out_dir: Path,
    mirror: str = DEFAULT_MIRROR,
    branch: str = DEFAULT_BRANCH,
    disk_mb: int = 8,
    rootfs: bool = False,
    rootfs_mb: int = 256,
    desktop: bool = False,
    desktop_mb: int = 512,
    bios: Path | None = None,
    rebuild_initramfs: bool = False,
    force: bool = False,
) -> int:
    """Execute the full Linux artifact download & image assembly pipeline."""
    required_tools = ["tar", "cpio"] if rebuild_initramfs else ["curl", "tar", "cpio"]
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
            f"==> Linux artifacts already present in {out_dir} (pass --rebuild-initramfs or --force to rebuild)."
        )
        return 0

    apks_dir = out_dir / "apks"
    out_dir.mkdir(parents=True, exist_ok=True)
    apks_dir.mkdir(parents=True, exist_ok=True)
    repo_url = f"{mirror.rstrip('/')}/{branch}/main/riscv64"

    with tempfile.TemporaryDirectory(prefix="prism-rv-fetch-linux.") as td:
        work_dir = Path(td)
        apks = _resolve_apks(
            apks_dir,
            work_dir,
            repo_url,
            rebuild_initramfs=rebuild_initramfs,
            force=force,
        )
        initramfs_root = _assemble_kernel_and_initramfs(apks, work_dir, out_dir)

        if (
            rebuild_initramfs
            and not force
            and not rootfs
            and not desktop
            and (out_dir / "disk.ext4").is_file()
        ):
            print(f"==> Preserving existing {out_dir / 'disk.ext4'}")
        else:
            host_mke2fs = find_host_mke2fs()
            if force or not (out_dir / "disk.ext4").is_file():
                _build_disk_ext4(work_dir, out_dir, disk_mb, host_mke2fs, bios)
            if rootfs and (force or not (out_dir / "rootfs.ext4").is_file()):
                _build_rootfs_ext4(
                    work_dir,
                    out_dir,
                    apks_dir,
                    initramfs_root,
                    mirror=mirror,
                    branch=branch,
                    rootfs_mb=rootfs_mb,
                    force=force,
                    host_mke2fs=host_mke2fs,
                    bios=bios,
                )
            if desktop and (force or not (out_dir / "desktop.ext4").is_file()):
                _build_desktop_ext4(
                    work_dir,
                    out_dir,
                    apks_dir,
                    initramfs_root,
                    mirror=mirror,
                    branch=branch,
                    desktop_mb=desktop_mb,
                    force=force,
                    host_mke2fs=host_mke2fs,
                    bios=bios,
                )

    print("==> Ready:")
    for name in ("Image", "initramfs.cpio.gz", "disk.ext4", "rootfs.ext4", "desktop.ext4"):
        p = out_dir / name
        if p.is_file():
            print(f"  {p} ({p.stat().st_size / (1024 * 1024):.1f} MiB)")
    if (out_dir / "desktop.ext4").is_file():
        print(
            "==> Launch graphical X11/JWM desktop with: "
            "./scripts/linux.py run --desktop --vnc 5900,password=prism"
        )
    if (out_dir / "rootfs.ext4").is_file():
        print(
            "==> Launch persistent Alpine rootfs with: ./scripts/linux.py run --rootfs"
        )
    print("==> Launch interactive Linux with: ./scripts/linux.py run")
    return 0


def add_fetch_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "fetch",
        help="Download & assemble upstream Alpine RISC-V Linux + BusyBox + ext4 images.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=default_linux_dir(prefer_existing=False),
        help="Output directory (default: tmp/linux).",
    )
    p.add_argument("--mirror", default=DEFAULT_MIRROR, help="Alpine mirror base URL.")
    p.add_argument(
        "--branch", default=DEFAULT_BRANCH, help="Alpine branch (default: v3.21)."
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
        "--bios", type=Path, help="OpenSBI firmware for guest ext4 self-bootstrap."
    )
    p.add_argument(
        "--rebuild-initramfs",
        action="store_true",
        help="Rebuild initramfs offline from cached APKs.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-download APKs and rebuild all artifacts.",
    )
    p.set_defaults(handler=cmd_fetch)


def cmd_fetch(args: argparse.Namespace) -> int:
    try:
        return run_fetch(
            out_dir=args.out_dir,
            mirror=args.mirror,
            branch=args.branch,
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
