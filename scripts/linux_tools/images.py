"""Ext4 disk, persistent CLI rootfs, and X11/JWM desktop image builders.

Uses host `mke2fs -d` when installed and falls back cleanly to formatting and
populating images inside guest Linux (`prism` + VirtIO-fs, or QEMU for small
seed disks) so zero privileged host mounts or external tools are required.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .env import (
    ASSETS_DIR,
    PtyRunner,
    build_prism_cmd,
    build_qemu_cmd,
    default_prism_bin,
    find_e2fs_tool,
    get_arch_profile,
    resolve_bios,
)
from .fetch_utils import FetchError, resolve_in_sysroot, safe_extract_tar, verify_elf64

# Lightweight X11 + JWM desktop stack installed natively into `desktop.ext4`
# via Alpine `main` + `community` repositories.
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

def find_host_mke2fs() -> str | None:
    """Return path to host `mke2fs` if installed, else `None`."""
    return find_e2fs_tool("mke2fs")


def create_zero_image(path: Path, size_mb: int) -> None:
    """Allocate a zero-filled raw disk image of `size_mb` MiB."""
    zero_mib = b"\x00" * (1024 * 1024)
    with path.open("wb") as f:
        for _ in range(size_mb):
            f.write(zero_mib)


def build_disk_ext4(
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
    create_zero_image(disk_tmp, disk_mb)

    if host_mke2fs:
        seed_dir = work_dir / "ext4_seed"
        seed_dir.mkdir()
        (seed_dir / "seed.txt").write_text("prism-ext4-seed\n", encoding="utf-8")
        subprocess.run(
            [host_mke2fs, "-q", "-t", "ext4", "-d", str(seed_dir), "-F", str(disk_tmp)],
            check=True,
        )
    else:
        profile = get_arch_profile(arch)
        resolved_bios = resolve_bios(bios, out_dir) if profile.needs_bios else None
        if profile.needs_bios and (resolved_bios is None or not resolved_bios.is_file()):
            raise RuntimeError(
                "neither host mke2fs nor OpenSBI BIOS found to format disk.ext4; "
                "install e2fsprogs or pass --bios <fw_dynamic.bin>"
            )

        qemu_bin = profile.qemu_bin
        prism_bin = default_prism_bin()
        if prism_bin.is_file() and os.access(prism_bin, os.X_OK):
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                arch=arch,
                machine=profile.default_machine,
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
                machine=profile.default_machine,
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
    minirootfs_tar: Path,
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
    host_mke2fs: str | None,
    bios: Path | None,
) -> Path:
    """Unpack Alpine minirootfs safely, verify guest ELF64 arch, overlay configs, and format ext4."""
    profile = get_arch_profile(arch)
    print(
        f"==> Staging persistent Alpine image ({size_mb} MiB -> {out_dir / image_name})"
    )
    stage = work_dir / stage_subdir
    stage.mkdir()
    safe_extract_tar(minirootfs_tar, stage, allow_dev_nodes=False)
    for rel_bin in ("/bin/busybox", "/sbin/apk"):
        resolved_bin = resolve_in_sysroot(stage, rel_bin)
        if resolved_bin is None:
            raise FetchError(f"Mandatory binary {rel_bin} missing from {minirootfs_tar}")
        verify_elf64(
            resolved_bin,
            expect_machine=profile.elf_machine,
            arch_label=profile.name,
        )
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
    create_zero_image(img_tmp, size_mb)

    if host_mke2fs:
        subprocess.run(
            [host_mke2fs, "-q", "-t", "ext4", "-d", str(stage), "-F", str(img_tmp)],
            check=True,
        )
    else:
        profile = get_arch_profile(arch)
        resolved_bios = resolve_bios(bios, out_dir) if profile.needs_bios else None
        prism_bin = default_prism_bin()
        if (
            profile.needs_bios and (resolved_bios is None or not resolved_bios.is_file())
        ) or not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
            raise RuntimeError(
                "host mke2fs not found and prism/firmware unavailable for VirtIO-fs rootfs bootstrap"
            )

        print(f"  -> Formatting and populating {image_name} via prism + VirtIO-fs")
        cmd = build_prism_cmd(
            prism_bin=prism_bin,
            arch=arch,
            machine=profile.default_machine,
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


def build_rootfs_ext4(
    work_dir: Path,
    out_dir: Path,
    minirootfs_tar: Path,
    initramfs_root: Path,
    *,
    arch: str = "riscv64",
    mirror: str,
    branch: str,
    rootfs_mb: int,
    host_mke2fs: str | None,
    bios: Path | None,
) -> None:
    """Assemble minimal persistent CLI `rootfs.ext4` from `minirootfs_tar`."""
    rootfs_tmp = _stage_and_format_alpine_image(
        work_dir,
        out_dir,
        minirootfs_tar,
        initramfs_root,
        arch=arch,
        image_name="rootfs.ext4",
        stage_subdir="rootfs_stage",
        overlay_dir=None,
        enable_community_repo=False,
        mirror=mirror,
        branch=branch,
        size_mb=rootfs_mb,
        host_mke2fs=host_mke2fs,
        bios=bios,
    )
    shutil.move(str(rootfs_tmp), str(out_dir / "rootfs.ext4"))


def build_desktop_ext4(
    work_dir: Path,
    out_dir: Path,
    minirootfs_tar: Path,
    initramfs_root: Path,
    *,
    arch: str = "riscv64",
    mirror: str,
    branch: str,
    desktop_mb: int,
    host_mke2fs: str | None,
    bios: Path | None,
) -> None:
    """Build standalone Alpine X11/JWM graphical `desktop.ext4` via native `apk add`."""
    profile = get_arch_profile(arch)
    resolved_bios = resolve_bios(bios, out_dir) if profile.needs_bios else None
    prism_bin = default_prism_bin()
    if profile.needs_bios and (resolved_bios is None or not resolved_bios.is_file()):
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
        minirootfs_tar,
        initramfs_root,
        arch=arch,
        image_name="desktop.ext4",
        stage_subdir="desktop_stage",
        overlay_dir=ASSETS_DIR / "desktop",
        enable_community_repo=True,
        mirror=mirror,
        branch=branch,
        size_mb=desktop_mb,
        host_mke2fs=host_mke2fs,
        bios=resolved_bios,
    )

    # Boot the freshly staged `desktop.ext4` headless inside `prism` with
    # user-mode NAT networking to install the native X11 + JWM packages.
    pkg_list = " ".join(DESKTOP_PACKAGES)
    print(f"==> Provisioning Alpine X11 + JWM desktop packages inside prism ({pkg_list})")
    cmd = build_prism_cmd(
        prism_bin=prism_bin,
        arch=arch,
        machine=profile.default_machine,
        bios=resolved_bios,
        kernel=out_dir / "Image",
        initrd=out_dir / "initramfs.cpio.gz",
        cmdline=f"{profile.default_cmdline} root=/dev/vda",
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
