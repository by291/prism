"""Interactive Linux + BusyBox / Alpine rootfs launcher for prism and QEMU."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .env import (
    DEFAULT_ARM64_CMDLINE,
    DEFAULT_CMDLINE,
    DEFAULT_SIFIVE_U_CMDLINE,
    DEFAULT_X86_64_CMDLINE,
    SUPPORTED_ARCHES,
    SUPPORTED_EXEC_MODES,
    SUPPORTED_MACHINES,
    build_prism_cmd,
    build_qemu_cmd,
    default_host_arch,
    default_linux_dir,
    default_prism_bin,
    detect_host_accel,
    get_arch_profile,
    normalize_arch,
    resolve_bios,
    resolve_exec_mode,
)
from .fetch import run_fetch


def _extra_requests_mmio(extra: list[str]) -> bool:
    """Return True if raw passthrough args request `--virtio-transport mmio`."""
    for i, tok in enumerate(extra):
        if tok == "--virtio-transport=mmio":
            return True
        if tok == "--virtio-transport" and i + 1 < len(extra) and extra[i + 1] == "mmio":
            return True
    return False


def add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "run",
        help="Boot interactive Linux in prism (or QEMU with --qemu).",
        description=(
            "Boot Linux + BusyBox + ext4 directly in the current terminal. "
            "Pass extra emulator flags after `--`."
        ),
    )
    p.add_argument(
        "--arch",
        type=normalize_arch,
        choices=SUPPORTED_ARCHES,
        default=None,
        help=(
            "Target guest architecture: riscv64, aarch64 (alias: arm64), or x86_64 "
            "(alias: amd64; default: host ISA)."
        ),
    )
    p.add_argument(
        "-M",
        "--machine",
        choices=SUPPORTED_MACHINES,
        default=None,
        help=(
            "Target hardware board (default: virt for riscv64/aarch64, "
            "q35 for x86_64; sifive_u is riscv64 only)."
        ),
    )
    p.add_argument(
        "--smp",
        type=int,
        default=None,
        help="Number of guest CPUs (default: 2 for sifive_u or --desktop, else 1).",
    )
    p.add_argument(
        "--ram-mb",
        type=int,
        default=None,
        help="Guest RAM in MiB (default: 512 with --desktop, else 256).",
    )
    p.add_argument(
        "--stats", action="store_true", help="Print JIT/HVF/KVM stats on exit (prism only)."
    )
    p.add_argument(
        "--exec",
        dest="exec_mode",
        choices=SUPPORTED_EXEC_MODES,
        default="auto",
        help=(
            "Execution backend: auto (default: host hvf/kvm when supported, else jit), "
            "jit, ir-interp, hvf (macOS arm64), or kvm (Linux arm64)."
        ),
    )
    p.add_argument(
        "--qemu",
        action="store_true",
        help="Launch in qemu-system-{riscv64,aarch64,x86_64} instead.",
    )
    p.add_argument(
        "--gdb",
        nargs="?",
        const="1234",
        default=None,
        metavar="ADDR",
        help="Start GDB stub on ADDR (default: 1234; prism only).",
    )
    p.add_argument(
        "--console",
        choices=("auto", "uart", "virtio"),
        default=None,
        help="Console routing (prism only).",
    )
    p.add_argument(
        "--virtio-transport",
        choices=("pci", "mmio"),
        default=None,
        help="VirtIO transport bus: pci or mmio (prism only; q35 supports pci only).",
    )
    p.add_argument(
        "--aia",
        choices=("none", "aplic", "aplic-imsic"),
        default=None,
        help="RISC-V AIA interrupt controller mode: none (PLIC), aplic, or aplic-imsic.",
    )
    p.add_argument(
        "--hostfwd",
        action="append",
        default=[],
        metavar="SPEC",
        help="Host-to-guest TCP forward (repeatable): tcp:[bind]:hport-[gip]:gport.",
    )
    p.add_argument(
        "--share",
        action="append",
        default=[],
        metavar="SPEC",
        help="Share host dir via VirtIO-fs (repeatable, max 16 PCI / 4 MMIO): <dir>[:<tag>][:ro|:rw].",
    )
    p.add_argument(
        "--vnc",
        nargs="?",
        const="5900",
        default=None,
        metavar="SPEC",
        help="Enable VNC display server (<port|host:port>[,password=<pwd>], default: 5900; prism only).",
    )
    p.add_argument(
        "--display",
        default=None,
        metavar="WxH",
        help="Initial VirtIO-GPU resolution <W>x<H> (default: 1024x768; prism only).",
    )
    p.add_argument(
        "--audio",
        default=None,
        metavar="SPEC",
        help=(
            "Enable VirtIO-snd audio backend (none, auto, coreaudio, null, wav:<path>; "
            "default: auto with --desktop; prism only)."
        ),
    )
    p.add_argument(
        "--rootfs",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help="Boot persistent CLI Alpine ext4 rootfs (default: <linux-dir>/rootfs.ext4).",
    )
    p.add_argument(
        "--desktop",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help="Boot standalone graphical Alpine X11/JWM desktop rootfs (default: <linux-dir>/desktop.ext4; implies --vnc).",
    )
    p.add_argument(
        "--no-net", action="store_true", help="Disable user-mode VirtIO-net networking."
    )
    p.add_argument(
        "--no-reboot", action="store_true", help="Exit cleanly on guest reboot."
    )
    p.add_argument(
        "--fetch", action="store_true", help="Auto-fetch missing Linux artifacts first."
    )
    p.add_argument(
        "--persist",
        action="store_true",
        help="Attach disk directly instead of ephemeral copy.",
    )
    p.add_argument(
        "--no-disk",
        action="store_true",
        help="Boot without attaching a VirtIO-blk disk.",
    )
    p.add_argument(
        "--linux-dir",
        type=Path,
        default=None,
        help="Directory with Image, initramfs.cpio.gz, disk.ext4.",
    )
    p.add_argument(
        "--bios", type=Path, default=None, help="Override OpenSBI firmware path."
    )
    p.add_argument(
        "--kernel", type=Path, default=None, help="Override Linux Image path."
    )
    p.add_argument(
        "--initrd", type=Path, default=None, help="Override initramfs.cpio.gz path."
    )
    p.add_argument(
        "--disk", type=Path, default=None, help="Override ext4 disk image path."
    )
    p.add_argument(
        "--cmdline",
        default=None,
        help=(
            f'Kernel command line (default: "{DEFAULT_CMDLINE}" on riscv64 virt, '
            f'"{DEFAULT_SIFIVE_U_CMDLINE}" on sifive_u, '
            f'"{DEFAULT_ARM64_CMDLINE}" on aarch64 virt, '
            f'"{DEFAULT_X86_64_CMDLINE}" on x86_64 q35).'
        ),
    )
    p.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed through after `--`.",
    )
    p.set_defaults(handler=cmd_run)


def cmd_run(args: argparse.Namespace) -> int:
    arch = normalize_arch(args.arch) if args.arch is not None else default_host_arch()
    profile = get_arch_profile(arch)
    machine = args.machine if args.machine is not None else profile.default_machine
    if machine not in profile.supported_machines:
        allowed = ", ".join(profile.supported_machines)
        print(
            f"error: --machine {machine} is not supported with --arch {arch} "
            f"(supported: {allowed}).",
            file=sys.stderr,
        )
        return 1
    if arch != "riscv64" and args.aia is not None:
        print(
            "error: --aia is only supported with --arch riscv64.",
            file=sys.stderr,
        )
        return 1

    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    if machine == "q35" and (
        args.virtio_transport == "mmio" or _extra_requests_mmio(extra)
    ):
        print(
            "error: --virtio-transport mmio is not supported on q35 (use pci).",
            file=sys.stderr,
        )
        return 1

    linux_dir = (
        args.linux_dir
        if args.linux_dir is not None
        else default_linux_dir(prefer_existing=True, arch=arch)
    )
    arch_flag = f" --arch {arch}"
    is_sifive_u = machine == "sifive_u"
    use_rootfs = args.rootfs is not None
    use_desktop = args.desktop is not None
    if use_rootfs and use_desktop:
        print("error: --rootfs and --desktop are mutually exclusive.", file=sys.stderr)
        return 1

    smp = args.smp if args.smp is not None else (2 if (use_desktop or is_sifive_u) else 1)
    ram_mb = args.ram_mb if args.ram_mb is not None else (512 if use_desktop else 256)
    vnc_spec = args.vnc if args.vnc is not None else ("5900" if use_desktop else None)
    audio_spec = args.audio if args.audio is not None else ("auto" if use_desktop else None)
    default_cmdline = DEFAULT_SIFIVE_U_CMDLINE if is_sifive_u else profile.default_cmdline
    no_disk = args.no_disk
    no_net = args.no_net

    default_kernel = linux_dir / ("Image-sifive" if is_sifive_u else "Image")
    default_initrd = linux_dir / (
        "initramfs-sifive.cpio.gz" if is_sifive_u else "initramfs.cpio.gz"
    )
    kernel = args.kernel or default_kernel
    initrd = args.initrd or default_initrd
    rootfs_path = Path(args.rootfs) if args.rootfs else (linux_dir / "rootfs.ext4")
    desktop_path = Path(args.desktop) if args.desktop else (linux_dir / "desktop.ext4")

    if args.fetch:
        need_rootfs = use_rootfs and not rootfs_path.is_file()
        need_desktop = use_desktop and not desktop_path.is_file()
        need_sifive = is_sifive_u and (not kernel.is_file() or not initrd.is_file())
        need_base = (not is_sifive_u) and (not kernel.is_file() or not initrd.is_file())
        if need_rootfs or need_desktop or need_sifive or need_base:
            rc = run_fetch(
                out_dir=linux_dir,
                arch=arch,
                rootfs=need_rootfs,
                desktop=need_desktop,
                sifive=need_sifive,
            )
            if rc != 0:
                return rc

    bios = resolve_bios(args.bios, linux_dir) if profile.needs_bios else None
    cmdline = args.cmdline if args.cmdline is not None else default_cmdline
    persist = args.persist

    if use_desktop:
        disk_path = desktop_path
        persist = True
        if "root=" not in cmdline:
            cmdline = f"{cmdline} root=/dev/vda"
        if not disk_path.is_file():
            print(
                f"error: graphical desktop rootfs image not found at '{disk_path}'.",
                file=sys.stderr,
            )
            print(
                f"Run './scripts/linux.py fetch{arch_flag} --desktop' first (or pass --desktop --fetch).",
                file=sys.stderr,
            )
            return 1
    elif use_rootfs:
        disk_path = rootfs_path
        persist = True
        if "root=" not in cmdline:
            cmdline = f"{cmdline} root=/dev/vda"
        if not disk_path.is_file():
            print(
                f"error: persistent rootfs image not found at '{disk_path}'.",
                file=sys.stderr,
            )
            print(
                f"Run './scripts/linux.py fetch{arch_flag} --rootfs' first (or pass --rootfs --fetch).",
                file=sys.stderr,
            )
            return 1
    else:
        disk_path = args.disk or (linux_dir / "disk.ext4")

    prism_bin = default_prism_bin()
    qemu_bin = profile.qemu_bin
    if not args.qemu and not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
        print(f"error: prism binary not found at '{prism_bin}'.", file=sys.stderr)
        print("Build it first with: cmake --build --preset default", file=sys.stderr)
        return 1
    if args.qemu and not shutil.which(qemu_bin):
        print(f"error: {qemu_bin} not found in PATH.", file=sys.stderr)
        return 1
    if profile.needs_bios and (bios is None or not bios.is_file()):
        print(
            "error: OpenSBI firmware not found (set OPENSBI_BIOS or pass --bios).",
            file=sys.stderr,
        )
        return 1
    for label, path in (("Linux kernel Image", kernel), ("initramfs", initrd)):
        if not path.is_file():
            print(f"error: {label} not found at '{path}'.", file=sys.stderr)
            if is_sifive_u:
                fetch_hint = "./scripts/linux.py fetch --sifive"
            else:
                fetch_hint = f"./scripts/linux.py fetch{arch_flag}"
            print(
                f"Run '{fetch_hint}' first (or pass --fetch / --linux-dir <dir>).",
                file=sys.stderr,
            )
            return 1

    tmp_disk: Path | None = None
    try:
        active_disk: Path | None = None
        disk_mode = "none"
        if not no_disk and disk_path.is_file():
            if persist:
                active_disk = disk_path
                disk_mode = f"persistent ({active_disk})"
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="prism-disk.ext4.")
                os.close(fd)
                tmp_disk = Path(tmp_name)
                shutil.copyfile(disk_path, tmp_disk)
                active_disk = tmp_disk
                disk_mode = f"ephemeral copy of {disk_path}"

        if args.qemu:
            if args.share:
                print(
                    "warning: --share requires an external virtiofsd daemon under --qemu and is ignored here.",
                    file=sys.stderr,
                )
            qemu_accel = (
                detect_host_accel(arch, machine=machine, for_qemu=True)
                if args.exec_mode == "auto"
                else (args.exec_mode if args.exec_mode in ("hvf", "kvm") else None)
            )
            cmd = build_qemu_cmd(
                bios=bios,
                kernel=kernel,
                initrd=initrd,
                arch=arch,
                machine=machine,
                cmdline=cmdline,
                ram_mb=ram_mb,
                smp=smp,
                disk=active_disk,
                enable_net=not no_net,
                accel=qemu_accel,
                virtio_bus=args.virtio_transport,
                aia=args.aia,
                hostfwd=args.hostfwd,
                extra_args=extra,
            )
            engine = qemu_bin
            exec_label = qemu_accel or "tcg"
        else:
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                bios=bios,
                kernel=kernel,
                initrd=initrd,
                arch=arch,
                machine=machine,
                cmdline=cmdline,
                ram_mb=ram_mb,
                smp=smp,
                disk=active_disk,
                net_mode=None if no_net else "user",
                exec_mode=args.exec_mode,
                hostfwd=args.hostfwd,
                shares=args.share,
                console=args.console,
                virtio_transport=args.virtio_transport,
                aia=args.aia,
                vnc=vnc_spec,
                display=args.display,
                audio=audio_spec,
                stats=args.stats,
                no_reboot=args.no_reboot,
                gdb=args.gdb,
                extra_args=extra,
            )
            engine = "prism"
            exec_label = resolve_exec_mode(arch, args.exec_mode, machine=machine)

        print(
            f"==> Booting Linux with {engine} (arch={arch}, machine={machine}, exec={exec_label}, smp={smp}, ram={ram_mb} MiB, disk={disk_mode})",
            file=sys.stderr,
        )
        if use_desktop:
            print(
                "==> Graphical Alpine X11/JWM desktop mounted at / (/dev/vda); 'poweroff -f' to exit cleanly.",
                file=sys.stderr,
            )
        elif use_rootfs:
            print(
                "==> Persistent Alpine rootfs mounted at / (/dev/vda); 'poweroff -f' to exit cleanly.",
                file=sys.stderr,
            )
        else:
            dev_node = "/dev/mmcblk0" if is_sifive_u else "/dev/vda"
            print(
                f"==> Tip: run 'mount -t ext4 {dev_node} /mnt' inside Linux; 'poweroff -f' to exit cleanly.",
                file=sys.stderr,
            )
        if args.share:
            print(
                "==> Tip: mount shared dir inside Linux with 'mount -t virtiofs <tag> /mnt/host'.",
                file=sys.stderr,
            )
        if vnc_spec and not args.qemu:
            addr_part = vnc_spec.split(",", 1)[0]
            host_port = addr_part if ":" in addr_part else f"127.0.0.1:{addr_part}"
            if host_port.startswith(":"):
                host_port = f"127.0.0.1{host_port}"
            print(
                f"==> Tip: connect a VNC viewer to vnc://{host_port} "
                "(for macOS Screen Sharing, pass --vnc 5900,password=<pwd>).",
                file=sys.stderr,
            )
        if audio_spec and audio_spec != "none" and not args.qemu:
            print(
                f"==> Audio enabled (--audio {audio_spec}); test inside Linux with "
                "'speaker-test -t sine -f 440 -l 1'.",
                file=sys.stderr,
            )

        return subprocess.run(cmd, check=False).returncode
    finally:
        if tmp_disk is not None:
            tmp_disk.unlink(missing_ok=True)
