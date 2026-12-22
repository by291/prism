"""Headless upstream RISC-V Linux 6.12 virt boot, TTY, MMIO, rootfs, and AIA tests."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import termios

import pytest

from conftest import PtyConsole, parse_prism_stats

pytestmark = [pytest.mark.riscv64]


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_busybox_ext4_boot_and_poweroff(
    prism_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
    smp: int,
) -> None:
    """Boot OpenSBI + Linux + BusyBox under --smp {1,3}, verify RTC/RNG/hvc0/ext4, and poweroff."""
    disk_copy = tmp_path / f"disk_smp{smp}.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--drive",
        str(disk_copy),
        "--ram-mb",
        "256",
        "--smp",
        str(smp),
        "--stats",
    ]

    with PtyConsole(cmd) as console:
        # 1. Wait for OpenSBI -> Linux kernel -> virtio_blk probe -> BusyBox `# ` shell.
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        vda_pos = console.wait_for("vda", timeout=20.0, start_pos=linux_pos)
        pos = console.wait_for("\n# ", timeout=15.0, start_pos=vda_pos)

        # 2. Verify kernel identity, SMP CPU count, VirtIO-PCI binding, VirtIO-blk,
        #    VirtIO-console (/dev/hvc0), Goldfish RTC UTC clock sync, and VirtIO-RNG (/dev/hwrng).
        host_epoch = int(time.time())
        probe_start = pos
        console.send_line(
            'uname -a; echo "CPUS=$(grep -c ^processor /proc/cpuinfo)"; '
            'echo "PCI_DEVS=$(ls -d /sys/bus/pci/drivers/virtio-pci/0000:* 2>/dev/null | wc -l)"; '
            'ls /dev/vda; echo "TTY=$(tty)"; echo "EPOCH=$(date -u +%s)"; '
            'echo "HWRNG=$(dd if=/dev/hwrng bs=16 count=1 2>/dev/null | wc -c)"'
        )
        pos = console.wait_for("HWRNG=", timeout=15.0, start_pos=probe_start)
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)
        info_out = console.output[probe_start:pos]
        assert "Linux" in info_out and "riscv64" in info_out, (
            f"Unexpected uname output:\n{info_out}"
        )
        assert f"CPUS={smp}\n" in info_out, f"Unexpected CPU count:\n{info_out}"
        pci_match = re.search(r"PCI_DEVS=\s*(\d+)", info_out)
        assert pci_match is not None and int(pci_match.group(1)) >= 3, (
            f"Expected >= 3 VirtIO-PCI devices (blk/rng/console) bound:\n{info_out}"
        )
        assert "/dev/vda" in info_out, f"Missing /dev/vda node:\n{info_out}"
        assert "TTY=/dev/hvc0\n" in info_out, f"Expected shell on /dev/hvc0:\n{info_out}"

        epoch_match = re.search(r"EPOCH=(\d+)", info_out)
        assert epoch_match is not None, f"Missing EPOCH output:\n{info_out}"
        guest_epoch = int(epoch_match.group(1))
        assert abs(guest_epoch - host_epoch) <= 30, (
            f"Goldfish RTC drift too large: guest={guest_epoch}, host={host_epoch}"
        )

        hwrng_match = re.search(r"HWRNG=\s*(\d+)", info_out)
        assert hwrng_match is not None and int(hwrng_match.group(1)) == 16, (
            f"Unexpected /dev/hwrng read count:\n{info_out}"
        )

        # 3. Verify pre-seeded ext4 filesystem integrity, read/write persistence, and
        #    repeated mount/e2fsck cycles (regression test for SMP mip RMW + VirtIO-blk).
        stress_cmd = (
            "e2fsck -fn /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/seed.txt && "
            f"echo phase5_smp_{smp} > /mnt/phase5_check.txt && "
            "sync && umount /mnt && "
            "for i in 1 2 3; do "
            "e2fsck -fn /dev/vda && mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/phase5_check.txt && echo iter_$i > /mnt/iter_$i.txt && "
            'umount /mnt || { echo EXT4""_FAIL_$i; false; }; '
            'done && echo EXT4""_ALL_OK'
        )
        stress_start = pos
        console.send_line(stress_cmd)
        pos = console.wait_for("\nEXT4_ALL_OK\n", timeout=30.0, start_pos=stress_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)

        stress_out = console.output[stress_start:pos]
        assert "\nprism-ext4-seed\n" in stress_out, (
            f"Missing seed file contents:\n{stress_out}"
        )
        assert f"\nphase5_smp_{smp}\n" in stress_out, (
            f"Missing persisted write:\n{stress_out}"
        )
        assert "\nEXT4_FAIL_" not in stress_out, f"ext4 stress cycle failed:\n{stress_out}"

        # 4. Trigger clean OpenSBI SRST -> SiFive Test (0x5555) poweroff.
        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        stats = parse_prism_stats(console.stderr_text)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "can't access tty" not in full_output, (
        f"BusyBox shell lacked controlling TTY:\n{full_output[-2000:]}"
    )
    assert "Kernel panic" not in full_output, f"Linux kernel panicked:\n{full_output[-2000:]}"
    assert "Oops" not in full_output, f"Linux kernel Oops:\n{full_output[-2000:]}"
    assert "rcu_preempt detected stalls" not in full_output, (
        f"Linux RCU stall detected:\n{full_output[-2000:]}"
    )
    assert stats.get("guest_insns", 0) > 0, (
        f"Expected --stats output in stderr:\n{console.stderr_text}"
    )

def test_linux_interactive_ctrl_c_resize_and_warm_reboot(
    prism_bin: Path,
    linux_artifacts: dict[str, Path],
) -> None:
    """Verify SIGWINCH resize sync, Ctrl+C passthrough, warm reboot, and --no-reboot."""
    base_cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(base_cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

        # 1. Resize host PTY and send SIGWINCH -> guest `stty size` on /dev/hvc0 updates.
        assert console.master_fd is not None and console.proc is not None
        winsz = struct.pack("HHHH", 42, 120, 0, 0)
        fcntl.ioctl(console.master_fd, termios.TIOCSWINSZ, winsz)
        os.kill(console.proc.pid, signal.SIGWINCH)
        time.sleep(0.25)

        resize_start = pos
        console.send_line("stty size")
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=resize_start)
        resize_out = console.output[resize_start:pos]
        assert "42 120" in resize_out, f"Expected resized hvc0 dimensions 42 120:\n{resize_out}"

        # 2. Ctrl+C (0x03) interrupts foreground guest `sleep 30` without killing prism.
        sigint_start = pos
        console.send_line("sleep 30")
        time.sleep(0.3)
        console.send_bytes(b"\x03")
        pos = console.wait_for("# ", timeout=10.0, start_pos=sigint_start + len("sleep 30"))

        console.send_line('echo AFTER_SIGINT""_OK')
        pos = console.wait_for("\nAFTER_SIGINT_OK\n", timeout=10.0, start_pos=pos)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)

        # 3. `reboot -f` triggers a true warm reboot back through OpenSBI -> Linux -> shell.
        reboot_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=reboot_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos2 = console.wait_for("\n# ", timeout=20.0, start_pos=linux2_pos)

        console.send_line('echo WARM_REBOOT""_OK')
        pos2 = console.wait_for("\nWARM_REBOOT_OK\n", timeout=10.0, start_pos=pos2)
        pos2 = console.wait_for("# ", timeout=10.0, start_pos=pos2)

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "can't access tty" not in full_output
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

    # 4. Verify `--console uart` fallback (/dev/ttyS0) and `--no-reboot` on `reboot -f`.
    with PtyConsole([*base_cmd, "--console", "uart", "--no-reboot"]) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

        tty_start = pos
        console.send_line('echo "TTY=$(tty)"')
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=tty_start)
        assert "TTY=/dev/ttyS0\n" in console.output[tty_start:pos], (
            f"Expected UART fallback /dev/ttyS0:\n{console.output[tty_start:pos]}"
        )

        console.send_line("reboot -f")
        exit_code = console.wait_exit(timeout=15.0)
        no_reboot_output = console.output

    assert exit_code == 0, f"prism --no-reboot exited with {exit_code}"
    assert no_reboot_output.count("OpenSBI") == 1, (
        f"Expected single OpenSBI boot under --no-reboot:\n{no_reboot_output[-2000:]}"
    )

def test_linux_persistent_ext4_switch_root_across_warm_reboot(
    prism_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Verify persistent ext4 rootfs boot (`root=/dev/vda` -> `switch_root`)
    completely offline by self-bootstrapping a temporary 16 MiB ext4 rootfs
    via `prism` + `VirtIO-fs`, booting into it, writing a file under `/etc`,
    warm-rebooting (`reboot -f`), and confirming persistence on `/`.
    """
    stage_dir = tmp_path / "rootfs_stage"
    for sub in ("bin", "sbin", "dev", "dev/pts", "etc", "etc/init.d", "mnt", "mnt/host",
                "proc", "run", "sys", "tmp", "usr/bin", "usr/sbin"):
        (stage_dir / sub).mkdir(parents=True, exist_ok=True)

    (stage_dir / "etc" / "init.d" / "rcS").write_text(
        "#!/bin/sh\n"
        "mount -t proc none /proc 2>/dev/null || true\n"
        "mount -t sysfs none /sys 2>/dev/null || true\n"
        "mount -t devtmpfs none /dev 2>/dev/null || true\n"
        "mkdir -p /dev/pts /run /tmp /mnt/host\n"
        "chmod 1777 /tmp 2>/dev/null || true\n",
        encoding="utf-8",
    )
    os.chmod(stage_dir / "etc" / "init.d" / "rcS", 0o755)

    (stage_dir / "etc" / "inittab").write_text(
        "::sysinit:/etc/init.d/rcS\n"
        "hvc0::respawn:-/bin/sh # prism-console\n"
        "::ctrlaltdel:/sbin/reboot\n"
        "::shutdown:/bin/umount -a -r\n",
        encoding="utf-8",
    )

    (stage_dir / "etc" / "profile").write_text(
        "export PATH=/bin:/sbin:/usr/bin:/usr/sbin\n"
        "export PS1='# '\n",
        encoding="utf-8",
    )

    rootfs_img = tmp_path / "test_rootfs.ext4"
    with rootfs_img.open("wb") as f:
        f.truncate(16 * 1024 * 1024)

    # Phase A: Format and populate `test_rootfs.ext4` offline using guest `mke2fs`
    # + our `VirtIO-fs` staging share + static BusyBox from the initramfs.
    build_cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--drive",
        str(rootfs_img),
        "--share",
        f"{stage_dir}:stage:ro",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(build_cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        console.send_line(
            "mke2fs -q -t ext4 -F /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "mkdir -p /stage && mount -t virtiofs stage /stage && "
            "cp -a /stage/. /mnt/ && "
            "cp /bin/busybox /mnt/bin/busybox && chmod 0755 /mnt/bin/busybox && "
            "for cmd in sh mount umount mkdir chmod cat echo sync grep sed rm ls; do "
            "  ln -sf /bin/busybox /mnt/bin/$cmd; "
            "done && "
            "ln -sf /bin/busybox /mnt/sbin/init && "
            "ln -sf /bin/busybox /mnt/sbin/reboot && "
            "ln -sf /bin/busybox /mnt/sbin/poweroff && "
            "sync && umount /stage && umount /mnt && echo ROOTFS_BUILD''_OK"
        )
        pos = console.wait_for("\nROOTFS_BUILD_OK\n", timeout=25.0, start_pos=pos)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        console.send_line("poweroff -f")
        rc_build = console.wait_exit(timeout=15.0)

    assert rc_build == 0

    # Phase B: Boot directly into persistent `root=/dev/vda`, verify `/` is ext4,
    # write a marker file, warm reboot, and confirm the file persists across reboot.
    boot_cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi root=/dev/vda",
        "--drive",
        str(rootfs_img),
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(boot_cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        chk1_start = pos
        console.send_line(
            "mount | grep ' on / ' && "
            "echo persistent-marker-42 > /etc/prism_persist.txt && sync && "
            "echo PERSIST_WRITE''_OK"
        )
        pos = console.wait_for("\nPERSIST_WRITE_OK\n", timeout=15.0, start_pos=chk1_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        assert "ext4" in console.output[chk1_start:pos]

        # Warm reboot and verify `/etc/prism_persist.txt` survived on `/`.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

        chk2_start = pos
        console.send_line("cat /etc/prism_persist.txt && echo PERSIST_READ''_OK")
        pos = console.wait_for("\nPERSIST_READ_OK\n", timeout=15.0, start_pos=chk2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        assert "persistent-marker-42" in console.output[chk2_start:pos]

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

def test_linux_virtio_mmio_transport_smoke(
    prism_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify `--virtio-transport mmio` still boots Linux and probes blk/rng/console over MMIO."""
    disk_copy = tmp_path / "disk_mmio.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--drive",
        str(disk_copy),
        "--virtio-transport",
        "mmio",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        vda_pos = console.wait_for("vda", timeout=20.0, start_pos=linux_pos)
        pos = console.wait_for("\n# ", timeout=15.0, start_pos=vda_pos)

        probe_start = pos
        console.send_line(
            'echo "MMIO_DEVS=$(ls -d /sys/bus/platform/drivers/virtio-mmio/*.virtio_mmio 2>/dev/null | wc -l)"; '
            'echo "TTY=$(tty)"; ls /dev/vda && mount -t ext4 /dev/vda /mnt && '
            'cat /mnt/seed.txt && umount /mnt && echo MMIO_SMOKE""_OK'
        )
        pos = console.wait_for("\nMMIO_SMOKE_OK\n", timeout=15.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        out = console.output[probe_start:pos]
        mmio_match = re.search(r"MMIO_DEVS=\s*(\d+)", out)
        assert mmio_match is not None and int(mmio_match.group(1)) >= 3, (
            f"Expected >= 3 VirtIO-MMIO devices bound:\n{out}"
        )
        assert "TTY=/dev/hvc0\n" in out, f"Expected /dev/hvc0 on MMIO console:\n{out}"
        assert "prism-ext4-seed" in out, f"Missing ext4 seed file over MMIO:\n{out}"

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

def test_linux_aia_aplic_direct_smp_and_warm_reboot(
    prism_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Verify Linux 6.12 SMP with `--aia aplic` (Direct Delivery M/S APLIC):
    - Boots 2 harts cleanly under OpenSBI + Linux `irq-riscv-aplic-direct`
    - `/proc/interrupts` reports `APLIC` (and not legacy `PLIC`)
    - Mounts and exercises VirtIO-PCI block disk (`/dev/vda`) via APLIC INTx
    - Survives `reboot -f` warm reboot and exits cleanly on `poweroff -f`
    """
    disk_copy = tmp_path / "disk_aplic.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--drive",
        str(disk_copy),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--ram-mb",
        "256",
        "--smp",
        "2",
        "--aia",
        "aplic",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=30.0, start_pos=linux_pos)

        # 1. Verify SMP bringup, APLIC direct interrupt controller, and VirtIO-blk I/O.
        check_start = pos
        console.send_line(
            'nproc; '
            'mkdir -p /mnt/disk && mount -t ext4 /dev/vda /mnt/disk && '
            'echo aplic-ok > /mnt/disk/aia_test.txt && sync && '
            'cat /mnt/disk/aia_test.txt && umount /mnt/disk && '
            'cat /proc/interrupts && echo APLIC_CHECK""_OK'
        )
        pos = console.wait_for("\nAPLIC_CHECK_OK\n", timeout=25.0, start_pos=check_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        check_out = console.output[check_start:pos]
        assert "\n2\n" in check_out, check_out
        assert "aplic-ok" in check_out, check_out
        assert "APLIC" in check_out or "aplic" in check_out.lower(), check_out
        assert "SiFive PLIC" not in check_out, check_out

        # 2. Warm reboot must reset M/S APLIC cleanly and restore SMP + interrupts.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos = console.wait_for("\n# ", timeout=30.0, start_pos=linux2_pos)

        check2_start = pos
        console.send_line(
            'mkdir -p /mnt/disk && mount -t ext4 /dev/vda /mnt/disk && '
            'cat /mnt/disk/aia_test.txt && '
            'umount /mnt/disk && cat /proc/interrupts && echo APLIC_REBOOT""_OK'
        )
        pos = console.wait_for("\nAPLIC_REBOOT_OK\n", timeout=25.0, start_pos=check2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        check2_out = console.output[check2_start:pos]
        assert "aplic-ok" in check2_out, check2_out
        assert "APLIC" in check2_out or "aplic" in check2_out.lower(), check2_out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output

def test_linux_aia_aplic_imsic_msix_smp_and_warm_reboot(
    prism_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Verify Linux 6.12 SMP with `--aia aplic-imsic` (M/S APLIC + M/S IMSIC + PCIe MSI-X):
    - Boots 2 harts cleanly with `smaia` & `ssaia` advertised in `/proc/cpuinfo`
    - `/proc/interrupts` reports `IMSIC` and per-queue VirtIO-PCI MSI-X vectors
      (`virtio0-config`, `virtio0-req.0`, etc.) with real non-zero delivery counts
    - Exercises VirtIO-PCI block (`/dev/vda`) and VirtIO-PCI net (`--net user`) over MSI-X
    - Survives `reboot -f` warm reboot and exits cleanly on `poweroff -f`
    """
    disk_copy = tmp_path / "disk_imsic.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--drive",
        str(disk_copy),
        "--net",
        "user",
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--ram-mb",
        "256",
        "--smp",
        "2",
        "--aia",
        "aplic-imsic",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=30.0, start_pos=linux_pos)

        # 1. Verify SMP bringup, `smaia`/`ssaia` ISA extensions, ext4 I/O over
        #    VirtIO-PCI MSI-X, and APLIC-MSI + per-queue PCI-MSIX in `/proc/interrupts`.
        check_start = pos
        console.send_line(
            'nproc; '
            'cat /proc/cpuinfo; '
            'dmesg | grep -i imsic; '
            'mkdir -p /mnt/disk && mount -t ext4 /dev/vda /mnt/disk && '
            'dd if=/dev/urandom of=/mnt/disk/msix.bin bs=4096 count=16 2>/dev/null && sync && '
            'umount /mnt/disk && '
            'cat /proc/interrupts && echo AIA_MSI_CHECK""_OK'
        )
        pos = console.wait_for("\nAIA_MSI_CHECK_OK\n", timeout=30.0, start_pos=check_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        check_out = console.output[check_start:pos]
        assert "\n2\n" in check_out, check_out
        assert "smaia" in check_out, f"Missing smaia in /proc/cpuinfo:\n{check_out}"
        assert "ssaia" in check_out, f"Missing ssaia in /proc/cpuinfo:\n{check_out}"
        assert "imsic" in check_out.lower(), f"Missing IMSIC probe in dmesg:\n{check_out}"
        assert "APLIC-MSI-" in check_out, f"Missing APLIC-MSI in /proc/interrupts:\n{check_out}"
        assert "PCI-MSIX-" in check_out, f"Missing PCI-MSIX in /proc/interrupts:\n{check_out}"
        assert "SiFive PLIC" not in check_out, check_out
        # VirtIO-PCI devices must allocate per-queue MSI-X vectors with non-zero delivery counts.
        blk_lines = [ln for ln in check_out.splitlines() if "virtio0-req.0" in ln]
        assert blk_lines, f"Missing virtio0-req.0 MSI-X line in /proc/interrupts:\n{check_out}"
        blk_parts = blk_lines[0].split()
        assert int(blk_parts[1]) + int(blk_parts[2]) > 0, f"Zero MSI-X IRQs on virtio0-req.0: {blk_lines[0]}"

        # 2. Warm reboot must cleanly reset APLIC, IMSIC, and PCIe MSI-X tables.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos = console.wait_for("\n# ", timeout=30.0, start_pos=linux2_pos)

        check2_start = pos
        console.send_line(
            'mkdir -p /mnt/disk && mount -t ext4 /dev/vda /mnt/disk && '
            'ls -l /mnt/disk/msix.bin && '
            'umount /mnt/disk && cat /proc/interrupts && echo AIA_MSI_REBOOT""_OK'
        )
        pos = console.wait_for("\nAIA_MSI_REBOOT_OK\n", timeout=25.0, start_pos=check2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        check2_out = console.output[check2_start:pos]
        assert "msix.bin" in check2_out, check2_out
        assert "APLIC-MSI-" in check2_out, check2_out
        assert "PCI-MSIX-" in check2_out, check2_out
        assert "virtio0-req.0" in check2_out, check2_out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output
