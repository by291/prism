"""End-to-end hardware-accelerated AArch64 Linux 6.12 tests (macOS HVF & Linux KVM)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import shutil
import struct

import pytest

from conftest import PtyConsole
from gdb_helpers import connect_gdb_rsp, rsp_cmd
from helpers import PayloadHttpServer, pick_free_tcp_port

DEFAULT_ARM64_CMDLINE = "console=ttyAMA0 earlycon=pl011,0x09000000"

pytestmark = [pytest.mark.aarch64, pytest.mark.accel]


@dataclass(frozen=True)
class AccelBackendSpec:
    """Per-hypervisor expectations shared across HVF (macOS) and KVM (Linux)."""

    exec_mode: str
    tag: str
    irq_marker: str
    req_marker: str
    stats_header: str | None
    check_offline_cpu1: bool


_HVF_SPEC = AccelBackendSpec(
    exec_mode="hvf",
    tag="HVF",
    irq_marker="GICv2m-PCI-MSIX",
    req_marker="GICv2m-",
    stats_header=None,
    check_offline_cpu1=False,
)

_KVM_SPEC = AccelBackendSpec(
    exec_mode="kvm",
    tag="KVM",
    irq_marker="ITS-PCI-MSIX",
    req_marker="ITS-PCI-MSIX",
    stats_header="--- prism stats (kvm) ---",
    check_offline_cpu1=True,
)

_ACCEL_PARAMS = [
    pytest.param(
        _HVF_SPEC,
        id="hvf",
        marks=pytest.mark.skipif(
            platform.system() != "Darwin" or platform.machine() != "arm64",
            reason="Apple Silicon HVF tests require arm64 macOS",
        ),
    ),
    pytest.param(
        _KVM_SPEC,
        id="kvm",
        marks=pytest.mark.skipif(
            platform.system() != "Linux"
            or platform.machine() != "aarch64"
            or not os.access("/dev/kvm", os.R_OK | os.W_OK),
            reason="Linux ARM64 KVM tests require aarch64 Linux with rw access to /dev/kvm",
        ),
    ),
]


@pytest.mark.parametrize("backend", _ACCEL_PARAMS)
def test_arm64_accel_smp4_msix_blk_rng_hvc0_warm_reboot_and_no_reboot(
    backend: AccelBackendSpec,
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Boot AArch64 Linux 6.12 under `--exec <hvf|kvm> --smp 4`, verifying in-kernel
    vGIC MSI-X, VirtIO-PCI blk/rng/console, ext4 persistence across warm reboot,
    and `--console uart --no-reboot`."""
    disk_copy = tmp_path / f"arm64_{backend.exec_mode}_disk.ext4"
    shutil.copyfile(arm64_linux_artifacts["disk"], disk_copy)
    tag = backend.tag

    base_cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--exec",
        backend.exec_mode,
        "--kernel",
        str(arm64_linux_artifacts["kernel"]),
        "--initrd",
        str(arm64_linux_artifacts["initrd"]),
        "--cmdline",
        DEFAULT_ARM64_CMDLINE,
        "--drive",
        str(disk_copy),
        "--ram-mb",
        "256",
        "--smp",
        "4",
    ]

    with PtyConsole([*base_cmd, "--stats"]) as console:
        linux_pos = console.wait_for("Linux version", timeout=15.0)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

        probe_start = pos
        console.send_line(
            'uname -m; echo "CPUS=$(nproc)"; '
            'echo "PCI_DEVS=$(ls -d /sys/bus/pci/drivers/virtio-pci/0000:* 2>/dev/null | wc -l)"; '
            'ls /dev/vda; echo "TTY=$(tty)"; '
            'echo "HWRNG=$(dd if=/dev/hwrng bs=16 count=1 2>/dev/null | wc -c)"; '
            f'cat /proc/interrupts; echo {tag}_PROBE""_OK'
        )
        pos = console.wait_for(f"\n{tag}_PROBE_OK\n", timeout=15.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        info_out = console.output[probe_start:pos]

        assert "\naarch64\n" in info_out, info_out
        assert "CPUS=4\n" in info_out, info_out
        pci_match = re.search(r"PCI_DEVS=\s*(\d+)", info_out)
        assert pci_match is not None and int(pci_match.group(1)) >= 3, info_out
        assert "/dev/vda" in info_out, info_out
        assert "TTY=/dev/hvc0\n" in info_out, info_out
        hwrng_match = re.search(r"HWRNG=\s*(\d+)", info_out)
        assert hwrng_match is not None and int(hwrng_match.group(1)) == 16, info_out
        assert backend.irq_marker in info_out, (
            f"Expected live {backend.irq_marker} interrupts in /proc/interrupts:\n{info_out}"
        )

        # Verify ext4 read/write persistence and non-zero MSI-X delivery.
        marker_text = f"{backend.exec_mode}_persist"
        ext4_start = pos
        console.send_line(
            "e2fsck -fn /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/seed.txt && "
            f"echo {marker_text} > /mnt/{backend.exec_mode}_check.txt && "
            "sync && umount /mnt && "
            f"cat /proc/interrupts | grep {backend.req_marker} && echo {tag}_EXT4''_OK"
        )
        pos = console.wait_for(f"\n{tag}_EXT4_OK\n", timeout=20.0, start_pos=ext4_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        ext4_out = console.output[ext4_start:pos]
        assert "\nprism-ext4-seed\n" in ext4_out, ext4_out
        req_lines = [
            ln
            for ln in ext4_out.splitlines()
            if "req.0" in ln and backend.req_marker in ln
        ]
        assert req_lines, f"Missing virtio blk req.0 {backend.req_marker} line:\n{ext4_out}"
        req_parts = req_lines[0].split()
        assert sum(int(req_parts[i]) for i in range(1, 5)) > 0, req_lines[0]

        # Warm reboot via PSCI SYSTEM_RESET must recreate VM + vGIC cleanly and keep ext4 data.
        rb_start = pos
        console.send_line("reboot -f")
        linux2_pos = console.wait_for("Linux version", timeout=15.0, start_pos=rb_start)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux2_pos)

        rb_chk = pos
        console.send_line(
            'echo "RB_CPUS=$(nproc)"; '
            f"mount -t ext4 /dev/vda /mnt && cat /mnt/{backend.exec_mode}_check.txt && umount /mnt && "
            f'echo {tag}_REBOOT""_OK'
        )
        pos = console.wait_for(f"\n{tag}_REBOOT_OK\n", timeout=15.0, start_pos=rb_chk)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        rb_out = console.output[rb_chk:pos]
        assert "RB_CPUS=4\n" in rb_out, rb_out
        assert f"\n{marker_text}\n" in rb_out, rb_out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        stderr_text = console.stderr_text
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    if backend.stats_header is not None:
        assert backend.stats_header in stderr_text
    assert "vm_exits=" in stderr_text

    # Verify `--console uart` and `--no-reboot`.
    with PtyConsole([*base_cmd, "--console", "uart", "--no-reboot"]) as console:
        linux_pos = console.wait_for("Linux version", timeout=15.0)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)
        tty_start = pos
        console.send_line('echo "TTY=$(tty)"; reboot -f')
        exit_code = console.wait_exit(timeout=15.0)
        uart_out = console.output[tty_start:]

    assert exit_code == 0
    assert "TTY=/dev/ttyAMA0\n" in uart_out, uart_out


@pytest.mark.parametrize("backend", _ACCEL_PARAMS)
def test_arm64_accel_virtio_net_and_virtio_fs_dma(
    backend: AccelBackendSpec,
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify VirtIO-net (`--net user`) HTTP reachability and VirtIO-fs (`--share`)
    DMA read/write under `--exec <hvf|kvm> --smp 2`."""
    tag = backend.tag
    share_dir = tmp_path / f"{backend.exec_mode}_share"
    share_dir.mkdir()
    host_msg = f"hello-from-{backend.exec_mode}-host\n"
    guest_msg = f"written-from-{backend.exec_mode}-guest\n"
    (share_dir / "hello.txt").write_text(host_msg, encoding="utf-8")

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--exec",
        backend.exec_mode,
        "--kernel",
        str(arm64_linux_artifacts["kernel"]),
        "--initrd",
        str(arm64_linux_artifacts["initrd"]),
        "--cmdline",
        DEFAULT_ARM64_CMDLINE,
        "--ram-mb",
        "256",
        "--smp",
        "2",
        "--net",
        "user",
        "--share",
        f"{share_dir}:hostfs:rw",
    ]

    with PayloadHttpServer(f"{tag}_NET_HTTP_OK\n".encode("ascii")) as srv:
        with PtyConsole(cmd) as console:
            linux_pos = console.wait_for("Linux version", timeout=15.0)
            pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

            # 1. Mount VirtIO-fs over DMA virtqueues (no BAR4 DAX) and read/write.
            fs_start = pos
            console.send_line(
                "mkdir -p /mnt/fs && mount -t virtiofs hostfs /mnt/fs && "
                "cat /mnt/fs/hello.txt && "
                f"echo {guest_msg.strip()} > /mnt/fs/reply.txt && "
                f"sync && umount /mnt/fs && echo {tag}_FS''_OK"
            )
            pos = console.wait_for(f"\n{tag}_FS_OK\n", timeout=20.0, start_pos=fs_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert host_msg.strip() in console.output[fs_start:pos]

            # 2. Configure VirtIO-net via DHCP and fetch from host HTTP server (`10.0.2.2`).
            net_start = pos
            console.send_line(
                "ip link set eth0 up && udhcpc -q -n -i eth0 -s /usr/share/udhcpc/default.script "
                "2>/dev/null || ip addr add 10.0.2.15/24 dev eth0 && ip route add default via 10.0.2.2; "
                f"wget -qO- http://10.0.2.2:{srv.port}/payload && echo {tag}_NET''_OK"
            )
            pos = console.wait_for(f"\n{tag}_NET_OK\n", timeout=20.0, start_pos=net_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert f"{tag}_NET_HTTP_OK" in console.output[net_start:pos]

            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)

    assert exit_code == 0
    assert (share_dir / "reply.txt").read_text(encoding="utf-8") == guest_msg


@pytest.mark.gdb
@pytest.mark.parametrize("backend", _ACCEL_PARAMS)
def test_arm64_accel_gdb_initial_pause_step_breakpoint_and_boot(
    backend: AccelBackendSpec,
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
) -> None:
    """Verify `--exec <hvf|kvm> --smp 2 --gdb` initial entry pause, register read,
    hardware single-step, hardware breakpoint, detach, and full SMP2 Linux boot."""
    tag = backend.tag
    gdb_port = pick_free_tcp_port()
    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--exec",
        backend.exec_mode,
        "--kernel",
        str(arm64_linux_artifacts["kernel"]),
        "--initrd",
        str(arm64_linux_artifacts["initrd"]),
        "--cmdline",
        DEFAULT_ARM64_CMDLINE,
        "--ram-mb",
        "256",
        "--smp",
        "2",
        "--gdb",
        f"127.0.0.1:{gdb_port}",
    ]

    with PtyConsole(cmd) as console:
        sock = connect_gdb_rsp(gdb_port, timeout=10.0)
        try:
            stop_reply = rsp_cmd(sock, "?")
            assert stop_reply.startswith("T05"), stop_reply

            if backend.check_offline_cpu1:
                cpu1_extra_hex = rsp_cmd(sock, "qThreadExtraInfo,2")
                cpu1_extra = bytes.fromhex(cpu1_extra_hex).decode("ascii", errors="replace")
                assert "OFF" in cpu1_extra, (
                    f"Expected offline CPU 1 label before PSCI CPU_ON: {cpu1_extra!r}"
                )

            pc0_hex = rsp_cmd(sock, "p20")
            pc0 = struct.unpack("<Q", bytes.fromhex(pc0_hex))[0]
            assert pc0 >= 0x4000_0000, f"Unexpected ARM64 entry PC: 0x{pc0:x}"

            # Hardware single-step past the 2-instruction ARM64 Image header
            # (`code0` + `b primary_entry`) so we land inside `primary_entry`.
            step1 = rsp_cmd(sock, "s")
            assert step1.startswith("T05"), step1
            pc1 = struct.unpack("<Q", bytes.fromhex(rsp_cmd(sock, "p20")))[0]
            assert pc1 == pc0 + 4, f"Expected step 1 at 0x{pc0 + 4:x}, got 0x{pc1:x}"

            step2 = rsp_cmd(sock, "s")
            assert step2.startswith("T05"), step2
            pc2 = struct.unpack("<Q", bytes.fromhex(rsp_cmd(sock, "p20")))[0]
            assert pc2 != pc1 and pc2 != pc1 + 4, (
                f"Expected branch to primary_entry from 0x{pc1:x}, got 0x{pc2:x}"
            )

            # Set hardware breakpoint at `pc2 + 4`, continue, hit it, remove (`z1`), detach (`D`).
            bp_addr = pc2 + 4
            assert rsp_cmd(sock, f"Z1,{bp_addr:x},4") == "OK"
            bp_stop = rsp_cmd(sock, "c")
            assert bp_stop.startswith("T05"), bp_stop
            pc3 = struct.unpack("<Q", bytes.fromhex(rsp_cmd(sock, "p20")))[0]
            assert pc3 == bp_addr, f"Expected BP hit at 0x{bp_addr:x}, got 0x{pc3:x}"

            assert rsp_cmd(sock, f"z1,{bp_addr:x},4") == "OK"
            assert rsp_cmd(sock, "D") == "OK"
        finally:
            sock.close()

        linux_pos = console.wait_for("Linux version", timeout=15.0)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)
        console.send_line(f'echo "GDB_{tag}_CPUS=$(nproc)"; poweroff -f')
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output[pos:]

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert f"GDB_{tag}_CPUS=2\n" in full_output, full_output
