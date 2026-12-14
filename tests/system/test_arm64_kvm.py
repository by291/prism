"""End-to-end Linux ARM64 KVM (`--exec kvm`) AArch64 Linux 6.12 system tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import struct
import threading
import time

import pytest

from conftest import PtyConsole

DEFAULT_ARM64_CMDLINE = "console=ttyAMA0 earlycon=pl011,0x09000000"

pytestmark = pytest.mark.skipif(
    platform.system() != "Linux"
    or platform.machine() != "aarch64"
    or not os.access("/dev/kvm", os.R_OK | os.W_OK),
    reason="Linux ARM64 KVM tests require aarch64 Linux with rw access to /dev/kvm",
)


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rsp_packet(payload: str) -> bytes:
    cksum = sum(payload.encode("ascii")) & 0xFF
    return f"${payload}#{cksum:02x}".encode("ascii")


def _rsp_recv(sock: socket.socket, timeout: float = 10.0) -> str:
    sock.settimeout(timeout)
    buf = bytearray()
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            raise EOFError(f"GDB socket closed mid-packet: {buf!r}")
        buf.extend(chunk)
        dollar = buf.find(b"$")
        if dollar < 0:
            continue
        hash_idx = buf.find(b"#", dollar)
        if hash_idx >= 0 and len(buf) >= hash_idx + 3:
            payload = buf[dollar + 1 : hash_idx].decode("ascii", errors="replace")
            sock.sendall(b"+")
            return payload


def _rsp_cmd(sock: socket.socket, cmd: str, timeout: float = 10.0) -> str:
    sock.sendall(_rsp_packet(cmd))
    return _rsp_recv(sock, timeout=timeout)


def test_arm64_kvm_smp4_its_msix_blk_rng_hvc0_warm_reboot_and_no_reboot(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Boot AArch64 Linux 6.12 under `--exec kvm --smp 4`, verifying KVM in-kernel
    vGICv3 + ITS MSI-X, VirtIO-PCI blk/rng/console, ext4 persistence across warm
    reboot, and `--console uart --no-reboot`."""
    disk_copy = tmp_path / "arm64_kvm_disk.ext4"
    shutil.copyfile(arm64_linux_artifacts["disk"], disk_copy)

    base_cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--exec",
        "kvm",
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
            'cat /proc/interrupts; echo KVM_PROBE""_OK'
        )
        pos = console.wait_for("\nKVM_PROBE_OK\n", timeout=15.0, start_pos=probe_start)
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
        assert "ITS-PCI-MSIX" in info_out, (
            f"Expected live KVM vGIC-ITS MSI-X interrupts in /proc/interrupts:\n{info_out}"
        )

        # Verify ext4 read/write persistence and non-zero ITS MSI-X delivery.
        ext4_start = pos
        console.send_line(
            "e2fsck -fn /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/seed.txt && "
            "echo kvm_its_persist > /mnt/kvm_check.txt && "
            "sync && umount /mnt && "
            "cat /proc/interrupts | grep ITS-PCI-MSIX && echo KVM_EXT4''_OK"
        )
        pos = console.wait_for("\nKVM_EXT4_OK\n", timeout=20.0, start_pos=ext4_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        ext4_out = console.output[ext4_start:pos]
        assert "\nprism-ext4-seed\n" in ext4_out, ext4_out
        req_lines = [
            ln for ln in ext4_out.splitlines() if "req.0" in ln and "ITS-PCI-MSIX" in ln
        ]
        assert req_lines, f"Missing virtio blk req.0 ITS-MSI line:\n{ext4_out}"
        req_parts = req_lines[0].split()
        assert sum(int(req_parts[i]) for i in range(1, 5)) > 0, req_lines[0]

        # Warm reboot via in-kernel PSCI SYSTEM_RESET must recreate VM + vGIC/ITS cleanly.
        rb_start = pos
        console.send_line("reboot -f")
        linux2_pos = console.wait_for("Linux version", timeout=15.0, start_pos=rb_start)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux2_pos)

        rb_chk = pos
        console.send_line(
            'echo "RB_CPUS=$(nproc)"; '
            "mount -t ext4 /dev/vda /mnt && cat /mnt/kvm_check.txt && umount /mnt && "
            'echo KVM_REBOOT""_OK'
        )
        pos = console.wait_for("\nKVM_REBOOT_OK\n", timeout=15.0, start_pos=rb_chk)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        rb_out = console.output[rb_chk:pos]
        assert "RB_CPUS=4\n" in rb_out, rb_out
        assert "\nkvm_its_persist\n" in rb_out, rb_out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        stderr_text = console.stderr_text
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "--- prism stats (kvm) ---" in stderr_text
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


def test_arm64_kvm_virtio_net_and_virtio_fs_dma(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify VirtIO-net (`--net user`) HTTP reachability and VirtIO-fs (`--share`)
    DMA read/write under `--exec kvm --smp 2`."""
    share_dir = tmp_path / "kvm_share"
    share_dir.mkdir()
    (share_dir / "hello.txt").write_text("hello-from-kvm-host\n", encoding="utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b"KVM_NET_HTTP_OK\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    http_port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--exec",
        "kvm",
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

    try:
        with PtyConsole(cmd) as console:
            linux_pos = console.wait_for("Linux version", timeout=15.0)
            pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

            # 1. Mount VirtIO-fs over DMA virtqueues (no BAR4 DAX) and read/write.
            fs_start = pos
            console.send_line(
                "mkdir -p /mnt/fs && mount -t virtiofs hostfs /mnt/fs && "
                "cat /mnt/fs/hello.txt && "
                "echo written-from-kvm-guest > /mnt/fs/reply.txt && "
                "sync && umount /mnt/fs && echo KVM_FS''_OK"
            )
            pos = console.wait_for("\nKVM_FS_OK\n", timeout=20.0, start_pos=fs_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert "hello-from-kvm-host" in console.output[fs_start:pos]

            # 2. Configure VirtIO-net via DHCP and fetch from host HTTP server (`10.0.2.2`).
            net_start = pos
            console.send_line(
                "ip link set eth0 up && udhcpc -q -n -i eth0 -s /usr/share/udhcpc/default.script "
                "2>/dev/null || ip addr add 10.0.2.15/24 dev eth0 && ip route add default via 10.0.2.2; "
                f"wget -qO- http://10.0.2.2:{http_port}/ && echo KVM_NET''_OK"
            )
            pos = console.wait_for("\nKVM_NET_OK\n", timeout=20.0, start_pos=net_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert "KVM_NET_HTTP_OK" in console.output[net_start:pos]

            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)
    finally:
        server.shutdown()
        server.server_close()

    assert exit_code == 0
    assert (share_dir / "reply.txt").read_text(encoding="utf-8") == "written-from-kvm-guest\n"


def test_arm64_kvm_gdb_initial_pause_step_breakpoint_and_boot(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
) -> None:
    """Verify `--exec kvm --smp 2 --gdb` initial entry pause after N-vCPU topology
    finalization, live `(OFF)` state on CPU 1, register inspection, hardware
    single-step, hardware breakpoint, and full Linux SMP2 boot after detach."""
    gdb_port = _pick_free_tcp_port()
    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--exec",
        "kvm",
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
        sock: socket.socket | None = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection(("127.0.0.1", gdb_port), timeout=1.0)
                break
            except OSError:
                time.sleep(0.05)
        assert sock is not None, f"Failed to connect to KVM GDB stub:\n{console.stderr_text}"

        try:
            # 1. Inspect initial stop reason, offline secondary CPU label, & entry PC (`reg 32`).
            stop_reply = _rsp_cmd(sock, "?")
            assert stop_reply.startswith("T05"), stop_reply

            cpu1_extra_hex = _rsp_cmd(sock, "qThreadExtraInfo,2")
            cpu1_extra = bytes.fromhex(cpu1_extra_hex).decode("ascii", errors="replace")
            assert "OFF" in cpu1_extra, f"Expected offline CPU 1 label before PSCI CPU_ON: {cpu1_extra!r}"

            pc0_hex = _rsp_cmd(sock, "p20")
            pc0 = struct.unpack("<Q", bytes.fromhex(pc0_hex))[0]
            assert pc0 >= 0x4000_0000, f"Unexpected ARM64 entry PC: 0x{pc0:x}"

            # 2. Hardware single-step past the 2-instruction ARM64 Image header
            #    (`code0` + `b primary_entry`) so we land inside `primary_entry`.
            step1 = _rsp_cmd(sock, "s")
            assert step1.startswith("T05"), step1
            pc1_hex = _rsp_cmd(sock, "p20")
            pc1 = struct.unpack("<Q", bytes.fromhex(pc1_hex))[0]
            assert pc1 == pc0 + 4, f"Expected step 1 at 0x{pc0 + 4:x}, got 0x{pc1:x}"

            step2 = _rsp_cmd(sock, "s")
            assert step2.startswith("T05"), step2
            pc2_hex = _rsp_cmd(sock, "p20")
            pc2 = struct.unpack("<Q", bytes.fromhex(pc2_hex))[0]
            assert pc2 != pc1 and pc2 != pc1 + 4, (
                f"Expected branch to primary_entry from 0x{pc1:x}, got 0x{pc2:x}"
            )

            # 3. Set hardware breakpoint at `pc2 + 4`, continue, hit it,
            #    remove it (`z1`), and detach (`D`) so Linux boots cleanly to prompt!
            bp_addr = pc2 + 4
            assert _rsp_cmd(sock, f"Z1,{bp_addr:x},4") == "OK"
            bp_stop = _rsp_cmd(sock, "c")
            assert bp_stop.startswith("T05"), bp_stop
            pc3_hex = _rsp_cmd(sock, "p20")
            pc3 = struct.unpack("<Q", bytes.fromhex(pc3_hex))[0]
            assert pc3 == bp_addr, f"Expected BP hit at 0x{bp_addr:x}, got 0x{pc3:x}"

            assert _rsp_cmd(sock, f"z1,{bp_addr:x},4") == "OK"
            assert _rsp_cmd(sock, "D") == "OK"
        finally:
            sock.close()

        linux_pos = console.wait_for("Linux version", timeout=15.0)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)
        console.send_line('echo "GDB_KVM_CPUS=$(nproc)"; poweroff -f')
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output[pos:]

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "GDB_KVM_CPUS=2\n" in full_output, full_output
