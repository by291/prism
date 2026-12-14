"""Headless upstream AArch64 Linux 6.12 + BusyBox + GICv3 ITS + VirtIO system tests."""

from __future__ import annotations

import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import termios
import threading
import time

import pytest

from conftest import PtyConsole, parse_prism_stats

DEFAULT_ARM64_CMDLINE = "console=ttyAMA0 earlycon=pl011,0x09000000"


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"VNC socket closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _rfb38_connect(port: int) -> tuple[socket.socket, int, int, str]:
    sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    banner = _recv_exact(sock, 12)
    assert banner == b"RFB 003.008\n", f"Unexpected RFB banner: {banner!r}"
    sock.sendall(b"RFB 003.008\n")

    n_sec = _recv_exact(sock, 1)[0]
    sec_types = _recv_exact(sock, n_sec)
    assert 1 in sec_types, f"RFB security type None (1) not offered: {sec_types!r}"
    sock.sendall(b"\x01")
    sec_res = struct.unpack("!I", _recv_exact(sock, 4))[0]
    assert sec_res == 0, f"RFB SecurityResult failed: {sec_res}"

    sock.sendall(b"\x01")  # ClientInit(shared=1)
    init_hdr = _recv_exact(sock, 24)
    fb_w, fb_h = struct.unpack("!HH", init_hdr[:4])
    name_len = struct.unpack("!I", init_hdr[20:24])[0]
    name = _recv_exact(sock, name_len).decode("utf-8", errors="replace")
    return sock, fb_w, fb_h, name


def _rfb_fetch_raw_rect(
    sock: socket.socket, x: int, y: int, w: int, h: int
) -> tuple[int, int, int, int, bytes]:
    sock.sendall(struct.pack("!BBHHHH", 3, 0, x, y, w, h))  # non-incremental
    msg_type, _pad, n_rects = struct.unpack("!BBH", _recv_exact(sock, 4))
    assert msg_type == 0 and n_rects >= 1
    rx = ry = rw = rh = 0
    pixels = b""
    for _ in range(n_rects):
        rx, ry, rw, rh, enc = struct.unpack("!HHHHi", _recv_exact(sock, 12))
        if enc == 0:  # Raw 32-bpp BGRX
            pixels = _recv_exact(sock, rw * rh * 4)
    return rx, ry, rw, rh, pixels


def _parse_linux_input_events(hex_text: str) -> list[tuple[int, int, int]]:
    raw = bytes.fromhex("".join(hex_text.split()))
    events: list[tuple[int, int, int]] = []
    for off in range(0, len(raw) - (len(raw) % 24), 24):
        _sec, _usec, ev_type, ev_code, ev_val = struct.unpack_from("<qqHHi", raw, off)
        events.append((ev_type, ev_code, ev_val))
    return events


def test_arm64_linux_smp2_pci_its_msix_blk_rng_rtc_hvc0_reboot_and_no_reboot(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Boot AArch64 Linux 6.12 under `--smp 2`, verify GICv3 ITS-MSI, VirtIO-PCI
    blk/rng/console, PL031 RTC, hvc0 SIGWINCH & Ctrl+C, warm PSCI reboot, and `--no-reboot`."""
    disk_copy = tmp_path / "arm64_disk_smp2.ext4"
    shutil.copyfile(arm64_linux_artifacts["disk"], disk_copy)

    base_cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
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
        "2",
    ]

    with PtyConsole([*base_cmd, "--stats"]) as console:
        linux_pos = console.wait_for("Linux version", timeout=20.0)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

        # 1. Verify architecture, SMP bringup, VirtIO-PCI binding, hvc0 console,
        #    PL031 RTC DT node (and UTC sync when `CONFIG_RTC_DRV_PL031` is enabled),
        #    VirtIO-RNG, and GICv3 ITS-MSI in `/proc/interrupts`.
        host_epoch = int(time.time())
        probe_start = pos
        console.send_line(
            'uname -m; echo "CPUS=$(nproc)"; '
            'echo "PCI_DEVS=$(ls -d /sys/bus/pci/drivers/virtio-pci/0000:* 2>/dev/null | wc -l)"; '
            'ls /dev/vda; echo "TTY=$(tty)"; '
            'echo "PL031_DT=$(tr -d "\\0" < /proc/device-tree/pl031@9010000/compatible 2>/dev/null)"; '
            'if [ -c /dev/rtc0 ]; then echo "EPOCH=$(date -u +%s)"; else echo "EPOCH=NO_RTC_DRV"; fi; '
            'echo "HWRNG=$(dd if=/dev/hwrng bs=16 count=1 2>/dev/null | wc -c)"; '
            'cat /proc/interrupts; echo ARM64_PROBE""_OK'
        )
        pos = console.wait_for("\nARM64_PROBE_OK\n", timeout=20.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        info_out = console.output[probe_start:pos]

        assert "\naarch64\n" in info_out, f"Unexpected uname -m:\n{info_out}"
        assert "CPUS=2\n" in info_out, f"Expected 2 AArch64 CPUs:\n{info_out}"
        pci_match = re.search(r"PCI_DEVS=\s*(\d+)", info_out)
        assert pci_match is not None and int(pci_match.group(1)) >= 3, (
            f"Expected >= 3 VirtIO-PCI devices (blk/rng/console) bound:\n{info_out}"
        )
        assert "/dev/vda" in info_out, f"Missing /dev/vda:\n{info_out}"
        assert "TTY=/dev/hvc0\n" in info_out, f"Expected shell on /dev/hvc0:\n{info_out}"
        assert "arm,pl031" in info_out, f"Missing PL031 RTC device-tree node:\n{info_out}"

        epoch_match = re.search(r"EPOCH=(\d+)", info_out)
        if epoch_match is not None:
            guest_epoch = int(epoch_match.group(1))
            assert abs(guest_epoch - host_epoch) <= 30, (
                f"PL031 RTC drift too large: guest={guest_epoch}, host={host_epoch}"
            )

        hwrng_match = re.search(r"HWRNG=\s*(\d+)", info_out)
        assert hwrng_match is not None and int(hwrng_match.group(1)) == 16, (
            f"Unexpected /dev/hwrng read count:\n{info_out}"
        )

        assert "ITS-PCI-MSIX" in info_out or "ITS-MSI" in info_out, (
            f"Expected live GICv3 ITS-MSI LPI interrupts in /proc/interrupts:\n{info_out}"
        )
        blk_lines = [
            ln for ln in info_out.splitlines() if "ITS-" in ln and "virtio" in ln
        ]
        assert blk_lines, f"Missing VirtIO ITS-MSI lines in /proc/interrupts:\n{info_out}"

        # 2. Verify ext4 integrity, read/write persistence, and non-zero ITS-MSI delivery count.
        ext4_start = pos
        console.send_line(
            "e2fsck -fn /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/seed.txt && "
            "echo arm64_its_persist > /mnt/arm64_check.txt && "
            "sync && umount /mnt && "
            "cat /proc/interrupts | grep ITS- && echo EXT4_ARM64''_OK"
        )
        pos = console.wait_for("\nEXT4_ARM64_OK\n", timeout=25.0, start_pos=ext4_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        ext4_out = console.output[ext4_start:pos]
        assert "\nprism-ext4-seed\n" in ext4_out, ext4_out
        req_lines = [ln for ln in ext4_out.splitlines() if "req.0" in ln and "ITS-" in ln]
        assert req_lines, f"Missing virtio blk req.0 ITS-MSI line:\n{ext4_out}"
        req_parts = req_lines[0].split()
        assert int(req_parts[1]) + int(req_parts[2]) > 0, (
            f"Expected non-zero ITS-MSI delivery count on virtio blk req.0: {req_lines[0]}"
        )

        # 3. Verify `hvc0` SIGWINCH resize sync and Ctrl+C passthrough.
        assert console.master_fd is not None and console.proc is not None
        winsz = struct.pack("HHHH", 42, 120, 0, 0)
        fcntl.ioctl(console.master_fd, termios.TIOCSWINSZ, winsz)
        os.kill(console.proc.pid, signal.SIGWINCH)
        time.sleep(0.25)

        resize_start = pos
        console.send_line("stty size")
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=resize_start)
        assert "42 120" in console.output[resize_start:pos], (
            f"Expected resized hvc0 dimensions 42 120:\n{console.output[resize_start:pos]}"
        )

        sigint_start = pos
        console.send_line("sleep 30")
        time.sleep(0.3)
        console.send_bytes(b"\x03")
        pos = console.wait_for("# ", timeout=10.0, start_pos=sigint_start + len("sleep 30"))
        console.send_line('echo AFTER_SIGINT""_OK')
        pos = console.wait_for("\nAFTER_SIGINT_OK\n", timeout=10.0, start_pos=pos)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)

        # 4. Warm reboot via PSCI `SYSTEM_RESET` must reset GICv3/ITS/PCIe cleanly
        #    and preserve persisted ext4 writes.
        rb_start = pos
        console.send_line("reboot -f")
        linux2_pos = console.wait_for("Linux version", timeout=25.0, start_pos=rb_start)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux2_pos)

        rb_chk_start = pos
        console.send_line(
            'echo "RB_CPUS=$(nproc)"; '
            "mount -t ext4 /dev/vda /mnt && cat /mnt/arm64_check.txt && umount /mnt && "
            'echo "ITS_CNT=$(cat /proc/interrupts | grep -c ITS-)"; echo WARM_REBOOT""_OK'
        )
        pos = console.wait_for("\nWARM_REBOOT_OK\n", timeout=20.0, start_pos=rb_chk_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        rb_out = console.output[rb_chk_start:pos]
        assert "RB_CPUS=2\n" in rb_out, rb_out
        assert "\narm64_its_persist\n" in rb_out, rb_out
        its_cnt_m = re.search(r"ITS_CNT=(\d+)", rb_out)
        assert its_cnt_m is not None and int(its_cnt_m.group(1)) >= 6, rb_out

        # 5. Clean shutdown via PSCI `SYSTEM_OFF`.
        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        stats = parse_prism_stats(console.stderr_text)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "can't access tty" not in full_output
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output
    assert stats.get("guest_insns", 0) > 0

    # 6. Verify `--console uart` (/dev/ttyAMA0) and `--no-reboot` single-boot exit.
    with PtyConsole([*base_cmd, "--console", "uart", "--no-reboot"]) as console:
        linux_pos = console.wait_for("Linux version", timeout=20.0)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

        tty_start = pos
        console.send_line('echo "TTY=$(tty)"')
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=tty_start)
        assert "TTY=/dev/ttyAMA0\n" in console.output[tty_start:pos], (
            f"Expected PL011 UART fallback /dev/ttyAMA0:\n{console.output[tty_start:pos]}"
        )

        console.send_line("reboot -f")
        exit_code = console.wait_exit(timeout=15.0)
        no_reboot_output = console.output

    assert exit_code == 0, f"prism --no-reboot exited with {exit_code}"
    assert no_reboot_output.count("Linux version") == 1, (
        f"Expected single Linux boot under --no-reboot:\n{no_reboot_output[-2000:]}"
    )


def test_arm64_linux_virtio_mmio_transport(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify `--arch aarch64 --virtio-transport mmio` probes blk/rng/console/net/fs over MMIO."""
    disk_copy = tmp_path / "arm64_disk_mmio.ext4"
    shutil.copyfile(arm64_linux_artifacts["disk"], disk_copy)

    share_dir = tmp_path / "mmio_share"
    share_dir.mkdir()
    (share_dir / "mmio_hello.txt").write_text("arm64-mmio-virtiofs-ok\n", encoding="utf-8")

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--kernel",
        str(arm64_linux_artifacts["kernel"]),
        "--initrd",
        str(arm64_linux_artifacts["initrd"]),
        "--cmdline",
        DEFAULT_ARM64_CMDLINE,
        "--drive",
        str(disk_copy),
        "--net",
        "user",
        "--share",
        f"{share_dir}:host",
        "--virtio-transport",
        "mmio",
        "--ram-mb",
        "256",
        "--smp",
        "2",
    ]

    with PtyConsole(cmd) as console:
        linux_pos = console.wait_for("Linux version", timeout=20.0)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

        probe_start = pos
        console.send_line(
            'echo "MMIO_DEVS=$(ls -d /sys/bus/platform/drivers/virtio-mmio/*.virtio_mmio 2>/dev/null | wc -l)"; '
            'echo "TTY=$(tty)"; '
            'echo "HWRNG=$(dd if=/dev/hwrng bs=16 count=1 2>/dev/null | wc -c)"; '
            "mount -t ext4 /dev/vda /mnt && cat /mnt/seed.txt && umount /mnt && "
            "mkdir -p /mnt/host && mount -t virtiofs host /mnt/host && "
            "cat /mnt/host/mmio_hello.txt && umount /mnt/host && "
            'ip -4 addr show eth0 && echo MMIO_ARM64""_OK'
        )
        pos = console.wait_for("\nMMIO_ARM64_OK\n", timeout=25.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        out = console.output[probe_start:pos]

        mmio_match = re.search(r"MMIO_DEVS=\s*(\d+)", out)
        assert mmio_match is not None and int(mmio_match.group(1)) >= 5, (
            f"Expected >= 5 VirtIO-MMIO devices bound (blk/rng/console/net/fs):\n{out}"
        )
        assert "TTY=/dev/hvc0\n" in out, out
        assert "HWRNG=16\n" in out or re.search(r"HWRNG=\s*16\b", out), out
        assert "prism-ext4-seed" in out, out
        assert "arm64-mmio-virtiofs-ok" in out, out
        assert "10.0.2.15/24" in out, out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output


def test_arm64_linux_virtio_net_dhcp_wget_hostfwd_and_warm_reboot(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
) -> None:
    """Offline end-to-end AArch64 VirtIO-net test: DHCP, ping, 68 KiB wget, hostfwd, warm reboot."""
    bulk_payload = bytes(((i * 31 + 17) & 0xFF) for i in range(68 * 1024))
    expected_sha256 = hashlib.sha256(bulk_payload).hexdigest()

    class _PayloadHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/payload":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(bulk_payload)))
                self.end_headers()
                self.wfile.write(bulk_payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    http_server = ThreadingHTTPServer(("127.0.0.1", 0), _PayloadHandler)
    http_port = int(http_server.server_address[1])
    http_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    http_thread.start()

    fwd_port = _pick_free_tcp_port()

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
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
        "--hostfwd",
        f"tcp:127.0.0.1:{fwd_port}-:9000",
    ]

    try:
        with PtyConsole(cmd) as console:
            linux_pos = console.wait_for("Linux version", timeout=20.0)
            pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

            # 1. Verify DHCP lease (`10.0.2.15/24`), DNS (`10.0.2.3`), and ICMP ping.
            net_start = pos
            console.send_line(
                'ip addr show eth0; cat /etc/resolv.conf; ping -c 1 -W 2 10.0.2.2 && echo PING""_OK'
            )
            pos = console.wait_for("\nPING_OK\n", timeout=15.0, start_pos=net_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            net_out = console.output[net_start:pos]
            assert "10.0.2.15/24" in net_out, net_out
            assert "nameserver 10.0.2.3" in net_out, net_out

            # 2. Outbound 68 KiB HTTP download via libslirp gateway alias `10.0.2.2`.
            wget_start = pos
            console.send_line(
                f"wget -qO- http://10.0.2.2:{http_port}/payload | sha256sum"
            )
            pos = console.wait_for(expected_sha256, timeout=20.0, start_pos=wget_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

            # 3. Inbound TCP `hostfwd` (`127.0.0.1:<fwd_port>` -> guest `:9000`).
            def verify_hostfwd_roundtrip(start_pos: int, tag: str) -> int:
                console.send_line(
                    f"nc -l -p 9000 -e /bin/sh -c "
                    f"\"cat > /tmp/hf_{tag}.txt; printf 'ARM64_REPLY_{tag}\\n'\" < /dev/null & "
                    f"echo NC_STARTED''_{tag}"
                )
                cur = console.wait_for(f"\nNC_STARTED_{tag}\n", timeout=10.0, start_pos=start_pos)
                cur = console.wait_for("# ", timeout=10.0, start_pos=cur)
                time.sleep(0.25)

                with socket.create_connection(("127.0.0.1", fwd_port), timeout=5.0) as sock:
                    sock.settimeout(5.0)
                    sock.sendall(f"ARM64_HOST_{tag}\n".encode())
                    sock.shutdown(socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while True:
                        data = sock.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                reply = b"".join(chunks).decode("utf-8", errors="replace")
                assert f"ARM64_REPLY_{tag}\n" in reply, f"Unexpected hostfwd reply: {reply!r}"

                chk_start = cur
                console.send_line(f"wait; cat /tmp/hf_{tag}.txt")
                cur = console.wait_for(f"ARM64_HOST_{tag}\n", timeout=10.0, start_pos=chk_start)
                return console.wait_for("# ", timeout=10.0, start_pos=cur)

            pos = verify_hostfwd_roundtrip(pos, "boot1")

            # 4. Warm reboot must preserve `hostfwd` and restore DHCP + wget.
            rb_start = pos
            console.send_line("reboot -f")
            linux2_pos = console.wait_for("Linux version", timeout=25.0, start_pos=rb_start)
            pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux2_pos)

            wget2_start = pos
            console.send_line(
                f"wget -qO- http://10.0.2.2:{http_port}/payload | sha256sum"
            )
            pos = console.wait_for(expected_sha256, timeout=20.0, start_pos=wget2_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)
            pos = verify_hostfwd_roundtrip(pos, "boot2")

            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)
            full_output = console.output
    finally:
        http_server.shutdown()
        http_server.server_close()
        http_thread.join(timeout=5.0)

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_arm64_linux_virtio_fs_pci_dax_multiqueue_and_warm_reboot(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """End-to-end AArch64 VirtIO-fs PCI DAX (`-o dax=always`) + multi-queue ITS-MSI test."""
    outside_dir = tmp_path / "outside"
    rw_dir = tmp_path / "dax_rw"
    ro_dir = tmp_path / "dax_ro"
    outside_dir.mkdir()
    rw_dir.mkdir()
    ro_dir.mkdir()

    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("TOP_SECRET_ARM64_DATA\n", encoding="utf-8")
    os.symlink(secret_file, rw_dir / "escape_link")

    (rw_dir / "host_seed.txt").write_text("arm64-dax-seed-payload\n", encoding="utf-8")
    (ro_dir / "ro_note.txt").write_text("arm64-dax-readonly-data\n", encoding="utf-8")

    host_bulk = bytes(((i * 73 + 19) & 0xFF) for i in range(192 * 1024))
    host_bulk_sha = hashlib.sha256(host_bulk).hexdigest()
    (rw_dir / "host_bulk.bin").write_bytes(host_bulk)

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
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
        "--virtio-fs-queues",
        "2",
        "--virtio-fs-dax-mb",
        "64",
        "--share",
        f"{rw_dir}:daxrw",
        "--share",
        f"{ro_dir}:daxro:ro",
    ]

    with PtyConsole(cmd) as console:
        linux_pos = console.wait_for("Linux version", timeout=20.0)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

        boot1_start = pos
        console.send_line(
            'dmesg | grep -E "Cache len: 0x4000000|BAR 4 .*64bit pref"; '
            'cat /proc/interrupts | grep virtio; '
            "mkdir -p /mnt/rw /mnt/ro && "
            "if mount -t virtiofs -o dax=always daxrw /mnt/rw 2>/dev/null; then "
            "  echo DAX_MODE=dax; mount -t virtiofs -o dax=always,ro daxro /mnt/ro; "
            "else "
            "  echo DAX_MODE=nodax; mount -t virtiofs daxrw /mnt/rw && mount -t virtiofs -o ro daxro /mnt/ro; "
            "fi && "
            "grep virtiofs /proc/mounts && "
            'echo "SEED=$(cat /mnt/rw/host_seed.txt)" && '
            'echo "RO=$(cat /mnt/ro/ro_note.txt)" && '
            "sha256sum /mnt/rw/host_bulk.bin && "
            "cp /mnt/rw/host_bulk.bin /mnt/rw/guest_bulk.bin && "
            "echo guest-arm64-dax > /mnt/rw/guest_out.txt && "
            "dd if=/dev/zero of=/mnt/rw/dax_zero.bin bs=4096 count=4 2>/dev/null && "
            "truncate -s 1024 /mnt/rw/dax_zero.bin && "
            "truncate -s 8192 /mnt/rw/dax_zero.bin && "
            "sync && "
            'echo "ZERO_SZ=$(wc -c < /mnt/rw/dax_zero.bin)" && '
            "(touch /mnt/ro/fail.txt 2>&1 || echo RO_REJECT''_OK); "
            "(cat /mnt/rw/escape_link 2>&1 || echo ESCAPE_BLOCKED''_OK); "
            "umount /mnt/rw /mnt/ro && echo DAX_ARM64_BOOT1''_OK"
        )
        pos = console.wait_for("\nDAX_ARM64_BOOT1_OK\n", timeout=30.0, start_pos=boot1_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        boot1_out = console.output[boot1_start:pos]

        assert "BAR 4 [mem 0x400000000-0x403ffffff 64bit pref]: assigned" in boot1_out, (
            f"Missing 64 MiB PCIe BAR4 DAX window assignment:\n{boot1_out}"
        )
        assert "requests.0" in boot1_out and "requests.1" in boot1_out, (
            f"Expected 2 VirtIO-fs ITS-MSI request queues:\n{boot1_out}"
        )
        assert "ITS-MSI" in boot1_out or "ITS-PCI-MSIX" in boot1_out, boot1_out
        if "DAX_MODE=dax" in boot1_out:
            assert "dax=always" in boot1_out, boot1_out
        assert "SEED=arm64-dax-seed-payload" in boot1_out, boot1_out
        assert "RO=arm64-dax-readonly-data" in boot1_out, boot1_out
        assert host_bulk_sha in boot1_out, boot1_out
        assert "ZERO_SZ=8192" in boot1_out, boot1_out
        assert "RO_REJECT_OK" in boot1_out, boot1_out
        assert "ESCAPE_BLOCKED_OK" in boot1_out, boot1_out
        assert "TOP_SECRET_ARM64_DATA" not in boot1_out

        assert (rw_dir / "guest_bulk.bin").read_bytes() == host_bulk
        assert (rw_dir / "guest_out.txt").read_text(encoding="utf-8") == "guest-arm64-dax\n"
        assert (rw_dir / "dax_zero.bin").stat().st_size == 8192
        assert not (ro_dir / "fail.txt").exists()

        # Warm reboot must cleanly reset `DaxWindow` and remount VirtIO-fs cleanly.
        rb_start = pos
        console.send_line("reboot -f")
        linux2_pos = console.wait_for("Linux version", timeout=25.0, start_pos=rb_start)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux2_pos)

        boot2_start = pos
        console.send_line(
            "mkdir -p /mnt/rw && "
            "(mount -t virtiofs -o dax=always daxrw /mnt/rw 2>/dev/null || mount -t virtiofs daxrw /mnt/rw) && "
            'echo "AFTER_REBOOT=$(cat /mnt/rw/guest_out.txt)" && '
            "umount /mnt/rw && echo DAX_ARM64_BOOT2''_OK"
        )
        pos = console.wait_for("\nDAX_ARM64_BOOT2_OK\n", timeout=25.0, start_pos=boot2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        assert "AFTER_REBOOT=guest-arm64-dax" in console.output[boot2_start:pos]

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_arm64_linux_virtio_gpu_input_vnc_and_snd_wav(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Boot AArch64 Linux 6.12 with `--vnc --display 640x480 --audio wav:...`:
    verify `/dev/fb0` pixels over RFB 3.8, VNC keyboard/tablet evdev injection,
    ALSA `virtio_snd` card 0 + host RIFF WAV file, and warm reboot."""
    vnc_port = _pick_free_tcp_port()
    wav_path = tmp_path / "arm64_virtio_snd.wav"

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--kernel",
        str(arm64_linux_artifacts["kernel"]),
        "--initrd",
        str(arm64_linux_artifacts["initrd"]),
        "--cmdline",
        DEFAULT_ARM64_CMDLINE,
        "--vnc",
        f"127.0.0.1:{vnc_port}",
        "--display",
        "640x480",
        "--audio",
        f"wav:{wav_path}",
        "--ram-mb",
        "256",
        "--smp",
        "2",
    ]

    with PtyConsole(cmd) as console:
        linux_pos = console.wait_for("Linux version", timeout=20.0)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

        # 1. Verify VirtIO-GPU, VirtIO-Input (Keyboard + Tablet), and ALSA VirtIO-snd.
        probe_start = pos
        console.send_line(
            "ls /dev/fb0 /dev/dri/card0 /dev/snd/pcmC0D0p; "
            'echo "FB_SIZE=$(cat /sys/class/graphics/fb0/virtual_size)"; '
            "for e in /sys/class/input/event*; do "
            'echo "INPUT:$(basename "$e"):$(cat "$e/device/name")"; done; '
            "cat /proc/asound/cards; "
            "cat /proc/asound/pcm; "
            'echo GPU_SND_PROBE""_OK'
        )
        pos = console.wait_for("\nGPU_SND_PROBE_OK\n", timeout=20.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        probe_out = console.output[probe_start:pos]

        assert "/dev/fb0" in probe_out and "/dev/dri/card0" in probe_out, probe_out
        assert "FB_SIZE=640,480" in probe_out, probe_out
        assert "/dev/snd/pcmC0D0p" in probe_out, probe_out
        assert "VirtIO SoundCard" in probe_out or "virtio-snd" in probe_out, probe_out
        assert "playback 1" in probe_out, probe_out

        kbd_match = re.search(r"INPUT:(event\d+):prism VirtIO Keyboard", probe_out)
        tab_match = re.search(r"INPUT:(event\d+):prism VirtIO Tablet", probe_out)
        assert kbd_match is not None, f"VirtIO Keyboard evdev missing:\n{probe_out}"
        assert tab_match is not None, f"VirtIO Tablet evdev missing:\n{probe_out}"
        kbd_dev = f"/dev/input/{kbd_match.group(1)}"
        tab_dev = f"/dev/input/{tab_match.group(1)}"

        # 2. Paint magenta BGRX band across rows 0..15 of `/dev/fb0` and verify via RFB.
        paint_start = pos
        console.send_line(
            "printf '\\377\\000\\377\\377' > /tmp/p4 && "
            "cat /tmp/p4 /tmp/p4 /tmp/p4 /tmp/p4 > /tmp/p16 && "
            "cat /tmp/p16 /tmp/p16 /tmp/p16 /tmp/p16 > /tmp/p64 && "
            "cat /tmp/p64 /tmp/p64 /tmp/p64 /tmp/p64 > /tmp/p256 && "
            "cat /tmp/p256 /tmp/p256 /tmp/p256 /tmp/p256 > /tmp/p1k && "
            "cat /tmp/p1k /tmp/p1k /tmp/p1k /tmp/p1k /tmp/p1k > /tmp/p5k && "
            "cat /tmp/p5k /tmp/p5k /tmp/p5k /tmp/p5k /tmp/p5k /tmp/p5k /tmp/p5k /tmp/p5k > /dev/fb0 && "
            "echo FB_PAINT''_OK"
        )
        pos = console.wait_for("\nFB_PAINT_OK\n", timeout=15.0, start_pos=paint_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)

        sock, fb_w, fb_h, vnc_name = _rfb38_connect(vnc_port)
        try:
            assert (fb_w, fb_h) == (640, 480)
            assert vnc_name == "prism"

            deadline = time.monotonic() + 5.0
            matched_pixel = False
            last_px = b""
            while time.monotonic() < deadline:
                rx, ry, rw, rh, pixels = _rfb_fetch_raw_rect(sock, 0, 0, 640, 16)
                if rx <= 10 < rx + rw and ry <= 4 < ry + rh:
                    off = ((4 - ry) * rw + (10 - rx)) * 4
                    last_px = pixels[off : off + 3]
                    if last_px == b"\xff\x00\xff":
                        matched_pixel = True
                        break
                time.sleep(0.05)
            assert matched_pixel, f"Expected magenta BGR (ff 00 ff) from /dev/fb0, got {last_px!r}"

            # 3. Inject VNC KeyEvent ('a') + PointerEvent and verify guest evdev delivery.
            ev_start = pos
            console.send_line(
                f"dd if={kbd_dev} bs=24 count=2 of=/tmp/kbd.bin 2>/dev/null & KPID=$!; "
                f"dd if={tab_dev} bs=24 count=4 of=/tmp/tab.bin 2>/dev/null & TPID=$!; "
                "echo EV_READY''_OK"
            )
            pos = console.wait_for("\nEV_READY_OK\n", timeout=10.0, start_pos=ev_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            time.sleep(0.1)

            sock.sendall(struct.pack("!BBHI", 4, 1, 0, ord("a")))
            sock.sendall(struct.pack("!BBHH", 5, 1, 320, 240))

            dump_start = pos
            console.send_line(
                'wait $KPID $TPID; echo "KBD_HEX=$(od -tx1 -An /tmp/kbd.bin | tr -d \'\\n\')"; '
                'echo "TAB_HEX=$(od -tx1 -An /tmp/tab.bin | tr -d \'\\n\')"; '
                'echo EV_DONE""_OK'
            )
            pos = console.wait_for("\nEV_DONE_OK\n", timeout=15.0, start_pos=dump_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            ev_out = console.output[dump_start:pos]

            kbd_hex_m = re.search(r"KBD_HEX=([0-9a-fA-F ]+)", ev_out)
            tab_hex_m = re.search(r"TAB_HEX=([0-9a-fA-F ]+)", ev_out)
            assert kbd_hex_m is not None and tab_hex_m is not None, ev_out

            kbd_evs = _parse_linux_input_events(kbd_hex_m.group(1))
            tab_evs = _parse_linux_input_events(tab_hex_m.group(1))
            assert (1, 30, 1) in kbd_evs, f"Expected EV_KEY KEY_A=30 down in {kbd_evs}"
            assert any(t == 3 and c == 0 and 15000 <= v <= 17500 for t, c, v in tab_evs), (
                f"Expected EV_ABS ABS_X near midpoint in {tab_evs}"
            )
            assert (1, 272, 1) in tab_evs, f"Expected EV_KEY BTN_LEFT=272 down in {tab_evs}"
        finally:
            sock.close()

        # 4. Warm reboot must preserve VNC listener and re-probe ALSA VirtIO-snd.
        rb_start = pos
        console.send_line("reboot -f")
        linux2_pos = console.wait_for("Linux version", timeout=25.0, start_pos=rb_start)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux2_pos)

        sock2, fb_w2, fb_h2, _ = _rfb38_connect(vnc_port)
        sock2.close()
        assert (fb_w2, fb_h2) == (640, 480)

        snd2_start = pos
        console.send_line('cat /proc/asound/cards; echo SND_REBOOT""_OK')
        pos = console.wait_for("\nSND_REBOOT_OK\n", timeout=15.0, start_pos=snd2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        snd2_out = console.output[snd2_start:pos]
        assert "VirtIO SoundCard" in snd2_out or "virtio_snd" in snd2_out, snd2_out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

    # 5. Validate host RIFF/WAVE header written by `WavAudioBackend`.
    raw = wav_path.read_bytes()
    assert len(raw) >= 44, f"WAV file too small: {len(raw)} bytes"
    assert raw[0:4] == b"RIFF" and raw[8:12] == b"WAVE" and raw[12:16] == b"fmt "
    assert raw[36:40] == b"data"
    riff_size = struct.unpack_from("<I", raw, 4)[0]
    data_bytes = struct.unpack_from("<I", raw, 40)[0]
    assert riff_size == 36 + data_bytes
    assert len(raw) == 44 + data_bytes
