"""Headless upstream OpenSBI + Linux + BusyBox + ext4 VirtIO-blk SMP system tests."""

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


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_busybox_ext4_boot_and_poweroff(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
    smp: int,
) -> None:
    """Boot OpenSBI + Linux + BusyBox under --smp {1,3}, verify RTC/RNG/hvc0/ext4, and poweroff."""
    disk_copy = tmp_path / f"disk_smp{smp}.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_rv_bin),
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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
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
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
) -> None:
    """Verify SIGWINCH resize sync, Ctrl+C passthrough, warm reboot, and --no-reboot."""
    base_cmd = [
        str(prism_rv_bin),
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

        # 2. Ctrl+C (0x03) interrupts foreground guest `sleep 30` without killing prism-rv.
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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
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

    assert exit_code == 0, f"prism-rv --no-reboot exited with {exit_code}"
    assert no_reboot_output.count("OpenSBI") == 1, (
        f"Expected single OpenSBI boot under --no-reboot:\n{no_reboot_output[-2000:]}"
    )


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_virtio_net_dhcp_outbound_wget_hostfwd_and_warm_reboot(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
    smp: int,
) -> None:
    """Offline end-to-end VirtIO-net test: DHCP, ping, 68 KiB outbound wget, hostfwd, and reboot."""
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
        str(prism_rv_bin),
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
        str(smp),
        "--net",
        "user",
        "--hostfwd",
        f"tcp:127.0.0.1:{fwd_port}-:9000",
    ]

    try:
        with PtyConsole(cmd) as console:
            sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
            linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
            pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

            # 1. Verify DHCP lease (`10.0.2.15/24`), DNS config (`10.0.2.3`), and ICMP ping.
            net_start = pos
            console.send_line(
                'ip addr show eth0; cat /etc/resolv.conf; ping -c 1 -W 2 10.0.2.2 && echo PING""_OK'
            )
            pos = console.wait_for("\nPING_OK\n", timeout=15.0, start_pos=net_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            net_out = console.output[net_start:pos]
            assert "10.0.2.15/24" in net_out, f"Missing DHCP address on eth0:\n{net_out}"
            assert "nameserver 10.0.2.3" in net_out, f"Missing virtual DNS entry:\n{net_out}"

            # 2. Verify outbound TCP NAT (68 KiB HTTP download via gateway alias `10.0.2.2`).
            wget_start = pos
            console.send_line(
                f"wget -qO- http://10.0.2.2:{http_port}/payload | sha256sum"
            )
            pos = console.wait_for(expected_sha256, timeout=20.0, start_pos=wget_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

            # 3. Verify inbound TCP `hostfwd` (`127.0.0.1:<fwd_port>` -> guest `:9000`).
            def verify_hostfwd_roundtrip(start_pos: int, tag: str) -> int:
                console.send_line(
                    f"nc -l -p 9000 -e /bin/sh -c "
                    f"\"cat > /tmp/hf_{tag}.txt; printf 'GUEST_REPLY_{tag}\\n'\" < /dev/null & "
                    f"echo NC_STARTED''_{tag}"
                )
                cur = console.wait_for(f"\nNC_STARTED_{tag}\n", timeout=10.0, start_pos=start_pos)
                cur = console.wait_for("# ", timeout=10.0, start_pos=cur)
                time.sleep(0.25)

                with socket.create_connection(("127.0.0.1", fwd_port), timeout=5.0) as sock:
                    sock.settimeout(5.0)
                    sock.sendall(f"HOST_MSG_{tag}\n".encode())
                    sock.shutdown(socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while True:
                        data = sock.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                reply = b"".join(chunks).decode("utf-8", errors="replace")
                assert f"GUEST_REPLY_{tag}\n" in reply, f"Unexpected hostfwd reply: {reply!r}"

                chk_start = cur
                console.send_line(f"wait; cat /tmp/hf_{tag}.txt")
                cur = console.wait_for(f"HOST_MSG_{tag}\n", timeout=10.0, start_pos=chk_start)
                return console.wait_for("# ", timeout=10.0, start_pos=cur)

            pos = verify_hostfwd_roundtrip(pos, "boot1")

            # 4. On `--smp 1`, verify warm reboot preserves `hostfwd` and restores DHCP + wget.
            if smp == 1:
                reboot_start = pos
                console.send_line("reboot -f")
                sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=reboot_start)
                linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
                pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_virtio_fs_bidirectional_ro_and_warm_reboot(
    prism_rv_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path, smp: int
) -> None:
    """Verify VirtIO-fs host directory sharing end-to-end (100% offline):
    - Multi-share mounting (`host` rw + `rodata` ro in Slots 4 & 5)
    - Host->guest & guest->host reads/writes including 192 KiB multi-page SHA-256
    - `mkdir`, `ls`, `mv`, `ln -s`, `readlink`, `chmod`, `rm`
    - Read-only `:ro` `-EROFS` enforcement
    - Host symlink escape confinement (never leaks outside host secret file)
    - Clean warm-reboot remount on `--smp 1`
    """
    outside_dir = tmp_path / "outside"
    rw_dir = tmp_path / "rw_share"
    ro_dir = tmp_path / "ro_share"
    outside_dir.mkdir()
    rw_dir.mkdir()
    ro_dir.mkdir()

    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("TOP_SECRET_HOST_DATA\n", encoding="utf-8")

    (rw_dir / "seed.txt").write_text("hello-from-host\n", encoding="utf-8")
    (ro_dir / "ro_seed.txt").write_text("readonly-from-host\n", encoding="utf-8")

    # Seed a 192 KiB binary file on the host (exceeds single 128 KiB FUSE transfer).
    host_bulk = bytes(((i * 73 + 19) & 0xFF) for i in range(192 * 1024))
    host_bulk_sha = hashlib.sha256(host_bulk).hexdigest()
    (rw_dir / "host_bulk.bin").write_bytes(host_bulk)

    # Plant a host symlink inside `rw_dir` pointing to the outside secret file.
    os.symlink(secret_file, rw_dir / "escape_link")

    cmd = [
        str(prism_rv_bin),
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
        str(smp),
        "--share",
        f"{rw_dir}:host",
        "--share",
        f"{ro_dir}:rodata:ro",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        # 1. Mount both shares and verify host-seeded reads + 192 KiB SHA-256.
        mnt_start = pos
        console.send_line(
            "mkdir -p /mnt/host /mnt/ro && "
            "mount -t virtiofs host /mnt/host && "
            "mount -t virtiofs rodata /mnt/ro && "
            "cat /mnt/host/seed.txt && cat /mnt/ro/ro_seed.txt && "
            "sha256sum /mnt/host/host_bulk.bin && echo FS_MOUNT''_OK"
        )
        pos = console.wait_for("\nFS_MOUNT_OK\n", timeout=20.0, start_pos=mnt_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        mnt_out = console.output[mnt_start:pos]
        assert "hello-from-host" in mnt_out
        assert "readonly-from-host" in mnt_out
        assert host_bulk_sha in mnt_out, f"192 KiB read SHA mismatch:\n{mnt_out}"

        # 2. Guest->host mutations: create/write 192 KiB copy, mkdir, mv, symlink, rm.
        mut_start = pos
        console.send_line(
            "cp /mnt/host/host_bulk.bin /mnt/host/guest_bulk.bin && "
            "mkdir -p /mnt/host/sub && "
            "echo guest-written > /mnt/host/sub/tmp.txt && "
            "mv /mnt/host/sub/tmp.txt /mnt/host/sub/final.txt && "
            "ln -s ../seed.txt /mnt/host/sub/rel_link && "
            "readlink /mnt/host/sub/rel_link && "
            "chmod 0640 /mnt/host/sub/final.txt && "
            "touch /mnt/host/sub/delete_me && rm /mnt/host/sub/delete_me && "
            "ls -a /mnt/host/sub && echo FS_MUT''_OK"
        )
        pos = console.wait_for("\nFS_MUT_OK\n", timeout=20.0, start_pos=mut_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        mut_out = console.output[mut_start:pos]
        assert "../seed.txt" in mut_out
        assert "final.txt" in mut_out

        # Verify byte-identical visibility on the host filesystem.
        assert (rw_dir / "guest_bulk.bin").read_bytes() == host_bulk
        assert (rw_dir / "sub" / "final.txt").read_text(encoding="utf-8") == "guest-written\n"
        assert os.readlink(rw_dir / "sub" / "rel_link") == "../seed.txt"
        assert not (rw_dir / "sub" / "delete_me").exists()

        # 3. Verify read-only enforcement on `/mnt/ro` and host symlink confinement.
        sec_start = pos
        console.send_line(
            "(touch /mnt/ro/should_fail 2>&1 || echo RO_REJECT''_OK); "
            "(cat /mnt/host/escape_link 2>&1 || echo ESCAPE_BLOCKED''_OK)"
        )
        pos = console.wait_for("\nESCAPE_BLOCKED_OK\n", timeout=15.0, start_pos=sec_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        sec_out = console.output[sec_start:pos]
        assert "RO_REJECT_OK" in sec_out
        assert "TOP_SECRET_HOST_DATA" not in sec_out
        assert not (ro_dir / "should_fail").exists()

        # 4. On `--smp 1`, verify warm reboot resets server cleanly and remounts.
        if smp == 1:
            rb_start = pos
            console.send_line("umount /mnt/ro; umount /mnt/host; reboot -f")
            sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
            linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
            pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

            rm_start = pos
            console.send_line(
                "mount -t virtiofs host /mnt/host && "
                "cat /mnt/host/sub/final.txt && echo FS_REBOOT''_OK"
            )
            pos = console.wait_for("\nFS_REBOOT_OK\n", timeout=15.0, start_pos=rm_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert "guest-written" in console.output[rm_start:pos]

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_linux_persistent_ext4_switch_root_across_warm_reboot(
    prism_rv_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Verify persistent ext4 rootfs boot (`root=/dev/vda` -> `switch_root`)
    completely offline by self-bootstrapping a temporary 16 MiB ext4 rootfs
    via `prism-rv` + `VirtIO-fs`, booting into it, writing a file under `/etc`,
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
        "hvc0::respawn:-/bin/sh # prism-rv-console\n"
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
        str(prism_rv_bin),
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
        str(prism_rv_bin),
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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output


def test_linux_virtio_mmio_transport_smoke(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify `--virtio-transport mmio` still boots Linux and probes blk/rng/console over MMIO."""
    disk_copy = tmp_path / "disk_mmio.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_rv_bin),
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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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


def test_linux_virtio_gpu_input_vnc_framebuffer_and_events(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
) -> None:
    """Boot Linux with `--vnc --display 640x480`, verify `/dev/fb0` pixels & `/dev/input` over RFB."""
    vnc_port = _pick_free_tcp_port()
    cmd = [
        str(prism_rv_bin),
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--vnc",
        f"127.0.0.1:{vnc_port}",
        "--display",
        "640x480",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        # 1. Verify Linux probed VirtIO-GPU (`/dev/fb0`, `/dev/dri/card0`, `640,480`) and
        #    both VirtIO-Input devices (Keyboard + Tablet).
        probe_start = pos
        console.send_line(
            'ls /dev/fb0 /dev/dri/card0; '
            'echo "FB_SIZE=$(cat /sys/class/graphics/fb0/virtual_size)"; '
            'for e in /sys/class/input/event*; do '
            'echo "INPUT:$(basename "$e"):$(cat "$e/device/name")"; done; '
            'echo GPU_PROBE""_OK'
        )
        pos = console.wait_for("\nGPU_PROBE_OK\n", timeout=15.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        probe_out = console.output[probe_start:pos]
        assert "/dev/fb0" in probe_out and "/dev/dri/card0" in probe_out, probe_out
        assert "FB_SIZE=640,480" in probe_out, probe_out

        kbd_match = re.search(r"INPUT:(event\d+):prism-rv VirtIO Keyboard", probe_out)
        tab_match = re.search(r"INPUT:(event\d+):prism-rv VirtIO Tablet", probe_out)
        assert kbd_match is not None, f"VirtIO Keyboard evdev missing:\n{probe_out}"
        assert tab_match is not None, f"VirtIO Tablet evdev missing:\n{probe_out}"
        kbd_dev = f"/dev/input/{kbd_match.group(1)}"
        tab_dev = f"/dev/input/{tab_match.group(1)}"

        # 2. Paint a bright magenta BGRX band (`FF 00 FF FF`) across rows 0..15 of `/dev/fb0`
        #    (640 * 16 * 4 = 40960 bytes) and verify the VNC client receives exact pixels.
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
            assert vnc_name == "prism-rv"

            # Wait briefly for Linux DRM fbdev deferred I/O to flush `/dev/fb0` to VirtIO-GPU.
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

            # 3. Capture evdev events in guest while injecting VNC KeyEvent ('a') + PointerEvent.
            ev_start = pos
            console.send_line(
                f"dd if={kbd_dev} bs=24 count=2 of=/tmp/kbd.bin 2>/dev/null & KPID=$!; "
                f"dd if={tab_dev} bs=24 count=4 of=/tmp/tab.bin 2>/dev/null & TPID=$!; "
                "echo EV_READY''_OK"
            )
            pos = console.wait_for("\nEV_READY_OK\n", timeout=10.0, start_pos=ev_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            time.sleep(0.1)

            # Send VNC KeyEvent ('a' down) and PointerEvent (left button at (320, 240)).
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

        # 4. Warm reboot must preserve the bound VNC listener and boot cleanly back to `# `.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

        sock2, fb_w2, fb_h2, _ = _rfb38_connect(vnc_port)
        sock2.close()
        assert (fb_w2, fb_h2) == (640, 480)

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output


def test_linux_virtio_snd_alsa_probe_playback_wav_and_warm_reboot(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Boot Linux 6.12 with `--audio wav:...`, verify ALSA probe, PCM sine playback, and warm reboot."""
    wav_path = tmp_path / "virtio_snd_capture.wav"
    desktop_src = linux_artifacts["kernel"].parent / "desktop.ext4"
    use_desktop = desktop_src.is_file()

    cmd = [
        str(prism_rv_bin),
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--audio",
        f"wav:{wav_path}",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]
    if use_desktop:
        ephemeral_disk = tmp_path / "desktop_copy.ext4"
        shutil.copyfile(desktop_src, ephemeral_disk)
        cmd.extend(["--drive", str(ephemeral_disk)])
        cmd.extend(["--cmdline", "console=ttyS0 earlycon=sbi root=/dev/vda"])
    else:
        cmd.extend(["--cmdline", "console=ttyS0 earlycon=sbi"])

    prompt = "prism-rv:~# " if use_desktop else "\n# "
    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for(prompt, timeout=30.0, start_pos=linux_pos)

        # 1. Verify Linux 6.12 probed `virtio_snd` and registered ALSA card 0 playback PCM.
        probe_start = pos
        console.send_line(
            'cat /proc/asound/cards; '
            'ls -l /dev/snd/pcmC0D0p; '
            'cat /proc/asound/card0/pcm0p/info; '
            'echo SND_PROBE""_OK'
        )
        pos = console.wait_for("\nSND_PROBE_OK\n", timeout=15.0, start_pos=probe_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        probe_out = console.output[probe_start:pos]
        assert "VirtIO SoundCard" in probe_out or "virtio_snd" in probe_out, probe_out
        assert "/dev/snd/pcmC0D0p" in probe_out, probe_out
        assert "stream: PLAYBACK" in probe_out, probe_out

        # 2. When `alsa-utils` (`speaker-test`) is present in `desktop.ext4`, play a real
        #    440 Hz stereo S16_LE sine tone through ALSA -> VirtIO-snd -> HostAudioBackend WAV.
        played_sine = False
        if use_desktop:
            play_start = pos
            console.send_line(
                "if command -v speaker-test >/dev/null 2>&1; then "
                "speaker-test -D hw:0,0 -t sine -f 440 -c 2 -r 48000 -l 1 && "
                "echo SND_PLAY''_OK; "
                "else echo SND_PLAY''_SKIP; fi"
            )
            pos = console.wait_for("\nSND_PLAY_", timeout=30.0, start_pos=play_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            play_out = console.output[play_start:pos]
            if "SND_PLAY_OK" in play_out:
                played_sine = True

        # 3. Warm reboot must reset VirtIO-snd + HostAudioBackend cleanly and re-probe ALSA.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos = console.wait_for(prompt, timeout=30.0, start_pos=linux2_pos)

        probe2_start = pos
        console.send_line('cat /proc/asound/cards; echo SND_REBOOT""_OK')
        pos = console.wait_for("\nSND_REBOOT_OK\n", timeout=15.0, start_pos=probe2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        probe2_out = console.output[probe2_start:pos]
        assert "VirtIO SoundCard" in probe2_out or "virtio_snd" in probe2_out, probe2_out

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

    # 4. Validate the captured host RIFF/WAVE file header and real non-zero sine waveform.
    raw = wav_path.read_bytes()
    assert len(raw) >= 44, f"WAV file too small: {len(raw)} bytes"
    assert raw[0:4] == b"RIFF" and raw[8:12] == b"WAVE" and raw[12:16] == b"fmt "
    assert raw[36:40] == b"data"
    riff_size = struct.unpack_from("<I", raw, 4)[0]
    audio_fmt, channels, sample_rate, byte_rate, block_align, bits = struct.unpack_from(
        "<HHIIHH", raw, 20
    )
    data_bytes = struct.unpack_from("<I", raw, 40)[0]
    assert riff_size == 36 + data_bytes
    assert len(raw) == 44 + data_bytes

    if played_sine:
        assert audio_fmt == 1  # WAVE_FORMAT_PCM
        assert channels == 2
        assert sample_rate == 48000
        assert bits == 16
        assert block_align == 4
        assert byte_rate == 48000 * 4
        assert data_bytes >= 48000 * 2, f"Expected >=0.5s of 440 Hz sine PCM, got {data_bytes} bytes"
        sample_count = min(data_bytes // 2, 48000)
        samples = struct.unpack_from(f"<{sample_count}h", raw, 44)
        assert max(samples) > 1000 and min(samples) < -1000, (
            f"Expected oscillating 440 Hz sine wave, peak range [{min(samples)}, {max(samples)}]"
        )


def test_linux_aia_aplic_direct_smp_and_warm_reboot(
    prism_rv_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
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
        str(prism_rv_bin),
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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_linux_aia_aplic_imsic_msix_smp_and_warm_reboot(
    prism_rv_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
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
        str(prism_rv_bin),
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

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_linux_sifive_u_boot_smp_warm_reboot_and_poweroff(
    prism_rv_bin: Path, sifive_linux_artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Verify full SiFive HiFive Unleashed (`--machine sifive_u --smp 3`) Linux closed loop:
    - Boots OpenSBI (`fw_dynamic`, `boot_hart = 1`) + Debian 6.12 `Image-sifive`
      across Hart 0 (E51 M-only) + Harts 1..2 (U54 Sv39)
    - Interactive BusyBox shell attaches on SiFive UART0 (`/dev/ttySIF0`)
    - Verifies `nproc == 2` (2 U54 Linux CPUs), `SiFive PLIC`, and `10010000.serial`
    - Verifies Cadence GEM Ethernet (`eth0`, DHCP `10.0.2.15/24`, outbound 68 KiB HTTP
      `wget` SHA-256, and inbound `--hostfwd` TCP round-trip before and after reboot)
    - Verifies QSPI2 SD SPI card (`/dev/mmcblk0` `ext4` mount, `seed.txt` read,
      persistent write across warm reboot)
    - Verifies QSPI0 SPI NOR flash (`/proc/mtd` `mtd0: 02000000 00001000`) and
      PWM0/PWM1 (`pwmchip0`/`pwmchip1` sysfs export/enable)
    - Executes `reboot -f` via `gpio-restart` (pin 10) and `poweroff -f` via `gpio-poweroff` (pin 11)
    """
    disk_copy = tmp_path / "sifive_sd.ext4"
    shutil.copyfile(sifive_linux_artifacts["disk"], disk_copy)

    payload = (b"PRISM-RV-SIFIVE-GEM-HTTP-PAYLOAD-0123456789ABCDEF\n") * 1400
    expected_sha256 = hashlib.sha256(payload).hexdigest()

    class _PayloadHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    http_server = ThreadingHTTPServer(("127.0.0.1", 0), _PayloadHandler)
    http_port = http_server.server_address[1]
    http_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    http_thread.start()

    fwd_port = _pick_free_tcp_port()

    cmd = [
        str(prism_rv_bin),
        "--machine",
        "sifive_u",
        "--bios",
        str(sifive_linux_artifacts["bios"]),
        "--kernel",
        str(sifive_linux_artifacts["kernel"]),
        "--initrd",
        str(sifive_linux_artifacts["initrd"]),
        "--drive",
        str(disk_copy),
        "--net",
        "user",
        "--hostfwd",
        f"tcp:127.0.0.1:{fwd_port}-:9000",
        "--cmdline",
        "console=ttySIF0 earlycon=sbi",
        "--ram-mb",
        "256",
        "--smp",
        "3",
    ]

    try:
        with PtyConsole(cmd) as console:
            sbi_pos = console.wait_for("OpenSBI", timeout=20.0)
            linux_pos = console.wait_for("Linux version", timeout=25.0, start_pos=sbi_pos)
            pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

            # 1. Verify interactive ttySIF0 shell, heterogeneous 2-CPU U54 SMP (`nproc == 2`),
            #    SiFive PLIC, QSPI0 SPI NOR (`mtd0`), PWM0/1 (`pwmchip0`/`pwmchip1`),
            #    and Cadence GEM DHCP (`10.0.2.15/24`).
            check_start = pos
            console.send_line(
                'echo "NPROC=$(nproc)"; '
                'echo "TTY=$(tty)"; '
                'cat /proc/device-tree/compatible; echo ""; '
                'cat /proc/mtd; '
                'echo "PWMS=$(ls /sys/class/pwm | tr "\\n" " ")"; '
                'echo 0 > /sys/class/pwm/pwmchip0/export && '
                'echo 1000000 > /sys/class/pwm/pwmchip0/pwm0/period && '
                'echo 500000 > /sys/class/pwm/pwmchip0/pwm0/duty_cycle && '
                'echo 1 > /sys/class/pwm/pwmchip0/pwm0/enable && '
                'echo "PWM0_EN=$(cat /sys/class/pwm/pwmchip0/pwm0/enable)"; '
                'ip -4 addr show eth0; '
                'cat /proc/interrupts; '
                'echo SIFIVE_U_CHECK""_OK'
            )
            pos = console.wait_for("\nSIFIVE_U_CHECK_OK\n", timeout=25.0, start_pos=check_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            check_out = console.output[check_start:pos]
            assert "NPROC=2" in check_out, f"Expected 2 U54 Linux CPUs on --smp 3:\n{check_out}"
            assert "TTY=/dev/ttySIF0" in check_out, f"Expected ttySIF0 console:\n{check_out}"
            assert "sifive,fu540-c000" in check_out, check_out
            assert "SiFive PLIC" in check_out, f"Expected SiFive PLIC in /proc/interrupts:\n{check_out}"
            assert "10010000.serial" in check_out or "sifive" in check_out.lower(), check_out
            assert "mtd0: 02000000 00001000" in check_out, f"Missing 32 MiB SPI NOR mtd0:\n{check_out}"
            assert "pwmchip0" in check_out and "pwmchip1" in check_out, f"Missing PWM chips:\n{check_out}"
            assert "PWM0_EN=1" in check_out, f"Failed to enable PWM0 channel 0:\n{check_out}"
            assert "10.0.2.15/24" in check_out, f"Missing GEM DHCP lease on eth0:\n{check_out}"

            # 2. Verify Cadence GEM outbound 68 KiB HTTP NAT download + inbound `--hostfwd`.
            wget_start = pos
            console.send_line(
                f"wget -qO- http://10.0.2.2:{http_port}/payload | sha256sum"
            )
            pos = console.wait_for(expected_sha256, timeout=25.0, start_pos=wget_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

            def verify_hostfwd_roundtrip(start_pos: int, tag: str) -> int:
                console.send_line(
                    f"nc -l -p 9000 -e /bin/sh -c "
                    f"\"cat > /tmp/hf_{tag}.txt; printf 'SIFIVE_REPLY_{tag}\\n'\" < /dev/null & "
                    f"echo NC_STARTED''_{tag}"
                )
                cur = console.wait_for(f"\nNC_STARTED_{tag}\n", timeout=10.0, start_pos=start_pos)
                cur = console.wait_for("# ", timeout=10.0, start_pos=cur)
                time.sleep(0.25)

                with socket.create_connection(("127.0.0.1", fwd_port), timeout=5.0) as sock:
                    sock.settimeout(5.0)
                    sock.sendall(f"SIFIVE_HOST_{tag}\n".encode())
                    sock.shutdown(socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while True:
                        data = sock.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                reply = b"".join(chunks).decode("utf-8", errors="replace")
                assert f"SIFIVE_REPLY_{tag}\n" in reply, f"Unexpected hostfwd reply: {reply!r}"

                chk_start = cur
                console.send_line(f"wait; cat /tmp/hf_{tag}.txt")
                cur = console.wait_for(f"SIFIVE_HOST_{tag}\n", timeout=10.0, start_pos=chk_start)
                return console.wait_for("# ", timeout=10.0, start_pos=cur)

            pos = verify_hostfwd_roundtrip(pos, "boot1")

            # 3. Verify QSPI2 SD SPI card (`/dev/mmcblk0`) ext4 read + write before warm reboot.
            sd_start = pos
            console.send_line(
                "mkdir -p /mnt && mount -t ext4 /dev/mmcblk0 /mnt && "
                'echo "SEED1=$(cat /mnt/seed.txt)" && '
                "echo sifive-sd-persist-ok > /mnt/sifive_persist.txt && "
                "sync && umount /mnt && echo SD_WRITE''_OK"
            )
            pos = console.wait_for("\nSD_WRITE_OK\n", timeout=25.0, start_pos=sd_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert "SEED1=prism-ext4-seed" in console.output[sd_start:pos]

            # 4. Warm reboot via OpenSBI SRST -> `gpio-restart` (GPIO pin 10 active-low).
            rb_start = pos
            console.send_line("reboot -f")
            sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
            linux2_pos = console.wait_for("Linux version", timeout=25.0, start_pos=sbi2_pos)
            pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux2_pos)

            # 5. Verify SMP, persistent SD card write, and GEM networking survive warm reboot.
            check2_start = pos
            console.send_line(
                'echo "REBOOT_NPROC=$(nproc)"; '
                "mkdir -p /mnt && mount -t ext4 /dev/mmcblk0 /mnt && "
                'echo "PERSIST2=$(cat /mnt/sifive_persist.txt)" && '
                "umount /mnt && echo SIFIVE_U_REBOOT''_OK"
            )
            pos = console.wait_for("\nSIFIVE_U_REBOOT_OK\n", timeout=25.0, start_pos=check2_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            check2_out = console.output[check2_start:pos]
            assert "REBOOT_NPROC=2" in check2_out, check2_out
            assert "PERSIST2=sifive-sd-persist-ok" in check2_out, check2_out

            pos = verify_hostfwd_roundtrip(pos, "boot2")

            # 6. Clean shutdown via OpenSBI SRST -> `gpio-poweroff` (GPIO pin 11 active-low).
            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)
            full_output = console.output
    finally:
        http_server.shutdown()
        http_server.server_close()
        http_thread.join(timeout=5.0)

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_linux_virtio_fs_dax_multiqueue_msix_and_warm_reboot(
    prism_rv_bin: Path,
    sifive_linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """End-to-end Linux 6.12 VirtIO-fs PCI DAX (`-o dax=always`) + multi-queue MSI-X test."""
    rw_dir = tmp_path / "dax_rw"
    ro_dir = tmp_path / "dax_ro"
    rw_dir.mkdir()
    ro_dir.mkdir()

    (rw_dir / "host_seed.txt").write_text("prism-dax-seed-payload\n", encoding="utf-8")
    (ro_dir / "ro_note.txt").write_text("prism-dax-readonly-data\n", encoding="utf-8")

    cmd = [
        str(prism_rv_bin),
        "--bios",
        str(sifive_linux_artifacts["bios"]),
        "--kernel",
        str(sifive_linux_artifacts["kernel"]),
        "--initrd",
        str(sifive_linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--ram-mb",
        "256",
        "--smp",
        "3",
        "--aia",
        "aplic-imsic",
        "--virtio-fs-queues",
        "3",
        "--virtio-fs-dax-mb",
        "64",
        "--share",
        f"{rw_dir}:daxrw",
        "--share",
        f"{ro_dir}:daxro:ro",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=20.0)
        linux_pos = console.wait_for("Linux version", timeout=25.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)

        # 1. Verify PCIe 64-bit prefetchable BAR4 DAX cache discovery, 3 per-queue
        #    MSI-X request vectors, `-o dax=always` mounts, read/write, `dd`,
        #    shrink/extend `truncate`, `sync`, and `:ro` enforcement.
        boot1_start = pos
        console.send_line(
            'dmesg | grep -E "Cache len: 0x4000000|BAR 4 .*64bit pref"; '
            'cat /proc/interrupts | grep virtio; '
            "mkdir -p /mnt/rw /mnt/ro && "
            "mount -t virtiofs -o dax=always daxrw /mnt/rw && "
            "mount -t virtiofs -o dax=always,ro daxro /mnt/ro && "
            "grep virtiofs /proc/mounts && "
            'echo "SEED=$(cat /mnt/rw/host_seed.txt)" && '
            'echo "RO=$(cat /mnt/ro/ro_note.txt)" && '
            "echo guest-dax-boot1 > /mnt/rw/guest_out.txt && "
            "dd if=/dev/zero of=/mnt/rw/dax_zero.bin bs=4096 count=4 2>/dev/null && "
            "truncate -s 1024 /mnt/rw/dax_zero.bin && "
            "truncate -s 8192 /mnt/rw/dax_zero.bin && "
            "sync && "
            'echo "ZERO_SZ=$(wc -c < /mnt/rw/dax_zero.bin)" && '
            "(! echo denied > /mnt/ro/fail.txt 2>/dev/null) && "
            "umount /mnt/rw /mnt/ro && echo DAX_BOOT1''_OK"
        )
        pos = console.wait_for("\nDAX_BOOT1_OK\n", timeout=30.0, start_pos=boot1_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        boot1_out = console.output[boot1_start:pos]

        assert "Cache len: 0x4000000" in boot1_out, f"Missing 64 MiB DAX cache:\n{boot1_out}"
        assert "requests.0" in boot1_out and "requests.1" in boot1_out and "requests.2" in boot1_out, (
            f"Expected 3 VirtIO-fs MSI-X request queues:\n{boot1_out}"
        )
        assert "dax=always" in boot1_out, f"Missing dax=always in /proc/mounts:\n{boot1_out}"
        assert "SEED=prism-dax-seed-payload" in boot1_out, boot1_out
        assert "RO=prism-dax-readonly-data" in boot1_out, boot1_out
        assert "ZERO_SZ=8192" in boot1_out, boot1_out

        assert (rw_dir / "guest_out.txt").read_text(encoding="utf-8") == "guest-dax-boot1\n"
        assert (rw_dir / "dax_zero.bin").stat().st_size == 8192
        assert not (ro_dir / "fail.txt").exists()

        # 2. Warm reboot and verify `DaxWindow::Reset()` + remount `-o dax=always` works cleanly.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=25.0, start_pos=sbi2_pos)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux2_pos)

        boot2_start = pos
        console.send_line(
            "mkdir -p /mnt/rw && mount -t virtiofs -o dax=always daxrw /mnt/rw && "
            'echo "AFTER_REBOOT=$(cat /mnt/rw/guest_out.txt)" && '
            "echo guest-dax-boot2 > /mnt/rw/guest_out2.txt && "
            "sync && umount /mnt/rw && echo DAX_BOOT2''_OK"
        )
        pos = console.wait_for("\nDAX_BOOT2_OK\n", timeout=30.0, start_pos=boot2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        boot2_out = console.output[boot2_start:pos]
        assert "AFTER_REBOOT=guest-dax-boot1" in boot2_out, boot2_out
        assert (rw_dir / "guest_out2.txt").read_text(encoding="utf-8") == "guest-dax-boot2\n"

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output
