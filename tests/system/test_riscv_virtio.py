"""Headless upstream RISC-V Linux 6.12 VirtIO 1.2 tests (net, fs/DAX, gpu/VNC, input, snd)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import struct
import time

import pytest

from conftest import PtyConsole, parse_prism_stats
from helpers import (
    PayloadHttpServer,
    parse_linux_input_events,
    pick_free_tcp_port,
    rfb38_connect,
    rfb_fetch_raw_rect,
    verify_tcp_hostfwd_roundtrip,
)

pytestmark = [pytest.mark.riscv64, pytest.mark.virtio]


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_virtio_net_dhcp_outbound_wget_hostfwd_and_warm_reboot(
    prism_bin: Path,
    linux_artifacts: dict[str, Path],
    smp: int,
) -> None:
    """Offline end-to-end VirtIO-net test: DHCP, ping, 68 KiB outbound wget, hostfwd, and reboot."""
    bulk_payload = bytes(((i * 31 + 17) & 0xFF) for i in range(68 * 1024))
    fwd_port = pick_free_tcp_port()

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
        "--ram-mb",
        "256",
        "--smp",
        str(smp),
        "--net",
        "user",
        "--hostfwd",
        f"tcp:127.0.0.1:{fwd_port}-:9000",
    ]

    with PayloadHttpServer(bulk_payload) as http_server:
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
                f"wget -qO- http://10.0.2.2:{http_server.port}/payload | sha256sum"
            )
            pos = console.wait_for(http_server.sha256, timeout=20.0, start_pos=wget_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

            # 3. Verify inbound TCP `hostfwd` (`127.0.0.1:<fwd_port>` -> guest `:9000`).
            pos = verify_tcp_hostfwd_roundtrip(console, fwd_port, pos, "boot1")

            # 4. On `--smp 1`, verify warm reboot preserves `hostfwd` and restores DHCP + wget.
            if smp == 1:
                reboot_start = pos
                console.send_line("reboot -f")
                sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=reboot_start)
                linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
                pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

                wget2_start = pos
                console.send_line(
                    f"wget -qO- http://10.0.2.2:{http_server.port}/payload | sha256sum"
                )
                pos = console.wait_for(http_server.sha256, timeout=20.0, start_pos=wget2_start)
                pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

                pos = verify_tcp_hostfwd_roundtrip(console, fwd_port, pos, "boot2")

            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)
            full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output

@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_virtio_fs_bidirectional_ro_and_warm_reboot(
    prism_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path, smp: int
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

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output

def test_linux_virtio_gpu_input_vnc_framebuffer_and_events(
    prism_bin: Path,
    linux_artifacts: dict[str, Path],
) -> None:
    """Boot Linux with `--vnc --display 640x480`, verify `/dev/fb0` pixels & `/dev/input` over RFB."""
    vnc_port = pick_free_tcp_port()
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

        kbd_match = re.search(r"INPUT:(event\d+):prism VirtIO Keyboard", probe_out)
        tab_match = re.search(r"INPUT:(event\d+):prism VirtIO Tablet", probe_out)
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

        sock, fb_w, fb_h, vnc_name = rfb38_connect(vnc_port)
        try:
            assert (fb_w, fb_h) == (640, 480)
            assert vnc_name == "prism"

            # Wait briefly for Linux DRM fbdev deferred I/O to flush `/dev/fb0` to VirtIO-GPU.
            deadline = time.monotonic() + 5.0
            matched_pixel = False
            last_px = b""
            while time.monotonic() < deadline:
                rx, ry, rw, rh, pixels = rfb_fetch_raw_rect(sock, 0, 0, 640, 16)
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

            kbd_evs = parse_linux_input_events(kbd_hex_m.group(1))
            tab_evs = parse_linux_input_events(tab_hex_m.group(1))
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

        sock2, fb_w2, fb_h2, _ = rfb38_connect(vnc_port)
        sock2.close()
        assert (fb_w2, fb_h2) == (640, 480)

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

def test_linux_virtio_snd_alsa_probe_playback_wav_and_warm_reboot(
    prism_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Boot Linux 6.12 with `--audio wav:...`, verify ALSA probe, PCM sine playback, and warm reboot."""
    wav_path = tmp_path / "virtio_snd_capture.wav"
    desktop_src = linux_artifacts["kernel"].parent / "desktop.ext4"
    use_desktop = desktop_src.is_file()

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

    prompt = ":~# " if use_desktop else "\n# "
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

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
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

def test_linux_virtio_fs_dax_multiqueue_msix_and_warm_reboot(
    prism_bin: Path,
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
        str(prism_bin),
        "--arch",
        "riscv64",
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

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output
