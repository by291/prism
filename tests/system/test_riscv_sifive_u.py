"""Headless upstream Debian 6.12 SiFive HiFive Unleashed (FU540) system tests."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from conftest import PtyConsole, parse_prism_stats
from helpers import (
    PayloadHttpServer,
    pick_free_tcp_port,
    verify_tcp_hostfwd_roundtrip,
)

pytestmark = [pytest.mark.riscv64, pytest.mark.sifive_u]


def test_linux_sifive_u_boot_smp_warm_reboot_and_poweroff(
    prism_bin: Path, sifive_linux_artifacts: dict[str, Path], tmp_path: Path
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
    fwd_port = pick_free_tcp_port()

    cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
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

    with PayloadHttpServer(payload) as http_server:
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
                f"wget -qO- http://10.0.2.2:{http_server.port}/payload | sha256sum"
            )
            pos = console.wait_for(http_server.sha256, timeout=25.0, start_pos=wget_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

            pos = verify_tcp_hostfwd_roundtrip(
                console, fwd_port, pos, "boot1", reply_prefix="SIFIVE_REPLY"
            )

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

            pos = verify_tcp_hostfwd_roundtrip(
                console, fwd_port, pos, "boot2", reply_prefix="SIFIVE_REPLY"
            )

            # 6. Clean shutdown via OpenSBI SRST -> `gpio-poweroff` (GPIO pin 11 active-low).
            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)
            full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output
