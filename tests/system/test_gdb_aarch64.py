"""End-to-end AArch64 GDB Remote Stub verification (bare-metal ELF & Linux 6.12)."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

import pytest

from conftest import PtyConsole
from gdb_helpers import build_tiny_aarch64_elf, find_aarch64_gdb, wait_for_gdb_banner
from helpers import pick_free_tcp_port

pytestmark = [pytest.mark.aarch64, pytest.mark.gdb]


def test_gdb_stub_aarch64_breakpoints_sysregs_watchpoints_smp_and_detach(
    prism_bin: Path,
    tmp_path: Path,
) -> None:
    """Attach real aarch64-elf-gdb to 2-CPU AArch64 prism and verify target XML,
    sysregs/FPU, powered-off CPU step guard, breakpoints, MMU-OFF watchpoints, and detach."""
    gdb_bin = find_aarch64_gdb()
    if gdb_bin is None:
        pytest.skip("aarch64-elf-gdb / gdb-multiarch not installed")

    elf_path = build_tiny_aarch64_elf(tmp_path / "tiny_a64.elf")
    port = pick_free_tcp_port()

    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--kernel",
        str(elf_path),
        "--smp",
        "2",
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            "info threads",
            'printf "ENTRY_PC=0x%lx MPIDR0=0x%lx SCTLR=0x%lx FPCR=0x%x\\n", '
            '(unsigned long)$pc, (unsigned long)$mpidr_el1, (unsigned long)$sctlr_el1, (unsigned int)$fpcr',
            'printf "V0_LO=0x%lx SP_EL1=0x%lx\\n", (unsigned long)$v0.d.u[0], (unsigned long)$sp_el1',
            # Powered-off secondary CPU (thread 2) must stay safely stopped at PC=0 on `stepi`.
            "thread 2",
            'printf "T2_BEFORE_PC=0x%lx T2_MPIDR=0x%lx\\n", (unsigned long)$pc, (unsigned long)$mpidr_el1',
            "stepi",
            'printf "T2_AFTER_PC=0x%lx\\n", (unsigned long)$pc',
            # Switch back to CPU 0, single-step, hit software breakpoint, then hit MMU-OFF watchpoints.
            "thread 1",
            "stepi",
            'printf "T1_AFTER_STEP=0x%lx X1_STEP1=0x%lx\\n", (unsigned long)$pc, (unsigned long)$x1',
            "b *0x40000008",
            "c",
            'printf "BP_PC=0x%lx X1_AT_BP=0x%lx\\n", (unsigned long)$pc, (unsigned long)$x1',
            "delete",
            "watch *(unsigned long *)0x40000100",
            "c",
            'printf "WATCH_VAL=0x%lx\\n", *(unsigned long *)0x40000100',
            "delete",
            "rwatch *(unsigned long *)0x40000100",
            "c",
            'printf "RWATCH_PC=0x%lx\\n", (unsigned long)$pc',
            "delete",
            "b *0x40000018",
            "c",
            'printf "FINAL_X4=0x%lx\\n", (unsigned long)$x4',
            "delete",
            "detach",
            "quit",
        ]

        gdb_argv = [gdb_bin, "-nx", "-batch", str(elf_path)]
        for ex in gdb_commands:
            gdb_argv.extend(["-ex", ex])

        proc = subprocess.run(
            gdb_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30.0,
            check=False,
        )

        # After detach, CPU 0 executes `PSCI_SYSTEM_OFF` and prism exits cleanly with 0.
        exit_code = console.wait_exit(timeout=15.0)

    assert proc.returncode == 0, (
        f"aarch64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert "CPU 0" in proc.stdout and "CPU 1 (OFF)" in proc.stdout, proc.stdout
    assert "ENTRY_PC=0x40000000" in proc.stdout, proc.stdout
    assert "T2_BEFORE_PC=0x40000000" in proc.stdout and "T2_AFTER_PC=0x40000000" in proc.stdout, proc.stdout
    assert "T1_AFTER_STEP=0x40000004 X1_STEP1=0x40000000" in proc.stdout, proc.stdout
    assert "BP_PC=0x40000008 X1_AT_BP=0x40000100" in proc.stdout, proc.stdout
    assert "Hardware watchpoint" in proc.stdout, proc.stdout
    assert "Old value = 0" in proc.stdout and "New value = 4660" in proc.stdout, proc.stdout
    assert "WATCH_VAL=0x1234" in proc.stdout, proc.stdout
    assert "Hardware read watchpoint" in proc.stdout, proc.stdout
    assert "FINAL_X4=0x1235" in proc.stdout, proc.stdout
    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"

def test_gdb_stub_aarch64_linux_attach_sysregs_stepi_and_detach(
    prism_bin: Path,
    arm64_linux_artifacts: dict[str, Path],
) -> None:
    """Attach real aarch64-elf-gdb to 2-CPU AArch64 Linux 6.12, inspect XML sysregs,
    single-step entry, detach, and verify Linux boots cleanly to `# ` and powers off."""
    gdb_bin = find_aarch64_gdb()
    if gdb_bin is None:
        pytest.skip("aarch64-elf-gdb / gdb-multiarch not installed")

    port = pick_free_tcp_port()
    cmd = [
        str(prism_bin),
        "--arch",
        "aarch64",
        "--kernel",
        str(arm64_linux_artifacts["kernel"]),
        "--initrd",
        str(arm64_linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyAMA0 earlycon=pl011,0x09000000",
        "--ram-mb",
        "256",
        "--smp",
        "2",
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            "info threads",
            'printf "LINUX_ENTRY_PC=0x%lx DTB_X0=0x%lx ELR=0x%lx\\n", '
            '(unsigned long)$pc, (unsigned long)$x0, (unsigned long)$elr_el1',
            "stepi",
            'printf "LINUX_AFTER_STEP=0x%lx\\n", (unsigned long)$pc',
            "detach",
            "quit",
        ]

        gdb_argv = [gdb_bin, "-nx", "-batch"]
        for ex in gdb_commands:
            gdb_argv.extend(["-ex", ex])

        proc = subprocess.run(
            gdb_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30.0,
            check=False,
        )

        linux_pos = console.wait_for("Linux version", timeout=20.0)
        pos = console.wait_for("\n# ", timeout=35.0, start_pos=linux_pos)
        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)

    assert proc.returncode == 0, (
        f"aarch64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert "CPU 0" in proc.stdout and "CPU 1 (OFF)" in proc.stdout, proc.stdout
    m_entry = re.search(r"LINUX_ENTRY_PC=(0x[0-9a-f]+) DTB_X0=(0x[0-9a-f]+)", proc.stdout)
    m_step = re.search(r"LINUX_AFTER_STEP=(0x[0-9a-f]+)", proc.stdout)
    assert m_entry and m_step, proc.stdout
    assert int(m_entry.group(2), 16) != 0, proc.stdout
    assert int(m_step.group(1), 16) != int(m_entry.group(1), 16), proc.stdout
    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
