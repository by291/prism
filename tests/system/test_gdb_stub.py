"""End-to-end GDB Remote Stub verification using real riscv64-elf-gdb on xv6-riscv."""

from __future__ import annotations

import os
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import time
from pathlib import Path

import pytest

from conftest import PtyConsole


def _find_riscv_gdb() -> str | None:
    """Locate an installed RISC-V GDB binary (Homebrew riscv64-elf-gdb or multiarch)."""
    for candidate in (
        "riscv64-elf-gdb",
        "/opt/homebrew/bin/riscv64-elf-gdb",
        "riscv64-unknown-elf-gdb",
        "gdb-multiarch",
    ):
        found = shutil.which(candidate)
        if found:
            return found
        if os.path.isabs(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _find_aarch64_gdb() -> str | None:
    """Locate an installed AArch64 GDB binary (Homebrew aarch64-elf-gdb or multiarch)."""
    for candidate in (
        "aarch64-elf-gdb",
        "/opt/homebrew/bin/aarch64-elf-gdb",
        "aarch64-none-elf-gdb",
        "gdb-multiarch",
    ):
        found = shutil.which(candidate)
        if found:
            return found
        if os.path.isabs(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _find_x86_64_gdb() -> str | None:
    """Locate an installed GDB binary that supports `set architecture i386:x86-64`."""
    seen: set[str] = set()
    for candidate in (
        "x86_64-elf-gdb",
        "/opt/homebrew/bin/x86_64-elf-gdb",
        "x86_64-linux-gnu-gdb",
        "gdb-multiarch",
        "gdb",
        "/opt/homebrew/bin/gdb",
    ):
        resolved = shutil.which(candidate)
        if not resolved and os.path.isabs(candidate) and os.access(candidate, os.X_OK):
            resolved = candidate
        if not resolved or resolved in seen:
            continue
        seen.add(resolved)
        probe = subprocess.run(
            [resolved, "-nx", "-batch", "-ex", "set architecture i386:x86-64"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
            check=False,
        )
        if probe.returncode == 0 and "i386:x86-64" in probe.stdout:
            return resolved
    return None


def _build_tiny_x86_64_elf(path: Path, load_addr: int = 0x00200000) -> Path:
    """Write a self-contained EM_X86_64 ELF64 binary for GDB stub verification."""

    def mov_imm64(hw_reg: int, imm: int) -> bytes:
        rex = 0x49 if hw_reg >= 8 else 0x48
        op = 0xB8 + (hw_reg & 7)
        return struct.pack("<BBQ", rex, op, imm & 0xFFFFFFFFFFFFFFFF)

    watch_addr = load_addr + 0x100
    rbp_val = load_addr + 0x400
    rsp_val = load_addr + 0x800

    # Hardware ModR/M indices: rax=0, rcx=1, rdx=2, rbx=3, rsp=4, rbp=5, rsi=6, rdi=7, r8..r15=8..15
    code = b"".join(
        [
            mov_imm64(0, 0x1111111111111100),   # 0x00: mov rax, imm64
            mov_imm64(3, 0x2222222222222201),   # 0x0A: mov rbx, imm64
            mov_imm64(1, 0x3333333333333302),   # 0x14: mov rcx, imm64
            mov_imm64(2, 0x4444444444444403),   # 0x1E: mov rdx, imm64
            mov_imm64(6, 0x5555555555555504),   # 0x28: mov rsi, imm64
            mov_imm64(7, watch_addr),           # 0x32: mov rdi, load_addr + 0x100
            mov_imm64(5, rbp_val),              # 0x3C: mov rbp, load_addr + 0x400
            mov_imm64(4, rsp_val),              # 0x46: mov rsp, load_addr + 0x800
            mov_imm64(8, 0x8888888888888808),   # 0x50: mov r8,  imm64
            mov_imm64(9, 0x9999999999999909),   # 0x5A: mov r9,  imm64
            mov_imm64(10, 0xAAAAAAAAAAAAAAAA),  # 0x64: mov r10, imm64
            mov_imm64(11, 0xBBBBBBBBBBBBBBBB),  # 0x6E: mov r11, imm64
            mov_imm64(12, 0xCCCCCCCCCCCCCCCC),  # 0x78: mov r12, imm64
            mov_imm64(13, 0xDDDDDDDDDDDDDDDD),  # 0x82: mov r13, imm64
            mov_imm64(14, 0xEEEEEEEEEEEEEEEE),  # 0x8C: mov r14, imm64
            mov_imm64(15, 0xFFFFFFFFFFFFFF0F),  # 0x96: mov r15, imm64
            b"\x48\x89\x1f",                    # 0xA0: mov qword ptr [rdi], rbx (write watchpoint)
            b"\x48\x8b\x07",                    # 0xA3: mov rax, qword ptr [rdi] (read watchpoint)
            b"\x48\x83\xc0\x01",                # 0xA6: add rax, 1
            b"\xba\x04\x06\x00\x00",            # 0xAA: mov edx, 0x604 (ACPI PM1a_CNT)
            b"\xb8\x00\x34\x00\x00",            # 0xAF: mov eax, 0x3400 (SLP_TYP=5 | SLP_EN)
            b"\x66\xef",                        # 0xB4: out dx, ax (ACPI S5 poweroff)
            b"\xf4\xeb\xfd",                    # 0xB6: hlt; jmp $-2
        ]
    )
    assert len(code) == 0xB9

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        2,          # ET_EXEC
        62,         # EM_X86_64
        1,          # EV_CURRENT
        load_addr,  # e_entry
        64,         # e_phoff
        0,          # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        1,          # e_phnum
        0,          # e_shentsize
        0,          # e_shnum
        0,          # e_shstrndx
    )
    phdr = struct.pack(
        "<IIQQQQQQ",
        1,          # PT_LOAD
        7,          # PF_R | PF_W | PF_X
        0x1000,     # p_offset
        load_addr,  # p_vaddr
        load_addr,  # p_paddr
        len(code),  # p_filesz
        0x1000,     # p_memsz
        0x1000,     # p_align
    )
    padding = b"\x00" * (0x1000 - len(ehdr) - len(phdr))
    path.write_bytes(ehdr + phdr + padding + code)
    return path


def _build_tiny_aarch64_elf(path: Path, load_addr: int = 0x40000000) -> Path:
    """Write a self-contained EM_AARCH64 ELF64 binary for GDB stub verification."""
    insns = [
        0xD2A80001,  # 0x00: movz x1, #0x4000, lsl #16 -> 0x40000000
        0x91040021,  # 0x04: add  x1, x1, #0x100       -> 0x40000100
        0xD2824682,  # 0x08: movz x2, #0x1234
        0xF9000022,  # 0x0C: str  x2, [x1]             (hits write watchpoint)
        0xF9400023,  # 0x10: ldr  x3, [x1]             (hits read watchpoint)
        0x91000464,  # 0x14: add  x4, x3, #1           -> 0x1235
        0xD2B08000,  # 0x18: movz x0, #0x8400, lsl #16
        0xF2800100,  # 0x1C: movk x0, #8               -> PSCI_SYSTEM_OFF
        0xD4000002,  # 0x20: hvc  #0
    ]
    code = b"".join(struct.pack("<I", word) for word in insns)
    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        2,          # ET_EXEC
        183,        # EM_AARCH64
        1,          # EV_CURRENT
        load_addr,  # e_entry
        64,         # e_phoff
        0,          # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        1,          # e_phnum
        0,          # e_shentsize
        0,          # e_shnum
        0,          # e_shstrndx
    )
    phdr = struct.pack(
        "<IIQQQQQQ",
        1,          # PT_LOAD
        7,          # PF_R | PF_W | PF_X
        0x1000,     # p_offset
        load_addr,  # p_vaddr
        load_addr,  # p_paddr
        len(code),  # p_filesz
        0x200,      # p_memsz
        0x1000,     # p_align
    )
    padding = b"\x00" * (0x1000 - len(ehdr) - len(phdr))
    path.write_bytes(ehdr + phdr + padding + code)
    return path


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_gdb_banner(console: PtyConsole, port: int, timeout: float = 5.0) -> None:
    """Wait until `prism` logs its bound GDB listen address on stderr."""
    assert console.proc is not None and console.proc.stderr is not None
    deadline = time.monotonic() + timeout
    stderr_banner = ""
    while f"127.0.0.1:{port}" not in stderr_banner:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(
                f"prism did not print GDB listen banner.\nstderr:\n{stderr_banner}"
            )
        ready, _, _ = select.select([console.proc.stderr], [], [], min(rem, 0.2))
        if ready:
            chunk = os.read(console.proc.stderr.fileno(), 4096)
            if not chunk:
                raise RuntimeError(
                    f"prism exited prematurely.\nstderr:\n{stderr_banner}"
                )
            stderr_banner += chunk.decode("utf-8", errors="replace")


def test_gdb_stub_xv6_breakpoints_backtrace_regs_stepi_and_detach(
    prism_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Attach real riscv64-elf-gdb to prism booting xv6-riscv and verify full workflow."""
    gdb_bin = _find_riscv_gdb()
    if gdb_bin is None:
        pytest.skip("riscv64-elf-gdb / gdb-multiarch not installed")

    kernel = xv6_dir / "kernel" / "kernel"
    port = _pick_free_port()

    cmd = [
        str(prism_bin),
        "--kernel",
        str(kernel),
        "--drive",
        str(xv6_disk_copy),
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        # Read the GDB listen banner directly from `proc.stderr` so we know the
        # socket is bound and listening without opening a throwaway probe client.
        _wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            "printf \"ENTRY_PC=0x%lx\\n\", (unsigned long)$pc",
            "b main",
            "c",
            "bt",
            "x/4i $pc",
            "info registers pc sp satp sstatus",
            "printf \"FCSR=0x%x\\n\", (unsigned int)$fcsr",
            "p $ft0",
            "printf \"BEFORE_STEP=0x%lx\\n\", (unsigned long)$pc",
            "stepi",
            "printf \"AFTER_STEP=0x%lx\\n\", (unsigned long)$pc",
            "b scheduler",
            "c",
            "bt",
            "printf \"SCHED_SATP=0x%lx\\n\", (unsigned long)$satp",
            "delete",
            "b syscall",
            "c",
            "bt",
            "delete",
            "detach",
            "quit",
        ]

        gdb_argv = [gdb_bin, "-nx", "-batch", str(kernel)]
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

        # After detach, xv6 must finish booting to the interactive `$ ` shell.
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        console.wait_for("$ ", timeout=30.0, start_pos=pos)
        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)

    assert proc.returncode == 0, (
        f"riscv64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert "ENTRY_PC=0x80000000" in proc.stdout, proc.stdout

    # Verify `stepi` actually advanced `$pc`.
    m_before = re.search(r"BEFORE_STEP=(0x[0-9a-f]+)", proc.stdout)
    m_after = re.search(r"AFTER_STEP=(0x[0-9a-f]+)", proc.stdout)
    assert m_before and m_after, proc.stdout
    assert int(m_after.group(1), 16) != int(m_before.group(1), 16), proc.stdout

    # Verify `main`, `scheduler` (with Sv39 `satp != 0`), and `syscall` (`usertrap` caller) hit.
    assert "main ()" in proc.stdout or "in main" in proc.stdout, proc.stdout
    assert "scheduler ()" in proc.stdout or "in scheduler" in proc.stdout, proc.stdout
    assert "syscall ()" in proc.stdout or "in syscall" in proc.stdout, proc.stdout
    assert "usertrap" in proc.stdout, proc.stdout
    assert "FCSR=0x" in proc.stdout, proc.stdout

    m_satp = re.search(r"SCHED_SATP=(0x[0-9a-f]+)", proc.stdout)
    assert m_satp and int(m_satp.group(1), 16) != 0, proc.stdout

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"


def test_gdb_stub_xv6_smp3_threads_breakpoints_stepi_and_detach(
    prism_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Attach real riscv64-elf-gdb to 3-hart SMP xv6-riscv and verify multi-hart debugging."""
    gdb_bin = _find_riscv_gdb()
    if gdb_bin is None:
        pytest.skip("riscv64-elf-gdb / gdb-multiarch not installed")

    kernel = xv6_dir / "kernel" / "kernel"
    port = _pick_free_port()

    cmd = [
        str(prism_bin),
        "--kernel",
        str(kernel),
        "--drive",
        str(xv6_disk_copy),
        "--smp",
        "3",
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        _wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            "info threads",
            "thread 1",
            'printf "H0_MHARTID=%lu H0_ENTRY=0x%lx\\n", (unsigned long)$mhartid, (unsigned long)$pc',
            "thread 2",
            'printf "H1_MHARTID=%lu H1_ENTRY=0x%lx\\n", (unsigned long)$mhartid, (unsigned long)$pc',
            "thread 3",
            'printf "H2_MHARTID=%lu H2_ENTRY=0x%lx\\n", (unsigned long)$mhartid, (unsigned long)$pc',
            # Step only Hart 1 (thread 2) at entry; Hart 0 and Hart 2 must stay frozen at 0x80000000.
            "thread 2",
            "stepi",
            'printf "AFTER_ENTRY_STEP_T2=0x%lx\\n", (unsigned long)$pc',
            "thread 1",
            'printf "FROZEN_T1=0x%lx\\n", (unsigned long)$pc',
            "thread 3",
            'printf "FROZEN_T3=0x%lx\\n", (unsigned long)$pc',
            # Continue to `scheduler` on any hart under Sv39 virtual memory.
            "b scheduler",
            "c",
            "bt",
            "info threads",
            'printf "SCHED_TID=%d SCHED_SATP=0x%lx\\n", $_thread, (unsigned long)$satp',
            'thread apply all printf "PRE_T%d=0x%lx\\n", $_thread, (unsigned long)$pc',
            "stepi",
            'thread apply all printf "POST_T%d=0x%lx\\n", $_thread, (unsigned long)$pc',
            "delete",
            "detach",
            "quit",
        ]

        gdb_argv = [gdb_bin, "-nx", "-batch", str(kernel)]
        for ex in gdb_commands:
            gdb_argv.extend(["-ex", ex])

        proc = subprocess.run(
            gdb_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=45.0,
            check=False,
        )

        # After detach, all 3 harts must finish booting xv6 to the `$ ` prompt.
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        console.wait_for("hart 1 starting", timeout=20.0, start_pos=pos)
        console.wait_for("hart 2 starting", timeout=20.0, start_pos=pos)
        console.wait_for("$ ", timeout=30.0, start_pos=pos)
        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)

    assert proc.returncode == 0, (
        f"riscv64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )

    # All 3 harts must appear in `info threads` with their `qThreadExtraInfo` labels.
    assert "Hart 0" in proc.stdout, proc.stdout
    assert "Hart 1" in proc.stdout, proc.stdout
    assert "Hart 2" in proc.stdout, proc.stdout

    # Entry freeze: every hart starts at 0x80000000 with its own distinct `mhartid`.
    assert "H0_MHARTID=0 H0_ENTRY=0x80000000" in proc.stdout, proc.stdout
    assert "H1_MHARTID=1 H1_ENTRY=0x80000000" in proc.stdout, proc.stdout
    assert "H2_MHARTID=2 H2_ENTRY=0x80000000" in proc.stdout, proc.stdout

    # Entry single-step on thread 2 advances only Hart 1; threads 1 and 3 stay frozen.
    m_entry_step = re.search(r"AFTER_ENTRY_STEP_T2=(0x[0-9a-f]+)", proc.stdout)
    assert m_entry_step and int(m_entry_step.group(1), 16) != 0x80000000, proc.stdout
    assert "FROZEN_T1=0x80000000" in proc.stdout, proc.stdout
    assert "FROZEN_T3=0x80000000" in proc.stdout, proc.stdout

    # Breakpoint hit in `scheduler` with Sv39 active (`satp != 0`).
    assert "scheduler ()" in proc.stdout or "in scheduler" in proc.stdout, proc.stdout
    m_sched = re.search(r"SCHED_TID=(\d+) SCHED_SATP=(0x[0-9a-f]+)", proc.stdout)
    assert m_sched, proc.stdout
    sched_tid = int(m_sched.group(1))
    assert sched_tid in (1, 2, 3), proc.stdout
    assert int(m_sched.group(2), 16) != 0, proc.stdout

    # `stepi` after stopping in `scheduler` advances only the stopped hart;
    # sibling harts remain frozen at their exact pre-step PCs.
    pre_pcs = {int(t): int(pc, 16) for t, pc in re.findall(r"PRE_T(\d+)=(0x[0-9a-f]+)", proc.stdout)}
    post_pcs = {int(t): int(pc, 16) for t, pc in re.findall(r"POST_T(\d+)=(0x[0-9a-f]+)", proc.stdout)}
    assert set(pre_pcs.keys()) == {1, 2, 3}, proc.stdout
    assert set(post_pcs.keys()) == {1, 2, 3}, proc.stdout
    assert post_pcs[sched_tid] != pre_pcs[sched_tid], (
        f"Stepped thread {sched_tid} did not advance PC: {pre_pcs} -> {post_pcs}"
    )
    for tid in (1, 2, 3):
        if tid != sched_tid:
            assert post_pcs[tid] == pre_pcs[tid], (
                f"Sibling thread {tid} moved during stepi on thread {sched_tid}: {pre_pcs} -> {post_pcs}"
            )

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"


def test_gdb_stub_xv6_smp3_watchpoints_rwatch_and_detach(
    prism_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Verify real riscv64-elf-gdb hardware `rwatch` (Z3) and `watch` (Z2) on 3-hart xv6."""
    gdb_bin = _find_riscv_gdb()
    if gdb_bin is None:
        pytest.skip("riscv64-elf-gdb / gdb-multiarch not installed")

    kernel = xv6_dir / "kernel" / "kernel"
    port = _pick_free_port()

    cmd = [
        str(prism_bin),
        "--kernel",
        str(kernel),
        "--drive",
        str(xv6_disk_copy),
        "--smp",
        "3",
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        _wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            # Stop at `main` so file-static `started` is in lexical scope.
            "b main",
            "c",
            "delete",
            # 1. Hardware read watchpoint (`Z3`) on `started`: secondary hart(s) spin
            #    reading `while (started == 0);` while Hart 0 initializes the kernel.
            "rwatch started",
            "c",
            'printf "RWATCH_TID=%d RWATCH_VAL=%d\\n", $_thread, started',
            "delete",
            # 2. Hardware write watchpoint (`Z2`) on `started`: Hart 0 sets `started = 1`,
            #    exercising GNU GDB's RISC-V `have_nonsteppable_watchpoint` remove-step-reinsert.
            "watch started",
            "c",
            'printf "WATCH_TID=%d WATCH_VAL=%d\\n", $_thread, started',
            "delete",
            "detach",
            "quit",
        ]

        gdb_argv = [gdb_bin, "-nx", "-batch", str(kernel)]
        for ex in gdb_commands:
            gdb_argv.extend(["-ex", ex])

        proc = subprocess.run(
            gdb_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=45.0,
            check=False,
        )

        # After deleting watchpoints and detaching, all 3 harts boot xv6 cleanly.
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        console.wait_for("hart 1 starting", timeout=20.0, start_pos=pos)
        console.wait_for("hart 2 starting", timeout=20.0, start_pos=pos)
        console.wait_for("$ ", timeout=30.0, start_pos=pos)
        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)

    assert proc.returncode == 0, (
        f"riscv64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert "Hardware read watchpoint" in proc.stdout, proc.stdout
    assert "RWATCH_VAL=0" in proc.stdout, proc.stdout
    assert "Hardware watchpoint" in proc.stdout, proc.stdout
    assert "Old value = 0" in proc.stdout and "New value = 1" in proc.stdout, proc.stdout
    assert "WATCH_VAL=1" in proc.stdout, proc.stdout
    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"


def test_gdb_stub_aarch64_breakpoints_sysregs_watchpoints_smp_and_detach(
    prism_bin: Path,
    tmp_path: Path,
) -> None:
    """Attach real aarch64-elf-gdb to 2-CPU AArch64 prism and verify target XML,
    sysregs/FPU, powered-off CPU step guard, breakpoints, MMU-OFF watchpoints, and detach."""
    gdb_bin = _find_aarch64_gdb()
    if gdb_bin is None:
        pytest.skip("aarch64-elf-gdb / gdb-multiarch not installed")

    elf_path = _build_tiny_aarch64_elf(tmp_path / "tiny_a64.elf")
    port = _pick_free_port()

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
        _wait_for_gdb_banner(console, port)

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
    gdb_bin = _find_aarch64_gdb()
    if gdb_bin is None:
        pytest.skip("aarch64-elf-gdb / gdb-multiarch not installed")

    port = _pick_free_port()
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
        _wait_for_gdb_banner(console, port)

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


def test_gdb_x86_64_baremetal_regs_xml_bp_watch_and_step(
    prism_bin: Path,
    tmp_path: Path,
) -> None:
    """Attach real i386:x86-64 GDB to bare-metal x86_64 prism and verify Target XML,
    canonical GPR order, x87/SSE/segment/sysregs, stepi, breakpoints, watchpoints,
    register/memory mutation, and clean ACPI S5 exit."""
    gdb_bin = _find_x86_64_gdb()
    if gdb_bin is None:
        pytest.skip("x86_64-capable gdb not installed")

    load_addr = 0x00200000
    watch_addr = load_addr + 0x100
    mem_rw_addr = load_addr + 0x108
    elf_path = _build_tiny_x86_64_elf(tmp_path / "tiny_x86_64.elf", load_addr=load_addr)
    port = _pick_free_port()

    cmd = [
        str(prism_bin),
        "--arch",
        "x86_64",
        "-M",
        "q35",
        "--kernel",
        str(elf_path),
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        _wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            'printf "ENTRY_RIP=0x%lx\\n", (unsigned long)$rip',
            "stepi",
            'printf "AFTER_STEP_RIP=0x%lx RAX_STEP1=0x%lx\\n", (unsigned long)$rip, (unsigned long)$rax',
            f"b *{hex(load_addr + 0xA0)}",
            "c",
            "info registers",
            "info float",
            "p/x $xmm0",
            "p/x $mxcsr",
            'printf "FSBASE=0x%lx CR0=0x%lx\\n", (unsigned long)$fs_base, (unsigned long)$cr0',
            # Mutate $rbx and verify write propagates to the guest write-watchpoint store.
            "set $rbx = 0x123456789abcdef0",
            'printf "MUTATED_RBX=0x%lx\\n", (unsigned long)$rbx',
            f"set *(unsigned long *){hex(mem_rw_addr)} = 0xdeadbeefcafebabe",
            f'printf "MEM_RW=0x%lx\\n", *(unsigned long *){hex(mem_rw_addr)}',
            "delete",
            f"watch *(unsigned long *){hex(watch_addr)}",
            "c",
            f'printf "WATCH_VAL=0x%lx\\n", *(unsigned long *){hex(watch_addr)}',
            "delete",
            f"rwatch *(unsigned long *){hex(watch_addr)}",
            "c",
            'printf "RWATCH_RIP=0x%lx\\n", (unsigned long)$rip',
            "delete",
            f"b *{hex(load_addr + 0xAA)}",
            "c",
            'printf "FINAL_RAX=0x%lx\\n", (unsigned long)$rax',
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

        # After detach, guest writes ACPI S5 to port 0x604 and prism exits with 0.
        exit_code = console.wait_exit(timeout=15.0)

    assert proc.returncode == 0, (
        f"gdb exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert f"ENTRY_RIP={hex(load_addr)}" in proc.stdout, proc.stdout
    assert (
        f"AFTER_STEP_RIP={hex(load_addr + 0x0A)} RAX_STEP1=0x1111111111111100" in proc.stdout
    ), proc.stdout

    # Verify canonical GNU GDB i386:x86-64 register order in `info registers`.
    expected_regs = {
        "rax": "0x1111111111111100",
        "rbx": "0x2222222222222201",
        "rcx": "0x3333333333333302",
        "rdx": "0x4444444444444403",
        "rsi": "0x5555555555555504",
        "rdi": hex(watch_addr),
        "rbp": hex(load_addr + 0x400),
        "rsp": hex(load_addr + 0x800),
        "r8": "0x8888888888888808",
        "r9": "0x9999999999999909",
        "r10": "0xaaaaaaaaaaaaaaaa",
        "r11": "0xbbbbbbbbbbbbbbbb",
        "r12": "0xcccccccccccccccc",
        "r13": "0xdddddddddddddddd",
        "r14": "0xeeeeeeeeeeeeeeee",
        "r15": "0xffffffffffffff0f",
        "rip": hex(load_addr + 0xA0),
    }
    for reg_name, expected_hex in expected_regs.items():
        pattern = rf"^\s*{reg_name}\s+{re.escape(expected_hex)}\b"
        assert re.search(pattern, proc.stdout, flags=re.MULTILINE), (
            f"Expected canonical register {reg_name}={expected_hex} in `info registers`:\n"
            f"{proc.stdout}"
        )
    assert re.search(r"^\s*eflags\s+0x[0-9a-f]+", proc.stdout, flags=re.MULTILINE), proc.stdout

    # Verify x87 (`info float`), SSE (`$xmm0`, `$mxcsr`), segments (`$fs_base`), and sysregs (`$cr0`).
    assert "Status Word:" in proc.stdout and "Control Word:" in proc.stdout, proc.stdout
    assert "v2_int64" in proc.stdout and "uint128" in proc.stdout, proc.stdout
    assert "= 0x1f80" in proc.stdout, proc.stdout  # default MXCSR
    m_sys = re.search(r"FSBASE=(0x[0-9a-f]+) CR0=(0x[0-9a-f]+)", proc.stdout)
    assert m_sys is not None, proc.stdout
    assert int(m_sys.group(1), 16) == 0, proc.stdout
    assert (int(m_sys.group(2), 16) & 0x1) == 0x1, proc.stdout  # CR0.PE set

    # Verify register/memory mutation, hardware write/read watchpoints, and final `$rax`.
    assert "MUTATED_RBX=0x123456789abcdef0" in proc.stdout, proc.stdout
    assert "MEM_RW=0xdeadbeefcafebabe" in proc.stdout, proc.stdout
    assert "Hardware watchpoint" in proc.stdout, proc.stdout
    assert "WATCH_VAL=0x123456789abcdef0" in proc.stdout, proc.stdout
    assert "Hardware read watchpoint" in proc.stdout, proc.stdout
    assert f"RWATCH_RIP={hex(load_addr + 0xA6)}" in proc.stdout, proc.stdout
    assert "FINAL_RAX=0x123456789abcdef1" in proc.stdout, proc.stdout
    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"


def test_gdb_x86_64_linux_smp_attach_step_break_and_ctrl_c(
    prism_bin: Path,
    x86_64_linux_artifacts: dict[str, Path],
) -> None:
    """Attach real i386:x86-64 GDB to 2-CPU Alpine Linux 6.12 on Q35, verify SMP
    thread listing, `stepi` on `startup_64`, `Ctrl-C` (SIGINT) interrupt during live
    kernel execution, `$rip`/`$cr3`/`$efer` inspection, detach, and clean poweroff."""
    gdb_bin = _find_x86_64_gdb()
    if gdb_bin is None:
        pytest.skip("x86_64-capable gdb not installed")

    port = _pick_free_port()
    cmd = [
        str(prism_bin),
        "--arch",
        "x86_64",
        "-M",
        "q35",
        "--kernel",
        str(x86_64_linux_artifacts["kernel"]),
        "--initrd",
        str(x86_64_linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=uart,io,0x3f8",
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
        _wait_for_gdb_banner(console, port)

        with PtyConsole([gdb_bin, "-nx"]) as gdb:
            gpos = gdb.wait_for("(gdb) ", timeout=15.0)

            def run_gdb_cmd(command: str, start_pos: int, timeout: float = 15.0) -> tuple[int, str]:
                gdb.send_line(command)
                end_pos = gdb.wait_for("(gdb) ", timeout=timeout, start_pos=start_pos)
                return end_pos, gdb.output[start_pos:end_pos]

            gpos, _ = run_gdb_cmd("set pagination off", gpos)
            gpos, _ = run_gdb_cmd("set confirm off", gpos)
            gpos, conn_out = run_gdb_cmd(f"target remote 127.0.0.1:{port}", gpos)
            assert "warning: Target-supplied registers" not in conn_out, conn_out

            # 1. Verify SMP threads (`CPU 0` active + `CPU 1 (OFF)` waiting for SIPI).
            gpos, threads_out = run_gdb_cmd("info threads", gpos)
            assert "CPU 0" in threads_out and "CPU 1 (OFF)" in threads_out, threads_out

            # 2. Inspect `startup_64` entry registers and single-step one instruction.
            gpos, entry_out = run_gdb_cmd(
                'printf "LINUX_ENTRY_RIP=0x%lx RSI=0x%lx CR3=0x%lx EFER=0x%lx\\n", '
                "(unsigned long)$rip, (unsigned long)$rsi, (unsigned long)$cr3, (unsigned long)$efer",
                gpos,
            )
            m_entry = re.search(
                r"LINUX_ENTRY_RIP=(0x[0-9a-f]+) RSI=(0x[0-9a-f]+) CR3=(0x[0-9a-f]+) EFER=(0x[0-9a-f]+)",
                entry_out,
            )
            assert m_entry is not None, entry_out
            entry_rip = int(m_entry.group(1), 16)
            entry_rsi = int(m_entry.group(2), 16)
            entry_cr3 = int(m_entry.group(3), 16)
            entry_efer = int(m_entry.group(4), 16)
            assert entry_rip != 0 and entry_rsi == 0x10000, entry_out
            assert entry_cr3 == 0x2000, entry_out
            assert (entry_efer & 0x500) == 0x500, entry_out  # LME | LMA

            gpos, _ = run_gdb_cmd("stepi", gpos)
            gpos, step_out = run_gdb_cmd(
                'printf "LINUX_AFTER_STEP=0x%lx\\n", (unsigned long)$rip', gpos
            )
            m_step = re.search(r"LINUX_AFTER_STEP=(0x[0-9a-f]+)", step_out)
            assert m_step is not None, step_out
            step_rip = int(m_step.group(1), 16)
            assert step_rip != entry_rip, step_out

            # 2b. Set and hit a software breakpoint on the next `startup_64` instruction.
            gpos, disasm_out = run_gdb_cmd("x/2i $rip", gpos)
            disasm_addrs = re.findall(r"^\s*(?:=>)?\s*(0x[0-9a-f]+)", disasm_out, flags=re.MULTILINE)
            assert len(disasm_addrs) >= 2, disasm_out
            bp_addr = int(disasm_addrs[1], 16)
            assert bp_addr != step_rip, disasm_out

            gpos, _ = run_gdb_cmd(f"b *{hex(bp_addr)}", gpos)
            gpos, bp_hit_out = run_gdb_cmd("c", gpos)
            assert "Breakpoint 1" in bp_hit_out, bp_hit_out
            gpos, bp_rip_out = run_gdb_cmd(
                'printf "LINUX_BP_RIP=0x%lx\\n", (unsigned long)$rip', gpos
            )
            assert f"LINUX_BP_RIP={hex(bp_addr)}" in bp_rip_out, bp_rip_out
            gpos, _ = run_gdb_cmd("delete", gpos)

            # 3. Continue into live Linux boot, wait for `Linux version` on serial console,
            #    then interrupt running guest with Ctrl-C (`SIGINT`).
            cont_pos = gpos
            gdb.send_line("c")
            linux_pos = console.wait_for("Linux version", timeout=30.0)

            assert gdb.proc is not None
            os.kill(gdb.proc.pid, signal.SIGINT)
            gpos = gdb.wait_for("(gdb) ", timeout=15.0, start_pos=cont_pos)
            ctrlc_banner = gdb.output[cont_pos:gpos]
            assert "SIGINT" in ctrlc_banner or "Interrupt" in ctrlc_banner, ctrlc_banner

            # 4. Inspect interrupted Linux architectural state (`$rip`, `$cr3`, `$efer`).
            gpos, state_out = run_gdb_cmd(
                'printf "CTRLC_RIP=0x%lx CTRLC_CR3=0x%lx CTRLC_EFER=0x%lx\\n", '
                "(unsigned long)$rip, (unsigned long)$cr3, (unsigned long)$efer",
                gpos,
            )
            m_ctrlc = re.search(
                r"CTRLC_RIP=(0x[0-9a-f]+) CTRLC_CR3=(0x[0-9a-f]+) CTRLC_EFER=(0x[0-9a-f]+)",
                state_out,
            )
            assert m_ctrlc is not None, state_out
            assert int(m_ctrlc.group(1), 16) != entry_rip, state_out
            assert int(m_ctrlc.group(2), 16) != 0, state_out
            assert (int(m_ctrlc.group(3), 16) & 0x500) == 0x500, state_out

            # 5. Detach cleanly and let 2-CPU Linux finish booting to `# `.
            gpos, _ = run_gdb_cmd("detach", gpos)
            gdb.send_line("quit")
            gdb_rc = gdb.wait_exit(timeout=10.0)
            gdb_stderr = gdb.stderr_text

        assert gdb_rc == 0, f"gdb exited with {gdb_rc}\nstderr:\n{gdb_stderr}"
        assert "warning: Target-supplied registers" not in gdb_stderr, gdb_stderr

        pos = console.wait_for("\n# ", timeout=60.0, start_pos=linux_pos)
        chk_start = pos
        console.send_line('echo "CPUS=$(nproc)"; echo GDB_LINUX""_OK')
        pos = console.wait_for("\nGDB_LINUX_OK\n", timeout=20.0, start_pos=chk_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        assert "CPUS=2\n" in console.output[chk_start:pos], console.output[chk_start:pos]

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=20.0)
        full_output = console.output

    assert exit_code == 0, f"prism exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
