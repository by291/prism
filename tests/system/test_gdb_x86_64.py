"""End-to-end x86_64 GDB Remote Stub verification (bare-metal Q35 ELF & Linux 6.12 SMP)."""

from __future__ import annotations

from pathlib import Path
import re
import signal
import subprocess
import time

import pytest

from conftest import PtyConsole
from gdb_helpers import build_tiny_x86_64_elf, find_x86_64_gdb, wait_for_gdb_banner
from helpers import pick_free_tcp_port

pytestmark = [pytest.mark.x86_64, pytest.mark.gdb]


def test_gdb_x86_64_baremetal_regs_xml_bp_watch_and_step(
    prism_bin: Path,
    tmp_path: Path,
) -> None:
    """Attach real i386:x86-64 GDB to bare-metal x86_64 prism and verify Target XML,
    canonical GPR order, x87/SSE/segment/sysregs, stepi, breakpoints, watchpoints,
    register/memory mutation, and clean ACPI S5 exit."""
    gdb_bin = find_x86_64_gdb()
    if gdb_bin is None:
        pytest.skip("x86_64-capable gdb not installed")

    load_addr = 0x00200000
    watch_addr = load_addr + 0x100
    mem_rw_addr = load_addr + 0x108
    elf_path = build_tiny_x86_64_elf(tmp_path / "tiny_x86_64.elf", load_addr=load_addr)
    port = pick_free_tcp_port()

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
        wait_for_gdb_banner(console, port)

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
    gdb_bin = find_x86_64_gdb()
    if gdb_bin is None:
        pytest.skip("x86_64-capable gdb not installed")

    port = pick_free_tcp_port()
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
        wait_for_gdb_banner(console, port)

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
