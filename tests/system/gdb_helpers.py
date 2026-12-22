"""Shared GDB binary discovery, raw RSP client, and minimal ELF64 builders."""

from __future__ import annotations

import os
import select
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any


def rsp_packet(payload: str) -> bytes:
    """Frame a raw GDB RSP command payload as `$<payload>#<xx>`."""
    cksum = sum(payload.encode("ascii")) & 0xFF
    return f"${payload}#{cksum:02x}".encode("ascii")


def rsp_recv(sock: socket.socket, timeout: float = 10.0) -> str:
    """Receive one GDB RSP response packet, send `+` ACK, and return payload text."""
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


def rsp_cmd(sock: socket.socket, cmd: str, timeout: float = 10.0) -> str:
    """Send one GDB RSP command and return its decoded reply payload."""
    sock.sendall(rsp_packet(cmd))
    return rsp_recv(sock, timeout=timeout)


def connect_gdb_rsp(port: int, *, timeout: float = 10.0) -> socket.socket:
    """Poll `127.0.0.1:port` until the GDB stub accepts a TCP connection."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=1.0)
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"Failed to connect to GDB stub on 127.0.0.1:{port}")


def find_riscv_gdb() -> str | None:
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


def find_aarch64_gdb() -> str | None:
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


def find_x86_64_gdb() -> str | None:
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


def wait_for_gdb_banner(console: Any, port: int, timeout: float = 5.0) -> None:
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


def _write_single_load_elf64(
    path: Path, *, e_machine: int, load_addr: int, code: bytes, memsz: int
) -> Path:
    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        2,          # ET_EXEC
        e_machine,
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
        memsz,      # p_memsz
        0x1000,     # p_align
    )
    padding = b"\x00" * (0x1000 - len(ehdr) - len(phdr))
    path.write_bytes(ehdr + phdr + padding + code)
    return path


def build_tiny_x86_64_elf(path: Path, load_addr: int = 0x00200000) -> Path:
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
    return _write_single_load_elf64(
        path, e_machine=62, load_addr=load_addr, code=code, memsz=0x1000
    )


def build_tiny_aarch64_elf(path: Path, load_addr: int = 0x40000000) -> Path:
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
    return _write_single_load_elf64(
        path, e_machine=183, load_addr=load_addr, code=code, memsz=0x200
    )
