#pragma once

// =============================================================================
// core/arch/x86_64/x86_trap.hpp — x86_64 IDT64 Trap, `IRETQ` & `SYSCALL`/`SYSRET`
// =============================================================================
//
// Provides pure architectural control-transfer primitives for IA-32e (64-bit)
// exception/interrupt entry and return:
//   - `MakeX86SoftInt`: builds a `TrapCause` flagged as a software interrupt
//     (`INT n`, `INT3`, `INTO`) so `DeliverX86Trap` enforces `old_cpl <= gate.DPL`
//     without altering the shared `PackX86TrapCode` layout in `x86_defs.hpp`.
//   - `DeliverX86Trap`: 64-bit IDT gate lookup, software DPL check, `TSS64.IST`
//     / `TSS64.RSP[new_cpl]` stack switching, 16-byte stack alignment, atomic
//     frame push, `CR2` update on `#PF`, `IF` clearing on Interrupt Gate (`0xE`)
//     and preservation on Trap Gate (`0xF`), `SoftTlb` sync, double-fault
//     escalation (`#DF(0)`), and triple-fault shutdown (`return false`).
//   - `ExecuteX86Iretq`: pops `RIP`/`CS`/`RFLAGS`/`RSP`/`SS`, validates canonical
//     `RIP` and privilege transition, enforces `IOPL`/`IF` privilege rules,
//     updates `SoftTlb`, and returns `false` (with `cpu.trap_pending`) on fault.
//   - `ExecuteX86Syscall` / `ExecuteX86Sysret`: IA-32e fast system-call entry
//     and return via `EFER.SCE`, `STAR`, `LSTAR`, and `SFMASK`, validating
//     canonical `RCX` on `SYSRET` strictly BEFORE dropping to CPL 3.
//   - `ReadX86DescTableBytes` / `WriteX86DescTableBytes` /
//     `ParseX86LegacySegDesc`: CPL-0-scoped descriptor-table access helpers
//     reused by `x86_runtime_helpers.cpp` (`LGDT`/`LIDT`/`LLDT`/`LTR`/`MOV Sreg`).
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"

namespace prism {

// Unused bits within `TrapCause::code` (between `kX86TrapHasErrorBit` at bit 8
// and `kX86TrapErrorShift` at bit 32):
//   - Bit  9 (`kX86TrapSoftIntBit`): software `INT n` / `INT3` / `INTO` that
//     must pass `old_cpl <= gate.DPL` in `DeliverX86Trap`.
//   - Bit 10 (`kX86TrapSetRfBit`): fault-class `#DB` (`DR0..DR3` exec match or
//     `DR7.GD`) instructing `DeliverX86Trap` to set `RFLAGS.RF = 1` in the
//     pushed IDT64 `RFLAGS` image (Intel SDM Vol. 3B §17.3.1.1).
//   - Bit 11 (`kX86TrapDeferredDataDbBit`): deferred post-access guest data or
//     I/O `#DB` raised mid-TB before mutating memory/ports so `ExecutionEngine`
//     replays that single instruction under `in_guest_debug_step_ = true`.
inline constexpr uint64_t kX86TrapSoftIntBit = uint64_t{1} << 9;
inline constexpr uint64_t kX86TrapSetRfBit = uint64_t{1} << 10;
inline constexpr uint64_t kX86TrapDeferredDataDbBit = uint64_t{1} << 11;

constexpr bool UnpackX86TrapIsSoftInt(uint64_t code) noexcept {
  return (code & kX86TrapSoftIntBit) != 0ULL;
}

constexpr bool UnpackX86TrapSetRf(uint64_t code) noexcept {
  return (code & kX86TrapSetRfBit) != 0ULL;
}

constexpr bool UnpackX86TrapIsDeferredDataDb(uint64_t code) noexcept {
  return (code & kX86TrapDeferredDataDbBit) != 0ULL;
}

// Builds a software-interrupt `TrapCause` (`INT n`, `INT3`, `INTO`) that
// enforces IDT gate DPL against the caller's pre-transition CPL.
constexpr TrapCause MakeX86SoftInt(uint8_t vector) noexcept {
  return TrapCause::RawException(PackX86TrapCode(vector, false, 0U) | kX86TrapSoftIntBit, 0ULL);
}

// Decodes an 8-byte legacy GDT/LDT code or data descriptor into `X86SegDesc`.
X86SegDesc ParseX86LegacySegDesc(uint64_t raw, uint16_t selector) noexcept;

// Reads `len` bytes from a descriptor table or TSS at `linear_addr` with
// temporary supervisor privilege (CPL 0), restoring the caller's original CPL,
// `CpuState::priv`, and active `SoftTlb` bank on both success and failure.
bool ReadX86DescTableBytes(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr linear_addr,
                           uint8_t* dst, size_t len) noexcept;

// Writes `len` bytes to a descriptor table (e.g., marking a TSS busy bit in
// GDT) with temporary supervisor privilege (CPL 0), restoring caller state.
bool WriteX86DescTableBytes(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr linear_addr,
                            const uint8_t* src, size_t len) noexcept;

// Delivers an x86_64 exception, software interrupt, or external interrupt via
// the 64-bit IDT (`IDTR`). Escalates nested delivery faults to `#DF(0)` and
// returns `false` on triple fault (after clearing `cpu.trap_pending`).
bool DeliverX86Trap(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu,
                    const TrapCause& trap) noexcept;

// Executes 64-bit `IRETQ`, popping `RIP/CS/RFLAGS/RSP/SS` from `RSP` and
// switching `CPL` and `SoftTlb`. Returns `false` with `cpu.trap_pending` set
// when the frame fetch or descriptor/canonical validation faults.
bool ExecuteX86Iretq(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu) noexcept;

// Executes a far jump (`JMP ptr16:*` / `JMP m16:*`, `is_call == false`) or far
// call (`CALL ptr16:*` / `CALL m16:*`, `is_call == true`) uniformly across Real
// Mode (`CR0.PE == 0`) and Protected / Compatibility / Long Mode (`CR0.PE == 1`).
// Sets linear `cpu.pc = cs_is_64 ? new_off : (new_cs.base + masked_off)` and
// resyncs `SoftTlb`. Returns `false` with `cpu.trap_pending` set on any fault.
bool ExecuteX86FarJumpCall(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, bool is_call,
                           uint8_t op_size, uint16_t new_sel, uint64_t new_off,
                           Addr next_linear) noexcept;

// Executes a far return (`RETF` / `RETFQ`, opcodes `0xCA` / `0xCB`), popping
// `IP/EIP/RIP` and `CS` (`op_size` bytes each: 2, 4, or 8) from `SS:SP/ESP/RSP`.
// Handles Real Mode (`CR0.PE == 0`), non-64 `CS.base`/`SS.base`/stack width, and
// IA-32e outer-privilege returns (`new_cpl > old_cpl`), adding `imm16` to the
// restored stack pointer. Returns `false` with `cpu.trap_pending` set on fault.
bool ExecuteX86Retf(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, uint8_t op_size,
                    uint16_t imm16) noexcept;

// Executes IA-32e `SYSCALL`, saving `RCX = next_rip` and `R11 = RFLAGS`,
// masking `RFLAGS &= ~SFMASK`, loading `CS`/`SS` from `STAR[47:32]`, switching
// to CPL 0 at `RIP = LSTAR`, and syncing `SoftTlb`. Returns `false` with `#UD`
// pending when `EFER.SCE == 0` or not in 64-bit long mode.
bool ExecuteX86Syscall(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr next_rip) noexcept;

// Executes IA-32e `SYSRET` (`is_64bit == true` for REX.W `SYSRETQ`). Checks
// `EFER.SCE`, `CPL == 0`, and `IsCanonicalX86Addr(RCX)` strictly BEFORE
// dropping to CPL 3 so non-canonical `RCX` raises `#GP(0)` at CPL 0.
bool ExecuteX86Sysret(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, bool is_64bit) noexcept;

}  // namespace prism
