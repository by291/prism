#pragma once

// =============================================================================
// core/arch/riscv/trap.hpp — RISC-V Trap Causes & Privilege Transition Declarations
// =============================================================================
//
// Defines RISC-V exception/interrupt cause encodings (`ExceptionCode`,
// `InterruptCode`, `RiscvEncodeCause`) and declares the architectural trap
// entry/return and interrupt arbitration routines (`TakeTrap`, `ExecMret`,
// `ExecSret`, `CheckPendingInterrupt`).
//
// The arch-neutral POD `TrapCause` itself lives in `core/cpu/cpu_state.hpp` so
// `CpuState` stays completely decoupled from RISC-V trap definitions.
// =============================================================================

#include <cstdint>
#include <optional>

#include "core/cpu/cpu_state.hpp"

namespace prism {

class CsrBank;

// Synchronous exception cause codes matching RISC-V Privileged Spec Table 3.6
// (`mcause` / `scause` values when interrupt bit [63] is 0).
enum class ExceptionCode : uint64_t {
  INSTRUCTION_ADDRESS_MISALIGNED = 0,
  INSTRUCTION_ACCESS_FAULT = 1,
  ILLEGAL_INSTRUCTION = 2,
  BREAKPOINT = 3,
  LOAD_ADDRESS_MISALIGNED = 4,
  LOAD_ACCESS_FAULT = 5,
  STORE_AMO_ADDRESS_MISALIGNED = 6,
  STORE_AMO_ACCESS_FAULT = 7,
  ENVIRONMENT_CALL_FROM_U = 8,
  ENVIRONMENT_CALL_FROM_S = 9,
  ENVIRONMENT_CALL_FROM_M = 11,
  INSTRUCTION_PAGE_FAULT = 12,
  LOAD_PAGE_FAULT = 13,
  STORE_AMO_PAGE_FAULT = 15,
};

// Asynchronous interrupt cause codes matching RISC-V Privileged Spec Table 3.6
// (`mcause` / `scause` values when interrupt bit [63] is 1).
enum class InterruptCode : uint64_t {
  SUPERVISOR_SOFTWARE = 1,
  MACHINE_SOFTWARE = 3,
  SUPERVISOR_TIMER = 5,
  MACHINE_TIMER = 7,
  SUPERVISOR_EXTERNAL = 9,
  MACHINE_EXTERNAL = 11,
};

// Encodes an RV64 `mcause` / `scause` register value from `trap`: bit 63
// indicates an asynchronous interrupt, and bits [62:0] carry the cause code.
constexpr uint64_t RiscvEncodeCause(const TrapCause& trap) noexcept {
  return (trap.is_interrupt ? (uint64_t{1} << 63) : 0ULL) | trap.code;
}

// Delivers a synchronous exception or asynchronous interrupt to M-mode or S-mode
// (honoring `medeleg`/`mideleg`, updating `mepc`/`sepc`, `mcause`/`scause`,
// `mtval`/`stval`, `mstatus`/`sstatus`, `pc`, `priv`, and clearing LR/SC).
void TakeTrap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap);

// Executes `MRET`: returns `false` if `csrs.Priv() != PrivMode::MACHINE`; otherwise
// restores `pc = mepc`, `priv = MPP`, `MIE = MPIE`, sets `MPIE = 1`, resets
// `MPP` to the lowest supported mode, clears `MPRV` when `next_priv != M`,
// and invalidates any LR/SC reservation.
bool ExecMret(CpuState& cpu, CsrBank& csrs);

// Executes `SRET`: returns `false` if `csrs.Priv() == PrivMode::USER`, S-mode is
// unsupported, or `csrs.Priv() == PrivMode::SUPERVISOR && mstatus.TSR == 1`;
// otherwise restores `pc = sepc`, `priv = SPP`, `SIE = SPIE`, sets `SPIE = 1`,
// `SPP = 0`, clears `MPRV = 0`, and invalidates any LR/SC reservation.
bool ExecSret(CpuState& cpu, CsrBank& csrs);

// Checks `effective_mip() & mie()` against `mideleg` and global `MIE`/`SIE`
// enable rules for `csrs.Priv()`, returning the highest-priority deliverable
// interrupt (`MEI > MSI > MTI > SEI > SSI > STI`) or `std::nullopt`.
std::optional<TrapCause> CheckPendingInterrupt(const CpuState& cpu, const CsrBank& csrs);

}  // namespace prism
