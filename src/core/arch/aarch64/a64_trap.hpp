#pragma once

// =============================================================================
// core/arch/aarch64/a64_trap.hpp — AArch64 EL1/EL0 Exception & `ERET` Delivery
// =============================================================================
//
// Provides pure architectural exception entry (`DeliverA64Exception`) and
// exception return (`ExecuteA64Eret`) for ARMv8-A EL1/EL0:
//   - Packs synchronous `ESR_EL1` syndromes and `FAR_EL1` fault addresses into
//     arch-neutral `TrapCause` (`MakeA64SyncTrap` / `MakeA64IrqTrap`).
//   - Selects the exact `VBAR_EL1` vector slot (`+0x000..+0x500`) from source
//     EL and `SPSEL`, leaves `ESR_EL1`/`FAR_EL1` untouched on asynchronous
//     IRQs/FIQs, honors `SCTLR_EL1.SPAN` for `PSTATE.PAN`, swaps `SP_EL0` /
//     `SP_EL1` cleanly with `CpuState::gpr[31]`, and clears `reservation_valid`.
// =============================================================================

#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"

namespace prism {

// Builds a synchronous AArch64 `TrapCause` carrying packed `ESR_EL1` in `code`
// and optional faulting address in `tval`.
constexpr TrapCause MakeA64SyncTrap(A64Ec ec, uint32_t iss = 0U, Addr far = 0ULL,
                                    bool il_32bit = true) noexcept {
  return TrapCause::RawException(PackA64Esr(ec, iss, il_32bit), far);
}

// Builds an asynchronous AArch64 IRQ or FIQ `TrapCause`.
constexpr TrapCause MakeA64IrqTrap(bool is_fiq = false) noexcept {
  return TrapCause::RawInterrupt(is_fiq ? a64::kA64FiqCode : a64::kA64IrqCode);
}

// Delivers a synchronous exception or asynchronous IRQ/FIQ to EL1h (`VBAR_EL1`).
// Returns `true` if the effective privilege level or SoftTLB bank (`EL`/`PAN`)
// changed so callers can re-sync MMU/TLB and `ExecutionEngine::SyncPriv`.
bool DeliverA64Exception(CpuState& cpu, A64SysRegBank& sysregs, const TrapCause& trap) noexcept;

// Executes EL1 `ERET`, restoring `PSTATE`/`NZCV` from `SPSR_EL1`, swapping
// `SP_EL0`/`SP_EL1` as needed, canonicalizing `ELR_EL1`, and clearing exclusive
// reservations. Returns `true` if `EL` or `PAN` changed.
bool ExecuteA64Eret(CpuState& cpu, A64SysRegBank& sysregs) noexcept;

}  // namespace prism
