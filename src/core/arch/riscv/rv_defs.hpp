#pragma once

// =============================================================================
// core/arch/riscv/rv_defs.hpp — RV64 Hot-Slot Assignments into CpuState
// =============================================================================
//
// Defines the RV64-specific slot mapping into the arch-neutral
// `CpuState::arch_u64[kNumArchHotU64]` hot register bank and typed inline
// accessors so `CpuState` remains free of RISC-V-specific fields.
// =============================================================================

#include <cstdint>

#include "core/cpu/cpu_state.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// RV64 hot-slot mapping into `CpuState::arch_u64[kNumArchHotU64]`
// -----------------------------------------------------------------------------

namespace rv_slot {

inline constexpr uint8_t kFcsr = 0U;  // RV64 FP control/status: `frm[7:5] | fflags[4:0]`

static_assert(kFcsr < kNumArchHotU64, "RV64 hot slots must fit within CpuState::arch_u64");

}  // namespace rv_slot

// Returns the 32-bit RV64 `fcsr` (`frm[7:5] | fflags[4:0]`) stored in slot 0.
inline constexpr uint32_t RvFcsr(const CpuState& cpu) noexcept {
  return static_cast<uint32_t>(cpu.arch_u64[rv_slot::kFcsr]);
}

// Writes the 32-bit RV64 `fcsr` zero-extended into `CpuState::arch_u64[0]`.
inline constexpr void SetRvFcsr(CpuState& cpu, uint32_t val) noexcept {
  cpu.arch_u64[rv_slot::kFcsr] = static_cast<uint64_t>(val);
}

}  // namespace prism
