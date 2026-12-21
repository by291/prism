#pragma once

// =============================================================================
// core/arch/riscv/rv_defs.hpp — RV64 Privilege Modes & CpuState Hot-Slot Definitions
// =============================================================================
//
// Defines RISC-V architectural primitives kept out of arch-neutral Layer 0
// (`core/types.hpp` and `core/cpu/cpu_state.hpp`):
//   - `PrivMode`, `PrivModeName`, and `RvPrivBankIndex`: 2-bit privilege mode
//     encodings (`U=0`, `S=1`, `M=3`), trace labels, and dense 3-bank TB cache
//     indices (`0..2`).
//   - `rv_slot::*` and typed inline accessors (`RvFcsr`/`SetRvFcsr`): RV64
//     slot mapping into the arch-neutral `CpuState::arch_u64[kNumArchHotU64]`
//     hot register bank.
// =============================================================================

#include <cstdint>
#include <string_view>

#include "core/cpu/cpu_state.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// RISC-V privilege levels & dense TB-cache bank mapping
// -----------------------------------------------------------------------------

// RISC-V privilege levels (Privileged Architecture Spec §1.2).
// Values match the 2-bit architectural encoding stored in `mstatus.MPP` and
// `sstatus.SPP`; encoding `2` is reserved by the specification.
enum class PrivMode : uint8_t {
  USER = 0,
  SUPERVISOR = 1,
  MACHINE = 3,
};

// Human-readable label for trace logs and diagnostic dumps.
constexpr std::string_view PrivModeName(PrivMode mode) noexcept {
  switch (mode) {
    case PrivMode::USER:
      return "U";
    case PrivMode::SUPERVISOR:
      return "S";
    case PrivMode::MACHINE:
      return "M";
  }

  return "?";
}

// Maps RISC-V `PrivMode` (`U=0`, `S=1`, `M=3`) onto the dense 3-bank index
// (`0 = USER`, `1 = SUPERVISOR`, `2 = MACHINE`) matching `kPrivBank*` in
// `jit/backend/tb_types.hpp` without crossing the Layer 0 DAG.
constexpr uint8_t RvPrivBankIndex(PrivMode priv) noexcept {
  if (priv == PrivMode::USER) {
    return 0U;
  }
  if (priv == PrivMode::SUPERVISOR) {
    return 1U;
  }
  return 2U;
}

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
