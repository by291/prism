#pragma once

// =============================================================================
// core/cpu/exclusive_reservation.hpp — Per-CPU Exclusive Monitor Metadata
// =============================================================================
//
// Stores the cold architectural metadata for an active LL/SC exclusive monitor
// (RV64 `LR.W`/`LR.D`/`SC.W`/`SC.D` and AArch64 `LDXR`/`STXR`/`LDXP`/`STXP`)
// outside of hot `CpuState`:
//   - `CpuState::reservation_valid` remains a single `bool` inside `CpuState`
//     so host JIT store fast paths (`arm64_stubs.cpp`, `x86_64_stubs.cpp`) and
//     architectural trap/return handlers can test or clear it in one
//     instruction without touching per-arch runtime environments or MMUs.
//   - `ExclusiveReservation` lives in per-arch cold state (`RuntimeEnv` for
//     RV64, `A64Mmu` for AArch64) and pairs with `CpuState::reservation_valid`:
//     clearing ONLY `cpu.reservation_valid = false` immediately makes
//     `Matches(...)` return `false` even while `paddr` and `size` still hold
//     previous values.
// =============================================================================

#include <cstdint>

#include "core/cpu/cpu_state.hpp"

namespace prism {

// Per-CPU exclusive load/store reservation metadata paired with the hot
// `CpuState::reservation_valid` flag.
struct ExclusiveReservation {
  uint64_t paddr = 0;     // Physical address reserved by exclusive load
  uint64_t value_lo = 0;  // Low 64 bits (or full 1/2/4/8-byte value) for CAS verification
  uint64_t value_hi = 0;  // High 64 bits for 128-bit `LDXP`/`STXP` exclusives
  uint8_t size = 0;       // Width in bytes (`1`, `2`, `4`, `8`, or `16`) of active reservation

  // Records a new exclusive reservation and arms `cpu.reservation_valid`.
  constexpr void Set(CpuState& cpu, uint64_t pa, uint8_t width, uint64_t lo,
                     uint64_t hi = 0ULL) noexcept {
    paddr = pa;
    value_lo = lo;
    value_hi = hi;
    size = width;
    cpu.reservation_valid = true;
  }

  // Returns `true` iff `cpu.reservation_valid` is armed AND both physical
  // address and access width match the active reservation.
  [[nodiscard]] constexpr bool Matches(const CpuState& cpu, uint64_t pa,
                                       uint8_t width) const noexcept {
    return cpu.reservation_valid && (paddr == pa) && (size == width);
  }

  // Disarms `cpu.reservation_valid` and zeroes all reservation metadata.
  constexpr void Clear(CpuState& cpu) noexcept {
    cpu.reservation_valid = false;
    paddr = 0;
    value_lo = 0;
    value_hi = 0;
    size = 0;
  }
};

}  // namespace prism
