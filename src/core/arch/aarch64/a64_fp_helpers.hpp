#pragma once

// =============================================================================
// core/arch/aarch64/a64_fp_helpers.hpp — Deterministic ARMv8 FP & CRC32 Core
// =============================================================================
//
// Self-contained, pure C++20 bit-exact ARMv8-A floating-point engine and
// `FEAT_CRC32` helpers (completely independent of `berkeley-softfloat-riscv`,
// which compiles RISC-V-specific NaN canonicalization incompatible with ARMv8):
//   - Exact `FPCR.RMode` (`RN`, `RP`, `RM`, `RZ`), `FPCR.DN` (Default NaN vs.
//     ARMv8 NaN payload propagation), `FPCR.FZ` (flush-to-zero), and cumulative
//     `FPSR` flags (`IOC`, `DZC`, `OFC`, `UFC`, `IXC`, `IDC`).
//   - Single-precision (`f32`), double-precision (`f64`), and half-precision
//     (`f16` conversion) arithmetic, single-rounding FMA, sqrt, min/max &
//     minnm/maxnm, round-to-integral (`FRINT*`), comparisons (`FCMP`/`FCMPE`),
//     int<->float & fixed-point conversions (`SCVTF`/`UCVTF`/`FCVT*`), and
//     reciprocal estimates/steps (`FRECPE`/`FRSQRTE`/`FRECPS`/`FRSQRTS`).
//   - `FEAT_CRC32` IEEE 802.3 (`CRC32*`) and Castagnoli (`CRC32C*`).
// =============================================================================

#include <cstdint>

namespace prism {

// ARMv8 rounding modes (`FPCR.RMode` plus ties-away for `FRINTA`/`FCVTA*`).
enum class A64FpRoundMode : uint8_t {
  TIE_EVEN = 0,  // RN (FPCR.RMode = 0b00)
  POS_INF = 1,   // RP (FPCR.RMode = 0b01)
  NEG_INF = 2,   // RM (FPCR.RMode = 0b10)
  ZERO = 3,      // RZ (FPCR.RMode = 0b11)
  TIE_AWAY = 4,  // RA (`FRINTA`, `FCVTAS`/`FCVTAU`)
};

// Mutable ARMv8 FP execution context passed to every scalar/vector FP op.
struct A64FpState {
  uint32_t fpcr = 0U;
  uint32_t fpsr = 0U;

  constexpr A64FpRoundMode RoundMode() const noexcept {
    return static_cast<A64FpRoundMode>((fpcr >> 22) & 3U);
  }
  constexpr bool DefaultNan() const noexcept { return ((fpcr >> 25) & 1U) != 0U; }
  constexpr bool FlushToZero() const noexcept { return ((fpcr >> 24) & 1U) != 0U; }
};

// -----------------------------------------------------------------------------
// Single-precision (`f32`) ARMv8 IEEE-754 operations
// -----------------------------------------------------------------------------

uint32_t A64F32Add(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Sub(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Mul(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Mulx(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Div(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Sqrt(uint32_t a, A64FpState& st) noexcept;
uint32_t A64F32Fma(uint32_t a, uint32_t b, uint32_t c, A64FpState& st) noexcept;
uint32_t A64F32Min(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Max(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32MinNm(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32MaxNm(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32RoundToInt(uint32_t a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept;
uint64_t A64F32CompareNzcv(uint32_t a, uint32_t b, bool signaling, A64FpState& st) noexcept;
uint32_t A64F32Recpe(uint32_t a, A64FpState& st) noexcept;
uint32_t A64F32Rsqrte(uint32_t a, A64FpState& st) noexcept;
uint32_t A64F32Recps(uint32_t a, uint32_t b, A64FpState& st) noexcept;
uint32_t A64F32Rsqrts(uint32_t a, uint32_t b, A64FpState& st) noexcept;

// -----------------------------------------------------------------------------
// Double-precision (`f64`) ARMv8 IEEE-754 operations
// -----------------------------------------------------------------------------

uint64_t A64F64Add(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Sub(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Mul(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Mulx(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Div(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Sqrt(uint64_t a, A64FpState& st) noexcept;
uint64_t A64F64Fma(uint64_t a, uint64_t b, uint64_t c, A64FpState& st) noexcept;
uint64_t A64F64Min(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Max(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64MinNm(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64MaxNm(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64RoundToInt(uint64_t a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept;
uint64_t A64F64CompareNzcv(uint64_t a, uint64_t b, bool signaling, A64FpState& st) noexcept;
uint64_t A64F64Recpe(uint64_t a, A64FpState& st) noexcept;
uint64_t A64F64Rsqrte(uint64_t a, A64FpState& st) noexcept;
uint64_t A64F64Recps(uint64_t a, uint64_t b, A64FpState& st) noexcept;
uint64_t A64F64Rsqrts(uint64_t a, uint64_t b, A64FpState& st) noexcept;

// -----------------------------------------------------------------------------
// Precision & Integer <-> Floating-Point Conversions (incl. fixed-point `fbits`)
// -----------------------------------------------------------------------------

uint64_t A64F32ToF64(uint32_t a, A64FpState& st) noexcept;
uint32_t A64F64ToF32(uint64_t a, A64FpState& st) noexcept;
uint32_t A64F16ToF32(uint16_t a, A64FpState& st) noexcept;
uint16_t A64F32ToF16(uint32_t a, A64FpState& st) noexcept;
uint64_t A64F16ToF64(uint16_t a, A64FpState& st) noexcept;
uint16_t A64F64ToF16(uint64_t a, A64FpState& st) noexcept;

uint32_t A64IntToF32(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits,
                     A64FpState& st) noexcept;
uint64_t A64IntToF64(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits,
                     A64FpState& st) noexcept;
uint64_t A64F32ToInt(uint32_t a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                     A64FpState& st) noexcept;
uint64_t A64F64ToInt(uint64_t a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                     A64FpState& st) noexcept;

// -----------------------------------------------------------------------------
// `FEAT_CRC32` (IEEE 802.3 & Castagnoli CRC32C)
// -----------------------------------------------------------------------------

uint32_t A64Crc32(uint32_t acc, uint64_t data, uint8_t bytes, bool castagnoli) noexcept;

}  // namespace prism
