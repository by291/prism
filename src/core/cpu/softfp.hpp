#pragma once

// =============================================================================
// core/cpu/softfp.hpp — Arch-Neutral Pure-C++20 IEEE 754-2008 SoftFP Core
// =============================================================================
//
// Zero-dependency, thread-safe, deterministic IEEE 754-2008 floating-point
// arithmetic engine shared across `riscv64` (`core/arch/riscv/fp_helpers.cpp`),
// `aarch64` (`core/arch/aarch64/a64_fp_helpers.cpp`), and `x86_64`
// (`core/arch/x86_64/x86_{sse_fp,x87}_helpers.cpp`):
//   - Single-precision (`f32`), double-precision (`f64`), and half-precision
//     (`f16` conversion) arithmetic, exact 128-bit single-rounding FMA,
//     restoring division, digit-by-digit square root, round-to-integral, and
//     integer / fixed-point conversions.
//   - Explicitly parameterized by `softfp::Policy` for architectural variations
//     across RISC-V, ARMv8, and x86_64 (before- vs. after-rounding tininess,
//     canonical default NaN vs. payload propagation vs. x86 dst-first NaNs and
//     negative QNaN Indefinite, separate input/output subnormal flushing and
//     denormal-operand flags, and NaN-to-int saturation / indefinite policies).
//   - Zero `thread_local` global state, zero `__int128` extensions, and zero
//     host `<cfenv>` dependencies: all raised exception flags are returned via
//     an explicit `uint32_t& flags` out-parameter.
// =============================================================================

#include <cstdint>

namespace prism::softfp {

// IEEE 754-2008 rounding modes shared across RISC-V (`rm` 0..4) and ARMv8.
enum class RoundMode : uint8_t {
  TIE_EVEN = 0,  // RNE / RN: round to nearest, ties to even
  ZERO = 1,      // RTZ / RZ: round toward zero
  NEG_INF = 2,   // RDN / RM: round toward -Infinity
  POS_INF = 3,   // RUP / RP: round toward +Infinity
  TIE_AWAY = 4,  // RMM / RA: round to nearest, ties away from zero
};

// Arch-neutral exception flag bitmask. Bits [4:0] intentionally align 1-to-1
// with RISC-V `fcsr.fflags[4:0]` while ARMv8 remaps them to `FPSR` bits.
namespace flag {
constexpr uint32_t kInexact = 1U << 0;        // NX / IXC
constexpr uint32_t kUnderflow = 1U << 1;      // UF / UFC
constexpr uint32_t kOverflow = 1U << 2;       // OF / OFC
constexpr uint32_t kDivideByZero = 1U << 3;   // DZ / DZC
constexpr uint32_t kInvalid = 1U << 4;        // NV / IOC
constexpr uint32_t kInputDenormal = 1U << 5;  // ARMv8 IDC (unused on RISC-V)
}  // namespace flag

// IEEE 754-2008 §7.5 tininess detection mode.
enum class TininessMode : uint8_t {
  BEFORE_ROUNDING = 0,  // ARMv8-A
  AFTER_ROUNDING = 1,   // RISC-V Unprivileged Spec §11.2
};

// Saturation or indefinite return value when converting invalid inputs to integers.
enum class NanToIntPolicy : uint8_t {
  RETURN_ZERO = 0,            // ARMv8-A (`FCVT*` returns 0 on NaN)
  RETURN_MAX_POS = 1,         // RISC-V Spec §11.7 (`FCVT` treats NaN like +Inf)
  RETURN_INDEFINITE_MIN = 2,  // x86_64 (`CVT*2SI`/`CVT*2DQ` return INT_MIN on NaN/±Inf/overflow)
};

// Per-operation architectural policy governing rounding, NaNs, tininess, and FZ/DAZ.
struct Policy {
  RoundMode round_mode = RoundMode::TIE_EVEN;
  TininessMode tininess = TininessMode::BEFORE_ROUNDING;
  NanToIntPolicy nan_to_int = NanToIntPolicy::RETURN_ZERO;
  bool default_nan = false;                  // Always true on RISC-V; `FPCR.DN` on ARMv8
  bool flush_to_zero = false;                // Output FTZ: `FPCR.FZ` (ARMv8) / `MXCSR.FTZ` (x86)
  bool flush_inputs_to_zero = false;         // Input FTZ/DAZ: `FPCR.FZ` (ARMv8) / `MXCSR.DAZ` (x86)
  bool flag_flushed_input_denormal = false;  // Set `kInputDenormal` on flushed input (ARMv8 `IDC`)
  bool flag_unflushed_input_denormal =
      false;                                 // Set `kInputDenormal` on un-flushed input (x86 `DE`)
  bool x86_nan_policy = false;               // x86 negative QNaN Indefinite & dst-first NaNs
};

// -----------------------------------------------------------------------------
// IEEE-754 Bit-Layout Traits & Inline Classification Helpers
// -----------------------------------------------------------------------------

template <typename Bits>
struct FormatTraits;

template <>
struct FormatTraits<uint32_t> {
  using Bits = uint32_t;
  static constexpr unsigned kFracBits = 23U;
  static constexpr int32_t kExpBias = 127;
  static constexpr int32_t kExpMax = 255;
  static constexpr uint32_t kSignBit = 0x8000'0000U;
  static constexpr uint32_t kExpMask = 0x7F80'0000U;
  static constexpr uint32_t kFracMask = 0x007F'FFFFU;
  static constexpr uint32_t kQuietBit = 0x0040'0000U;
  static constexpr uint32_t kDefaultNan = 0x7FC0'0000U;
  static constexpr uint32_t kPosInf = 0x7F80'0000U;
};

template <>
struct FormatTraits<uint64_t> {
  using Bits = uint64_t;
  static constexpr unsigned kFracBits = 52U;
  static constexpr int32_t kExpBias = 1023;
  static constexpr int32_t kExpMax = 2047;
  static constexpr uint64_t kSignBit = 0x8000'0000'0000'0000ULL;
  static constexpr uint64_t kExpMask = 0x7FF0'0000'0000'0000ULL;
  static constexpr uint64_t kFracMask = 0x000F'FFFF'FFFF'FFFFULL;
  static constexpr uint64_t kQuietBit = 0x0008'0000'0000'0000ULL;
  static constexpr uint64_t kDefaultNan = 0x7FF8'0000'0000'0000ULL;
  static constexpr uint64_t kPosInf = 0x7FF0'0000'0000'0000ULL;
};

template <typename Bits>
constexpr bool IsNan(Bits x) noexcept {
  using T = FormatTraits<Bits>;
  return ((x & T::kExpMask) == T::kExpMask) && ((x & T::kFracMask) != 0);
}

template <typename Bits>
constexpr bool IsSnan(Bits x) noexcept {
  using T = FormatTraits<Bits>;
  return IsNan(x) && ((x & T::kQuietBit) == 0);
}

template <typename Bits>
constexpr bool IsInf(Bits x) noexcept {
  using T = FormatTraits<Bits>;
  return ((x & T::kExpMask) == T::kExpMask) && ((x & T::kFracMask) == 0);
}

template <typename Bits>
constexpr bool IsZero(Bits x) noexcept {
  using T = FormatTraits<Bits>;
  return (x & ~T::kSignBit) == 0;
}

template <typename Bits>
constexpr bool IsSubnormal(Bits x) noexcept {
  using T = FormatTraits<Bits>;
  return ((x & T::kExpMask) == 0) && ((x & T::kFracMask) != 0);
}

// Total-order comparison for non-NaN IEEE-754 values with exact `-0.0 < +0.0`.
template <typename Bits>
constexpr bool LessWithSignedZero(Bits a, Bits b) noexcept {
  using T = FormatTraits<Bits>;
  const bool sa = (a & T::kSignBit) != 0;
  const bool sb = (b & T::kSignBit) != 0;
  if (sa != sb) {
    return sa;  // Any negative (including -0.0) < any positive (including +0.0).
  }
  return sa ? (a > b) : (a < b);
}

// Canonical NaN returned by non-NaN invalid ops (`0/0`, `Inf-Inf`, `0*Inf`,
// `sqrt(-x)`) or when `policy.default_nan == true`. x86 SSE uses negative QNaN
// Indefinite (`0xFFC0'0000` / `0xFFF8'0000'0000'0000`).
template <typename Bits>
constexpr Bits CanonicalNan(const Policy& policy) noexcept {
  using T = FormatTraits<Bits>;
  return policy.x86_nan_policy ? (T::kSignBit | T::kDefaultNan) : T::kDefaultNan;
}

// Standard IEEE / ARMv8 / RISC-V / x86 NaN propagation helper for 1, 2, or 3
// inputs: raises `flag::kInvalid` on any sNaN, returns `CanonicalNan(policy)`
// when `policy.default_nan == true`, otherwise quietens the first NaN (x86
// dst-first rule when `x86_nan_policy == true`) or first sNaN else first qNaN
// (ARMv8 rule).
template <typename Bits>
constexpr Bits ProcessNan1(Bits a, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsSnan(a)) {
    flags |= flag::kInvalid;
  }
  return policy.default_nan ? CanonicalNan<Bits>(policy) : (a | T::kQuietBit);
}

template <typename Bits>
constexpr Bits ProcessNan2(Bits a, Bits b, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsSnan(a) || IsSnan(b)) {
    flags |= flag::kInvalid;
  }
  if (policy.default_nan) {
    return CanonicalNan<Bits>(policy);
  }
  if (policy.x86_nan_policy) {
    return IsNan(a) ? (a | T::kQuietBit) : (b | T::kQuietBit);
  }
  if (IsSnan(a)) {
    return a | T::kQuietBit;
  }
  if (IsSnan(b)) {
    return b | T::kQuietBit;
  }
  if (IsNan(a)) {
    return a | T::kQuietBit;
  }
  return b | T::kQuietBit;
}

template <typename Bits>
constexpr Bits ProcessNan3(Bits a, Bits b, Bits c, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsSnan(a) || IsSnan(b) || IsSnan(c)) {
    flags |= flag::kInvalid;
  }
  if (policy.default_nan) {
    return CanonicalNan<Bits>(policy);
  }
  if (policy.x86_nan_policy) {
    if (IsNan(a)) {
      return a | T::kQuietBit;
    }
    if (IsNan(b)) {
      return b | T::kQuietBit;
    }
    return c | T::kQuietBit;
  }
  if (IsSnan(a)) {
    return a | T::kQuietBit;
  }
  if (IsSnan(b)) {
    return b | T::kQuietBit;
  }
  if (IsSnan(c)) {
    return c | T::kQuietBit;
  }
  if (IsNan(a)) {
    return a | T::kQuietBit;
  }
  if (IsNan(b)) {
    return b | T::kQuietBit;
  }
  return c | T::kQuietBit;
}

// Handles architectural input subnormal behavior:
//   - When `policy.flush_inputs_to_zero == true` (ARMv8 `FPCR.FZ` or x86
//     `MXCSR.DAZ`), flushes subnormal inputs to signed zero and raises
//     `flag::kInputDenormal` iff `policy.flag_flushed_input_denormal == true`.
//   - Otherwise, when `policy.flag_unflushed_input_denormal == true` (x86
//     `MXCSR.DAZ == 0`), retains the subnormal input and raises
//     `flag::kInputDenormal` (`MXCSR.DE`).
template <typename Bits>
constexpr Bits FlushInputIfFz(Bits x, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsSubnormal(x)) {
    if (policy.flush_inputs_to_zero) {
      if (policy.flag_flushed_input_denormal) {
        flags |= flag::kInputDenormal;
      }
      return x & T::kSignBit;
    }
    if (policy.flag_unflushed_input_denormal) {
      flags |= flag::kInputDenormal;
    }
  }
  return x;
}

// -----------------------------------------------------------------------------
// Single-Precision (`f32`) Operations
// -----------------------------------------------------------------------------

uint32_t F32Add(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32Sub(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32Mul(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32Mulx(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32Div(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32Sqrt(uint32_t a, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32Fma(uint32_t a, uint32_t b, uint32_t c, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F32RoundToInt(uint32_t a, RoundMode rm, bool exact, const Policy& policy,
                       uint32_t& flags) noexcept;

// -----------------------------------------------------------------------------
// Double-Precision (`f64`) Operations
// -----------------------------------------------------------------------------

uint64_t F64Add(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64Sub(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64Mul(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64Mulx(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64Div(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64Sqrt(uint64_t a, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64Fma(uint64_t a, uint64_t b, uint64_t c, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64RoundToInt(uint64_t a, RoundMode rm, bool exact, const Policy& policy,
                       uint32_t& flags) noexcept;

// -----------------------------------------------------------------------------
// Precision Conversions (`f16` / `f32` / `f64`)
// -----------------------------------------------------------------------------

uint64_t F32ToF64(uint32_t a, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F64ToF32(uint64_t a, const Policy& policy, uint32_t& flags) noexcept;
uint32_t F16ToF32(uint16_t a, const Policy& policy, uint32_t& flags) noexcept;
uint16_t F32ToF16(uint32_t a, const Policy& policy, uint32_t& flags) noexcept;
uint64_t F16ToF64(uint16_t a, const Policy& policy, uint32_t& flags) noexcept;
uint16_t F64ToF16(uint64_t a, const Policy& policy, uint32_t& flags) noexcept;

// -----------------------------------------------------------------------------
// Integer & Fixed-Point <-> Floating-Point Conversions
// -----------------------------------------------------------------------------

uint32_t IntToF32(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits, const Policy& policy,
                  uint32_t& flags) noexcept;
uint64_t IntToF64(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits, const Policy& policy,
                  uint32_t& flags) noexcept;
uint64_t F32ToInt(uint32_t a, bool is_signed, bool is_64bit, uint8_t fbits, RoundMode rm,
                  const Policy& policy, uint32_t& flags) noexcept;
uint64_t F64ToInt(uint64_t a, bool is_signed, bool is_64bit, uint8_t fbits, RoundMode rm,
                  const Policy& policy, uint32_t& flags) noexcept;

}  // namespace prism::softfp
