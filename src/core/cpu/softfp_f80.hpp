#pragma once

// =============================================================================
// core/cpu/softfp_f80.hpp — Pure-C++20 80-Bit x87 Extended Precision Engine
// =============================================================================
//
// Zero-dependency, thread-safe, deterministic IEEE 754 / Intel x87 80-bit
// double extended-precision floating-point engine:
//   - Exact 80-bit representation: 64-bit significand with explicit integer bit
//     (`mant[63]`) and 16-bit `sign_exp` (sign at bit 15, 15-bit exponent biased
//     by 16383 in bits `[14:0]`).
//   - Zero `__int128`, zero `<cfenv>`, zero `thread_local`, and zero host
//     `long double` assumptions; shares `softfp::RoundMode` and
//     `softfp::flag::*` with `core/cpu/softfp.hpp`.
//   - Implements Intel SDM Vol. 1 §8.1.5.2 rounding-precision control (`PC_24`,
//     `PC_53`, `PC_64`) while preserving the full 15-bit exponent range, x87
//     Table 4-7 NaN propagation (larger significand magnitude), pseudo-denormals
//     (treated as `exp = 1` with `DE`), and unsupported encodings (unnormals,
//     pseudo-NaNs, pseudo-infinities -> `#IA` returning `kF80Indefinite`).
// =============================================================================

#include <cstdint>

#include "core/cpu/softfp.hpp"

namespace prism::softfp {

// Exact 80-bit x87 extended-precision value (10 bytes little-endian on disk/RAM).
struct Float80 {
  uint64_t mant = 0ULL;    // Explicit integer bit `[63]`, fraction bits `[62:0]`.
  uint16_t sign_exp = 0U;  // Sign bit `[15]`, biased exponent `[14:0]` (bias 16383).

  constexpr bool operator==(const Float80&) const noexcept = default;
};

constexpr uint16_t kF80SignBit = 0x8000U;
constexpr uint16_t kF80ExpMask = 0x7FFFU;
constexpr int32_t kF80ExpBias = 16383;
constexpr int32_t kF80ExpMax = 0x7FFF;
constexpr uint64_t kF80IntBit = uint64_t{1} << 63;
constexpr uint64_t kF80QuietBit = uint64_t{1} << 62;

constexpr Float80 kF80Indefinite{0xC000'0000'0000'0000ULL, 0xFFFFU};
constexpr Float80 kF80PosZero{0ULL, 0x0000U};
constexpr Float80 kF80NegZero{0ULL, 0x8000U};
constexpr Float80 kF80PosInf{kF80IntBit, 0x7FFFU};
constexpr Float80 kF80NegInf{kF80IntBit, 0xFFFFU};
constexpr Float80 kF80PosOne{kF80IntBit, 0x3FFFU};

// Rounding precision matching x87 `FCW.PC[9:8]` encoding.
enum class F80Precision : uint8_t {
  PC_24 = 0,  // 24-bit significand (1 explicit + 23 fraction)
  PC_53 = 2,  // 53-bit significand (1 explicit + 52 fraction)
  PC_64 = 3,  // 64-bit significand (1 explicit + 63 fraction)
};

// Ordering result of `F80Compare`.
enum class F80CmpResult : uint8_t {
  LT = 0,
  EQ = 1,
  GT = 2,
  UNORDERED = 3,
};

// Result of `FPREM` / `FPREM1` partial or complete remainder reduction.
struct F80RemResult {
  Float80 rem{};
  uint8_t low_quotient = 0U;  // Low 3 bits of quotient (`Q2, Q1, Q0`) when `!incomplete`.
  bool incomplete = false;    // Maps to `FSW.C2`: true iff `exp_a - exp_b >= 64` step occurred.
};

// Result of `FXTRACT`: unbiased exponent and significand in `[1, 2)`.
struct F80ExtractResult {
  Float80 exp_val{};
  Float80 sig_val{};
};

// -----------------------------------------------------------------------------
// Inline Classification & Sign Manipulation Helpers
// -----------------------------------------------------------------------------

constexpr bool F80Sign(Float80 x) noexcept {
  return (x.sign_exp & kF80SignBit) != 0U;
}

constexpr int32_t F80Exp(Float80 x) noexcept {
  return static_cast<int32_t>(x.sign_exp & kF80ExpMask);
}

// Covers unnormals (`0 < exp < 0x7FFF, int == 0`), pseudo-NaNs (`exp == 0x7FFF,
// int == 0, frac != 0`), and pseudo-infinities (`exp == 0x7FFF, mant == 0`).
constexpr bool F80IsUnsupported(Float80 x) noexcept {
  return F80Exp(x) != 0 && (x.mant & kF80IntBit) == 0ULL;
}

// Intel x87 pseudo-denormal (`exp == 0, int == 1`): valid input treated as
// `exp = 1` with `flag::kInputDenormal` raised.
constexpr bool F80IsPseudoDenormal(Float80 x) noexcept {
  return F80Exp(x) == 0 && (x.mant & kF80IntBit) != 0ULL;
}

constexpr bool F80IsZero(Float80 x) noexcept {
  return F80Exp(x) == 0 && x.mant == 0ULL;
}

constexpr bool F80IsSubnormal(Float80 x) noexcept {
  return F80Exp(x) == 0 && x.mant != 0ULL && (x.mant & kF80IntBit) == 0ULL;
}

constexpr bool F80IsInf(Float80 x) noexcept {
  return F80Exp(x) == kF80ExpMax && x.mant == kF80IntBit;
}

constexpr bool F80IsNan(Float80 x) noexcept {
  return F80Exp(x) == kF80ExpMax && (x.mant & kF80IntBit) != 0ULL && (x.mant & ~kF80IntBit) != 0ULL;
}

constexpr bool F80IsSnan(Float80 x) noexcept {
  return F80IsNan(x) && (x.mant & kF80QuietBit) == 0ULL;
}

constexpr Float80 F80Negate(Float80 x) noexcept {
  return Float80{x.mant, static_cast<uint16_t>(x.sign_exp ^ kF80SignBit)};
}

constexpr Float80 F80Abs(Float80 x) noexcept {
  return Float80{x.mant, static_cast<uint16_t>(x.sign_exp & kF80ExpMask)};
}

// -----------------------------------------------------------------------------
// Core 80-Bit Arithmetic, Comparison & Reduction Operations
// -----------------------------------------------------------------------------

Float80 F80Add(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept;
Float80 F80Sub(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept;
Float80 F80Mul(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept;
Float80 F80Div(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept;
Float80 F80Sqrt(Float80 a, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept;

F80CmpResult F80Compare(Float80 a, Float80 b, bool signaling, uint32_t& flags) noexcept;
Float80 F80RoundToInt(Float80 a, RoundMode rm, uint32_t& flags) noexcept;
F80RemResult F80Rem(Float80 a, Float80 b, bool ieee_nearest, uint32_t& flags) noexcept;
Float80 F80Scale(Float80 a, Float80 b, RoundMode rm, uint32_t& flags) noexcept;
F80ExtractResult F80Extract(Float80 a, uint32_t& flags) noexcept;

// -----------------------------------------------------------------------------
// Conversions & 10-Byte Little-Endian Serialization
// -----------------------------------------------------------------------------

Float80 F32ToF80(uint32_t a, uint32_t& flags) noexcept;
Float80 F64ToF80(uint64_t a, uint32_t& flags) noexcept;
uint32_t F80ToF32(Float80 a, RoundMode rm, uint32_t& flags) noexcept;
uint64_t F80ToF64(Float80 a, RoundMode rm, uint32_t& flags) noexcept;

Float80 Int64ToF80(int64_t val) noexcept;
int16_t F80ToInt16(Float80 a, RoundMode rm, uint32_t& flags) noexcept;
int32_t F80ToInt32(Float80 a, RoundMode rm, uint32_t& flags) noexcept;
int64_t F80ToInt64(Float80 a, RoundMode rm, uint32_t& flags) noexcept;

Float80 BcdToF80(const uint8_t bytes[10]) noexcept;
void F80ToBcd(Float80 a, RoundMode rm, uint8_t out[10], uint32_t& flags) noexcept;

Float80 LoadFloat80(const uint8_t bytes[10]) noexcept;
void StoreFloat80(Float80 v, uint8_t out[10]) noexcept;

}  // namespace prism::softfp
