// =============================================================================
// core/arch/aarch64/a64_fp_helpers.cpp — Deterministic ARMv8 FP & CRC32 Core
// =============================================================================

#include "core/arch/aarch64/a64_fp_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/arch/aarch64/a64_defs.hpp"

namespace prism {
namespace {

// Standard C++20 portable unsigned 128-bit integer (no `__int128` extension).
struct U128 {
  uint64_t hi = 0ULL;
  uint64_t lo = 0ULL;
};

constexpr U128 Add128(U128 a, U128 b) noexcept {
  const uint64_t lo = a.lo + b.lo;
  const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
  return U128{a.hi + b.hi + carry, lo};
}

constexpr U128 Sub128(U128 a, U128 b) noexcept {
  const uint64_t lo = a.lo - b.lo;
  const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
  return U128{a.hi - b.hi - borrow, lo};
}

constexpr bool Ge128(U128 a, U128 b) noexcept {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

constexpr U128 Shl128(U128 a, unsigned s) noexcept {
  if (s == 0U) {
    return a;
  }
  if (s >= 128U) {
    return U128{0ULL, 0ULL};
  }
  if (s >= 64U) {
    return U128{a.lo << (s - 64U), 0ULL};
  }
  return U128{(a.hi << s) | (a.lo >> (64U - s)), a.lo << s};
}

constexpr U128 Shr128Jam(U128 a, unsigned s) noexcept {
  if (s == 0U) {
    return a;
  }
  if (s >= 128U) {
    return U128{0ULL, (a.hi != 0ULL || a.lo != 0ULL) ? 1ULL : 0ULL};
  }
  if (s >= 64U) {
    const unsigned sh = s - 64U;
    const uint64_t dropped = a.lo | ((sh > 0U) ? (a.hi & ((uint64_t{1} << sh) - 1ULL)) : 0ULL);
    return U128{0ULL, (a.hi >> sh) | (dropped != 0ULL ? 1ULL : 0ULL)};
  }
  const uint64_t dropped = a.lo & ((uint64_t{1} << s) - 1ULL);
  return U128{a.hi >> s, (a.lo >> s) | (a.hi << (64U - s)) | (dropped != 0ULL ? 1ULL : 0ULL)};
}

constexpr U128 Mul64To128(uint64_t a, uint64_t b) noexcept {
  const uint64_t a_lo = static_cast<uint32_t>(a);
  const uint64_t a_hi = a >> 32;
  const uint64_t b_lo = static_cast<uint32_t>(b);
  const uint64_t b_hi = b >> 32;

  const uint64_t p00 = a_lo * b_lo;
  const uint64_t p01 = a_lo * b_hi;
  const uint64_t p10 = a_hi * b_lo;
  const uint64_t p11 = a_hi * b_hi;

  const uint64_t mid = (p00 >> 32) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
  const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
  const uint64_t lo = (mid << 32) | static_cast<uint32_t>(p00);
  return U128{hi, lo};
}

constexpr uint64_t Shr64Jam(uint64_t v, unsigned s) noexcept {
  if (s == 0U) {
    return v;
  }
  if (s >= 64U) {
    return (v != 0ULL) ? 1ULL : 0ULL;
  }
  const uint64_t mask = (uint64_t{1} << s) - 1ULL;
  return (v >> s) | ((v & mask) != 0ULL ? 1ULL : 0ULL);
}

// IEEE-754 geometry traits for `f32` and `f64`.
template <typename Bits>
struct FpTraits;

template <>
struct FpTraits<uint32_t> {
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
struct FpTraits<uint64_t> {
  using Bits = uint64_t;
  static constexpr unsigned kFracBits = 52U;
  static constexpr int32_t kExpBias = 1023;
  static constexpr int32_t kExpMax = 2047;
  static constexpr uint64_t kSignBit = 0x8000'0000'0000'0000ULL;
  static constexpr uint64_t kExpMask = 0x7FF0'0000'0000'0000ULL;
  static constexpr uint64_t kFracMask = 0x000F'FFFF'FFFF'FFFFULL;
  static constexpr uint64_t kQuietBit = 0x0008'0000'0000'0000ULL;
  static constexpr uint64_t kDefaultNan = 0x7FF8'0000'0000'0000ULL;
};

template <typename Bits>
constexpr bool IsNan(Bits x) noexcept {
  using T = FpTraits<Bits>;
  return ((x & T::kExpMask) == T::kExpMask) && ((x & T::kFracMask) != 0);
}

template <typename Bits>
constexpr bool IsSnan(Bits x) noexcept {
  using T = FpTraits<Bits>;
  return IsNan(x) && ((x & T::kQuietBit) == 0);
}

template <typename Bits>
constexpr bool IsInf(Bits x) noexcept {
  using T = FpTraits<Bits>;
  return ((x & T::kExpMask) == T::kExpMask) && ((x & T::kFracMask) == 0);
}

template <typename Bits>
constexpr bool IsZero(Bits x) noexcept {
  using T = FpTraits<Bits>;
  return (x & ~T::kSignBit) == 0;
}

template <typename Bits>
constexpr bool IsSubnormal(Bits x) noexcept {
  using T = FpTraits<Bits>;
  return ((x & T::kExpMask) == 0) && ((x & T::kFracMask) != 0);
}

template <typename Bits>
constexpr Bits PackFp(bool sign, int32_t exp, uint64_t frac) noexcept {
  using T = FpTraits<Bits>;
  return (sign ? T::kSignBit : Bits{0}) | (static_cast<Bits>(exp) << T::kFracBits) |
         (static_cast<Bits>(frac) & T::kFracMask);
}

// ARMv8 NaN propagation (`ProcessNaN` / `ProcessNaNs` in ARMv8-A ARM §A2.5):
//   - Any signaling NaN sets `FPSR.IOC`.
//   - If `FPCR.DN == 1`, returns `kDefaultNan`.
//   - Otherwise returns the first signaling NaN (quietened), else the first
//     quiet NaN (preserving its sign and payload).
template <typename Bits>
Bits ProcessNan1(Bits a, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsSnan(a)) {
    st.fpsr |= a64::kFpsrIoc;
  }
  return st.DefaultNan() ? T::kDefaultNan : (a | T::kQuietBit);
}

template <typename Bits>
Bits ProcessNan2(Bits a, Bits b, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsSnan(a) || IsSnan(b)) {
    st.fpsr |= a64::kFpsrIoc;
  }
  if (st.DefaultNan()) {
    return T::kDefaultNan;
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
Bits ProcessNan3(Bits a, Bits b, Bits c, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsSnan(a) || IsSnan(b) || IsSnan(c)) {
    st.fpsr |= a64::kFpsrIoc;
  }
  if (st.DefaultNan()) {
    return T::kDefaultNan;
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

// Flushes subnormal input to signed zero when `FPCR.FZ == 1`, raising `IDC`.
template <typename Bits>
Bits FlushInputIfFz(Bits x, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (st.FlushToZero() && IsSubnormal(x)) {
    st.fpsr |= a64::kFpsrIdc;
    return x & T::kSignBit;
  }
  return x;
}

// Rounds and packs a normalized or unnormalized significand `sig` whose
// implicit leading bit lies at bit `kFracBits + 3` (leaving 3 rounding bits:
// guard bit 2, round bit 1, sticky bit 0) and unbiased exponent `exp`.
template <typename Bits>
Bits RoundPackFp(bool sign, int32_t exp, uint64_t sig, A64FpRoundMode rm, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  constexpr unsigned kLeadBit = T::kFracBits + 3U;

  if (sig == 0ULL) {
    return PackFp<Bits>(sign, 0, 0ULL);
  }

  // Normalize so the MSB sits at `kLeadBit`.
  const unsigned msb = 63U - static_cast<unsigned>(std::countl_zero(sig));
  if (msb > kLeadBit) {
    const unsigned shift = msb - kLeadBit;
    sig = Shr64Jam(sig, shift);
    exp += static_cast<int32_t>(shift);
  } else if (msb < kLeadBit) {
    const unsigned shift = kLeadBit - msb;
    sig <<= shift;
    exp -= static_cast<int32_t>(shift);
  }

  int32_t biased_exp = exp + T::kExpBias;

  // Handle subnormal / underflow range.
  bool tininess = false;
  if (biased_exp <= 0) {
    tininess = true;
    if (st.FlushToZero()) {
      st.fpsr |= a64::kFpsrUfc;
      return PackFp<Bits>(sign, 0, 0ULL);
    }
    const unsigned sub_shift = static_cast<unsigned>(1 - biased_exp);
    sig = Shr64Jam(sig, sub_shift);
    biased_exp = 0;
  }

  const uint64_t round_bits = sig & 7ULL;
  uint64_t mant = sig >> 3;
  bool inc = false;
  switch (rm) {
    case A64FpRoundMode::TIE_EVEN:
      inc = (round_bits > 4ULL) || (round_bits == 4ULL && ((mant & 1ULL) != 0ULL));
      break;
    case A64FpRoundMode::POS_INF:
      inc = !sign && (round_bits != 0ULL);
      break;
    case A64FpRoundMode::NEG_INF:
      inc = sign && (round_bits != 0ULL);
      break;
    case A64FpRoundMode::ZERO:
      inc = false;
      break;
    case A64FpRoundMode::TIE_AWAY:
      inc = (round_bits >= 4ULL);
      break;
  }

  if (inc) {
    ++mant;
    if (biased_exp == 0) {
      if (mant == (uint64_t{1} << T::kFracBits)) {
        biased_exp = 1;
      }
    } else if (mant == (uint64_t{2} << T::kFracBits)) {
      mant >>= 1;
      ++biased_exp;
    }
  }

  // Overflow check.
  if (biased_exp >= T::kExpMax) {
    st.fpsr |= a64::kFpsrOfc | a64::kFpsrIxc;
    const bool round_to_max_finite = (rm == A64FpRoundMode::ZERO) ||
                                     (rm == A64FpRoundMode::POS_INF && sign) ||
                                     (rm == A64FpRoundMode::NEG_INF && !sign);
    if (round_to_max_finite) {
      return PackFp<Bits>(sign, T::kExpMax - 1, T::kFracMask);
    }
    return PackFp<Bits>(sign, T::kExpMax, 0ULL);
  }

  if (round_bits != 0ULL) {
    st.fpsr |= a64::kFpsrIxc;
    if (tininess) {
      st.fpsr |= a64::kFpsrUfc;
    }
  }

  return PackFp<Bits>(sign, biased_exp, mant);
}

// Unpacks a finite non-zero IEEE-754 value into `(sign, unbiased_exp, sig)` with
// MSB normalized at bit `kFracBits`.
template <typename Bits>
void UnpackFiniteNonZero(Bits x, bool& sign, int32_t& exp, uint64_t& sig) noexcept {
  using T = FpTraits<Bits>;
  sign = (x & T::kSignBit) != 0;
  const int32_t biased = static_cast<int32_t>((x & T::kExpMask) >> T::kFracBits);
  const uint64_t frac = static_cast<uint64_t>(x & T::kFracMask);
  if (biased == 0) {
    const unsigned msb = 63U - static_cast<unsigned>(std::countl_zero(frac));
    const unsigned shift = T::kFracBits - msb;
    sig = frac << shift;
    exp = 1 - T::kExpBias - static_cast<int32_t>(shift);
  } else {
    sig = (uint64_t{1} << T::kFracBits) | frac;
    exp = biased - T::kExpBias;
  }
}

// Generic IEEE-754 add/sub (`b_neg` flips sign of `b` for subtraction).
template <typename Bits>
Bits FpAddSub(Bits a, Bits b, bool b_neg, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsNan(a) || IsNan(b)) {
    return ProcessNan2(a, b, st);
  }
  a = FlushInputIfFz(a, st);
  b = FlushInputIfFz(b, st);

  const bool sa = (a & T::kSignBit) != 0;
  const bool sb = ((b & T::kSignBit) != 0) ^ b_neg;

  if (IsInf(a) || IsInf(b)) {
    if (IsInf(a) && IsInf(b) && (sa != sb)) {
      st.fpsr |= a64::kFpsrIoc;
      return T::kDefaultNan;
    }
    return PackFp<Bits>(IsInf(a) ? sa : sb, T::kExpMax, 0ULL);
  }

  if (IsZero(a) && IsZero(b)) {
    const bool sign = (sa == sb) ? sa : (st.RoundMode() == A64FpRoundMode::NEG_INF);
    return PackFp<Bits>(sign, 0, 0ULL);
  }
  if (IsZero(a)) {
    return (b & ~T::kSignBit) | (sb ? T::kSignBit : Bits{0});
  }
  if (IsZero(b)) {
    return a;
  }

  bool s1 = false;
  bool s2 = false;
  int32_t e1 = 0;
  int32_t e2 = 0;
  uint64_t m1 = 0ULL;
  uint64_t m2 = 0ULL;
  UnpackFiniteNonZero(a, s1, e1, m1);
  UnpackFiniteNonZero(b, s2, e2, m2);
  s2 = sb;

  // Align magnitudes with 3 guard/round/sticky bits (`<< 3`).
  if (e1 < e2 || (e1 == e2 && m1 < m2)) {
    std::swap(s1, s2);
    std::swap(e1, e2);
    std::swap(m1, m2);
  }

  const uint64_t sig1 = m1 << 3;
  const uint64_t sig2 = Shr64Jam(m2 << 3, static_cast<unsigned>(e1 - e2));
  if (s1 == s2) {
    return RoundPackFp<Bits>(s1, e1, sig1 + sig2, st.RoundMode(), st);
  }

  const uint64_t diff = sig1 - sig2;
  if (diff == 0ULL) {
    return PackFp<Bits>(st.RoundMode() == A64FpRoundMode::NEG_INF, 0, 0ULL);
  }
  return RoundPackFp<Bits>(s1, e1, diff, st.RoundMode(), st);
}

template <typename Bits>
Bits FpMul(Bits a, Bits b, bool mulx, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsNan(a) || IsNan(b)) {
    return ProcessNan2(a, b, st);
  }
  a = FlushInputIfFz(a, st);
  b = FlushInputIfFz(b, st);

  const bool sign = ((a ^ b) & T::kSignBit) != 0;
  if (IsInf(a) || IsInf(b)) {
    if (IsZero(a) || IsZero(b)) {
      if (mulx) {
        // ARMv8 `FMULX(0, Inf) = +/-2.0` (no invalid op exception).
        return PackFp<Bits>(sign, T::kExpBias + 1, 0ULL);
      }
      st.fpsr |= a64::kFpsrIoc;
      return T::kDefaultNan;
    }
    return PackFp<Bits>(sign, T::kExpMax, 0ULL);
  }
  if (IsZero(a) || IsZero(b)) {
    return PackFp<Bits>(sign, 0, 0ULL);
  }

  bool s1 = false;
  bool s2 = false;
  int32_t e1 = 0;
  int32_t e2 = 0;
  uint64_t m1 = 0ULL;
  uint64_t m2 = 0ULL;
  UnpackFiniteNonZero(a, s1, e1, m1);
  UnpackFiniteNonZero(b, s2, e2, m2);

  // `m1 * m2` has 2*kFracBits fractional bits; shift right by `kFracBits - 3`
  // with sticky jamming so leading bit sits at `kFracBits + 3` or `+ 4`.
  const U128 prod = Mul64To128(m1, m2);
  const U128 shifted = Shr128Jam(prod, T::kFracBits - 3U);
  return RoundPackFp<Bits>(sign, e1 + e2, shifted.lo, st.RoundMode(), st);
}

// Single-rounding IEEE-754 fused multiply-add: `a * b + c`.
template <typename Bits>
Bits FpFma(Bits a, Bits b, Bits c, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsNan(a) || IsNan(b) || IsNan(c)) {
    // Per ARMv8-A, `0 * Inf + qNaN` also raises `IOC`.
    if ((IsInf(a) && IsZero(b)) || (IsZero(a) && IsInf(b))) {
      st.fpsr |= a64::kFpsrIoc;
    }
    return ProcessNan3(a, b, c, st);
  }
  a = FlushInputIfFz(a, st);
  b = FlushInputIfFz(b, st);
  c = FlushInputIfFz(c, st);

  const bool prod_sign = ((a ^ b) & T::kSignBit) != 0;
  const bool c_sign = (c & T::kSignBit) != 0;

  if (IsInf(a) || IsInf(b)) {
    if (IsZero(a) || IsZero(b)) {
      st.fpsr |= a64::kFpsrIoc;
      return T::kDefaultNan;
    }
    if (IsInf(c) && (prod_sign != c_sign)) {
      st.fpsr |= a64::kFpsrIoc;
      return T::kDefaultNan;
    }
    return PackFp<Bits>(prod_sign, T::kExpMax, 0ULL);
  }
  if (IsInf(c)) {
    return c;
  }
  if (IsZero(a) || IsZero(b)) {
    if (IsZero(c)) {
      const bool sign =
          (prod_sign == c_sign) ? prod_sign : (st.RoundMode() == A64FpRoundMode::NEG_INF);
      return PackFp<Bits>(sign, 0, 0ULL);
    }
    return c;
  }
  if (IsZero(c)) {
    return FpMul(a, b, /*mulx=*/false, st);
  }

  bool sa = false;
  bool sb = false;
  bool sc = false;
  int32_t ea = 0;
  int32_t eb = 0;
  int32_t ec = 0;
  uint64_t ma = 0ULL;
  uint64_t mb = 0ULL;
  uint64_t mc = 0ULL;
  UnpackFiniteNonZero(a, sa, ea, ma);
  UnpackFiniteNonZero(b, sb, eb, mb);
  UnpackFiniteNonZero(c, sc, ec, mc);

  // Place exact `a * b` product with MSB at bit 125 (or 124) inside `U128`
  // (shift left by `124 - 2*kFracBits`).
  constexpr unsigned kBaseShift = 124U - (2U * T::kFracBits);
  U128 p128 = Shl128(Mul64To128(ma, mb), kBaseShift);
  int32_t ep = ea + eb;
  if ((p128.hi >> 61) != 0ULL) {
    // Product overflowed into bit 125; shift right by 1 and increment `ep`.
    p128 = Shr128Jam(p128, 1U);
    ++ep;
  }

  // Place `c` at the same binary point (MSB at bit 124: shift left by `124 - kFracBits`).
  U128 c128 = Shl128(U128{0ULL, mc}, 124U - T::kFracBits);

  bool res_sign = prod_sign;
  int32_t res_exp = ep;
  U128 res128{};

  if (ep >= ec) {
    const unsigned diff = static_cast<unsigned>(ep - ec);
    const U128 c_aligned = Shr128Jam(c128, diff);
    if (prod_sign == sc) {
      res128 = Add128(p128, c_aligned);
    } else if (Ge128(p128, c_aligned)) {
      res128 = Sub128(p128, c_aligned);
      res_sign = prod_sign;
    } else {
      res128 = Sub128(c_aligned, p128);
      res_sign = sc;
    }
  } else {
    const unsigned diff = static_cast<unsigned>(ec - ep);
    const U128 p_aligned = Shr128Jam(p128, diff);
    res_exp = ec;
    if (prod_sign == sc) {
      res128 = Add128(c128, p_aligned);
    } else if (Ge128(c128, p_aligned)) {
      res128 = Sub128(c128, p_aligned);
      res_sign = sc;
    } else {
      res128 = Sub128(p_aligned, c128);
      res_sign = prod_sign;
    }
  }

  if (res128.hi == 0ULL && res128.lo == 0ULL) {
    return PackFp<Bits>(st.RoundMode() == A64FpRoundMode::NEG_INF, 0, 0ULL);
  }

  // Normalize `res128` so its MSB lands at bit 124, then compress with sticky
  // jamming into 64-bit `RoundPackFp` format (MSB at `kFracBits + 3`).
  const unsigned msb = (res128.hi != 0ULL)
                           ? (127U - static_cast<unsigned>(std::countl_zero(res128.hi)))
                           : (63U - static_cast<unsigned>(std::countl_zero(res128.lo)));
  if (msb > 124U) {
    const unsigned s = msb - 124U;
    res128 = Shr128Jam(res128, s);
    res_exp += static_cast<int32_t>(s);
  } else if (msb < 124U) {
    const unsigned s = 124U - msb;
    res128 = Shl128(res128, s);
    res_exp -= static_cast<int32_t>(s);
  }

  const U128 packed = Shr128Jam(res128, 124U - (T::kFracBits + 3U));
  return RoundPackFp<Bits>(res_sign, res_exp, packed.lo, st.RoundMode(), st);
}

template <typename Bits>
Bits FpDiv(Bits a, Bits b, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsNan(a) || IsNan(b)) {
    return ProcessNan2(a, b, st);
  }
  a = FlushInputIfFz(a, st);
  b = FlushInputIfFz(b, st);

  const bool sign = ((a ^ b) & T::kSignBit) != 0;
  if (IsInf(a)) {
    if (IsInf(b)) {
      st.fpsr |= a64::kFpsrIoc;
      return T::kDefaultNan;
    }
    return PackFp<Bits>(sign, T::kExpMax, 0ULL);
  }
  if (IsZero(b)) {
    if (IsZero(a)) {
      st.fpsr |= a64::kFpsrIoc;
      return T::kDefaultNan;
    }
    st.fpsr |= a64::kFpsrDzc;
    return PackFp<Bits>(sign, T::kExpMax, 0ULL);
  }
  if (IsInf(b) || IsZero(a)) {
    return PackFp<Bits>(sign, 0, 0ULL);
  }

  bool sa = false;
  bool sb = false;
  int32_t ea = 0;
  int32_t eb = 0;
  uint64_t ma = 0ULL;
  uint64_t mb = 0ULL;
  UnpackFiniteNonZero(a, sa, ea, ma);
  UnpackFiniteNonZero(b, sb, eb, mb);

  int32_t exp = ea - eb;
  if (ma < mb) {
    ma <<= 1;
    --exp;
  }

  // Exact binary restoring division producing `kFracBits + 3` quotient bits
  // plus sticky remainder bit 0.
  uint64_t q = 0ULL;
  uint64_t rem = ma;
  for (unsigned i = 0; i <= T::kFracBits + 2U; ++i) {
    q <<= 1;
    if (rem >= mb) {
      rem -= mb;
      q |= 1ULL;
    }
    rem <<= 1;
  }
  q = (q << 1) | ((rem != 0ULL) ? 1ULL : 0ULL);
  return RoundPackFp<Bits>(sign, exp, q, st.RoundMode(), st);
}

template <typename Bits>
Bits FpSqrt(Bits a, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsNan(a)) {
    return ProcessNan1(a, st);
  }
  a = FlushInputIfFz(a, st);
  if (IsZero(a)) {
    return a;  // `sqrt(-0.0) == -0.0`.
  }
  const bool sign = (a & T::kSignBit) != 0;
  if (sign) {
    st.fpsr |= a64::kFpsrIoc;
    return T::kDefaultNan;
  }
  if (IsInf(a)) {
    return a;
  }

  bool sa = false;
  int32_t ea = 0;
  uint64_t ma = 0ULL;
  UnpackFiniteNonZero(a, sa, ea, ma);

  // Make exponent even so `sqrt(m * 2^ea) = sqrt(m_adj) * 2^(ea/2)`.
  if ((ea & 1) != 0) {
    ma <<= 1;
    --ea;
  }
  const int32_t exp = ea / 2;

  // Digit-by-digit binary integer square root producing `kFracBits + 3` bits
  // plus exact sticky remainder bit 0.
  U128 rad = Shl128(U128{0ULL, ma}, T::kFracBits + 4U);
  uint64_t root = 0ULL;
  for (int i = static_cast<int>(T::kFracBits + 2U); i >= 0; --i) {
    const uint64_t cand = root | (uint64_t{1} << static_cast<unsigned>(i));
    const U128 sq = Mul64To128(cand, cand);
    if (Ge128(rad, sq)) {
      root = cand;
    }
  }
  const U128 rem = Sub128(rad, Mul64To128(root, root));
  const uint64_t sig = (root << 1) | ((rem.hi != 0ULL || rem.lo != 0ULL) ? 1ULL : 0ULL);
  return RoundPackFp<Bits>(false, exp, sig, st.RoundMode(), st);
}

// Total-order magnitude comparison for finite/infinite values (exact `-0.0 < +0.0`).
template <typename Bits>
bool FpLessWithSignedZero(Bits a, Bits b) noexcept {
  using T = FpTraits<Bits>;
  const bool sa = (a & T::kSignBit) != 0;
  const bool sb = (b & T::kSignBit) != 0;
  if (sa != sb) {
    return sa;  // Negative (including -0.0) < Positive (including +0.0).
  }
  return sa ? (a > b) : (a < b);
}

template <typename Bits>
Bits FpMinMax(Bits a, Bits b, bool is_max, bool is_nm, A64FpState& st) noexcept {
  if (IsNan(a) || IsNan(b)) {
    if (is_nm) {
      if (IsSnan(a) || IsSnan(b)) {
        return ProcessNan2(a, b, st);
      }
      if (IsNan(a) && !IsNan(b)) {
        return FlushInputIfFz(b, st);
      }
      if (!IsNan(a) && IsNan(b)) {
        return FlushInputIfFz(a, st);
      }
    }
    return ProcessNan2(a, b, st);
  }
  a = FlushInputIfFz(a, st);
  b = FlushInputIfFz(b, st);
  const bool a_lt_b = FpLessWithSignedZero(a, b);
  return is_max ? (a_lt_b ? b : a) : (a_lt_b ? a : b);
}

template <typename Bits>
uint64_t FpCompareNzcv(Bits a, Bits b, bool signaling, A64FpState& st) noexcept {
  if (IsNan(a) || IsNan(b)) {
    if (signaling || IsSnan(a) || IsSnan(b)) {
      st.fpsr |= a64::kFpsrIoc;
    }
    // ARMv8 unordered compare: N=0, Z=0, C=1, V=1 -> `0x3000'0000`.
    return a64::kPstateC | a64::kPstateV;
  }
  a = FlushInputIfFz(a, st);
  b = FlushInputIfFz(b, st);

  if (IsZero(a) && IsZero(b)) {
    return a64::kPstateZ | a64::kPstateC;  // EQ: 0110
  }
  if (a == b) {
    return a64::kPstateZ | a64::kPstateC;                             // EQ: 0110
  }
  return FpLessWithSignedZero(a, b) ? a64::kPstateN : a64::kPstateC;  // LT: 1000, GT: 0010
}

template <typename Bits>
Bits FpRoundToInt(Bits a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  if (IsNan(a)) {
    return ProcessNan1(a, st);
  }
  a = FlushInputIfFz(a, st);
  if (IsZero(a) || IsInf(a)) {
    return a;
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, sign, exp, sig);

  if (exp >= static_cast<int32_t>(T::kFracBits)) {
    return a;  // Already an exact integer.
  }

  // Shift `sig` right so the integer unit sits at bit 3 (bits [2:0] = guard/round/sticky).
  const unsigned frac_shift = static_cast<unsigned>(static_cast<int32_t>(T::kFracBits) - exp);
  const uint64_t scaled = Shr64Jam(sig, (frac_shift > 3U) ? (frac_shift - 3U) : 0U);
  const uint64_t shifted = (frac_shift < 3U) ? (scaled << (3U - frac_shift)) : scaled;
  const uint64_t round_bits = shifted & 7ULL;
  uint64_t int_mag = shifted >> 3;

  bool inc = false;
  switch (rm) {
    case A64FpRoundMode::TIE_EVEN:
      inc = (round_bits > 4ULL) || (round_bits == 4ULL && ((int_mag & 1ULL) != 0ULL));
      break;
    case A64FpRoundMode::POS_INF:
      inc = !sign && (round_bits != 0ULL);
      break;
    case A64FpRoundMode::NEG_INF:
      inc = sign && (round_bits != 0ULL);
      break;
    case A64FpRoundMode::ZERO:
      inc = false;
      break;
    case A64FpRoundMode::TIE_AWAY:
      inc = (round_bits >= 4ULL);
      break;
  }

  if (inc) {
    ++int_mag;
  }
  if (exact && round_bits != 0ULL) {
    st.fpsr |= a64::kFpsrIxc;
  }
  if (int_mag == 0ULL) {
    return PackFp<Bits>(sign, 0, 0ULL);
  }

  const unsigned msb = 63U - static_cast<unsigned>(std::countl_zero(int_mag));
  const int32_t res_exp = static_cast<int32_t>(msb);
  const uint64_t res_frac =
      (msb <= T::kFracBits) ? (int_mag << (T::kFracBits - msb)) : (int_mag >> (msb - T::kFracBits));
  return PackFp<Bits>(sign, res_exp + T::kExpBias, res_frac);
}

template <typename Bits>
Bits IntToFp(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits, A64FpState& st) noexcept {
  bool sign = false;
  uint64_t mag = 0ULL;
  if (is_64bit) {
    if (is_signed && static_cast<int64_t>(val) < 0) {
      sign = true;
      mag = uint64_t{0} - val;
    } else {
      mag = val;
    }
  } else {
    const uint32_t v32 = static_cast<uint32_t>(val);
    if (is_signed && static_cast<int32_t>(v32) < 0) {
      sign = true;
      mag = static_cast<uint64_t>(uint32_t{0} - v32);
    } else {
      mag = static_cast<uint64_t>(v32);
    }
  }

  if (mag == 0ULL) {
    return PackFp<Bits>(false, 0, 0ULL);
  }

  // `RoundPackFp` normalizes `mag` from `msb` to `kLeadBit = kFracBits + 3`,
  // adjusting `exp` by `(msb - kLeadBit)`, so passing `kLeadBit - fbits` yields
  // the exact unbiased exponent `msb - fbits` for `mag * 2^(-fbits)`.
  constexpr int32_t kLeadBit = static_cast<int32_t>(FpTraits<Bits>::kFracBits + 3U);
  const int32_t exp = kLeadBit - static_cast<int32_t>(fbits);
  return RoundPackFp<Bits>(sign, exp, mag, st.RoundMode(), st);
}

template <typename Bits>
uint64_t FpToInt(Bits a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                 A64FpState& st) noexcept {
  using T = FpTraits<Bits>;
  const uint64_t max_pos = is_64bit ? (is_signed ? static_cast<uint64_t>(INT64_MAX) : UINT64_MAX)
                                    : (is_signed ? static_cast<uint64_t>(INT32_MAX) : UINT32_MAX);
  const uint64_t min_neg =
      is_64bit ? (is_signed ? static_cast<uint64_t>(INT64_MIN) : 0ULL)
               : (is_signed ? static_cast<uint64_t>(static_cast<uint32_t>(INT32_MIN)) : 0ULL);

  if (IsNan(a)) {
    st.fpsr |= a64::kFpsrIoc;
    return 0ULL;
  }
  a = FlushInputIfFz(a, st);
  if (IsZero(a)) {
    return 0ULL;
  }

  const bool sign = (a & T::kSignBit) != 0;
  if (IsInf(a)) {
    st.fpsr |= a64::kFpsrIoc;
    return sign ? min_neg : max_pos;
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  exp += static_cast<int32_t>(fbits);

  // Compute exact rounded integer magnitude using `U128` + 3 rounding bits.
  uint64_t mag = 0ULL;
  bool inexact = false;
  bool overflow = false;

  if (exp >= 64) {
    overflow = true;
  } else if (exp >= static_cast<int32_t>(T::kFracBits)) {
    const unsigned lsh = static_cast<unsigned>(exp - static_cast<int32_t>(T::kFracBits));
    mag = sig << lsh;
  } else {
    const unsigned rsh = static_cast<unsigned>(static_cast<int32_t>(T::kFracBits) - exp);
    uint64_t round_bits = 0ULL;
    if (rsh >= 64U) {
      mag = 0ULL;
      round_bits = 1ULL;  // Non-zero sticky.
    } else {
      const uint64_t shifted = Shr64Jam(sig, (rsh > 3U) ? (rsh - 3U) : 0U);
      const uint64_t aligned = (rsh < 3U) ? (shifted << (3U - rsh)) : shifted;
      round_bits = aligned & 7ULL;
      mag = aligned >> 3;
    }
    inexact = (round_bits != 0ULL);

    bool inc = false;
    switch (rm) {
      case A64FpRoundMode::TIE_EVEN:
        inc = (round_bits > 4ULL) || (round_bits == 4ULL && ((mag & 1ULL) != 0ULL));
        break;
      case A64FpRoundMode::POS_INF:
        inc = !sign && (round_bits != 0ULL);
        break;
      case A64FpRoundMode::NEG_INF:
        inc = sign && (round_bits != 0ULL);
        break;
      case A64FpRoundMode::ZERO:
        inc = false;
        break;
      case A64FpRoundMode::TIE_AWAY:
        inc = (round_bits >= 4ULL);
        break;
    }
    if (inc) {
      if (mag == UINT64_MAX) {
        overflow = true;
      } else {
        ++mag;
      }
    }
  }

  if (!is_signed) {
    if (sign) {
      if (mag != 0ULL || overflow) {
        st.fpsr |= a64::kFpsrIoc;
      } else if (inexact) {
        st.fpsr |= a64::kFpsrIxc;
      }
      return 0ULL;
    }
    if (overflow || mag > max_pos) {
      st.fpsr |= a64::kFpsrIoc;
      return max_pos;
    }
    if (inexact) {
      st.fpsr |= a64::kFpsrIxc;
    }
    return is_64bit ? mag : static_cast<uint64_t>(static_cast<uint32_t>(mag));
  }

  const uint64_t abs_min = is_64bit ? (uint64_t{1} << 63) : (uint64_t{1} << 31);
  if (sign) {
    if (overflow || mag > abs_min) {
      st.fpsr |= a64::kFpsrIoc;
      return min_neg;
    }
    if (inexact) {
      st.fpsr |= a64::kFpsrIxc;
    }
    const uint64_t res = uint64_t{0} - mag;
    return is_64bit ? res : static_cast<uint64_t>(static_cast<uint32_t>(res));
  }

  if (overflow || mag > max_pos) {
    st.fpsr |= a64::kFpsrIoc;
    return max_pos;
  }
  if (inexact) {
    st.fpsr |= a64::kFpsrIxc;
  }
  return is_64bit ? mag : static_cast<uint64_t>(static_cast<uint32_t>(mag));
}

}  // namespace

// -----------------------------------------------------------------------------
// Public `f32` operations
// -----------------------------------------------------------------------------

uint32_t A64F32Add(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpAddSub<uint32_t>(a, b, false, st);
}
uint32_t A64F32Sub(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpAddSub<uint32_t>(a, b, true, st);
}
uint32_t A64F32Mul(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpMul<uint32_t>(a, b, false, st);
}
uint32_t A64F32Mulx(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpMul<uint32_t>(a, b, true, st);
}
uint32_t A64F32Div(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpDiv<uint32_t>(a, b, st);
}
uint32_t A64F32Sqrt(uint32_t a, A64FpState& st) noexcept {
  return FpSqrt<uint32_t>(a, st);
}
uint32_t A64F32Fma(uint32_t a, uint32_t b, uint32_t c, A64FpState& st) noexcept {
  return FpFma<uint32_t>(a, b, c, st);
}
uint32_t A64F32Min(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpMinMax<uint32_t>(a, b, false, false, st);
}
uint32_t A64F32Max(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpMinMax<uint32_t>(a, b, true, false, st);
}
uint32_t A64F32MinNm(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpMinMax<uint32_t>(a, b, false, true, st);
}
uint32_t A64F32MaxNm(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return FpMinMax<uint32_t>(a, b, true, true, st);
}
uint32_t A64F32RoundToInt(uint32_t a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept {
  return FpRoundToInt<uint32_t>(a, rm, exact, st);
}
uint64_t A64F32CompareNzcv(uint32_t a, uint32_t b, bool signaling, A64FpState& st) noexcept {
  return FpCompareNzcv<uint32_t>(a, b, signaling, st);
}

uint32_t A64F32Recpe(uint32_t a, A64FpState& st) noexcept {
  if (IsNan(a)) {
    return ProcessNan1(a, st);
  }
  return A64F32Div(0x3F80'0000U, a, st);
}
uint32_t A64F32Rsqrte(uint32_t a, A64FpState& st) noexcept {
  if (IsNan(a)) {
    return ProcessNan1(a, st);
  }
  const uint32_t sq = A64F32Sqrt(a, st);
  if (IsNan(sq)) {
    return sq;
  }
  return A64F32Div(0x3F80'0000U, sq, st);
}
uint32_t A64F32Recps(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if ((IsInf(a) && IsZero(b)) || (IsZero(a) && IsInf(b))) {
    return 0x4000'0000U;  // 2.0f
  }
  return A64F32Fma(a ^ 0x8000'0000U, b, 0x4000'0000U, st);
}
uint32_t A64F32Rsqrts(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if ((IsInf(a) && IsZero(b)) || (IsZero(a) && IsInf(b))) {
    return 0x3FC0'0000U;                                                  // 1.5f
  }
  const uint32_t sub = A64F32Fma(a ^ 0x8000'0000U, b, 0x4040'0000U, st);  // 3.0f - a*b
  return A64F32Mul(sub, 0x3F00'0000U, st);                                // * 0.5f
}

// -----------------------------------------------------------------------------
// Public `f64` operations
// -----------------------------------------------------------------------------

uint64_t A64F64Add(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpAddSub<uint64_t>(a, b, false, st);
}
uint64_t A64F64Sub(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpAddSub<uint64_t>(a, b, true, st);
}
uint64_t A64F64Mul(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpMul<uint64_t>(a, b, false, st);
}
uint64_t A64F64Mulx(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpMul<uint64_t>(a, b, true, st);
}
uint64_t A64F64Div(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpDiv<uint64_t>(a, b, st);
}
uint64_t A64F64Sqrt(uint64_t a, A64FpState& st) noexcept {
  return FpSqrt<uint64_t>(a, st);
}
uint64_t A64F64Fma(uint64_t a, uint64_t b, uint64_t c, A64FpState& st) noexcept {
  return FpFma<uint64_t>(a, b, c, st);
}
uint64_t A64F64Min(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpMinMax<uint64_t>(a, b, false, false, st);
}
uint64_t A64F64Max(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpMinMax<uint64_t>(a, b, true, false, st);
}
uint64_t A64F64MinNm(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpMinMax<uint64_t>(a, b, false, true, st);
}
uint64_t A64F64MaxNm(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return FpMinMax<uint64_t>(a, b, true, true, st);
}
uint64_t A64F64RoundToInt(uint64_t a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept {
  return FpRoundToInt<uint64_t>(a, rm, exact, st);
}
uint64_t A64F64CompareNzcv(uint64_t a, uint64_t b, bool signaling, A64FpState& st) noexcept {
  return FpCompareNzcv<uint64_t>(a, b, signaling, st);
}

uint64_t A64F64Recpe(uint64_t a, A64FpState& st) noexcept {
  if (IsNan(a)) {
    return ProcessNan1(a, st);
  }
  return A64F64Div(0x3FF0'0000'0000'0000ULL, a, st);
}
uint64_t A64F64Rsqrte(uint64_t a, A64FpState& st) noexcept {
  if (IsNan(a)) {
    return ProcessNan1(a, st);
  }
  const uint64_t sq = A64F64Sqrt(a, st);
  if (IsNan(sq)) {
    return sq;
  }
  return A64F64Div(0x3FF0'0000'0000'0000ULL, sq, st);
}
uint64_t A64F64Recps(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if ((IsInf(a) && IsZero(b)) || (IsZero(a) && IsInf(b))) {
    return 0x4000'0000'0000'0000ULL;  // 2.0
  }
  return A64F64Fma(a ^ 0x8000'0000'0000'0000ULL, b, 0x4000'0000'0000'0000ULL, st);
}
uint64_t A64F64Rsqrts(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if ((IsInf(a) && IsZero(b)) || (IsZero(a) && IsInf(b))) {
    return 0x3FF8'0000'0000'0000ULL;  // 1.5
  }
  const uint64_t sub = A64F64Fma(a ^ 0x8000'0000'0000'0000ULL, b, 0x4008'0000'0000'0000ULL, st);
  return A64F64Mul(sub, 0x3FE0'0000'0000'0000ULL, st);
}

// -----------------------------------------------------------------------------
// Precision & Integer Conversions
// -----------------------------------------------------------------------------

uint64_t A64F32ToF64(uint32_t a, A64FpState& st) noexcept {
  if (IsNan(a)) {
    if (IsSnan(a)) {
      st.fpsr |= a64::kFpsrIoc;
    }
    if (st.DefaultNan()) {
      return FpTraits<uint64_t>::kDefaultNan;
    }
    const uint64_t sign = (a & 0x8000'0000U) != 0U ? FpTraits<uint64_t>::kSignBit : 0ULL;
    const uint64_t payload = static_cast<uint64_t>(a & 0x007F'FFFFU) << 29;
    return sign | FpTraits<uint64_t>::kExpMask | FpTraits<uint64_t>::kQuietBit | payload;
  }
  a = FlushInputIfFz(a, st);
  const bool sign = (a & 0x8000'0000U) != 0U;
  if (IsZero(a)) {
    return PackFp<uint64_t>(sign, 0, 0ULL);
  }
  if (IsInf(a)) {
    return PackFp<uint64_t>(sign, FpTraits<uint64_t>::kExpMax, 0ULL);
  }
  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  return PackFp<uint64_t>(sign, exp + FpTraits<uint64_t>::kExpBias, sig << 29);
}

uint32_t A64F64ToF32(uint64_t a, A64FpState& st) noexcept {
  if (IsNan(a)) {
    if (IsSnan(a)) {
      st.fpsr |= a64::kFpsrIoc;
    }
    if (st.DefaultNan()) {
      return FpTraits<uint32_t>::kDefaultNan;
    }
    const uint32_t sign = (a & FpTraits<uint64_t>::kSignBit) != 0ULL ? 0x8000'0000U : 0U;
    const uint32_t payload = static_cast<uint32_t>((a & FpTraits<uint64_t>::kFracMask) >> 29);
    return sign | FpTraits<uint32_t>::kExpMask | FpTraits<uint32_t>::kQuietBit | payload;
  }
  a = FlushInputIfFz(a, st);
  const bool sign = (a & FpTraits<uint64_t>::kSignBit) != 0ULL;
  if (IsZero(a)) {
    return PackFp<uint32_t>(sign, 0, 0ULL);
  }
  if (IsInf(a)) {
    return PackFp<uint32_t>(sign, FpTraits<uint32_t>::kExpMax, 0ULL);
  }
  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  return RoundPackFp<uint32_t>(sign, exp, Shr64Jam(sig, 26U), st.RoundMode(), st);
}

uint32_t A64F16ToF32(uint16_t a, A64FpState& st) noexcept {
  const uint32_t sign = (a & 0x8000U) != 0U ? 0x8000'0000U : 0U;
  const uint32_t exp = (a >> 10) & 0x1FU;
  const uint32_t frac = a & 0x3FFU;
  if (exp == 0x1FU) {
    if (frac == 0U) {
      return sign | FpTraits<uint32_t>::kPosInf;
    }
    if ((frac & 0x200U) == 0U) {
      st.fpsr |= a64::kFpsrIoc;
    }
    return st.DefaultNan() ? FpTraits<uint32_t>::kDefaultNan
                           : (sign | FpTraits<uint32_t>::kExpMask | FpTraits<uint32_t>::kQuietBit |
                              (frac << 13));
  }
  if (exp == 0U) {
    if (frac == 0U) {
      return sign;
    }
    const unsigned msb = 31U - static_cast<unsigned>(std::countl_zero(frac));
    const unsigned shift = 10U - msb;
    const uint32_t norm_frac = (frac << shift) & 0x3FFU;
    const int32_t e = 1 - 15 - static_cast<int32_t>(shift);
    return sign | (static_cast<uint32_t>(e + 127) << 23) | (norm_frac << 13);
  }
  return sign | ((exp - 15U + 127U) << 23) | (frac << 13);
}

uint16_t A64F32ToF16(uint32_t a, A64FpState& st) noexcept {
  const uint16_t sign = (a & 0x8000'0000U) != 0U ? 0x8000U : 0U;
  if (IsNan(a)) {
    if (IsSnan(a)) {
      st.fpsr |= a64::kFpsrIoc;
    }
    return st.DefaultNan() ? 0x7E00U : static_cast<uint16_t>(sign | 0x7E00U | ((a >> 13) & 0x3FFU));
  }
  a = FlushInputIfFz(a, st);
  if (IsZero(a)) {
    return sign;
  }
  if (IsInf(a)) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  // Shift 24-bit `sig` right by 10 bits with sticky jamming -> MSB at bit 13 (10 frac + 3 round).
  uint64_t shifted = Shr64Jam(sig, 10U);
  int32_t biased = exp + 15;
  bool tininess = false;
  if (biased <= 0) {
    tininess = true;
    shifted = Shr64Jam(shifted, static_cast<unsigned>(1 - biased));
    biased = 0;
  }

  const uint64_t rb = shifted & 7ULL;
  uint64_t mant = shifted >> 3;
  const A64FpRoundMode rm = st.RoundMode();
  bool inc = false;
  if (rm == A64FpRoundMode::TIE_EVEN) {
    inc = (rb > 4ULL) || (rb == 4ULL && ((mant & 1ULL) != 0ULL));
  } else if (rm == A64FpRoundMode::POS_INF) {
    inc = (sign == 0U) && (rb != 0ULL);
  } else if (rm == A64FpRoundMode::NEG_INF) {
    inc = (sign != 0U) && (rb != 0ULL);
  }
  if (inc) {
    ++mant;
    if (biased == 0 && mant == 0x400ULL) {
      biased = 1;
    } else if (biased > 0 && mant == 0x800ULL) {
      mant >>= 1;
      ++biased;
    }
  }
  if (biased >= 31) {
    st.fpsr |= a64::kFpsrOfc | a64::kFpsrIxc;
    const bool to_max = (rm == A64FpRoundMode::ZERO) ||
                        (rm == A64FpRoundMode::POS_INF && sign != 0U) ||
                        (rm == A64FpRoundMode::NEG_INF && sign == 0U);
    return static_cast<uint16_t>(sign | (to_max ? 0x7BFFU : 0x7C00U));
  }
  if (rb != 0ULL) {
    st.fpsr |= a64::kFpsrIxc;
    if (tininess) {
      st.fpsr |= a64::kFpsrUfc;
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(biased) << 10) | (mant & 0x3FFU));
}

uint64_t A64F16ToF64(uint16_t a, A64FpState& st) noexcept {
  return A64F32ToF64(A64F16ToF32(a, st), st);
}

uint16_t A64F64ToF16(uint64_t a, A64FpState& st) noexcept {
  // Exact single-rounding f64 -> f16 via `A64F32ToF16` when exact or via
  // direct f64 significand jamming to avoid double rounding.
  const uint16_t sign = (a & FpTraits<uint64_t>::kSignBit) != 0ULL ? 0x8000U : 0U;
  if (IsNan(a)) {
    if (IsSnan(a)) {
      st.fpsr |= a64::kFpsrIoc;
    }
    return st.DefaultNan() ? 0x7E00U : static_cast<uint16_t>(sign | 0x7E00U | ((a >> 42) & 0x3FFU));
  }
  a = FlushInputIfFz(a, st);
  if (IsZero(a)) {
    return sign;
  }
  if (IsInf(a)) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  // Prepare a jam-rounded f32 whose round/sticky bits preserve exact f64 tail.
  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  uint64_t shifted = Shr64Jam(sig, 39U);  // 52 - 13 = 39 -> MSB at bit 13.
  int32_t biased = exp + 15;
  bool tininess = false;
  if (biased <= 0) {
    tininess = true;
    shifted = Shr64Jam(shifted, static_cast<unsigned>(1 - biased));
    biased = 0;
  }
  const uint64_t rb = shifted & 7ULL;
  uint64_t mant = shifted >> 3;
  const A64FpRoundMode rm = st.RoundMode();
  bool inc = false;
  if (rm == A64FpRoundMode::TIE_EVEN) {
    inc = (rb > 4ULL) || (rb == 4ULL && ((mant & 1ULL) != 0ULL));
  } else if (rm == A64FpRoundMode::POS_INF) {
    inc = (sign == 0U) && (rb != 0ULL);
  } else if (rm == A64FpRoundMode::NEG_INF) {
    inc = (sign != 0U) && (rb != 0ULL);
  }
  if (inc) {
    ++mant;
    if (biased == 0 && mant == 0x400ULL) {
      biased = 1;
    } else if (biased > 0 && mant == 0x800ULL) {
      mant >>= 1;
      ++biased;
    }
  }
  if (biased >= 31) {
    st.fpsr |= a64::kFpsrOfc | a64::kFpsrIxc;
    const bool to_max = (rm == A64FpRoundMode::ZERO) ||
                        (rm == A64FpRoundMode::POS_INF && sign != 0U) ||
                        (rm == A64FpRoundMode::NEG_INF && sign == 0U);
    return static_cast<uint16_t>(sign | (to_max ? 0x7BFFU : 0x7C00U));
  }
  if (rb != 0ULL) {
    st.fpsr |= a64::kFpsrIxc;
    if (tininess) {
      st.fpsr |= a64::kFpsrUfc;
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(biased) << 10) | (mant & 0x3FFU));
}

uint32_t A64IntToF32(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits,
                     A64FpState& st) noexcept {
  return IntToFp<uint32_t>(val, is_signed, is_64bit, fbits, st);
}

uint64_t A64IntToF64(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits,
                     A64FpState& st) noexcept {
  return IntToFp<uint64_t>(val, is_signed, is_64bit, fbits, st);
}

uint64_t A64F32ToInt(uint32_t a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                     A64FpState& st) noexcept {
  return FpToInt<uint32_t>(a, is_signed, is_64bit, fbits, rm, st);
}

uint64_t A64F64ToInt(uint64_t a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                     A64FpState& st) noexcept {
  return FpToInt<uint64_t>(a, is_signed, is_64bit, fbits, rm, st);
}

// -----------------------------------------------------------------------------
// `FEAT_CRC32`
// -----------------------------------------------------------------------------

uint32_t A64Crc32(uint32_t acc, uint64_t data, uint8_t bytes, bool castagnoli) noexcept {
  const uint32_t poly = castagnoli ? 0x82F6'3B78U : 0xEDB8'8320U;
  uint32_t crc = acc;
  for (uint8_t b = 0; b < bytes; ++b) {
    crc ^= static_cast<uint32_t>((data >> (b * 8U)) & 0xFFULL);
    for (int bit = 0; bit < 8; ++bit) {
      crc = ((crc & 1U) != 0U) ? ((crc >> 1) ^ poly) : (crc >> 1);
    }
  }
  return crc;
}

}  // namespace prism
