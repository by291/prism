// =============================================================================
// core/cpu/softfp.cpp — Arch-Neutral Pure-C++20 IEEE 754-2008 SoftFP Core
// =============================================================================
//
// Implements all IEEE 754-2008 binary32 (`f32`), binary64 (`f64`), and
// binary16 (`f16` conversion) software floating-point primitives shared across
// `riscv64`, `aarch64`, and `x86_64` with portable 128-bit arithmetic (no
// `__int128`), explicit exception-flag outputs (no `thread_local` global
// state), and parameterized tininess, NaN, FTZ/DAZ, and int-indefinite rules.
// =============================================================================

#include "core/cpu/softfp.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace prism::softfp {
namespace {

// -----------------------------------------------------------------------------
// Portable 128-Bit Unsigned Arithmetic (Zero `__int128` Extension Usage)
// -----------------------------------------------------------------------------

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

// Right-shifts a 128-bit value by `s` bits, jamming any shifted-out non-zero
// bits into bit 0 as an IEEE sticky bit.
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

// Exact 64x64 -> 128-bit unsigned multiplication using four 32x32 products.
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

// -----------------------------------------------------------------------------
// Rounding, Packing & Unpacking Primitives
// -----------------------------------------------------------------------------

template <typename Bits>
constexpr Bits PackFp(bool sign, int32_t exp, uint64_t frac) noexcept {
  using T = FormatTraits<Bits>;
  return (sign ? T::kSignBit : Bits{0}) | (static_cast<Bits>(exp) << T::kFracBits) |
         (static_cast<Bits>(frac) & T::kFracMask);
}

// Evaluates IEEE 754-2008 rounding increment given `mant` (whose bit 0 is the
// LSB of the destination significand) and 3-bit `round_bits` (guard=4, round=2,
// sticky=1).
constexpr bool ShouldIncrement(bool sign, uint64_t mant, uint64_t round_bits,
                               RoundMode rm) noexcept {
  switch (rm) {
    case RoundMode::TIE_EVEN:
      return (round_bits > 4ULL) || (round_bits == 4ULL && ((mant & 1ULL) != 0ULL));
    case RoundMode::POS_INF:
      return !sign && (round_bits != 0ULL);
    case RoundMode::NEG_INF:
      return sign && (round_bits != 0ULL);
    case RoundMode::ZERO:
      return false;
    case RoundMode::TIE_AWAY:
      return round_bits >= 4ULL;
  }
  return false;
}

// Unpacks a finite non-zero IEEE-754 value into `(sign, unbiased_exp, sig)`
// with its normalized MSB positioned at bit `kFracBits`.
template <typename Bits>
void UnpackFiniteNonZero(Bits x, bool& sign, int32_t& exp, uint64_t& sig) noexcept {
  using T = FormatTraits<Bits>;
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

// Rounds and packs a significand `sig` whose implicit leading bit targets
// `kLeadBit = kFracBits + 3` (leaving 3 rounding bits: guard=2, round=1,
// sticky=0) and unbiased exponent `exp`.
//
// Enforces both IEEE 754-2008 §7.5 tininess modes:
//   - `BEFORE_ROUNDING` (ARMv8): tiny iff unrounded magnitude < `min_normal`.
//   - `AFTER_ROUNDING` (RISC-V): tiny iff the result rounded *as if the
//     exponent range were unbounded* has magnitude < `min_normal`. When
//     `biased_exp == 0`, we test unbounded rounding at full `kFracBits + 1`
//     precision before applying the subnormal right-shift.
template <typename Bits>
Bits RoundPackFp(bool sign, int32_t exp, uint64_t sig, RoundMode rm, const Policy& policy,
                 uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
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
  bool tiny = false;
  if (biased_exp <= 0) {
    if (policy.flush_to_zero && !policy.x86_nan_policy) {
      // ARMv8 `FPCR.FZ` flushes before rounding and raises `UFC` only.
      flags |= flag::kUnderflow;
      return PackFp<Bits>(sign, 0, 0ULL);
    }

    if (policy.tininess == TininessMode::BEFORE_ROUNDING || biased_exp < 0) {
      tiny = true;
    } else {
      // `biased_exp == 0` with `AFTER_ROUNDING`: check whether rounding with
      // unbounded exponent range (1 extra bit of precision before subnormal
      // shift) carries into `min_normal` (`2 << kFracBits`).
      const uint64_t unbounded_mant = sig >> 3;
      const uint64_t unbounded_rb = sig & 7ULL;
      const bool unbounded_inc = ShouldIncrement(sign, unbounded_mant, unbounded_rb, rm);
      tiny = (unbounded_mant + (unbounded_inc ? 1ULL : 0ULL)) < (uint64_t{2} << T::kFracBits);
    }

    if (policy.flush_to_zero && tiny) {
      // x86 `MXCSR.FTZ` (with `UM == 1`) flushes tiny results to signed zero
      // and raises both `UE` and `PE`.
      flags |= flag::kUnderflow | flag::kInexact;
      return PackFp<Bits>(sign, 0, 0ULL);
    }

    const unsigned sub_shift = static_cast<unsigned>(1 - biased_exp);
    sig = Shr64Jam(sig, sub_shift);
    biased_exp = 0;
  }

  const uint64_t round_bits = sig & 7ULL;
  uint64_t mant = sig >> 3;
  if (ShouldIncrement(sign, mant, round_bits, rm)) {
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
    flags |= flag::kOverflow | flag::kInexact;
    const bool round_to_max_finite = (rm == RoundMode::ZERO) ||
                                     (rm == RoundMode::POS_INF && sign) ||
                                     (rm == RoundMode::NEG_INF && !sign);
    if (round_to_max_finite) {
      return PackFp<Bits>(sign, T::kExpMax - 1, T::kFracMask);
    }
    return PackFp<Bits>(sign, T::kExpMax, 0ULL);
  }

  if (round_bits != 0ULL) {
    flags |= flag::kInexact;
    if (tiny) {
      flags |= flag::kUnderflow;
    }
  }

  return PackFp<Bits>(sign, biased_exp, mant);
}

// Rounds and packs a normalized significand whose MSB sits at bit 13 (10 f16
// fraction bits + 3 rounding bits) into an IEEE binary16 (`f16`) result.
// Note: `FPCR.FZ` does not flush `f16` outputs (ARMv8 uses separate `FZ16`).
uint16_t RoundPackF16(bool sign, int32_t exp, uint64_t shifted, const Policy& policy,
                      uint32_t& flags) noexcept {
  const uint16_t sign_bit = sign ? 0x8000U : 0U;
  const RoundMode rm = policy.round_mode;
  int32_t biased = exp + 15;

  bool tiny = false;
  if (biased <= 0) {
    if (policy.tininess == TininessMode::BEFORE_ROUNDING || biased < 0) {
      tiny = true;
    } else {
      const uint64_t unbounded_mant = shifted >> 3;
      const uint64_t unbounded_rb = shifted & 7ULL;
      const bool unbounded_inc = ShouldIncrement(sign, unbounded_mant, unbounded_rb, rm);
      tiny = (unbounded_mant + (unbounded_inc ? 1ULL : 0ULL)) < 0x800ULL;
    }
    shifted = Shr64Jam(shifted, static_cast<unsigned>(1 - biased));
    biased = 0;
  }

  const uint64_t rb = shifted & 7ULL;
  uint64_t mant = shifted >> 3;
  if (ShouldIncrement(sign, mant, rb, rm)) {
    ++mant;
    if (biased == 0 && mant == 0x400ULL) {
      biased = 1;
    } else if (biased > 0 && mant == 0x800ULL) {
      mant >>= 1;
      ++biased;
    }
  }

  if (biased >= 31) {
    flags |= flag::kOverflow | flag::kInexact;
    const bool to_max = (rm == RoundMode::ZERO) || (rm == RoundMode::POS_INF && sign) ||
                        (rm == RoundMode::NEG_INF && !sign);
    return static_cast<uint16_t>(sign_bit | (to_max ? 0x7BFFU : 0x7C00U));
  }

  if (rb != 0ULL) {
    flags |= flag::kInexact;
    if (tiny) {
      flags |= flag::kUnderflow;
    }
  }

  return static_cast<uint16_t>(sign_bit | (static_cast<uint16_t>(biased) << 10) |
                               static_cast<uint16_t>(mant & 0x3FFU));
}

// -----------------------------------------------------------------------------
// Generic IEEE 754-2008 Arithmetic Core (`f32` / `f64`)
// -----------------------------------------------------------------------------

// Flushes a subnormal result returned directly by a zero-operand fast path
// under x86 `MXCSR.FTZ` (`flush_to_zero && x86_nan_policy`), raising both
// `UE` and `PE`. RISC-V and AArch64 paths remain untouched.
template <typename Bits>
constexpr Bits FlushSubnormalResultIfX86Ftz(Bits res, const Policy& policy,
                                            uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (policy.flush_to_zero && policy.x86_nan_policy && IsSubnormal(res)) {
    flags |= flag::kUnderflow | flag::kInexact;
    return res & T::kSignBit;
  }
  return res;
}

template <typename Bits>
Bits FpAddSub(Bits a, Bits b, bool b_neg, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsNan(a) || IsNan(b)) {
    return ProcessNan2(a, b, policy, flags);
  }

  a = FlushInputIfFz(a, policy, flags);
  b = FlushInputIfFz(b, policy, flags);

  const bool sa = (a & T::kSignBit) != 0;
  const bool sb = ((b & T::kSignBit) != 0) ^ b_neg;

  if (IsInf(a) || IsInf(b)) {
    if (IsInf(a) && IsInf(b) && (sa != sb)) {
      flags |= flag::kInvalid;
      return CanonicalNan<Bits>(policy);
    }
    return PackFp<Bits>(IsInf(a) ? sa : sb, T::kExpMax, 0ULL);
  }

  if (IsZero(a) && IsZero(b)) {
    const bool sign = (sa == sb) ? sa : (policy.round_mode == RoundMode::NEG_INF);
    return PackFp<Bits>(sign, 0, 0ULL);
  }
  if (IsZero(a)) {
    const Bits res = (b & ~T::kSignBit) | (sb ? T::kSignBit : Bits{0});
    return FlushSubnormalResultIfX86Ftz(res, policy, flags);
  }
  if (IsZero(b)) {
    return FlushSubnormalResultIfX86Ftz(a, policy, flags);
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
    return RoundPackFp<Bits>(s1, e1, sig1 + sig2, policy.round_mode, policy, flags);
  }

  const uint64_t diff = sig1 - sig2;
  if (diff == 0ULL) {
    return PackFp<Bits>(policy.round_mode == RoundMode::NEG_INF, 0, 0ULL);
  }
  return RoundPackFp<Bits>(s1, e1, diff, policy.round_mode, policy, flags);
}

template <typename Bits>
Bits FpMul(Bits a, Bits b, bool mulx, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsNan(a) || IsNan(b)) {
    return ProcessNan2(a, b, policy, flags);
  }

  a = FlushInputIfFz(a, policy, flags);
  b = FlushInputIfFz(b, policy, flags);

  const bool sign = ((a ^ b) & T::kSignBit) != 0;
  if (IsInf(a) || IsInf(b)) {
    if (IsZero(a) || IsZero(b)) {
      if (mulx) {
        // ARMv8 `FMULX(0, Inf) = +/-2.0` (no invalid op exception).
        return PackFp<Bits>(sign, T::kExpBias + 1, 0ULL);
      }
      flags |= flag::kInvalid;
      return CanonicalNan<Bits>(policy);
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

  // `m1 * m2` has `2 * kFracBits` fractional bits; shift right by
  // `kFracBits - 3` with sticky jamming so leading bit sits at `kFracBits + 3` or `+ 4`.
  const U128 prod = Mul64To128(m1, m2);
  const U128 shifted = Shr128Jam(prod, T::kFracBits - 3U);
  return RoundPackFp<Bits>(sign, e1 + e2, shifted.lo, policy.round_mode, policy, flags);
}

// Single-rounding IEEE 754-2008 fused multiply-add: `a * b + c`.
template <typename Bits>
Bits FpFma(Bits a, Bits b, Bits c, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsNan(a) || IsNan(b) || IsNan(c)) {
    // Both IEEE 754-2008 (RISC-V §11.6 & ARMv8-A) specify `0 * Inf + qNaN`
    // raises `NV`/`IOC`.
    if ((IsInf(a) && IsZero(b)) || (IsZero(a) && IsInf(b))) {
      flags |= flag::kInvalid;
    }
    return ProcessNan3(a, b, c, policy, flags);
  }

  a = FlushInputIfFz(a, policy, flags);
  b = FlushInputIfFz(b, policy, flags);
  c = FlushInputIfFz(c, policy, flags);

  const bool prod_sign = ((a ^ b) & T::kSignBit) != 0;
  const bool c_sign = (c & T::kSignBit) != 0;

  if (IsInf(a) || IsInf(b)) {
    if (IsZero(a) || IsZero(b)) {
      flags |= flag::kInvalid;
      return CanonicalNan<Bits>(policy);
    }
    if (IsInf(c) && (prod_sign != c_sign)) {
      flags |= flag::kInvalid;
      return CanonicalNan<Bits>(policy);
    }
    return PackFp<Bits>(prod_sign, T::kExpMax, 0ULL);
  }
  if (IsInf(c)) {
    return c;
  }

  if (IsZero(a) || IsZero(b)) {
    if (IsZero(c)) {
      const bool sign =
          (prod_sign == c_sign) ? prod_sign : (policy.round_mode == RoundMode::NEG_INF);
      return PackFp<Bits>(sign, 0, 0ULL);
    }
    return FlushSubnormalResultIfX86Ftz(c, policy, flags);
  }
  if (IsZero(c)) {
    return FpMul(a, b, /*mulx=*/false, policy, flags);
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

  // Place exact `a * b` product with MSB at bit 124 (or 125) inside `U128`
  // (`kBaseShift = 124 - 2 * kFracBits`: 20 for `f64`, 78 for `f32`).
  constexpr unsigned kBaseShift = 124U - (2U * T::kFracBits);
  U128 p128 = Shl128(Mul64To128(ma, mb), kBaseShift);
  int32_t ep = ea + eb;
  if ((p128.hi >> 61) != 0ULL) {
    p128 = Shr128Jam(p128, 1U);
    ++ep;
  }

  // Place `c` at the same binary point (MSB at bit 124).
  const U128 c128 = Shl128(U128{0ULL, mc}, 124U - T::kFracBits);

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
    return PackFp<Bits>(policy.round_mode == RoundMode::NEG_INF, 0, 0ULL);
  }

  // Normalize `res128` so its MSB lands at bit 124, then jam-compress into
  // 64-bit `RoundPackFp` format (MSB at `kFracBits + 3`).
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
  return RoundPackFp<Bits>(res_sign, res_exp, packed.lo, policy.round_mode, policy, flags);
}

template <typename Bits>
Bits FpDiv(Bits a, Bits b, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsNan(a) || IsNan(b)) {
    return ProcessNan2(a, b, policy, flags);
  }

  a = FlushInputIfFz(a, policy, flags);
  b = FlushInputIfFz(b, policy, flags);

  const bool sign = ((a ^ b) & T::kSignBit) != 0;
  if (IsInf(a)) {
    if (IsInf(b)) {
      flags |= flag::kInvalid;
      return CanonicalNan<Bits>(policy);
    }
    return PackFp<Bits>(sign, T::kExpMax, 0ULL);
  }
  if (IsZero(b)) {
    if (IsZero(a)) {
      flags |= flag::kInvalid;
      return CanonicalNan<Bits>(policy);
    }
    flags |= flag::kDivideByZero;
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

  // Compute exact `(kFracBits + 3)`-bit quotient `q = floor((ma * 2^(P+2)) / mb)`
  // and non-zero remainder sticky bit in O(1).
  uint64_t q = 0ULL;
  bool rem_nonzero = false;

  if constexpr (sizeof(Bits) == 4U) {
    // `f32`: `ma < 2^25`, so `ma << 25 < 2^50` fits cleanly in a single 64-bit `UDIV`.
    const uint64_t num = ma << (T::kFracBits + 2U);
    q = num / mb;
    rem_nonzero = (num - (q * mb)) != 0ULL;
  } else {
    // `f64`: pure-integer 2-step reciprocal division (`27 + 27 = 54` quotient bits)
    // using a single 64-bit `UDIV` for a 31-bit reciprocal underestimate `r0 < 2^83 / mb`.
    // Because `r0 * mb < 2^83` and `r0 * mb > 2^83 * (1 - 2^-30)`, each step's
    // remainder stays strictly in `(0, 2 * mb)` with zero underflow and at most
    // one final correction step against `mb`.
    const uint64_t d32 = (mb >> 21) + 1ULL;
    const uint64_t r0 = (uint64_t{1} << 62) / d32;

    // Step 1: top 27 quotient bits (`q1 <= floor((ma * 2^27) / mb)`).
    const U128 p1 = Mul64To128(ma, r0);
    const uint64_t q1 = (p1.hi << 8) | (p1.lo >> 56);
    const U128 rem1 = Sub128(Shl128(U128{0ULL, ma}, 27U), Mul64To128(q1, mb));

    // Step 2: low 27 quotient bits (`q2 <= floor((rem1 * 2^27) / mb)`).
    const U128 p2 = Mul64To128(rem1.lo, r0);
    const uint64_t q2 = (p2.hi << 8) | (p2.lo >> 56);
    U128 rem2 = Sub128(Shl128(U128{0ULL, rem1.lo}, 27U), Mul64To128(q2, mb));

    q = (q1 << 27) + q2;
    while (rem2.hi != 0ULL || rem2.lo >= mb) {
      rem2 = Sub128(rem2, U128{0ULL, mb});
      ++q;
    }
    rem_nonzero = (rem2.hi != 0ULL || rem2.lo != 0ULL);
  }

  const uint64_t sig = (q << 1) | (rem_nonzero ? 1ULL : 0ULL);
  return RoundPackFp<Bits>(sign, exp, sig, policy.round_mode, policy, flags);
}

template <typename Bits>
Bits FpSqrt(Bits a, const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsNan(a)) {
    return ProcessNan1(a, policy, flags);
  }

  a = FlushInputIfFz(a, policy, flags);
  if (IsZero(a)) {
    return a;  // `sqrt(-0.0) == -0.0`.
  }
  const bool sign = (a & T::kSignBit) != 0;
  if (sign) {
    flags |= flag::kInvalid;
    return CanonicalNan<Bits>(policy);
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

  // Compute exact `root = floor(sqrt(ma * 2^(P+4)))` (`P + 3` bits, MSB at `P + 2`)
  // and exact remainder `rem = rad - root^2` in O(1), seeded from host `sqrt`
  // and mathematically verified in exact integer arithmetic (independent of host
  // FPU rounding mode).
  uint64_t root = 0ULL;
  bool rem_nonzero = false;

  if constexpr (sizeof(Bits) == 4U) {
    // `f32`: `rad = ma << 27 < 2^52` is exact in `double`; `sqrt` is accurate
    // to 53 bits while `root` only needs 26 bits.
    const uint64_t rad = ma << (T::kFracBits + 4U);
    root = static_cast<uint64_t>(std::sqrt(static_cast<double>(rad)));
    while ((root + 1ULL) * (root + 1ULL) <= rad) {
      ++root;
    }
    while (root * root > rad) {
      --root;
    }
    rem_nonzero = (rad - (root * root)) != 0ULL;
  } else {
    // `f64`: `ma < 2^54` (with bit 0 == 0 whenever `ma >= 2^53`) is exact in
    // `double`. Scaling `sqrt(ma)` by `2^28` gives a 53-bit seed within a few
    // ULPs of the 55-bit integer root `floor(sqrt(ma * 2^56))`.
    constexpr uint64_t kMinRoot = uint64_t{1} << 54;
    constexpr uint64_t kMaxRoot = (uint64_t{1} << 55) - 1ULL;
    const U128 rad = Shl128(U128{0ULL, ma}, T::kFracBits + 4U);

    const double est = std::sqrt(static_cast<double>(ma)) * 268435456.0;  // * 2^28
    root = std::clamp(static_cast<uint64_t>(est), kMinRoot, kMaxRoot);

    // One exact Newton step brings `root` within +/-1, followed by exact U128
    // boundary verification (`root^2 <= rad < (root + 1)^2`).
    U128 sq = Mul64To128(root, root);
    if (Ge128(rad, sq)) {
      const U128 diff = Sub128(rad, sq);
      const uint64_t denom = (root << 1) | 1ULL;
      if (diff.hi == 0ULL && diff.lo >= denom) {
        root = std::min(kMaxRoot, root + (diff.lo / denom));
      }
    } else {
      const U128 diff = Sub128(sq, rad);
      const uint64_t denom = root << 1;
      if (diff.hi == 0ULL) {
        const uint64_t step = (diff.lo + denom - 1ULL) / denom;
        root = (root > kMinRoot + step) ? (root - step) : kMinRoot;
      }
    }

    while (root < kMaxRoot && Ge128(rad, Mul64To128(root + 1ULL, root + 1ULL))) {
      ++root;
    }
    while (!Ge128(rad, Mul64To128(root, root))) {
      --root;
    }
    const U128 rem = Sub128(rad, Mul64To128(root, root));
    rem_nonzero = (rem.hi != 0ULL || rem.lo != 0ULL);
  }

  const uint64_t sig = (root << 1) | (rem_nonzero ? 1ULL : 0ULL);
  return RoundPackFp<Bits>(false, exp, sig, policy.round_mode, policy, flags);
}

template <typename Bits>
Bits FpRoundToInt(Bits a, RoundMode rm, bool exact, const Policy& policy,
                  uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  if (IsNan(a)) {
    return ProcessNan1(a, policy, flags);
  }

  a = FlushInputIfFz(a, policy, flags);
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

  // Shift `sig` right so the integer unit sits at bit 3 (bits [2:0] = G/R/S).
  const unsigned frac_shift = static_cast<unsigned>(static_cast<int32_t>(T::kFracBits) - exp);
  const uint64_t scaled = Shr64Jam(sig, (frac_shift > 3U) ? (frac_shift - 3U) : 0U);
  const uint64_t shifted = (frac_shift < 3U) ? (scaled << (3U - frac_shift)) : scaled;
  const uint64_t round_bits = shifted & 7ULL;
  uint64_t int_mag = shifted >> 3;

  if (ShouldIncrement(sign, int_mag, round_bits, rm)) {
    ++int_mag;
  }
  if (exact && round_bits != 0ULL) {
    flags |= flag::kInexact;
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
Bits IntToFp(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits, const Policy& policy,
             uint32_t& flags) noexcept {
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
  constexpr int32_t kLeadBit = static_cast<int32_t>(FormatTraits<Bits>::kFracBits + 3U);
  const int32_t exp = kLeadBit - static_cast<int32_t>(fbits);
  return RoundPackFp<Bits>(sign, exp, mag, policy.round_mode, policy, flags);
}

template <typename Bits>
uint64_t FpToInt(Bits a, bool is_signed, bool is_64bit, uint8_t fbits, RoundMode rm,
                 const Policy& policy, uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  const uint64_t max_pos = is_64bit ? (is_signed ? static_cast<uint64_t>(INT64_MAX) : UINT64_MAX)
                                    : (is_signed ? static_cast<uint64_t>(INT32_MAX) : UINT32_MAX);
  const uint64_t min_neg =
      is_64bit ? (is_signed ? static_cast<uint64_t>(INT64_MIN) : 0ULL)
               : (is_signed ? static_cast<uint64_t>(static_cast<uint32_t>(INT32_MIN)) : 0ULL);

  const bool x86_indef = is_signed && policy.nan_to_int == NanToIntPolicy::RETURN_INDEFINITE_MIN;

  if (IsNan(a)) {
    flags |= flag::kInvalid;
    if (x86_indef) {
      return min_neg;
    }
    return (policy.nan_to_int == NanToIntPolicy::RETURN_MAX_POS) ? max_pos : 0ULL;
  }

  a = FlushInputIfFz(a, policy, flags);
  if (IsZero(a)) {
    return 0ULL;
  }

  const bool sign = (a & T::kSignBit) != 0;
  if (IsInf(a)) {
    flags |= flag::kInvalid;
    return (x86_indef || sign) ? min_neg : max_pos;
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  exp += static_cast<int32_t>(fbits);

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
    if (ShouldIncrement(sign, mag, round_bits, rm)) {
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
        flags |= flag::kInvalid;
      } else if (inexact) {
        flags |= flag::kInexact;
      }
      return 0ULL;
    }
    if (overflow || mag > max_pos) {
      flags |= flag::kInvalid;
      return max_pos;
    }
    if (inexact) {
      flags |= flag::kInexact;
    }
    return is_64bit ? mag : static_cast<uint64_t>(static_cast<uint32_t>(mag));
  }

  const uint64_t abs_min = is_64bit ? (uint64_t{1} << 63) : (uint64_t{1} << 31);
  if (sign) {
    if (overflow || mag > abs_min) {
      flags |= flag::kInvalid;
      return min_neg;
    }
    if (inexact) {
      flags |= flag::kInexact;
    }
    const uint64_t res = uint64_t{0} - mag;
    return is_64bit ? res : static_cast<uint64_t>(static_cast<uint32_t>(res));
  }

  if (overflow || mag > max_pos) {
    flags |= flag::kInvalid;
    return x86_indef ? min_neg : max_pos;
  }
  if (inexact) {
    flags |= flag::kInexact;
  }
  return is_64bit ? mag : static_cast<uint64_t>(static_cast<uint32_t>(mag));
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Single-Precision (`f32`) Operations
// -----------------------------------------------------------------------------

uint32_t F32Add(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpAddSub<uint32_t>(a, b, /*b_neg=*/false, policy, flags);
}

uint32_t F32Sub(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpAddSub<uint32_t>(a, b, /*b_neg=*/true, policy, flags);
}

uint32_t F32Mul(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpMul<uint32_t>(a, b, /*mulx=*/false, policy, flags);
}

uint32_t F32Mulx(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpMul<uint32_t>(a, b, /*mulx=*/true, policy, flags);
}

uint32_t F32Div(uint32_t a, uint32_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpDiv<uint32_t>(a, b, policy, flags);
}

uint32_t F32Sqrt(uint32_t a, const Policy& policy, uint32_t& flags) noexcept {
  return FpSqrt<uint32_t>(a, policy, flags);
}

uint32_t F32Fma(uint32_t a, uint32_t b, uint32_t c, const Policy& policy,
                uint32_t& flags) noexcept {
  return FpFma<uint32_t>(a, b, c, policy, flags);
}

uint32_t F32RoundToInt(uint32_t a, RoundMode rm, bool exact, const Policy& policy,
                       uint32_t& flags) noexcept {
  return FpRoundToInt<uint32_t>(a, rm, exact, policy, flags);
}

// -----------------------------------------------------------------------------
// Public Double-Precision (`f64`) Operations
// -----------------------------------------------------------------------------

uint64_t F64Add(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpAddSub<uint64_t>(a, b, /*b_neg=*/false, policy, flags);
}

uint64_t F64Sub(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpAddSub<uint64_t>(a, b, /*b_neg=*/true, policy, flags);
}

uint64_t F64Mul(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpMul<uint64_t>(a, b, /*mulx=*/false, policy, flags);
}

uint64_t F64Mulx(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpMul<uint64_t>(a, b, /*mulx=*/true, policy, flags);
}

uint64_t F64Div(uint64_t a, uint64_t b, const Policy& policy, uint32_t& flags) noexcept {
  return FpDiv<uint64_t>(a, b, policy, flags);
}

uint64_t F64Sqrt(uint64_t a, const Policy& policy, uint32_t& flags) noexcept {
  return FpSqrt<uint64_t>(a, policy, flags);
}

uint64_t F64Fma(uint64_t a, uint64_t b, uint64_t c, const Policy& policy,
                uint32_t& flags) noexcept {
  return FpFma<uint64_t>(a, b, c, policy, flags);
}

uint64_t F64RoundToInt(uint64_t a, RoundMode rm, bool exact, const Policy& policy,
                       uint32_t& flags) noexcept {
  return FpRoundToInt<uint64_t>(a, rm, exact, policy, flags);
}

// -----------------------------------------------------------------------------
// Public Precision Conversions (`f16` / `f32` / `f64`)
// -----------------------------------------------------------------------------

uint64_t F32ToF64(uint32_t a, const Policy& policy, uint32_t& flags) noexcept {
  if (IsNan(a)) {
    if (IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    if (policy.default_nan) {
      return CanonicalNan<uint64_t>(policy);
    }
    const uint64_t sign =
        (a & FormatTraits<uint32_t>::kSignBit) != 0U ? FormatTraits<uint64_t>::kSignBit : 0ULL;
    const uint64_t payload = static_cast<uint64_t>(a & FormatTraits<uint32_t>::kFracMask) << 29;
    return sign | FormatTraits<uint64_t>::kExpMask | FormatTraits<uint64_t>::kQuietBit | payload;
  }

  a = FlushInputIfFz(a, policy, flags);
  const bool sign = (a & FormatTraits<uint32_t>::kSignBit) != 0U;
  if (IsZero(a)) {
    return PackFp<uint64_t>(sign, 0, 0ULL);
  }
  if (IsInf(a)) {
    return PackFp<uint64_t>(sign, FormatTraits<uint64_t>::kExpMax, 0ULL);
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  return PackFp<uint64_t>(sign, exp + FormatTraits<uint64_t>::kExpBias, sig << 29);
}

uint32_t F64ToF32(uint64_t a, const Policy& policy, uint32_t& flags) noexcept {
  if (IsNan(a)) {
    if (IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    if (policy.default_nan) {
      return CanonicalNan<uint32_t>(policy);
    }
    const uint32_t sign =
        (a & FormatTraits<uint64_t>::kSignBit) != 0ULL ? FormatTraits<uint32_t>::kSignBit : 0U;
    const uint32_t payload = static_cast<uint32_t>((a & FormatTraits<uint64_t>::kFracMask) >> 29);
    return sign | FormatTraits<uint32_t>::kExpMask | FormatTraits<uint32_t>::kQuietBit | payload;
  }

  a = FlushInputIfFz(a, policy, flags);
  const bool sign = (a & FormatTraits<uint64_t>::kSignBit) != 0ULL;
  if (IsZero(a)) {
    return PackFp<uint32_t>(sign, 0, 0ULL);
  }
  if (IsInf(a)) {
    return PackFp<uint32_t>(sign, FormatTraits<uint32_t>::kExpMax, 0ULL);
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  return RoundPackFp<uint32_t>(sign, exp, Shr64Jam(sig, 26U), policy.round_mode, policy, flags);
}

uint32_t F16ToF32(uint16_t a, const Policy& policy, uint32_t& flags) noexcept {
  const uint32_t sign = (a & 0x8000U) != 0U ? FormatTraits<uint32_t>::kSignBit : 0U;
  const uint32_t exp = (a >> 10) & 0x1FU;
  const uint32_t frac = a & 0x3FFU;

  if (exp == 0x1FU) {
    if (frac == 0U) {
      return sign | FormatTraits<uint32_t>::kPosInf;
    }
    if ((frac & 0x200U) == 0U) {
      flags |= flag::kInvalid;
    }
    return policy.default_nan ? FormatTraits<uint32_t>::kDefaultNan
                              : (sign | FormatTraits<uint32_t>::kExpMask |
                                 FormatTraits<uint32_t>::kQuietBit | (frac << 13));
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

uint16_t F32ToF16(uint32_t a, const Policy& policy, uint32_t& flags) noexcept {
  const bool sign = (a & FormatTraits<uint32_t>::kSignBit) != 0U;
  const uint16_t sign_bit = sign ? 0x8000U : 0U;

  if (IsNan(a)) {
    if (IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    return policy.default_nan ? 0x7E00U
                              : static_cast<uint16_t>(sign_bit | 0x7E00U | ((a >> 13) & 0x3FFU));
  }

  a = FlushInputIfFz(a, policy, flags);
  if (IsZero(a)) {
    return sign_bit;
  }
  if (IsInf(a)) {
    return static_cast<uint16_t>(sign_bit | 0x7C00U);
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  // Shift 24-bit `sig` right by 10 bits with sticky jamming -> MSB at bit 13.
  return RoundPackF16(sign, exp, Shr64Jam(sig, 10U), policy, flags);
}

uint64_t F16ToF64(uint16_t a, const Policy& policy, uint32_t& flags) noexcept {
  return F32ToF64(F16ToF32(a, policy, flags), policy, flags);
}

uint16_t F64ToF16(uint64_t a, const Policy& policy, uint32_t& flags) noexcept {
  const bool sign = (a & FormatTraits<uint64_t>::kSignBit) != 0ULL;
  const uint16_t sign_bit = sign ? 0x8000U : 0U;

  if (IsNan(a)) {
    if (IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    return policy.default_nan ? 0x7E00U
                              : static_cast<uint16_t>(sign_bit | 0x7E00U | ((a >> 42) & 0x3FFU));
  }

  a = FlushInputIfFz(a, policy, flags);
  if (IsZero(a)) {
    return sign_bit;
  }
  if (IsInf(a)) {
    return static_cast<uint16_t>(sign_bit | 0x7C00U);
  }

  bool s = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackFiniteNonZero(a, s, exp, sig);
  // Direct single-rounding f64 -> f16: 52 - 13 = 39 -> MSB at bit 13.
  return RoundPackF16(sign, exp, Shr64Jam(sig, 39U), policy, flags);
}

// -----------------------------------------------------------------------------
// Public Integer & Fixed-Point Conversions
// -----------------------------------------------------------------------------

uint32_t IntToF32(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits, const Policy& policy,
                  uint32_t& flags) noexcept {
  return IntToFp<uint32_t>(val, is_signed, is_64bit, fbits, policy, flags);
}

uint64_t IntToF64(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits, const Policy& policy,
                  uint32_t& flags) noexcept {
  return IntToFp<uint64_t>(val, is_signed, is_64bit, fbits, policy, flags);
}

uint64_t F32ToInt(uint32_t a, bool is_signed, bool is_64bit, uint8_t fbits, RoundMode rm,
                  const Policy& policy, uint32_t& flags) noexcept {
  return FpToInt<uint32_t>(a, is_signed, is_64bit, fbits, rm, policy, flags);
}

uint64_t F64ToInt(uint64_t a, bool is_signed, bool is_64bit, uint8_t fbits, RoundMode rm,
                  const Policy& policy, uint32_t& flags) noexcept {
  return FpToInt<uint64_t>(a, is_signed, is_64bit, fbits, rm, policy, flags);
}

}  // namespace prism::softfp
