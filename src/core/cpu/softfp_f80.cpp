// =============================================================================
// core/cpu/softfp_f80.cpp — Pure-C++20 80-Bit x87 Extended Precision Engine
// =============================================================================
//
// Implements deterministic 80-bit Intel x87 floating-point arithmetic,
// rounding-precision control (`PC_24` / `PC_53` / `PC_64`), exact restoring
// division, digit-by-digit 65-bit square root, partial remainder reductions
// (`FPREM` / `FPREM1`), `FSCALE`, `FXTRACT`, binary/integer/packed-BCD
// conversions, and little-endian 10-byte serialization with zero `__int128`,
// zero `<cfenv>`, and zero global/TLS state.
// =============================================================================

#include "core/cpu/softfp_f80.hpp"

#include <bit>
#include <cstdint>
#include <utility>

#include "core/cpu/softfp.hpp"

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

constexpr bool Eq128(U128 a, U128 b) noexcept {
  return a.hi == b.hi && a.lo == b.lo;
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

// Right-shifts a 128-bit value by `s` bits, jamming any dropped non-zero bits
// into bit 0 of `lo` as an IEEE sticky bit.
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

// Exact 64x64 -> 128-bit unsigned multiply using four 32x32 partial products.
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
// Packing, Unpacking, NaN Propagation & Precision-Aware Rounding
// -----------------------------------------------------------------------------

constexpr Float80 PackF80(bool sign, int32_t biased_exp, uint64_t mant) noexcept {
  const uint16_t sign_bits = sign ? kF80SignBit : 0U;
  return Float80{mant, static_cast<uint16_t>(sign_bits | static_cast<uint16_t>(biased_exp))};
}

// Evaluates IEEE 754-2008 rounding increment given LSB, half-way bit, and sticky.
constexpr bool ShouldIncF80(bool sign, bool lsb, bool round_high, bool sticky,
                            RoundMode rm) noexcept {
  const bool nonzero = round_high || sticky;
  switch (rm) {
    case RoundMode::TIE_EVEN:
      return round_high && (sticky || lsb);
    case RoundMode::POS_INF:
      return !sign && nonzero;
    case RoundMode::NEG_INF:
      return sign && nonzero;
    case RoundMode::ZERO:
      return false;
    case RoundMode::TIE_AWAY:
      return round_high;
  }
  return false;
}

constexpr Float80 ProcessF80Nan1(Float80 a, uint32_t& flags) noexcept {
  if (F80IsSnan(a)) {
    flags |= flag::kInvalid;
  }
  return Float80{a.mant | kF80QuietBit, a.sign_exp};
}

// Intel SDM Vol. 1 Table 4-7: when both x87 operands are NaNs (any QNaN/SNaN
// mix), propagate the NaN with the larger significand payload (`mant[61:0]`,
// ignoring the quiet bit) and quieten it, while raising `kInvalid` if either
// operand is sNaN.
constexpr Float80 ProcessF80Nan2(Float80 a, Float80 b, uint32_t& flags) noexcept {
  const bool a_nan = F80IsNan(a);
  const bool b_nan = F80IsNan(b);
  if ((a_nan && F80IsSnan(a)) || (b_nan && F80IsSnan(b))) {
    flags |= flag::kInvalid;
  }
  if (a_nan && b_nan) {
    const uint64_t sig_a = a.mant & ~(kF80IntBit | kF80QuietBit);
    const uint64_t sig_b = b.mant & ~(kF80IntBit | kF80QuietBit);
    const Float80 chosen = (sig_a >= sig_b) ? a : b;
    return Float80{chosen.mant | kF80QuietBit, chosen.sign_exp};
  }
  const Float80 chosen = a_nan ? a : b;
  return Float80{chosen.mant | kF80QuietBit, chosen.sign_exp};
}

constexpr void NoteF80Denormal(Float80 x, uint32_t& flags) noexcept {
  if (F80IsSubnormal(x) || F80IsPseudoDenormal(x)) {
    flags |= flag::kInputDenormal;
  }
}

// Unpacks a valid finite non-zero `Float80` (normal, subnormal, or
// pseudo-denormal) into `(sign, unbiased_exp, sig)` with MSB at bit 63.
inline void UnpackF80FiniteNonZero(Float80 x, bool& sign, int32_t& exp, uint64_t& sig,
                                   uint32_t& flags) noexcept {
  sign = F80Sign(x);
  const int32_t biased = F80Exp(x);
  if (biased == 0) {
    flags |= flag::kInputDenormal;
    if ((x.mant & kF80IntBit) != 0ULL) {
      // Pseudo-denormal: Intel x87 interprets biased exponent as 1.
      sig = x.mant;
      exp = 1 - kF80ExpBias;
    } else {
      const unsigned shift = static_cast<unsigned>(std::countl_zero(x.mant));
      sig = x.mant << shift;
      exp = (1 - kF80ExpBias) - static_cast<int32_t>(shift);
    }
  } else {
    sig = x.mant;
    exp = biased - kF80ExpBias;
  }
}

constexpr unsigned LowBitsForPrecision(F80Precision pc) noexcept {
  switch (pc) {
    case F80Precision::PC_24:
      return 40U;
    case F80Precision::PC_53:
      return 11U;
    case F80Precision::PC_64:
    default:
      return 0U;
  }
}

// Rounds and packs `(sig, extra)` representing `(sig + extra * 2^-64) * 2^(exp - 63)`
// into an 80-bit `Float80` under `rm`, `FCW.PC`, and x87 after-rounding tininess.
Float80 RoundPackF80(bool sign, int32_t exp, uint64_t sig, uint64_t extra, RoundMode rm,
                     F80Precision pc, uint32_t& flags) noexcept {
  if (sig == 0ULL && extra == 0ULL) {
    return PackF80(sign, 0, 0ULL);
  }

  // Normalize `(sig, extra)` so bit 63 of `sig` is 1.
  if (sig == 0ULL) {
    sig = extra;
    extra = 0ULL;
    exp -= 64;
  }
  const unsigned lz = static_cast<unsigned>(std::countl_zero(sig));
  if (lz > 0U) {
    sig = (sig << lz) | (extra >> (64U - lz));
    extra <<= lz;
    exp -= static_cast<int32_t>(lz);
  }

  const unsigned low_bits = LowBitsForPrecision(pc);
  const uint64_t low_mask = (low_bits == 0U) ? 0ULL : ((uint64_t{1} << low_bits) - 1ULL);
  const uint64_t top_mask = ~low_mask;
  const uint64_t lsb_val = uint64_t{1} << low_bits;

  auto eval_round = [&](uint64_t s, uint64_t ex, bool& round_high, bool& sticky) noexcept {
    if (low_bits == 0U) {
      round_high = (ex & kF80IntBit) != 0ULL;
      sticky = (ex & ~kF80IntBit) != 0ULL;
    } else {
      const uint64_t half_bit = uint64_t{1} << (low_bits - 1U);
      const uint64_t below_half_mask = half_bit - 1ULL;
      round_high = (s & half_bit) != 0ULL;
      sticky = ((s & below_half_mask) | ex) != 0ULL;
    }
  };

  int32_t biased_exp = exp + kF80ExpBias;
  bool tiny = false;

  if (biased_exp <= 0) {
    if (biased_exp < 0) {
      tiny = true;
    } else {
      // `biased_exp == 0` under x87 after-rounding tininess: check whether
      // rounding at full target precision with unbounded exponent range carries
      // out to `min_normal`.
      bool ub_round_high = false;
      bool ub_sticky = false;
      eval_round(sig, extra, ub_round_high, ub_sticky);
      const bool ub_lsb = (sig & lsb_val) != 0ULL;
      const bool ub_inc = ShouldIncF80(sign, ub_lsb, ub_round_high, ub_sticky, rm);
      tiny = !(((sig & top_mask) == top_mask) && ub_inc);
    }

    const U128 shifted = Shr128Jam(U128{sig, extra}, static_cast<unsigned>(1 - biased_exp));
    sig = shifted.hi;
    extra = shifted.lo;
    biased_exp = 0;
  }

  bool round_high = false;
  bool sticky = false;
  eval_round(sig, extra, round_high, sticky);
  const bool inexact = round_high || sticky;

  sig &= top_mask;
  const bool lsb = (sig & lsb_val) != 0ULL;
  if (ShouldIncF80(sign, lsb, round_high, sticky, rm)) {
    const uint64_t next_sig = sig + lsb_val;
    if (next_sig < sig) {
      sig = kF80IntBit;
      ++biased_exp;
    } else {
      sig = next_sig;
      if (biased_exp == 0 && (sig & kF80IntBit) != 0ULL) {
        biased_exp = 1;
      }
    }
  }

  if (biased_exp >= kF80ExpMax) {
    flags |= flag::kOverflow | flag::kInexact;
    const bool round_to_max = (rm == RoundMode::ZERO) || (rm == RoundMode::POS_INF && sign) ||
                              (rm == RoundMode::NEG_INF && !sign);
    return round_to_max ? PackF80(sign, kF80ExpMax - 1, top_mask)
                        : PackF80(sign, kF80ExpMax, kF80IntBit);
  }

  if (inexact) {
    flags |= flag::kInexact;
    if (tiny) {
      flags |= flag::kUnderflow;
    }
  }

  return PackF80(sign, biased_exp, sig);
}

// Rounds and packs an unpacked normalized 64-bit significand (`ma[63] == 1`)
// into IEEE binary32 (`uint32_t`) or binary64 (`uint64_t`) with x87
// after-rounding tininess and Intel negative QNaN Indefinite semantics.
template <typename Bits>
Bits RoundPackBinaryFp(bool sign, int32_t exp, uint64_t ma, RoundMode rm,
                       uint32_t& flags) noexcept {
  using T = FormatTraits<Bits>;
  constexpr unsigned kRsh = 63U - T::kFracBits;

  // Shift 64-bit `ma` down so MSB sits at `kFracBits + 3` (3 rounding bits at [2:0]).
  uint64_t sig = Shr64Jam(ma, kRsh - 3U);
  int32_t biased_exp = exp + T::kExpBias;
  bool tiny = false;

  if (biased_exp <= 0) {
    if (biased_exp < 0) {
      tiny = true;
    } else {
      const uint64_t ub_mant = sig >> 3;
      const uint64_t ub_rb = sig & 7ULL;
      const bool ub_inc = ShouldIncF80(sign, (ub_mant & 1ULL) != 0ULL, (ub_rb & 4ULL) != 0ULL,
                                       (ub_rb & 3ULL) != 0ULL, rm);
      tiny = (ub_mant + (ub_inc ? 1ULL : 0ULL)) < (uint64_t{2} << T::kFracBits);
    }
    sig = Shr64Jam(sig, static_cast<unsigned>(1 - biased_exp));
    biased_exp = 0;
  }

  const uint64_t round_bits = sig & 7ULL;
  uint64_t mant = sig >> 3;
  if (ShouldIncF80(sign, (mant & 1ULL) != 0ULL, (round_bits & 4ULL) != 0ULL,
                   (round_bits & 3ULL) != 0ULL, rm)) {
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

  if (biased_exp >= T::kExpMax) {
    flags |= flag::kOverflow | flag::kInexact;
    const bool round_to_max = (rm == RoundMode::ZERO) || (rm == RoundMode::POS_INF && sign) ||
                              (rm == RoundMode::NEG_INF && !sign);
    const Bits sign_bit = sign ? T::kSignBit : Bits{0};
    if (round_to_max) {
      return sign_bit | (static_cast<Bits>(T::kExpMax - 1) << T::kFracBits) | T::kFracMask;
    }
    return sign_bit | T::kPosInf;
  }

  if (round_bits != 0ULL) {
    flags |= flag::kInexact;
    if (tiny) {
      flags |= flag::kUnderflow;
    }
  }

  const Bits sign_bit = sign ? T::kSignBit : Bits{0};
  return sign_bit | (static_cast<Bits>(biased_exp) << T::kFracBits) |
         (static_cast<Bits>(mant) & T::kFracMask);
}

// Unified signed 16/32/64-bit integer conversion with x87 integer indefinite
// (`INT_MIN`) returned on NaN, ±Inf, unsupported encodings, and overflow.
int64_t F80ToSignedInt(Float80 a, unsigned width, RoundMode rm, uint32_t& flags) noexcept {
  const uint64_t abs_min = uint64_t{1} << (width - 1U);
  const uint64_t max_pos = abs_min - 1ULL;
  const int64_t indef = static_cast<int64_t>(uint64_t{0} - abs_min);

  if (F80IsUnsupported(a) || F80IsNan(a) || F80IsInf(a)) {
    flags |= flag::kInvalid;
    return indef;
  }
  if (F80IsZero(a)) {
    return 0;
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t ma = 0ULL;
  UnpackF80FiniteNonZero(a, sign, exp, ma, flags);

  if (exp >= static_cast<int32_t>(width)) {
    flags |= flag::kInvalid;
    return indef;
  }

  uint64_t mag = 0ULL;
  bool inexact = false;

  if (exp < 0) {
    const bool round_high = (exp == -1);
    const bool sticky = (exp <= -2) || ((ma & ~kF80IntBit) != 0ULL);
    inexact = true;
    mag = ShouldIncF80(sign, /*lsb=*/false, round_high, sticky, rm) ? 1ULL : 0ULL;
  } else {
    const unsigned frac_bits = static_cast<unsigned>(63 - exp);
    if (frac_bits == 0U) {
      mag = ma;
    } else {
      const uint64_t half_bit = uint64_t{1} << (frac_bits - 1U);
      const uint64_t below_half_mask = half_bit - 1ULL;
      const bool round_high = (ma & half_bit) != 0ULL;
      const bool sticky = (ma & below_half_mask) != 0ULL;
      inexact = round_high || sticky;
      mag = ma >> frac_bits;
      if (ShouldIncF80(sign, (mag & 1ULL) != 0ULL, round_high, sticky, rm)) {
        ++mag;
      }
    }
  }

  if (sign) {
    if (mag > abs_min) {
      flags |= flag::kInvalid;
      return indef;
    }
    if (inexact) {
      flags |= flag::kInexact;
    }
    return static_cast<int64_t>(uint64_t{0} - mag);
  }

  if (mag > max_pos) {
    flags |= flag::kInvalid;
    return indef;
  }
  if (inexact) {
    flags |= flag::kInexact;
  }
  return static_cast<int64_t>(mag);
}

void WriteBcdIndefinite(uint8_t out[10]) noexcept {
  for (int i = 0; i < 7; ++i) {
    out[i] = 0x00U;
  }
  out[7] = 0xC0U;
  out[8] = 0xFFU;
  out[9] = 0xFFU;
}

Float80 F80AddSubImpl(Float80 a, Float80 b, bool b_neg, RoundMode rm, F80Precision pc,
                      uint32_t& flags) noexcept {
  if (F80IsUnsupported(a) || F80IsUnsupported(b)) {
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsNan(a) || F80IsNan(b)) {
    return ProcessF80Nan2(a, b, flags);
  }

  const bool sa = F80Sign(a);
  const bool sb = F80Sign(b) ^ b_neg;

  if (F80IsInf(a) || F80IsInf(b)) {
    if (F80IsInf(a) && F80IsInf(b) && sa != sb) {
      flags |= flag::kInvalid;
      return kF80Indefinite;
    }
    if (!F80IsInf(a)) {
      NoteF80Denormal(a, flags);
    }
    if (!F80IsInf(b)) {
      NoteF80Denormal(b, flags);
    }
    return PackF80(F80IsInf(a) ? sa : sb, kF80ExpMax, kF80IntBit);
  }

  if (F80IsZero(a) && F80IsZero(b)) {
    const bool sign = (sa == sb) ? sa : (rm == RoundMode::NEG_INF);
    return PackF80(sign, 0, 0ULL);
  }
  if (F80IsZero(a)) {
    bool s2 = false;
    int32_t e2 = 0;
    uint64_t m2 = 0ULL;
    UnpackF80FiniteNonZero(b, s2, e2, m2, flags);
    return RoundPackF80(sb, e2, m2, 0ULL, rm, pc, flags);
  }
  if (F80IsZero(b)) {
    bool s1 = false;
    int32_t e1 = 0;
    uint64_t m1 = 0ULL;
    UnpackF80FiniteNonZero(a, s1, e1, m1, flags);
    return RoundPackF80(sa, e1, m1, 0ULL, rm, pc, flags);
  }

  bool s1 = false;
  bool s2 = false;
  int32_t e1 = 0;
  int32_t e2 = 0;
  uint64_t m1 = 0ULL;
  uint64_t m2 = 0ULL;
  UnpackF80FiniteNonZero(a, s1, e1, m1, flags);
  UnpackF80FiniteNonZero(b, s2, e2, m2, flags);
  s2 = sb;

  if (e1 < e2 || (e1 == e2 && m1 < m2)) {
    std::swap(s1, s2);
    std::swap(e1, e2);
    std::swap(m1, m2);
  }

  const unsigned shift = static_cast<unsigned>(e1 - e2);
  const U128 aligned2 = Shr128Jam(U128{m2, 0ULL}, shift);

  if (s1 == s2) {
    U128 sum = Add128(U128{m1, 0ULL}, aligned2);
    if (sum.hi < m1 || (sum.hi == m1 && sum.lo < aligned2.lo)) {
      const uint64_t dropped = sum.lo & 1ULL;
      sum = U128{kF80IntBit | (sum.hi >> 1), (sum.hi << 63) | (sum.lo >> 1) | dropped};
      ++e1;
    }
    return RoundPackF80(s1, e1, sum.hi, sum.lo, rm, pc, flags);
  }

  const U128 diff = Sub128(U128{m1, 0ULL}, aligned2);
  if (diff.hi == 0ULL && diff.lo == 0ULL) {
    return PackF80(rm == RoundMode::NEG_INF, 0, 0ULL);
  }
  return RoundPackF80(s1, e1, diff.hi, diff.lo, rm, pc, flags);
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Core 80-Bit Arithmetic, Comparison & Reduction Operations
// -----------------------------------------------------------------------------

Float80 F80Add(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept {
  return F80AddSubImpl(a, b, /*b_neg=*/false, rm, pc, flags);
}

Float80 F80Sub(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept {
  return F80AddSubImpl(a, b, /*b_neg=*/true, rm, pc, flags);
}

Float80 F80Mul(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a) || F80IsUnsupported(b)) {
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsNan(a) || F80IsNan(b)) {
    return ProcessF80Nan2(a, b, flags);
  }

  const bool sign = F80Sign(a) ^ F80Sign(b);
  if (F80IsInf(a) || F80IsInf(b)) {
    if (F80IsZero(a) || F80IsZero(b)) {
      flags |= flag::kInvalid;
      return kF80Indefinite;
    }
    NoteF80Denormal(a, flags);
    NoteF80Denormal(b, flags);
    return PackF80(sign, kF80ExpMax, kF80IntBit);
  }
  if (F80IsZero(a) || F80IsZero(b)) {
    NoteF80Denormal(a, flags);
    NoteF80Denormal(b, flags);
    return PackF80(sign, 0, 0ULL);
  }

  bool s1 = false;
  bool s2 = false;
  int32_t e1 = 0;
  int32_t e2 = 0;
  uint64_t m1 = 0ULL;
  uint64_t m2 = 0ULL;
  UnpackF80FiniteNonZero(a, s1, e1, m1, flags);
  UnpackF80FiniteNonZero(b, s2, e2, m2, flags);

  // `m1 * m2` yields a 128-bit product representing `prod * 2^(e1 + e2 - 126)`,
  // matching `RoundPackF80`'s `(hi, lo) * 2^(exp - 127)` at `exp = e1 + e2 + 1`.
  const U128 prod = Mul64To128(m1, m2);
  return RoundPackF80(sign, e1 + e2 + 1, prod.hi, prod.lo, rm, pc, flags);
}

Float80 F80Div(Float80 a, Float80 b, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a) || F80IsUnsupported(b)) {
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsNan(a) || F80IsNan(b)) {
    return ProcessF80Nan2(a, b, flags);
  }

  const bool sign = F80Sign(a) ^ F80Sign(b);
  if (F80IsInf(a)) {
    if (F80IsInf(b)) {
      flags |= flag::kInvalid;
      return kF80Indefinite;
    }
    NoteF80Denormal(b, flags);
    return PackF80(sign, kF80ExpMax, kF80IntBit);
  }
  if (F80IsZero(b)) {
    if (F80IsZero(a)) {
      flags |= flag::kInvalid;
      return kF80Indefinite;
    }
    NoteF80Denormal(a, flags);
    flags |= flag::kDivideByZero;
    return PackF80(sign, kF80ExpMax, kF80IntBit);
  }
  if (F80IsInf(b) || F80IsZero(a)) {
    NoteF80Denormal(a, flags);
    NoteF80Denormal(b, flags);
    return PackF80(sign, 0, 0ULL);
  }

  bool s1 = false;
  bool s2 = false;
  int32_t e1 = 0;
  int32_t e2 = 0;
  uint64_t m1 = 0ULL;
  uint64_t m2 = 0ULL;
  UnpackF80FiniteNonZero(a, s1, e1, m1, flags);
  UnpackF80FiniteNonZero(b, s2, e2, m2, flags);

  int32_t exp = e1 - e2;
  U128 rem{0ULL, m1};
  if (m1 < m2) {
    rem = Shl128(rem, 1U);
    --exp;
  }

  // Exact 65-bit restoring binary division (`m2 <= rem < 2 * m2`).
  uint64_t q = kF80IntBit;
  rem = Sub128(rem, U128{0ULL, m2});
  for (int i = 62; i >= 0; --i) {
    rem = Shl128(rem, 1U);
    if (rem.hi != 0ULL || rem.lo >= m2) {
      rem = Sub128(rem, U128{0ULL, m2});
      q |= uint64_t{1} << i;
    }
  }

  rem = Shl128(rem, 1U);
  uint64_t extra = 0ULL;
  if (rem.hi != 0ULL || rem.lo >= m2) {
    rem = Sub128(rem, U128{0ULL, m2});
    extra |= kF80IntBit;
  }
  if (rem.hi != 0ULL || rem.lo != 0ULL) {
    extra |= 1ULL;
  }

  return RoundPackF80(sign, exp, q, extra, rm, pc, flags);
}

Float80 F80Sqrt(Float80 a, RoundMode rm, F80Precision pc, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a)) {
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsNan(a)) {
    return ProcessF80Nan1(a, flags);
  }
  if (F80IsZero(a)) {
    return a;  // `sqrt(-0.0) == -0.0`.
  }
  if (F80Sign(a)) {
    NoteF80Denormal(a, flags);
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsInf(a)) {
    return a;
  }

  bool s = false;
  int32_t ea = 0;
  uint64_t ma = 0ULL;
  UnpackF80FiniteNonZero(a, s, ea, ma, flags);

  // Adjust exponent to even so `sqrt(m * 2^ea) = sqrt(rad_base) * 2^(ea/2)`.
  U128 rad_base{0ULL, ma};
  if ((ea & 1) != 0) {
    rad_base = Shl128(rad_base, 1U);
    --ea;
  }
  const int32_t exp = ea / 2;

  // Portable digit-by-digit binary square root producing exact 65-bit `root =
  // floor(sqrt(rad_base * 2^65))` and exact remainder `rem` (`root^2 <= rad`).
  U128 rem{0ULL, 0ULL};
  U128 root{0ULL, 0ULL};
  for (int i = 0; i < 65; ++i) {
    const int bit_pos = 129 - (2 * i);
    uint64_t next2 = 0ULL;
    for (int b = 1; b >= 0; --b) {
      const int p = bit_pos - (1 - b);
      uint64_t bit = 0ULL;
      if (p >= 65) {
        const unsigned src_bit = static_cast<unsigned>(p - 65);
        bit = (src_bit == 64U) ? rad_base.hi : ((rad_base.lo >> src_bit) & 1ULL);
      }
      next2 = (next2 << 1) | bit;
    }

    rem = Shl128(rem, 2U);
    rem.lo |= next2;
    const U128 trial = U128{(root.hi << 2) | (root.lo >> 62), (root.lo << 2) | 1ULL};
    root = Shl128(root, 1U);
    if (Ge128(rem, trial)) {
      rem = Sub128(rem, trial);
      root.lo |= 1ULL;
    }
  }

  const uint64_t sig = (root.hi << 63) | (root.lo >> 1);
  const uint64_t extra =
      ((root.lo & 1ULL) << 63) | ((rem.hi != 0ULL || rem.lo != 0ULL) ? 1ULL : 0ULL);
  return RoundPackF80(/*sign=*/false, exp, sig, extra, rm, pc, flags);
}

F80CmpResult F80Compare(Float80 a, Float80 b, bool signaling, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a) || F80IsUnsupported(b)) {
    flags |= flag::kInvalid;
    return F80CmpResult::UNORDERED;
  }
  if (F80IsNan(a) || F80IsNan(b)) {
    if (signaling || F80IsSnan(a) || F80IsSnan(b)) {
      flags |= flag::kInvalid;
    }
    return F80CmpResult::UNORDERED;
  }

  if (F80IsZero(a) && F80IsZero(b)) {
    return F80CmpResult::EQ;
  }

  const bool sa = F80Sign(a);
  const bool sb = F80Sign(b);
  if (F80IsInf(a) || F80IsInf(b)) {
    if (!F80IsInf(a)) {
      NoteF80Denormal(a, flags);
    }
    if (!F80IsInf(b)) {
      NoteF80Denormal(b, flags);
    }
    if (F80IsInf(a) && F80IsInf(b) && sa == sb) {
      return F80CmpResult::EQ;
    }
    if (F80IsInf(a)) {
      return sa ? F80CmpResult::LT : F80CmpResult::GT;
    }
    return sb ? F80CmpResult::GT : F80CmpResult::LT;
  }

  if (F80IsZero(a)) {
    NoteF80Denormal(b, flags);
    return sb ? F80CmpResult::GT : F80CmpResult::LT;
  }
  if (F80IsZero(b)) {
    NoteF80Denormal(a, flags);
    return sa ? F80CmpResult::LT : F80CmpResult::GT;
  }

  bool s1 = false;
  bool s2 = false;
  int32_t e1 = 0;
  int32_t e2 = 0;
  uint64_t m1 = 0ULL;
  uint64_t m2 = 0ULL;
  UnpackF80FiniteNonZero(a, s1, e1, m1, flags);
  UnpackF80FiniteNonZero(b, s2, e2, m2, flags);

  if (s1 != s2) {
    return s1 ? F80CmpResult::LT : F80CmpResult::GT;
  }
  if (e1 == e2 && m1 == m2) {
    return F80CmpResult::EQ;
  }
  const bool mag_lt = (e1 < e2) || (e1 == e2 && m1 < m2);
  return (s1 ? !mag_lt : mag_lt) ? F80CmpResult::LT : F80CmpResult::GT;
}

Float80 F80RoundToInt(Float80 a, RoundMode rm, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a)) {
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsNan(a)) {
    return ProcessF80Nan1(a, flags);
  }
  if (F80IsZero(a) || F80IsInf(a)) {
    return a;
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  UnpackF80FiniteNonZero(a, sign, exp, sig, flags);

  if (exp >= 63) {
    return a;
  }

  if (exp < 0) {
    flags |= flag::kInexact;
    const bool round_high = (exp == -1);
    const bool sticky = (exp <= -2) || ((sig & ~kF80IntBit) != 0ULL);
    const bool inc = ShouldIncF80(sign, /*lsb=*/false, round_high, sticky, rm);
    return inc ? PackF80(sign, kF80ExpBias, kF80IntBit) : PackF80(sign, 0, 0ULL);
  }

  const unsigned frac_bits = static_cast<unsigned>(63 - exp);
  const uint64_t frac_mask = (uint64_t{1} << frac_bits) - 1ULL;
  const uint64_t lsb_val = uint64_t{1} << frac_bits;
  const uint64_t half_bit = uint64_t{1} << (frac_bits - 1U);
  const uint64_t below_half_mask = half_bit - 1ULL;

  const bool lsb = (sig & lsb_val) != 0ULL;
  const bool round_high = (sig & half_bit) != 0ULL;
  const bool sticky = (sig & below_half_mask) != 0ULL;
  sig &= ~frac_mask;

  if (round_high || sticky) {
    flags |= flag::kInexact;
    if (ShouldIncF80(sign, lsb, round_high, sticky, rm)) {
      const uint64_t next_sig = sig + lsb_val;
      if (next_sig < sig) {
        sig = kF80IntBit;
        ++exp;
      } else {
        sig = next_sig;
      }
    }
  }

  return PackF80(sign, exp + kF80ExpBias, sig);
}

F80RemResult F80Rem(Float80 a, Float80 b, bool ieee_nearest, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a) || F80IsUnsupported(b)) {
    flags |= flag::kInvalid;
    return F80RemResult{kF80Indefinite, 0U, false};
  }
  if (F80IsNan(a) || F80IsNan(b)) {
    return F80RemResult{ProcessF80Nan2(a, b, flags), 0U, false};
  }
  if (F80IsInf(a) || F80IsZero(b)) {
    flags |= flag::kInvalid;
    return F80RemResult{kF80Indefinite, 0U, false};
  }
  if (F80IsZero(a)) {
    NoteF80Denormal(b, flags);
    return F80RemResult{a, 0U, false};
  }
  if (F80IsInf(b)) {
    bool sa = false;
    int32_t ea = 0;
    uint64_t ma = 0ULL;
    uint32_t dummy_flags = 0U;
    UnpackF80FiniteNonZero(a, sa, ea, ma, flags);
    return F80RemResult{
        RoundPackF80(sa, ea, ma, 0ULL, RoundMode::ZERO, F80Precision::PC_64, dummy_flags), 0U,
        false};
  }

  bool sa = false;
  bool sb = false;
  int32_t ea = 0;
  int32_t eb = 0;
  uint64_t ma = 0ULL;
  uint64_t mb = 0ULL;
  UnpackF80FiniteNonZero(a, sa, ea, ma, flags);
  UnpackF80FiniteNonZero(b, sb, eb, mb, flags);

  const int32_t exp_diff = ea - eb;
  uint32_t dummy_flags = 0U;

  // Partial step when `exp_diff >= 64`: reduce exponent difference by 63 steps,
  // computing `(ma * 2^63) mod mb` scaled to `ea - 63`.
  if (exp_diff >= 64) {
    U128 r{0ULL, ma};
    if (r.lo >= mb) {
      r = Sub128(r, U128{0ULL, mb});
    }
    for (int i = 0; i < 63; ++i) {
      r = Shl128(r, 1U);
      if (r.hi != 0ULL || r.lo >= mb) {
        r = Sub128(r, U128{0ULL, mb});
      }
    }
    if (r.lo == 0ULL) {
      return F80RemResult{PackF80(sa, 0, 0ULL), 0U, false};
    }
    return F80RemResult{
        RoundPackF80(sa, ea - 63, r.lo, 0ULL, RoundMode::ZERO, F80Precision::PC_64, dummy_flags),
        0U, true};
  }

  // Case `|a| < |b|`.
  if (exp_diff < 0) {
    if (ieee_nearest && exp_diff == -1 && ma > mb) {
      // `|a| = ma * 2^(eb - 64)` and `|b| = (2 * mb) * 2^(eb - 64)`, so
      // `|b| - |a| = (2 * mb - ma) * 2^(eb - 64)` lies in `(0, mb)`.
      const U128 diff = Sub128(Shl128(U128{0ULL, mb}, 1U), U128{0ULL, ma});
      const Float80 rem = RoundPackF80(!sa, eb - 1, diff.lo, 0ULL, RoundMode::ZERO,
                                       F80Precision::PC_64, dummy_flags);
      // `|a| / |b|` is in `(0.5, 1.0)`, so nearest integer quotient magnitude is 1.
      return F80RemResult{rem, 1U, false};
    }
    const Float80 rem =
        RoundPackF80(sa, ea, ma, 0ULL, RoundMode::ZERO, F80Precision::PC_64, dummy_flags);
    return F80RemResult{rem, 0U, false};
  }

  // Complete reduction for `0 <= exp_diff < 64`.
  U128 r{0ULL, ma};
  uint64_t q = 0ULL;
  for (int i = 0; i <= exp_diff; ++i) {
    if (i > 0) {
      r = Shl128(r, 1U);
    }
    q <<= 1;
    if (r.hi != 0ULL || r.lo >= mb) {
      r = Sub128(r, U128{0ULL, mb});
      q |= 1ULL;
    }
  }

  bool rem_sign = sa;
  if (ieee_nearest) {
    const U128 r_twice = Shl128(r, 1U);
    const U128 mb128{0ULL, mb};
    const bool round_up = (Ge128(r_twice, mb128) && !Eq128(r_twice, mb128)) ||
                          (Eq128(r_twice, mb128) && ((q & 1ULL) != 0ULL));
    if (round_up) {
      ++q;
      r = Sub128(mb128, r);
      rem_sign = !sa;
    }
  }

  if (r.lo == 0ULL) {
    return F80RemResult{PackF80(sa, 0, 0ULL), static_cast<uint8_t>(q & 7U), false};
  }

  const Float80 rem =
      RoundPackF80(rem_sign, eb, r.lo, 0ULL, RoundMode::ZERO, F80Precision::PC_64, dummy_flags);
  return F80RemResult{rem, static_cast<uint8_t>(q & 7U), false};
}

Float80 F80Scale(Float80 a, Float80 b, RoundMode rm, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a) || F80IsUnsupported(b)) {
    flags |= flag::kInvalid;
    return kF80Indefinite;
  }
  if (F80IsNan(a) || F80IsNan(b)) {
    return ProcessF80Nan2(a, b, flags);
  }

  const bool sa = F80Sign(a);
  if (F80IsInf(b)) {
    if (F80Sign(b)) {
      if (F80IsInf(a)) {
        flags |= flag::kInvalid;
        return kF80Indefinite;
      }
      NoteF80Denormal(a, flags);
      return PackF80(sa, 0, 0ULL);
    }
    if (F80IsZero(a)) {
      flags |= flag::kInvalid;
      return kF80Indefinite;
    }
    NoteF80Denormal(a, flags);
    return PackF80(sa, kF80ExpMax, kF80IntBit);
  }
  if (F80IsZero(a) || F80IsInf(a)) {
    NoteF80Denormal(b, flags);
    return a;
  }

  bool s1 = false;
  bool sb = false;
  int32_t ea = 0;
  int32_t eb = 0;
  uint64_t ma = 0ULL;
  uint64_t mb = 0ULL;
  UnpackF80FiniteNonZero(a, s1, ea, ma, flags);
  UnpackF80FiniteNonZero(b, sb, eb, mb, flags);

  int32_t scale = 0;
  if (eb < 0) {
    scale = 0;
  } else if (eb >= 20) {
    // Magnitude >= 2^20 far exceeds the entire 80-bit exponent range.
    scale = sb ? -100000 : 100000;
  } else {
    const int32_t mag = static_cast<int32_t>(mb >> static_cast<unsigned>(63 - eb));
    scale = sb ? -mag : mag;
  }

  return RoundPackF80(sa, ea + scale, ma, 0ULL, rm, F80Precision::PC_64, flags);
}

F80ExtractResult F80Extract(Float80 a, uint32_t& flags) noexcept {
  if (F80IsUnsupported(a)) {
    flags |= flag::kInvalid;
    return F80ExtractResult{kF80Indefinite, kF80Indefinite};
  }
  if (F80IsNan(a)) {
    const Float80 q = ProcessF80Nan1(a, flags);
    return F80ExtractResult{q, q};
  }
  if (F80IsZero(a)) {
    flags |= flag::kDivideByZero;
    return F80ExtractResult{kF80NegInf, a};
  }
  if (F80IsInf(a)) {
    return F80ExtractResult{kF80PosInf, a};
  }

  bool sign = false;
  int32_t ea = 0;
  uint64_t ma = 0ULL;
  UnpackF80FiniteNonZero(a, sign, ea, ma, flags);
  return F80ExtractResult{Int64ToF80(ea), PackF80(sign, kF80ExpBias, ma)};
}

// -----------------------------------------------------------------------------
// Public Conversions & 10-Byte Little-Endian Serialization
// -----------------------------------------------------------------------------

Float80 F32ToF80(uint32_t a, uint32_t& flags) noexcept {
  using T = FormatTraits<uint32_t>;
  const bool sign = (a & T::kSignBit) != 0U;
  if (IsNan(a)) {
    if (IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    const uint64_t payload = static_cast<uint64_t>(a & T::kFracMask) << 40;
    return PackF80(sign, kF80ExpMax, kF80IntBit | kF80QuietBit | payload);
  }
  if (IsInf(a)) {
    return PackF80(sign, kF80ExpMax, kF80IntBit);
  }
  if (IsZero(a)) {
    return PackF80(sign, 0, 0ULL);
  }

  const int32_t biased = static_cast<int32_t>((a & T::kExpMask) >> T::kFracBits);
  const uint32_t frac = a & T::kFracMask;
  if (biased == 0) {
    flags |= flag::kInputDenormal;
    const unsigned msb = 31U - static_cast<unsigned>(std::countl_zero(frac));
    const unsigned shift = T::kFracBits - msb;
    const uint64_t mant = (static_cast<uint64_t>(frac) << shift) << 40;
    const int32_t exp = (1 - T::kExpBias) - static_cast<int32_t>(shift);
    return PackF80(sign, exp + kF80ExpBias, mant);
  }
  const uint64_t mant = kF80IntBit | (static_cast<uint64_t>(frac) << 40);
  return PackF80(sign, (biased - T::kExpBias) + kF80ExpBias, mant);
}

Float80 F64ToF80(uint64_t a, uint32_t& flags) noexcept {
  using T = FormatTraits<uint64_t>;
  const bool sign = (a & T::kSignBit) != 0ULL;
  if (IsNan(a)) {
    if (IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    const uint64_t payload = (a & T::kFracMask) << 11;
    return PackF80(sign, kF80ExpMax, kF80IntBit | kF80QuietBit | payload);
  }
  if (IsInf(a)) {
    return PackF80(sign, kF80ExpMax, kF80IntBit);
  }
  if (IsZero(a)) {
    return PackF80(sign, 0, 0ULL);
  }

  const int32_t biased = static_cast<int32_t>((a & T::kExpMask) >> T::kFracBits);
  const uint64_t frac = a & T::kFracMask;
  if (biased == 0) {
    flags |= flag::kInputDenormal;
    const unsigned msb = 63U - static_cast<unsigned>(std::countl_zero(frac));
    const unsigned shift = T::kFracBits - msb;
    const uint64_t mant = (frac << shift) << 11;
    const int32_t exp = (1 - T::kExpBias) - static_cast<int32_t>(shift);
    return PackF80(sign, exp + kF80ExpBias, mant);
  }
  const uint64_t mant = kF80IntBit | (frac << 11);
  return PackF80(sign, (biased - T::kExpBias) + kF80ExpBias, mant);
}

uint32_t F80ToF32(Float80 a, RoundMode rm, uint32_t& flags) noexcept {
  using T = FormatTraits<uint32_t>;
  if (F80IsUnsupported(a)) {
    flags |= flag::kInvalid;
    return T::kSignBit | T::kDefaultNan;
  }
  const uint32_t sign_bit = F80Sign(a) ? T::kSignBit : 0U;
  if (F80IsNan(a)) {
    if (F80IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    const uint32_t payload = static_cast<uint32_t>((a.mant & ~kF80IntBit) >> 40);
    return sign_bit | T::kExpMask | T::kQuietBit | payload;
  }
  if (F80IsInf(a)) {
    return sign_bit | T::kPosInf;
  }
  if (F80IsZero(a)) {
    return sign_bit;
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t ma = 0ULL;
  UnpackF80FiniteNonZero(a, sign, exp, ma, flags);
  return RoundPackBinaryFp<uint32_t>(sign, exp, ma, rm, flags);
}

uint64_t F80ToF64(Float80 a, RoundMode rm, uint32_t& flags) noexcept {
  using T = FormatTraits<uint64_t>;
  if (F80IsUnsupported(a)) {
    flags |= flag::kInvalid;
    return T::kSignBit | T::kDefaultNan;
  }
  const uint64_t sign_bit = F80Sign(a) ? T::kSignBit : 0ULL;
  if (F80IsNan(a)) {
    if (F80IsSnan(a)) {
      flags |= flag::kInvalid;
    }
    const uint64_t payload = (a.mant & ~kF80IntBit) >> 11;
    return sign_bit | T::kExpMask | T::kQuietBit | payload;
  }
  if (F80IsInf(a)) {
    return sign_bit | T::kPosInf;
  }
  if (F80IsZero(a)) {
    return sign_bit;
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t ma = 0ULL;
  UnpackF80FiniteNonZero(a, sign, exp, ma, flags);
  return RoundPackBinaryFp<uint64_t>(sign, exp, ma, rm, flags);
}

Float80 Int64ToF80(int64_t val) noexcept {
  if (val == 0) {
    return kF80PosZero;
  }
  const bool sign = val < 0;
  const uint64_t mag =
      sign ? (uint64_t{0} - static_cast<uint64_t>(val)) : static_cast<uint64_t>(val);
  const unsigned lz = static_cast<unsigned>(std::countl_zero(mag));
  const uint64_t mant = mag << lz;
  const int32_t exp = 63 - static_cast<int32_t>(lz);
  return PackF80(sign, exp + kF80ExpBias, mant);
}

int16_t F80ToInt16(Float80 a, RoundMode rm, uint32_t& flags) noexcept {
  return static_cast<int16_t>(F80ToSignedInt(a, 16U, rm, flags));
}

int32_t F80ToInt32(Float80 a, RoundMode rm, uint32_t& flags) noexcept {
  return static_cast<int32_t>(F80ToSignedInt(a, 32U, rm, flags));
}

int64_t F80ToInt64(Float80 a, RoundMode rm, uint32_t& flags) noexcept {
  return F80ToSignedInt(a, 64U, rm, flags);
}

Float80 BcdToF80(const uint8_t bytes[10]) noexcept {
  uint64_t mag = 0ULL;
  for (int i = 8; i >= 0; --i) {
    const uint64_t hi = (bytes[i] >> 4) & 0x0FU;
    const uint64_t lo = bytes[i] & 0x0FU;
    mag = (mag * 10ULL) + hi;
    mag = (mag * 10ULL) + lo;
  }
  const bool sign = (bytes[9] & 0x80U) != 0U;
  if (mag == 0ULL) {
    return sign ? kF80NegZero : kF80PosZero;
  }
  const Float80 res = Int64ToF80(static_cast<int64_t>(mag));
  return sign ? F80Negate(res) : res;
}

void F80ToBcd(Float80 a, RoundMode rm, uint8_t out[10], uint32_t& flags) noexcept {
  constexpr uint64_t kMaxBcd = 999'999'999'999'999'999ULL;
  uint32_t conv_flags = 0U;
  const int64_t iv = F80ToInt64(a, rm, conv_flags);
  if ((conv_flags & flag::kInvalid) != 0U) {
    flags |= (conv_flags & flag::kInputDenormal) | flag::kInvalid;
    WriteBcdIndefinite(out);
    return;
  }

  uint64_t mag = (iv < 0) ? (uint64_t{0} - static_cast<uint64_t>(iv)) : static_cast<uint64_t>(iv);
  if (mag > kMaxBcd) {
    flags |= (conv_flags & flag::kInputDenormal) | flag::kInvalid;
    WriteBcdIndefinite(out);
    return;
  }

  flags |= conv_flags;
  for (int i = 0; i < 9; ++i) {
    const uint8_t lo = static_cast<uint8_t>(mag % 10ULL);
    mag /= 10ULL;
    const uint8_t hi = static_cast<uint8_t>(mag % 10ULL);
    mag /= 10ULL;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  out[9] = F80Sign(a) ? 0x80U : 0x00U;
}

Float80 LoadFloat80(const uint8_t bytes[10]) noexcept {
  uint64_t mant = 0ULL;
  for (int i = 0; i < 8; ++i) {
    mant |= static_cast<uint64_t>(bytes[i]) << (8U * static_cast<unsigned>(i));
  }
  const uint16_t sign_exp = static_cast<uint16_t>(static_cast<uint16_t>(bytes[8]) |
                                                  (static_cast<uint16_t>(bytes[9]) << 8U));
  return Float80{mant, sign_exp};
}

void StoreFloat80(Float80 v, uint8_t out[10]) noexcept {
  for (int i = 0; i < 8; ++i) {
    out[i] = static_cast<uint8_t>((v.mant >> (8U * static_cast<unsigned>(i))) & 0xFFULL);
  }
  out[8] = static_cast<uint8_t>(v.sign_exp & 0xFFU);
  out[9] = static_cast<uint8_t>((v.sign_exp >> 8U) & 0xFFU);
}

}  // namespace prism::softfp
