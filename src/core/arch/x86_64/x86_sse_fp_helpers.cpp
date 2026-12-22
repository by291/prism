// =============================================================================
// core/arch/x86_64/x86_sse_fp_helpers.cpp — x86_64 SSE FP & CRC32 Core
// =============================================================================
//
// Implements deterministic x86_64 SSE/SSE2/SSE4.1 floating-point adapters over
// `prism::softfp` (with guarded host HardFloat fast paths mirroring
// `a64_fp_helpers.cpp`) and SSE4.2 Castagnoli `CRC32`.
// =============================================================================

#include "core/arch/x86_64/x86_fp_helpers.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/cpu/softfp.hpp"

namespace prism {
namespace {

// -----------------------------------------------------------------------------
// Shared Rounding-Mode Mapping & Guarded Host HardFloat Traits
// -----------------------------------------------------------------------------

// Intel SDM Vol. 1 Table 4-8 (`MXCSR.RC`, `FCW.RC`, and `ROUND*` imm8[1:0]):
// `0 = TIE_EVEN`, `1 = NEG_INF`, `2 = POS_INF`, `3 = ZERO`.
constexpr softfp::RoundMode X86RcToSoftFpRm(uint32_t rc) noexcept {
  switch (rc & 3U) {
    case 0U:
      return softfp::RoundMode::TIE_EVEN;
    case 1U:
      return softfp::RoundMode::NEG_INF;
    case 2U:
      return softfp::RoundMode::POS_INF;
    case 3U:
      return softfp::RoundMode::ZERO;
    default:
      return softfp::RoundMode::TIE_EVEN;
  }
}

template <typename FloatT>
struct X86HardFloatTraits;

template <>
struct X86HardFloatTraits<float> {
  using Bits = uint32_t;
  static constexpr Bits kSignBit = 0x8000'0000U;
  static constexpr Bits kExpMask = 0x7F80'0000U;
  static constexpr Bits kAbsMask = 0x7FFF'FFFFU;
  static constexpr Bits kMinNormal = 0x0080'0000U;

  static inline float HostSqrt(float v) noexcept {
#if defined(__aarch64__)
    float res;
    __asm__("fsqrt %s0, %s1" : "=w"(res) : "w"(v));
    return res;
#elif defined(__x86_64__)
    float res;
    __asm__("sqrtss %1, %0" : "=x"(res) : "x"(v));
    return res;
#else
    return std::sqrt(v);
#endif
  }
};

template <>
struct X86HardFloatTraits<double> {
  using Bits = uint64_t;
  static constexpr Bits kSignBit = 0x8000'0000'0000'0000ULL;
  static constexpr Bits kExpMask = 0x7FF0'0000'0000'0000ULL;
  static constexpr Bits kAbsMask = 0x7FFF'FFFF'FFFF'FFFFULL;
  static constexpr Bits kMinNormal = 0x0010'0000'0000'0000ULL;

  static inline double HostSqrt(double v) noexcept {
#if defined(__aarch64__)
    double res;
    __asm__("fsqrt %d0, %d1" : "=w"(res) : "w"(v));
    return res;
#elif defined(__x86_64__)
    double res;
    __asm__("sqrtsd %1, %0" : "=x"(res) : "x"(v));
    return res;
#else
    return std::sqrt(v);
#endif
  }
};

// HardFloat is strictly sound when rounding is RN, FTZ/DAZ are off, all 6
// exception masks are set (no `#XM`), and `PE` is already sticky-set.
constexpr bool CanUseX86HardFloat(const X86SseFpState& st) noexcept {
  return st.RcBits() == 0U && !st.Ftz() && !st.Daz() &&
         (st.mxcsr & kX86MxcsrMaskAll) == kX86MxcsrMaskAll && (st.mxcsr & kX86MxcsrPe) != 0U;
}

template <typename T>
constexpr bool IsNormalBits(typename X86HardFloatTraits<T>::Bits bits) noexcept {
  const auto exp = bits & X86HardFloatTraits<T>::kExpMask;
  return exp != 0 && exp != X86HardFloatTraits<T>::kExpMask;
}

template <typename T>
constexpr bool IsStrictlyAboveMinNormal(typename X86HardFloatTraits<T>::Bits bits) noexcept {
  const auto abs_bits = bits & X86HardFloatTraits<T>::kAbsMask;
  return abs_bits > X86HardFloatTraits<T>::kMinNormal && abs_bits < X86HardFloatTraits<T>::kExpMask;
}

constexpr softfp::Policy MakeX86SsePolicy(const X86SseFpState& st, softfp::RoundMode rm) noexcept {
  return softfp::Policy{
      .round_mode = rm,
      .tininess = softfp::TininessMode::AFTER_ROUNDING,
      .nan_to_int = softfp::NanToIntPolicy::RETURN_INDEFINITE_MIN,
      .default_nan = false,
      // Intel SDM Vol. 1 §10.2.3.3: `FTZ` only takes effect when `MXCSR.UM == 1`.
      .flush_to_zero = st.Ftz() && ((st.mxcsr & kX86MxcsrUm) != 0U),
      .flush_inputs_to_zero = st.Daz(),
      .flag_flushed_input_denormal = false,
      .flag_unflushed_input_denormal = !st.Daz(),
      .x86_nan_policy = true,
  };
}

inline void CommitX86SseFlags(uint32_t sf_flags, X86SseFpState& st) noexcept {
  if (sf_flags == 0U) {
    return;
  }
  uint32_t exc = 0U;
  if ((sf_flags & softfp::flag::kInvalid) != 0U) {
    exc |= kX86MxcsrIe;
  }
  if ((sf_flags & softfp::flag::kInputDenormal) != 0U) {
    exc |= kX86MxcsrDe;
  }
  if ((sf_flags & softfp::flag::kDivideByZero) != 0U) {
    exc |= kX86MxcsrZe;
  }
  if ((sf_flags & softfp::flag::kOverflow) != 0U) {
    exc |= kX86MxcsrOe;
  }
  if ((sf_flags & softfp::flag::kUnderflow) != 0U) {
    exc |= kX86MxcsrUe;
  }
  if ((sf_flags & softfp::flag::kInexact) != 0U) {
    exc |= kX86MxcsrPe;
  }
  st.new_exc |= exc;
}

template <typename Bits>
Bits X86MinMax(Bits a, Bits b, bool is_max, X86SseFpState& st) noexcept {
  // Intel SDM `MIN*`/`MAX*`: any NaN (QNaN or SNaN) signals IE and returns
  // operand 2 (`b`) verbatim without quietening.
  if (softfp::IsNan(a) || softfp::IsNan(b)) {
    st.new_exc |= kX86MxcsrIe;
    return b;
  }

  const softfp::Policy policy = MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits()));
  uint32_t sf_flags = 0U;
  a = softfp::FlushInputIfFz(a, policy, sf_flags);
  b = softfp::FlushInputIfFz(b, policy, sf_flags);
  CommitX86SseFlags(sf_flags, st);

  // When both operands are signed zeros, Intel returns operand 2 (`b`) verbatim.
  if (softfp::IsZero(a) && softfp::IsZero(b)) {
    return b;
  }
  const bool a_lt_b = softfp::LessWithSignedZero(a, b);
  return is_max ? (a_lt_b ? b : a) : (a_lt_b ? a : b);
}

template <typename Bits>
Bits X86CmpMask(Bits a, Bits b, uint8_t pred, X86SseFpState& st) noexcept {
  constexpr Bits kAllOnes = ~Bits{0};
  const uint8_t p = static_cast<uint8_t>(pred & 7U);
  // Ordered predicates `LT`(1), `LE`(2), `NLT`(5), `NLE`(6) signal IE on QNaN too.
  const bool signal_on_qnan = (p == 1U || p == 2U || p == 5U || p == 6U);

  if (softfp::IsNan(a) || softfp::IsNan(b)) {
    if (signal_on_qnan || softfp::IsSnan(a) || softfp::IsSnan(b)) {
      st.new_exc |= kX86MxcsrIe;
    }
    const bool unord_res = (p == 3U || p == 4U || p == 5U || p == 6U);
    return unord_res ? kAllOnes : Bits{0};
  }

  const softfp::Policy policy = MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits()));
  uint32_t sf_flags = 0U;
  a = softfp::FlushInputIfFz(a, policy, sf_flags);
  b = softfp::FlushInputIfFz(b, policy, sf_flags);
  CommitX86SseFlags(sf_flags, st);

  const bool eq = (softfp::IsZero(a) && softfp::IsZero(b)) || (a == b);
  const bool lt = !eq && softfp::LessWithSignedZero(a, b);

  bool res = false;
  switch (p) {
    case 0U:  // EQ
      res = eq;
      break;
    case 1U:  // LT
      res = lt;
      break;
    case 2U:  // LE
      res = lt || eq;
      break;
    case 3U:  // UNORD
      res = false;
      break;
    case 4U:  // NEQ
      res = !eq;
      break;
    case 5U:  // NLT
      res = !lt;
      break;
    case 6U:  // NLE
      res = !(lt || eq);
      break;
    case 7U:  // ORD
      res = true;
      break;
    default:
      res = false;
      break;
  }
  return res ? kAllOnes : Bits{0};
}

template <typename Bits>
uint64_t X86ComiRflags(Bits a, Bits b, bool signaling, X86SseFpState& st) noexcept {
  if (softfp::IsNan(a) || softfp::IsNan(b)) {
    if (signaling || softfp::IsSnan(a) || softfp::IsSnan(b)) {
      st.new_exc |= kX86MxcsrIe;
    }
    return kX86RflagsZf | kX86RflagsPf | kX86RflagsCf;
  }

  const softfp::Policy policy = MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits()));
  uint32_t sf_flags = 0U;
  a = softfp::FlushInputIfFz(a, policy, sf_flags);
  b = softfp::FlushInputIfFz(b, policy, sf_flags);
  CommitX86SseFlags(sf_flags, st);

  if ((softfp::IsZero(a) && softfp::IsZero(b)) || (a == b)) {
    return kX86RflagsZf;
  }
  return softfp::LessWithSignedZero(a, b) ? kX86RflagsCf : 0ULL;
}

}  // namespace

// -----------------------------------------------------------------------------
// SSE / SSE2 / SSE4.1 Single-Precision (`f32`) Operations
// -----------------------------------------------------------------------------

uint32_t X86F32Add(uint32_t a, uint32_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res =
      softfp::F32Add(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F32Sub(uint32_t a, uint32_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) - std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res =
      softfp::F32Sub(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F32Mul(uint32_t a, uint32_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res =
      softfp::F32Mul(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F32Div(uint32_t a, uint32_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) / std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res =
      softfp::F32Div(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F32Sqrt(uint32_t a, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && (a & X86HardFloatTraits<float>::kSignBit) == 0U &&
      IsNormalBits<float>(a)) {
    const uint32_t res =
        std::bit_cast<uint32_t>(X86HardFloatTraits<float>::HostSqrt(std::bit_cast<float>(a)));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res =
      softfp::F32Sqrt(a, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F32Min(uint32_t a, uint32_t b, X86SseFpState& st) noexcept {
  return X86MinMax<uint32_t>(a, b, /*is_max=*/false, st);
}

uint32_t X86F32Max(uint32_t a, uint32_t b, X86SseFpState& st) noexcept {
  return X86MinMax<uint32_t>(a, b, /*is_max=*/true, st);
}

uint32_t X86F32Rcp(uint32_t a, X86SseFpState& st) noexcept {
  // Intel SDM `RCPPS`/`RCPSS`: no MXCSR exception flags are ever raised.
  if (softfp::IsNan(a)) {
    return a | softfp::FormatTraits<uint32_t>::kQuietBit;
  }
  const softfp::Policy policy = MakeX86SsePolicy(st, softfp::RoundMode::TIE_EVEN);
  uint32_t dummy = 0U;
  a = softfp::FlushInputIfFz(a, policy, dummy);
  return softfp::F32Div(0x3F80'0000U, a, policy, dummy);
}

uint32_t X86F32Rsqrt(uint32_t a, X86SseFpState& st) noexcept {
  // Intel SDM `RSQRTPS`/`RSQRTSS`: no MXCSR exception flags are ever raised.
  using T = softfp::FormatTraits<uint32_t>;
  if (softfp::IsNan(a)) {
    return a | T::kQuietBit;
  }
  const softfp::Policy policy = MakeX86SsePolicy(st, softfp::RoundMode::TIE_EVEN);
  uint32_t dummy = 0U;
  a = softfp::FlushInputIfFz(a, policy, dummy);
  if (softfp::IsZero(a)) {
    return (a & T::kSignBit) | T::kPosInf;
  }
  if ((a & T::kSignBit) != 0U) {
    return T::kSignBit | T::kDefaultNan;  // Negative QNaN Indefinite.
  }
  if (softfp::IsInf(a)) {
    return 0U;
  }
  const uint32_t sq = softfp::F32Sqrt(a, policy, dummy);
  return softfp::F32Div(0x3F80'0000U, sq, policy, dummy);
}

uint32_t X86F32Round(uint32_t a, uint8_t imm8, X86SseFpState& st) noexcept {
  const bool override_rc = (imm8 & 0x04U) == 0U;
  const bool suppress_pe = (imm8 & 0x08U) != 0U;
  const softfp::RoundMode rm = X86RcToSoftFpRm(override_rc ? (imm8 & 3U) : st.RcBits());
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32RoundToInt(a, rm, !suppress_pe, MakeX86SsePolicy(st, rm), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F32CmpMask(uint32_t a, uint32_t b, uint8_t pred, X86SseFpState& st) noexcept {
  return X86CmpMask<uint32_t>(a, b, pred, st);
}

uint64_t X86F32ComiRflags(uint32_t a, uint32_t b, bool signaling, X86SseFpState& st) noexcept {
  return X86ComiRflags<uint32_t>(a, b, signaling, st);
}

// -----------------------------------------------------------------------------
// SSE2 / SSE4.1 Double-Precision (`f64`) Operations
// -----------------------------------------------------------------------------

uint64_t X86F64Add(uint64_t a, uint64_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) + std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F64Add(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64Sub(uint64_t a, uint64_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) - std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F64Sub(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64Mul(uint64_t a, uint64_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) * std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F64Mul(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64Div(uint64_t a, uint64_t b, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) / std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F64Div(a, b, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64Sqrt(uint64_t a, X86SseFpState& st) noexcept {
  if (CanUseX86HardFloat(st) && (a & X86HardFloatTraits<double>::kSignBit) == 0ULL &&
      IsNormalBits<double>(a)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(X86HardFloatTraits<double>::HostSqrt(std::bit_cast<double>(a)));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F64Sqrt(a, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64Min(uint64_t a, uint64_t b, X86SseFpState& st) noexcept {
  return X86MinMax<uint64_t>(a, b, /*is_max=*/false, st);
}

uint64_t X86F64Max(uint64_t a, uint64_t b, X86SseFpState& st) noexcept {
  return X86MinMax<uint64_t>(a, b, /*is_max=*/true, st);
}

uint64_t X86F64Round(uint64_t a, uint8_t imm8, X86SseFpState& st) noexcept {
  const bool override_rc = (imm8 & 0x04U) == 0U;
  const bool suppress_pe = (imm8 & 0x08U) != 0U;
  const softfp::RoundMode rm = X86RcToSoftFpRm(override_rc ? (imm8 & 3U) : st.RcBits());
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64RoundToInt(a, rm, !suppress_pe, MakeX86SsePolicy(st, rm), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64CmpMask(uint64_t a, uint64_t b, uint8_t pred, X86SseFpState& st) noexcept {
  return X86CmpMask<uint64_t>(a, b, pred, st);
}

uint64_t X86F64ComiRflags(uint64_t a, uint64_t b, bool signaling, X86SseFpState& st) noexcept {
  return X86ComiRflags<uint64_t>(a, b, signaling, st);
}

// -----------------------------------------------------------------------------
// SSE / SSE2 Precision & Signed Integer Conversions
// -----------------------------------------------------------------------------

uint64_t X86F32ToF64(uint32_t a, X86SseFpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F32ToF64(a, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86F64ToF32(uint64_t a, X86SseFpState& st) noexcept {
  uint32_t flags = 0U;
  const uint32_t res =
      softfp::F64ToF32(a, MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint32_t X86IntToF32(uint64_t val, bool is_64bit, X86SseFpState& st) noexcept {
  uint32_t flags = 0U;
  const uint32_t res = softfp::IntToF32(val, /*is_signed=*/true, is_64bit, /*fbits=*/0U,
                                        MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86IntToF64(uint64_t val, bool is_64bit, X86SseFpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res = softfp::IntToF64(val, /*is_signed=*/true, is_64bit, /*fbits=*/0U,
                                        MakeX86SsePolicy(st, X86RcToSoftFpRm(st.RcBits())), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F32ToInt(uint32_t a, bool is_64bit, bool truncate, X86SseFpState& st) noexcept {
  const softfp::RoundMode rm = truncate ? softfp::RoundMode::ZERO : X86RcToSoftFpRm(st.RcBits());
  uint32_t flags = 0U;
  const uint64_t res = softfp::F32ToInt(a, /*is_signed=*/true, is_64bit, /*fbits=*/0U, rm,
                                        MakeX86SsePolicy(st, rm), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

uint64_t X86F64ToInt(uint64_t a, bool is_64bit, bool truncate, X86SseFpState& st) noexcept {
  const softfp::RoundMode rm = truncate ? softfp::RoundMode::ZERO : X86RcToSoftFpRm(st.RcBits());
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64ToInt(a, /*is_signed=*/true, is_64bit, /*fbits=*/0U, rm,
                                        MakeX86SsePolicy(st, rm), flags);
  CommitX86SseFlags(flags, st);
  return res;
}

// -----------------------------------------------------------------------------
// SSE4.2 Castagnoli `CRC32`
// -----------------------------------------------------------------------------

uint32_t X86Crc32(uint32_t acc, uint64_t data, uint8_t bytes) noexcept {
  constexpr uint32_t kCastagnoliPoly = 0x82F6'3B78U;
  const uint8_t count = (bytes > 8U) ? 8U : bytes;
  uint32_t crc = acc;
  for (uint8_t b = 0U; b < count; ++b) {
    crc ^= static_cast<uint32_t>((data >> (b * 8U)) & 0xFFULL);
    for (int bit = 0; bit < 8; ++bit) {
      crc = ((crc & 1U) != 0U) ? ((crc >> 1) ^ kCastagnoliPoly) : (crc >> 1);
    }
  }
  return crc;
}

}  // namespace prism
