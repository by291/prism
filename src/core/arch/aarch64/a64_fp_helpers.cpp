// =============================================================================
// core/arch/aarch64/a64_fp_helpers.cpp — Deterministic ARMv8 FP & CRC32 Core
// =============================================================================
//
// Thin ARMv8-A architectural adapter over the shared Layer 0 pure-C++20
// `prism::softfp` engine (`core/cpu/softfp.hpp`):
//   - Maps `A64FpState` (`FPCR.{RMode,DN,FZ}`) into `softfp::Policy` with
//     ARMv8 before-rounding tininess and `RETURN_ZERO` NaN-to-int saturation.
//   - Translates arch-neutral `softfp::flag::*` outputs into cumulative ARMv8
//     `FPSR` status bits (`IOC`, `DZC`, `OFC`, `UFC`, `IXC`, `IDC`).
//   - Implements ARMv8-specific min/max (`FMIN`/`FMAX`/`FMINNM`/`FMAXNM`),
//     `NZCV` comparisons (`FCMP`/`FCMPE`), reciprocal estimates/steps
//     (`FRECPE`/`FRSQRTE`/`FRECPS`/`FRSQRTS`), and `FEAT_CRC32`.
// =============================================================================

#include "core/arch/aarch64/a64_fp_helpers.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/cpu/softfp.hpp"

namespace prism {
namespace {

// Host hardware FPU traits for zero-frame AArch64 hardfloat fast paths when
// `FPCR.RMode == RN (0)`, `FPCR.FZ == 0`, and `FPSR.IXC == 1` (sticky-set).
template <typename FloatT>
struct A64HardFloatTraits;

template <>
struct A64HardFloatTraits<float> {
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
#else
    return std::sqrt(v);
#endif
  }

  static inline float HostFma(float a, float b, float c) noexcept {
#if defined(__aarch64__)
    float res;
    __asm__("fmadd %s0, %s1, %s2, %s3" : "=w"(res) : "w"(a), "w"(b), "w"(c));
    return res;
#else
    return std::fma(a, b, c);
#endif
  }
};

template <>
struct A64HardFloatTraits<double> {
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
#else
    return std::sqrt(v);
#endif
  }

  static inline double HostFma(double a, double b, double c) noexcept {
#if defined(__aarch64__)
    double res;
    __asm__("fmadd %d0, %d1, %d2, %d3" : "=w"(res) : "w"(a), "w"(b), "w"(c));
    return res;
#else
    return std::fma(a, b, c);
#endif
  }
};

constexpr bool CanUseA64HardFloat(const A64FpState& st) noexcept {
  return st.RoundMode() == A64FpRoundMode::TIE_EVEN && !st.FlushToZero() &&
         (st.fpsr & a64::kFpsrIxc) != 0U;
}

template <typename T>
constexpr bool IsFiniteBits(typename A64HardFloatTraits<T>::Bits bits) noexcept {
  return (bits & A64HardFloatTraits<T>::kExpMask) != A64HardFloatTraits<T>::kExpMask;
}

template <typename T>
constexpr bool IsNormalBits(typename A64HardFloatTraits<T>::Bits bits) noexcept {
  const auto exp = bits & A64HardFloatTraits<T>::kExpMask;
  return exp != 0U && exp != A64HardFloatTraits<T>::kExpMask;
}

// Excludes `±min_normal` itself so ARMv8 before-rounding underflows rounding
// up to `±min_normal` always fall back to `prism::softfp` and raise `UFC`.
template <typename T>
constexpr bool IsStrictlyAboveMinNormal(typename A64HardFloatTraits<T>::Bits bits) noexcept {
  const auto abs_bits = bits & A64HardFloatTraits<T>::kAbsMask;
  return abs_bits > A64HardFloatTraits<T>::kMinNormal && abs_bits < A64HardFloatTraits<T>::kExpMask;
}

constexpr softfp::RoundMode ToSoftFpRm(A64FpRoundMode rm) noexcept {
  switch (rm) {
    case A64FpRoundMode::TIE_EVEN:
      return softfp::RoundMode::TIE_EVEN;
    case A64FpRoundMode::POS_INF:
      return softfp::RoundMode::POS_INF;
    case A64FpRoundMode::NEG_INF:
      return softfp::RoundMode::NEG_INF;
    case A64FpRoundMode::ZERO:
      return softfp::RoundMode::ZERO;
    case A64FpRoundMode::TIE_AWAY:
      return softfp::RoundMode::TIE_AWAY;
  }
  return softfp::RoundMode::TIE_EVEN;
}

constexpr softfp::Policy MakeA64Policy(const A64FpState& st) noexcept {
  return softfp::Policy{
      .round_mode = ToSoftFpRm(st.RoundMode()),
      .tininess = softfp::TininessMode::BEFORE_ROUNDING,
      .nan_to_int = softfp::NanToIntPolicy::RETURN_ZERO,
      .default_nan = st.DefaultNan(),
      .flush_to_zero = st.FlushToZero(),
      .flush_inputs_to_zero = st.FlushToZero(),
      .flag_flushed_input_denormal = true,
  };
}

inline void CommitA64Flags(uint32_t sf_flags, A64FpState& st) noexcept {
  if (sf_flags == 0U) {
    return;
  }
  if ((sf_flags & softfp::flag::kInvalid) != 0U) {
    st.fpsr |= a64::kFpsrIoc;
  }
  if ((sf_flags & softfp::flag::kDivideByZero) != 0U) {
    st.fpsr |= a64::kFpsrDzc;
  }
  if ((sf_flags & softfp::flag::kOverflow) != 0U) {
    st.fpsr |= a64::kFpsrOfc;
  }
  if ((sf_flags & softfp::flag::kUnderflow) != 0U) {
    st.fpsr |= a64::kFpsrUfc;
  }
  if ((sf_flags & softfp::flag::kInexact) != 0U) {
    st.fpsr |= a64::kFpsrIxc;
  }
  if ((sf_flags & softfp::flag::kInputDenormal) != 0U) {
    st.fpsr |= a64::kFpsrIdc;
  }
}

template <typename Bits>
Bits A64MinMax(Bits a, Bits b, bool is_max, bool is_nm, A64FpState& st) noexcept {
  const softfp::Policy policy = MakeA64Policy(st);
  uint32_t sf_flags = 0U;

  if (softfp::IsNan(a) || softfp::IsNan(b)) {
    Bits res = 0;
    if (is_nm && !softfp::IsSnan(a) && !softfp::IsSnan(b)) {
      if (softfp::IsNan(a) && !softfp::IsNan(b)) {
        res = softfp::FlushInputIfFz(b, policy, sf_flags);
      } else if (!softfp::IsNan(a) && softfp::IsNan(b)) {
        res = softfp::FlushInputIfFz(a, policy, sf_flags);
      } else {
        res = softfp::ProcessNan2(a, b, policy, sf_flags);
      }
    } else {
      res = softfp::ProcessNan2(a, b, policy, sf_flags);
    }
    CommitA64Flags(sf_flags, st);
    return res;
  }

  a = softfp::FlushInputIfFz(a, policy, sf_flags);
  b = softfp::FlushInputIfFz(b, policy, sf_flags);
  CommitA64Flags(sf_flags, st);

  const bool a_lt_b = softfp::LessWithSignedZero(a, b);
  return is_max ? (a_lt_b ? b : a) : (a_lt_b ? a : b);
}

template <typename Bits>
uint64_t A64CompareNzcv(Bits a, Bits b, bool signaling, A64FpState& st) noexcept {
  if (softfp::IsNan(a) || softfp::IsNan(b)) {
    if (signaling || softfp::IsSnan(a) || softfp::IsSnan(b)) {
      st.fpsr |= a64::kFpsrIoc;
    }
    // ARMv8 unordered compare: N=0, Z=0, C=1, V=1 -> `0x3000'0000`.
    return a64::kPstateC | a64::kPstateV;
  }

  const softfp::Policy policy = MakeA64Policy(st);
  uint32_t sf_flags = 0U;
  a = softfp::FlushInputIfFz(a, policy, sf_flags);
  b = softfp::FlushInputIfFz(b, policy, sf_flags);
  CommitA64Flags(sf_flags, st);

  if ((softfp::IsZero(a) && softfp::IsZero(b)) || a == b) {
    return a64::kPstateZ | a64::kPstateC;                                   // EQ: 0110
  }
  return softfp::LessWithSignedZero(a, b) ? a64::kPstateN : a64::kPstateC;  // LT: 1000, GT: 0010
}

}  // namespace

// -----------------------------------------------------------------------------
// Public `f32` operations
// -----------------------------------------------------------------------------

uint32_t A64F32Add(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsFiniteBits<float>(a) && IsFiniteBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + std::bit_cast<float>(b));
    if (IsFiniteBits<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Add(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Sub(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsFiniteBits<float>(a) && IsFiniteBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) - std::bit_cast<float>(b));
    if (IsFiniteBits<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Sub(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Mul(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Mul(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Mulx(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Mulx(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Div(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b)) {
    const uint32_t res = std::bit_cast<uint32_t>(std::bit_cast<float>(a) / std::bit_cast<float>(b));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Div(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Sqrt(uint32_t a, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && (a & A64HardFloatTraits<float>::kSignBit) == 0U &&
      IsNormalBits<float>(a)) {
    return std::bit_cast<uint32_t>(A64HardFloatTraits<float>::HostSqrt(std::bit_cast<float>(a)));
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Sqrt(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Fma(uint32_t a, uint32_t b, uint32_t c, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<float>(a) && IsNormalBits<float>(b) &&
      IsFiniteBits<float>(c)) {
    const uint32_t res = std::bit_cast<uint32_t>(A64HardFloatTraits<float>::HostFma(
        std::bit_cast<float>(a), std::bit_cast<float>(b), std::bit_cast<float>(c)));
    if (IsStrictlyAboveMinNormal<float>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32Fma(a, b, c, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F32Min(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return A64MinMax<uint32_t>(a, b, /*is_max=*/false, /*is_nm=*/false, st);
}

uint32_t A64F32Max(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return A64MinMax<uint32_t>(a, b, /*is_max=*/true, /*is_nm=*/false, st);
}

uint32_t A64F32MinNm(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return A64MinMax<uint32_t>(a, b, /*is_max=*/false, /*is_nm=*/true, st);
}

uint32_t A64F32MaxNm(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  return A64MinMax<uint32_t>(a, b, /*is_max=*/true, /*is_nm=*/true, st);
}

uint32_t A64F32RoundToInt(uint32_t a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint32_t res = softfp::F32RoundToInt(a, ToSoftFpRm(rm), exact, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F32CompareNzcv(uint32_t a, uint32_t b, bool signaling, A64FpState& st) noexcept {
  return A64CompareNzcv<uint32_t>(a, b, signaling, st);
}

uint32_t A64F32Recpe(uint32_t a, A64FpState& st) noexcept {
  if (softfp::IsNan(a)) {
    uint32_t flags = 0U;
    const uint32_t res = softfp::ProcessNan1(a, MakeA64Policy(st), flags);
    CommitA64Flags(flags, st);
    return res;
  }
  return A64F32Div(0x3F80'0000U, a, st);
}

uint32_t A64F32Rsqrte(uint32_t a, A64FpState& st) noexcept {
  if (softfp::IsNan(a)) {
    uint32_t flags = 0U;
    const uint32_t res = softfp::ProcessNan1(a, MakeA64Policy(st), flags);
    CommitA64Flags(flags, st);
    return res;
  }
  const uint32_t sq = A64F32Sqrt(a, st);
  if (softfp::IsNan(sq)) {
    return sq;
  }
  return A64F32Div(0x3F80'0000U, sq, st);
}

uint32_t A64F32Recps(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if ((softfp::IsInf(a) && softfp::IsZero(b)) || (softfp::IsZero(a) && softfp::IsInf(b))) {
    return 0x4000'0000U;  // 2.0f
  }
  return A64F32Fma(a ^ 0x8000'0000U, b, 0x4000'0000U, st);
}

uint32_t A64F32Rsqrts(uint32_t a, uint32_t b, A64FpState& st) noexcept {
  if ((softfp::IsInf(a) && softfp::IsZero(b)) || (softfp::IsZero(a) && softfp::IsInf(b))) {
    return 0x3FC0'0000U;                                                  // 1.5f
  }
  const uint32_t sub = A64F32Fma(a ^ 0x8000'0000U, b, 0x4040'0000U, st);  // 3.0f - a*b
  return A64F32Mul(sub, 0x3F00'0000U, st);                                // * 0.5f
}

// -----------------------------------------------------------------------------
// Public `f64` operations
// -----------------------------------------------------------------------------

uint64_t A64F64Add(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsFiniteBits<double>(a) && IsFiniteBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) + std::bit_cast<double>(b));
    if (IsFiniteBits<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Add(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Sub(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsFiniteBits<double>(a) && IsFiniteBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) - std::bit_cast<double>(b));
    if (IsFiniteBits<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Sub(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Mul(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) * std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Mul(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Mulx(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) * std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Mulx(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Div(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b)) {
    const uint64_t res =
        std::bit_cast<uint64_t>(std::bit_cast<double>(a) / std::bit_cast<double>(b));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Div(a, b, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Sqrt(uint64_t a, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && (a & A64HardFloatTraits<double>::kSignBit) == 0U &&
      IsNormalBits<double>(a)) {
    return std::bit_cast<uint64_t>(A64HardFloatTraits<double>::HostSqrt(std::bit_cast<double>(a)));
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Sqrt(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Fma(uint64_t a, uint64_t b, uint64_t c, A64FpState& st) noexcept {
  if (CanUseA64HardFloat(st) && IsNormalBits<double>(a) && IsNormalBits<double>(b) &&
      IsFiniteBits<double>(c)) {
    const uint64_t res = std::bit_cast<uint64_t>(A64HardFloatTraits<double>::HostFma(
        std::bit_cast<double>(a), std::bit_cast<double>(b), std::bit_cast<double>(c)));
    if (IsStrictlyAboveMinNormal<double>(res)) {
      return res;
    }
  }
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64Fma(a, b, c, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64Min(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return A64MinMax<uint64_t>(a, b, /*is_max=*/false, /*is_nm=*/false, st);
}

uint64_t A64F64Max(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return A64MinMax<uint64_t>(a, b, /*is_max=*/true, /*is_nm=*/false, st);
}

uint64_t A64F64MinNm(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return A64MinMax<uint64_t>(a, b, /*is_max=*/false, /*is_nm=*/true, st);
}

uint64_t A64F64MaxNm(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  return A64MinMax<uint64_t>(a, b, /*is_max=*/true, /*is_nm=*/true, st);
}

uint64_t A64F64RoundToInt(uint64_t a, A64FpRoundMode rm, bool exact, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res = softfp::F64RoundToInt(a, ToSoftFpRm(rm), exact, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64CompareNzcv(uint64_t a, uint64_t b, bool signaling, A64FpState& st) noexcept {
  return A64CompareNzcv<uint64_t>(a, b, signaling, st);
}

uint64_t A64F64Recpe(uint64_t a, A64FpState& st) noexcept {
  if (softfp::IsNan(a)) {
    uint32_t flags = 0U;
    const uint64_t res = softfp::ProcessNan1(a, MakeA64Policy(st), flags);
    CommitA64Flags(flags, st);
    return res;
  }
  return A64F64Div(0x3FF0'0000'0000'0000ULL, a, st);
}

uint64_t A64F64Rsqrte(uint64_t a, A64FpState& st) noexcept {
  if (softfp::IsNan(a)) {
    uint32_t flags = 0U;
    const uint64_t res = softfp::ProcessNan1(a, MakeA64Policy(st), flags);
    CommitA64Flags(flags, st);
    return res;
  }
  const uint64_t sq = A64F64Sqrt(a, st);
  if (softfp::IsNan(sq)) {
    return sq;
  }
  return A64F64Div(0x3FF0'0000'0000'0000ULL, sq, st);
}

uint64_t A64F64Recps(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if ((softfp::IsInf(a) && softfp::IsZero(b)) || (softfp::IsZero(a) && softfp::IsInf(b))) {
    return 0x4000'0000'0000'0000ULL;  // 2.0
  }
  return A64F64Fma(a ^ 0x8000'0000'0000'0000ULL, b, 0x4000'0000'0000'0000ULL, st);
}

uint64_t A64F64Rsqrts(uint64_t a, uint64_t b, A64FpState& st) noexcept {
  if ((softfp::IsInf(a) && softfp::IsZero(b)) || (softfp::IsZero(a) && softfp::IsInf(b))) {
    return 0x3FF8'0000'0000'0000ULL;  // 1.5
  }
  const uint64_t sub = A64F64Fma(a ^ 0x8000'0000'0000'0000ULL, b, 0x4008'0000'0000'0000ULL, st);
  return A64F64Mul(sub, 0x3FE0'0000'0000'0000ULL, st);
}

// -----------------------------------------------------------------------------
// Precision & Integer Conversions
// -----------------------------------------------------------------------------

uint64_t A64F32ToF64(uint32_t a, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res = softfp::F32ToF64(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F64ToF32(uint64_t a, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint32_t res = softfp::F64ToF32(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64F16ToF32(uint16_t a, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint32_t res = softfp::F16ToF32(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint16_t A64F32ToF16(uint32_t a, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint16_t res = softfp::F32ToF16(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F16ToF64(uint16_t a, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res = softfp::F16ToF64(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint16_t A64F64ToF16(uint64_t a, A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint16_t res = softfp::F64ToF16(a, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint32_t A64IntToF32(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits,
                     A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint32_t res = softfp::IntToF32(val, is_signed, is_64bit, fbits, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64IntToF64(uint64_t val, bool is_signed, bool is_64bit, uint8_t fbits,
                     A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res = softfp::IntToF64(val, is_signed, is_64bit, fbits, MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F32ToInt(uint32_t a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                     A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F32ToInt(a, is_signed, is_64bit, fbits, ToSoftFpRm(rm), MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
}

uint64_t A64F64ToInt(uint64_t a, bool is_signed, bool is_64bit, uint8_t fbits, A64FpRoundMode rm,
                     A64FpState& st) noexcept {
  uint32_t flags = 0U;
  const uint64_t res =
      softfp::F64ToInt(a, is_signed, is_64bit, fbits, ToSoftFpRm(rm), MakeA64Policy(st), flags);
  CommitA64Flags(flags, st);
  return res;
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
