// =============================================================================
// core/arch/x86_64/x86_fp_helpers.cpp — x86_64 SSE FP, 80-bit x87 & CRC32 Core
// =============================================================================
//
// Implements deterministic x86_64 SSE/SSE2/SSE4.1 floating-point adapters over
// `prism::softfp` (with guarded host HardFloat fast paths mirroring
// `a64_fp_helpers.cpp`), the complete 80-bit `x87` architectural core over
// `prism::softfp::Float80`, and SSE4.2 Castagnoli `CRC32`.
// =============================================================================

#include "core/arch/x86_64/x86_fp_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/softfp.hpp"
#include "core/cpu/softfp_f80.hpp"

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

// -----------------------------------------------------------------------------
// x87 Control/Status Word Helpers & Exact 80-Bit IEEE Constants
// -----------------------------------------------------------------------------

constexpr softfp::RoundMode FcwRoundMode(uint16_t fcw) noexcept {
  return X86RcToSoftFpRm(static_cast<uint32_t>((fcw & kX86FcwRcMask) >> kX86FcwRcShift));
}

constexpr softfp::F80Precision FcwPrecision(uint16_t fcw) noexcept {
  switch ((fcw & kX86FcwPcMask) >> kX86FcwPcShift) {
    case 0U:
      return softfp::F80Precision::PC_24;
    case 2U:
      return softfp::F80Precision::PC_53;
    case 1U:  // Reserved encoding; treat as 64-bit extended precision.
    case 3U:
    default:
      return softfp::F80Precision::PC_64;
  }
}

constexpr uint16_t SoftFpFlagsToFsw(uint32_t sf_flags) noexcept {
  uint16_t fsw = 0U;
  if ((sf_flags & softfp::flag::kInvalid) != 0U) {
    fsw = static_cast<uint16_t>(fsw | kX86FswIe);
  }
  if ((sf_flags & softfp::flag::kInputDenormal) != 0U) {
    fsw = static_cast<uint16_t>(fsw | kX86FswDe);
  }
  if ((sf_flags & softfp::flag::kDivideByZero) != 0U) {
    fsw = static_cast<uint16_t>(fsw | kX86FswZe);
  }
  if ((sf_flags & softfp::flag::kOverflow) != 0U) {
    fsw = static_cast<uint16_t>(fsw | kX86FswOe);
  }
  if ((sf_flags & softfp::flag::kUnderflow) != 0U) {
    fsw = static_cast<uint16_t>(fsw | kX86FswUe);
  }
  if ((sf_flags & softfp::flag::kInexact) != 0U) {
    fsw = static_cast<uint16_t>(fsw | kX86FswPe);
  }
  return fsw;
}

constexpr X87ExecResult X87StatusResult(const X86FpuState& fpu) noexcept {
  return fpu.HasPendingUnmaskedException() ? X87ExecResult::FAULT_MF : X87ExecResult::OK;
}

constexpr X87ExecResult CommitX87Flags(X86FpuState& fpu, uint32_t sf_flags) noexcept {
  const uint16_t exc = SoftFpFlagsToFsw(sf_flags);
  fpu.fsw = static_cast<uint16_t>(fpu.fsw | exc);
  fpu.SyncEsAndBusy();
  return X87StatusResult(fpu);
}

constexpr bool HasUnmaskedPreExecExc(const X86FpuState& fpu, uint32_t sf_flags) noexcept {
  const uint16_t exc = SoftFpFlagsToFsw(sf_flags);
  constexpr uint16_t kPreMask = kX86FswIe | kX86FswDe | kX86FswZe;
  return ((exc & ~fpu.fcw) & kPreMask) != 0U;
}

constexpr void RaiseX87StackFault(X86FpuState& fpu, bool overflow) noexcept {
  if (overflow) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswIe | kX86FswSf | kX86FswC1);
  } else {
    fpu.fsw = static_cast<uint16_t>((fpu.fsw & ~kX86FswC1) | kX86FswIe | kX86FswSf);
  }
  fpu.SyncEsAndBusy();
}

constexpr void SetX87Cc(X86FpuState& fpu, bool c3, bool c2, bool c0) noexcept {
  constexpr uint16_t kMask = kX86FswC3 | kX86FswC2 | kX86FswC0;
  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kMask);
  if (c3) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC3);
  }
  if (c2) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC2);
  }
  if (c0) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC0);
  }
}

constexpr bool IsX87InvalidMasked(const X86FpuState& fpu) noexcept {
  return (fpu.fcw & kX86FcwIm) != 0U;
}

constexpr softfp::Float80 EvalX87Arith(X87ArithOp op, softfp::Float80 dst, softfp::Float80 src,
                                       softfp::RoundMode rm, softfp::F80Precision pc,
                                       uint32_t& flags) noexcept {
  switch (op) {
    case X87ArithOp::ADD:
      return softfp::F80Add(dst, src, rm, pc, flags);
    case X87ArithOp::SUB:
      return softfp::F80Sub(dst, src, rm, pc, flags);
    case X87ArithOp::SUBR:
      return softfp::F80Sub(src, dst, rm, pc, flags);
    case X87ArithOp::MUL:
      return softfp::F80Mul(dst, src, rm, pc, flags);
    case X87ArithOp::DIV:
      return softfp::F80Div(dst, src, rm, pc, flags);
    case X87ArithOp::DIVR:
      return softfp::F80Div(src, dst, rm, pc, flags);
  }
  return softfp::kF80Indefinite;
}

// Returns an exact positive 80-bit irrational constant rounded per `FCW.RC`.
constexpr softfp::Float80 MakeDirectedConst(uint16_t sign_exp, uint64_t floor_mant,
                                            bool rn_rounds_up, softfp::RoundMode rm) noexcept {
  uint64_t mant = floor_mant;
  if (rm == softfp::RoundMode::POS_INF || (rm == softfp::RoundMode::TIE_EVEN && rn_rounds_up)) {
    mant += 1ULL;
  }
  return softfp::Float80{mant, sign_exp};
}

constexpr softfp::Float80 kF80ConstPi{0xC90F'DAA2'2168'C235ULL, 0x4000U};
constexpr softfp::Float80 kF80ConstPiHalf{0xC90F'DAA2'2168'C235ULL, 0x3FFFU};
constexpr softfp::Float80 kF80ConstPiQuarter{0xC90F'DAA2'2168'C235ULL, 0x3FFEU};
constexpr softfp::Float80 kF80ConstThreePiQuarter{0x96CB'E3F9'990E'91A8ULL, 0x4000U};
constexpr softfp::Float80 kF80ConstLn2{0xB172'17F7'D1CF'79ACULL, 0x3FFEU};
constexpr softfp::Float80 kF80ConstL2E{0xB8AA'3B29'5C17'F0BCULL, 0x3FFFU};

constexpr double kLn2Double = 0.693147180559945309417232121458176568;
constexpr double kLog2EDouble = 1.442695040888963407359924681001892137;

// Unpacks a finite non-zero `Float80` into sign, unbiased exponent, and
// normalized 64-bit significand (`sig[63] == 1`) while flagging denormals.
inline void UnpackF80Norm(softfp::Float80 x, bool& sign, int32_t& exp, uint64_t& sig,
                          uint32_t& flags) noexcept {
  sign = softfp::F80Sign(x);
  const int32_t biased = softfp::F80Exp(x);
  if (biased == 0) {
    flags |= softfp::flag::kInputDenormal;
    if ((x.mant & softfp::kF80IntBit) != 0ULL) {
      exp = 1 - softfp::kF80ExpBias;
      sig = x.mant;
    } else {
      const unsigned lz = static_cast<unsigned>(std::countl_zero(x.mant));
      exp = (1 - softfp::kF80ExpBias) - static_cast<int32_t>(lz);
      sig = x.mant << lz;
    }
  } else {
    exp = biased - softfp::kF80ExpBias;
    sig = x.mant;
  }
}

inline double F80ToDoubleNoFlags(softfp::Float80 x) noexcept {
  uint32_t dummy = 0U;
  return std::bit_cast<double>(softfp::F80ToF64(x, softfp::RoundMode::TIE_EVEN, dummy));
}

inline softfp::Float80 DoubleToF80(double d) noexcept {
  uint32_t dummy = 0U;
  return softfp::F64ToF80(std::bit_cast<uint64_t>(d), dummy);
}

inline uint16_t ReadLe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

inline uint32_t ReadLe32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

inline void WriteLe16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

inline void WriteLe32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
  p[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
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
// 80-Bit `x87` Stack, Arithmetic, Reductions & Compares
// -----------------------------------------------------------------------------

X87ExecResult X87Push(X86FpuState& fpu, softfp::Float80 val) noexcept {
  fpu.Push(val);
  return X87StatusResult(fpu);
}

X87ExecResult X87Pop(X86FpuState& fpu) noexcept {
  fpu.Pop();
  return X87StatusResult(fpu);
}

X87ExecResult X87ArithMem(X86FpuState& fpu, X87ArithOp op, softfp::Float80 mem_val) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::Float80 res = EvalX87Arith(op, fpu.st_phys[top], mem_val, FcwRoundMode(fpu.fcw),
                                           FcwPrecision(fpu.fcw), flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87ArithReg(X86FpuState& fpu, X87ArithOp op, uint8_t dst_st, uint8_t src_st,
                          bool pop) noexcept {
  const uint8_t dst_phys = fpu.PhysIndex(dst_st);
  const uint8_t src_phys = fpu.PhysIndex(src_st);
  if (fpu.IsEmpty(dst_phys) || fpu.IsEmpty(src_phys)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[dst_phys] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(dst_phys);
      if (pop) {
        fpu.Pop();
      }
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::Float80 res = EvalX87Arith(op, fpu.st_phys[dst_phys], fpu.st_phys[src_phys],
                                           FcwRoundMode(fpu.fcw), FcwPrecision(fpu.fcw), flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[dst_phys] = res;
    if (pop) {
      fpu.Pop();
    }
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Sqrt(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::Float80 res =
      softfp::F80Sqrt(fpu.st_phys[top], FcwRoundMode(fpu.fcw), FcwPrecision(fpu.fcw), flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Chs(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC1);
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }
  fpu.st_phys[top] = softfp::F80Negate(fpu.st_phys[top]);
  return X87StatusResult(fpu);
}

X87ExecResult X87Abs(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC1);
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }
  fpu.st_phys[top] = softfp::F80Abs(fpu.st_phys[top]);
  return X87StatusResult(fpu);
}

X87ExecResult X87RndInt(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::Float80 res = softfp::F80RoundToInt(fpu.st_phys[top], FcwRoundMode(fpu.fcw), flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Prem(X86FpuState& fpu, bool ieee_nearest) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t st1 = fpu.PhysIndex(1U);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(st1)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::F80RemResult rem =
      softfp::F80Rem(fpu.st_phys[top], fpu.st_phys[st1], ieee_nearest, flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = rem.rem;
    if (rem.incomplete) {
      fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC2);
    } else {
      constexpr uint16_t kCcMask = kX86FswC3 | kX86FswC2 | kX86FswC1 | kX86FswC0;
      fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kCcMask);
      // Intel SDM `FPREM`/`FPREM1`: Q2 -> C0, Q1 -> C3, Q0 -> C1.
      if ((rem.low_quotient & 4U) != 0U) {
        fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC0);
      }
      if ((rem.low_quotient & 2U) != 0U) {
        fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC3);
      }
      if ((rem.low_quotient & 1U) != 0U) {
        fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC1);
      }
    }
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Scale(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t st1 = fpu.PhysIndex(1U);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(st1)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::Float80 res =
      softfp::F80Scale(fpu.st_phys[top], fpu.st_phys[st1], FcwRoundMode(fpu.fcw), flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Extract(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t new_top = static_cast<uint8_t>((top - 1U) & 7U);
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
      fpu.Push(softfp::kF80Indefinite);
    }
    return X87StatusResult(fpu);
  }
  if (!fpu.IsEmpty(new_top)) {
    RaiseX87StackFault(fpu, /*overflow=*/true);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(new_top);
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::F80ExtractResult ext = softfp::F80Extract(fpu.st_phys[top], flags);
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = ext.exp_val;
    fpu.SetTop(new_top);
    fpu.st_phys[new_top] = ext.sig_val;
    fpu.SetNonEmpty(new_top);
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Compare(X86FpuState& fpu, softfp::Float80 b, bool unordered,
                         uint8_t pop_count) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    SetX87Cc(fpu, /*c3=*/true, /*c2=*/true, /*c0=*/true);
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      for (uint8_t i = 0U; i < pop_count; ++i) {
        fpu.Pop();
      }
    }
    return X87StatusResult(fpu);
  }

  uint32_t flags = 0U;
  const softfp::F80CmpResult cmp = softfp::F80Compare(fpu.st_phys[top], b, !unordered, flags);
  switch (cmp) {
    case softfp::F80CmpResult::GT:
      SetX87Cc(fpu, false, false, false);
      break;
    case softfp::F80CmpResult::LT:
      SetX87Cc(fpu, false, false, true);
      break;
    case softfp::F80CmpResult::EQ:
      SetX87Cc(fpu, true, false, false);
      break;
    case softfp::F80CmpResult::UNORDERED:
      SetX87Cc(fpu, true, true, true);
      break;
  }

  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    for (uint8_t i = 0U; i < pop_count; ++i) {
      fpu.Pop();
    }
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87CompareReg(X86FpuState& fpu, uint8_t st_i, bool unordered,
                            uint8_t pop_count) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t src = fpu.PhysIndex(st_i);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(src)) {
    SetX87Cc(fpu, /*c3=*/true, /*c2=*/true, /*c0=*/true);
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      for (uint8_t i = 0U; i < pop_count; ++i) {
        fpu.Pop();
      }
    }
    return X87StatusResult(fpu);
  }
  return X87Compare(fpu, fpu.st_phys[src], unordered, pop_count);
}

uint64_t X87CompareRflags(X86FpuState& fpu, uint8_t st_i, bool unordered, bool pop,
                          X87ExecResult* result_out) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t src = fpu.PhysIndex(st_i);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(src)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (pop && IsX87InvalidMasked(fpu)) {
      fpu.Pop();
    }
    if (result_out != nullptr) {
      *result_out = X87StatusResult(fpu);
    }
    return kX86RflagsZf | kX86RflagsPf | kX86RflagsCf;
  }

  uint32_t flags = 0U;
  const softfp::F80CmpResult cmp =
      softfp::F80Compare(fpu.st_phys[top], fpu.st_phys[src], !unordered, flags);
  uint64_t rflags = 0ULL;
  switch (cmp) {
    case softfp::F80CmpResult::UNORDERED:
      rflags = kX86RflagsZf | kX86RflagsPf | kX86RflagsCf;
      break;
    case softfp::F80CmpResult::LT:
      rflags = kX86RflagsCf;
      break;
    case softfp::F80CmpResult::EQ:
      rflags = kX86RflagsZf;
      break;
    case softfp::F80CmpResult::GT:
      rflags = 0ULL;
      break;
  }

  if (pop && !HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.Pop();
  }
  const X87ExecResult res = CommitX87Flags(fpu, flags);
  if (result_out != nullptr) {
    *result_out = res;
  }
  return rflags;
}

X87ExecResult X87Fxam(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  const softfp::Float80 v = fpu.st_phys[top];

  // Intel SDM Vol. 2 Table 3-44: `C1` always mirrors the sign bit of `ST(0)`.
  if (softfp::F80Sign(v)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC1);
  } else {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC1);
  }

  if (fpu.IsEmpty(top)) {
    SetX87Cc(fpu, /*c3=*/true, /*c2=*/false, /*c0=*/true);
  } else if (softfp::F80IsUnsupported(v)) {
    SetX87Cc(fpu, /*c3=*/false, /*c2=*/false, /*c0=*/false);
  } else if (softfp::F80IsNan(v)) {
    SetX87Cc(fpu, /*c3=*/false, /*c2=*/false, /*c0=*/true);
  } else if (softfp::F80IsInf(v)) {
    SetX87Cc(fpu, /*c3=*/false, /*c2=*/true, /*c0=*/true);
  } else if (softfp::F80IsZero(v)) {
    SetX87Cc(fpu, /*c3=*/true, /*c2=*/false, /*c0=*/false);
  } else if (softfp::F80IsSubnormal(v) || softfp::F80IsPseudoDenormal(v)) {
    SetX87Cc(fpu, /*c3=*/true, /*c2=*/true, /*c0=*/false);
  } else {
    SetX87Cc(fpu, /*c3=*/false, /*c2=*/true, /*c0=*/false);
  }
  return X87StatusResult(fpu);
}

X87ExecResult X87Cmov(X86FpuState& fpu, uint8_t st_i, bool cond_true) noexcept {
  if (!cond_true) {
    return X87StatusResult(fpu);
  }
  const uint8_t top = fpu.Top();
  const uint8_t src = fpu.PhysIndex(st_i);
  if (fpu.IsEmpty(src)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }
  fpu.st_phys[top] = fpu.st_phys[src];
  fpu.SetNonEmpty(top);
  return X87StatusResult(fpu);
}

// -----------------------------------------------------------------------------
// 80-Bit `x87` Constants & Stack Manipulation
// -----------------------------------------------------------------------------

X87ExecResult X87LoadConst(X86FpuState& fpu, X87Const id) noexcept {
  const softfp::RoundMode rm = FcwRoundMode(fpu.fcw);
  softfp::Float80 val = softfp::kF80PosZero;
  switch (id) {
    case X87Const::ONE:
      val = softfp::kF80PosOne;
      break;
    case X87Const::L2T:
      val = MakeDirectedConst(0x4000U, 0xD49A'784B'CD1B'8AFEULL, /*rn_rounds_up=*/false, rm);
      break;
    case X87Const::L2E:
      val = MakeDirectedConst(0x3FFFU, 0xB8AA'3B29'5C17'F0BBULL, /*rn_rounds_up=*/true, rm);
      break;
    case X87Const::PI:
      val = MakeDirectedConst(0x4000U, 0xC90F'DAA2'2168'C234ULL, /*rn_rounds_up=*/true, rm);
      break;
    case X87Const::LG2:
      val = MakeDirectedConst(0x3FFDU, 0x9A20'9A84'FBCF'F798ULL, /*rn_rounds_up=*/true, rm);
      break;
    case X87Const::LN2:
      val = MakeDirectedConst(0x3FFEU, 0xB172'17F7'D1CF'79ABULL, /*rn_rounds_up=*/true, rm);
      break;
    case X87Const::ZERO:
      val = softfp::kF80PosZero;
      break;
  }
  return X87Push(fpu, val);
}

X87ExecResult X87Fxch(X86FpuState& fpu, uint8_t st_i) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t other = fpu.PhysIndex(st_i);
  const bool top_empty = fpu.IsEmpty(top);
  const bool other_empty = fpu.IsEmpty(other);

  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC1);
  if (top_empty || other_empty) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (!IsX87InvalidMasked(fpu)) {
      return X87StatusResult(fpu);
    }
    const softfp::Float80 a = top_empty ? softfp::kF80Indefinite : fpu.st_phys[top];
    const softfp::Float80 b = other_empty ? softfp::kF80Indefinite : fpu.st_phys[other];
    fpu.st_phys[top] = b;
    fpu.st_phys[other] = a;
    fpu.SetNonEmpty(top);
    fpu.SetNonEmpty(other);
    return X87StatusResult(fpu);
  }

  std::swap(fpu.st_phys[top], fpu.st_phys[other]);
  return X87StatusResult(fpu);
}

X87ExecResult X87Ffree(X86FpuState& fpu, uint8_t st_i, bool pop) noexcept {
  fpu.SetEmpty(fpu.PhysIndex(st_i));
  if (pop) {
    fpu.SetTop(static_cast<uint8_t>((fpu.Top() + 1U) & 7U));
  }
  return X87StatusResult(fpu);
}

X87ExecResult X87Fdecstp(X86FpuState& fpu) noexcept {
  fpu.SetTop(static_cast<uint8_t>((fpu.Top() - 1U) & 7U));
  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC1);
  return X87StatusResult(fpu);
}

X87ExecResult X87Fincstp(X86FpuState& fpu) noexcept {
  fpu.SetTop(static_cast<uint8_t>((fpu.Top() + 1U) & 7U));
  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC1);
  return X87StatusResult(fpu);
}

// -----------------------------------------------------------------------------
// 80-Bit `x87` Control & Environment Save/Restore (`28B` / `108B`)
// -----------------------------------------------------------------------------

X87ExecResult X87Fninit(X86FpuState& fpu) noexcept {
  // Intel SDM Vol. 2 `FINIT`/`FNINIT`: leaves physical data registers intact.
  fpu.fcw = kX86DefaultFcw;
  fpu.fsw = 0U;
  fpu.ftw_abridged = 0U;
  fpu.fop = 0U;
  fpu.fip = 0ULL;
  fpu.fdp = 0ULL;
  fpu.fcs = 0U;
  fpu.fds = 0U;
  return X87ExecResult::OK;
}

X87ExecResult X87Fldcw(X86FpuState& fpu, uint16_t cw) noexcept {
  fpu.fcw = cw;
  fpu.SyncEsAndBusy();
  return X87ExecResult::OK;
}

X87ExecResult X87Fnclex(X86FpuState& fpu) noexcept {
  fpu.fsw =
      static_cast<uint16_t>(fpu.fsw & ~(kX86FswExcMask | kX86FswSf | kX86FswEs | kX86FswBusy));
  return X87ExecResult::OK;
}

void X87SaveEnv28(X86FpuState& fpu, uint8_t out[28]) noexcept {
  // 32-bit protected-mode `FNSTENV` layout (Intel SDM Vol. 1 Fig. 8-10).
  WriteLe16(out + 0, fpu.fcw);
  WriteLe16(out + 2, 0U);
  WriteLe16(out + 4, fpu.fsw);
  WriteLe16(out + 6, 0U);
  WriteLe16(out + 8, fpu.FullTagWord());
  WriteLe16(out + 10, 0U);
  WriteLe32(out + 12, static_cast<uint32_t>(fpu.fip));
  WriteLe16(out + 16, fpu.fcs);
  WriteLe16(out + 18, static_cast<uint16_t>(fpu.fop & 0x07FFU));
  WriteLe32(out + 20, static_cast<uint32_t>(fpu.fdp));
  WriteLe16(out + 24, fpu.fds);
  WriteLe16(out + 26, 0U);
  // Intel SDM Vol. 2A `FSTENV`/`FNSTENV`: mask all FP exceptions after saving.
  fpu.fcw = static_cast<uint16_t>(fpu.fcw | kX86FcwExcMask);
  fpu.SyncEsAndBusy();
}

void X87LoadEnv28(X86FpuState& fpu, const uint8_t in[28]) noexcept {
  fpu.fcw = ReadLe16(in + 0);
  fpu.fsw = ReadLe16(in + 4);
  fpu.SetFullTagWord(ReadLe16(in + 8));
  fpu.fip = static_cast<uint64_t>(ReadLe32(in + 12));
  fpu.fcs = ReadLe16(in + 16);
  fpu.fop = static_cast<uint16_t>(ReadLe16(in + 18) & 0x07FFU);
  fpu.fdp = static_cast<uint64_t>(ReadLe32(in + 20));
  fpu.fds = ReadLe16(in + 24);
  fpu.SyncEsAndBusy();
}

void X87Save108(X86FpuState& fpu, uint8_t out[108]) noexcept {
  X87SaveEnv28(fpu, out);
  for (uint8_t i = 0U; i < 8U; ++i) {
    softfp::StoreFloat80(fpu.ConstSt(i), out + 28 + (i * 10U));
  }
  X87Fninit(fpu);
}

void X87Load108(X86FpuState& fpu, const uint8_t in[108]) noexcept {
  X87LoadEnv28(fpu, in);
  for (uint8_t i = 0U; i < 8U; ++i) {
    fpu.St(i) = softfp::LoadFloat80(in + 28 + (i * 10U));
  }
}

// -----------------------------------------------------------------------------
// 80-Bit `x87` Transcendentals
// -----------------------------------------------------------------------------

X87ExecResult X87Sin(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 a = fpu.st_phys[top];
  if (softfp::F80IsUnsupported(a) || softfp::F80IsInf(a)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
    }
    return CommitX87Flags(fpu, softfp::flag::kInvalid);
  }
  if (softfp::F80IsNan(a)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
    const uint32_t flags = softfp::F80IsSnan(a) ? softfp::flag::kInvalid : 0U;
    if (!HasUnmaskedPreExecExc(fpu, flags)) {
      fpu.st_phys[top] = softfp::Float80{a.mant | softfp::kF80QuietBit, a.sign_exp};
    }
    return CommitX87Flags(fpu, flags);
  }
  if (softfp::F80IsZero(a)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
    return X87StatusResult(fpu);
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  uint32_t flags = 0U;
  UnpackF80Norm(a, sign, exp, sig, flags);
  if (exp >= 63) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC2);
    return X87StatusResult(fpu);
  }

  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
  softfp::Float80 res = a;
  if (exp < -33) {
    // Preserve full 80-bit exponent range (`sin(x) ≈ x` to >64 bits).
    flags |= softfp::flag::kInexact;
  } else {
    res = DoubleToF80(std::sin(F80ToDoubleNoFlags(a)));
    flags |= softfp::flag::kInexact;
  }
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Cos(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 a = fpu.st_phys[top];
  if (softfp::F80IsUnsupported(a) || softfp::F80IsInf(a)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
    }
    return CommitX87Flags(fpu, softfp::flag::kInvalid);
  }
  if (softfp::F80IsNan(a)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
    const uint32_t flags = softfp::F80IsSnan(a) ? softfp::flag::kInvalid : 0U;
    if (!HasUnmaskedPreExecExc(fpu, flags)) {
      fpu.st_phys[top] = softfp::Float80{a.mant | softfp::kF80QuietBit, a.sign_exp};
    }
    return CommitX87Flags(fpu, flags);
  }
  if (softfp::F80IsZero(a)) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
    fpu.st_phys[top] = softfp::kF80PosOne;
    return X87StatusResult(fpu);
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  uint32_t flags = 0U;
  UnpackF80Norm(a, sign, exp, sig, flags);
  if (exp >= 63) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC2);
    return X87StatusResult(fpu);
  }

  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
  const softfp::Float80 res =
      (exp < -33) ? softfp::kF80PosOne : DoubleToF80(std::cos(F80ToDoubleNoFlags(a)));
  flags |= softfp::flag::kInexact;
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87SinCos(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t new_top = static_cast<uint8_t>((top - 1U) & 7U);
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
      fpu.Push(softfp::kF80Indefinite);
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 a = fpu.st_phys[top];
  if (!softfp::F80IsUnsupported(a) && !softfp::F80IsInf(a) && !softfp::F80IsNan(a) &&
      !softfp::F80IsZero(a)) {
    bool sign = false;
    int32_t exp = 0;
    uint64_t sig = 0ULL;
    uint32_t tmp_flags = 0U;
    UnpackF80Norm(a, sign, exp, sig, tmp_flags);
    if (exp >= 63) {
      fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC2);
      return X87StatusResult(fpu);
    }
  }

  if (!fpu.IsEmpty(new_top)) {
    RaiseX87StackFault(fpu, /*overflow=*/true);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(new_top);
    }
    return X87StatusResult(fpu);
  }

  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
  if (softfp::F80IsUnsupported(a) || softfp::F80IsInf(a)) {
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(new_top);
    }
    return CommitX87Flags(fpu, softfp::flag::kInvalid);
  }
  if (softfp::F80IsNan(a)) {
    const uint32_t flags = softfp::F80IsSnan(a) ? softfp::flag::kInvalid : 0U;
    if (!HasUnmaskedPreExecExc(fpu, flags)) {
      const softfp::Float80 q{a.mant | softfp::kF80QuietBit, a.sign_exp};
      fpu.st_phys[top] = q;
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = q;
      fpu.SetNonEmpty(new_top);
    }
    return CommitX87Flags(fpu, flags);
  }
  if (softfp::F80IsZero(a)) {
    fpu.st_phys[top] = a;
    fpu.SetTop(new_top);
    fpu.st_phys[new_top] = softfp::kF80PosOne;
    fpu.SetNonEmpty(new_top);
    return X87StatusResult(fpu);
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  uint32_t flags = 0U;
  UnpackF80Norm(a, sign, exp, sig, flags);
  const double d = F80ToDoubleNoFlags(a);
  const softfp::Float80 s_val = (exp < -33) ? a : DoubleToF80(std::sin(d));
  const softfp::Float80 c_val = (exp < -33) ? softfp::kF80PosOne : DoubleToF80(std::cos(d));
  flags |= softfp::flag::kInexact;
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = s_val;
    fpu.SetTop(new_top);
    fpu.st_phys[new_top] = c_val;
    fpu.SetNonEmpty(new_top);
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Ptan(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  const uint8_t new_top = static_cast<uint8_t>((top - 1U) & 7U);
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
      fpu.Push(softfp::kF80Indefinite);
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 a = fpu.st_phys[top];
  if (!softfp::F80IsUnsupported(a) && !softfp::F80IsInf(a) && !softfp::F80IsNan(a) &&
      !softfp::F80IsZero(a)) {
    bool sign = false;
    int32_t exp = 0;
    uint64_t sig = 0ULL;
    uint32_t tmp_flags = 0U;
    UnpackF80Norm(a, sign, exp, sig, tmp_flags);
    if (exp >= 63) {
      fpu.fsw = static_cast<uint16_t>(fpu.fsw | kX86FswC2);
      return X87StatusResult(fpu);
    }
  }

  if (!fpu.IsEmpty(new_top)) {
    RaiseX87StackFault(fpu, /*overflow=*/true);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(new_top);
    }
    return X87StatusResult(fpu);
  }

  fpu.fsw = static_cast<uint16_t>(fpu.fsw & ~kX86FswC2);
  if (softfp::F80IsUnsupported(a) || softfp::F80IsInf(a)) {
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = softfp::kF80PosOne;
      fpu.SetNonEmpty(new_top);
    }
    return CommitX87Flags(fpu, softfp::flag::kInvalid);
  }
  if (softfp::F80IsNan(a)) {
    const uint32_t flags = softfp::F80IsSnan(a) ? softfp::flag::kInvalid : 0U;
    if (!HasUnmaskedPreExecExc(fpu, flags)) {
      fpu.st_phys[top] = softfp::Float80{a.mant | softfp::kF80QuietBit, a.sign_exp};
      fpu.SetTop(new_top);
      fpu.st_phys[new_top] = softfp::kF80PosOne;
      fpu.SetNonEmpty(new_top);
    }
    return CommitX87Flags(fpu, flags);
  }
  if (softfp::F80IsZero(a)) {
    fpu.st_phys[top] = a;
    fpu.SetTop(new_top);
    fpu.st_phys[new_top] = softfp::kF80PosOne;
    fpu.SetNonEmpty(new_top);
    return X87StatusResult(fpu);
  }

  bool sign = false;
  int32_t exp = 0;
  uint64_t sig = 0ULL;
  uint32_t flags = 0U;
  UnpackF80Norm(a, sign, exp, sig, flags);
  const softfp::Float80 t_val = (exp < -33) ? a : DoubleToF80(std::tan(F80ToDoubleNoFlags(a)));
  flags |= softfp::flag::kInexact;
  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = t_val;
    fpu.SetTop(new_top);
    fpu.st_phys[new_top] = softfp::kF80PosOne;
    fpu.SetNonEmpty(new_top);
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Patan(X86FpuState& fpu) noexcept {
  // Computes `ST(1) = atan2(ST(1), ST(0))` and pops `ST(0)`.
  const uint8_t top = fpu.Top();
  const uint8_t st1 = fpu.PhysIndex(1U);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(st1)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[st1] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(st1);
      fpu.Pop();
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 x = fpu.st_phys[top];
  const softfp::Float80 y = fpu.st_phys[st1];
  const softfp::RoundMode rm = FcwRoundMode(fpu.fcw);
  uint32_t flags = 0U;
  softfp::Float80 res = softfp::kF80PosZero;

  if (softfp::F80IsUnsupported(x) || softfp::F80IsUnsupported(y)) {
    flags |= softfp::flag::kInvalid;
    res = softfp::kF80Indefinite;
  } else if (softfp::F80IsNan(x) || softfp::F80IsNan(y)) {
    // Re-use `F80Add`'s x87 larger-payload NaN propagation rule.
    res = softfp::F80Add(x, y, rm, softfp::F80Precision::PC_64, flags);
  } else {
    const bool sy = softfp::F80Sign(y);
    const bool sx = softfp::F80Sign(x);
    if (softfp::F80IsZero(y)) {
      res = sx ? (sy ? softfp::F80Negate(kF80ConstPi) : kF80ConstPi) : y;
    } else if (softfp::F80IsInf(y)) {
      if (softfp::F80IsInf(x)) {
        const softfp::Float80 mag = sx ? kF80ConstThreePiQuarter : kF80ConstPiQuarter;
        res = sy ? softfp::F80Negate(mag) : mag;
      } else {
        res = sy ? softfp::F80Negate(kF80ConstPiHalf) : kF80ConstPiHalf;
      }
    } else if (softfp::F80IsInf(x)) {
      res = sx ? (sy ? softfp::F80Negate(kF80ConstPi) : kF80ConstPi)
               : (sy ? softfp::kF80NegZero : softfp::kF80PosZero);
    } else if (softfp::F80IsZero(x)) {
      res = sy ? softfp::F80Negate(kF80ConstPiHalf) : kF80ConstPiHalf;
    } else {
      bool s1 = false;
      bool s2 = false;
      int32_t ey = 0;
      int32_t ex = 0;
      uint64_t my = 0ULL;
      uint64_t mx = 0ULL;
      UnpackF80Norm(y, s1, ey, my, flags);
      UnpackF80Norm(x, s2, ex, mx, flags);
      if (ey - ex > 70) {
        res = sy ? softfp::F80Negate(kF80ConstPiHalf) : kF80ConstPiHalf;
        flags |= softfp::flag::kInexact;
      } else if (ex - ey > 70) {
        if (sx) {
          res = sy ? softfp::F80Negate(kF80ConstPi) : kF80ConstPi;
          flags |= softfp::flag::kInexact;
        } else {
          res = softfp::F80Div(y, x, rm, softfp::F80Precision::PC_64, flags);
        }
      } else {
        // Scale both operands by `-max(ey, ex)` to avoid double over/underflow.
        const int32_t shift = std::max(ey, ex);
        const softfp::Float80 sy_f80{
            my, static_cast<uint16_t>((sy ? softfp::kF80SignBit : 0U) |
                                      static_cast<uint16_t>((ey - shift) + softfp::kF80ExpBias))};
        const softfp::Float80 sx_f80{
            mx, static_cast<uint16_t>((sx ? softfp::kF80SignBit : 0U) |
                                      static_cast<uint16_t>((ex - shift) + softfp::kF80ExpBias))};
        res = DoubleToF80(std::atan2(F80ToDoubleNoFlags(sy_f80), F80ToDoubleNoFlags(sx_f80)));
        flags |= softfp::flag::kInexact;
      }
    }
  }

  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[st1] = res;
    fpu.Pop();
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Yl2x(X86FpuState& fpu) noexcept {
  // Computes `ST(1) = ST(1) * log2(ST(0))` and pops `ST(0)`.
  const uint8_t top = fpu.Top();
  const uint8_t st1 = fpu.PhysIndex(1U);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(st1)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[st1] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(st1);
      fpu.Pop();
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 x = fpu.st_phys[top];
  const softfp::Float80 y = fpu.st_phys[st1];
  const softfp::RoundMode rm = FcwRoundMode(fpu.fcw);
  uint32_t flags = 0U;
  softfp::Float80 res = softfp::kF80PosZero;

  if (softfp::F80IsUnsupported(x) || softfp::F80IsUnsupported(y)) {
    flags |= softfp::flag::kInvalid;
    res = softfp::kF80Indefinite;
  } else if (softfp::F80IsNan(x) || softfp::F80IsNan(y)) {
    res = softfp::F80Add(x, y, rm, softfp::F80Precision::PC_64, flags);
  } else if (softfp::F80IsZero(x)) {
    if (softfp::F80IsZero(y)) {
      flags |= softfp::flag::kInvalid;
      res = softfp::kF80Indefinite;
    } else if (softfp::F80IsInf(y)) {
      res = softfp::F80Sign(y) ? softfp::kF80PosInf : softfp::kF80NegInf;
    } else {
      flags |= softfp::flag::kDivideByZero;
      res = softfp::F80Sign(y) ? softfp::kF80PosInf : softfp::kF80NegInf;
    }
  } else if (softfp::F80Sign(x)) {
    flags |= softfp::flag::kInvalid;
    res = softfp::kF80Indefinite;
  } else if (softfp::F80IsInf(x)) {
    if (softfp::F80IsZero(y)) {
      flags |= softfp::flag::kInvalid;
      res = softfp::kF80Indefinite;
    } else {
      res = softfp::F80Sign(y) ? softfp::kF80NegInf : softfp::kF80PosInf;
    }
  } else if (x == softfp::kF80PosOne) {
    if (softfp::F80IsInf(y)) {
      flags |= softfp::flag::kInvalid;
      res = softfp::kF80Indefinite;
    } else {
      res = softfp::F80Sign(y) ? softfp::kF80NegZero : softfp::kF80PosZero;
    }
  } else {
    bool sx = false;
    bool sy = false;
    int32_t ex = 0;
    int32_t ey = 0;
    uint64_t mx = 0ULL;
    uint64_t my = 0ULL;
    UnpackF80Norm(x, sx, ex, mx, flags);
    if (softfp::F80IsZero(y)) {
      res = (softfp::F80Sign(y) ^ (ex < 0)) ? softfp::kF80NegZero : softfp::kF80PosZero;
    } else if (softfp::F80IsInf(y)) {
      res = (softfp::F80Sign(y) ^ (ex < 0)) ? softfp::kF80NegInf : softfp::kF80PosInf;
    } else {
      UnpackF80Norm(y, sy, ey, my, flags);
      softfp::Float80 log2x = softfp::kF80PosZero;
      if (mx == softfp::kF80IntBit) {
        log2x = softfp::Int64ToF80(ex);
      } else if ((ex == 0 && mx <= 0xA000'0000'0000'0000ULL) ||
                 (ex == -1 && mx >= 0xC000'0000'0000'0000ULL)) {
        // Near 1.0 ([0.75, 1.25]): `eps = x - 1.0` is exact by Sterbenz's lemma.
        const softfp::Float80 eps =
            softfp::F80Sub(x, softfp::kF80PosOne, rm, softfp::F80Precision::PC_64, flags);
        bool se = false;
        int32_t eps_exp = 0;
        uint64_t me = 0ULL;
        UnpackF80Norm(eps, se, eps_exp, me, flags);
        if (eps_exp < -53) {
          // `|eps| < 2^-53`: `eps^2/2` is below 53-bit precision, so keep full 64-bit `Float80`.
          log2x = softfp::F80Mul(eps, kF80ConstL2E, rm, softfp::F80Precision::PC_64, flags);
        } else {
          log2x = DoubleToF80(std::log1p(F80ToDoubleNoFlags(eps)) * kLog2EDouble);
        }
        flags |= softfp::flag::kInexact;
      } else {
        const double sig_d = F80ToDoubleNoFlags(softfp::Float80{mx, softfp::kF80ExpBias});
        log2x = softfp::F80Add(softfp::Int64ToF80(ex), DoubleToF80(std::log2(sig_d)), rm,
                               softfp::F80Precision::PC_64, flags);
        flags |= softfp::flag::kInexact;
      }
      res = softfp::F80Mul(y, log2x, rm, softfp::F80Precision::PC_64, flags);
    }
  }

  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[st1] = res;
    fpu.Pop();
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87Yl2xp1(X86FpuState& fpu) noexcept {
  // Computes `ST(1) = ST(1) * log2(1 + ST(0))` and pops `ST(0)`.
  const uint8_t top = fpu.Top();
  const uint8_t st1 = fpu.PhysIndex(1U);
  if (fpu.IsEmpty(top) || fpu.IsEmpty(st1)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[st1] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(st1);
      fpu.Pop();
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 x = fpu.st_phys[top];
  const softfp::Float80 y = fpu.st_phys[st1];
  const softfp::RoundMode rm = FcwRoundMode(fpu.fcw);
  uint32_t flags = 0U;
  softfp::Float80 res = softfp::kF80PosZero;

  if (softfp::F80IsUnsupported(x) || softfp::F80IsUnsupported(y)) {
    flags |= softfp::flag::kInvalid;
    res = softfp::kF80Indefinite;
  } else if (softfp::F80IsNan(x) || softfp::F80IsNan(y)) {
    res = softfp::F80Add(x, y, rm, softfp::F80Precision::PC_64, flags);
  } else if (softfp::F80IsZero(x)) {
    if (softfp::F80IsInf(y)) {
      flags |= softfp::flag::kInvalid;
      res = softfp::kF80Indefinite;
    } else {
      res = (softfp::F80Sign(x) ^ softfp::F80Sign(y)) ? softfp::kF80NegZero : softfp::kF80PosZero;
    }
  } else {
    constexpr softfp::Float80 kF80NegOne{
        softfp::kF80IntBit, static_cast<uint16_t>(softfp::kF80SignBit | softfp::kF80ExpBias)};
    uint32_t cmp_flags = 0U;
    const softfp::F80CmpResult cmp_neg1 = softfp::F80Compare(x, kF80NegOne, false, cmp_flags);
    flags |= cmp_flags & softfp::flag::kInputDenormal;
    if (cmp_neg1 == softfp::F80CmpResult::EQ) {
      if (softfp::F80IsZero(y)) {
        flags |= softfp::flag::kInvalid;
        res = softfp::kF80Indefinite;
      } else if (softfp::F80IsInf(y)) {
        res = softfp::F80Sign(y) ? softfp::kF80PosInf : softfp::kF80NegInf;
      } else {
        flags |= softfp::flag::kDivideByZero;
        res = softfp::F80Sign(y) ? softfp::kF80PosInf : softfp::kF80NegInf;
      }
    } else if (cmp_neg1 == softfp::F80CmpResult::LT || softfp::F80IsInf(x)) {
      if (softfp::F80IsInf(x) && !softfp::F80Sign(x)) {
        if (softfp::F80IsZero(y)) {
          flags |= softfp::flag::kInvalid;
          res = softfp::kF80Indefinite;
        } else {
          res = softfp::F80Sign(y) ? softfp::kF80NegInf : softfp::kF80PosInf;
        }
      } else {
        flags |= softfp::flag::kInvalid;
        res = softfp::kF80Indefinite;
      }
    } else {
      bool sx = false;
      int32_t ex = 0;
      uint64_t mx = 0ULL;
      UnpackF80Norm(x, sx, ex, mx, flags);
      if (softfp::F80IsZero(y)) {
        res = (sx ^ softfp::F80Sign(y)) ? softfp::kF80NegZero : softfp::kF80PosZero;
      } else if (softfp::F80IsInf(y)) {
        res = (sx ^ softfp::F80Sign(y)) ? softfp::kF80NegInf : softfp::kF80PosInf;
      } else if (ex < -65) {
        // Preserve full 80-bit exponent range (`log2(1 + x) ≈ x * log2(e)`).
        const softfp::Float80 yx = softfp::F80Mul(y, x, rm, softfp::F80Precision::PC_64, flags);
        res = softfp::F80Mul(yx, kF80ConstL2E, rm, softfp::F80Precision::PC_64, flags);
        flags |= softfp::flag::kInexact;
      } else {
        const double xd = F80ToDoubleNoFlags(x);
        const softfp::Float80 l2p1 = DoubleToF80(std::log1p(xd) * kLog2EDouble);
        res = softfp::F80Mul(y, l2p1, rm, softfp::F80Precision::PC_64, flags);
        flags |= softfp::flag::kInexact;
      }
    }
  }

  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[st1] = res;
    fpu.Pop();
  }
  return CommitX87Flags(fpu, flags);
}

X87ExecResult X87F2xm1(X86FpuState& fpu) noexcept {
  const uint8_t top = fpu.Top();
  if (fpu.IsEmpty(top)) {
    RaiseX87StackFault(fpu, /*overflow=*/false);
    if (IsX87InvalidMasked(fpu)) {
      fpu.st_phys[top] = softfp::kF80Indefinite;
      fpu.SetNonEmpty(top);
    }
    return X87StatusResult(fpu);
  }

  const softfp::Float80 a = fpu.st_phys[top];
  const softfp::RoundMode rm = FcwRoundMode(fpu.fcw);
  uint32_t flags = 0U;
  softfp::Float80 res = a;

  if (softfp::F80IsUnsupported(a)) {
    flags |= softfp::flag::kInvalid;
    res = softfp::kF80Indefinite;
  } else if (softfp::F80IsNan(a)) {
    if (softfp::F80IsSnan(a)) {
      flags |= softfp::flag::kInvalid;
    }
    res = softfp::Float80{a.mant | softfp::kF80QuietBit, a.sign_exp};
  } else if (softfp::F80IsZero(a)) {
    res = a;
  } else if (a == softfp::kF80PosOne) {
    res = softfp::kF80PosOne;
  } else if (a == softfp::F80Negate(softfp::kF80PosOne)) {
    res = softfp::Float80{softfp::kF80IntBit,
                          static_cast<uint16_t>(softfp::kF80SignBit | (softfp::kF80ExpBias - 1))};
  } else {
    bool sign = false;
    int32_t exp = 0;
    uint64_t sig = 0ULL;
    UnpackF80Norm(a, sign, exp, sig, flags);
    if (exp < -65) {
      res = softfp::F80Mul(a, kF80ConstLn2, rm, softfp::F80Precision::PC_64, flags);
      flags |= softfp::flag::kInexact;
    } else {
      const double clamped = std::clamp(F80ToDoubleNoFlags(a), -1.0, 1.0);
      res = DoubleToF80(std::expm1(clamped * kLn2Double));
      flags |= softfp::flag::kInexact;
    }
  }

  if (!HasUnmaskedPreExecExc(fpu, flags)) {
    fpu.st_phys[top] = res;
  }
  return CommitX87Flags(fpu, flags);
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
