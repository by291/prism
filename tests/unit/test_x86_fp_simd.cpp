// =============================================================================
// tests/unit/test_x86_fp_simd.cpp — x86_64 FPU, SSE FP, x87 & CRC32 Unit Tests
// =============================================================================
//
// Verifies the Layer 0 x86_64 floating-point and FPU building blocks:
//   - `X86TbSpecFlags` FP trap-gating bits (`fp_ts`, `fp_em`, `fp_mp`),
//     `X86SysRegBank` FPU/XMM reset, `WriteCr0`, and `ClearCr0Ts()` (`CLTS`).
//   - `X86FpuState` abridged/full tag words, `TOP` wrapping, `MMX` aliasing,
//     and `EMMS`.
//   - `X86SseFpState` & scalar/lane SSE FP ops: `MXCSR.RC` mapping, `DAZ`/`FTZ`/
//     `DE`, `#XM`, HardFloat parity, negative QNaN Indefinite, operand-2 tie/NaN
//     `MIN`/`MAX`, flag-free `RCP`/`RSQRT`, `ROUND*` imm8 overrides, `CMP*`
//     predicates `0..7`, `COMI*`/`UCOMI*`, and signed-int-indefinite `CVT*`.
//   - 80-bit `x87` core: 64-bit significand precision, `FCW.PC`, stack `#IS`,
//     arithmetic/reductions (`FPREM`/`FPREM1`, `FSCALE`, `FXTRACT`), compares,
//     `FXAM`, `FCMOVcc`, directed constants, `FNSAVE`/`FRSTOR` (`108B`),
//     `FNSTENV`/`FLDENV` (`28B`), and transcendentals incl. `|x| >= 2^63` `C2`.
//   - SSE4.2 Castagnoli `X86Crc32` across 1/2/4/8-byte chunks.
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/softfp_f80.hpp"

namespace {

using prism::CpuState;
using prism::X86FpuState;
using prism::X86SseFpState;
using prism::X86SysRegBank;
using prism::X86TbSpecFlags;
using prism::X87ArithOp;
using prism::X87Const;
using prism::X87ExecResult;
using prism::softfp::F80ToF64;
using prism::softfp::Float80;
using prism::softfp::RoundMode;

namespace chg = prism::x86_sysreg_change;

uint32_t F32Bits(float v) {
  return std::bit_cast<uint32_t>(v);
}

uint64_t F64Bits(double v) {
  return std::bit_cast<uint64_t>(v);
}

Float80 MakeF80FromDouble(double d) {
  uint32_t flags = 0U;
  return prism::softfp::F64ToF80(F64Bits(d), flags);
}

double F80AsDouble(Float80 v) {
  uint32_t flags = 0U;
  return std::bit_cast<double>(F80ToF64(v, RoundMode::TIE_EVEN, flags));
}

constexpr uint32_t kF32QnanIndef = 0xFFC0'0000U;
constexpr uint64_t kF64QnanIndef = 0xFFF8'0000'0000'0000ULL;
constexpr uint32_t kF32PosInf = 0x7F80'0000U;
constexpr uint32_t kF32NegInf = 0xFF80'0000U;
constexpr uint32_t kF32PosZero = 0x0000'0000U;
constexpr uint32_t kF32NegZero = 0x8000'0000U;
constexpr uint32_t kF32Subnorm = 0x0000'0001U;
constexpr uint32_t kF32Qnan = 0x7FC0'1234U;
constexpr uint32_t kF32Snan = 0x7F80'0001U;
constexpr uint64_t kF64PosZero = 0x0000'0000'0000'0000ULL;
constexpr uint64_t kF64NegZero = 0x8000'0000'0000'0000ULL;
constexpr uint64_t kF64Subnorm = 0x0000'0000'0000'0001ULL;
constexpr uint64_t kF64Qnan = 0x7FF8'0000'0000'1234ULL;
constexpr uint64_t kF64Snan = 0x7FF0'0000'0000'0001ULL;

constexpr Float80 kF80NegOne{prism::softfp::kF80IntBit, 0xBFFFU};

TEST(X86FpStateTest, SpecFlagsAndSysRegResetAndClts) {
  X86TbSpecFlags sf{};
  sf.cpl = 1U;
  sf.sse_en = true;
  sf.isa_profile = 0x5AU;
  sf.straddle = true;
  sf.fp_ts = true;
  sf.fp_em = false;
  sf.fp_mp = true;

  const uint32_t packed = sf.Pack();
  EXPECT_NE(packed & X86TbSpecFlags::kFpTsMask, 0U);
  EXPECT_EQ(packed & X86TbSpecFlags::kFpEmMask, 0U);
  EXPECT_NE(packed & X86TbSpecFlags::kFpMpMask, 0U);
  EXPECT_NE(packed & prism::kTbSpecFlagStraddle, 0U);
  EXPECT_EQ(X86TbSpecFlags::Unpack(packed), sf);

  CpuState cpu{};
  for (size_t i = 0U; i < 16U; ++i) {
    cpu.fpr[i] = 0xDEAD'BEEF'0000'0000ULL | i;
    cpu.vreg_hi[i] = 0xCAFE'BABE'0000'0000ULL | i;
  }
  X86SysRegBank sys(0U);
  sys.Fpu().WriteMmx(0U, 0x1122'3344'5566'7788ULL);
  sys.Fpu().fcw = 0x0000U;
  sys.Fpu().fsw = 0x3800U;

  sys.ResetToLongMode(cpu, 0x1000ULL, 0ULL, 0ULL);
  EXPECT_EQ(prism::X86Mxcsr(cpu), prism::kX86DefaultMxcsr);
  EXPECT_EQ(sys.Fpu().fcw, prism::kX86DefaultFcw);
  EXPECT_EQ(sys.Fpu().fsw, 0U);
  EXPECT_EQ(sys.Fpu().ftw_abridged, 0U);
  for (size_t i = 0U; i < 16U; ++i) {
    EXPECT_EQ(cpu.fpr[i], 0ULL);
    EXPECT_EQ(cpu.vreg_hi[i], 0ULL);
  }

  // `WriteCr0` emits `kSpecFlagsChanged` on TS and MP transitions.
  const auto ts_on = sys.WriteCr0(sys.Cr0() | prism::kX86Cr0Ts);
  ASSERT_TRUE(ts_on.ok);
  EXPECT_NE(ts_on.change_flags & chg::kSpecFlagsChanged, 0U);
  EXPECT_TRUE(sys.CaptureSpecFlags(cpu, false, false, 0U).fp_ts);
  EXPECT_TRUE(sys.CaptureSpecFlags(cpu, false, false, 0U).fp_mp);
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, false, 0U).fp_em);

  const auto mp_off = sys.WriteCr0(sys.Cr0() & ~prism::kX86Cr0Mp);
  ASSERT_TRUE(mp_off.ok);
  EXPECT_NE(mp_off.change_flags & chg::kSpecFlagsChanged, 0U);
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, false, 0U).fp_mp);

  // `CLTS` clears `CR0.TS` and reports `kSpecFlagsChanged` only when modified.
  EXPECT_EQ(sys.ClearCr0Ts(), chg::kSpecFlagsChanged);
  EXPECT_EQ(sys.Cr0() & prism::kX86Cr0Ts, 0ULL);
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, false, 0U).fp_ts);
  EXPECT_EQ(sys.ClearCr0Ts(), chg::kNone);
}

TEST(X86FpStateTest, TagWordAndMmxAliasing) {
  X86FpuState fpu{};
  EXPECT_EQ(fpu.FullTagWord(), 0xFFFFU);  // All empty (`0b11` per register).

  fpu.SetNonEmpty(0U);
  fpu.st_phys[0] = prism::softfp::kF80PosOne;                    // 00 = valid normal
  fpu.SetNonEmpty(1U);
  fpu.st_phys[1] = prism::softfp::kF80PosZero;                   // 01 = zero
  fpu.SetNonEmpty(2U);
  fpu.st_phys[2] = prism::softfp::kF80PosInf;                    // 10 = special
  fpu.SetNonEmpty(3U);
  fpu.st_phys[3] = Float80{1ULL, 0x0000U};                       // 10 = subnormal
  fpu.SetNonEmpty(4U);
  fpu.st_phys[4] = prism::softfp::kF80Indefinite;                // 10 = NaN
  fpu.SetNonEmpty(5U);
  fpu.st_phys[5] = Float80{prism::softfp::kF80IntBit, 0x0000U};  // 10 = pseudo-denormal
  fpu.SetNonEmpty(6U);
  fpu.st_phys[6] = Float80{0ULL, 0x3FFFU};                       // 10 = unsupported unnormal
  // reg 7 remains empty (11)
  EXPECT_EQ(fpu.FullTagWord(),
            static_cast<uint16_t>((3U << 14) | (2U << 12) | (2U << 10) | (2U << 8) | (2U << 6) |
                                  (2U << 4) | (1U << 2) | 0U));

  fpu.SetFullTagWord(0x3F0FU);  // Non-empty: regs 2, 3, 7; empty: 0, 1, 4, 5, 6
  EXPECT_EQ(fpu.ftw_abridged, 0x8CU);

  // MMX write aliases `st_phys[k].mant`, forces `TOP = 0`, `sign_exp = 0xFFFF`, `ftw = 0xFF`.
  fpu.SetTop(5U);
  fpu.WriteMmx(3U, 0x0123'4567'89AB'CDEFULL);
  EXPECT_EQ(fpu.Top(), 0U);
  EXPECT_EQ(fpu.ftw_abridged, 0xFFU);
  EXPECT_EQ(fpu.st_phys[3], (Float80{0x0123'4567'89AB'CDEFULL, 0xFFFFU}));
  EXPECT_EQ(fpu.ReadMmx(3U), 0x0123'4567'89AB'CDEFULL);

  fpu.Emms();
  EXPECT_EQ(fpu.ftw_abridged, 0x00U);
}

TEST(X86FpHelpersTest, SseArithmeticRoundingDazFtzDeAndXm) {
  // Verify Intel MXCSR.RC encoding: 0=RN, 1=NEG_INF, 2=POS_INF, 3=ZERO.
  const uint32_t one = F32Bits(1.0f);
  const uint32_t neg_one = F32Bits(-1.0f);
  const uint32_t three = F32Bits(3.0f);

  auto div_with_rc = [&](uint32_t a, uint32_t b, uint32_t rc) {
    X86SseFpState st{};
    st.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr) | (rc << prism::kX86MxcsrRcShift);
    return prism::X86F32Div(a, b, st);
  };

  EXPECT_EQ(div_with_rc(one, three, 1U), F32Bits(std::nextafter(1.0f / 3.0f, 0.0f)));
  EXPECT_EQ(div_with_rc(one, three, 2U), 0x3EAA'AAABU);
  EXPECT_EQ(div_with_rc(neg_one, three, 1U), 0xBEAA'AAABU);
  EXPECT_EQ(div_with_rc(neg_one, three, 3U), 0xBEAA'AAAAU);

  // Negative QNaN Indefinite on invalid ops.
  {
    X86SseFpState st{};
    EXPECT_EQ(prism::X86F32Div(kF32PosZero, kF32PosZero, st), kF32QnanIndef);
    EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
    st.ClearNewExc();
    EXPECT_EQ(prism::X86F32Sub(kF32PosInf, kF32PosInf, st), kF32QnanIndef);
    st.ClearNewExc();
    EXPECT_EQ(prism::X86F64Sqrt(F64Bits(-1.0), st), kF64QnanIndef);
    EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
  }

  // `DAZ = 0` preserves subnormal input and sets `DE`; `DAZ = 1` flushes with no `DE`.
  {
    X86SseFpState st{};
    EXPECT_EQ(prism::X86F32Add(kF32Subnorm, kF32PosZero, st), kF32Subnorm);
    EXPECT_NE(st.new_exc & prism::kX86MxcsrDe, 0U);

    X86SseFpState daz{};
    daz.mxcsr |= prism::kX86MxcsrDaz;
    EXPECT_EQ(prism::X86F32Add(kF32Subnorm, kF32PosZero, daz), kF32PosZero);
    EXPECT_EQ(daz.new_exc & prism::kX86MxcsrDe, 0U);
  }

  // `FTZ = 1` flushes tiny output to signed zero and raises `UE | PE`.
  {
    const uint32_t min_norm = 0x0080'0000U;
    X86SseFpState st{};
    st.mxcsr |= prism::kX86MxcsrFtz;
    EXPECT_EQ(prism::X86F32Mul(min_norm, F32Bits(0.5f), st), kF32PosZero);
    EXPECT_EQ(st.new_exc & (prism::kX86MxcsrUe | prism::kX86MxcsrPe),
              prism::kX86MxcsrUe | prism::kX86MxcsrPe);
  }

  // Unmasked `#XM` reporting and sticky commit.
  {
    X86SseFpState st{};
    st.mxcsr &= ~prism::kX86MxcsrZm;  // Unmask divide-by-zero.
    EXPECT_EQ(prism::X86F32Div(one, kF32PosZero, st), kF32PosInf);
    EXPECT_TRUE(st.HasUnmaskedException());
    EXPECT_NE(st.new_exc & prism::kX86MxcsrZe, 0U);
    st.CommitFlagsToMxcsr();
    EXPECT_NE(st.mxcsr & prism::kX86MxcsrZe, 0U);
  }

  // HardFloat parity (`MXCSR = 0x1FA0`: RN, !FTZ, !DAZ, all masked, PE=1) vs SoftFP (`0x1F80`).
  const std::array<float, 6> f32_vals{1.5f, -2.75f, 3.1415927f, 1234.5f, 0.33333334f, 42.0f};
  for (float a : f32_vals) {
    for (float b : f32_vals) {
      X86SseFpState hf{};
      hf.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr) | prism::kX86MxcsrPe;
      X86SseFpState sf{};
      EXPECT_EQ(prism::X86F32Add(F32Bits(a), F32Bits(b), hf),
                prism::X86F32Add(F32Bits(a), F32Bits(b), sf));
      EXPECT_EQ(prism::X86F32Sub(F32Bits(a), F32Bits(b), hf),
                prism::X86F32Sub(F32Bits(a), F32Bits(b), sf));
      EXPECT_EQ(prism::X86F32Mul(F32Bits(a), F32Bits(b), hf),
                prism::X86F32Mul(F32Bits(a), F32Bits(b), sf));
      EXPECT_EQ(prism::X86F32Div(F32Bits(a), F32Bits(b), hf),
                prism::X86F32Div(F32Bits(a), F32Bits(b), sf));
      if (a > 0.0f) {
        EXPECT_EQ(prism::X86F32Sqrt(F32Bits(a), hf), prism::X86F32Sqrt(F32Bits(a), sf));
      }
    }
  }
  const std::array<double, 4> f64_vals{1.25, -7.125, 3.141592653589793, 1024.5};
  for (double a : f64_vals) {
    for (double b : f64_vals) {
      X86SseFpState hf{};
      hf.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr) | prism::kX86MxcsrPe;
      X86SseFpState sf{};
      EXPECT_EQ(prism::X86F64Add(F64Bits(a), F64Bits(b), hf),
                prism::X86F64Add(F64Bits(a), F64Bits(b), sf));
      EXPECT_EQ(prism::X86F64Sub(F64Bits(a), F64Bits(b), hf),
                prism::X86F64Sub(F64Bits(a), F64Bits(b), sf));
      EXPECT_EQ(prism::X86F64Mul(F64Bits(a), F64Bits(b), hf),
                prism::X86F64Mul(F64Bits(a), F64Bits(b), sf));
      EXPECT_EQ(prism::X86F64Div(F64Bits(a), F64Bits(b), hf),
                prism::X86F64Div(F64Bits(a), F64Bits(b), sf));
      if (a > 0.0) {
        EXPECT_EQ(prism::X86F64Sqrt(F64Bits(a), hf), prism::X86F64Sqrt(F64Bits(a), sf));
      }
    }
  }

  // HardFloat edge-case fallback parity (`0/0`, `x/0`, `sqrt(-x)`, subnormal, `±min_normal`,
  // overflow) with `MXCSR = 0x1FA0` vs `0x1F80`.
  {
    auto check_f32_pair = [](uint32_t a, uint32_t b) {
      X86SseFpState hf{};
      hf.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr) | prism::kX86MxcsrPe;
      X86SseFpState sf{};
      EXPECT_EQ(prism::X86F32Add(a, b, hf), prism::X86F32Add(a, b, sf));
      EXPECT_EQ(prism::X86F32Sub(a, b, hf), prism::X86F32Sub(a, b, sf));
      EXPECT_EQ(prism::X86F32Mul(a, b, hf), prism::X86F32Mul(a, b, sf));
      EXPECT_EQ(prism::X86F32Div(a, b, hf), prism::X86F32Div(a, b, sf));
    };
    const uint32_t min_norm = 0x0080'0000U;
    const uint32_t neg_min_norm = 0x8080'0000U;
    const uint32_t max_norm = 0x7F7F'FFFFU;
    check_f32_pair(kF32PosZero, kF32PosZero);
    check_f32_pair(one, kF32PosZero);
    check_f32_pair(kF32Subnorm, one);
    check_f32_pair(min_norm, F32Bits(0.5f));
    check_f32_pair(neg_min_norm, F32Bits(0.5f));
    check_f32_pair(max_norm, F32Bits(2.0f));
    X86SseFpState hf_sq{};
    hf_sq.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr) | prism::kX86MxcsrPe;
    X86SseFpState sf_sq{};
    EXPECT_EQ(prism::X86F32Sqrt(neg_one, hf_sq), prism::X86F32Sqrt(neg_one, sf_sq));
    EXPECT_EQ(prism::X86F32Sqrt(kF32Subnorm, hf_sq), prism::X86F32Sqrt(kF32Subnorm, sf_sq));
  }
}

TEST(X86FpHelpersTest, SseMinMaxRcpRsqrtRoundCmpComiAndCvt) {
  X86SseFpState st{};

  // `MIN`/`MAX`: NaN (even qNaN) raises IE and returns operand `b` verbatim (even sNaN!).
  EXPECT_EQ(prism::X86F32Min(kF32Qnan, kF32Snan, st), kF32Snan);
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F64Max(kF64Qnan, F64Bits(5.0), st), F64Bits(5.0));
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
  st.ClearNewExc();
  // Signed zero tie returns operand `b` verbatim.
  EXPECT_EQ(prism::X86F32Min(kF32NegZero, kF32PosZero, st), kF32PosZero);
  EXPECT_EQ(prism::X86F32Max(kF32PosZero, kF32NegZero, st), kF32NegZero);
  EXPECT_EQ(prism::X86F64Min(kF64NegZero, kF64PosZero, st), kF64PosZero);
  EXPECT_EQ(prism::X86F64Max(kF64PosZero, kF64NegZero, st), kF64NegZero);
  EXPECT_EQ(prism::X86F64Min(kF64Subnorm, F64Bits(1.0), st), kF64Subnorm);
  EXPECT_NE(st.new_exc & prism::kX86MxcsrDe, 0U);

  // `RCP`/`RSQRT`: zero MXCSR flags, accurate to >12 bits, exact special cases.
  st.ClearNewExc();
  const float rcp4 = std::bit_cast<float>(prism::X86F32Rcp(F32Bits(4.0f), st));
  EXPECT_NEAR(rcp4, 0.25f, 1e-4f);
  EXPECT_EQ(prism::X86F32Rcp(kF32PosZero, st), kF32PosInf);
  EXPECT_EQ(prism::X86F32Rcp(kF32NegZero, st), kF32NegInf);
  EXPECT_EQ(prism::X86F32Rcp(kF32PosInf, st), kF32PosZero);
  EXPECT_EQ(prism::X86F32Rcp(kF32NegInf, st), kF32NegZero);
  EXPECT_EQ(prism::X86F32Rcp(kF32Snan, st), kF32Snan | 0x0040'0000U);

  const float rsq4 = std::bit_cast<float>(prism::X86F32Rsqrt(F32Bits(4.0f), st));
  EXPECT_NEAR(rsq4, 0.5f, 1e-4f);
  EXPECT_EQ(prism::X86F32Rsqrt(kF32PosZero, st), kF32PosInf);
  EXPECT_EQ(prism::X86F32Rsqrt(kF32NegZero, st), kF32NegInf);
  EXPECT_EQ(prism::X86F32Rsqrt(kF32PosInf, st), kF32PosZero);
  EXPECT_EQ(prism::X86F32Rsqrt(F32Bits(-4.0f), st), kF32QnanIndef);
  EXPECT_EQ(prism::X86F32Rsqrt(kF32NegInf, st), kF32QnanIndef);
  EXPECT_EQ(prism::X86F32Rsqrt(kF32Snan, st), kF32Snan | 0x0040'0000U);
  EXPECT_EQ(st.new_exc, 0U);

  // `ROUND*`: imm8[2] selects imm8[1:0] vs MXCSR.RC, imm8[3] suppresses PE.
  st.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr) | (3U << prism::kX86MxcsrRcShift);
  EXPECT_EQ(prism::X86F32Round(F32Bits(1.25f), 0x02U /*RUP, PE on*/, st), F32Bits(2.0f));
  EXPECT_NE(st.new_exc & prism::kX86MxcsrPe, 0U);
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F64Round(F64Bits(-1.75), 0x0CU /*MXCSR.RC=RZ, suppress PE*/, st),
            F64Bits(-1.0));
  EXPECT_EQ(st.new_exc & prism::kX86MxcsrPe, 0U);

  // `CMP*` predicates 0..7.
  const uint32_t f1 = F32Bits(1.0f);
  const uint32_t f2 = F32Bits(2.0f);
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F32CmpMask(f1, f1, 0U /*EQ*/, st), 0xFFFF'FFFFU);
  EXPECT_EQ(prism::X86F32CmpMask(f1, f2, 1U /*LT*/, st), 0xFFFF'FFFFU);
  EXPECT_EQ(prism::X86F32CmpMask(f2, f2, 2U /*LE*/, st), 0xFFFF'FFFFU);
  EXPECT_EQ(prism::X86F32CmpMask(f1, f2, 3U /*UNORD*/, st), 0U);
  EXPECT_EQ(prism::X86F32CmpMask(f1, f2, 4U /*NEQ*/, st), 0xFFFF'FFFFU);
  EXPECT_EQ(prism::X86F32CmpMask(f2, f1, 5U /*NLT*/, st), 0xFFFF'FFFFU);
  EXPECT_EQ(prism::X86F32CmpMask(f2, f1, 6U /*NLE*/, st), 0xFFFF'FFFFU);
  EXPECT_EQ(prism::X86F32CmpMask(f1, f2, 7U /*ORD*/, st), 0xFFFF'FFFFU);

  EXPECT_EQ(prism::X86F32CmpMask(kF32Qnan, f1, 0U /*EQ*/, st), 0U);
  EXPECT_EQ(st.new_exc, 0U);
  EXPECT_EQ(prism::X86F32CmpMask(kF32Qnan, f1, 1U /*LT signals QNaN*/, st), 0U);
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F64CmpMask(kF64Qnan, F64Bits(1.0), 5U /*NLT*/, st), ~uint64_t{0});
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F64CmpMask(kF64Snan, F64Bits(1.0), 3U /*UNORD*/, st), ~uint64_t{0});
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);

  // `COMI*` vs `UCOMI*`.
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F32ComiRflags(f1, f2, false, st), prism::kX86RflagsCf);
  EXPECT_EQ(prism::X86F32ComiRflags(f2, f2, false, st), prism::kX86RflagsZf);
  EXPECT_EQ(prism::X86F32ComiRflags(f2, f1, false, st), 0ULL);
  EXPECT_EQ(prism::X86F32ComiRflags(kF32Qnan, f1, false, st),
            prism::kX86RflagsZf | prism::kX86RflagsPf | prism::kX86RflagsCf);
  EXPECT_EQ(st.new_exc, 0U);
  EXPECT_EQ(prism::X86F64ComiRflags(kF64Qnan, F64Bits(1.0), true, st),
            prism::kX86RflagsZf | prism::kX86RflagsPf | prism::kX86RflagsCf);
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);

  // Precision & signed integer conversions (incl. signed indefinite `INT_MIN`).
  st.mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr);
  st.ClearNewExc();
  EXPECT_EQ(prism::X86F32ToF64(F32Bits(3.5f), st), F64Bits(3.5));
  EXPECT_EQ(prism::X86F64ToF32(F64Bits(3.5), st), F32Bits(3.5f));
  EXPECT_EQ(prism::X86IntToF32(static_cast<uint64_t>(int32_t{-42}), false, st), F32Bits(-42.0f));
  EXPECT_EQ(prism::X86IntToF64(static_cast<uint64_t>(int64_t{-1000000000000LL}), true, st),
            F64Bits(-1000000000000.0));
  EXPECT_EQ(prism::X86F32ToInt(F32Bits(-3.9f), false, true, st),
            static_cast<uint64_t>(static_cast<uint32_t>(-3)));
  EXPECT_EQ(prism::X86F32ToInt(kF32Qnan, false, false, st), 0x8000'0000ULL);
  EXPECT_EQ(prism::X86F64ToInt(F64Bits(1e30), true, true, st), 0x8000'0000'0000'0000ULL);
  EXPECT_NE(st.new_exc & prism::kX86MxcsrIe, 0U);
}

TEST(X86FpHelpersTest, X87PrecisionStackFaultsReductionsComparesAndEnv) {
  X86FpuState fpu{};

  // True 80-bit precision beyond `f64`: `1.0 + 2^-60` rounds to distinct value in `PC_64`
  // but collapses to `1.0` in `PC_53` and `PC_24`.
  const Float80 two_neg60{prism::softfp::kF80IntBit, static_cast<uint16_t>(16383 - 60)};
  EXPECT_EQ(prism::X87Push(fpu, prism::softfp::kF80PosOne), X87ExecResult::OK);
  EXPECT_EQ(prism::X87ArithMem(fpu, X87ArithOp::ADD, two_neg60), X87ExecResult::OK);
  EXPECT_NE(fpu.ConstSt(0U), prism::softfp::kF80PosOne);
  EXPECT_EQ(fpu.ConstSt(0U).mant, 0x8000'0000'0000'0008ULL);

  prism::X87Fldcw(fpu, 0x027FU);  // PC = 53 bits.
  fpu.St(0U) = prism::softfp::kF80PosOne;
  EXPECT_EQ(prism::X87ArithMem(fpu, X87ArithOp::ADD, two_neg60), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80PosOne);

  prism::X87Fldcw(fpu, 0x007FU);  // PC = 24 bits.
  const Float80 two_neg25{prism::softfp::kF80IntBit, static_cast<uint16_t>(16383 - 25)};
  fpu.St(0U) = prism::softfp::kF80PosOne;
  EXPECT_EQ(prism::X87ArithMem(fpu, X87ArithOp::ADD, two_neg25), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80PosOne);

  // Stack overflow & underflow `#IS` (masked and unmasked).
  fpu.Reset();
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(prism::X87Push(fpu, prism::softfp::Int64ToF80(i)), X87ExecResult::OK);
  }
  const uint8_t full_top = fpu.Top();
  EXPECT_EQ(prism::X87Push(fpu, prism::softfp::kF80PosOne), X87ExecResult::OK);  // Masked #IS.
  EXPECT_NE(fpu.fsw & (prism::kX86FswIe | prism::kX86FswSf | prism::kX86FswC1), 0U);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80Indefinite);
  EXPECT_EQ(fpu.Top(), static_cast<uint8_t>((full_top - 1U) & 7U));

  fpu.Reset();
  prism::X87Fldcw(fpu, static_cast<uint16_t>(prism::kX86DefaultFcw & ~1U));  // Unmask IM.
  EXPECT_EQ(prism::X87Pop(fpu), X87ExecResult::FAULT_MF);
  EXPECT_EQ(fpu.Top(), 0U);
  EXPECT_EQ(fpu.fsw & prism::kX86FswC1, 0U);
  EXPECT_NE(fpu.fsw & (prism::kX86FswIe | prism::kX86FswSf | prism::kX86FswEs | prism::kX86FswBusy),
            0U);
  prism::X87Fnclex(fpu);
  EXPECT_EQ(fpu.fsw & (prism::kX86FswIe | prism::kX86FswSf | prism::kX86FswEs | prism::kX86FswBusy),
            0U);

  // `SUBR`, `DIVR`, `SQRT`, `CHS`, `ABS`, `RNDINT`, `FPREM`, `FPREM1`, `FSCALE`, `FXTRACT`.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(10.0));
  prism::X87Push(fpu, MakeF80FromDouble(3.0));
  EXPECT_EQ(prism::X87ArithReg(fpu, X87ArithOp::SUBR, 1U, 0U, true), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), -7.0);
  EXPECT_EQ(prism::X87Abs(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 7.0);
  EXPECT_EQ(prism::X87Chs(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), -7.0);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(20.0));
  prism::X87Push(fpu, MakeF80FromDouble(4.0));
  EXPECT_EQ(prism::X87ArithReg(fpu, X87ArithOp::DIVR, 1U, 0U, true), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 0.2);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(9.0));
  EXPECT_EQ(prism::X87Sqrt(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 3.0);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(2.75));
  EXPECT_EQ(prism::X87RndInt(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 3.0);

  // Truncating `FPREM`: 5.0 rem 3.0 -> q=1 (`Q0=1 -> C1=1`), rem=+2.0.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(3.0));
  prism::X87Push(fpu, MakeF80FromDouble(5.0));
  EXPECT_EQ(prism::X87Prem(fpu, /*ieee_nearest=*/false), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 2.0);
  EXPECT_EQ(fpu.fsw & prism::kX86FswC2, 0U);
  EXPECT_NE(fpu.fsw & prism::kX86FswC1, 0U);

  // `FPREM1`: 5.0 rem 3.0 -> q=2 (`Q1=1 -> C3=1`), rem=-1.0.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(3.0));
  prism::X87Push(fpu, MakeF80FromDouble(5.0));
  EXPECT_EQ(prism::X87Prem(fpu, /*ieee_nearest=*/true), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), -1.0);
  EXPECT_EQ(fpu.fsw & prism::kX86FswC2, 0U);
  EXPECT_NE(fpu.fsw & prism::kX86FswC3, 0U);

  // `FXTRACT` & `FSCALE`.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(6.0));
  EXPECT_EQ(prism::X87Extract(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 1.5);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(1U)), 2.0);
  EXPECT_EQ(prism::X87Scale(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 6.0);

  // `FCOM`, `FCOMI`, `FXAM`, `FCMOV`, constants, `FXCH`, `FFREE`, `FDECSTP`, `FINCSTP`.
  fpu.Reset();
  prism::X87Fxam(fpu);  // Empty: C3=1, C2=0, C0=1.
  EXPECT_EQ(fpu.fsw & (prism::kX86FswC3 | prism::kX86FswC2 | prism::kX86FswC0),
            prism::kX86FswC3 | prism::kX86FswC0);
  prism::X87LoadConst(fpu, X87Const::PI);
  EXPECT_EQ(fpu.ConstSt(0U), (Float80{0xC90F'DAA2'2168'C235ULL, 0x4000U}));
  prism::X87Fldcw(fpu, 0x077FU);  // RC = RDN -> PI rounds down by 1 ulp.
  prism::X87LoadConst(fpu, X87Const::PI);
  EXPECT_EQ(fpu.ConstSt(0U), (Float80{0xC90F'DAA2'2168'C234ULL, 0x4000U}));
  prism::X87Fldcw(fpu, prism::kX86DefaultFcw);

  EXPECT_EQ(prism::X87CompareRflags(fpu, 1U, false, false), prism::kX86RflagsCf);
  EXPECT_EQ(prism::X87Cmov(fpu, 1U, true), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), fpu.ConstSt(1U));

  // `FXCH`, `FFREE`, `FDECSTP`, `FINCSTP`.
  prism::X87LoadConst(fpu, X87Const::ONE);
  prism::X87LoadConst(fpu, X87Const::ZERO);
  prism::X87Fxch(fpu, 1U);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80PosOne);
  EXPECT_EQ(fpu.ConstSt(1U), prism::softfp::kF80PosZero);
  const uint8_t top_before = fpu.Top();
  prism::X87Fdecstp(fpu);
  EXPECT_EQ(fpu.Top(), static_cast<uint8_t>((top_before - 1U) & 7U));
  prism::X87Fincstp(fpu);
  EXPECT_EQ(fpu.Top(), top_before);
  prism::X87Ffree(fpu, 0U, true);
  EXPECT_EQ(fpu.Top(), static_cast<uint8_t>((top_before + 1U) & 7U));

  // `FNSAVE`/`FRSTOR` (108B) and `FNSTENV`/`FLDENV` (28B) round-trip.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(1.5));
  prism::X87Push(fpu, MakeF80FromDouble(-2.25));
  fpu.fop = 0x05AAU;
  fpu.fip = 0x0012'3456ULL;
  fpu.fdp = 0x0065'4321ULL;
  const X86FpuState saved_copy = fpu;

  uint8_t save108[108]{};
  prism::X87Save108(fpu, save108);
  // `FNSAVE` re-initializes the FPU (`FTW = 0`, `FCW = 0x037F`, `FSW = 0`).
  EXPECT_EQ(fpu.fcw, prism::kX86DefaultFcw);
  EXPECT_EQ(fpu.fsw, 0U);
  EXPECT_EQ(fpu.ftw_abridged, 0U);

  prism::X87Load108(fpu, save108);
  EXPECT_EQ(fpu.Top(), saved_copy.Top());
  EXPECT_EQ(fpu.ftw_abridged, saved_copy.ftw_abridged);
  EXPECT_EQ(fpu.fop, saved_copy.fop);
  EXPECT_EQ(fpu.fip, saved_copy.fip);
  EXPECT_EQ(fpu.fdp, saved_copy.fdp);
  EXPECT_EQ(fpu.ConstSt(0U), saved_copy.ConstSt(0U));
  EXPECT_EQ(fpu.ConstSt(1U), saved_copy.ConstSt(1U));

  // `FNSTENV` saves the unmasked `FCW` into `env28` and masks `FCW[5:0]` afterwards.
  prism::X87Fldcw(fpu, 0x0340U);  // All 6 exception masks cleared.
  fpu.fsw = static_cast<uint16_t>(fpu.fsw | prism::kX86FswIe);
  fpu.SyncEsAndBusy();
  EXPECT_NE(fpu.fsw & prism::kX86FswEs, 0U);
  uint8_t env28[28]{};
  prism::X87SaveEnv28(fpu, env28);
  EXPECT_EQ(static_cast<uint16_t>(env28[0] | (env28[1] << 8)), 0x0340U);
  EXPECT_EQ(fpu.fcw & prism::kX86FcwExcMask, prism::kX86FcwExcMask);
  EXPECT_EQ(fpu.fsw & (prism::kX86FswEs | prism::kX86FswBusy), 0U);

  fpu.fip = 0ULL;
  fpu.fop = 0U;
  prism::X87LoadEnv28(fpu, env28);
  EXPECT_EQ(fpu.fcw, 0x0340U);
  EXPECT_EQ(fpu.fip, saved_copy.fip);
  EXPECT_EQ(fpu.fop, saved_copy.fop);
}

TEST(X86FpHelpersTest, X87TranscendentalsAndSpecialCases) {
  X86FpuState fpu{};

  // `FSIN` / `FCOS` / `FSINCOS` / `FPTAN` on normal angles and `|x| >= 2^63`.
  constexpr double kPi = 3.14159265358979323846;
  prism::X87Push(fpu, MakeF80FromDouble(kPi / 6.0));
  EXPECT_EQ(prism::X87Sin(fpu), X87ExecResult::OK);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), 0.5, 1e-12);

  fpu.St(0U) = MakeF80FromDouble(kPi / 3.0);
  EXPECT_EQ(prism::X87Cos(fpu), X87ExecResult::OK);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), 0.5, 1e-12);

  fpu.St(0U) = MakeF80FromDouble(kPi / 4.0);
  EXPECT_EQ(prism::X87SinCos(fpu), X87ExecResult::OK);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), std::sqrt(0.5), 1e-12);  // ST(0) = cos
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(1U)), std::sqrt(0.5), 1e-12);  // ST(1) = sin

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(kPi / 4.0));
  EXPECT_EQ(prism::X87Ptan(fpu), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80PosOne);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(1U)), 1.0, 1e-12);

  // `|ST(0)| >= 2^63` sets `FSW.C2 = 1` without modifying `ST(0)` or pushing.
  fpu.Reset();
  const Float80 big{prism::softfp::kF80IntBit, static_cast<uint16_t>(16383 + 63)};
  prism::X87Push(fpu, big);
  EXPECT_EQ(prism::X87Sin(fpu), X87ExecResult::OK);
  EXPECT_NE(fpu.fsw & prism::kX86FswC2, 0U);
  EXPECT_EQ(fpu.ConstSt(0U), big);
  const uint8_t top_big = fpu.Top();
  EXPECT_EQ(prism::X87Ptan(fpu), X87ExecResult::OK);
  EXPECT_EQ(fpu.Top(), top_big);
  EXPECT_NE(fpu.fsw & prism::kX86FswC2, 0U);

  // Tiny `2^-5000` preserves full 80-bit exponent range.
  fpu.Reset();
  const Float80 tiny{prism::softfp::kF80IntBit, static_cast<uint16_t>(16383 - 5000)};
  prism::X87Push(fpu, tiny);
  EXPECT_EQ(prism::X87Sin(fpu), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), tiny);

  // `FPATAN`, `FYL2X`, `FYL2XP1`, `F2XM1`.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  EXPECT_EQ(prism::X87Patan(fpu), X87ExecResult::OK);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), kPi / 4.0, 1e-12);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(3.0));
  prism::X87Push(fpu, MakeF80FromDouble(8.0));
  EXPECT_EQ(prism::X87Yl2x(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 9.0);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  prism::X87Push(fpu, Float80{prism::softfp::kF80IntBit, static_cast<uint16_t>(16383 + 10000)});
  EXPECT_EQ(prism::X87Yl2x(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), 10000.0);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  prism::X87Push(fpu, prism::softfp::kF80PosZero);
  EXPECT_EQ(prism::X87Yl2x(fpu), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80NegInf);
  EXPECT_NE(fpu.fsw & prism::kX86FswZe, 0U);

  // Near-one cancellation test: `x = 1.0 + 2^-60`, `y = 1.0` -> `2^-60 * log2(e)`.
  fpu.Reset();
  const Float80 one_plus_2neg60{prism::softfp::kF80IntBit | 8ULL, prism::softfp::kF80ExpBias};
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  prism::X87Push(fpu, one_plus_2neg60);
  EXPECT_EQ(prism::X87Yl2x(fpu), X87ExecResult::OK);
  const double expected_near1 = std::ldexp(1.44269504088896340736, -60);
  EXPECT_NE(fpu.ConstSt(0U), prism::softfp::kF80PosZero);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), expected_near1, expected_near1 * 1e-12);

  // `FSINCOS` / `FPTAN` `#IS` stack overflow when all 8 stack slots are occupied.
  fpu.Reset();
  for (int i = 0; i < 8; ++i) {
    prism::X87Push(fpu, MakeF80FromDouble(0.5));
  }
  EXPECT_EQ(prism::X87SinCos(fpu), X87ExecResult::OK);
  EXPECT_NE(fpu.fsw & (prism::kX86FswIe | prism::kX86FswSf | prism::kX86FswC1), 0U);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80Indefinite);
  EXPECT_EQ(fpu.ConstSt(1U), prism::softfp::kF80Indefinite);

  fpu.Reset();
  for (int i = 0; i < 8; ++i) {
    prism::X87Push(fpu, MakeF80FromDouble(0.5));
  }
  EXPECT_EQ(prism::X87Ptan(fpu), X87ExecResult::OK);
  EXPECT_NE(fpu.fsw & (prism::kX86FswIe | prism::kX86FswSf | prism::kX86FswC1), 0U);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80Indefinite);
  EXPECT_EQ(fpu.ConstSt(1U), prism::softfp::kF80Indefinite);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(3.0));
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  EXPECT_EQ(prism::X87Yl2xp1(fpu), X87ExecResult::OK);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), 3.0, 1e-12);

  // `-1.0 - 2^-60` must raise `#IA`, not `#Z`, inside `FYL2XP1`.
  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(1.0));
  prism::X87Push(fpu, Float80{kF80NegOne.mant | 8ULL, kF80NegOne.sign_exp});
  EXPECT_EQ(prism::X87Yl2xp1(fpu), X87ExecResult::OK);
  EXPECT_EQ(fpu.ConstSt(0U), prism::softfp::kF80Indefinite);
  EXPECT_NE(fpu.fsw & prism::kX86FswIe, 0U);

  fpu.Reset();
  prism::X87Push(fpu, MakeF80FromDouble(0.5));
  EXPECT_EQ(prism::X87F2xm1(fpu), X87ExecResult::OK);
  EXPECT_NEAR(F80AsDouble(fpu.ConstSt(0U)), std::sqrt(2.0) - 1.0, 1e-12);
  fpu.St(0U) = kF80NegOne;
  EXPECT_EQ(prism::X87F2xm1(fpu), X87ExecResult::OK);
  EXPECT_DOUBLE_EQ(F80AsDouble(fpu.ConstSt(0U)), -0.5);
}

TEST(X86FpHelpersTest, Crc32Castagnoli) {
  constexpr const char* kMsg = "123456789";
  uint32_t crc1 = 0xFFFF'FFFFU;
  for (size_t i = 0U; i < 9U; ++i) {
    crc1 = prism::X86Crc32(crc1, static_cast<uint8_t>(kMsg[i]), 1U);
  }
  EXPECT_EQ(~crc1, 0xE306'9283U);

  // Verify 8-byte + 1-byte equivalence against byte-by-byte, 4-byte, and 2-byte calls.
  uint64_t first8 = 0ULL;
  std::memcpy(&first8, kMsg, 8U);
  const uint32_t crc8 =
      prism::X86Crc32(prism::X86Crc32(0xFFFF'FFFFU, first8, 8U), static_cast<uint8_t>(kMsg[8]), 1U);
  EXPECT_EQ(crc8, crc1);

  uint32_t lo4 = 0U;
  uint32_t hi4 = 0U;
  std::memcpy(&lo4, kMsg, 4U);
  std::memcpy(&hi4, kMsg + 4, 4U);
  uint32_t crc4 = prism::X86Crc32(0xFFFF'FFFFU, lo4, 4U);
  crc4 = prism::X86Crc32(crc4, hi4, 4U);
  crc4 = prism::X86Crc32(crc4, static_cast<uint8_t>(kMsg[8]), 1U);
  EXPECT_EQ(crc4, crc1);

  uint16_t w0 = 0U;
  std::memcpy(&w0, kMsg, 2U);
  uint32_t crc2 = prism::X86Crc32(0xFFFF'FFFFU, w0, 2U);
  for (size_t i = 2U; i < 9U; ++i) {
    crc2 = prism::X86Crc32(crc2, static_cast<uint8_t>(kMsg[i]), 1U);
  }
  EXPECT_EQ(crc2, crc1);
}

}  // namespace
