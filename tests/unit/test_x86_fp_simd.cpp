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
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_simd_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"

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
    cpu.vreg_lo[i] = 0xDEAD'BEEF'0000'0000ULL | i;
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
    EXPECT_EQ(cpu.vreg_lo[i], 0ULL);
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

  // `FTZ = 1` flushes tiny output to signed zero and raises `UE | PE` only when `UM == 1`.
  {
    const uint32_t min_norm = 0x0080'0000U;
    X86SseFpState st{};
    st.mxcsr |= prism::kX86MxcsrFtz;
    EXPECT_EQ(prism::X86F32Mul(min_norm, F32Bits(0.5f), st), kF32PosZero);
    EXPECT_EQ(st.new_exc & (prism::kX86MxcsrUe | prism::kX86MxcsrPe),
              prism::kX86MxcsrUe | prism::kX86MxcsrPe);

    // `FTZ = 1, UM = 0`: FTZ is disabled, so an exact subnormal is preserved with `PE == 0`.
    X86SseFpState unmasked_um{};
    unmasked_um.mxcsr = (static_cast<uint32_t>(prism::kX86DefaultMxcsr) | prism::kX86MxcsrFtz) &
                        ~prism::kX86MxcsrUm;
    EXPECT_EQ(prism::X86F32Mul(kF32Subnorm, F32Bits(1.0f), unmasked_um), kF32Subnorm);
    EXPECT_EQ(unmasked_um.new_exc & prism::kX86MxcsrPe, 0U);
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

// -----------------------------------------------------------------------------
// Task 3 Runtime Helper Fixture & Tests
// -----------------------------------------------------------------------------

struct SimdHelperFixture {
  static constexpr uint64_t kDramSize = 0x10'0000ULL;  // 1 MiB
  static constexpr uint64_t kPml4Pa = 0x0000'2000ULL;
  static constexpr uint64_t kPdptPa = 0x0000'3000ULL;
  static constexpr uint64_t kPdPa = 0x0000'4000ULL;
  static constexpr uint64_t kPtPa = 0x0000'5000ULL;

  prism::AddressSpace bus{0ULL, kDramSize};
  prism::SoftTlb tlb{};
  prism::X86Mmu mmu{bus, tlb};
  X86SysRegBank sysregs{0U};
  CpuState cpu{};
  prism::X86RuntimeEnv env{};
  prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();

  explicit SimdHelperFixture(bool enable_paging = false) {
    sysregs.ResetToLongMode(cpu, 0x1000ULL, enable_paging ? kPml4Pa : 0ULL, 0ULL);
    if (enable_paging) {
      constexpr uint64_t kRw = 0x3ULL;  // P | W
      EXPECT_TRUE(bus.WritePhys(kPml4Pa, 8U, kPdptPa | kRw));
      EXPECT_TRUE(bus.WritePhys(kPdptPa, 8U, kPdPa | kRw));
      EXPECT_TRUE(bus.WritePhys(kPdPa, 8U, kPtPa | kRw));
      // Map VA 0x10000 -> PA 0x10000 (leave 0x11000 unmapped for cross-page #PF).
      EXPECT_TRUE(bus.WritePhys(kPtPa + (0x10U * 8U), 8U, 0x1'0000ULL | kRw));
    }
    mmu.SyncActiveTlb(cpu, sysregs);
    env.sysregs = &sysregs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.bus = &bus;
    cpu.machine_ptr = &env;
  }

  void WriteBytes(uint64_t pa, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0U; i < len; ++i) {
      ASSERT_TRUE(bus.WritePhys(pa + i, 1U, p[i]));
    }
  }

  void ReadBytes(uint64_t pa, void* out, size_t len) {
    auto* p = static_cast<uint8_t*>(out);
    for (size_t i = 0U; i < len; ++i) {
      uint64_t b = 0ULL;
      ASSERT_TRUE(bus.PeekPhys(pa + i, 1U, b));
      p[i] = static_cast<uint8_t>(b);
    }
  }

  void ClearTrap() {
    cpu.trap_pending = false;
    cpu.pending_trap = prism::TrapCause{};
    cpu.exec_budget = 100;
  }
};

uint8_t TrapVec(const CpuState& cpu) {
  return prism::UnpackX86TrapVector(cpu.pending_trap.code);
}

uint32_t TrapErr(const CpuState& cpu) {
  return prism::UnpackX86TrapErrorCode(cpu.pending_trap.code);
}

TEST(X86SimdHelpersTest, HelperTableWiredAndLoadStoreXmm) {
  SimdHelperFixture fx(/*enable_paging=*/true);
  ASSERT_NE(fx.helpers.load_xmm, nullptr);
  ASSERT_NE(fx.helpers.store_xmm, nullptr);
  ASSERT_NE(fx.helpers.sse_fp_exec, nullptr);
  ASSERT_NE(fx.helpers.simd_int_exec, nullptr);
  ASSERT_NE(fx.helpers.x87_exec, nullptr);
  ASSERT_NE(fx.helpers.fxsave_fxrstor, nullptr);
  ASSERT_NE(fx.helpers.crc32, nullptr);
  ASSERT_NE(fx.helpers.clts, nullptr);

  constexpr uint64_t kBuf = 0x1'0000ULL;
  const uint64_t src16[2] = {0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL};
  fx.WriteBytes(kBuf, src16, sizeof(src16));

  // Aligned FULL128 load/store.
  fx.helpers.load_xmm(&fx.cpu, kBuf,
                      prism::PackX86XmmMemArg(prism::X86XmmMemOp::FULL128, 3U, true, false, 1U),
                      0x2000ULL, 0ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.cpu.vreg_lo[3], src16[0]);
  EXPECT_EQ(fx.cpu.vreg_hi[3], src16[1]);

  // Unaligned align16 raises #GP(0) and preserves dst.
  fx.cpu.vreg_lo[4] = 0xAAAAULL;
  fx.helpers.load_xmm(&fx.cpu, kBuf + 8ULL,
                      prism::PackX86XmmMemArg(prism::X86XmmMemOp::FULL128, 4U, true, false, 1U),
                      0x2004ULL, 0ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  EXPECT_EQ(TrapErr(fx.cpu), 0U);
  EXPECT_EQ(fx.cpu.pc, 0x2004ULL);
  EXPECT_EQ(fx.cpu.vreg_lo[4], 0xAAAAULL);
  fx.ClearTrap();

  // Cross-page unaligned FULL128 hits unmapped page 0x11000 -> #PF preserving dst.
  fx.helpers.load_xmm(&fx.cpu, 0x1'0FF8ULL,
                      prism::PackX86XmmMemArg(prism::X86XmmMemOp::FULL128, 4U, false, false, 1U),
                      0x2008ULL, 0ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::PF));
  EXPECT_EQ(fx.cpu.vreg_lo[4], 0xAAAAULL);
  fx.ClearTrap();

  // Non-canonical SS address raises #SS(0).
  fx.helpers.load_xmm(&fx.cpu, 0x0001'0000'0000'0000ULL,
                      prism::PackX86XmmMemArg(prism::X86XmmMemOp::FULL128, 4U, false, true, 1U),
                      0x200CULL, 0ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::SS));
  fx.ClearTrap();

  // MOVDDUP, MOVLPS (LO64_PRESERVE_HI), MOVHPS (HI64_PRESERVE_LO), LO32_ZERO_HI, MM64/MM32.
  fx.helpers.load_xmm(&fx.cpu, kBuf,
                      prism::PackX86XmmMemArg(prism::X86XmmMemOp::MOVDDUP_64, 5U, false, false, 1U),
                      0x2010ULL, 0ULL);
  EXPECT_EQ(fx.cpu.vreg_lo[5], src16[0]);
  EXPECT_EQ(fx.cpu.vreg_hi[5], src16[0]);

  fx.cpu.vreg_lo[6] = 0x1ULL;
  fx.cpu.vreg_hi[6] = 0x2ULL;
  fx.helpers.load_xmm(
      &fx.cpu, kBuf + 8ULL,
      prism::PackX86XmmMemArg(prism::X86XmmMemOp::LO64_PRESERVE_HI, 6U, false, false, 1U),
      0x2014ULL, 0ULL);
  EXPECT_EQ(fx.cpu.vreg_lo[6], src16[1]);
  EXPECT_EQ(fx.cpu.vreg_hi[6], 0x2ULL);
  fx.helpers.load_xmm(
      &fx.cpu, kBuf,
      prism::PackX86XmmMemArg(prism::X86XmmMemOp::HI64_PRESERVE_LO, 6U, false, false, 1U),
      0x2018ULL, 0ULL);
  EXPECT_EQ(fx.cpu.vreg_lo[6], src16[1]);
  EXPECT_EQ(fx.cpu.vreg_hi[6], src16[0]);

  fx.helpers.load_xmm(
      &fx.cpu, kBuf,
      prism::PackX86XmmMemArg(prism::X86XmmMemOp::LO32_ZERO_HI, 7U, false, false, 1U), 0x201CULL,
      0ULL);
  EXPECT_EQ(fx.cpu.vreg_lo[7], 0x5566'7788ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[7], 0ULL);

  fx.sysregs.Fpu().SetTop(3U);
  fx.helpers.load_xmm(&fx.cpu, kBuf,
                      prism::PackX86XmmMemArg(prism::X86XmmMemOp::MM64, 2U, false, false, 1U),
                      0x2020ULL, 0ULL);
  EXPECT_EQ(fx.sysregs.Fpu().Top(), 0U);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0xFFU);
  EXPECT_EQ(fx.sysregs.Fpu().st_phys[2], (Float80{src16[0], 0xFFFFU}));

  // Faulting MM64 store must NOT call EnterMmx().
  fx.sysregs.Fpu().Emms();
  fx.sysregs.Fpu().SetTop(4U);
  fx.helpers.store_xmm(&fx.cpu, 0x1'1000ULL,
                       prism::PackX86XmmMemArg(prism::X86XmmMemOp::MM64, 2U, false, false, 1U),
                       0x2024ULL, 0ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.sysregs.Fpu().Top(), 4U);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0x00U);
  fx.ClearTrap();

  // Succeeding MM32 store writes low 32 bits and enters MMX mode.
  fx.helpers.store_xmm(&fx.cpu, kBuf + 0x40ULL,
                       prism::PackX86XmmMemArg(prism::X86XmmMemOp::MM32, 2U, false, false, 1U),
                       0x2028ULL, 0ULL);
  uint32_t mm32_out = 0U;
  fx.ReadBytes(kBuf + 0x40ULL, &mm32_out, 4U);
  EXPECT_EQ(mm32_out, 0x5566'7788U);
  EXPECT_EQ(fx.sysregs.Fpu().Top(), 0U);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0xFFU);
}

TEST(X86SimdHelpersTest, SseFpExecArithHorizontalDpRoundComiCvtAndXm) {
  using prism::X86SseFpOp;
  SimdHelperFixture fx{};
  constexpr uint64_t kMem = 0x1'0000ULL;

  // Helper lambdas for packing f32x4 / f64x2 lanes into XMM registers.
  auto set_f32x4 = [&](uint8_t r, float a, float b, float c, float d) {
    fx.cpu.vreg_lo[r] =
        static_cast<uint64_t>(F32Bits(a)) | (static_cast<uint64_t>(F32Bits(b)) << 32);
    fx.cpu.vreg_hi[r] =
        static_cast<uint64_t>(F32Bits(c)) | (static_cast<uint64_t>(F32Bits(d)) << 32);
  };
  auto get_f32 = [&](uint8_t r, size_t idx) {
    const uint64_t w = (idx < 2U) ? fx.cpu.vreg_lo[r] : fx.cpu.vreg_hi[r];
    return std::bit_cast<float>(static_cast<uint32_t>(w >> ((idx & 1U) * 32U)));
  };
  auto set_f64x2 = [&](uint8_t r, double a, double b) {
    fx.cpu.vreg_lo[r] = F64Bits(a);
    fx.cpu.vreg_hi[r] = F64Bits(b);
  };
  auto get_f64 = [&](uint8_t r, size_t idx) {
    return std::bit_cast<double>((idx == 0U) ? fx.cpu.vreg_lo[r] : fx.cpu.vreg_hi[r]);
  };

  // Scalar ADD_SS preserves upper 96 bits of dst.
  set_f32x4(0U, 1.5f, 10.0f, 20.0f, 30.0f);
  set_f32x4(1U, 2.5f, 99.0f, 99.0f, 99.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::ADD_SS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x100ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 4.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 10.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 2U), 20.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 3U), 30.0f);

  // SSE3 ADDSUB_PS, HADD_PS, HSUB_PD.
  set_f32x4(0U, 10.0f, 20.0f, 30.0f, 40.0f);
  set_f32x4(1U, 1.0f, 2.0f, 3.0f, 4.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::ADDSUB_PS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x104ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 9.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 22.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 2U), 27.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 3U), 44.0f);

  set_f32x4(0U, 1.0f, 2.0f, 3.0f, 4.0f);
  set_f32x4(1U, 5.0f, 6.0f, 7.0f, 8.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::HADD_PS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x108ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 3.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 7.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 2U), 11.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 3U), 15.0f);

  set_f64x2(0U, 10.0, 3.0);
  set_f64x2(1U, 8.0, 2.0);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::HSUB_PD, 0U, 1U, 0U, false, false, false), 0ULL,
      0x10CULL, 1ULL);
  EXPECT_DOUBLE_EQ(get_f64(0U, 0U), 7.0);
  EXPECT_DOUBLE_EQ(get_f64(0U, 1U), 6.0);

  // SSE4.1 DP_PS (mask 0x71: multiply lanes 0,1,2, store sum only in lane 0) & DP_PD.
  set_f32x4(0U, 1.0f, 2.0f, 3.0f, 100.0f);
  set_f32x4(1U, 4.0f, 5.0f, 6.0f, 100.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::DP_PS, 0U, 1U, 0x71U, false, false, false), 0ULL,
      0x110ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 32.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 0.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 2U), 0.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 3U), 0.0f);

  set_f64x2(0U, 2.0, 3.0);
  set_f64x2(1U, 4.0, 5.0);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::DP_PD, 0U, 1U, 0x33U, false, false, false), 0ULL,
      0x114ULL, 1ULL);
  EXPECT_DOUBLE_EQ(get_f64(0U, 0U), 23.0);
  EXPECT_DOUBLE_EQ(get_f64(0U, 1U), 23.0);

  // ROUND_PS (ceil: imm8 = 0x02).
  set_f32x4(1U, -1.2f, 1.2f, 2.0f, -2.8f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::ROUND_PS, 0U, 1U, 0x02U, false, false, false),
      0ULL, 0x118ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), -1.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 2.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 2U), 2.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 3U), -2.0f);

  // COMISS / UCOMISD write RFLAGS directly and set EFLAGS tag.
  set_f32x4(0U, 1.0f, 0.0f, 0.0f, 0.0f);
  set_f32x4(1U, 2.0f, 0.0f, 0.0f, 0.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::COMISS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x11CULL, 1ULL);
  EXPECT_EQ(prism::X86CcOpSlot(fx.cpu), static_cast<uint64_t>(prism::X86CcOp::EFLAGS));
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask, prism::kX86RflagsCf);

  // CMP_PS (imm8 = 1: LT).
  set_f32x4(0U, 1.0f, 5.0f, 3.0f, -1.0f);
  set_f32x4(1U, 2.0f, 4.0f, 3.0f, 0.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CMP_PS, 0U, 1U, 1U, false, false, false), 0ULL,
      0x11EULL, 1ULL);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0000'FFFF'FFFFULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0xFFFF'FFFF'0000'0000ULL);

  // CVTPD2PS zeros upper 64 bits; CVTSI2SD/CVTSD2SI/CVTDQ2PS/CVTPS2DQ/CVTPI2P* alias MMX.
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)] = static_cast<uint64_t>(int64_t{-12345});
  fx.cpu.vreg_hi[5] = 0xCAFE'BABE'0000'0001ULL;
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTSI2SD, 5U, 0U, 0U, false, false, true), 0ULL,
      0x11FULL, 1ULL);
  EXPECT_DOUBLE_EQ(get_f64(5U, 0U), -12345.0);
  EXPECT_EQ(fx.cpu.vreg_hi[5], 0xCAFE'BABE'0000'0001ULL);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTSD2SI, 1U, 5U, 0U, false, false, true), 0ULL,
      0x11FULL, 1ULL);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RCX)],
            static_cast<uint64_t>(int64_t{-12345}));

  set_f64x2(1U, 1.5, -2.5);
  fx.cpu.vreg_hi[0] = 0xDEAD'BEEF'CAFE'BABEULL;
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTPD2PS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x120ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 1.5f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), -2.5f);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0ULL);

  const uint64_t two_i32 = (uint64_t{static_cast<uint32_t>(-7)} << 32) | 42U;
  fx.sysregs.Fpu().WriteMmx(3U, two_i32);
  fx.cpu.vreg_hi[2] = 0x1234'5678'9ABC'DEF0ULL;
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTPI2PS, 2U, 3U, 0U, false, false, false), 0ULL,
      0x124ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(2U, 0U), 42.0f);
  EXPECT_FLOAT_EQ(get_f32(2U, 1U), -7.0f);
  EXPECT_EQ(fx.cpu.vreg_hi[2], 0x1234'5678'9ABC'DEF0ULL);

  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTTPS2PI, 4U, 2U, 0U, false, false, false), 0ULL,
      0x128ULL, 1ULL);
  EXPECT_EQ(fx.sysregs.Fpu().ReadMmx(4U), two_i32);

  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTPI2PD, 6U, 4U, 0U, false, false, false), 0ULL,
      0x129ULL, 1ULL);
  EXPECT_DOUBLE_EQ(get_f64(6U, 0U), 42.0);
  EXPECT_DOUBLE_EQ(get_f64(6U, 1U), -7.0);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTPD2PI, 5U, 6U, 0U, false, false, false), 0ULL,
      0x12AULL, 1ULL);
  EXPECT_EQ(fx.sysregs.Fpu().ReadMmx(5U), two_i32);

  {
    const uint64_t exact_lo = 0x0000'002AULL | (uint64_t{static_cast<uint32_t>(-7)} << 32);
    const uint64_t exact_hi = 0x0000'0400ULL | (uint64_t{static_cast<uint32_t>(-1024)} << 32);
    fx.cpu.vreg_lo[8] = exact_lo;
    fx.cpu.vreg_hi[8] = exact_hi;
    fx.helpers.sse_fp_exec(
        &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTDQ2PS, 7U, 8U, 0U, false, false, false),
        0ULL, 0x12BULL, 1ULL);
    fx.helpers.sse_fp_exec(
        &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::CVTTPS2DQ, 7U, 7U, 0U, false, false, false),
        0ULL, 0x12BULL, 1ULL);
    EXPECT_EQ(fx.cpu.vreg_lo[7], exact_lo);
    EXPECT_EQ(fx.cpu.vreg_hi[7], exact_hi);
  }

  // SSE3 MOVSLDUP / MOVSHDUP / MOVDDUP (unaligned m64 allowed for MOVDDUP).
  set_f32x4(1U, 1.0f, 2.0f, 3.0f, 4.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::MOVSLDUP, 0U, 1U, 0U, false, false, false), 0ULL,
      0x12CULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 1.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 3U), 3.0f);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::MOVSHDUP, 0U, 1U, 0U, false, false, false), 0ULL,
      0x130ULL, 1ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 2.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 2U), 4.0f);

  const uint64_t dup_val = F64Bits(7.25);
  fx.WriteBytes(kMem + 4ULL, &dup_val, 8U);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::MOVDDUP, 0U, 0U, 0U, true, false, false),
      kMem + 4ULL, 0x134ULL, 1ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.cpu.vreg_lo[0], dup_val);
  EXPECT_EQ(fx.cpu.vreg_hi[0], dup_val);

  // Unaligned m128 ADD_PS raises #GP(0).
  fx.helpers.sse_fp_exec(&fx.cpu,
                         prism::PackX86SseFpArg(X86SseFpOp::ADD_PS, 0U, 0U, 0U, true, false, false),
                         kMem + 4ULL, 0x138ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  fx.ClearTrap();

  // Unmasked divide-by-zero raises #XM (CR4.OSXMMEXCPT=1) or #UD (=0) without writing dst.
  prism::X86Mxcsr(fx.cpu) = prism::kX86DefaultMxcsr & ~prism::kX86MxcsrZm;
  set_f32x4(0U, 1.0f, 5.0f, 6.0f, 7.0f);
  set_f32x4(1U, 0.0f, 2.0f, 3.0f, 4.0f);
  fx.sysregs.WriteCr4(fx.sysregs.Cr4() | prism::kX86Cr4Osxmmexcpt);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::DIV_PS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x13CULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::XM));
  EXPECT_NE(prism::X86Mxcsr(fx.cpu) & prism::kX86MxcsrZe, 0ULL);
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 1.0f);
  EXPECT_FLOAT_EQ(get_f32(0U, 1U), 5.0f);
  fx.ClearTrap();

  fx.sysregs.WriteCr4(fx.sysregs.Cr4() & ~prism::kX86Cr4Osxmmexcpt);
  fx.helpers.sse_fp_exec(
      &fx.cpu, prism::PackX86SseFpArg(X86SseFpOp::DIV_SS, 0U, 1U, 0U, false, false, false), 0ULL,
      0x140ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::UD));
  EXPECT_FLOAT_EQ(get_f32(0U, 0U), 1.0f);
}

TEST(X86SimdHelpersTest, SimdIntExecMmxSse2Ssse3Sse41AndMaskmov) {
  using prism::X86SimdIntOp;
  SimdHelperFixture fx(/*enable_paging=*/true);

  auto set_xmm = [&](uint8_t r, uint64_t lo, uint64_t hi) {
    fx.cpu.vreg_lo[r] = lo;
    fx.cpu.vreg_hi[r] = hi;
  };
  auto run_xmm = [&](X86SimdIntOp op, uint8_t d, uint8_t s, uint8_t imm = 0U, bool is_mem = false,
                     uint64_t ea = 0ULL) {
    fx.helpers.simd_int_exec(&fx.cpu,
                             prism::PackX86SimdIntArg(op, d, s, imm, false, is_mem, false, false),
                             ea, 0x300ULL, 1ULL);
  };
  auto run_mmx = [&](X86SimdIntOp op, uint8_t d, uint8_t s, uint8_t imm = 0U) {
    fx.helpers.simd_int_exec(&fx.cpu,
                             prism::PackX86SimdIntArg(op, d, s, imm, true, false, false, false),
                             0ULL, 0x304ULL, 1ULL);
  };

  // MMX <-> ST aliasing, saturating add, and EMMS.
  fx.sysregs.Fpu().WriteMmx(0U, 0x7F7F'7F7F'8080'0000ULL);
  fx.sysregs.Fpu().WriteMmx(1U, 0x0501'0000'FFFF'0001ULL);
  run_mmx(X86SimdIntOp::PADDSB, 0U, 1U);
  EXPECT_EQ(fx.sysregs.Fpu().ReadMmx(0U), 0x7F7F'7F7F'8080'0001ULL);
  EXPECT_EQ(fx.sysregs.Fpu().Top(), 0U);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0xFFU);

  // PMADDUBSW (u8 * s8 -> sat s16), PMADDWD, PMULHRSW (-32768 * -32768 -> -32768).
  set_xmm(0U, 0x0000'0000'0000'02FFULL, 0ULL);
  set_xmm(1U, 0x0000'0000'0000'FEFFULL, 0ULL);  // 255*(-1) + 2*(-2) = -259
  run_xmm(X86SimdIntOp::PMADDUBSW, 0U, 1U);
  EXPECT_EQ(static_cast<int16_t>(fx.cpu.vreg_lo[0] & 0xFFFFU), -259);

  set_xmm(0U, 0x0000'0000'8000'8000ULL, 0ULL);
  set_xmm(1U, 0x0000'0000'8000'8000ULL, 0ULL);
  run_xmm(X86SimdIntOp::PMADDWD, 0U, 1U);  // Wraps to 0x80000000.
  EXPECT_EQ(static_cast<uint32_t>(fx.cpu.vreg_lo[0]), 0x8000'0000U);

  set_xmm(0U, 0x0000'0000'0000'8000ULL, 0ULL);
  set_xmm(1U, 0x0000'0000'0000'8000ULL, 0ULL);
  run_xmm(X86SimdIntOp::PMULHRSW, 0U, 1U);
  EXPECT_EQ(static_cast<int16_t>(fx.cpu.vreg_lo[0] & 0xFFFFU), -32768);

  // PACKUSDW, PCMPEQQ, PCMPGTQ, PHADDSW, PSIGND, PABSB, PMOVMSKB.
  set_xmm(0U, 0x0001'0000'FFFF'FFFFULL, 0ULL);
  set_xmm(1U, 0x0000'0005'8000'0000ULL, 0ULL);
  run_xmm(X86SimdIntOp::PACKUSDW, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0000'FFFF'0000ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0x0000'0000'0005'0000ULL);

  set_xmm(0U, 10ULL, static_cast<uint64_t>(int64_t{-5}));
  set_xmm(1U, 10ULL, static_cast<uint64_t>(int64_t{-10}));
  run_xmm(X86SimdIntOp::PCMPGTQ, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], ~uint64_t{0});

  set_xmm(0U, 0x8000'8000'0002'0001ULL, 0ULL);
  set_xmm(1U, 0x0000'0000'0003'0004ULL, 0ULL);
  run_xmm(X86SimdIntOp::PHADDSW, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0000'8000'0003ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0x0000'0000'0000'0007ULL);

  set_xmm(0U, 0x0000'0005'0000'0007ULL, 0ULL);
  set_xmm(1U, 0x0000'0000'FFFF'FFFFULL, 0ULL);
  run_xmm(X86SimdIntOp::PSIGND, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0000'FFFF'FFF9ULL);

  set_xmm(1U, 0x80FF'0001'0000'0000ULL, 0ULL);
  run_xmm(X86SimdIntOp::PABSB, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x8001'0001'0000'0000ULL);
  run_xmm(X86SimdIntOp::PMOVMSKB, static_cast<uint8_t>(prism::X86Gpr::RAX), 0U);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)], 0x80ULL);

  // PSADBW, MPSADBW, PHMINPOSUW.
  set_xmm(0U, 0x0102'0304'0506'0708ULL, 0ULL);
  set_xmm(1U, 0x0102'0304'0506'0709ULL, 0ULL);
  run_xmm(X86SimdIntOp::PSADBW, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 1ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0ULL);

  set_xmm(0U, 0x0403'0201'0403'0201ULL, 0x0000'0000'0403'0201ULL);
  set_xmm(1U, 0x0000'0000'0403'0201ULL, 0ULL);
  run_xmm(X86SimdIntOp::MPSADBW, 0U, 1U, 0x00U);
  EXPECT_EQ(static_cast<uint16_t>(fx.cpu.vreg_lo[0] & 0xFFFFU), 0U);
  EXPECT_EQ(static_cast<uint16_t>((fx.cpu.vreg_lo[0] >> 16) & 0xFFFFU), 6U);

  set_xmm(1U, 0x0005'0002'0009'0004ULL, 0x0008'0002'0007'0006ULL);
  run_xmm(X86SimdIntOp::PHMINPOSUW, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0000'0002'0002ULL);  // Tie picks lowest index (2).
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0ULL);

  // Shifts: count >= bit width zeros logical shift and sign-fills arithmetic shift.
  set_xmm(0U, 0xFFFF'FFFF'1234'5678ULL, 0ULL);
  set_xmm(1U, 64ULL, 0ULL);
  run_xmm(X86SimdIntOp::PSLLQ, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0ULL);
  set_xmm(0U, 0x8000'0000'7FFF'FFFFULL, 0ULL);
  run_xmm(X86SimdIntOp::PSRAD_IMM, 0U, 0U, 40U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0xFFFF'FFFF'0000'0000ULL);
  set_xmm(0U, 0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL);
  run_xmm(X86SimdIntOp::PSLLDQ, 0U, 0U, 8U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0x1122'3344'5566'7788ULL);

  // PSHUFB & PALIGNR.
  set_xmm(0U, 0x0706'0504'0302'0100ULL, 0x0F0E'0D0C'0B0A'0908ULL);
  set_xmm(1U, 0x8000'0102'0304'050FUL, 0x0000'0000'0000'0000ULL);
  run_xmm(X86SimdIntOp::PSHUFB, 0U, 1U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0102'0304'050FULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0ULL);

  set_xmm(0U, 0x1716'1514'1312'1110ULL, 0x1F1E'1D1C'1B1A'1918ULL);
  set_xmm(1U, 0x0706'0504'0302'0100ULL, 0x0F0E'0D0C'0B0A'0908ULL);
  run_xmm(X86SimdIntOp::PALIGNR, 0U, 1U, 15U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x1615'1413'1211'100FULL);

  // PBLENDVB (implicit XMM0 mask), BLENDVPS, BLENDVPD, and BLENDPS.
  set_xmm(0U, 0x0000'0000'0000'8000ULL, 0ULL);
  set_xmm(1U, 0x1111'1111'1111'1111ULL, 0ULL);
  set_xmm(2U, 0x2222'2222'2222'2222ULL, 0ULL);
  run_xmm(X86SimdIntOp::PBLENDVB, 1U, 2U);
  EXPECT_EQ(fx.cpu.vreg_lo[1], 0x1111'1111'1111'2211ULL);

  set_xmm(0U, 0x8000'0000'0000'0000ULL, 0x0000'0000'8000'0000ULL);
  set_xmm(1U, 0x1111'1111'1111'1111ULL, 0x1111'1111'1111'1111ULL);
  set_xmm(2U, 0x2222'2222'2222'2222ULL, 0x2222'2222'2222'2222ULL);
  run_xmm(X86SimdIntOp::BLENDVPS, 1U, 2U);
  EXPECT_EQ(fx.cpu.vreg_lo[1], 0x2222'2222'1111'1111ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[1], 0x1111'1111'2222'2222ULL);

  set_xmm(0U, 0ULL, uint64_t{1} << 63);
  set_xmm(1U, 0xAAAAULL, 0xAAAAULL);
  set_xmm(2U, 0xBBBBULL, 0xBBBBULL);
  run_xmm(X86SimdIntOp::BLENDVPD, 1U, 2U);
  EXPECT_EQ(fx.cpu.vreg_lo[1], 0xAAAAULL);
  EXPECT_EQ(fx.cpu.vreg_hi[1], 0xBBBBULL);

  // PMOVSXBD from unaligned m32.
  const int8_t s8_mem[4] = {-1, 2, -128, 127};
  fx.WriteBytes(0x1'0003ULL, s8_mem, 4U);
  run_xmm(X86SimdIntOp::PMOVSXBD, 3U, 0U, 0U, true, 0x1'0003ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.cpu.vreg_lo[3], 0x0000'0002'FFFF'FFFFULL);
  EXPECT_EQ(fx.cpu.vreg_hi[3], 0x0000'007F'FFFF'FF80ULL);

  // PINSRD / PEXTRD / INSERTPS / EXTRACTPS.
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RBX)] = 0xDEAD'BEEFULL;
  set_xmm(4U, 0ULL, 0ULL);
  run_xmm(X86SimdIntOp::PINSRD, 4U, static_cast<uint8_t>(prism::X86Gpr::RBX), 2U);
  EXPECT_EQ(fx.cpu.vreg_hi[4], 0xDEAD'BEEFULL);
  run_xmm(X86SimdIntOp::PEXTRD, static_cast<uint8_t>(prism::X86Gpr::RDX), 4U, 2U);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RDX)], 0xDEAD'BEEFULL);
  run_xmm(X86SimdIntOp::INSERTPS, 4U, 4U, 0x95U);  // src[2]->dst[1], zero lanes 0 and 2.
  EXPECT_EQ(fx.cpu.vreg_lo[4], 0xDEAD'BEEF'0000'0000ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[4], 0ULL);

  // PTEST updates ZF and CF, clears OF/SF/AF/PF.
  prism::X86Rflags(fx.cpu) = prism::kX86RflagsArithMask | prism::kX86RflagsReserved1;
  set_xmm(1U, 0x0FULL, 0ULL);
  set_xmm(2U, 0xF0ULL, 0ULL);
  run_xmm(X86SimdIntOp::PTEST, 1U, 2U);
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask, prism::kX86RflagsZf);
  run_xmm(X86SimdIntOp::PTEST, 1U, 1U);
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask, prism::kX86RflagsCf);

  // MOVQ2DQ / MOVDQ2Q.
  fx.sysregs.Fpu().WriteMmx(5U, 0x0123'4567'89AB'CDEFULL);
  run_xmm(X86SimdIntOp::MOVQ2DQ, 5U, 5U);
  EXPECT_EQ(fx.cpu.vreg_lo[5], 0x0123'4567'89AB'CDEFULL);
  EXPECT_EQ(fx.cpu.vreg_hi[5], 0ULL);
  fx.cpu.vreg_lo[5] = 0xFEDC'BA98'7654'3210ULL;
  run_xmm(X86SimdIntOp::MOVDQ2Q, 6U, 5U);
  EXPECT_EQ(fx.sysregs.Fpu().ReadMmx(6U), 0xFEDC'BA98'7654'3210ULL);

  // MASKMOVDQU: partial single-page write preserves untouched bytes; cross-page #PF is precise.
  uint8_t init_mem[16];
  std::memset(init_mem, 0xAA, sizeof(init_mem));
  fx.WriteBytes(0x1'0100ULL, init_mem, 16U);
  set_xmm(1U, 0x0706'0504'0302'0100ULL, 0x0F0E'0D0C'0B0A'0908ULL);
  set_xmm(2U, 0x0000'0000'8000'0080ULL, 0x8000'0000'0000'0000ULL);
  run_xmm(X86SimdIntOp::MASKMOVDQU, 1U, 2U, 0U, false, 0x1'0100ULL);
  uint8_t out_mem[16]{};
  fx.ReadBytes(0x1'0100ULL, out_mem, 16U);
  EXPECT_EQ(out_mem[0], 0x00U);
  EXPECT_EQ(out_mem[1], 0xAAU);
  EXPECT_EQ(out_mem[3], 0x03U);
  EXPECT_EQ(out_mem[15], 0x0FU);

  fx.WriteBytes(0x1'0FF8ULL, init_mem, 8U);
  run_xmm(X86SimdIntOp::MASKMOVDQU, 1U, 2U, 0U, false, 0x1'0FF8ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::PF));
  EXPECT_NE(TrapErr(fx.cpu) & 2U, 0U);  // Must report write fault (W=1), not read fault.
  EXPECT_EQ(fx.cpu.pending_trap.tval, 0x1'1007ULL);
  fx.ReadBytes(0x1'0FF8ULL, out_mem, 8U);
  for (size_t i = 0U; i < 8U; ++i) {
    EXPECT_EQ(out_mem[i], 0xAAU);
  }
  fx.ClearTrap();

  // Cross-page read-only page 0x11000 still faults with P=1, W=1 and leaves gap bytes untouched.
  ASSERT_TRUE(fx.bus.WritePhys(SimdHelperFixture::kPtPa + (0x11U * 8U), 8U, 0x1'1000ULL | 0x1ULL));
  fx.WriteBytes(0x1'1000ULL, init_mem, 8U);
  fx.mmu.FlushAllTlb();
  run_xmm(X86SimdIntOp::MASKMOVDQU, 1U, 2U, 0U, false, 0x1'0FF8ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::PF));
  EXPECT_EQ(TrapErr(fx.cpu) & 3U, 3U);
  fx.ReadBytes(0x1'0FF8ULL, out_mem, 16U);
  for (size_t i = 0U; i < 16U; ++i) {
    EXPECT_EQ(out_mem[i], 0xAAU);
  }
  fx.ClearTrap();

  // Cross-page writable page 0x11000 writes ONLY masked-on bytes {0, 3, 15}; gap bytes stay 0xAA.
  ASSERT_TRUE(fx.bus.WritePhys(SimdHelperFixture::kPtPa + (0x11U * 8U), 8U, 0x1'1000ULL | 0x3ULL));
  fx.mmu.FlushAllTlb();
  run_xmm(X86SimdIntOp::MASKMOVDQU, 1U, 2U, 0U, false, 0x1'0FF8ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  fx.ReadBytes(0x1'0FF8ULL, out_mem, 16U);
  EXPECT_EQ(out_mem[0], 0x00U);
  EXPECT_EQ(out_mem[3], 0x03U);
  EXPECT_EQ(out_mem[15], 0x0FU);
  for (size_t i = 1U; i < 15U; ++i) {
    if (i != 3U) {
      EXPECT_EQ(out_mem[i], 0xAAU);
    }
  }

  // Wraparound past UINT64_MAX raises #GP(0) without mutating memory.
  run_xmm(X86SimdIntOp::MASKMOVDQU, 1U, 2U, 0U, false, 0xFFFF'FFFF'FFFF'FFF8ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  EXPECT_EQ(TrapErr(fx.cpu), 0U);
}

TEST(X86SimdHelpersTest, Sse42PcmpStrAllFourFormsAndFlags) {
  using prism::X86SimdIntOp;
  SimdHelperFixture fx{};

  auto load_str = [&](uint8_t r, const char* s, size_t n) {
    uint8_t b[16]{};
    std::memcpy(b, s, n);
    std::memcpy(&fx.cpu.vreg_lo[r], b, 8U);
    std::memcpy(&fx.cpu.vreg_hi[r], b + 8U, 8U);
  };
  auto run_str = [&](X86SimdIntOp op, uint8_t d, uint8_t s, uint8_t imm, bool is64 = false) {
    fx.helpers.simd_int_exec(&fx.cpu,
                             prism::PackX86SimdIntArg(op, d, s, imm, false, false, false, is64),
                             0ULL, 0x400ULL, 1ULL);
  };

  // 1. PCMPISTRI equal-ordered (0x0C): find "cd" in "abcdef".
  load_str(1U, "cd", 2U);
  load_str(2U, "abcdef", 6U);
  run_str(X86SimdIntOp::PCMPISTRI, 1U, 2U, 0x0CU);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RCX)], 2ULL);
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask,
            prism::kX86RflagsCf | prism::kX86RflagsZf | prism::kX86RflagsSf);

  // 2. PCMPISTRM ranges (0x44: byte-mask output, unsigned byte, ranges).
  load_str(1U, "az", 2U);
  load_str(2U, "A1b!Z", 5U);
  run_str(X86SimdIntOp::PCMPISTRM, 1U, 2U, 0x44U);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0x0000'0000'00FF'0000ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0ULL);

  // 3. PCMPESTRI equal-any masked-negative (0x30): first char in "abcde" NOT in "ab".
  load_str(1U, "ab", 2U);
  load_str(2U, "abcde", 5U);
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)] = 2ULL;
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RDX)] = 5ULL;
  run_str(X86SimdIntOp::PCMPESTRI, 1U, 2U, 0x30U);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RCX)], 2ULL);
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask,
            prism::kX86RflagsCf | prism::kX86RflagsZf | prism::kX86RflagsSf);

  // 4. PCMPESTRM equal-each LSB/bit-mask (0x08) with 64-bit INT64_MIN explicit length ->
  // clamped 16.
  load_str(1U, "0123456789abcdef", 16U);
  load_str(2U, "0X23456789abcdef", 16U);
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)] = 0x8000'0000'0000'0000ULL;
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RDX)] = 16ULL;
  run_str(X86SimdIntOp::PCMPESTRM, 1U, 2U, 0x08U, /*is64=*/true);
  EXPECT_EQ(fx.cpu.vreg_lo[0], 0xFFFDU);
  EXPECT_EQ(fx.cpu.vreg_hi[0], 0ULL);
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask,
            prism::kX86RflagsCf | prism::kX86RflagsOf);

  // 5. Unaligned 128-bit memory operand (`m128` at `addr & 0xF != 0`) must NOT
  //    raise `#GP(0)` for SSE4.2 `PCMPESTRI`/`PCMPESTRM`/`PCMPISTRI`/`PCMPISTRM`.
  constexpr uint64_t kUnalignedEa = 0x1'0003ULL;
  const char haystack[16] = {'#', 'i', 'f', 'n', 'd', 'e',  'f', ' ',
                             '_', 'S', 'T', 'D', 'C', '\n', 0,   0};
  fx.WriteBytes(kUnalignedEa, haystack, sizeof(haystack));
  load_str(1U, "\r\n\\?", 4U);
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)] = 4ULL;
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RDX)] = 16ULL;
  fx.cpu.trap_pending = false;
  fx.helpers.simd_int_exec(
      &fx.cpu,
      prism::PackX86SimdIntArg(X86SimdIntOp::PCMPESTRI, 1U, 0U, 0x00U, /*is_mmx=*/false,
                               /*is_mem=*/true, /*is_ss=*/false, /*is_64=*/false),
      kUnalignedEa, 0x400ULL, 1ULL);
  EXPECT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RCX)], 13ULL);

  fx.cpu.trap_pending = false;
  fx.helpers.simd_int_exec(
      &fx.cpu,
      prism::PackX86SimdIntArg(X86SimdIntOp::PCMPISTRI, 1U, 0U, 0x00U, /*is_mmx=*/false,
                               /*is_mem=*/true, /*is_ss=*/false, /*is_64=*/false),
      kUnalignedEa, 0x400ULL, 1ULL);
  EXPECT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RCX)], 13ULL);
}

TEST(X86SimdHelpersTest, X87ExecFwaitMfFnsaveFrstorFxsave64AndClts) {
  using prism::X86FxStateOp;
  using prism::X86X87Op;
  SimdHelperFixture fx(/*enable_paging=*/true);
  constexpr uint64_t kMem = 0x1'0000ULL;

  // x87: FLD m64, FILD m32, ARITH_REG, FISTTP m32, FBLD/FBSTP, FCOMI, FCMOVcc, FNSTSW AX.
  const double d_val = 3.75;
  fx.WriteBytes(kMem, &d_val, 8U);
  fx.helpers.x87_exec(&fx.cpu,
                      prism::PackX86X87Arg(X86X87Op::FLD_MEM, 0U, 8U, false, true, 0x0580U), kMem,
                      0x500ULL, 1ULL);
  EXPECT_EQ(fx.sysregs.Fpu().fip, 0x500ULL);
  EXPECT_EQ(fx.sysregs.Fpu().fop, 0x0580U);
  EXPECT_EQ(fx.sysregs.Fpu().fdp, kMem);

  const int32_t i_val = 2;
  fx.WriteBytes(kMem + 16ULL, &i_val, 4U);
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FILD_MEM, 0U, 4U, false, true),
                      kMem + 16ULL, 0x504ULL, 1ULL);
  // ST(0) = 2.0, ST(1) = 3.75 -> FCOMI ST(1) sets CF=1 (2 < 3.75).
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FCOMI_REG, 1U, 0U, false, true), 0ULL,
                      0x508ULL, 1ULL);
  EXPECT_EQ(prism::X86Rflags(fx.cpu) & prism::kX86RflagsArithMask, prism::kX86RflagsCf);
  // FCMOVB ST(0), ST(1) copies 3.75 into ST(0).
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FCMOV, 1U, 0U, false, false), 0ULL,
                      0x50CULL, 1ULL);
  EXPECT_DOUBLE_EQ(F80AsDouble(fx.sysregs.Fpu().ConstSt(0U)), 3.75);
  // FISTTP m32 truncates 3.75 -> 3 and pops.
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FISTTP_MEM, 0U, 4U, false, true),
                      kMem + 32ULL, 0x510ULL, 1ULL);
  int32_t trunc_out = 0;
  fx.ReadBytes(kMem + 32ULL, &trunc_out, 4U);
  EXPECT_EQ(trunc_out, 3);

  // FNSTSW AX preserves upper 48 bits of RAX.
  fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)] = 0x1122'3344'5566'FFFFULL;
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FNSTSW_AX, 0U, 0U, false, false),
                      0ULL, 0x514ULL, 1ULL);
  EXPECT_EQ(fx.cpu.gpr[static_cast<size_t>(prism::X86Gpr::RAX)],
            0x1122'3344'5566'0000ULL | fx.sysregs.Fpu().fsw);

  // FBLD / FBSTP round-trip.
  uint8_t bcd_in[10]{};
  bcd_in[0] = 0x45U;
  bcd_in[1] = 0x23U;
  bcd_in[9] = 0x80U;  // -2345
  fx.WriteBytes(kMem + 48ULL, bcd_in, 10U);
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FBLD_MEM, 0U, 10U, false, true),
                      kMem + 48ULL, 0x518ULL, 1ULL);
  uint8_t bcd_out[10]{};
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FBSTP_MEM, 0U, 10U, false, true),
                      kMem + 64ULL, 0x51CULL, 1ULL);
  fx.ReadBytes(kMem + 64ULL, bcd_out, 10U);
  EXPECT_EQ(std::memcmp(bcd_in, bcd_out, 10U), 0);

  // FNSAVE faulting #PF must NOT re-initialize FPU.
  const uint16_t saved_fcw = fx.sysregs.Fpu().fcw;
  fx.sysregs.Fpu().fcw = 0x027EU;
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FNSAVE, 0U, 108U, false, false),
                      0x1'0FC0ULL, 0x520ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::PF));
  EXPECT_EQ(fx.sysregs.Fpu().fcw, 0x027EU);
  fx.ClearTrap();
  fx.sysregs.Fpu().fcw = saved_fcw;

  // FWAIT raises #MF when CR0.NE=1 and an unmasked exception is pending (ignored when NE=0).
  fx.sysregs.WriteCr0(fx.sysregs.Cr0() | prism::kX86Cr0Ne);
  fx.sysregs.Fpu().fcw = static_cast<uint16_t>(prism::kX86DefaultFcw & ~prism::kX86FcwIm);
  fx.sysregs.Fpu().fsw = static_cast<uint16_t>(prism::kX86FswIe | prism::kX86FswEs);
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FWAIT, 0U, 0U, false, true), 0ULL,
                      0x524ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::MF));
  EXPECT_EQ(fx.cpu.pc, 0x524ULL);
  fx.ClearTrap();

  fx.sysregs.WriteCr0(fx.sysregs.Cr0() & ~prism::kX86Cr0Ne);
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FWAIT, 0U, 0U, false, true), 0ULL,
                      0x526ULL, 1ULL);
  EXPECT_FALSE(fx.cpu.trap_pending);
  fx.sysregs.WriteCr0(fx.sysregs.Cr0() | prism::kX86Cr0Ne);

  // EMMS via x87_exec clears ftw_abridged.
  fx.sysregs.Fpu().WriteMmx(0U, 0x1234ULL);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0xFFU);
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::EMMS, 0U, 0U, false, false), 0ULL,
                      0x527ULL, 1ULL);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0x00U);

  // ARITH_MEM, ARITH_INT, ARITH_REG, and FNSTENV/FLDENV.
  fx.sysregs.Fpu().Reset();
  const double two = 2.0;
  const int16_t three = 3;
  fx.WriteBytes(kMem + 0x300ULL, &two, 8U);
  fx.WriteBytes(kMem + 0x310ULL, &three, 2U);
  prism::X87Push(fx.sysregs.Fpu(), MakeF80FromDouble(5.0));
  fx.helpers.x87_exec(&fx.cpu,
                      prism::PackX86X87Arg(X86X87Op::ARITH_MEM,
                                           static_cast<uint8_t>(X87ArithOp::ADD), 8U, false, true),
                      kMem + 0x300ULL, 0x528ULL, 1ULL);
  fx.helpers.x87_exec(&fx.cpu,
                      prism::PackX86X87Arg(X86X87Op::ARITH_INT,
                                           static_cast<uint8_t>(X87ArithOp::MUL), 2U, false, true),
                      kMem + 0x310ULL, 0x529ULL, 1ULL);
  EXPECT_DOUBLE_EQ(F80AsDouble(fx.sysregs.Fpu().ConstSt(0U)), 21.0);
  prism::X87Push(fx.sysregs.Fpu(), MakeF80FromDouble(1.0));
  fx.helpers.x87_exec(
      &fx.cpu,
      prism::PackX86X87Arg(X86X87Op::ARITH_REG, static_cast<uint8_t>(X87ArithOp::SUB),
                           prism::PackX87RegArithSub(1U, 0U, true), false, true),
      0ULL, 0x52AULL, 1ULL);
  EXPECT_DOUBLE_EQ(F80AsDouble(fx.sysregs.Fpu().ConstSt(0U)), 20.0);

  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FNSTENV, 0U, 28U, false, false),
                      kMem + 0x320ULL, 0x52BULL, 1ULL);
  fx.sysregs.Fpu().fip = 0ULL;
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FLDENV, 0U, 28U, false, false),
                      kMem + 0x320ULL, 0x52CULL, 1ULL);
  EXPECT_EQ(fx.sysregs.Fpu().fip, 0x52AULL);

  // Unmasked #P (FCW.PM = 0): FSTP and FISTP still store rounded value, pop, and set PE|ES|B.
  fx.sysregs.Fpu().Reset();
  fx.sysregs.Fpu().fcw = static_cast<uint16_t>(prism::kX86DefaultFcw & ~0x0020U);  // Unmask PM.
  const Float80 one_plus_2neg30{prism::softfp::kF80IntBit | (uint64_t{1} << 33),
                                prism::softfp::kF80ExpBias};
  prism::X87Push(fx.sysregs.Fpu(), one_plus_2neg30);
  const uint8_t top_before_fstp = fx.sysregs.Fpu().Top();
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FSTP_MEM, 0U, 4U, false, false),
                      kMem + 0x340ULL, 0x52DULL, 1ULL);
  uint32_t fstp_bits = 0U;
  fx.ReadBytes(kMem + 0x340ULL, &fstp_bits, 4U);
  EXPECT_EQ(fstp_bits, F32Bits(1.0f));
  EXPECT_EQ(fx.sysregs.Fpu().Top(), static_cast<uint8_t>((top_before_fstp + 1U) & 7U));
  EXPECT_EQ(fx.sysregs.Fpu().fsw & (prism::kX86FswPe | prism::kX86FswEs | prism::kX86FswBusy),
            prism::kX86FswPe | prism::kX86FswEs | prism::kX86FswBusy);

  fx.sysregs.Fpu().Reset();
  fx.sysregs.Fpu().fcw = static_cast<uint16_t>(prism::kX86DefaultFcw & ~0x0020U);  // Unmask PM.
  prism::X87Push(fx.sysregs.Fpu(), MakeF80FromDouble(3.75));
  const uint8_t top_before_fistp = fx.sysregs.Fpu().Top();
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FISTP_MEM, 0U, 4U, false, false),
                      kMem + 0x344ULL, 0x52EULL, 1ULL);
  int32_t fistp_val = 0;
  fx.ReadBytes(kMem + 0x344ULL, &fistp_val, 4U);
  EXPECT_EQ(fistp_val, 4);
  EXPECT_EQ(fx.sysregs.Fpu().Top(), static_cast<uint8_t>((top_before_fistp + 1U) & 7U));
  EXPECT_EQ(fx.sysregs.Fpu().fsw & (prism::kX86FswPe | prism::kX86FswEs | prism::kX86FswBusy),
            prism::kX86FswPe | prism::kX86FswEs | prism::kX86FswBusy);

  // Empty-stack masked FISTP/FBSTP: faulting `#PF` leaves `fsw` untouched, and
  // succeeding FBSTP writes exact BCD indefinite `0xFF_FF_C0_00_00_00_00_00_00_00`.
  fx.sysregs.Fpu().Reset();
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FISTP_MEM, 0U, 4U, false, false),
                      0x1'1000ULL, 0x52FULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::PF));
  EXPECT_EQ(fx.sysregs.Fpu().fsw, 0U);
  fx.ClearTrap();

  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FBSTP_MEM, 0U, 10U, false, false),
                      0x1'1000ULL, 0x530ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::PF));
  EXPECT_EQ(fx.sysregs.Fpu().fsw, 0U);
  fx.ClearTrap();

  uint8_t bcd_indef[10]{};
  std::memset(bcd_indef, 0x55, sizeof(bcd_indef));
  fx.WriteBytes(kMem + 0x350ULL, bcd_indef, sizeof(bcd_indef));
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FBSTP_MEM, 0U, 10U, false, false),
                      kMem + 0x350ULL, 0x531ULL, 1ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  fx.ReadBytes(kMem + 0x350ULL, bcd_indef, sizeof(bcd_indef));
  for (size_t i = 0U; i < 7U; ++i) {
    EXPECT_EQ(bcd_indef[i], 0x00U);
  }
  EXPECT_EQ(bcd_indef[7], 0xC0U);
  EXPECT_EQ(bcd_indef[8], 0xFFU);
  EXPECT_EQ(bcd_indef[9], 0xFFU);
  EXPECT_EQ(fx.sysregs.Fpu().fsw & (prism::kX86FswIe | prism::kX86FswSf | prism::kX86FswC1),
            prism::kX86FswIe | prism::kX86FswSf);

  // Succeeding FNSAVE / FRSTOR round-trip.
  fx.sysregs.Fpu().Reset();
  prism::X87Push(fx.sysregs.Fpu(), MakeF80FromDouble(6.25));
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FNSAVE, 0U, 108U, false, false),
                      kMem + 0x100ULL, 0x528ULL, 1ULL);
  EXPECT_EQ(fx.sysregs.Fpu().ftw_abridged, 0U);
  fx.helpers.x87_exec(&fx.cpu, prism::PackX86X87Arg(X86X87Op::FRSTOR, 0U, 108U, false, false),
                      kMem + 0x100ULL, 0x52CULL, 1ULL);
  EXPECT_DOUBLE_EQ(F80AsDouble(fx.sysregs.Fpu().ConstSt(0U)), 6.25);

  // FXSAVE64 / FXRSTOR64 exact 512-byte layout & round-trip.
  constexpr uint64_t kFxBuf = 0x1'0400ULL;
  fx.sysregs.Fpu().fop = 0x035DU;
  fx.sysregs.Fpu().fip = 0x0000'1234'5678'9ABCU;
  fx.sysregs.Fpu().fdp = 0x0000'FEDC'BA98'7654ULL;
  prism::X86Mxcsr(fx.cpu) = 0x9F80ULL;
  fx.cpu.vreg_lo[15] = 0xAABB'CCDD'EEFF'0011ULL;
  fx.cpu.vreg_hi[15] = 0x2233'4455'6677'8899ULL;
  const X86FpuState orig_fpu = fx.sysregs.Fpu();

  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::FXSAVE, true, false),
                            kFxBuf, 0x600ULL, 1ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  uint8_t fx_img[512]{};
  fx.ReadBytes(kFxBuf, fx_img, sizeof(fx_img));
  uint32_t mxcsr_mask = 0U;
  std::memcpy(&mxcsr_mask, fx_img + 28, 4U);
  EXPECT_EQ(mxcsr_mask, 0x0000'FFFFU);
  uint64_t saved_fip = 0ULL;
  std::memcpy(&saved_fip, fx_img + 8, 8U);
  EXPECT_EQ(saved_fip, orig_fpu.fip);
  EXPECT_EQ(fx_img[4], orig_fpu.ftw_abridged);

  // Clobber state and restore via FXRSTOR64.
  fx.sysregs.Fpu().Reset();
  prism::X86Mxcsr(fx.cpu) = prism::kX86DefaultMxcsr;
  fx.cpu.vreg_lo[15] = 0ULL;
  fx.cpu.vreg_hi[15] = 0ULL;
  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::FXRSTOR, true, false),
                            kFxBuf, 0x604ULL, 1ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(prism::X86Mxcsr(fx.cpu), 0x9F80ULL);
  EXPECT_EQ(fx.sysregs.Fpu().fop, orig_fpu.fop);
  EXPECT_EQ(fx.sysregs.Fpu().fip, orig_fpu.fip);
  EXPECT_EQ(fx.sysregs.Fpu().fdp, orig_fpu.fdp);
  EXPECT_EQ(fx.sysregs.Fpu().ConstSt(0U), orig_fpu.ConstSt(0U));
  EXPECT_EQ(fx.cpu.vreg_lo[15], 0xAABB'CCDD'EEFF'0011ULL);
  EXPECT_EQ(fx.cpu.vreg_hi[15], 0x2233'4455'6677'8899ULL);

  // Unaligned FXSAVE raises #GP(0).
  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::FXSAVE, true, false),
                            kFxBuf + 8ULL, 0x608ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  fx.ClearTrap();

  // Reserved MXCSR[31:16] raises #GP(0) on FXRSTOR and LDMXCSR without mutating state.
  const uint32_t bad_mxcsr = 0x0001'1F80U;
  fx.WriteBytes(kFxBuf + 24ULL, &bad_mxcsr, 4U);
  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::FXRSTOR, true, false),
                            kFxBuf, 0x60CULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  EXPECT_EQ(prism::X86Mxcsr(fx.cpu), 0x9F80ULL);
  fx.ClearTrap();

  fx.WriteBytes(kMem + 0x200ULL, &bad_mxcsr, 4U);
  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::LDMXCSR, false, false),
                            kMem + 0x200ULL, 0x610ULL, 1ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  EXPECT_EQ(prism::X86Mxcsr(fx.cpu), 0x9F80ULL);
  fx.ClearTrap();

  // Valid STMXCSR + LDMXCSR round-trip and HelperX86Crc32 wiring.
  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::STMXCSR, false, false),
                            kMem + 0x210ULL, 0x614ULL, 1ULL);
  uint32_t stored_mxcsr = 0U;
  fx.ReadBytes(kMem + 0x210ULL, &stored_mxcsr, 4U);
  EXPECT_EQ(stored_mxcsr, 0x9F80U);
  EXPECT_EQ(fx.helpers.crc32(&fx.cpu, 0xFFFF'FFFFULL, 0x31ULL, 1ULL, 0ULL),
            prism::X86Crc32(0xFFFF'FFFFU, 0x31ULL, 1U));

  // 32-bit FXSAVE/FXRSTOR layout stores FIP32+FCS and FDP32+FDS, ST(0..7) in logical order.
  fx.sysregs.Fpu().fcs = 0x0010U;
  fx.sysregs.Fpu().fds = 0x0018U;
  fx.helpers.fxsave_fxrstor(&fx.cpu, prism::PackX86FxStateArg(X86FxStateOp::FXSAVE, false, false),
                            kFxBuf, 0x618ULL, 1ULL);
  fx.ReadBytes(kFxBuf, fx_img, sizeof(fx_img));
  uint16_t saved_fcs = 0U;
  uint16_t saved_fds = 0U;
  std::memcpy(&saved_fcs, fx_img + 12, 2U);
  std::memcpy(&saved_fds, fx_img + 20, 2U);
  EXPECT_EQ(saved_fcs, 0x0010U);
  EXPECT_EQ(saved_fds, 0x0018U);
  EXPECT_EQ(prism::softfp::LoadFloat80(fx_img + 32), orig_fpu.ConstSt(0U));

  // CLTS: CPL 3 -> #GP(0); CPL 0 -> clears CR0.TS, zeroes exec_budget, calls on_flush_spec_vaddr.
  bool flushed_fp_only = false;
  fx.env.on_flush_spec_vaddr = [&](bool user_only, bool fp_only) {
    EXPECT_FALSE(user_only);
    flushed_fp_only = fp_only;
  };
  fx.sysregs.WriteCr0(fx.sysregs.Cr0() | prism::kX86Cr0Ts);
  fx.sysregs.SetCpl(3U);
  fx.helpers.clts(&fx.cpu, 0x700ULL, 1ULL, 0ULL, 0ULL);
  ASSERT_TRUE(fx.cpu.trap_pending);
  EXPECT_EQ(TrapVec(fx.cpu), static_cast<uint8_t>(prism::X86Exception::GP));
  EXPECT_NE(fx.sysregs.Cr0() & prism::kX86Cr0Ts, 0ULL);
  fx.ClearTrap();

  fx.sysregs.SetCpl(0U);
  fx.helpers.clts(&fx.cpu, 0x704ULL, 1ULL, 0ULL, 0ULL);
  ASSERT_FALSE(fx.cpu.trap_pending);
  EXPECT_EQ(fx.sysregs.Cr0() & prism::kX86Cr0Ts, 0ULL);
  EXPECT_EQ(fx.cpu.exec_budget, 0);
  EXPECT_TRUE(flushed_fp_only);
}

}  // namespace
