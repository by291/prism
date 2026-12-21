// =============================================================================
// tests/unit/test_a64_core.cpp — Unit Tests for AArch64 Core, SysRegs & Traps
// =============================================================================

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_fp_helpers.hpp"
#include "core/arch/aarch64/a64_gic_interface.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_simd_helpers.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"

namespace {

using prism::A64Cond;
using prism::A64Ec;
using prism::A64Fsc;
using prism::A64GicSysRegTarget;
using prism::A64SysRegBank;
using prism::A64TbSpecFlags;
using prism::CpuState;

namespace a64 = prism::a64;
namespace sys = prism::a64_sysreg;
namespace chg = prism::a64_sysreg_change;

TEST(A64CoreTest, EvalA64CondAndTbSpecFlagsPackUnpack) {
  // Check all 16 condition codes against representative NZCV bit patterns.
  constexpr uint64_t kZero = a64::kPstateZ;
  constexpr uint64_t kNeg = a64::kPstateN;
  constexpr uint64_t kCarry = a64::kPstateC;
  constexpr uint64_t kOvfl = a64::kPstateV;

  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::EQ, kZero));
  EXPECT_FALSE(prism::EvalA64Cond(A64Cond::NE, kZero));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::CS, kCarry));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::CC, 0ULL));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::MI, kNeg));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::PL, 0ULL));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::VS, kOvfl));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::VC, 0ULL));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::HI, kCarry));
  EXPECT_FALSE(prism::EvalA64Cond(A64Cond::HI, kCarry | kZero));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::LS, kZero));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::GE, kNeg | kOvfl));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::LT, kNeg));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::GT, 0ULL));
  EXPECT_FALSE(prism::EvalA64Cond(A64Cond::GT, kZero));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::LE, kZero));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::AL, 0ULL));
  EXPECT_TRUE(prism::EvalA64Cond(A64Cond::NV, 0ULL));

  A64TbSpecFlags f{};
  f.el = 1U;
  f.fp_en = true;
  f.sp_align_check = true;
  f.align_check = true;
  f.dze = true;
  f.uci = true;
  f.uct = true;
  f.tbi0_fetch = true;
  f.tbi1_fetch = false;
  f.pcrel = true;
  f.isa_profile = 7U;
  const A64TbSpecFlags rt = A64TbSpecFlags::Unpack(f.Pack());
  EXPECT_EQ(rt.el, f.el);
  EXPECT_EQ(rt.fp_en, f.fp_en);
  EXPECT_EQ(rt.sp_align_check, f.sp_align_check);
  EXPECT_EQ(rt.align_check, f.align_check);
  EXPECT_EQ(rt.dze, f.dze);
  EXPECT_EQ(rt.uci, f.uci);
  EXPECT_EQ(rt.uct, f.uct);
  EXPECT_EQ(rt.tbi0_fetch, f.tbi0_fetch);
  EXPECT_EQ(rt.tbi1_fetch, f.tbi1_fetch);
  EXPECT_EQ(rt.pcrel, f.pcrel);
  EXPECT_EQ(rt.isa_profile, f.isa_profile);
}

TEST(A64CoreTest, SysRegBankIdsPrivilegesDczidTimerAndGicDelegation) {
  class FakeGic final : public A64GicSysRegTarget {
   public:
    bool ReadIccSysReg(uint16_t key, uint64_t& val_out) noexcept override {
      last_read_key = key;
      val_out = reg_val;
      return true;
    }
    bool WriteIccSysReg(uint16_t key, uint64_t val) noexcept override {
      last_write_key = key;
      reg_val = val;
      return true;
    }
    uint16_t last_read_key = 0U;
    uint16_t last_write_key = 0U;
    uint64_t reg_val = 0x55ULL;
  };

  A64SysRegBank sysregs(/*cpu_id=*/3U);
  FakeGic gic;
  uint64_t fake_counter = 1000ULL;
  sysregs.SetCounterSource([&]() { return fake_counter; });
  sysregs.SetGicTarget(&gic);

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;

  // ID registers reflect Cortex-A57, CPU ID 3, LSE, CRC32, PAN, and GICv3.
  uint64_t val = 0ULL;
  ASSERT_TRUE(sysregs.Read(sys::kMpidrEl1, cpu, val));
  EXPECT_EQ(val, (uint64_t{1} << 31) | 3ULL);
  ASSERT_TRUE(sysregs.Read(sys::kIdAa64Pfr0El1, cpu, val));
  EXPECT_NE(val & (uint64_t{1} << 24), 0ULL);  // GICv3 present.
  ASSERT_TRUE(sysregs.Read(sys::kIdAa64Isar0El1, cpu, val));
  EXPECT_EQ((val >> 20) & 0xFULL, 2ULL);       // FEAT_LSE.
  EXPECT_EQ((val >> 16) & 0xFULL, 1ULL);       // FEAT_CRC32.
  ASSERT_TRUE(sysregs.Read(sys::kIdAa64Mmfr1El1, cpu, val));
  EXPECT_EQ((val >> 20) & 0xFULL, 1ULL);       // FEAT_PAN.

  // `DCZID_EL0` sets `DZP = 1` at EL0 when `SCTLR_EL1.DZE == 0` and clears it
  // once EL1 enables `DZE = 1`.
  ASSERT_TRUE(sysregs.Read(sys::kDczidEl0, cpu, val));
  EXPECT_EQ(val, 0x4ULL);

  prism::A64Pstate(cpu) = a64::kPstateEl0;
  ASSERT_TRUE(sysregs.Read(sys::kDczidEl0, cpu, val));
  EXPECT_EQ(val, 0x14ULL);                             // DZP=1 at EL0 without DZE.
  EXPECT_FALSE(sysregs.Read(sys::kSctlrEl1, cpu, val));
  EXPECT_FALSE(sysregs.Read(sys::kCtrEl0, cpu, val));  // UCT=0 traps EL0.

  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  auto wr = sysregs.Write(sys::kSctlrEl1, cpu, a64::kSctlrDze | a64::kSctlrUct | a64::kSctlrSpan);
  ASSERT_TRUE(wr.ok);
  EXPECT_NE(wr.change_flags & chg::kSpecFlagsChanged, 0U);

  prism::A64Pstate(cpu) = a64::kPstateEl0;
  ASSERT_TRUE(sysregs.Read(sys::kDczidEl0, cpu, val));
  EXPECT_EQ(val, 0x4ULL);  // DZP=0 now that DZE=1.
  ASSERT_TRUE(sysregs.Read(sys::kCtrEl0, cpu, val));
  EXPECT_NE(val, 0ULL);

  // Generic Timer virtual countdown & deadline tracking.
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  EXPECT_EQ(sysregs.NextEnabledTimerDeadline(), std::numeric_limits<uint64_t>::max());
  ASSERT_TRUE(sysregs.Write(sys::kCntvTvalEl0, cpu, 250ULL).ok);
  ASSERT_TRUE(sysregs.Write(sys::kCntvCtlEl0, cpu, a64::kTimerCtlEnable).ok);
  EXPECT_EQ(sysregs.NextEnabledTimerDeadline(), 1250ULL);
  EXPECT_FALSE(sysregs.TimerPendingVirtual());

  fake_counter = 1250ULL;
  EXPECT_TRUE(sysregs.TimerPendingVirtual());
  ASSERT_TRUE(sysregs.Read(sys::kCntvCtlEl0, cpu, val));
  EXPECT_NE(val & a64::kTimerCtlIstatus, 0ULL);

  // GICv3 `ICC_IAR1_EL1`, `ICC_PMR_EL1`, and `ICC_AP1R0_EL1` delegation.
  constexpr uint16_t kIccIar1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 0);
  constexpr uint16_t kIccPmrEl1 = prism::EncodeA64SysRegKey(3, 0, 4, 6, 0);
  constexpr uint16_t kIccAp1r0El1 = prism::EncodeA64SysRegKey(3, 0, 12, 9, 0);
  ASSERT_TRUE(sysregs.Read(kIccIar1El1, cpu, val));
  EXPECT_EQ(val, 0x55ULL);
  EXPECT_EQ(gic.last_read_key, kIccIar1El1);
  auto icc_wr = sysregs.Write(kIccPmrEl1, cpu, 0xF0ULL);
  ASSERT_TRUE(icc_wr.ok);
  EXPECT_NE(icc_wr.change_flags & chg::kIrqStateChanged, 0U);
  EXPECT_EQ(gic.last_write_key, kIccPmrEl1);
  ASSERT_TRUE(sysregs.Read(kIccAp1r0El1, cpu, val));
  EXPECT_EQ(val, 0xF0ULL);

  // Unimplemented ARMv8 ID-space registers (`op0=3, op1=0, CRn=0, CRm=1..7`)
  // must read as zero (RAZ) at EL1 and trap at EL0.
  constexpr uint16_t kIdAa64Mmfr3El1 = prism::EncodeA64SysRegKey(3, 0, 0, 7, 3);
  val = 0xDEADULL;
  ASSERT_TRUE(sysregs.Read(kIdAa64Mmfr3El1, cpu, val));
  EXPECT_EQ(val, 0ULL);
  prism::A64Pstate(cpu) = a64::kPstateEl0;
  EXPECT_FALSE(sysregs.Read(kIdAa64Mmfr3El1, cpu, val));
}

TEST(A64CoreTest, ExceptionDeliveryEretSpBankingSpanAndAsyncIrqEsrPreservation) {
  A64SysRegBank sysregs(0U);
  sysregs.SetVbarEl1ForTest(0xFFFF'0000'0000'8000ULL);
  sysregs.SetSpEl1Shadow(0xFFFF'0000'1000'0000ULL);

  CpuState cpu{};
  cpu.pc = 0x0000'0000'0040'0100ULL;
  prism::A64Pstate(cpu) = a64::kPstateEl0;  // EL0t with PAN=0.
  prism::A64Nzcv(cpu) = a64::kPstateN | a64::kPstateC;
  cpu.gpr[31] = 0x0000'7FFF'FFFF'0000ULL;   // Active SP_EL0.
  cpu.reservation_valid = true;

  // 1. Synchronous SVC from EL0 with `SCTLR_EL1.SPAN == 1` (reset default) must:
  //    - Vector to `VBAR_EL1 + 0x400`, save `ELR_EL1`/`SPSR_EL1`/`ESR_EL1`,
  //    - Swap `SP_EL0` <-> `SP_EL1`, preserve `PAN == 0` (since `SPAN == 1`),
  //    - Mask `DAIF` and clear `reservation_valid`.
  const auto svc_trap = prism::MakeA64SyncTrap(A64Ec::SVC_A64, /*iss=*/0x12U);
  EXPECT_TRUE(prism::DeliverA64Exception(cpu, sysregs, svc_trap));
  EXPECT_EQ(cpu.pc, 0xFFFF'0000'0000'8400ULL);
  EXPECT_EQ(a64::CurrentEl(prism::A64Pstate(cpu)), 1U);
  EXPECT_TRUE(a64::UsesSpElx(prism::A64Pstate(cpu)));
  EXPECT_EQ(prism::A64Pstate(cpu) & a64::kPstateDaifMask, a64::kPstateDaifMask);
  EXPECT_EQ(prism::A64Pstate(cpu) & a64::kPstatePan, 0ULL);  // SPAN=1 preserved old PAN=0.
  EXPECT_EQ(cpu.gpr[31], 0xFFFF'0000'1000'0000ULL);
  EXPECT_EQ(prism::A64SpEl0(cpu), 0x0000'7FFF'FFFF'0000ULL);
  EXPECT_EQ(sysregs.ElrEl1(), 0x0000'0000'0040'0100ULL);
  EXPECT_EQ(sysregs.SpsrEl1(), a64::kPstateEl0 | a64::kPstateN | a64::kPstateC);
  EXPECT_EQ(sysregs.EsrEl1(), prism::PackA64Esr(A64Ec::SVC_A64, 0x12U));
  EXPECT_FALSE(cpu.reservation_valid);

  // 2. Clear `SCTLR_EL1.SPAN = 0` and deliver an asynchronous IRQ while at EL1h:
  //    - Must vector to `VBAR_EL1 + 0x280`, force `PSTATE.PAN = 1`,
  //    - Must NOT clobber `ESR_EL1` from the earlier synchronous exception!
  ASSERT_TRUE(sysregs.Write(sys::kSctlrEl1, cpu, 0ULL).ok);
  const uint64_t prev_esr = sysregs.EsrEl1();
  cpu.pc = 0xFFFF'0000'0000'9000ULL;
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;  // PAN=0, IRQs unmasked.
  EXPECT_TRUE(prism::DeliverA64Exception(cpu, sysregs, prism::MakeA64IrqTrap(false)));
  EXPECT_EQ(cpu.pc, 0xFFFF'0000'0000'8280ULL);
  EXPECT_EQ(prism::A64Pstate(cpu) & a64::kPstatePan, a64::kPstatePan);  // SPAN=0 forced PAN=1.
  EXPECT_EQ(sysregs.EsrEl1(), prev_esr);  // Async IRQ leaves ESR_EL1 intact!

  // 3. `ERET` back to EL0 restores `EL0t`, `NZCV`, `SP_EL0`, and canonicalizes
  //    tagged `ELR_EL1` when `TCR_EL1.TBI0 == 1 && TBID0 == 0`.
  sysregs.SetTcrEl1ForTest(a64::kTcrTbi0);
  sysregs.SetElrEl1(0xAB00'0000'0040'0200ULL);
  sysregs.SetSpsrEl1(a64::kPstateEl0 | a64::kPstateZ | a64::kPstateV);
  EXPECT_TRUE(prism::ExecuteA64Eret(cpu, sysregs));
  EXPECT_EQ(a64::CurrentEl(prism::A64Pstate(cpu)), 0U);
  EXPECT_EQ(prism::A64Nzcv(cpu), a64::kPstateZ | a64::kPstateV);
  EXPECT_EQ(cpu.gpr[31], 0x0000'7FFF'FFFF'0000ULL);
  EXPECT_EQ(cpu.pc, 0x0000'0000'0040'0200ULL);  // TBI0 stripped top tag byte!

  // 4. Synchronous Data Abort from EL1 writes `FAR_EL1`.
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  const auto dabort =
      prism::MakeA64SyncTrap(A64Ec::DATA_ABORT_SAME, static_cast<uint32_t>(A64Fsc::ALIGNMENT),
                             /*far=*/0xAB00'0000'0000'1235ULL);
  (void)prism::DeliverA64Exception(cpu, sysregs, dabort);
  EXPECT_EQ(sysregs.FarEl1(), 0xAB00'0000'0000'1235ULL);
}

TEST(A64CoreTest, SoftFpArithmeticFmaNanPropagationFzRoundingAndConversions) {
  auto f32 = [](float v) { return std::bit_cast<uint32_t>(v); };
  auto f64 = [](double v) { return std::bit_cast<uint64_t>(v); };

  // Basic f32/f64 arithmetic, sqrt, and single-rounding FMA precision check.
  prism::A64FpState st{};
  EXPECT_EQ(prism::A64F32Add(f32(1.5f), f32(2.25f), st), f32(3.75f));
  EXPECT_EQ(prism::A64F32Sub(f32(5.0f), f32(8.5f), st), f32(-3.5f));
  EXPECT_EQ(prism::A64F32Mul(f32(-3.0f), f32(4.5f), st), f32(-13.5f));
  EXPECT_EQ(prism::A64F32Div(f32(7.0f), f32(2.0f), st), f32(3.5f));
  EXPECT_EQ(prism::A64F32Sqrt(f32(9.0f), st), f32(3.0f));
  EXPECT_EQ(prism::A64F64Add(f64(1.25), f64(2.5), st), f64(3.75));
  EXPECT_EQ(prism::A64F64Div(f64(1.0), f64(4.0), st), f64(0.25));
  EXPECT_EQ(prism::A64F64Sqrt(f64(2.0), st), f64(std::sqrt(2.0)));

  // Single-rounding FMA: `(1 + 2^-23) * (1 - 2^-23) - 1 = -2^-46` (non-zero!).
  const uint32_t one_plus = 0x3F80'0001U;
  const uint32_t one_minus = 0x3F7F'FFFEU;
  const uint32_t neg_one = f32(-1.0f);
  const uint32_t fma_res = prism::A64F32Fma(one_plus, one_minus, neg_one, st);
  EXPECT_EQ(fma_res,
            f32(std::fma(std::bit_cast<float>(one_plus), std::bit_cast<float>(one_minus), -1.0f)));

  // ARMv8 NaN payload propagation (`FPCR.DN == 0`) vs Default NaN (`FPCR.DN == 1`).
  const uint32_t snan = 0x7F80'0123U;
  const uint32_t qnan = 0x7FC0'0456U;
  st = {};
  EXPECT_EQ(prism::A64F32Add(qnan, snan, st), 0x7FC0'0123U);  // sNaN wins and is quieted.
  EXPECT_NE(st.fpsr & a64::kFpsrIoc, 0U);

  st = {};
  st.fpcr = a64::kFpcrDn;
  EXPECT_EQ(prism::A64F32Add(qnan, snan, st), 0x7FC0'0000U);  // Default NaN when DN=1.
  EXPECT_NE(st.fpsr & a64::kFpsrIoc, 0U);

  // `FPCR.FZ`: flush subnormal input to zero and raise `FPSR.IDC`.
  st = {};
  st.fpcr = a64::kFpcrFz;
  const uint32_t tiny_sub = 0x0000'0001U;
  EXPECT_EQ(prism::A64F32Add(tiny_sub, f32(0.0f), st), f32(0.0f));
  EXPECT_NE(st.fpsr & a64::kFpsrIdc, 0U);

  // `FMIN`/`FMINNM` and `FMAX`/`FMAXNM` NaN handling.
  st = {};
  EXPECT_EQ(prism::A64F32MinNm(qnan, f32(2.0f), st), f32(2.0f));
  EXPECT_EQ(prism::A64F32MaxNm(f32(-5.0f), qnan, st), f32(-5.0f));
  EXPECT_EQ(prism::A64F32Min(qnan, f32(2.0f), st), qnan);

  // `FRINT*` rounding modes (tie-even vs tie-away vs floor vs ceil).
  st = {};
  EXPECT_EQ(prism::A64F32RoundToInt(f32(2.5f), prism::A64FpRoundMode::TIE_EVEN, false, st),
            f32(2.0f));
  EXPECT_EQ(prism::A64F32RoundToInt(f32(2.5f), prism::A64FpRoundMode::TIE_AWAY, false, st),
            f32(3.0f));
  EXPECT_EQ(prism::A64F32RoundToInt(f32(-2.2f), prism::A64FpRoundMode::NEG_INF, false, st),
            f32(-3.0f));
  EXPECT_EQ(prism::A64F32RoundToInt(f32(2.2f), prism::A64FpRoundMode::POS_INF, false, st),
            f32(3.0f));

  // `FCMP` NZCV encodings (LT, EQ, GT, Unordered).
  st = {};
  EXPECT_EQ(prism::A64F64CompareNzcv(f64(1.0), f64(2.0), false, st), a64::kPstateN);
  EXPECT_EQ(prism::A64F64CompareNzcv(f64(2.0), f64(2.0), false, st), a64::kPstateZ | a64::kPstateC);
  EXPECT_EQ(prism::A64F64CompareNzcv(f64(3.0), f64(2.0), false, st), a64::kPstateC);
  EXPECT_EQ(prism::A64F64CompareNzcv(0x7FF8'0000'0000'0001ULL, f64(2.0), false, st),
            a64::kPstateC | a64::kPstateV);

  // `f16` <-> `f32`/`f64`, integer, and fixed-point conversions.
  st = {};
  const uint16_t h_one_half = prism::A64F32ToF16(f32(1.5f), st);
  EXPECT_EQ(h_one_half, 0x3E00U);
  EXPECT_EQ(prism::A64F16ToF32(h_one_half, st), f32(1.5f));
  EXPECT_EQ(prism::A64F16ToF64(h_one_half, st), f64(1.5));
  EXPECT_EQ(prism::A64F64ToF32(f64(3.5), st), f32(3.5f));
  EXPECT_EQ(prism::A64F32ToF64(f32(-6.25f), st), f64(-6.25));

  EXPECT_EQ(prism::A64IntToF32(static_cast<uint64_t>(-12), true, true, /*fbits=*/2U, st),
            f32(-3.0f));
  EXPECT_EQ(
      prism::A64F64ToInt(f64(3.75), false, true, /*fbits=*/2U, prism::A64FpRoundMode::ZERO, st),
      15ULL);
  EXPECT_EQ(prism::A64F32ToInt(f32(1e30f), true, false, 0U, prism::A64FpRoundMode::ZERO, st),
            0x7FFF'FFFFULL);
  EXPECT_EQ(prism::A64F32ToInt(qnan, true, true, 0U, prism::A64FpRoundMode::ZERO, st), 0ULL);
}

TEST(A64CoreTest, HardFloatFastPathMatchesSoftFpAndPreservesMinNormalUnderflow) {
  auto f32 = [](float v) { return std::bit_cast<uint32_t>(v); };
  auto f64 = [](double v) { return std::bit_cast<uint64_t>(v); };

  // Compare `IXC == 1` (hardfloat fast path) against `IXC == 0` (pure SoftFP)
  // across normal f32/f64 arithmetic and edge fallbacks (`OFC`, `UFC`, `DZC`, `IOC`).
  {
    prism::A64FpState sf{};
    prism::A64FpState hf{};
    hf.fpsr = a64::kFpsrIxc;

    EXPECT_EQ(prism::A64F64Add(f64(1.25), f64(-0.75), hf),
              prism::A64F64Add(f64(1.25), f64(-0.75), sf));
    EXPECT_EQ(prism::A64F64Sub(f64(3.5), f64(1.25), hf), prism::A64F64Sub(f64(3.5), f64(1.25), sf));
    EXPECT_EQ(prism::A64F64Mul(f64(1.3333333333333333), f64(2.718281828459045), hf),
              prism::A64F64Mul(f64(1.3333333333333333), f64(2.718281828459045), sf));
    EXPECT_EQ(prism::A64F64Div(f64(1.0), f64(3.0), hf), prism::A64F64Div(f64(1.0), f64(3.0), sf));
    EXPECT_EQ(prism::A64F64Sqrt(f64(2.0), hf), prism::A64F64Sqrt(f64(2.0), sf));
    EXPECT_EQ(prism::A64F64Fma(f64(1.5), f64(2.25), f64(-0.125), hf),
              prism::A64F64Fma(f64(1.5), f64(2.25), f64(-0.125), sf));
    EXPECT_EQ(prism::A64F32Div(f32(1.0f), f32(3.0f), hf),
              prism::A64F32Div(f32(1.0f), f32(3.0f), sf));
    EXPECT_EQ(prism::A64F32Sqrt(f32(3.0f), hf), prism::A64F32Sqrt(f32(3.0f), sf));
    EXPECT_EQ(prism::A64F32Fma(f32(1.5f), f32(2.25f), f32(-0.125f), hf),
              prism::A64F32Fma(f32(1.5f), f32(2.25f), f32(-0.125f), sf));
    EXPECT_EQ(hf.fpsr, a64::kFpsrIxc);
  }

  // Exact `res == min_normal` underflow witness under ARMv8 BEFORE_ROUNDING:
  // `(2^53 - 2) * 2^-1074 * (0.5 * (1 + 2^-52))` has exact magnitude `< min_normal_f64`
  // yet rounds UP under RNE to `min_normal_f64`. Even with `FPSR.IXC == 1`, the
  // hardfloat guard must fall back to SoftFP and raise `FPSR.UFC`.
  {
    constexpr uint64_t kA = 0x001F'FFFF'FFFF'FFFEULL;  // (2^53 - 2) * 2^-1074 (normal)
    constexpr uint64_t kB = 0x3FE0'0000'0000'0001ULL;  // 0.5 * (1 + 2^-52) (normal)
    constexpr uint64_t kMinNormalF64 = 0x0010'0000'0000'0000ULL;

    prism::A64FpState hf{};
    hf.fpsr = a64::kFpsrIxc;
    EXPECT_EQ(prism::A64F64Mul(kA, kB, hf), kMinNormalF64);
    EXPECT_NE(hf.fpsr & a64::kFpsrUfc, 0U);
  }

  // Overflow, div-by-zero, invalid, and `FZ == 1` still raise exact flags when `IXC == 1`.
  {
    prism::A64FpState hf{};
    hf.fpsr = a64::kFpsrIxc;
    (void)prism::A64F64Mul(0x7FEF'FFFF'FFFF'FFFFULL, f64(2.0), hf);
    EXPECT_NE(hf.fpsr & a64::kFpsrOfc, 0U);

    hf.fpsr = a64::kFpsrIxc;
    (void)prism::A64F64Div(f64(1.0), f64(0.0), hf);
    EXPECT_NE(hf.fpsr & a64::kFpsrDzc, 0U);

    hf.fpsr = a64::kFpsrIxc;
    (void)prism::A64F64Sqrt(f64(-2.0), hf);
    EXPECT_NE(hf.fpsr & a64::kFpsrIoc, 0U);

    hf.fpcr = a64::kFpcrFz;
    hf.fpsr = a64::kFpsrIxc;
    EXPECT_EQ(prism::A64F32Add(0x0000'0001U, f32(0.0f), hf), f32(0.0f));
    EXPECT_NE(hf.fpsr & a64::kFpsrIdc, 0U);
  }
}

TEST(A64CoreTest, Crc32IeeeAndCastagnoliStandardCheckValues) {
  // Standard ASCII "123456789" check values:
  //   IEEE 802.3 CRC32  = 0xCBF43926
  //   Castagnoli CRC32C = 0xE3069283
  constexpr char kMsg[] = "123456789";
  uint32_t ieee = 0xFFFF'FFFFU;
  uint32_t cast = 0xFFFF'FFFFU;
  for (size_t i = 0; i < 9; ++i) {
    ieee = prism::A64Crc32(ieee, static_cast<uint8_t>(kMsg[i]), 1U, false);
    cast = prism::A64Crc32(cast, static_cast<uint8_t>(kMsg[i]), 1U, true);
  }
  EXPECT_EQ(~ieee, 0xCBF4'3926U);
  EXPECT_EQ(~cast, 0xE306'9283U);

  // Multi-byte (`8B + 1B`) must match byte-by-byte identically.
  uint64_t first8 = 0ULL;
  std::memcpy(&first8, kMsg, 8U);
  uint32_t ieee_fast = prism::A64Crc32(0xFFFF'FFFFU, first8, 8U, false);
  ieee_fast = prism::A64Crc32(ieee_fast, static_cast<uint8_t>(kMsg[8]), 1U, false);
  EXPECT_EQ(~ieee_fast, 0xCBF4'3926U);
}

TEST(A64CoreTest, AsimdNeonVectorOpsAndStructureLdSt) {
  constexpr prism::Addr kBase = 0x4000'0000ULL;
  prism::AddressSpace bus(kBase, 0x10000U);

  prism::SoftTlb tlb;
  prism::A64SysRegBank sysregs(0U);
  prism::A64Mmu mmu(bus, tlb);
  prism::A64RuntimeEnv env{};
  env.sysregs = &sysregs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &bus;

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  cpu.machine_ptr = &env;

  // 1. `DUP V0.4S, W1` (`01001110 00000100 000011 00001 00000` = 0x4E040C20).
  cpu.gpr[1] = 0x0000'000AU;
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::COPY), 0x4E04'0C20U,
                           0x1000U, 1U);
  EXPECT_EQ(cpu.vreg_lo[0], 0x0000'000A'0000'000AULL);
  EXPECT_EQ(cpu.vreg_hi[0], 0x0000'000A'0000'000AULL);

  // 2. `ADD V2.4S, V0.4S, V1.4S` (`01001110 101 00001 100001 00000 00010` = 0x4EA18402).
  cpu.vreg_lo[1] = 0x0000'0002'0000'0001ULL;
  cpu.vreg_hi[1] = 0x0000'0004'0000'0003ULL;
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::THREE_SAME),
                           0x4EA1'8402U, 0x1004U, 1U);
  EXPECT_EQ(cpu.vreg_lo[2], 0x0000'000C'0000'000BULL);
  EXPECT_EQ(cpu.vreg_hi[2], 0x0000'000E'0000'000DULL);

  // 3. `ADDV S3, V2.4S` (`01001110 10110001 101110 00010 00011` = 0x4EB1B843): 11+12+13+14 = 50.
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::ACROSS_LANES),
                           0x4EB1'B843U, 0x1008U, 1U);
  EXPECT_EQ(cpu.vreg_lo[3], 50ULL);
  EXPECT_EQ(cpu.vreg_hi[3], 0ULL);

  // 4. `FADD V4.4S, V5.4S, V6.4S` (`01001110 001 00110 110101 00101 00100` = 0x4E26D4A4).
  auto pack2f = [](float a, float b) {
    return static_cast<uint64_t>(std::bit_cast<uint32_t>(a)) |
           (static_cast<uint64_t>(std::bit_cast<uint32_t>(b)) << 32);
  };
  cpu.vreg_lo[5] = pack2f(1.5f, 2.5f);
  cpu.vreg_hi[5] = pack2f(3.5f, 4.5f);
  cpu.vreg_lo[6] = pack2f(0.5f, -0.5f);
  cpu.vreg_hi[6] = pack2f(1.5f, 5.5f);
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::THREE_SAME),
                           0x4E26'D4A4U, 0x100CU, 1U);
  EXPECT_EQ(cpu.vreg_lo[4], pack2f(2.0f, 2.0f));
  EXPECT_EQ(cpu.vreg_hi[4], pack2f(5.0f, 10.0f));

  // 5. `ST1 {V2.4S}, [X10], #16` (`01 001100 100 11111 0111 10 01010 00010` = 0x4C9F7942)
  //    followed by `LD1 {V7.4S}, [X11]` (`01 001100 010 00000 0111 10 01011 00111` = 0x4C407967).
  cpu.gpr[10] = kBase + 0x100U;
  cpu.gpr[11] = kBase + 0x100U;
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::LDST_MULTI),
                           0x4C9F'7942U, 0x1010U, 1U);
  EXPECT_EQ(cpu.gpr[10], kBase + 0x110U);
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::LDST_MULTI),
                           0x4C40'7967U, 0x1014U, 1U);
  EXPECT_EQ(cpu.vreg_lo[7], cpu.vreg_lo[2]);
  EXPECT_EQ(cpu.vreg_hi[7], cpu.vreg_hi[2]);

  // 6. `LD1R {V8.4S}, [X11]` (`01 001101 010 00000 1100 10 01011 01000` = 0x4D40C968):
  //    Replicates lane 0 (`11`) across all four 32-bit lanes!
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::LDST_SINGLE),
                           0x4D40'C968U, 0x1018U, 1U);
  EXPECT_EQ(cpu.vreg_lo[8], 0x0000'000B'0000'000BULL);
  EXPECT_EQ(cpu.vreg_hi[8], 0x0000'000B'0000'000BULL);

  // 7. Regression: scalar AdvSIMD shift-by-immediate `USHR D31, D31, #32`
  //    (`0x7F6007FF`, where `immh = 0b1100` sets bit 21 and must NOT collide
  //    with `simd_scalar_three_same` in `A64SimdGroup::SCALAR_OPS`).
  cpu.vreg_lo[31] = 0x1234'5678'9ABC'DEF0ULL;
  cpu.vreg_hi[31] = 0xFFFF'FFFF'FFFF'FFFFULL;
  cpu.trap_pending = false;
  prism::HelperA64SimdExec(&cpu, static_cast<uint64_t>(prism::A64SimdGroup::SCALAR_OPS),
                           0x7F60'07FFU, 0x101CU, 1U);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.vreg_lo[31], 0x0000'0000'1234'5678ULL);
  EXPECT_EQ(cpu.vreg_hi[31], 0ULL);
}

TEST(A64CoreTest, RuntimeHelpersMrsMsrSysDcZvaPsciAndLse) {
  constexpr prism::Addr kBase = 0x4000'0000ULL;
  prism::AddressSpace bus(kBase, 0x10000U);
  uint8_t* ram = bus.DramHostPtr(kBase, 0x10000U);
  ASSERT_NE(ram, nullptr);
  std::memset(ram, 0xAAU, 0x10000U);

  prism::SoftTlb tlb;
  prism::A64SysRegBank sysregs(0U);
  prism::A64Mmu mmu(bus, tlb);
  prism::A64RuntimeEnv env{};
  env.sysregs = &sysregs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &bus;

  bool psci_called = false;
  env.psci_handler = [&](CpuState& c, uint32_t imm16, bool is_smc) {
    psci_called = (imm16 == 0U && !is_smc && c.gpr[0] == 0x8400'0000ULL);
    c.gpr[0] = 0x0001'0001ULL;  // PSCI 1.1 version reply.
    return true;
  };

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  cpu.machine_ptr = &env;

  // `MSR VBAR_EL1, X0` + `MRS X1, VBAR_EL1`.
  prism::HelperA64Msr(&cpu, sys::kVbarEl1, 0xFFFF'0000'0001'0000ULL, 1U, 0x1000U);
  prism::HelperA64Mrs(&cpu, sys::kVbarEl1, /*rd=*/1U | (1ULL << 16), 0x1004U, 0U);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.gpr[1], 0xFFFF'0000'0001'0000ULL);

  // `DC ZVA` zeroes 64 bytes aligned down from `kBase + 0x85`.
  prism::HelperA64DcZva(&cpu, kBase + 0x85ULL, 1U, 0x1008U, 0U);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(ram[0x7FU], 0xAAU);
  for (size_t i = 0x80U; i < 0xC0U; ++i) {
    EXPECT_EQ(ram[i], 0U);
  }
  EXPECT_EQ(ram[0xC0U], 0xAAU);

  // `AT S1E1R` (`op1=0, CRn=7, CRm=8, op2=0`) with MMU off returns flat PA + `F=0`.
  const uint16_t at_s1e1r = prism::EncodeA64SysRegKey(1, 0, 7, 8, 0);
  prism::HelperA64Sys(&cpu, at_s1e1r, kBase + 0x200ULL, 1U, 0x100CU);
  EXPECT_EQ(sysregs.ParEl1() & 1ULL, 0ULL);
  EXPECT_EQ(sysregs.ParEl1() & 0x0000'FFFF'FFFF'F000ULL, kBase);

  // `HVC #0` routed through `psci_handler` without trapping.
  cpu.gpr[0] = 0x8400'0000ULL;
  prism::HelperA64SvcHvcSmc(&cpu, (1ULL << 16) | 0ULL, 1U, 0x1010U, 0U);
  EXPECT_TRUE(psci_called);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.gpr[0], 0x0001'0001ULL);

  // `LDADD X2, X3, [X4]` (`11 111000 00 1 00010 0 000 00 00100 00011` = 0xF8220083).
  uint64_t init = 100ULL;
  std::memcpy(ram + 0x200U, &init, sizeof(init));
  cpu.gpr[2] = 23ULL;
  cpu.gpr[4] = kBase + 0x200U;
  prism::HelperA64LseAtomic(&cpu, cpu.gpr[4], 0xF822'0083U, 0x1014U, 1U);
  EXPECT_EQ(cpu.gpr[3], 100ULL);
  uint64_t updated = 0ULL;
  std::memcpy(&updated, ram + 0x200U, sizeof(updated));
  EXPECT_EQ(updated, 123ULL);

  // `TLBI VMALLE1IS` (`op1=0, CRn=8, CRm=3, op2=0`) fires `on_broadcast_tlb_flush`.
  bool tlb_bcast_called = false;
  env.on_broadcast_tlb_flush = [&](uint8_t scope, uint64_t /*va*/, bool /*asid*/) {
    tlb_bcast_called = (scope == 0U);
  };
  const uint16_t tlbi_vmalle1is = prism::EncodeA64SysRegKey(1, 0, 8, 3, 0);
  prism::HelperA64Sys(&cpu, tlbi_vmalle1is, 0ULL, 1U, 0x1018U);
  EXPECT_TRUE(tlb_bcast_called);
}

TEST(A64CoreTest, ScopedCpacrFpenAndTtbr0FlushFlagsAndLowHalfSoftTlb) {
  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  A64SysRegBank sysregs{0U};

  // 1. `CPACR_EL1.FPEN` transitioning `0b00 -> 0b01` changes EL1 FP enable,
  //    so it must return `kSpecFlagsChanged`.
  const auto r1 = sysregs.Write(sys::kCpacrEl1, cpu, 1ULL << a64::kCpacrFpenShift);
  ASSERT_TRUE(r1.ok);
  EXPECT_EQ(r1.change_flags, prism::a64_sysreg_change::kSpecFlagsChanged);

  // 2. Linux lazy FP context switches toggle `0b01 <-> 0b11`, leaving EL1 FP
  //    enabled (`true -> true`) and changing only EL0; must return
  //    `kSpecFlagsChangedUser` (preserving EL1 kernel cache & direct chains).
  const auto r2 = sysregs.Write(sys::kCpacrEl1, cpu, 3ULL << a64::kCpacrFpenShift);
  ASSERT_TRUE(r2.ok);
  EXPECT_EQ(r2.change_flags, prism::a64_sysreg_change::kSpecFlagsChangedUser);

  const auto r3 = sysregs.Write(sys::kCpacrEl1, cpu, 1ULL << a64::kCpacrFpenShift);
  ASSERT_TRUE(r3.ok);
  EXPECT_EQ(r3.change_flags, prism::a64_sysreg_change::kSpecFlagsChangedUser);

  // 3. Writing a new `TTBR0_EL1` or toggling `TCR_EL1.EPD0` (bit 7) returns
  //    `kTlbFlushTtbr0` (low-half scoped), whereas changing a `TTBR1` field
  //    such as `TCR_EL1.T1SZ` (bits [21:16]) returns `kTlbFlushAll`.
  const auto r4 = sysregs.Write(sys::kTtbr0El1, cpu, 0x4000'1000ULL);
  ASSERT_TRUE(r4.ok);
  EXPECT_EQ(r4.change_flags, prism::a64_sysreg_change::kTlbFlushTtbr0);

  const auto r5 = sysregs.Write(sys::kTcrEl1, cpu, 1ULL << 7);  // Toggle `EPD0`.
  ASSERT_TRUE(r5.ok);
  EXPECT_EQ(r5.change_flags, prism::a64_sysreg_change::kTlbFlushTtbr0);

  const auto r6 = sysregs.Write(sys::kTcrEl1, cpu, (1ULL << 7) | (16ULL << 16));  // Change `T1SZ`.
  ASSERT_TRUE(r6.ok);
  EXPECT_EQ(r6.change_flags, prism::a64_sysreg_change::kTlbFlushAll);

  // 3b. Writing `TTBR1_EL1` with a new `BADDR` returns `kTlbFlushAll`, but an
  //     ASID-only update (`[63:48]`, as done by Linux `cpu_do_switch_mm`) is a
  //     no-op when `TCR_EL1.A1 == 0` and `kTlbFlushNonGlobal` when `A1 == 1`.
  const auto t1_init = sysregs.Write(sys::kTtbr1El1, cpu, 0x0001'0000'4000'2000ULL);
  ASSERT_TRUE(t1_init.ok);
  EXPECT_EQ(t1_init.change_flags, prism::a64_sysreg_change::kTlbFlushAll);

  const auto t1_asid_a0 = sysregs.Write(sys::kTtbr1El1, cpu, 0x0002'0000'4000'2000ULL);
  ASSERT_TRUE(t1_asid_a0.ok);
  EXPECT_EQ(t1_asid_a0.change_flags, prism::a64_sysreg_change::kNone);

  ASSERT_TRUE(sysregs.Write(sys::kTcrEl1, cpu, (1ULL << 22) | (16ULL << 16)).ok);  // `A1 = 1`.
  const auto t1_asid_a1 = sysregs.Write(sys::kTtbr1El1, cpu, 0x0003'0000'4000'2000ULL);
  ASSERT_TRUE(t1_asid_a1.ok);
  EXPECT_EQ(t1_asid_a1.change_flags, prism::a64_sysreg_change::kTlbFlushNonGlobal);

  // 4. `SoftTlb::FlushLowHalf()` clears low-half slots in `USER` and
  //    `SUPERVISOR` while preserving high-half (`TTBR1_EL1`) entries even when
  //    marked non-global (`is_global == false`, as under KPTI).
  prism::SoftTlb tlb;
  uint8_t dummy_page[4096]{};
  const uint64_t kLowVa = 0x0000'0000'0040'1000ULL;
  const uint64_t kHighVa = 0xFFFF'8000'8000'2000ULL;
  tlb.InstallTagsInBank(prism::TlbBank::USER, kLowVa, dummy_page, prism::SoftTlb::kTagRead,
                        /*is_global=*/false);
  tlb.InstallTagsInBank(prism::TlbBank::KERNEL, kLowVa, dummy_page, prism::SoftTlb::kTagRead,
                        /*is_global=*/false);
  tlb.InstallTagsInBank(prism::TlbBank::KERNEL, kHighVa, dummy_page, prism::SoftTlb::kTagRead,
                        /*is_global=*/false);

  tlb.FlushLowHalf();
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::USER, kLowVa).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::KERNEL, kLowVa).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::KERNEL, kHighVa).read_tag, kHighVa);
}

TEST(A64CoreTest, DebugUnitMdscrMaskLocksBreakpointAndWatchpointDecoding) {
  A64SysRegBank sysregs(0U);
  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;

  // 1. `MDSCR_EL1` write mask retains `SS[0]`, `TDCC[12]`, `KDE[13]`, `MDE[15]`
  //    (`0xB001`) while keeping `HDE[14]` and unimplemented bits 0, returning `kDebug`.
  const auto wr_mdscr = sysregs.Write(sys::kMdscrEl1, cpu, 0xFFFF'FFFFULL);
  ASSERT_TRUE(wr_mdscr.ok);
  EXPECT_EQ(wr_mdscr.change_flags, chg::kDebug);
  EXPECT_EQ(sysregs.MdscrEl1(), 0x0000'B001ULL);
  EXPECT_TRUE(sysregs.DebugUnit().SoftStepEnabled());
  EXPECT_TRUE(sysregs.DebugUnit().KdeEnabled());
  EXPECT_TRUE(sysregs.DebugUnit().MdeEnabled());

  // 2. `DebugExceptionsEnabled`: EL0 ignores `PSTATE.D` & `KDE`; EL1 requires
  //    `KDE == 1 && PSTATE.D == 0`; `OSLK` / `DLK` suppress all ELs.
  EXPECT_TRUE(sysregs.DebugUnit().DebugExceptionsEnabled(0U, a64::kPstateEl0 | a64::kPstateD));
  EXPECT_TRUE(sysregs.DebugUnit().DebugExceptionsEnabled(1U, a64::kPstateEl1));
  EXPECT_FALSE(sysregs.DebugUnit().DebugExceptionsEnabled(1U, a64::kPstateEl1 | a64::kPstateD));

  // Clear `KDE` (keep `MDE | SS`): EL0 still enabled, EL1 disabled.
  ASSERT_TRUE(sysregs.Write(sys::kMdscrEl1, cpu, prism::kA64MdscrMde | prism::kA64MdscrSs).ok);
  EXPECT_TRUE(sysregs.DebugUnit().DebugExceptionsEnabled(0U, a64::kPstateEl0 | a64::kPstateD));
  EXPECT_FALSE(sysregs.DebugUnit().DebugExceptionsEnabled(1U, a64::kPstateEl1));

  // `OSLAR_EL1` bit 0 -> `OSLSR_EL1.OSLK` (bit 1) gates ALL debug exceptions.
  const auto wr_oslar = sysregs.Write(sys::kOslarEl1, cpu, 1ULL);
  ASSERT_TRUE(wr_oslar.ok);
  EXPECT_EQ(wr_oslar.change_flags, chg::kDebug);
  EXPECT_FALSE(sysregs.DebugUnit().DebugExceptionsEnabled(0U, a64::kPstateEl0));
  EXPECT_FALSE(sysregs.DebugUnit().NeedsSingleStepOnPage(0x1000ULL, a64::kPstateEl0, 0ULL));
  ASSERT_TRUE(sysregs.Write(sys::kOslarEl1, cpu, 0ULL).ok);

  // `OSDLR_EL1.DLK` (bit 0) also gates ALL debug exceptions.
  const auto wr_osdlr = sysregs.Write(sys::kOsdlrEl1, cpu, 1ULL);
  ASSERT_TRUE(wr_osdlr.ok);
  EXPECT_EQ(wr_osdlr.change_flags, chg::kDebug);
  EXPECT_FALSE(sysregs.DebugUnit().DebugExceptionsEnabled(0U, a64::kPstateEl0));
  ASSERT_TRUE(sysregs.Write(sys::kOsdlrEl1, cpu, 0ULL).ok);

  // 3. `DBGBVR/BCR` decoding (`E`, `BT`, `BAS`, `PMC`, TBI canonicalization,
  //    and `NeedsSingleStepOnPage` ignoring `PSTATE.D` while respecting `KDE`).
  ASSERT_TRUE(sysregs.Write(sys::kMdscrEl1, cpu, prism::kA64MdscrMde | prism::kA64MdscrKde).ok);
  constexpr uint64_t kBpAddr = 0x0000'0000'4000'3010ULL;
  ASSERT_EQ(sysregs.Write(sys::DbgBvrEl1(0U), cpu, kBpAddr).change_flags, chg::kDebug);

  // Non-zero `BT` (`BT = 1`) must be disabled; `BAS == 0` must be disabled.
  const uint64_t bcr_bad_bt = 1ULL | (3ULL << 1) | (0xFULL << 5) | (1ULL << 20);
  ASSERT_TRUE(sysregs.Write(sys::DbgBcrEl1(0U), cpu, bcr_bad_bt).ok);
  EXPECT_FALSE(sysregs.DebugUnit().BpSlotAt(0U).enabled);

  const uint64_t bcr_zero_bas = 1ULL | (3ULL << 1);
  ASSERT_TRUE(sysregs.Write(sys::DbgBcrEl1(0U), cpu, bcr_zero_bas).ok);
  EXPECT_FALSE(sysregs.DebugUnit().BpSlotAt(0U).enabled);

  // EL0-only (`PMC = 0b10`), `BAS = 0xF`, `BT = 0`, `E = 1`.
  const uint64_t bcr_el0 = 1ULL | (2ULL << 1) | (0xFULL << 5);
  ASSERT_TRUE(sysregs.Write(sys::DbgBcrEl1(0U), cpu, bcr_el0).ok);
  EXPECT_TRUE(sysregs.DebugUnit().BpSlotAt(0U).enabled);
  EXPECT_TRUE(sysregs.DebugUnit().MatchExec(kBpAddr, 0U, a64::kPstateEl0, 0ULL));
  EXPECT_FALSE(sysregs.DebugUnit().MatchExec(kBpAddr, 1U, a64::kPstateEl1, 0ULL));

  // TBI0 enabled (`TBID0 = 0`): tagged PC matches untagged `DBGBVR`.
  const uint64_t tagged_pc = 0xAB00'0000'4000'3010ULL;
  EXPECT_FALSE(sysregs.DebugUnit().MatchExec(tagged_pc, 0U, a64::kPstateEl0, 0ULL));
  EXPECT_TRUE(sysregs.DebugUnit().MatchExec(tagged_pc, 0U, a64::kPstateEl0, a64::kTcrTbi0));
  EXPECT_FALSE(sysregs.DebugUnit().MatchExec(tagged_pc, 0U, a64::kPstateEl0,
                                             a64::kTcrTbi0 | a64::kTcrTbid0));

  // EL1-only (`PMC = 0b01`): `NeedsSingleStepOnPage` returns `true` even with
  // `PSTATE.D == 1` (while `MatchExec` respects `PSTATE.D == 1`).
  const uint64_t bcr_el1 = 1ULL | (1ULL << 1) | (0xFULL << 5);
  ASSERT_TRUE(sysregs.Write(sys::DbgBcrEl1(0U), cpu, bcr_el1).ok);
  EXPECT_TRUE(sysregs.DebugUnit().NeedsSingleStepOnPage(kBpAddr + 0x100ULL,
                                                        a64::kPstateEl1 | a64::kPstateD, 0ULL));
  EXPECT_FALSE(sysregs.DebugUnit().MatchExec(kBpAddr, 1U, a64::kPstateEl1 | a64::kPstateD, 0ULL));
  EXPECT_TRUE(sysregs.DebugUnit().MatchExec(kBpAddr, 1U, a64::kPstateEl1, 0ULL));

  // 4. `DBGWVR/WCR` decoding: `BAS`, `MASK == 1..2` reserved (disabled),
  //    `MASK == 3..31` power-of-2 range, LSE RMW (`is_read && is_write`), and
  //    TBI canonicalization preserving raw tagged VA in `matched_raw_va`.
  constexpr uint64_t kWpBase = 0x0000'0000'4002'0000ULL;
  ASSERT_EQ(sysregs.Write(sys::DbgWvrEl1(0U), cpu, kWpBase).change_flags, chg::kDebug);

  // Reserved `MASK = 1` and `MASK = 2` MUST be disabled!
  const uint64_t wcr_mask1 = 1ULL | (3ULL << 1) | (3ULL << 3) | (0xFFULL << 5) | (1ULL << 24);
  ASSERT_TRUE(sysregs.Write(sys::DbgWcrEl1(0U), cpu, wcr_mask1).ok);
  EXPECT_FALSE(sysregs.DebugUnit().WpSlotAt(0U).enabled);

  const uint64_t wcr_mask2 = 1ULL | (3ULL << 1) | (3ULL << 3) | (0xFFULL << 5) | (2ULL << 24);
  ASSERT_TRUE(sysregs.Write(sys::DbgWcrEl1(0U), cpu, wcr_mask2).ok);
  EXPECT_FALSE(sysregs.DebugUnit().WpSlotAt(0U).enabled);

  // Linked watchpoints (`WT` bit 20 == 1) MUST be disabled!
  const uint64_t wcr_wt_linked = 1ULL | (3ULL << 1) | (3ULL << 3) | (0xFFULL << 5) | (1ULL << 20);
  ASSERT_TRUE(sysregs.Write(sys::DbgWcrEl1(0U), cpu, wcr_wt_linked).ok);
  EXPECT_FALSE(sysregs.DebugUnit().WpSlotAt(0U).enabled);

  // `MASK = 0` with `BAS = 0` disabled; `BAS = 0x10` (byte 4 only), `LSC = 01` (load-only).
  const uint64_t wcr_bas0 = 1ULL | (3ULL << 1) | (1ULL << 3);
  ASSERT_TRUE(sysregs.Write(sys::DbgWcrEl1(0U), cpu, wcr_bas0).ok);
  EXPECT_FALSE(sysregs.DebugUnit().WpSlotAt(0U).enabled);

  const uint64_t wcr_byte4_load = 1ULL | (2ULL << 1) | (1ULL << 3) | (0x10ULL << 5);
  ASSERT_TRUE(sysregs.Write(sys::DbgWcrEl1(0U), cpu, wcr_byte4_load).ok);
  EXPECT_TRUE(sysregs.DebugUnit().WpSlotAt(0U).enabled);

  prism::Addr raw_hit = 0ULL;
  // 4-byte load to bytes [0..3] misses byte 4.
  EXPECT_FALSE(
      sysregs.DebugUnit().MatchData(kWpBase, 4U, true, false, 0U, a64::kPstateEl0, 0ULL, raw_hit));
  // 8-byte store misses `LSC = 01` (load-only).
  EXPECT_FALSE(
      sysregs.DebugUnit().MatchData(kWpBase, 8U, false, true, 0U, a64::kPstateEl0, 0ULL, raw_hit));
  // 8-byte LSE RMW (`is_read = true, is_write = true`) with TBI tag hits byte 4
  // and preserves raw top-byte tag `0xCD` in `raw_hit`!
  const uint64_t tagged_wp_va = 0xCD00'0000'4002'0000ULL;
  EXPECT_TRUE(sysregs.DebugUnit().MatchData(tagged_wp_va, 8U, true, true, 0U, a64::kPstateEl0,
                                            a64::kTcrTbi0, raw_hit));
  EXPECT_EQ(raw_hit, tagged_wp_va + 4ULL);

  // Power-of-2 `MASK = 31` (2 GiB aligned window, `BAS` ignored) without overflow.
  const uint64_t wcr_mask31 = 1ULL | (3ULL << 1) | (2ULL << 3) | (31ULL << 24);
  ASSERT_TRUE(sysregs.Write(sys::DbgWcrEl1(0U), cpu, wcr_mask31).ok);
  EXPECT_TRUE(sysregs.DebugUnit().WpSlotAt(0U).enabled);
  EXPECT_TRUE(sysregs.DebugUnit().HasDataWatchOnPage(0x7FFF'F000ULL, 0U, 0ULL));
  EXPECT_FALSE(sysregs.DebugUnit().HasDataWatchOnPage(0x8000'0000ULL, 0U, 0ULL));
  EXPECT_TRUE(sysregs.DebugUnit().MatchData(0x7FFF'FFF8ULL, 8U, false, true, 0U, a64::kPstateEl0,
                                            0ULL, raw_hit));
  EXPECT_EQ(raw_hit, 0x7FFF'FFF8ULL);
}

TEST(A64CoreTest, DeliverExceptionSvcSoftStepClearsSpsrSsAndWatchpointWritesFar) {
  A64SysRegBank sysregs(0U);
  sysregs.SetVbarEl1ForTest(0xFFFF'0000'0000'8000ULL);
  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  ASSERT_TRUE(sysregs.Write(sys::kMdscrEl1, cpu, prism::kA64MdscrSs).ok);

  // 1. `SVC` from EL0 while `MDSCR_EL1.SS == 1 && PSTATE.SS == 1` clears `SPSR_EL1.SS`.
  cpu.pc = 0x0040'0104ULL;
  prism::A64Pstate(cpu) = a64::kPstateEl0 | a64::kPstateSs;
  (void)prism::DeliverA64Exception(cpu, sysregs, prism::MakeA64SyncTrap(A64Ec::SVC_A64, 0x7U));
  EXPECT_EQ(sysregs.SpsrEl1() & a64::kPstateSs, 0ULL);

  // 2. Synchronous `DATA_ABORT_LOWER` while `PSTATE.SS == 1` preserves `SPSR_EL1.SS = 1`.
  cpu.pc = 0x0040'0108ULL;
  prism::A64Pstate(cpu) = a64::kPstateEl0 | a64::kPstateSs;
  (void)prism::DeliverA64Exception(
      cpu, sysregs,
      prism::MakeA64SyncTrap(A64Ec::DATA_ABORT_LOWER, static_cast<uint32_t>(A64Fsc::TRANSLATION_L3),
                             0x0000'DEAD'0000ULL));
  EXPECT_NE(sysregs.SpsrEl1() & a64::kPstateSs, 0ULL);

  // 3. `WATCHPOINT_LOWER` and `WATCHPOINT_SAME` both write `FAR_EL1`.
  cpu.pc = 0x0040'010CULL;
  prism::A64Pstate(cpu) = a64::kPstateEl0;
  (void)prism::DeliverA64Exception(
      cpu, sysregs,
      prism::MakeA64SyncTrap(A64Ec::WATCHPOINT_LOWER,
                             prism::kA64DebugIssFsc | prism::kA64DataAbortWnr,
                             0xAB00'0000'0010'0004ULL));
  EXPECT_EQ(sysregs.FarEl1(), 0xAB00'0000'0010'0004ULL);

  cpu.pc = 0xFFFF'0000'0000'9000ULL;
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  (void)prism::DeliverA64Exception(
      cpu, sysregs,
      prism::MakeA64SyncTrap(A64Ec::WATCHPOINT_SAME, prism::kA64DebugIssFsc,
                             0xFFFF'0000'0002'0008ULL));
  EXPECT_EQ(sysregs.FarEl1(), 0xFFFF'0000'0002'0008ULL);
}

TEST(A64CoreTest, HostGdbWatchpointBeatsGuestDebugOnTbiAndLseAtomics) {
  constexpr prism::Addr kDramBase = 0x4000'0000ULL;
  constexpr prism::Addr kWatchPa = kDramBase + 0x2'0000ULL;
  prism::AddressSpace bus(kDramBase, 0x4'0000U);
  prism::SoftTlb tlb;
  A64SysRegBank sysregs(0U);
  prism::A64Mmu mmu(bus, tlb);

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  sysregs.SetTcrEl1ForTest(a64::kTcrTbi0);
  ASSERT_TRUE(sysregs.Write(sys::kMdscrEl1, cpu, prism::kA64MdscrMde).ok);
  ASSERT_TRUE(sysregs.Write(sys::DbgWvrEl1(0U), cpu, kWatchPa).ok);
  // Guest `DBGWCR0`: EL0 (`PAC = 10`), load+store (`LSC = 11`), `BAS = 0xFF`.
  ASSERT_TRUE(
      sysregs.Write(sys::DbgWcrEl1(0U), cpu, 1ULL | (2ULL << 1) | (3ULL << 3) | (0xFFULL << 5)).ok);
  prism::A64Pstate(cpu) = a64::kPstateEl0;

  // 1. Host GDB write watchpoint on canonical untagged `kWatchPa` MUST beat
  //    Guest `DBGWVR0` even when accessed via a TBI-tagged VA (`0xAB00...`)!
  const std::vector<prism::Watchpoint> write_wps = {
      prism::Watchpoint{.addr = kWatchPa, .len = 8U, .type = prism::WatchpointType::WRITE},
  };
  mmu.SetWatchpoints(&write_wps);
  const prism::Addr tagged_va = 0xAB00'0000'0000'0000ULL | kWatchPa;
  prism::WatchpointHit hit{};
  EXPECT_FALSE(
      mmu.Store(cpu, sysregs, tagged_va, prism::MemWidth::U64, 0x1234ULL, false, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.type, prism::WatchpointType::WRITE);
  EXPECT_EQ(hit.addr, kWatchPa);

  // 2. Host GDB read watchpoint (`Z3`) MUST beat Guest `LSC=01` load watchpoint
  //    on BOTH `FEAT_LSE` `AtomicLseRmw` (`LDADD`) and `AtomicLseCas` (`CAS`)!
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  ASSERT_TRUE(
      sysregs.Write(sys::DbgWcrEl1(0U), cpu, 1ULL | (2ULL << 1) | (1ULL << 3) | (0xFFULL << 5)).ok);
  prism::A64Pstate(cpu) = a64::kPstateEl0;

  const std::vector<prism::Watchpoint> read_wps = {
      prism::Watchpoint{.addr = kWatchPa, .len = 8U, .type = prism::WatchpointType::READ},
  };
  mmu.SetWatchpoints(&read_wps);

  cpu.debug_exit_pending = false;
  cpu.trap_pending = false;
  hit = {};
  uint64_t old_val = 0ULL;
  EXPECT_FALSE(mmu.AtomicLseRmw(cpu, sysregs, kWatchPa, 8U, prism::A64LseOp::ADD, 1ULL, old_val,
                                nullptr, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.type, prism::WatchpointType::READ);
  EXPECT_EQ(hit.addr, kWatchPa);

  cpu.debug_exit_pending = false;
  cpu.trap_pending = false;
  hit = {};
  uint64_t old_lo = 0ULL;
  uint64_t old_hi = 0ULL;
  EXPECT_FALSE(mmu.AtomicLseCas(cpu, sysregs, kWatchPa, 8U, 0ULL, 0ULL, 1ULL, 0ULL, old_lo, old_hi,
                                nullptr, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.type, prism::WatchpointType::READ);
  EXPECT_EQ(hit.addr, kWatchPa);
}

}  // namespace
