// =============================================================================
// tests/unit/test_a64_core.cpp — Unit Tests for AArch64 Core, SysRegs & Traps
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_gic_interface.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/cpu/cpu_state.hpp"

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
  cpu.pstate = a64::kPstateEl1 | a64::kPstateSpSel;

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

  cpu.pstate = a64::kPstateEl0;
  ASSERT_TRUE(sysregs.Read(sys::kDczidEl0, cpu, val));
  EXPECT_EQ(val, 0x14ULL);                             // DZP=1 at EL0 without DZE.
  EXPECT_FALSE(sysregs.Read(sys::kSctlrEl1, cpu, val));
  EXPECT_FALSE(sysregs.Read(sys::kCtrEl0, cpu, val));  // UCT=0 traps EL0.

  cpu.pstate = a64::kPstateEl1 | a64::kPstateSpSel;
  auto wr = sysregs.Write(sys::kSctlrEl1, cpu, a64::kSctlrDze | a64::kSctlrUct | a64::kSctlrSpan);
  ASSERT_TRUE(wr.ok);
  EXPECT_NE(wr.change_flags & chg::kSpecFlagsChanged, 0U);

  cpu.pstate = a64::kPstateEl0;
  ASSERT_TRUE(sysregs.Read(sys::kDczidEl0, cpu, val));
  EXPECT_EQ(val, 0x4ULL);  // DZP=0 now that DZE=1.
  ASSERT_TRUE(sysregs.Read(sys::kCtrEl0, cpu, val));
  EXPECT_NE(val, 0ULL);

  // Generic Timer virtual countdown & deadline tracking.
  cpu.pstate = a64::kPstateEl1 | a64::kPstateSpSel;
  EXPECT_EQ(sysregs.NextEnabledTimerDeadline(), std::numeric_limits<uint64_t>::max());
  ASSERT_TRUE(sysregs.Write(sys::kCntvTvalEl0, cpu, 250ULL).ok);
  ASSERT_TRUE(sysregs.Write(sys::kCntvCtlEl0, cpu, a64::kTimerCtlEnable).ok);
  EXPECT_EQ(sysregs.NextEnabledTimerDeadline(), 1250ULL);
  EXPECT_FALSE(sysregs.TimerPendingVirtual());

  fake_counter = 1250ULL;
  EXPECT_TRUE(sysregs.TimerPendingVirtual());
  ASSERT_TRUE(sysregs.Read(sys::kCntvCtlEl0, cpu, val));
  EXPECT_NE(val & a64::kTimerCtlIstatus, 0ULL);

  // GICv3 `ICC_IAR1_EL1` delegation (`op0=3, op1=0, CRn=12, CRm=12, op2=0`).
  constexpr uint16_t kIccIar1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 0);
  ASSERT_TRUE(sysregs.Read(kIccIar1El1, cpu, val));
  EXPECT_EQ(val, 0x55ULL);
  EXPECT_EQ(gic.last_read_key, kIccIar1El1);
  ASSERT_TRUE(sysregs.Write(kIccIar1El1, cpu, 0x77ULL).ok);
  EXPECT_EQ(gic.reg_val, 0x77ULL);
}

TEST(A64CoreTest, ExceptionDeliveryEretSpBankingSpanAndAsyncIrqEsrPreservation) {
  A64SysRegBank sysregs(0U);
  sysregs.SetVbarEl1ForTest(0xFFFF'0000'0000'8000ULL);
  sysregs.SetSpEl1Shadow(0xFFFF'0000'1000'0000ULL);

  CpuState cpu{};
  cpu.pc = 0x0000'0000'0040'0100ULL;
  cpu.pstate = a64::kPstateEl0;            // EL0t with PAN=0.
  cpu.nzcv = a64::kPstateN | a64::kPstateC;
  cpu.gpr[31] = 0x0000'7FFF'FFFF'0000ULL;  // Active SP_EL0.
  cpu.reservation_valid = true;

  // 1. Synchronous SVC from EL0 with `SCTLR_EL1.SPAN == 1` (reset default) must:
  //    - Vector to `VBAR_EL1 + 0x400`, save `ELR_EL1`/`SPSR_EL1`/`ESR_EL1`,
  //    - Swap `SP_EL0` <-> `SP_EL1`, preserve `PAN == 0` (since `SPAN == 1`),
  //    - Mask `DAIF` and clear `reservation_valid`.
  const auto svc_trap = prism::MakeA64SyncTrap(A64Ec::SVC_A64, /*iss=*/0x12U);
  EXPECT_TRUE(prism::DeliverA64Exception(cpu, sysregs, svc_trap));
  EXPECT_EQ(cpu.pc, 0xFFFF'0000'0000'8400ULL);
  EXPECT_EQ(a64::CurrentEl(cpu.pstate), 1U);
  EXPECT_TRUE(a64::UsesSpElx(cpu.pstate));
  EXPECT_EQ(cpu.pstate & a64::kPstateDaifMask, a64::kPstateDaifMask);
  EXPECT_EQ(cpu.pstate & a64::kPstatePan, 0ULL);  // SPAN=1 preserved old PAN=0.
  EXPECT_EQ(cpu.gpr[31], 0xFFFF'0000'1000'0000ULL);
  EXPECT_EQ(sysregs.SpEl0Shadow(), 0x0000'7FFF'FFFF'0000ULL);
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
  cpu.pstate = a64::kPstateEl1 | a64::kPstateSpSel;  // PAN=0, IRQs unmasked.
  EXPECT_TRUE(prism::DeliverA64Exception(cpu, sysregs, prism::MakeA64IrqTrap(false)));
  EXPECT_EQ(cpu.pc, 0xFFFF'0000'0000'8280ULL);
  EXPECT_EQ(cpu.pstate & a64::kPstatePan, a64::kPstatePan);  // SPAN=0 forced PAN=1.
  EXPECT_EQ(sysregs.EsrEl1(), prev_esr);                     // Async IRQ leaves ESR_EL1 intact!

  // 3. `ERET` back to EL0 restores `EL0t`, `NZCV`, `SP_EL0`, and canonicalizes
  //    tagged `ELR_EL1` when `TCR_EL1.TBI0 == 1 && TBID0 == 0`.
  sysregs.SetTcrEl1ForTest(a64::kTcrTbi0);
  sysregs.SetElrEl1(0xAB00'0000'0040'0200ULL);
  sysregs.SetSpsrEl1(a64::kPstateEl0 | a64::kPstateZ | a64::kPstateV);
  EXPECT_TRUE(prism::ExecuteA64Eret(cpu, sysregs));
  EXPECT_EQ(a64::CurrentEl(cpu.pstate), 0U);
  EXPECT_EQ(cpu.nzcv, a64::kPstateZ | a64::kPstateV);
  EXPECT_EQ(cpu.gpr[31], 0x0000'7FFF'FFFF'0000ULL);
  EXPECT_EQ(cpu.pc, 0x0000'0000'0040'0200ULL);  // TBI0 stripped top tag byte!

  // 4. Synchronous Data Abort from EL1 writes `FAR_EL1`.
  cpu.pstate = a64::kPstateEl1 | a64::kPstateSpSel;
  const auto dabort =
      prism::MakeA64SyncTrap(A64Ec::DATA_ABORT_SAME, static_cast<uint32_t>(A64Fsc::ALIGNMENT),
                             /*far=*/0xAB00'0000'0000'1235ULL);
  (void)prism::DeliverA64Exception(cpu, sysregs, dabort);
  EXPECT_EQ(sysregs.FarEl1(), 0xAB00'0000'0000'1235ULL);
}

}  // namespace
