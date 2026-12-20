// =============================================================================
// tests/unit/test_x86_core.cpp — Unit Tests for x86_64 Flags, APIC & SysRegs
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"

namespace {

using prism::CpuState;
using prism::X86ApicTarget;
using prism::X86CcOp;
using prism::X86CpuFeatures;
using prism::X86DescTable;
using prism::X86Exception;
using prism::X86ExecMode;
using prism::X86Seg;
using prism::X86SegDesc;
using prism::X86SysRegBank;
using prism::X86TbSpecFlags;

namespace chg = prism::x86_sysreg_change;
namespace segf = prism::x86_seg_flag;

class FakeApic final : public X86ApicTarget {
 public:
  uint8_t ReadTpr() const noexcept override { return tpr_; }
  void WriteTpr(uint8_t tpr) noexcept override { tpr_ = tpr; }
  uint64_t ReadApicBase() const noexcept override { return apic_base_; }
  void WriteApicBase(uint64_t val) noexcept override { apic_base_ = val; }
  uint64_t ReadTscDeadline() const noexcept override { return tsc_deadline_; }
  void WriteTscDeadline(uint64_t deadline) noexcept override { tsc_deadline_ = deadline; }
  bool AcknowledgePendingVector(uint8_t& vector_out) noexcept override {
    if (!irq_pending_) {
      return false;
    }
    vector_out = pending_vec_;
    irq_pending_ = false;
    return true;
  }
  bool HasPendingInterrupt(bool if_enabled) const noexcept override {
    return if_enabled && irq_pending_;
  }
  bool HasPendingNmi() const noexcept override { return nmi_pending_; }
  void ConsumePendingNmi() noexcept override { nmi_pending_ = false; }
  uint64_t TimerDeadline() const noexcept override { return tsc_deadline_; }

  uint8_t tpr_ = 0U;
  uint64_t apic_base_ = 0x0000'0000'FEE0'0900ULL;
  uint64_t tsc_deadline_ = std::numeric_limits<uint64_t>::max();
  bool irq_pending_ = false;
  uint8_t pending_vec_ = 0x20U;
  bool nmi_pending_ = false;
};

constexpr uint64_t kCf = prism::kX86RflagsCf;
constexpr uint64_t kPf = prism::kX86RflagsPf;
constexpr uint64_t kAf = prism::kX86RflagsAf;
constexpr uint64_t kZf = prism::kX86RflagsZf;
constexpr uint64_t kSf = prism::kX86RflagsSf;
constexpr uint64_t kOf = prism::kX86RflagsOf;

TEST(X86FlagsTest, ArithmeticShiftIncDecAdcSbbAndAll16Conditions) {
  // Trap packing helper round-trip check shared by MMU and Trap units.
  const uint64_t pf_code =
      prism::PackX86TrapCode(static_cast<uint8_t>(X86Exception::PF), true, 0x15U);
  EXPECT_EQ(prism::UnpackX86TrapVector(pf_code), 14U);
  EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(pf_code));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(pf_code), 0x15U);
  const auto pf_trap = prism::MakeX86Exception(X86Exception::PF, true, 0x15U, 0xDEAD'BEEFULL);
  EXPECT_FALSE(pf_trap.is_interrupt);
  EXPECT_EQ(pf_trap.code, pf_code);
  EXPECT_EQ(pf_trap.tval, 0xDEAD'BEEFULL);
  const auto ud_trap = prism::MakeX86Exception(X86Exception::UD);
  EXPECT_EQ(prism::UnpackX86TrapVector(ud_trap.code), 6U);
  EXPECT_FALSE(prism::UnpackX86TrapHasErrorCode(ud_trap.code));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(ud_trap.code), 0U);

  // ADD across 8/16/32/64-bit boundary cases.
  // 0x7F + 0x01 = 0x80: OF=1, SF=1, AF=1, PF=0 (1 bit set), CF=0, ZF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADD8, 0x80ULL, 0x7FULL, 0x01ULL), kOf | kSf | kAf);
  // 0xFF + 0x01 = 0x00: CF=1, PF=1 (0 bits even), AF=1, ZF=1, SF=0, OF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADD8, 0x00ULL, 0xFFULL, 0x01ULL),
            kCf | kPf | kAf | kZf);
  // 0x7FFF + 1 = 0x8000: OF=1, SF=1, AF=1, PF=1 (low byte 0x00 even).
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADD16, 0x8000ULL, 0x7FFFULL, 0x0001ULL),
            kOf | kSf | kAf | kPf);
  // 0x7FFFFFFF + 1 = 0x80000000.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADD32, 0x8000'0000ULL, 0x7FFF'FFFFULL, 1ULL),
            kOf | kSf | kAf | kPf);
  // UINT64_MAX + 1 = 0.
  constexpr uint64_t kMax64 = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t kSign64 = uint64_t{1} << 63;
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADD64, 0ULL, kMax64, 1ULL), kCf | kPf | kAf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADD64, kSign64, kSign64 - 1ULL, 1ULL),
            kOf | kSf | kAf | kPf);

  // SUB across 8/16/32/64-bit boundary cases.
  // 0x80 - 1 = 0x7F: OF=1, AF=1, PF=0 (7 bits odd), SF=0, ZF=0, CF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SUB8, 0x7FULL, 0x80ULL, 1ULL), kOf | kAf);
  // 0x00 - 1 = 0xFF: CF=1, PF=1 (8 bits even), AF=1, SF=1, ZF=0, OF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SUB8, 0xFFULL, 0x00ULL, 1ULL), kCf | kPf | kAf | kSf);
  // 0x8000 - 1 = 0x7FFF: OF=1, AF=1, PF=1 (0xFF even).
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SUB16, 0x7FFFULL, 0x8000ULL, 1ULL), kOf | kAf | kPf);
  // 0x80000000 - 1 = 0x7FFFFFFF.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SUB32, 0x7FFF'FFFFULL, 0x8000'0000ULL, 1ULL),
            kOf | kAf | kPf);
  // INT64_MIN - 1 = INT64_MAX: OF=1, AF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SUB64, kSign64 - 1ULL, kSign64, 1ULL),
            kOf | kAf | kPf);
  // 5 - 5 = 0: ZF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SUB64, 0ULL, 5ULL, 5ULL), kZf | kPf);

  // LOGIC clears CF, OF, AF and computes ZF, SF, PF.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::LOGIC8, 0x80ULL, 0xFFULL, 0x80ULL), kSf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::LOGIC16, 0x0000ULL, 0ULL, 0ULL), kZf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::LOGIC32, 0x8000'0003ULL, 0ULL, 0ULL), kSf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::LOGIC64, kSign64, kSign64, kSign64), kSf | kPf);

  // INC/DEC MUST preserve prior CF passed in src2 & kX86RflagsCf.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::INC8, 0x80ULL, 0x7FULL, kCf), kCf | kOf | kSf | kAf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::INC8, 0x00ULL, 0xFFULL, 0ULL), kPf | kAf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::INC8, 0x00ULL, 0xFFULL, kCf), kCf | kPf | kAf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::INC16, 0x8000ULL, 0x7FFFULL, kCf),
            kCf | kOf | kSf | kAf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::INC32, 0x8000'0000ULL, 0x7FFF'FFFFULL, 0ULL),
            kOf | kSf | kAf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::INC64, kSign64, kSign64 - 1ULL, kCf),
            kCf | kOf | kSf | kAf | kPf);

  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::DEC8, 0x7FULL, 0x80ULL, kCf), kCf | kOf | kAf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::DEC8, 0xFFULL, 0x00ULL, 0ULL), kPf | kAf | kSf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::DEC16, 0x7FFFULL, 0x8000ULL, kCf),
            kCf | kOf | kAf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::DEC32, 0x7FFF'FFFFULL, 0x8000'0000ULL, 0ULL),
            kOf | kAf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::DEC64, kSign64 - 1ULL, kSign64, kCf),
            kCf | kOf | kAf | kPf);

  // ADC32/ADC64 handle UINT64_MAX + carry_in = 1 without 64-bit wraparound bugs.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADC64, 0ULL, kMax64, 1ULL), kCf | kPf | kAf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADC64, kMax64, kMax64, 1ULL), kCf | kPf | kAf | kSf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADC64, kSign64, kSign64 - 1ULL, 1ULL),
            kOf | kSf | kAf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADC64, 0ULL, 0ULL, 1ULL), kCf | kPf | kAf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::ADC32, 0ULL, 0xFFFF'FFFFULL, 1ULL),
            kCf | kPf | kAf | kZf);

  // SBB32/SBB64 handle borrow-in edge cases accurately.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SBB64, 0ULL, 0ULL, 1ULL), kCf | kPf | kAf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SBB64, kMax64, 0ULL, 1ULL), kCf | kPf | kAf | kSf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SBB64, kSign64 - 1ULL, kSign64, 1ULL),
            kOf | kAf | kPf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SBB64, kMax64, 5ULL, 1ULL), kCf | kPf | kAf | kSf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SBB64, 0ULL, kSign64, 1ULL), kOf | kAf | kPf | kZf);
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SBB32, 0ULL, 0ULL, 1ULL), kCf | kPf | kAf | kZf);

  // SHL/SHR/SAR MSB/LSB carry and count == 1 OF rules across widths.
  // SHL8 0x80 << 1 = 0x00: CF=1, OF=MSB(0)^CF(1)=1, ZF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHL8, 0x00ULL, 0x80ULL, 1ULL), kCf | kOf | kZf | kPf);
  // SHL8 0xC0 << 1 = 0x80: CF=1, OF=1^1=0, SF=1, PF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHL8, 0x80ULL, 0xC0ULL, 1ULL), kCf | kSf);
  // SHL8 with count > width (9): CF=0, ZF=1, PF=1, OF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHL8, 0x00ULL, 0xFFULL, 9ULL), kZf | kPf);
  // SHL64 0x8000... << 1 = 0: CF=1, OF=1, ZF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHL64, 0ULL, kSign64, 1ULL), kCf | kOf | kZf | kPf);

  // SHR8 0x81 >> 1 = 0x40: CF=1, OF=MSB(0x81)=1, PF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHR8, 0x40ULL, 0x81ULL, 1ULL), kCf | kOf);
  // SHR16 0x0001 >> 1 = 0: CF=1, OF=0, ZF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHR16, 0ULL, 1ULL, 1ULL), kCf | kZf | kPf);
  // SHR64 0x8000...0001 >> 1 = 0x4000...0000: CF=1, OF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SHR64, uint64_t{1} << 62, kSign64 | 1ULL, 1ULL),
            kCf | kOf | kPf);

  // SAR8 0x81 >> 1 = 0xC0: CF=1, OF=0, SF=1, PF=1.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SAR8, 0xC0ULL, 0x81ULL, 1ULL), kCf | kSf | kPf);
  // SAR8 0x80 >> 12 = 0xFF (count > width saturates CF to sign bit).
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SAR8, 0xFFULL, 0x80ULL, 12ULL), kCf | kSf | kPf);
  // SAR64 0x0000...0002 >> 1 = 1: CF=0, OF=0, PF=0.
  EXPECT_EQ(prism::ComputeX86CcFlags(X86CcOp::SAR64, 1ULL, 2ULL, 1ULL), 0ULL);

  // Side-effect-free read vs. materialization + reserved bit enforcement.
  CpuState cpu{};
  prism::X86Rflags(cpu) = prism::kX86RflagsIf | (uint64_t{1} << 3) | (uint64_t{1} << 50);
  prism::X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::SUB8);
  prism::X86CcDst(cpu) = 0x7FULL;
  prism::X86CcSrc(cpu) = 0x80ULL;
  prism::X86CcSrc2(cpu) = 1ULL;

  const uint64_t peek = prism::ReadMaterializedRflags(cpu);
  EXPECT_EQ(peek, prism::kX86RflagsIf | prism::kX86RflagsReserved1 | kOf | kAf);
  EXPECT_EQ(prism::X86CcOpSlot(cpu), static_cast<uint64_t>(X86CcOp::SUB8));

  const uint64_t mat = prism::MaterializeRflags(cpu);
  EXPECT_EQ(mat, peek);
  EXPECT_EQ(prism::X86Rflags(cpu), peek);
  EXPECT_EQ(prism::X86CcOpSlot(cpu), static_cast<uint64_t>(X86CcOp::EFLAGS));

  // Verify all 16 x86 condition codes (`0..15`).
  auto eval = [&](uint64_t flags, uint8_t cc) {
    CpuState c{};
    prism::X86Rflags(c) = flags | prism::kX86RflagsReserved1;
    prism::X86CcOpSlot(c) = static_cast<uint64_t>(X86CcOp::EFLAGS);
    return prism::EvaluateX86Cond(cc, c);
  };
  EXPECT_TRUE(eval(kOf, 0x0U));         // O
  EXPECT_FALSE(eval(kOf, 0x1U));        // NO
  EXPECT_TRUE(eval(kCf, 0x2U));         // B
  EXPECT_TRUE(eval(0ULL, 0x3U));        // AE
  EXPECT_TRUE(eval(kZf, 0x4U));         // E
  EXPECT_TRUE(eval(0ULL, 0x5U));        // NE
  EXPECT_TRUE(eval(kCf, 0x6U));         // BE
  EXPECT_TRUE(eval(kZf, 0x6U));         // BE
  EXPECT_FALSE(eval(kCf | kZf, 0x7U));  // A
  EXPECT_TRUE(eval(0ULL, 0x7U));        // A
  EXPECT_TRUE(eval(kSf, 0x8U));         // S
  EXPECT_TRUE(eval(0ULL, 0x9U));        // NS
  EXPECT_TRUE(eval(kPf, 0xAU));         // P
  EXPECT_TRUE(eval(0ULL, 0xBU));        // NP
  EXPECT_TRUE(eval(kSf, 0xCU));         // L (SF != OF)
  EXPECT_FALSE(eval(kSf | kOf, 0xCU));  // L (SF == OF)
  EXPECT_TRUE(eval(kSf | kOf, 0xDU));   // GE (SF == OF)
  EXPECT_TRUE(eval(kZf, 0xEU));         // LE (ZF == 1)
  EXPECT_TRUE(eval(kOf, 0xEU));         // LE (SF != OF)
  EXPECT_FALSE(eval(kZf, 0xFU));        // G (ZF == 1)
  EXPECT_TRUE(eval(kSf | kOf, 0xFU));   // G (ZF == 0 && SF == OF)
}

TEST(X86SysRegsTest, ControlRegsMsrsSwapGsCpuidAndSpecFlags) {
  X86SysRegBank sys(/*cpu_id=*/2U);
  FakeApic apic;
  sys.SetApicTarget(&apic);
  CpuState cpu{};

  // ResetToLongMode initializes 64-bit ring-0 state cleanly.
  sys.ResetToLongMode(cpu, /*entry_rip=*/0xFFFF'8000'0010'0000ULL, /*cr3=*/0x2000ULL,
                      /*gdt_base=*/0x1000ULL);
  EXPECT_EQ(cpu.pc, 0xFFFF'8000'0010'0000ULL);
  EXPECT_EQ(sys.Cr3(), 0x2000ULL);
  EXPECT_EQ(sys.Gdtr().base, 0x1000ULL);
  EXPECT_EQ(sys.Cpl(), 0U);
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::LONG_64);
  EXPECT_EQ(prism::X86Rflags(cpu), prism::kX86DefaultRflags);
  EXPECT_EQ(prism::X86Mxcsr(cpu), prism::kX86DefaultMxcsr);
  EXPECT_EQ(sys.ApicTarget(), &apic);
  EXPECT_EQ(sys.CpuId(), 2U);

  // CR0 validation and change bitmasks.
  EXPECT_FALSE(sys.WriteCr0(prism::kX86Cr0Pg).ok);                     // PG without PE -> #GP.
  EXPECT_FALSE(sys.WriteCr0(prism::kX86Cr0Pe | prism::kX86Cr0Nw).ok);  // NW without CD -> #GP.
  EXPECT_FALSE(sys.WriteCr0(uint64_t{1} << 32).ok);                    // Upper 32 bits -> #GP.
  EXPECT_FALSE(sys.WriteCr0(sys.Cr0() & ~prism::kX86Cr0Pg).ok);        // PG=0 in LONG_64 -> #GP.
  const auto wp_res = sys.WriteCr0(sys.Cr0() ^ prism::kX86Cr0Wp);
  ASSERT_TRUE(wp_res.ok);
  EXPECT_NE(wp_res.change_flags & chg::kTlbFlushAll, 0U);
  const auto em_res = sys.WriteCr0(sys.Cr0() | prism::kX86Cr0Em);
  ASSERT_TRUE(em_res.ok);
  EXPECT_NE(em_res.change_flags & chg::kSpecFlagsChanged, 0U);
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, false, 0U).sse_en);
  ASSERT_TRUE(sys.WriteCr0(sys.Cr0() & ~prism::kX86Cr0Em).ok);

  // CR3 validation and PGE-scoped flush bitmasks.
  EXPECT_FALSE(sys.WriteCr3(uint64_t{1} << 63).ok);  // NOFLUSH invalid when PCIDE == 0.
  const auto cr3_all = sys.WriteCr3(0x3000ULL);
  ASSERT_TRUE(cr3_all.ok);
  EXPECT_EQ(cr3_all.change_flags, chg::kTlbFlushAll);

  // CR4 validation and change bitmasks.
  EXPECT_FALSE(sys.WriteCr4(uint64_t{1} << 63).ok);               // Reserved bit -> #GP.
  EXPECT_FALSE(sys.WriteCr4(sys.Cr4() & ~prism::kX86Cr4Pae).ok);  // PAE=0 in LMA -> #GP.
  const auto pge_res = sys.WriteCr4(sys.Cr4() | prism::kX86Cr4Pge | prism::kX86Cr4Fsgsbase |
                                    prism::kX86Cr4Smep | prism::kX86Cr4Smap);
  ASSERT_TRUE(pge_res.ok);
  EXPECT_NE(pge_res.change_flags & chg::kTlbFlushAll, 0U);
  EXPECT_NE(pge_res.change_flags & chg::kTlbBankSwitch, 0U);
  EXPECT_NE(pge_res.change_flags & chg::kSpecFlagsChanged, 0U);

  const auto cr3_ng = sys.WriteCr3(0x4000ULL);
  ASSERT_TRUE(cr3_ng.ok);
  EXPECT_EQ(cr3_ng.change_flags, chg::kTlbFlushNonGlobal);

  // CR8 <-> LAPIC TPR[7:4] bridge.
  EXPECT_FALSE(sys.WriteCr8(0x10ULL).ok);  // Bits [63:4] reserved -> #GP.
  const auto cr8_res = sys.WriteCr8(0x5ULL);
  ASSERT_TRUE(cr8_res.ok);
  EXPECT_NE(cr8_res.change_flags & chg::kIrqStateChanged, 0U);
  EXPECT_EQ(apic.tpr_, 0x50U);
  EXPECT_EQ(sys.Cr8(), 0x5ULL);

  // MSRs: FS_BASE/GS_BASE live in CpuState hot slots with canonical enforcement + SwapGs.
  uint32_t msr_chg = 0U;
  uint64_t val = 0ULL;
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrFsBase, 0x0001'0000'0000'0000ULL, cpu, msr_chg));
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrGsBase, 0x0001'0000'0000'0000ULL, cpu, msr_chg));
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrKernelGsBase, 0x0001'0000'0000'0000ULL, cpu, msr_chg));
  ASSERT_TRUE(sys.WriteMsr(prism::kX86MsrFsBase, 0x0000'7FFF'1234'0000ULL, cpu, msr_chg));
  EXPECT_EQ(prism::X86FsBase(cpu), 0x0000'7FFF'1234'0000ULL);
  ASSERT_TRUE(sys.ReadMsr(prism::kX86MsrFsBase, cpu, val));
  EXPECT_EQ(val, 0x0000'7FFF'1234'0000ULL);

  ASSERT_TRUE(sys.WriteMsr(prism::kX86MsrGsBase, 0x0000'7FFF'AAAA'0000ULL, cpu, msr_chg));
  ASSERT_TRUE(sys.WriteMsr(prism::kX86MsrKernelGsBase, 0xFFFF'8880'0000'1000ULL, cpu, msr_chg));
  sys.SwapGs(cpu);
  EXPECT_EQ(prism::X86GsBase(cpu), 0xFFFF'8880'0000'1000ULL);
  EXPECT_EQ(sys.KernelGsBase(), 0x0000'7FFF'AAAA'0000ULL);
  sys.SwapGs(cpu);
  EXPECT_EQ(prism::X86GsBase(cpu), 0x0000'7FFF'AAAA'0000ULL);

  // Other MSR checks: EFER, LSTAR/CSTAR, SFMASK, PAT, APIC_BASE, TSC_DEADLINE, unknown MSR.
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrEfer, sys.Efer() & ~prism::kX86EferLme, cpu, msr_chg));
  ASSERT_TRUE(sys.WriteMsr(prism::kX86MsrEfer, sys.Efer() | prism::kX86EferNxe, cpu, msr_chg));
  EXPECT_NE(msr_chg & chg::kTlbFlushAll, 0U);
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrLstar, 0x0001'0000'0000'0000ULL, cpu, msr_chg));
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrSfmask, uint64_t{1} << 32, cpu, msr_chg));
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrPat, 0x02ULL, cpu, msr_chg));  // Type 2 reserved.
  ASSERT_TRUE(sys.WriteMsr(prism::kX86MsrTscDeadline, 0x1234'5678ULL, cpu, msr_chg));
  EXPECT_NE(msr_chg & chg::kTimerChanged, 0U);
  EXPECT_EQ(apic.tsc_deadline_, 0x1234'5678ULL);
  EXPECT_FALSE(sys.ReadMsr(0xDEAD'BEEFU, cpu, val));
  EXPECT_FALSE(sys.WriteMsr(0xDEAD'BEEFU, 0ULL, cpu, msr_chg));

  // Debug registers.
  EXPECT_TRUE(sys.WriteDr(0, 0xFFFF'8000'0000'1000ULL));
  EXPECT_EQ(sys.Dr(0), 0xFFFF'8000'0000'1000ULL);
  EXPECT_FALSE(sys.WriteDr(6, uint64_t{1} << 32));
  EXPECT_FALSE(sys.WriteDr(8, 0ULL));

  // CPUID leaves: vendor string, features, 1,000 MHz invariant TSC, 40b PA / 48b VA.
  const auto l0 = sys.ExecuteCpuid(0x00U, 0x00U);
  EXPECT_GE(l0.eax, 0x16U);
  std::string vendor(12, '\0');
  for (int i = 0; i < 4; ++i) {
    vendor[static_cast<size_t>(i)] = static_cast<char>((l0.ebx >> (i * 8)) & 0xFFU);
    vendor[static_cast<size_t>(i + 4)] = static_cast<char>((l0.edx >> (i * 8)) & 0xFFU);
    vendor[static_cast<size_t>(i + 8)] = static_cast<char>((l0.ecx >> (i * 8)) & 0xFFU);
  }
  EXPECT_EQ(vendor, "GenuineIntel");

  const auto l1 = sys.ExecuteCpuid(0x01U, 0x00U);
  EXPECT_EQ((l1.ebx >> 24) & 0xFFU, 2U);  // Initial APIC ID = cpu_id_
  EXPECT_NE(l1.ecx & (1U << 0), 0U);      // SSE3
  EXPECT_NE(l1.ecx & (1U << 13), 0U);     // CMPXCHG16B
  EXPECT_NE(l1.ecx & (1U << 20), 0U);     // SSE4.2
  EXPECT_NE(l1.ecx & (1U << 23), 0U);     // POPCNT
  EXPECT_NE(l1.ecx & (1U << 24), 0U);     // TSC-Deadline
  EXPECT_NE(l1.edx & (1U << 26), 0U);     // SSE2

  const auto l7 = sys.ExecuteCpuid(0x07U, 0x00U);
  EXPECT_NE(l7.ebx & (1U << 0), 0U);   // FSGSBASE
  EXPECT_NE(l7.ebx & (1U << 7), 0U);   // SMEP
  EXPECT_NE(l7.ebx & (1U << 9), 0U);   // ERMS
  EXPECT_NE(l7.ebx & (1U << 20), 0U);  // SMAP

  const auto l15 = sys.ExecuteCpuid(0x15U, 0x00U);
  ASSERT_NE(l15.eax, 0U);
  EXPECT_EQ((static_cast<uint64_t>(l15.ecx) * l15.ebx) / l15.eax, 1'000'000'000ULL);
  const auto l16 = sys.ExecuteCpuid(0x16U, 0x00U);
  EXPECT_EQ(l16.eax, 1000U);

  const auto lext1 = sys.ExecuteCpuid(0x8000'0001U, 0x00U);
  EXPECT_NE(lext1.ecx & (1U << 0), 0U);                                  // LAHF_LM
  EXPECT_NE(lext1.edx & (1U << 20), 0U);                                 // NX
  EXPECT_NE(lext1.edx & (1U << 26), 0U);                                 // PDPE1GB
  EXPECT_NE(lext1.edx & (1U << 27), 0U);                                 // RDTSCP
  EXPECT_NE(lext1.edx & (1U << 29), 0U);                                 // LM
  EXPECT_NE(sys.ExecuteCpuid(0x8000'0007U, 0x00U).edx & (1U << 8), 0U);  // Invariant TSC
  EXPECT_EQ(sys.ExecuteCpuid(0x8000'0008U, 0x00U).eax, (48U << 8) | 40U);

  // CaptureSpecFlags normalizes CPL != 0 to 1 and round-trips through Pack/Unpack.
  sys.SetCpl(3U);
  const X86TbSpecFlags sf =
      sys.CaptureSpecFlags(cpu, /*is_straddle=*/true, /*allow_pcrel=*/true, /*isa_profile=*/9U);
  EXPECT_EQ(sf.cpl, 1U);
  EXPECT_EQ(sf.mode, X86ExecMode::LONG_64);
  EXPECT_TRUE(sf.pg);
  EXPECT_TRUE(sf.sse_en);
  EXPECT_TRUE(sf.fsgsbase_en);
  EXPECT_TRUE(sf.pcrel);
  EXPECT_EQ(sf.isa_profile, 9U);
  EXPECT_TRUE(sf.straddle);
  EXPECT_EQ(X86TbSpecFlags::Unpack(sf.Pack()), sf);

  // ResetToRealMode supports AP SIPI startup cleanly.
  sys.ResetToRealMode(cpu, 0x0800U);
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::REAL_16);
  EXPECT_EQ(sys.Seg(X86Seg::CS).selector, 0x0800U);
  EXPECT_EQ(sys.Seg(X86Seg::CS).base, 0x8000ULL);
  EXPECT_EQ(sys.Cpl(), 0U);
  EXPECT_EQ(sys.CaptureSpecFlags(cpu, false, false, 0U).cpl, 0U);
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, false, 0U).pg);

  // Toggling `CR0.PE` (real <-> protected mode) must emit `kSpecFlagsChanged`.
  sys.SetSeg(X86Seg::CS, X86SegDesc{0x08U, 0ULL, 0xFFFF'FFFFU, segf::kP | segf::kS | segf::kDb});
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::REAL_16);
  const auto pe_on = sys.WriteCr0(sys.Cr0() | prism::kX86Cr0Pe);
  ASSERT_TRUE(pe_on.ok);
  EXPECT_NE(pe_on.change_flags & chg::kSpecFlagsChanged, 0U);
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::PROT_32);
  const auto pe_off = sys.WriteCr0(sys.Cr0() & ~prism::kX86Cr0Pe);
  ASSERT_TRUE(pe_off.ok);
  EXPECT_NE(pe_off.change_flags & chg::kSpecFlagsChanged, 0U);
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::REAL_16);

  // Compatibility mode (`EFER.LMA == 1 && CS.L == 0 && CS.D == 1`): clearing
  // `CR0.PG` is permitted and clears `EFER.LMA`.
  ASSERT_TRUE(sys.WriteCr0(sys.Cr0() | prism::kX86Cr0Pe | prism::kX86Cr0Pg).ok);
  sys.SetEfer(prism::kX86EferLme | prism::kX86EferLma);
  sys.SetSeg(X86Seg::CS, X86SegDesc{0x23U, 0ULL, 0xFFFF'FFFFU, segf::kP | segf::kS | segf::kDb});
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::PROT_32);
  const auto pg_off = sys.WriteCr0(sys.Cr0() & ~prism::kX86Cr0Pg);
  ASSERT_TRUE(pg_off.ok);
  EXPECT_EQ(sys.Efer() & prism::kX86EferLma, 0ULL);
  EXPECT_NE(pg_off.change_flags & chg::kTlbFlushAll, 0U);
  EXPECT_NE(pg_off.change_flags & chg::kTlbBankSwitch, 0U);
  EXPECT_NE(pg_off.change_flags & chg::kSpecFlagsChanged, 0U);

  // Verify default feature profile factory is usable directly.
  EXPECT_TRUE(X86CpuFeatures::X86_64V2().sse4_2);
  sys.SetIdtr(X86DescTable{0x5000ULL, 0x0FFFU});
  EXPECT_EQ(sys.Idtr().base, 0x5000ULL);
  EXPECT_EQ(sys.Idtr().limit, 0x0FFFU);
}

}  // namespace
