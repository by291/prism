// =============================================================================
// tests/unit/test_x86_core.cpp — Unit Tests for x86_64 Flags, APIC & SysRegs
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/mmu/soft_tlb.hpp"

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
  EXPECT_NE(l1.ecx & (1U << 31), 0U);     // Hypervisor present
  EXPECT_NE(l1.edx & (1U << 26), 0U);     // SSE2

  const auto lhyp = sys.ExecuteCpuid(0x4000'0000U, 0x00U);
  EXPECT_EQ(lhyp.eax, 0x4000'0000U);
  EXPECT_EQ(lhyp.ebx, 0x73697250U);  // "Pris"
  EXPECT_EQ(lhyp.ecx, 0x4D4D566DU);  // "mVMM"
  EXPECT_EQ(lhyp.edx, 0U);

  const auto l7 = sys.ExecuteCpuid(0x07U, 0x00U);
  EXPECT_NE(l7.ebx & (1U << 0), 0U);   // FSGSBASE
  EXPECT_NE(l7.ebx & (1U << 7), 0U);   // SMEP
  EXPECT_NE(l7.ebx & (1U << 9), 0U);   // ERMS
  EXPECT_NE(l7.ebx & (1U << 20), 0U);  // SMAP

  const auto l15 = sys.ExecuteCpuid(0x15U, 0x00U);
  ASSERT_NE(l15.eax, 0U);
  EXPECT_EQ(l15.ecx, 1'000'000'000U);
  EXPECT_EQ((static_cast<uint64_t>(l15.ecx) * l15.ebx) / l15.eax, 1'000'000'000ULL);
  const auto l16 = sys.ExecuteCpuid(0x16U, 0x00U);
  EXPECT_EQ(l16.eax, 1000U);
  EXPECT_EQ(l16.ecx, 1000U);

  // `IA32_BIOS_SIGN_ID` (`0x8B`) and `IA32_PLATFORM_ID` (`0x17`).
  uint32_t bios_changes = 0U;
  uint64_t bios_sig = 0ULL;
  EXPECT_TRUE(sys.WriteMsr(prism::kX86MsrBiosSignId, 0ULL, cpu, bios_changes));
  EXPECT_TRUE(sys.ReadMsr(prism::kX86MsrBiosSignId, cpu, bios_sig));
  EXPECT_GE(bios_sig >> 32, 0x52ULL);
  EXPECT_EQ(bios_sig & 0xFFFF'FFFFULL, 0ULL);

  uint64_t plat_id = 123ULL;
  EXPECT_TRUE(sys.ReadMsr(prism::kX86MsrPlatformId, cpu, plat_id));
  EXPECT_EQ(plat_id, 0ULL);
  EXPECT_FALSE(sys.WriteMsr(prism::kX86MsrPlatformId, 0ULL, cpu, bios_changes));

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

  // ResetToRealMode supports AP SIPI startup cleanly with linear `cpu.pc == CS.base`.
  sys.ResetToRealMode(cpu, 0x0800U);
  EXPECT_EQ(sys.ExecMode(), X86ExecMode::REAL_16);
  EXPECT_EQ(sys.Seg(X86Seg::CS).selector, 0x0800U);
  EXPECT_EQ(sys.Seg(X86Seg::CS).base, 0x8000ULL);
  EXPECT_EQ(cpu.pc, 0x8000ULL);
  EXPECT_EQ(sys.Cpl(), 0U);
  EXPECT_EQ(sys.CaptureSpecFlags(cpu, false, false, 0U).cpl, 0U);
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, false, 0U).pg);
  // `pcrel` must remain disabled outside `LONG_64` even when `allow_pcrel == true`.
  EXPECT_FALSE(sys.CaptureSpecFlags(cpu, false, true, 0U).pcrel);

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

// -----------------------------------------------------------------------------
// Helpers for IDT64 trap delivery and C-ABI runtime helper tests
// -----------------------------------------------------------------------------

constexpr uint64_t kTestPteP = uint64_t{1} << 0;
constexpr uint64_t kTestPteW = uint64_t{1} << 1;
constexpr uint64_t kTestPteU = uint64_t{1} << 2;

void WritePtEntry(prism::AddressSpace& bus, uint64_t table_pa, uint64_t va, unsigned shift,
                  uint64_t val) {
  ASSERT_TRUE(bus.WritePhys(table_pa + (((va >> shift) & 0x1FFULL) * 8ULL), 8U, val));
}

void Map4kPage(prism::AddressSpace& bus, uint64_t pt_pa, uint64_t va, uint64_t pa, uint64_t flags) {
  WritePtEntry(bus, pt_pa, va, 12U, pa | flags);
}

// Builds an 8-byte GDT code/data segment descriptor.
constexpr uint64_t MakeGdtDesc(uint32_t base, uint32_t limit, uint16_t type_attr,
                               uint8_t flags_hi) noexcept {
  const uint64_t lo =
      static_cast<uint64_t>(limit & 0xFFFFU) | (static_cast<uint64_t>(base & 0xFFFFU) << 16);
  const uint64_t hi = (static_cast<uint64_t>((base >> 16) & 0xFFU)) |
                      (static_cast<uint64_t>(type_attr) << 8) |
                      (static_cast<uint64_t>((limit >> 16) & 0xFU) << 16) |
                      (static_cast<uint64_t>(flags_hi & 0xFU) << 20) |
                      (static_cast<uint64_t>((base >> 24) & 0xFFU) << 24);
  return lo | (hi << 32);
}

void WriteIdtGate64(prism::AddressSpace& bus, uint64_t idt_pa, uint8_t vec, uint16_t sel,
                    uint64_t handler, uint8_t ist, uint8_t type_attr) {
  std::array<uint8_t, 16> gate{};
  const uint16_t off_lo = static_cast<uint16_t>(handler & 0xFFFFULL);
  const uint16_t off_mid = static_cast<uint16_t>((handler >> 16) & 0xFFFFULL);
  const uint32_t off_hi = static_cast<uint32_t>((handler >> 32) & 0xFFFF'FFFFULL);
  std::memcpy(gate.data() + 0, &off_lo, 2U);
  std::memcpy(gate.data() + 2, &sel, 2U);
  gate[4] = ist & 0x7U;
  gate[5] = type_attr;
  std::memcpy(gate.data() + 6, &off_mid, 2U);
  std::memcpy(gate.data() + 8, &off_hi, 4U);
  for (size_t i = 0U; i < gate.size(); ++i) {
    ASSERT_TRUE(bus.WritePhys(idt_pa + (static_cast<uint64_t>(vec) * 16ULL) + i, 1U, gate[i]));
  }
}

void WriteTssDesc64(prism::AddressSpace& bus, uint64_t gdt_pa, uint16_t sel, uint64_t base,
                    uint32_t limit, uint8_t type_attr) {
  const uint64_t lo =
      MakeGdtDesc(static_cast<uint32_t>(base & 0xFFFF'FFFFULL), limit, type_attr, 0x0U);
  const uint64_t hi = base >> 32;
  ASSERT_TRUE(bus.WritePhys(gdt_pa + (sel & 0xFFF8U), 8U, lo));
  ASSERT_TRUE(bus.WritePhys(gdt_pa + (sel & 0xFFF8U) + 8U, 8U, hi));
}

class FakeIoPortDevice final : public prism::IoPortDevice {
 public:
  uint32_t ReadPort(uint16_t offset, uint8_t size) override {
    uint32_t val = 0U;
    if (offset + size <= regs_.size()) {
      std::memcpy(&val, regs_.data() + offset, size);
    }
    ++reads_;
    return val;
  }

  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
    if (offset + size <= regs_.size()) {
      std::memcpy(regs_.data() + offset, &value, size);
    }
    last_write_offset_ = offset;
    last_write_size_ = size;
    last_write_val_ = value;
    ++writes_;
  }

  void Reset() override {
    regs_.fill(0U);
    reads_ = 0U;
    writes_ = 0U;
  }

  std::array<uint8_t, 16> regs_{};
  uint32_t reads_ = 0U;
  uint32_t writes_ = 0U;
  uint16_t last_write_offset_ = 0U;
  uint8_t last_write_size_ = 0U;
  uint32_t last_write_val_ = 0U;
};

struct X86TestRig {
  prism::AddressSpace bus{0x0ULL, 2ULL * 1024ULL * 1024ULL};
  prism::SoftTlb tlb{};
  prism::X86Mmu mmu{bus, tlb};
  X86SysRegBank sysregs{0U};
  prism::IoPortSpace io_ports{};
  std::mutex amo_mu{};
  CpuState cpu{};
  prism::X86RuntimeEnv env{};

  static constexpr uint64_t kGdtPa = 0x1000ULL;
  static constexpr uint64_t kIdtPa = 0x2000ULL;
  static constexpr uint64_t kTssPa = 0x3000ULL;
  static constexpr uint64_t kPml4Pa = 0x4000ULL;
  static constexpr uint64_t kPdptPa = 0x5000ULL;
  static constexpr uint64_t kPdPa = 0x6000ULL;
  static constexpr uint64_t kPtPa = 0x7000ULL;
  static constexpr uint64_t kRsp0Top = 0x11000ULL;
  static constexpr uint64_t kIst1Top = 0x13000ULL;
  static constexpr uint64_t kUserStackTop = 0x31000ULL;
  static constexpr uint64_t kUserRip = 0x40100ULL;
  static constexpr uint64_t kPfHandler = 0x20000ULL;
  static constexpr uint64_t kDfHandler = 0x20100ULL;
  static constexpr uint64_t kBpHandler = 0x20200ULL;
  static constexpr uint64_t kInt80Handler = 0x20300ULL;
  static constexpr uint64_t kGpHandler = 0x20400ULL;
  static constexpr uint64_t kNmiHandler = 0x20500ULL;
  static constexpr uint64_t kSyscallEntry = 0x21000ULL;

  X86TestRig() {
    sysregs.ResetToLongMode(cpu, kPfHandler, kPml4Pa, kGdtPa);
    sysregs.SetGdtr(X86DescTable{kGdtPa, 0x3FU});
    sysregs.SetIdtr(X86DescTable{kIdtPa, 0x0FFFU});

    // Identity-map low 0x0..0x41000: supervisor pages U=0, user pages U=1.
    WritePtEntry(bus, kPml4Pa, 0ULL, 39U, kPdptPa | kTestPteP | kTestPteW | kTestPteU);
    WritePtEntry(bus, kPdptPa, 0ULL, 30U, kPdPa | kTestPteP | kTestPteW | kTestPteU);
    WritePtEntry(bus, kPdPa, 0ULL, 21U, kPtPa | kTestPteP | kTestPteW | kTestPteU);
    for (uint64_t pa = 0x0ULL; pa < 0x30000ULL; pa += 0x1000ULL) {
      Map4kPage(bus, kPtPa, pa, pa, kTestPteP | kTestPteW);
    }
    for (uint64_t pa = 0x30000ULL; pa < 0x42000ULL; pa += 0x1000ULL) {
      Map4kPage(bus, kPtPa, pa, pa, kTestPteP | kTestPteW | kTestPteU);
    }

    // GDT: 0x00 null, 0x08 KCS64, 0x10 KDS, 0x18 UDS (0x1B), 0x20 UCS64 (0x23), 0x28 TSS64.
    bus.WritePhys(kGdtPa + 0x08U, 8U, MakeGdtDesc(0U, 0xFFFFFU, 0x9BU, 0xAU));  // L=1, D=0, G=1.
    bus.WritePhys(kGdtPa + 0x10U, 8U, MakeGdtDesc(0U, 0xFFFFFU, 0x93U, 0xCU));  // D/B=1, G=1.
    bus.WritePhys(kGdtPa + 0x18U, 8U, MakeGdtDesc(0U, 0xFFFFFU, 0xF3U, 0xCU));  // DPL=3 data.
    bus.WritePhys(kGdtPa + 0x20U, 8U, MakeGdtDesc(0U, 0xFFFFFU, 0xFBU, 0xAU));  // DPL=3 code64.
    WriteTssDesc64(bus, kGdtPa, 0x28U, kTssPa, 0x67U, 0x89U);                   // Available TSS64.

    // Populate TSS64: RSP0 at +4, IST1 at +36.
    bus.WritePhys(kTssPa + 4U, 8U, kRsp0Top);
    bus.WritePhys(kTssPa + 36U, 8U, kIst1Top);
    sysregs.SetTr(X86SegDesc{0x28U, kTssPa, 0x67U, segf::kP | segf::kTypeTss64Busy});

    // IDT64 gates.
    WriteIdtGate64(bus, kIdtPa, 2U, 0x08U, kNmiHandler, 1U, 0x8EU);       // NMI: Int, IST1.
    WriteIdtGate64(bus, kIdtPa, 3U, 0x08U, kBpHandler, 0U, 0xEFU);        // #BP: Trap, DPL=3.
    WriteIdtGate64(bus, kIdtPa, 8U, 0x08U, kDfHandler, 1U, 0x8EU);        // #DF: Int, IST1.
    WriteIdtGate64(bus, kIdtPa, 13U, 0x08U, kGpHandler, 0U, 0x8EU);       // #GP: Int, DPL=0.
    WriteIdtGate64(bus, kIdtPa, 14U, 0x08U, kPfHandler, 0U, 0x8EU);       // #PF: Int, DPL=0.
    WriteIdtGate64(bus, kIdtPa, 0x80U, 0x08U, kInt80Handler, 0U, 0x8EU);  // INT 0x80: DPL=0.

    env.sysregs = &sysregs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.bus = &bus;
    env.io_ports = &io_ports;
    env.mmio_amo_mutex = &amo_mu;
    cpu.machine_ptr = &env;
    mmu.SyncActiveTlb(cpu, sysregs);
  }

  void EnterRing3(uint64_t rip, uint64_t rsp, uint64_t rflags) {
    sysregs.SetCpl(3U);
    cpu.priv = prism::PrivMode::USER;
    sysregs.SetSeg(X86Seg::CS, X86SegDesc{0x23U, 0ULL, 0xFFFF'FFFFU,
                                          segf::kP | segf::kS | segf::kG | segf::kL |
                                              (3U << segf::kDplShift) | segf::kTypeCodeReadExec});
    sysregs.SetSeg(X86Seg::SS, X86SegDesc{0x1BU, 0ULL, 0xFFFF'FFFFU,
                                          segf::kP | segf::kS | segf::kG | segf::kDb |
                                              (3U << segf::kDplShift) | segf::kTypeDataReadWrite});
    cpu.pc = rip;
    cpu.gpr[static_cast<size_t>(prism::X86Gpr::RSP)] = rsp;
    prism::X86Rflags(cpu) = rflags | prism::kX86RflagsReserved1;
    prism::X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
    mmu.SyncActiveTlb(cpu, sysregs);
  }
};

TEST(X86TrapTest, Idt64Ring3To0IstIretqSyscallSysretAndNonCanonicalSysret) {
  X86TestRig rig;
  constexpr size_t kRsp = static_cast<size_t>(prism::X86Gpr::RSP);
  constexpr size_t kRcx = static_cast<size_t>(prism::X86Gpr::RCX);
  constexpr size_t kR11 = static_cast<size_t>(prism::X86Gpr::R11);

  // 1. Ring 3 `#PF` switches to `TSS.RSP0` (16B-aligned), pushes 6-qword frame,
  //    sets `CR2`, clears `IF`/`AC`, updates CS/CPL and SoftTLB bank.
  const uint64_t user_rflags =
      prism::kX86RflagsReserved1 | prism::kX86RflagsIf | prism::kX86RflagsAc | kZf | kCf;
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop - 8ULL, user_rflags);
  EXPECT_EQ(rig.tlb.ActiveBank(), prism::TlbBank::USER);

  constexpr uint64_t kFaultVa = 0xDEAD'BEEF'1234'0000ULL;
  const auto pf_trap = prism::MakeX86Exception(X86Exception::PF, true, 0x05U, kFaultVa);
  ASSERT_TRUE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu, pf_trap));

  EXPECT_EQ(rig.sysregs.Cpl(), 0U);
  EXPECT_EQ(rig.cpu.priv, prism::PrivMode::SUPERVISOR);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::CS).selector, 0x08U);
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kPfHandler);
  EXPECT_EQ(rig.sysregs.Cr2(), kFaultVa);
  EXPECT_EQ(prism::X86Rflags(rig.cpu) & (prism::kX86RflagsIf | prism::kX86RflagsAc), 0ULL);
  EXPECT_NE(rig.tlb.ActiveBank(), prism::TlbBank::USER);

  const uint64_t expected_frame_sp = X86TestRig::kRsp0Top - 48ULL;
  EXPECT_EQ(rig.cpu.gpr[kRsp], expected_frame_sp);
  uint64_t q[6]{};
  for (size_t i = 0U; i < 6U; ++i) {
    ASSERT_TRUE(rig.bus.ReadPhys(expected_frame_sp + (i * 8U), 8U, q[i]));
  }
  EXPECT_EQ(q[0], 0x05ULL);                           // error code
  EXPECT_EQ(q[1], X86TestRig::kUserRip);              // RIP
  EXPECT_EQ(q[2], 0x23ULL);                           // CS
  EXPECT_EQ(q[3], user_rflags);                       // RFLAGS
  EXPECT_EQ(q[4], X86TestRig::kUserStackTop - 8ULL);  // RSP
  EXPECT_EQ(q[5], 0x1BULL);                           // SS

  // `#PF` ISR discards the pushed error code (`add rsp, 8`) before `IRETQ`,
  // which restores Ring 3 state and SoftTLB bank cleanly.
  rig.cpu.gpr[kRsp] += 8ULL;
  ASSERT_TRUE(prism::ExecuteX86Iretq(rig.cpu, rig.sysregs, rig.mmu));
  EXPECT_EQ(rig.sysregs.Cpl(), 3U);
  EXPECT_EQ(rig.cpu.priv, prism::PrivMode::USER);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::CS).selector, 0x23U);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::SS).selector, 0x1BU);
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kUserRip);
  EXPECT_EQ(rig.cpu.gpr[kRsp], X86TestRig::kUserStackTop - 8ULL);
  EXPECT_EQ(prism::X86Rflags(rig.cpu), user_rflags);
  EXPECT_EQ(rig.tlb.ActiveBank(), prism::TlbBank::USER);

  // `IRETQ` from Ring 3 cannot escalate `IOPL` or toggle `IF` when `CPL > IOPL`.
  constexpr uint64_t kUserIretFrame = X86TestRig::kUserStackTop - 0x100ULL;
  ASSERT_TRUE(rig.bus.WritePhys(kUserIretFrame + 0U, 8U, X86TestRig::kUserRip + 4ULL));
  ASSERT_TRUE(rig.bus.WritePhys(kUserIretFrame + 8U, 8U, 0x23ULL));
  ASSERT_TRUE(rig.bus.WritePhys(
      kUserIretFrame + 16U, 8U,
      prism::kX86RflagsReserved1 | prism::kX86RflagsIoplMask | prism::kX86RflagsIf | kCf));
  ASSERT_TRUE(rig.bus.WritePhys(kUserIretFrame + 24U, 8U, X86TestRig::kUserStackTop));
  ASSERT_TRUE(rig.bus.WritePhys(kUserIretFrame + 32U, 8U, 0x1BULL));
  rig.cpu.gpr[kRsp] = kUserIretFrame;
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1;  // IOPL=0, IF=0.
  ASSERT_TRUE(prism::ExecuteX86Iretq(rig.cpu, rig.sysregs, rig.mmu));
  EXPECT_EQ(prism::X86Rflags(rig.cpu), prism::kX86RflagsReserved1 | kCf);

  // `IRETQ` rejects a non-canonical target `RIP` with `#GP(0)` without changing CPL.
  rig.sysregs.SetCpl(0U);
  rig.cpu.priv = prism::PrivMode::SUPERVISOR;
  rig.mmu.SyncActiveTlb(rig.cpu, rig.sysregs);
  ASSERT_TRUE(rig.bus.WritePhys(kUserIretFrame + 0U, 8U, 0x0000'8000'0000'0000ULL));
  rig.cpu.gpr[kRsp] = kUserIretFrame;
  EXPECT_FALSE(prism::ExecuteX86Iretq(rig.cpu, rig.sysregs, rig.mmu));
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  EXPECT_EQ(rig.sysregs.Cpl(), 0U);
  rig.cpu.trap_pending = false;

  // 2. IST vector (`NMI`, IST1) switches to `TSS.IST[1]` even when already in Ring 0.
  rig.sysregs.SetCpl(0U);
  rig.cpu.priv = prism::PrivMode::SUPERVISOR;
  rig.sysregs.SetSeg(
      X86Seg::CS, X86SegDesc{0x08U, 0ULL, 0xFFFF'FFFFU,
                             segf::kP | segf::kS | segf::kG | segf::kL | segf::kTypeCodeReadExec});
  rig.sysregs.SetSeg(X86Seg::SS, X86SegDesc{0x10U, 0ULL, 0xFFFF'FFFFU,
                                            segf::kP | segf::kS | segf::kG | segf::kDb |
                                                segf::kTypeDataReadWrite});
  rig.cpu.gpr[kRsp] = X86TestRig::kRsp0Top - 0x200ULL;
  rig.cpu.pc = X86TestRig::kPfHandler + 0x10ULL;
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1 | prism::kX86RflagsIf;
  rig.mmu.SyncActiveTlb(rig.cpu, rig.sysregs);

  ASSERT_TRUE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu,
                                    prism::MakeX86Exception(X86Exception::NMI)));
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kNmiHandler);
  EXPECT_EQ(rig.cpu.gpr[kRsp], X86TestRig::kIst1Top - 40ULL);  // 5-qword frame on IST1.
  EXPECT_EQ(prism::X86Rflags(rig.cpu) & prism::kX86RflagsIf, 0ULL);

  // 3. Trap Gate (`#BP`, DPL=3, type=0xF) preserves `IF` and passes software DPL check.
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
  ASSERT_TRUE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu, prism::MakeX86SoftInt(3U)));
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kBpHandler);
  EXPECT_NE(prism::X86Rflags(rig.cpu) & prism::kX86RflagsIf, 0ULL);

  // 4. Software `INT 0x80` from Ring 3 against DPL=0 gate raises `#GP(0x80*8 + 2)`.
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
  ASSERT_TRUE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu, prism::MakeX86SoftInt(0x80U)));
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kGpHandler);
  uint64_t gp_err = 0ULL;
  ASSERT_TRUE(rig.bus.ReadPhys(rig.cpu.gpr[kRsp], 8U, gp_err));
  EXPECT_EQ(gp_err, (0x80ULL * 8ULL) + 2ULL);

  // 5. Nested `#PF` while pushing onto an unmapped `TSS.RSP0` escalates to `#DF(0)` on `IST1`.
  ASSERT_TRUE(rig.bus.WritePhys(X86TestRig::kTssPa + 4U, 8U, 0x50000ULL));
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
  ASSERT_TRUE(prism::DeliverX86Trap(
      rig.cpu, rig.sysregs, rig.mmu,
      prism::MakeX86Exception(X86Exception::PF, true, 0x05U, 0xCAFE'0000ULL)));
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kDfHandler);
  EXPECT_EQ(rig.cpu.gpr[kRsp], X86TestRig::kIst1Top - 48ULL);
  uint64_t df_err = 1ULL;
  ASSERT_TRUE(rig.bus.ReadPhys(rig.cpu.gpr[kRsp], 8U, df_err));
  EXPECT_EQ(df_err, 0ULL);
  EXPECT_EQ(rig.sysregs.Cr2(), 0x50000ULL - 48ULL);
  ASSERT_TRUE(rig.bus.WritePhys(X86TestRig::kTssPa + 4U, 8U, X86TestRig::kRsp0Top));

  // 6. Triple fault returns `false` when delivering `#DF` itself faults (unmapped IDT).
  rig.sysregs.SetIdtr(X86DescTable{0x9'0000ULL, 0x0FFFU});
  EXPECT_FALSE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu,
                                     prism::MakeX86Exception(X86Exception::GP, true, 0U)));
  EXPECT_FALSE(rig.cpu.trap_pending);
  rig.sysregs.SetIdtr(X86DescTable{X86TestRig::kIdtPa, 0x0FFFU});

  // 7. `SYSCALL` -> `SYSRET` round-trip (`CPL 3 -> 0 -> 3`), `SFMASK`, and non-canonical `RCX`.
  uint32_t msr_chg = 0U;
  ASSERT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrEfer, rig.sysregs.Efer() | prism::kX86EferSce,
                                   rig.cpu, msr_chg));
  // STAR[47:32] = 0x0008 (KCS=0x08, KSS=0x10); STAR[63:48] = 0x0010 (USS=0x1B, UCS64=0x23).
  const uint64_t star = (uint64_t{0x0010U} << 48) | (uint64_t{0x0008U} << 32);
  ASSERT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrStar, star, rig.cpu, msr_chg));
  ASSERT_TRUE(
      rig.sysregs.WriteMsr(prism::kX86MsrLstar, X86TestRig::kSyscallEntry, rig.cpu, msr_chg));
  ASSERT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrSfmask,
                                   prism::kX86RflagsIf | prism::kX86RflagsDf | prism::kX86RflagsTf,
                                   rig.cpu, msr_chg));

  // Verify `SYSCALL` with EFER.SCE=0 raises `#UD`.
  ASSERT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrEfer, rig.sysregs.Efer() & ~prism::kX86EferSce,
                                   rig.cpu, msr_chg));
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf | prism::kX86RflagsDf | kSf);
  EXPECT_FALSE(
      prism::ExecuteX86Syscall(rig.cpu, rig.sysregs, rig.mmu, X86TestRig::kUserRip + 2ULL));
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::UD));
  rig.cpu.trap_pending = false;

  ASSERT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrEfer, rig.sysregs.Efer() | prism::kX86EferSce,
                                   rig.cpu, msr_chg));
  ASSERT_TRUE(prism::ExecuteX86Syscall(rig.cpu, rig.sysregs, rig.mmu, X86TestRig::kUserRip + 2ULL));
  EXPECT_EQ(rig.sysregs.Cpl(), 0U);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::CS).selector, 0x08U);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::SS).selector, 0x10U);
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kSyscallEntry);
  EXPECT_EQ(rig.cpu.gpr[kRcx], X86TestRig::kUserRip + 2ULL);
  EXPECT_EQ(rig.cpu.gpr[kR11],
            prism::kX86RflagsReserved1 | prism::kX86RflagsIf | prism::kX86RflagsDf | kSf);
  EXPECT_EQ(prism::X86Rflags(rig.cpu), prism::kX86RflagsReserved1 | kSf);

  // Critical security invariant: non-canonical `RCX` on `SYSRET` raises `#GP(0)` at CPL 0.
  const uint64_t saved_rcx = rig.cpu.gpr[kRcx];
  rig.cpu.gpr[kRcx] = 0x0000'8000'0000'0000ULL;
  EXPECT_FALSE(prism::ExecuteX86Sysret(rig.cpu, rig.sysregs, rig.mmu, /*is_64bit=*/true));
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(rig.cpu.pending_trap.code));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(rig.cpu.pending_trap.code), 0U);
  EXPECT_EQ(rig.sysregs.Cpl(), 0U);
  EXPECT_EQ(rig.cpu.priv, prism::PrivMode::SUPERVISOR);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::CS).selector, 0x08U);
  rig.cpu.trap_pending = false;

  // Valid `SYSRET` returns to Ring 3 with `RFLAGS = (R11 & 0x3C7FD7) | 2`.
  rig.cpu.gpr[kRcx] = saved_rcx;
  rig.cpu.gpr[kR11] |= prism::kX86RflagsRf | prism::kX86RflagsVm;
  ASSERT_TRUE(prism::ExecuteX86Sysret(rig.cpu, rig.sysregs, rig.mmu, /*is_64bit=*/true));
  EXPECT_EQ(rig.sysregs.Cpl(), 3U);
  EXPECT_EQ(rig.cpu.priv, prism::PrivMode::USER);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::CS).selector, 0x23U);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::SS).selector, 0x1BU);
  EXPECT_EQ(rig.cpu.pc, saved_rcx);
  EXPECT_EQ(prism::X86Rflags(rig.cpu),
            prism::kX86RflagsReserved1 | prism::kX86RflagsIf | prism::kX86RflagsDf | kSf);
  EXPECT_EQ(rig.tlb.ActiveBank(), prism::TlbBank::USER);

  // `SYSRET` from CPL 3 raises `#GP(0)`.
  EXPECT_FALSE(prism::ExecuteX86Sysret(rig.cpu, rig.sysregs, rig.mmu, /*is_64bit=*/true));
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  rig.cpu.trap_pending = false;

  // 8. Implicit supervisor accesses enforce SMAP even when `RFLAGS.AC == 1`.
  //    (a) `U=1` `TSS.RSP0` page faults with `#PF` during Ring 3 -> Ring 0 push
  //        and escalates to `#DF(0)` on supervisor (`U=0`) `IST1`.
  ASSERT_TRUE(rig.sysregs.WriteCr4(rig.sysregs.Cr4() | prism::kX86Cr4Smap).ok);
  ASSERT_TRUE(rig.bus.WritePhys(X86TestRig::kTssPa + 4U, 8U, X86TestRig::kUserStackTop));
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf | prism::kX86RflagsAc);
  ASSERT_TRUE(prism::DeliverX86Trap(
      rig.cpu, rig.sysregs, rig.mmu,
      prism::MakeX86Exception(X86Exception::PF, true, 0x05U, 0xBADC'0000ULL)));
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kDfHandler);
  EXPECT_EQ(rig.cpu.gpr[kRsp], X86TestRig::kIst1Top - 48ULL);
  EXPECT_EQ(rig.sysregs.Cr2(), X86TestRig::kUserStackTop - 48ULL);
  EXPECT_EQ(prism::X86Rflags(rig.cpu) & prism::kX86RflagsAc, 0ULL);

  //    (b) `U=1` IDT page fails SMAP even when caller runs at CPL 0 with `AC = 1`
  //        (escalates `#PF` -> `#DF` -> triple fault returning `false`, and
  //        restores `RFLAGS.AC` on scope exit without leaking cleared `AC`).
  ASSERT_TRUE(rig.bus.WritePhys(X86TestRig::kTssPa + 4U, 8U, X86TestRig::kRsp0Top));
  Map4kPage(rig.bus, X86TestRig::kPtPa, X86TestRig::kIdtPa, X86TestRig::kIdtPa,
            kTestPteP | kTestPteW | kTestPteU);
  rig.mmu.FlushPagedTlb();
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1 | prism::kX86RflagsAc;
  rig.mmu.SyncActiveTlb(rig.cpu, rig.sysregs);
  EXPECT_FALSE(prism::DeliverX86Trap(
      rig.cpu, rig.sysregs, rig.mmu,
      prism::MakeX86Exception(X86Exception::PF, true, 0x05U, 0xBADC'0001ULL)));
  EXPECT_FALSE(rig.cpu.trap_pending);
  EXPECT_NE(prism::X86Rflags(rig.cpu) & prism::kX86RflagsAc, 0ULL);
  EXPECT_EQ(rig.tlb.ActiveBank(), prism::TlbBank::SUPERVISOR_SUM);
}

TEST(X86TrapTest, SoftwareInt8AndIrq8DeliveryFaultsDoNotTripleFault) {
  X86TestRig rig;
  constexpr size_t kRsp = static_cast<size_t>(prism::X86Gpr::RSP);

  // 1. Ring 3 software `INT 8` against DPL=0 gate 8 must NOT triple-fault; it
  //    delivers `#GP((8 << 3) | 2)` (`0x42`) to the `#GP` handler (vector 13).
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
  ASSERT_TRUE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu, prism::MakeX86SoftInt(8U)));
  EXPECT_EQ(rig.sysregs.Cpl(), 0U);
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kGpHandler);
  uint64_t gp_err = 0ULL;
  ASSERT_TRUE(rig.bus.ReadPhys(rig.cpu.gpr[kRsp], 8U, gp_err));
  EXPECT_EQ(gp_err, (8ULL << 3) | 0x2ULL);

  // 2. External IRQ 8 hitting an invalid gate 8 must NOT triple-fault; it
  //    delivers `#GP((8 << 3) | 2 | 1)` (`0x43`) with the EXT bit set.
  WriteIdtGate64(rig.bus, X86TestRig::kIdtPa, 8U, 0x08U, X86TestRig::kDfHandler, 1U, 0x80U);
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
  ASSERT_TRUE(
      prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu, prism::TrapCause::RawInterrupt(8U)));
  EXPECT_EQ(rig.sysregs.Cpl(), 0U);
  EXPECT_EQ(rig.cpu.pc, X86TestRig::kGpHandler);
  ASSERT_TRUE(rig.bus.ReadPhys(rig.cpu.gpr[kRsp], 8U, gp_err));
  EXPECT_EQ(gp_err, (8ULL << 3) | 0x3ULL);

  // 3. True hardware `#DF` encountering a delivery fault on gate 8 must still
  //    triple-fault (`return false`) and leave `trap_pending == false`.
  EXPECT_FALSE(prism::DeliverX86Trap(rig.cpu, rig.sysregs, rig.mmu,
                                     prism::MakeX86Exception(X86Exception::DF, true, 0U)));
  EXPECT_FALSE(rig.cpu.trap_pending);
}

TEST(X86RuntimeHelpersTest, IoPortsDivMulRepStringAtomicsMsrAndCr) {
  X86TestRig rig;
  const prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();
  EXPECT_NE(helpers.load_slow, nullptr);
  EXPECT_NE(helpers.store_slow, nullptr);
  EXPECT_NE(helpers.trap, nullptr);

  constexpr size_t kRax = static_cast<size_t>(prism::X86Gpr::RAX);
  constexpr size_t kRbx = static_cast<size_t>(prism::X86Gpr::RBX);
  constexpr size_t kRcx = static_cast<size_t>(prism::X86Gpr::RCX);
  constexpr size_t kRdx = static_cast<size_t>(prism::X86Gpr::RDX);
  constexpr size_t kRsi = static_cast<size_t>(prism::X86Gpr::RSI);
  constexpr size_t kRdi = static_cast<size_t>(prism::X86Gpr::RDI);

  // 1. I/O ports: dispatch through `env.io_ports` and enforce CPL <= IOPL.
  FakeIoPortDevice io_dev;
  ASSERT_TRUE(rig.io_ports.RegisterPortRange(0x03F8U, 8U, &io_dev).IsOk());
  prism::HelperX86IoOut(&rig.cpu, 0x03F8U, 0x41U, prism::PackX86IoOutArg(1U, 1U), 0x1000ULL);
  EXPECT_EQ(io_dev.writes_, 1U);
  EXPECT_EQ(io_dev.last_write_offset_, 0U);
  EXPECT_EQ(io_dev.last_write_val_, 0x41U);
  EXPECT_EQ(prism::HelperX86IoIn(&rig.cpu, 0x03F8U, 1U, 0x1000ULL, 1U), 0x41ULL);
  prism::HelperX86IoOut(&rig.cpu, 0x03FCU, 0x1234'5678U, prism::PackX86IoOutArg(4U, 1U), 0x1000ULL);
  EXPECT_EQ(prism::HelperX86IoIn(&rig.cpu, 0x03FCU, 4U, 0x1000ULL, 1U), 0x1234'5678ULL);

  // CPL 3 with IOPL 0 must raise `#GP(0)` on both IN and OUT.
  rig.sysregs.SetCpl(3U);
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1;
  prism::HelperX86IoIn(&rig.cpu, 0x03F8U, 1U, 0x2000ULL, 2U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  rig.cpu.trap_pending = false;
  prism::HelperX86IoOut(&rig.cpu, 0x03F8U, 0x55U, prism::PackX86IoOutArg(1U, 2U), 0x2000ULL);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  rig.cpu.trap_pending = false;

  // CPL 3 with IOPL 3 is permitted to access I/O ports.
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1 | prism::kX86RflagsIoplMask;
  prism::HelperX86IoOut(&rig.cpu, 0x03F8U, 0x7AU, prism::PackX86IoOutArg(1U, 1U), 0x2000ULL);
  EXPECT_FALSE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::HelperX86IoIn(&rig.cpu, 0x03F8U, 1U, 0x2000ULL, 1U), 0x7AULL);

  // Null `io_ports` returns all-1s floating bus value on read.
  rig.sysregs.SetCpl(0U);
  rig.env.io_ports = nullptr;
  EXPECT_EQ(prism::HelperX86IoIn(&rig.cpu, 0x03F8U, 2U, 0x1000ULL, 0U), 0xFFFFULL);
  rig.env.io_ports = &rig.io_ports;

  // 2. `DIV` / `IDIV` / `MUL128`.
  rig.cpu.gpr[kRax] = 0x1111'2222'0000'0019ULL;
  prism::HelperX86DivU64(&rig.cpu, 4U, 1U, 0x1000ULL, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRax], 0x1111'2222'0000'0106ULL);  // AH=1, AL=6, upper 48b preserved.

  rig.cpu.gpr[kRdx] = 0xFFFF'FFFF'FFFF'FFFFULL;
  rig.cpu.gpr[kRax] = 0xFFFF'FFFF'FFFF'FFFFULL;
  prism::HelperX86DivU64(&rig.cpu, 0ULL, 8U, 0x1000ULL, 0U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::DE));
  rig.cpu.trap_pending = false;

  // Overflow: hi == divisor -> `#DE`.
  rig.cpu.gpr[kRdx] = 5ULL;
  rig.cpu.gpr[kRax] = 0ULL;
  prism::HelperX86DivU64(&rig.cpu, 5ULL, 8U, 0x1000ULL, 0U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::DE));
  rig.cpu.trap_pending = false;

  // Signed 32-bit `IDIV` zero-extends upper 32 bits of `RAX`/`RDX`.
  rig.cpu.gpr[kRdx] = 0xFFFF'FFFF'FFFF'FFFFULL;
  rig.cpu.gpr[kRax] = 0xFFFF'FFFF'FFFF'FFE9ULL;  // -23
  prism::HelperX86DivS64(&rig.cpu, 5U, 4U, 0x1000ULL, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRax], static_cast<uint32_t>(-4));
  EXPECT_EQ(rig.cpu.gpr[kRdx], static_cast<uint32_t>(-3));

  // Signed 64-bit `IDIV` overflow (`-2^127 / -1`) raises `#DE` without host UB.
  rig.cpu.gpr[kRdx] = uint64_t{1} << 63;
  rig.cpu.gpr[kRax] = 0ULL;
  prism::HelperX86DivS64(&rig.cpu, ~uint64_t{0}, 8U, 0x1000ULL, 0U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::DE));
  rig.cpu.trap_pending = false;

  // `MUL128`: unsigned overflow sets CF|OF.
  EXPECT_EQ(prism::HelperX86Mul128(&rig.cpu, uint64_t{1} << 40, uint64_t{1} << 32, 0U, 0U), 0ULL);
  EXPECT_EQ(rig.cpu.gpr[kRdx], uint64_t{1} << 8);
  EXPECT_EQ(prism::ReadMaterializedRflags(rig.cpu) & (kCf | kOf), kCf | kOf);

  // 3. `REP` string ops: `MOVS`, `STOS`, `LODS`, `CMPS`, `SCAS` + precise fault.
  constexpr uint64_t kSrcBuf = 0x14000ULL;
  constexpr uint64_t kDstBuf = 0x15000ULL;
  for (uint64_t i = 0U; i < 4U; ++i) {
    ASSERT_TRUE(rig.bus.WritePhys(kSrcBuf + (i * 8U), 8U, 0x100ULL + i));
  }
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1;
  rig.cpu.gpr[kRsi] = kSrcBuf;
  rig.cpu.gpr[kRdi] = kDstBuf;
  rig.cpu.gpr[kRcx] = 4ULL;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::MOVS, 8U, prism::X86RepPrefix::REP, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);
  EXPECT_EQ(rig.cpu.gpr[kRsi], kSrcBuf + 32ULL);
  EXPECT_EQ(rig.cpu.gpr[kRdi], kDstBuf + 32ULL);
  uint64_t check = 0ULL;
  ASSERT_TRUE(rig.bus.ReadPhys(kDstBuf + 24ULL, 8U, check));
  EXPECT_EQ(check, 0x103ULL);

  // Backward `DF = 1` `STOS` (width 2).
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1 | prism::kX86RflagsDf;
  rig.cpu.gpr[kRdi] = kDstBuf + 6ULL;
  rig.cpu.gpr[kRax] = 0xBEEFULL;
  rig.cpu.gpr[kRcx] = 3ULL;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::STOS, 2U, prism::X86RepPrefix::REP, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRdi], kDstBuf);
  ASSERT_TRUE(rig.bus.ReadPhys(kDstBuf + 2ULL, 2U, check));
  EXPECT_EQ(check, 0xBEEFULL);

  // `REPE CMPS` stops at first mismatch (index 1).
  ASSERT_TRUE(rig.bus.WritePhys(kSrcBuf, 4U, 0xAAU));
  ASSERT_TRUE(rig.bus.WritePhys(kSrcBuf + 4U, 4U, 0xBBU));
  ASSERT_TRUE(rig.bus.WritePhys(kDstBuf, 4U, 0xAAU));
  ASSERT_TRUE(rig.bus.WritePhys(kDstBuf + 4U, 4U, 0xCCU));
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1;
  rig.cpu.gpr[kRsi] = kSrcBuf;
  rig.cpu.gpr[kRdi] = kDstBuf;
  rig.cpu.gpr[kRcx] = 4ULL;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::CMPS, 4U, prism::X86RepPrefix::REPE, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRcx], 2ULL);
  EXPECT_EQ(prism::ReadMaterializedRflags(rig.cpu) & kZf, 0ULL);

  // `REPNE SCAS` finds matching byte at index 2.
  ASSERT_TRUE(rig.bus.WritePhys(kDstBuf, 1U, 0x11U));
  ASSERT_TRUE(rig.bus.WritePhys(kDstBuf + 1U, 1U, 0x22U));
  ASSERT_TRUE(rig.bus.WritePhys(kDstBuf + 2U, 1U, 0x33U));
  rig.cpu.gpr[kRax] = 0x33ULL;
  rig.cpu.gpr[kRdi] = kDstBuf;
  rig.cpu.gpr[kRcx] = 5ULL;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::SCAS, 1U, prism::X86RepPrefix::REPNE, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRcx], 2ULL);
  EXPECT_NE(prism::ReadMaterializedRflags(rig.cpu) & kZf, 0ULL);

  // `REP STOS` faulting mid-loop on unmapped page `0x42000` leaves `RDI` and `RCX`
  // pointing at the faulting iteration (iteration 0 at `0x41FF8` succeeded).
  rig.cpu.gpr[kRdi] = 0x41000ULL + 0xFF8ULL;
  rig.cpu.gpr[kRcx] = 3ULL;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::STOS, 8U, prism::X86RepPrefix::REP, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::PF));
  EXPECT_EQ(rig.cpu.gpr[kRdi], 0x42000ULL);
  EXPECT_EQ(rig.cpu.gpr[kRcx], 2ULL);
  rig.cpu.trap_pending = false;

  // `REP` with `RCX == 0` performs zero iterations and does not fault on unmapped address.
  rig.cpu.gpr[kRdi] = 0x50000ULL;
  rig.cpu.gpr[kRcx] = 0ULL;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::STOS, 8U, prism::X86RepPrefix::REP, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_FALSE(rig.cpu.trap_pending);
  EXPECT_EQ(rig.cpu.gpr[kRdi], 0x50000ULL);

  // `LODS` (width 2) preserves upper 48 bits of `RAX`.
  ASSERT_TRUE(rig.bus.WritePhys(kSrcBuf, 2U, 0xCAFEU));
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1;
  rig.cpu.gpr[kRax] = 0x1234'5678'9ABC'0000ULL;
  rig.cpu.gpr[kRsi] = kSrcBuf;
  prism::HelperX86RepString(
      &rig.cpu,
      prism::PackX86RepStringArg(prism::X86StringOp::LODS, 2U, prism::X86RepPrefix::NONE, 8U, 0U),
      0x1000ULL, 0U, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRax], 0x1234'5678'9ABC'CAFEULL);
  EXPECT_EQ(rig.cpu.gpr[kRsi], kSrcBuf + 2ULL);

  // `stop_requested` mid-`REP` yields with return value `1`, rewinds `cpu.pc`,
  // retires `insns`, zeros `exec_budget`, and leaves remaining `RCX > 0`.
  std::atomic<bool> stop_flag{true};
  rig.env.stop_requested = &stop_flag;
  rig.cpu.pc = 0x9000ULL;
  rig.cpu.instret = 10ULL;
  rig.cpu.exec_budget = 50;
  rig.cpu.gpr[kRdi] = kDstBuf;
  rig.cpu.gpr[kRax] = 0x5AULL;
  rig.cpu.gpr[kRcx] = 4ULL;
  EXPECT_EQ(prism::HelperX86RepString(&rig.cpu,
                                      prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U,
                                                                 prism::X86RepPrefix::REP, 8U, 3U),
                                      0x1234ULL, 0U, 0U),
            1ULL);
  EXPECT_EQ(rig.cpu.pc, 0x1234ULL);
  EXPECT_EQ(rig.cpu.instret, 13ULL);
  EXPECT_EQ(rig.cpu.exec_budget, 0);
  EXPECT_EQ(rig.cpu.gpr[kRcx], 3ULL);
  EXPECT_EQ(rig.cpu.gpr[kRdi], kDstBuf + 1ULL);

  // `stop_requested` observed on the final iteration (`RCX == 0`) completes
  // cleanly with return value `0` without rewinding `cpu.pc`.
  rig.cpu.pc = 0x9000ULL;
  rig.cpu.exec_budget = 50;
  rig.cpu.gpr[kRdi] = kDstBuf;
  rig.cpu.gpr[kRcx] = 1ULL;
  EXPECT_EQ(prism::HelperX86RepString(&rig.cpu,
                                      prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U,
                                                                 prism::X86RepPrefix::REP, 8U, 3U),
                                      0x1234ULL, 0U, 0U),
            0ULL);
  EXPECT_EQ(rig.cpu.pc, 0x9000ULL);
  EXPECT_EQ(rig.cpu.exec_budget, 0);
  EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);
  rig.env.stop_requested = nullptr;

  // 4. `AtomicRmw` / `Cmpxchg` / `Cmpxchg16b`.
  constexpr uint64_t kAmoAddr = 0x16000ULL;
  ASSERT_TRUE(rig.bus.WritePhys(kAmoAddr, 8U, 10ULL));
  const uint64_t old_v = prism::HelperX86AtomicRmw(
      &rig.cpu, kAmoAddr, prism::PackX86AtomicArg(8U, prism::X86AtomicOp::ADD, false, 0U), 5ULL,
      0x1000ULL);
  EXPECT_EQ(old_v, 10ULL);
  EXPECT_EQ(prism::ReadMaterializedRflags(rig.cpu) & kZf, 0ULL);

  rig.cpu.gpr[kRax] = 15ULL;
  EXPECT_EQ(prism::HelperX86Cmpxchg(&rig.cpu, kAmoAddr, prism::PackX86CmpxchgArg(8U, false, 0U),
                                    42ULL, 0x1000ULL),
            1ULL);
  EXPECT_NE(prism::ReadMaterializedRflags(rig.cpu) & kZf, 0ULL);

  rig.cpu.gpr[kRax] = 99ULL;
  EXPECT_EQ(prism::HelperX86Cmpxchg(&rig.cpu, kAmoAddr, prism::PackX86CmpxchgArg(8U, false, 0U),
                                    77ULL, 0x1000ULL),
            0ULL);
  EXPECT_EQ(rig.cpu.gpr[kRax], 42ULL);
  EXPECT_EQ(prism::ReadMaterializedRflags(rig.cpu) & kZf, 0ULL);

  ASSERT_TRUE(rig.bus.WritePhys(kAmoAddr + 8ULL, 8U, 100ULL));
  rig.cpu.gpr[kRax] = 42ULL;
  rig.cpu.gpr[kRdx] = 100ULL;
  rig.cpu.gpr[kRbx] = 1ULL;
  rig.cpu.gpr[kRcx] = 2ULL;
  EXPECT_EQ(prism::HelperX86Cmpxchg16b(&rig.cpu, kAmoAddr, 0ULL, 0x1000ULL, 0U), 1ULL);
  EXPECT_NE(prism::ReadMaterializedRflags(rig.cpu) & kZf, 0ULL);

  // 5. `RDMSR` / `WRMSR` / `ReadCr` / `WriteCr` / `CPUID` / `RDTSC` / `INVLPG` / `HLT`.
  prism::HelperX86Wrmsr(&rig.cpu, prism::kX86MsrKernelGsBase, 0xFFFF'8880'0000'5000ULL, 0x1000ULL,
                        0U);
  prism::HelperX86Rdmsr(&rig.cpu, prism::kX86MsrKernelGsBase, 0x1000ULL, 0U, 0U);
  EXPECT_EQ(rig.cpu.gpr[kRax], 0x0000'5000ULL);
  EXPECT_EQ(rig.cpu.gpr[kRdx], 0xFFFF'8880ULL);

  prism::HelperX86WriteCr(&rig.cpu, 3U, X86TestRig::kPml4Pa, 0x1000ULL, 0U);
  EXPECT_EQ(prism::HelperX86ReadCr(&rig.cpu, 3U, 0x1000ULL, 0U, 0U), X86TestRig::kPml4Pa);
  prism::HelperX86WriteCr(&rig.cpu, 0U, uint64_t{1} << 40, 0x1000ULL, 0U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  rig.cpu.trap_pending = false;

  rig.cpu.gpr[kRax] = 0U;
  rig.cpu.gpr[kRcx] = 0U;
  prism::HelperX86Cpuid(&rig.cpu, 0U, 0U, 0U, 0U);
  EXPECT_GE(rig.cpu.gpr[kRax], 0x16ULL);

  rig.env.tsc_source = []() { return 0x1'0000'1234ULL; };
  EXPECT_EQ(prism::HelperX86Rdtsc(&rig.cpu, 0U, 0U, 0U, 0U), 0x1'0000'1234ULL);
  EXPECT_EQ(rig.cpu.gpr[kRax], 0x1234ULL);
  EXPECT_EQ(rig.cpu.gpr[kRdx], 0x1ULL);

  prism::HelperX86Swapgs(&rig.cpu, 0x1000ULL, 0U, 0U, 0U);
  EXPECT_EQ(prism::X86GsBase(rig.cpu), 0xFFFF'8880'0000'5000ULL);

  prism::HelperX86Hlt(&rig.cpu, 0x1001ULL, 0x1000ULL, 1U, 0U);
  EXPECT_TRUE(rig.env.hlt_requested);
  EXPECT_EQ(rig.cpu.pc, 0x1001ULL);

  // 6. Slow-path loads/stores (including SS non-canonical `#SS(0)` via `mem_flags`
  //    and `tlb_misses` telemetry), `LGDT`/`LTR`/`LoadSeg`, `INVLPG`,
  //    `ComputeRflags`/`EvalCond`, `SYSCALL`/`SYSRET` `on_priv_change`, and `Trap`.
  prism::ExecStats slow_stats{};
  rig.env.stats = &slow_stats;
  const uint64_t ss_mem_arg = prism::PackMemArg(prism::MemWidth::U64, 0U, prism::kX86MemFlagSsSeg);
  EXPECT_EQ(prism::UnpackMemWidth(ss_mem_arg), prism::MemWidth::U64);
  EXPECT_EQ(prism::UnpackMemInsns(ss_mem_arg), 0U);
  EXPECT_EQ(prism::UnpackMemFlags(ss_mem_arg), prism::kX86MemFlagSsSeg);

  prism::HelperX86StoreSlow(&rig.cpu, kAmoAddr, 0xDEAD'BEEF'CAFE'BABEULL,
                            prism::PackMemArg(prism::MemWidth::U64, 0U), 0x1000ULL);
  EXPECT_EQ(prism::HelperX86LoadSlow(&rig.cpu, kAmoAddr,
                                     prism::PackMemArg(prism::MemWidth::U64, 0U), 0x1000ULL, 0U),
            0xDEAD'BEEF'CAFE'BABEULL);
  EXPECT_EQ(slow_stats.tlb_misses, 2ULL);
  prism::HelperX86StoreSlow(&rig.cpu, 0x0000'8000'0000'0000ULL, 1ULL, ss_mem_arg, 0x1000ULL);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::SS));
  rig.cpu.trap_pending = false;
  prism::HelperX86LoadSlow(&rig.cpu, 0x0000'8000'0000'0000ULL, ss_mem_arg, 0x1000ULL, 0U);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::SS));
  EXPECT_EQ(slow_stats.tlb_misses, 4ULL);
  rig.cpu.trap_pending = false;
  rig.env.stats = nullptr;

  EXPECT_EQ(prism::HelperX86ComputeRflags(&rig.cpu, static_cast<uint64_t>(X86CcOp::SUB64), 0ULL,
                                          5ULL, 5ULL),
            kZf | kPf);
  prism::X86Rflags(rig.cpu) = prism::kX86RflagsReserved1 | kZf;
  prism::X86CcOpSlot(rig.cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
  EXPECT_EQ(prism::HelperX86EvalCond(&rig.cpu, 0x4U, 0U, 0U, 0U), 1ULL);

  // `LGDT` 10-byte descriptor load.
  constexpr uint64_t kDescPtrAddr = 0x17000ULL;
  const uint16_t new_limit = 0x003FU;
  const uint64_t new_base = X86TestRig::kGdtPa;
  ASSERT_TRUE(rig.bus.WritePhys(kDescPtrAddr, 2U, new_limit));
  ASSERT_TRUE(rig.bus.WritePhys(kDescPtrAddr + 2U, 8U, new_base));
  prism::HelperX86LgdtLidt(&rig.cpu, kDescPtrAddr, prism::PackX86DescTableArg(false, true, 0U),
                           0x1000ULL, 0U);
  EXPECT_EQ(rig.sysregs.Gdtr().base, new_base);
  EXPECT_EQ(rig.sysregs.Gdtr().limit, new_limit);

  // `LTR` loads available TSS64 descriptor and sets busy bit (0x89 -> 0x8B) in guest GDT.
  prism::HelperX86LtrLldt(&rig.cpu, 0x28U, prism::PackX86SysSelArg(true, 0U), 0x1000ULL, 0U);
  EXPECT_FALSE(rig.cpu.trap_pending);
  uint64_t gdt_tss_attr = 0ULL;
  ASSERT_TRUE(rig.bus.ReadPhys(X86TestRig::kGdtPa + 0x28U + 5U, 1U, gdt_tss_attr));
  EXPECT_EQ(gdt_tss_attr, 0x8BU);

  // `LoadSeg` loads data segment `DS = 0x10`.
  prism::HelperX86LoadSeg(&rig.cpu, 0x10U, prism::PackX86LoadSegArg(X86Seg::DS, 0U), 0x1000ULL, 0U);
  EXPECT_FALSE(rig.cpu.trap_pending);
  EXPECT_EQ(rig.sysregs.Seg(X86Seg::DS).selector, 0x10U);

  // `INVLPG` invokes `on_flush_vaddr_page` hook.
  uint64_t flushed_va = 0ULL;
  rig.env.on_flush_vaddr_page = [&](uint64_t va, bool /*napot*/, bool /*asid*/) {
    flushed_va = va;
  };
  prism::HelperX86Invlpg(&rig.cpu, 0x14000ULL, 0x1000ULL, 0U, 0U);
  EXPECT_EQ(flushed_va, 0x14000ULL);

  // `ApplySysRegChanges` fires `on_priv_change` with the 3-bank priv ID on `CR0.PG` flips
  // (`kPrivBankMachine = 2` <-> `kPrivBankSupervisor = 1`) in non-64 Compatibility Mode.
  std::vector<uint8_t> bank_events;
  rig.env.on_priv_change = [&](uint8_t bank) { bank_events.push_back(bank); };
  const auto saved_cs = rig.sysregs.Seg(X86Seg::CS);
  rig.sysregs.SetSeg(
      X86Seg::CS,
      prism::X86SegDesc{0x08U, 0ULL, 0xFFFF'FFFFU,
                        prism::x86_seg_flag::kP | prism::x86_seg_flag::kS |
                            prism::x86_seg_flag::kDb | prism::x86_seg_flag::kTypeCodeReadExec});
  prism::HelperX86WriteCr(&rig.cpu, 0ULL, rig.sysregs.Cr0() & ~prism::kX86Cr0Pg, 0x1000ULL, 0U);
  ASSERT_FALSE(rig.cpu.trap_pending);
  prism::HelperX86WriteCr(&rig.cpu, 0ULL, rig.sysregs.Cr0() | prism::kX86Cr0Pg, 0x1000ULL, 0U);
  ASSERT_FALSE(rig.cpu.trap_pending);
  EXPECT_EQ(bank_events, (std::vector<uint8_t>{2U, 1U}));
  rig.sysregs.SetSeg(X86Seg::CS, saved_cs);
  rig.env.on_priv_change = {};

  // `HelperX86Syscall` / `HelperX86Sysret` fire `on_priv_change` on CPL transitions.
  uint32_t msr_chg = 0U;
  ASSERT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrEfer, rig.sysregs.Efer() | prism::kX86EferSce,
                                   rig.cpu, msr_chg));
  ASSERT_TRUE(rig.sysregs.WriteMsr(
      prism::kX86MsrStar, (uint64_t{0x0010U} << 48) | (uint64_t{0x0008U} << 32), rig.cpu, msr_chg));
  ASSERT_TRUE(
      rig.sysregs.WriteMsr(prism::kX86MsrLstar, X86TestRig::kSyscallEntry, rig.cpu, msr_chg));
  std::vector<uint8_t> priv_events;
  rig.env.on_priv_change = [&](uint8_t bank) { priv_events.push_back(bank); };
  rig.EnterRing3(X86TestRig::kUserRip, X86TestRig::kUserStackTop,
                 prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
  EXPECT_EQ(
      prism::HelperX86Syscall(&rig.cpu, X86TestRig::kUserRip + 2ULL, X86TestRig::kUserRip, 1U, 0U),
      X86TestRig::kSyscallEntry);
  EXPECT_EQ(prism::HelperX86Sysret(&rig.cpu, 1U, X86TestRig::kSyscallEntry, 1U, 0U),
            X86TestRig::kUserRip + 2ULL);
  ASSERT_EQ(priv_events.size(), 2U);
  EXPECT_EQ(priv_events[0], 1U);  // Entered supervisor.
  EXPECT_EQ(priv_events[1], 0U);  // Returned to user.

  // `HelperX86Trap` sets pending trap cleanly and stops slice budget.
  rig.cpu.exec_budget = 10;
  prism::HelperX86Trap(&rig.cpu, prism::PackX86TrapCode(6U, false, 0U), 0ULL, 1U, 0x2000ULL);
  EXPECT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code), 6U);
  EXPECT_EQ(rig.cpu.exec_budget, 0);
}

TEST(X86SysRegsTest, PseTopologyCpuidLinuxBootMsrsAndApicBaseRelocationFlush) {
  CpuState cpu{};
  uint32_t msr_chg = 0U;
  uint64_t val = 0ULL;

  // 1. Single-CPU defaults: PSE advertised, HTT clear, 1 logical processor.
  X86SysRegBank single(/*cpu_id=*/0U, X86CpuFeatures::X86_64V2(), /*num_cpus=*/1U);
  EXPECT_EQ(single.NumCpus(), 1U);
  const auto s1 = single.ExecuteCpuid(0x01U, 0x00U);
  EXPECT_NE(s1.edx & (1U << 3), 0U);   // PSE
  EXPECT_EQ(s1.edx & (1U << 28), 0U);  // HTT clear for single CPU
  EXPECT_EQ((s1.ebx >> 16) & 0xFFU, 1U);
  const auto s0b = single.ExecuteCpuid(0x0BU, 1U);
  EXPECT_EQ(s0b.eax, 0U);
  EXPECT_EQ(s0b.ebx, 1U);

  // SetNumCpus(0) clamps to 1.
  single.SetNumCpus(0U);
  EXPECT_EQ(single.NumCpus(), 1U);

  // 2. Multi-CPU topology: non-power-of-two num_cpus rounds EBX[23:16] via bit_ceil,
  //    sets HTT, and publishes exact count + package APIC-ID shift in CPUID.0BH subleaf 1.
  X86SysRegBank smp3(/*cpu_id=*/2U, X86CpuFeatures::X86_64V2(), /*num_cpus=*/3U);
  EXPECT_EQ(smp3.NumCpus(), 3U);
  const auto m1 = smp3.ExecuteCpuid(0x01U, 0x00U);
  EXPECT_EQ((m1.ebx >> 24) & 0xFFU, 2U);
  EXPECT_EQ((m1.ebx >> 16) & 0xFFU, 4U);  // bit_ceil(3) = 4
  EXPECT_NE(m1.edx & (1U << 3), 0U);      // PSE
  EXPECT_NE(m1.edx & (1U << 28), 0U);     // HTT
  const auto m3_0b = smp3.ExecuteCpuid(0x0BU, 1U);
  EXPECT_EQ(m3_0b.eax, 2U);
  EXPECT_EQ(m3_0b.ebx, 3U);

  X86SysRegBank smp4(/*cpu_id=*/1U, X86CpuFeatures::X86_64V2(), /*num_cpus=*/4U);
  EXPECT_EQ((smp4.ExecuteCpuid(0x01U, 0x00U).ebx >> 16) & 0xFFU, 4U);
  const auto m4_0b = smp4.ExecuteCpuid(0x0BU, 1U);
  EXPECT_EQ(m4_0b.eax, 2U);
  EXPECT_EQ(m4_0b.ebx, 4U);

  X86SysRegBank smp8(/*cpu_id=*/7U, X86CpuFeatures::X86_64V2(), /*num_cpus=*/8U);
  EXPECT_EQ((smp8.ExecuteCpuid(0x01U, 0x00U).ebx >> 16) & 0xFFU, 8U);
  const auto m8_0b = smp8.ExecuteCpuid(0x0BU, 1U);
  EXPECT_EQ(m8_0b.eax, 3U);
  EXPECT_EQ(m8_0b.ebx, 8U);

  // Values above 128 clamp CPUID.01H:EBX[23:16] to 128 instead of wrapping to 0.
  X86SysRegBank smp129(/*cpu_id=*/0U, X86CpuFeatures::X86_64V2(), /*num_cpus=*/129U);
  EXPECT_EQ((smp129.ExecuteCpuid(0x01U, 0x00U).ebx >> 16) & 0xFFU, 128U);

  // 3. IA32_MTRRCAP (0xFE): read-only 0.
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrMtrrCap, cpu, val));
  EXPECT_EQ(val, 0ULL);
  EXPECT_FALSE(single.WriteMsr(prism::kX86MsrMtrrCap, 0x0008ULL, cpu, msr_chg));

  // 4. IA32_MTRR_DEF_TYPE (0x2FF): reset = 0x0806 (E=1, FE=0, WB=6), validate bits & types.
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrMtrrDefType, cpu, val));
  EXPECT_EQ(val, 0x0806ULL);
  for (uint64_t ok_val :
       {0x0000ULL, 0x0800ULL, 0x0801ULL, 0x0804ULL, 0x0805ULL, 0x0806ULL, 0x0C06ULL}) {
    ASSERT_TRUE(single.WriteMsr(prism::kX86MsrMtrrDefType, ok_val, cpu, msr_chg));
    ASSERT_TRUE(single.ReadMsr(prism::kX86MsrMtrrDefType, cpu, val));
    EXPECT_EQ(val, ok_val);
  }
  for (uint64_t bad_val :
       {0x1006ULL, 0x0106ULL, 0x0206ULL, 0x0802ULL, 0x0803ULL, 0x0807ULL, 0x08FFULL}) {
    EXPECT_FALSE(single.WriteMsr(prism::kX86MsrMtrrDefType, bad_val, cpu, msr_chg));
  }

  // 5. IA32_SYSENTER_{CS,ESP,EIP} (0x174..0x176): validation, read/write, and reset.
  EXPECT_FALSE(single.WriteMsr(prism::kX86MsrSysenterCs, uint64_t{1} << 32, cpu, msr_chg));
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrSysenterCs, 0x10ULL, cpu, msr_chg));
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrSysenterCs, cpu, val));
  EXPECT_EQ(val, 0x10ULL);

  EXPECT_FALSE(single.WriteMsr(prism::kX86MsrSysenterEsp, 0x0001'0000'0000'0000ULL, cpu, msr_chg));
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrSysenterEsp, 0xFFFF'8880'0001'0000ULL, cpu, msr_chg));
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrSysenterEsp, cpu, val));
  EXPECT_EQ(val, 0xFFFF'8880'0001'0000ULL);

  EXPECT_FALSE(single.WriteMsr(prism::kX86MsrSysenterEip, 0x0000'8000'0000'0000ULL, cpu, msr_chg));
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrSysenterEip, 0xFFFF'FFFF'8100'0000ULL, cpu, msr_chg));
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrSysenterEip, cpu, val));
  EXPECT_EQ(val, 0xFFFF'FFFF'8100'0000ULL);

  single.ResetToLongMode(cpu, 0x1000ULL, 0ULL, 0ULL);
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrSysenterCs, cpu, val));
  EXPECT_EQ(val, 0ULL);
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrSysenterEsp, cpu, val));
  EXPECT_EQ(val, 0ULL);
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrSysenterEip, cpu, val));
  EXPECT_EQ(val, 0ULL);
  ASSERT_TRUE(single.ReadMsr(prism::kX86MsrMtrrDefType, cpu, val));
  EXPECT_EQ(val, 0x0806ULL);

  // 6. IA32_APIC_BASE relocation / enable toggle emits kTlbFlushAll + kIrqStateChanged.
  const uint64_t orig_apic = single.ApicBase();
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrApicBase, orig_apic, cpu, msr_chg));
  EXPECT_EQ(msr_chg, chg::kNone);

  // Toggling BSP bit alone does not alter MMIO routing so TLB flush is not required.
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrApicBase, orig_apic ^ X86SysRegBank::kApicBaseBsp, cpu,
                              msr_chg));
  EXPECT_EQ(msr_chg, chg::kIrqStateChanged);

  // Disabling xAPIC emits kTlbFlushAll.
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrApicBase, orig_apic & ~X86SysRegBank::kApicBaseEnable,
                              cpu, msr_chg));
  EXPECT_EQ(msr_chg, chg::kIrqStateChanged | chg::kTlbFlushAll);

  // Relocating xAPIC base emits kTlbFlushAll.
  ASSERT_TRUE(single.WriteMsr(prism::kX86MsrApicBase,
                              0x0000'0000'0005'0000ULL | X86SysRegBank::kApicBaseEnable, cpu,
                              msr_chg));
  EXPECT_EQ(msr_chg, chg::kIrqStateChanged | chg::kTlbFlushAll);

  // 7. HelperX86Wrmsr(IA32_APIC_BASE) in flat mode (CR0.PG == 0) must flush MACHINE bank.
  prism::AddressSpace bus(0x0ULL, 2ULL * 1024ULL * 1024ULL);
  prism::SoftTlb tlb;
  prism::X86Mmu mmu(bus, tlb);
  X86SysRegBank flat_sys(0U);
  FakeApic flat_apic;
  flat_apic.apic_base_ = X86SysRegBank::kDefaultApicBase | X86SysRegBank::kApicBaseBsp;
  flat_sys.SetApicTarget(&flat_apic);
  CpuState flat_cpu{};
  flat_sys.ResetToLongMode(flat_cpu, 0x1000ULL, /*cr3=*/0ULL, 0ULL);
  mmu.SyncActiveTlb(flat_cpu, flat_sys);

  prism::X86RuntimeEnv env{};
  env.sysregs = &flat_sys;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &bus;
  flat_cpu.machine_ptr = &env;

  constexpr uint64_t kDramTargetPage = 0x0002'0000ULL;
  uint64_t tmp = 0ULL;
  ASSERT_TRUE(mmu.Load(flat_cpu, flat_sys, kDramTargetPage, prism::MemWidth::U64, tmp));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::MACHINE, kDramTargetPage).read_tag, kDramTargetPage);

  prism::HelperX86Wrmsr(&flat_cpu, prism::kX86MsrApicBase,
                        kDramTargetPage | X86SysRegBank::kApicBaseEnable, 0x1000ULL, 0U);
  EXPECT_FALSE(flat_cpu.trap_pending);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::MACHINE, kDramTargetPage).read_tag, prism::kInvalidTlbTag);
}

TEST(X86RuntimeHelpersTest, BulkRepMovsStosMultiPageOverlapWrapSmcWatchpointAndFaults) {
  constexpr size_t kRax = static_cast<size_t>(prism::X86Gpr::RAX);
  constexpr size_t kRcx = static_cast<size_t>(prism::X86Gpr::RCX);
  constexpr size_t kRsi = static_cast<size_t>(prism::X86Gpr::RSI);
  constexpr size_t kRdi = static_cast<size_t>(prism::X86Gpr::RDI);

  X86TestRig rig;
  std::vector<uint64_t> smc_pages;
  prism::X86Mmu mmu_with_smc(rig.bus, rig.tlb,
                             [&](uint64_t pa) { smc_pages.push_back(pa & ~prism::kPageMask); });
  rig.env.mmu = &mmu_with_smc;
  mmu_with_smc.SyncActiveTlb(rig.cpu, rig.sysregs);

  // 1. Multi-page `REP STOS` across widths 1/2/4/8 with aligned & unaligned page-straddling offsets
  //    in both paged (`CR0.PG == 1`) and flat (`CR0.PG == 0`) modes.
  for (bool paged : {true, false}) {
    if (paged) {
      rig.sysregs.ResetToLongMode(rig.cpu, 0x1000ULL, X86TestRig::kPml4Pa, X86TestRig::kGdtPa);
    } else {
      rig.sysregs.ResetToLongMode(rig.cpu, 0x1000ULL, /*cr3=*/0ULL, X86TestRig::kGdtPa);
    }
    rig.cpu.machine_ptr = &rig.env;
    mmu_with_smc.SyncActiveTlb(rig.cpu, rig.sysregs);

    constexpr uint64_t kFillBase = 0x20000ULL;
    for (uint8_t width : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      for (uint64_t misalign : {0ULL, 3ULL}) {
        const uint64_t start = kFillBase + misalign;
        const uint64_t count = (10U * 1024U) / width;  // Spans 3 pages (> 8 KiB)
        const uint64_t pattern = 0x1122'3344'5566'7788ULL;
        uint8_t* raw = rig.bus.DramHostPtr(kFillBase, 16U * 1024U);
        ASSERT_NE(raw, nullptr);
        std::memset(raw, 0x00, 16U * 1024U);

        prism::X86Rflags(rig.cpu) &= ~prism::kX86RflagsDf;
        rig.cpu.gpr[kRax] = pattern;
        rig.cpu.gpr[kRdi] = start;
        rig.cpu.gpr[kRcx] = count;
        rig.cpu.trap_pending = false;

        const uint64_t arg = prism::PackX86RepStringArg(prism::X86StringOp::STOS, width,
                                                        prism::X86RepPrefix::REP, 8U, 0U);
        EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, arg, 0x1000ULL, 0U, 0U), 0ULL);
        EXPECT_FALSE(rig.cpu.trap_pending);
        EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);
        EXPECT_EQ(rig.cpu.gpr[kRdi], start + count * width);

        for (uint64_t i = 0U; i < count; ++i) {
          uint64_t got = 0ULL;
          std::memcpy(&got, raw + misalign + i * width, width);
          const uint64_t mask = (width == 8U) ? ~0ULL : ((uint64_t{1} << (width * 8U)) - 1ULL);
          ASSERT_EQ(got, pattern & mask)
              << "paged=" << paged << " width=" << static_cast<int>(width) << " i=" << i;
        }
        // Guard bytes before and after the filled region must stay zero.
        for (uint64_t b = 0U; b < misalign; ++b) {
          EXPECT_EQ(raw[b], 0U);
        }
        EXPECT_EQ(raw[misalign + count * width], 0U);
      }
    }
  }

  // Restore paged Long Mode for remaining tests.
  rig.sysregs.ResetToLongMode(rig.cpu, 0x1000ULL, X86TestRig::kPml4Pa, X86TestRig::kGdtPa);
  rig.cpu.machine_ptr = &rig.env;
  mmu_with_smc.SyncActiveTlb(rig.cpu, rig.sysregs);

  // 2. Multi-page `REP MOVS` across widths 1/2/4/8 with unaligned cross-page offsets.
  {
    constexpr uint64_t kSrcBase = 0x20000ULL;
    constexpr uint64_t kDstBase = 0x24000ULL;
    uint8_t* src_ram = rig.bus.DramHostPtr(kSrcBase, 12U * 1024U);
    uint8_t* dst_ram = rig.bus.DramHostPtr(kDstBase, 12U * 1024U);
    ASSERT_NE(src_ram, nullptr);
    ASSERT_NE(dst_ram, nullptr);
    for (size_t i = 0U; i < 12U * 1024U; ++i) {
      src_ram[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
    }

    for (uint8_t width : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      std::memset(dst_ram, 0x00, 12U * 1024U);
      const uint64_t src_off = 5U;
      const uint64_t dst_off = 11U;
      const uint64_t count = (9U * 1024U) / width;

      prism::X86Rflags(rig.cpu) &= ~prism::kX86RflagsDf;
      rig.cpu.gpr[kRsi] = kSrcBase + src_off;
      rig.cpu.gpr[kRdi] = kDstBase + dst_off;
      rig.cpu.gpr[kRcx] = count;
      const uint64_t arg = prism::PackX86RepStringArg(prism::X86StringOp::MOVS, width,
                                                      prism::X86RepPrefix::REP, 8U, 0U);
      EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, arg, 0x1000ULL, 0U, 0U), 0ULL);
      EXPECT_FALSE(rig.cpu.trap_pending);
      EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);
      EXPECT_EQ(rig.cpu.gpr[kRsi], kSrcBase + src_off + count * width);
      EXPECT_EQ(rig.cpu.gpr[kRdi], kDstBase + dst_off + count * width);
      EXPECT_EQ(std::memcmp(dst_ram + dst_off, src_ram + src_off, count * width), 0);
    }
  }

  // 3. Self-copy (`dst == src`), backward overlap (`dst < src`), forward overlap (`dst > src`),
  //    and descending `DF = 1`.
  {
    constexpr uint64_t kBufBase = 0x28000ULL;
    uint8_t* buf = rig.bus.DramHostPtr(kBufBase, 4096U);
    ASSERT_NE(buf, nullptr);

    // 3a. Self-copy (`dst == src`): no-op on data, registers advance cleanly.
    std::array<uint8_t, 64> orig{};
    for (size_t i = 0U; i < orig.size(); ++i) {
      orig[i] = static_cast<uint8_t>(i + 1U);
    }
    std::memcpy(buf, orig.data(), orig.size());
    prism::X86Rflags(rig.cpu) &= ~prism::kX86RflagsDf;
    rig.cpu.gpr[kRsi] = kBufBase;
    rig.cpu.gpr[kRdi] = kBufBase;
    rig.cpu.gpr[kRcx] = 8ULL;
    const uint64_t movsq =
        prism::PackX86RepStringArg(prism::X86StringOp::MOVS, 8U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, movsq, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_EQ(std::memcmp(buf, orig.data(), orig.size()), 0);
    EXPECT_EQ(rig.cpu.gpr[kRsi], kBufBase + 64ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], kBufBase + 64ULL);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);

    // 3b. Backward overlap (`dst < src`), including sub-width shift (`src - dst = 4 < width = 8`).
    std::array<uint8_t, 128> expected{};
    for (size_t i = 0U; i < expected.size(); ++i) {
      buf[i] = static_cast<uint8_t>((i * 7U + 3U) & 0xFFU);
      expected[i] = buf[i];
    }
    // Exact scalar reference for `width = 8, count = 12, src = 4, dst = 0`.
    for (size_t i = 0U; i < 12U; ++i) {
      uint64_t tmp = 0ULL;
      std::memcpy(&tmp, expected.data() + 4U + i * 8U, 8U);
      std::memcpy(expected.data() + i * 8U, &tmp, 8U);
    }
    rig.cpu.gpr[kRsi] = kBufBase + 4ULL;
    rig.cpu.gpr[kRdi] = kBufBase;
    rig.cpu.gpr[kRcx] = 12ULL;
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, movsq, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_EQ(std::memcmp(buf, expected.data(), expected.size()), 0);

    // 3c. Forward overlap (`src < dst < src + len`): MUST repeat pattern like scalar `REP MOVSB`.
    std::memset(buf, 0x00, 64U);
    buf[0] = 0xAAU;
    buf[1] = 0xBBU;
    buf[2] = 0xCCU;
    rig.cpu.gpr[kRsi] = kBufBase;
    rig.cpu.gpr[kRdi] = kBufBase + 3ULL;
    rig.cpu.gpr[kRcx] = 30ULL;
    const uint64_t movsb =
        prism::PackX86RepStringArg(prism::X86StringOp::MOVS, 1U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, movsb, 0x1000ULL, 0U, 0U), 0ULL);
    const uint8_t pattern3[3] = {0xAAU, 0xBBU, 0xCCU};
    for (size_t i = 0U; i < 33U; ++i) {
      EXPECT_EQ(buf[i], pattern3[i % 3U]) << "forward overlap mismatch at byte " << i;
    }

    // 3d. `DF = 1` descending `REP STOSB` and `REP MOVSB`.
    std::memset(buf, 0x00, 64U);
    prism::X86Rflags(rig.cpu) |= prism::kX86RflagsDf;
    rig.cpu.gpr[kRax] = 0x5AU;
    rig.cpu.gpr[kRdi] = kBufBase + 15ULL;
    rig.cpu.gpr[kRcx] = 8ULL;
    const uint64_t stosb =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosb, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], kBufBase + 7ULL);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);
    for (size_t i = 8U; i <= 15U; ++i) {
      EXPECT_EQ(buf[i], 0x5AU);
    }
    EXPECT_EQ(buf[7], 0x00U);
    EXPECT_EQ(buf[16], 0x00U);
    prism::X86Rflags(rig.cpu) &= ~prism::kX86RflagsDf;
  }

  // 4. `addr_size = 2` (16-bit wraparound across `0xFFFF -> 0x0000`, preserving upper 48 bits)
  //    and `addr_size = 4` (32-bit zero-extension of `RSI`/`RDI`/`RCX`).
  {
    // Switch to Real Mode (`ES.base = 0x30000`) to test 16-bit `DI` wraparound cleanly.
    rig.sysregs.ResetToRealMode(rig.cpu, 0x0000U);
    prism::X86SegDesc es_desc = rig.sysregs.Seg(X86Seg::ES);
    es_desc.base = 0x30000ULL;
    rig.sysregs.SetSeg(X86Seg::ES, es_desc);
    rig.cpu.machine_ptr = &rig.env;
    mmu_with_smc.SyncActiveTlb(rig.cpu, rig.sysregs);

    uint8_t* seg_ram = rig.bus.DramHostPtr(0x30000ULL, 0x1'0008U);
    ASSERT_NE(seg_ram, nullptr);
    std::memset(seg_ram, 0x00, 0x1'0008U);

    // 4a. Aligned 16-bit wrap: `DI = 0xFFF0`, `width = 2`, `CX = 16` -> fills `[0xFFF0..0xFFFF]`
    //     and wraps cleanly to `[0x0000..0x000F]`.
    prism::X86Rflags(rig.cpu) &= ~prism::kX86RflagsDf;
    rig.cpu.gpr[kRax] = 0xCAFEULL;
    rig.cpu.gpr[kRdi] = 0xDEAD'BEEF'1234'FFF0ULL;
    rig.cpu.gpr[kRcx] = 0xAAAA'BBBB'CCCC'0010ULL;
    const uint64_t stosw16 =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 2U, prism::X86RepPrefix::REP, 2U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosw16, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 0xAAAA'BBBB'CCCC'0000ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], 0xDEAD'BEEF'1234'0010ULL);
    for (uint32_t off = 0xFFF0U; off < 0x10000U; off += 2U) {
      uint16_t v = 0U;
      std::memcpy(&v, seg_ram + off, 2U);
      EXPECT_EQ(v, 0xCAFEU);
    }
    for (uint32_t off = 0x0000U; off < 0x0010U; off += 2U) {
      uint16_t v = 0U;
      std::memcpy(&v, seg_ram + off, 2U);
      EXPECT_EQ(v, 0xCAFEU);
    }

    // 4b. Wrap-straddling 16-bit element: `DI = 0xFFFE`, `width = 4`, `CX = 6`.
    std::memset(seg_ram, 0x00, 0x1'0008U);
    rig.cpu.gpr[kRax] = 0x1234'5678ULL;
    rig.cpu.gpr[kRdi] = 0x5555'6666'7777'FFFEULL;
    rig.cpu.gpr[kRcx] = 0x1111'2222'3333'0006ULL;
    const uint64_t stosd16 =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 4U, prism::X86RepPrefix::REP, 2U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosd16, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 0x1111'2222'3333'0000ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], 0x5555'6666'7777'0016ULL);
    uint32_t straddle_val = 0U;
    std::memcpy(&straddle_val, seg_ram + 0xFFFEU, 4U);
    EXPECT_EQ(straddle_val, 0x1234'5678U);
    uint32_t next_val = 0U;
    std::memcpy(&next_val, seg_ram + 0x0002U, 4U);
    EXPECT_EQ(next_val, 0x1234'5678U);

    // 4c. `addr_size = 4` in Long Mode zeroes upper 32 bits of `RDI`/`RCX`.
    rig.sysregs.ResetToLongMode(rig.cpu, 0x1000ULL, X86TestRig::kPml4Pa, X86TestRig::kGdtPa);
    rig.cpu.machine_ptr = &rig.env;
    mmu_with_smc.SyncActiveTlb(rig.cpu, rig.sysregs);
    rig.cpu.gpr[kRax] = 0x77U;
    rig.cpu.gpr[kRdi] = 0xFFFF'FFFF'0002'9000ULL;
    rig.cpu.gpr[kRcx] = 0xFFFF'FFFF'0000'0020ULL;
    const uint64_t stosb32 =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U, prism::X86RepPrefix::REP, 4U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosb32, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 0ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], 0x0000'0000'0002'9020ULL);
  }

  // 5. SMC code-page invalidation fires once per written code page across multi-page `REP STOSB`.
  {
    constexpr uint64_t kCodePage0 = 0x2A000ULL;
    constexpr uint64_t kCodePage1 = 0x2B000ULL;
    (void)rig.bus.MarkCodePage(kCodePage0, 0U);
    (void)rig.bus.MarkCodePage(kCodePage1, 0U);
    rig.tlb.InvalidateAllWriteTags();
    smc_pages.clear();

    rig.cpu.gpr[kRax] = 0x90U;
    rig.cpu.gpr[kRdi] = kCodePage0;
    rig.cpu.gpr[kRcx] = 8192ULL;
    const uint64_t stosb =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosb, 0x1000ULL, 0U, 0U), 0ULL);
    ASSERT_EQ(smc_pages.size(), 2U);
    EXPECT_EQ(smc_pages[0], kCodePage0);
    EXPECT_EQ(smc_pages[1], kCodePage1);
    rig.bus.ClearAllCodePages(0U);
  }

  // 6. Watchpoint fallback stops at the exact watched byte without overwriting it.
  {
    constexpr uint64_t kWpBase = 0x2C000ULL;
    constexpr uint64_t kWpAddr = kWpBase + 100ULL;
    uint8_t* wp_ram = rig.bus.DramHostPtr(kWpBase, 256U);
    ASSERT_NE(wp_ram, nullptr);
    std::memset(wp_ram, 0x11, 256U);

    std::vector<prism::Watchpoint> wps{
        prism::Watchpoint{kWpAddr, 1U, prism::WatchpointType::WRITE}};
    mmu_with_smc.SetWatchpoints(&wps);
    rig.cpu.debug_exit_pending = false;
    rig.cpu.trap_pending = false;
    rig.cpu.gpr[kRax] = 0xEEU;
    rig.cpu.gpr[kRdi] = kWpBase;
    rig.cpu.gpr[kRcx] = 200ULL;

    const uint64_t stosb =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosb, 0x1000ULL, 0U, 0U), 0ULL);
    EXPECT_TRUE(rig.cpu.debug_exit_pending);
    EXPECT_EQ(rig.env.gdb_watch_info.addr, kWpAddr);
    EXPECT_EQ(rig.cpu.gpr[kRdi], kWpAddr);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 100ULL);
    EXPECT_EQ(wp_ram[99], 0xEEU);
    EXPECT_EQ(wp_ram[100], 0x11U);
    mmu_with_smc.SetWatchpoints(nullptr);
    rig.cpu.debug_exit_pending = false;
  }

  // 7. Mid-transfer `#PF` fault precision: page 0 mapped writable, page 1 unmapped.
  {
    constexpr uint64_t kMappedVa = 0x0040'0000ULL;
    constexpr uint64_t kUnmappedVa = 0x0040'1000ULL;
    constexpr uint64_t kMappedPa = 0x0002'D000ULL;
    constexpr uint64_t kPtPa = 0x0002'E000ULL;
    // Map `kMappedVa` (PD[2]) via a 4 KiB PT where PTE[0] is present+writable and PTE[1] is 0.
    constexpr uint64_t kPteP = 1ULL << 0;
    constexpr uint64_t kPteW = 1ULL << 1;
    ASSERT_TRUE(rig.bus.WritePhys(X86TestRig::kPdPa + 2U * 8U, 8U, kPtPa | kPteP | kPteW));
    ASSERT_TRUE(rig.bus.WritePhys(kPtPa + 0U * 8U, 8U, kMappedPa | kPteP | kPteW));
    ASSERT_TRUE(rig.bus.WritePhys(kPtPa + 1U * 8U, 8U, 0ULL));
    mmu_with_smc.FlushAllTlb();

    uint8_t* page0_ram = rig.bus.DramHostPtr(kMappedPa, 4096U);
    ASSERT_NE(page0_ram, nullptr);
    std::memset(page0_ram, 0x00, 4096U);

    // Start 64 bytes before the end of page 0 and attempt to store 16 qwords (128 bytes).
    rig.cpu.trap_pending = false;
    rig.cpu.gpr[kRax] = 0xFEED'FACE'CAFE'BABEULL;
    rig.cpu.gpr[kRdi] = kMappedVa + 4096ULL - 64ULL;
    rig.cpu.gpr[kRcx] = 16ULL;
    const uint64_t stosq =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 8U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosq, 0x1234ULL, 0U, 0U), 0ULL);
    EXPECT_TRUE(rig.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
              static_cast<uint8_t>(X86Exception::PF));
    EXPECT_EQ(rig.cpu.pending_trap.tval, kUnmappedVa);
    EXPECT_EQ(rig.cpu.pc, 0x1234ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], kUnmappedVa);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 8ULL);  // Exactly 8 qwords completed on page 0.
    for (size_t i = 0U; i < 8U; ++i) {
      uint64_t got = 0ULL;
      std::memcpy(&got, page0_ram + 4096U - 64U + i * 8U, 8U);
      EXPECT_EQ(got, 0xFEED'FACE'CAFE'BABEULL);
    }
    rig.cpu.trap_pending = false;

    // 8. Mid-transfer yield on `stop_requested` asserted during chunk 1: yields cleanly
    //    right after the first 4 KiB bulk chunk without touching page 1 or page 2.
    std::atomic<bool> stop_flag{false};
    constexpr uint64_t kYieldBase = 0x20000ULL;
    (void)rig.bus.MarkCodePage(kYieldBase, 0U);
    rig.tlb.InvalidateAllWriteTags();
    prism::X86Mmu yield_mmu(rig.bus, rig.tlb,
                            [&](uint64_t) { stop_flag.store(true, std::memory_order_release); });
    rig.env.mmu = &yield_mmu;
    yield_mmu.SyncActiveTlb(rig.cpu, rig.sysregs);
    rig.env.stop_requested = &stop_flag;
    rig.cpu.exec_budget = 100;
    rig.cpu.gpr[kRax] = 0x42U;
    rig.cpu.gpr[kRdi] = kYieldBase;
    rig.cpu.gpr[kRcx] = 12288ULL;  // 3 pages
    const uint64_t stosb =
        prism::PackX86RepStringArg(prism::X86StringOp::STOS, 1U, prism::X86RepPrefix::REP, 8U, 0U);
    EXPECT_EQ(prism::HelperX86RepString(&rig.cpu, stosb, 0x2000ULL, 0U, 0U), 1ULL);
    EXPECT_EQ(rig.cpu.gpr[kRdi], kYieldBase + 4096ULL);
    EXPECT_EQ(rig.cpu.gpr[kRcx], 8192ULL);
    EXPECT_EQ(rig.cpu.pc, 0x2000ULL);
    EXPECT_EQ(rig.cpu.exec_budget, 0);
    rig.env.stop_requested = nullptr;
    rig.bus.ClearAllCodePages(0U);
  }
}

TEST(X86DebugUnitTest, SlotDecodingAlignmentMasksFixedBitsGdAndCr4De) {
  X86TestRig rig;
  namespace chg = prism::x86_sysreg_change;

  // CPUID.01H:EDX[2] (`DE`) advertised and `IA32_DEBUGCTL` (`0x1D9`) accepts 0 only.
  const auto leaf1 = rig.sysregs.ExecuteCpuid(0x01U, 0x00U);
  EXPECT_NE(leaf1.edx & (uint32_t{1} << 2), 0U);

  uint64_t msr_val = 0x1234ULL;
  uint32_t msr_chg = 0U;
  EXPECT_TRUE(rig.sysregs.ReadMsr(prism::kX86MsrDebugCtl, rig.cpu, msr_val));
  EXPECT_EQ(msr_val, 0ULL);
  EXPECT_TRUE(rig.sysregs.WriteMsr(prism::kX86MsrDebugCtl, 0ULL, rig.cpu, msr_chg));
  EXPECT_FALSE(rig.sysregs.WriteMsr(prism::kX86MsrDebugCtl, 1ULL, rig.cpu, msr_chg));

  // DR6 / DR7 fixed-bit enforcement and upper-32-bit rejection.
  EXPECT_EQ(rig.sysregs.Dr(6U), 0xFFFF'0FF0ULL);
  EXPECT_EQ(rig.sysregs.Dr(7U), 0x0400ULL);
  EXPECT_FALSE(rig.sysregs.WriteDr(6U, uint64_t{1} << 32));
  EXPECT_FALSE(rig.sysregs.WriteDr(7U, uint64_t{1} << 32));

  // Bit 12 of DR6 is fixed-0; bits [31:16] and [11:4] are fixed-1.
  EXPECT_TRUE(rig.sysregs.WriteDr(6U, 0x0000'1001ULL));
  EXPECT_EQ(rig.sysregs.Dr(6U), 0xFFFF'0FF1ULL);
  // Sticky `LatchDr6Bits` preserves B0 while adding BS, keeping bit 12 clear.
  rig.sysregs.LatchDr6Bits(prism::kX86Dr6Bs | prism::kX86Dr6FixedZeroBit);
  EXPECT_EQ(rig.sysregs.Dr(6U), 0xFFFF'4FF1ULL);
  EXPECT_TRUE(rig.sysregs.WriteDr(6U, 0ULL));
  EXPECT_EQ(rig.sysregs.Dr(6U), 0xFFFF'0FF0ULL);

  // Bit 10 of DR7 is fixed-1; bits 15, 14, 12, 11 are fixed-0; bit 13 (`GD`) is writable.
  EXPECT_TRUE(rig.sysregs.WriteDr(7U, 0x0000'FFFFULL));
  EXPECT_EQ(rig.sysregs.Dr(7U), 0x0000'27FFULL);
  EXPECT_TRUE(rig.sysregs.WriteDr(7U, 0ULL));
  EXPECT_EQ(rig.sysregs.Dr(7U), 0x0000'0400ULL);

  // Slot decoding across all 4 slots:
  //   DR0: exec (R/W=00, LEN=00 -> 1B exact), L0=1
  //   DR1: data write-only (R/W=01, LEN=01 -> 2B aligned), G1=1 (unaligned 0x2003 -> 0x2002)
  //   DR2: data R/W (R/W=11, LEN=10 -> 8B aligned), L2=1 (unaligned 0x300D -> 0x3008)
  //   DR3: I/O R/W (R/W=10, LEN=11 -> 4B aligned), G3=1 (unaligned 0x03FA -> 0x03F8)
  ASSERT_TRUE(rig.sysregs.WriteDr(0U, 0x0000'0000'0001'1005ULL));
  ASSERT_TRUE(rig.sysregs.WriteDr(1U, 0x0000'0000'0002'2003ULL));
  ASSERT_TRUE(rig.sysregs.WriteDr(2U, 0x0000'0000'0003'300DULL));
  ASSERT_TRUE(rig.sysregs.WriteDr(3U, 0x0000'0000'0000'03FAULL));

  const uint64_t dr7 = (uint64_t{1} << 0) |        // L0
                       (uint64_t{1} << 3) |        // G1
                       (uint64_t{1} << 4) |        // L2
                       (uint64_t{1} << 7) |        // G3
                       (uint64_t{0x0ULL} << 16) |  // DR0: exec, 1B
                       (uint64_t{0x5ULL} << 20) |  // DR1: write-only (01), 2B (01) -> 0b0101
                       (uint64_t{0xBULL} << 24) |  // DR2: R/W (11), 8B (10) -> 0b1011
                       (uint64_t{0xEULL} << 28);   // DR3: I/O (10), 4B (11) -> 0b1110
  const auto dr7_res = rig.sysregs.WriteDrWithChanges(7U, dr7);
  ASSERT_TRUE(dr7_res.ok);
  EXPECT_NE(dr7_res.change_flags & chg::kDebugChanged, 0U);

  const prism::X86DebugUnit& dbg = rig.sysregs.DebugUnit();
  EXPECT_TRUE(dbg.HasAnyExec());
  EXPECT_TRUE(dbg.HasAnyData());
  EXPECT_FALSE(dbg.HasAnyIo());  // CR4.DE is still 0.

  EXPECT_TRUE(dbg.HasExecBreakpointOnPage(0x1'1FFFULL));
  EXPECT_FALSE(dbg.HasExecBreakpointOnPage(0x1'2000ULL));
  EXPECT_EQ(dbg.MatchExec(0x1'1005ULL), 0x1U);
  EXPECT_EQ(dbg.MatchExec(0x1'1006ULL), 0x0U);

  // DR1 aligned to [0x22002, 0x22003], write-only.
  EXPECT_TRUE(dbg.HasDataWatchOnPage(0x2'2000ULL));
  EXPECT_FALSE(dbg.HasDataWatchOnPage(0x2'3000ULL));
  EXPECT_EQ(dbg.MatchData(0x2'2002ULL, 1U, /*is_write=*/false), 0x0U);
  EXPECT_EQ(dbg.MatchData(0x2'2002ULL, 1U, /*is_write=*/true), 0x2U);
  EXPECT_EQ(dbg.MatchData(0x2'2003ULL, 4U, /*is_write=*/true), 0x2U);
  EXPECT_EQ(dbg.MatchData(0x2'2004ULL, 4U, /*is_write=*/true), 0x0U);

  // DR2 aligned to [0x33008, 0x3300F], read-or-write.
  EXPECT_EQ(dbg.MatchData(0x3'3007ULL, 1U, /*is_write=*/false), 0x0U);
  EXPECT_EQ(dbg.MatchData(0x3'3007ULL, 2U, /*is_write=*/false), 0x4U);
  EXPECT_EQ(dbg.MatchData(0x3'300FULL, 1U, /*is_write=*/true), 0x4U);
  EXPECT_EQ(dbg.MatchData(0x3'3010ULL, 8U, /*is_write=*/true), 0x0U);

  // DR3 I/O watchpoint activates when CR4.DE is enabled.
  EXPECT_EQ(dbg.MatchIo(0x03F8U, 1U), 0x0U);
  const auto cr4_res = rig.sysregs.WriteCr4(rig.sysregs.Cr4() | prism::kX86Cr4De);
  ASSERT_TRUE(cr4_res.ok);
  EXPECT_NE(cr4_res.change_flags & chg::kDebugChanged, 0U);
  EXPECT_TRUE(dbg.HasAnyIo());
  EXPECT_EQ(dbg.MatchIo(0x03F8U, 1U), 0x8U);
  EXPECT_EQ(dbg.MatchIo(0x03FBU, 1U), 0x8U);
  EXPECT_EQ(dbg.MatchIo(0x03FCU, 1U), 0x0U);
  EXPECT_EQ(dbg.MatchIo(0x03F7U, 2U), 0x8U);

  // HelperX86ReadDr / HelperX86WriteDr priority:
  //   1. CPL != 0 -> #GP(0)
  //   2. DR4/DR5 when CR4.DE == 1 -> #UD (higher priority than DR7.GD!)
  //   3. DR7.GD == 1 -> clear GD, latch DR6.BD, fault #DB with kX86TrapSetRfBit
  ASSERT_TRUE(rig.sysregs.WriteDr(7U, dr7 | prism::kX86Dr7Gd));

  // Priority 1: CPL 3 raises #GP(0) even for DR4 with CR4.DE=1 and GD=1.
  rig.sysregs.SetCpl(3U);
  rig.cpu.trap_pending = false;
  (void)prism::HelperX86ReadDr(&rig.cpu, 4U, 0x1000ULL, 0U, 0U);
  ASSERT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  EXPECT_NE(rig.sysregs.Dr(7U) & prism::kX86Dr7Gd, 0ULL);  // GD untouched.
  rig.sysregs.SetCpl(0U);
  rig.cpu.trap_pending = false;

  // Priority 2: DR4/DR5 with CR4.DE=1 raises #UD without clearing GD.
  (void)prism::HelperX86ReadDr(&rig.cpu, 4U, 0x1000ULL, 0U, 0U);
  ASSERT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::UD));
  EXPECT_NE(rig.sysregs.Dr(7U) & prism::kX86Dr7Gd, 0ULL);
  rig.cpu.trap_pending = false;
  (void)prism::HelperX86WriteDr(&rig.cpu, 5U, 0x400ULL, 0x1000ULL, 0U);
  ASSERT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::UD));
  rig.cpu.trap_pending = false;

  // Priority 3: DR7.GD=1 raises fault #DB + SetRf, clears GD, latches DR6.BD,
  // and does NOT mutate DR0.
  (void)prism::HelperX86WriteDr(&rig.cpu, 0U, 0x9999ULL, 0x1000ULL, 0U);
  ASSERT_TRUE(rig.cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(rig.cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::DB));
  EXPECT_TRUE(prism::UnpackX86TrapSetRf(rig.cpu.pending_trap.code));
  EXPECT_EQ(rig.sysregs.Dr(7U) & prism::kX86Dr7Gd, 0ULL);
  EXPECT_NE(rig.sysregs.Dr(6U) & prism::kX86Dr6Bd, 0ULL);
  EXPECT_EQ(rig.sysregs.Dr(0U), 0x1'1005ULL);  // Target DR0 untouched.
  rig.cpu.trap_pending = false;

  // Normal HelperX86WriteDr flushes vaddr cache and zeroes exec_budget.
  int vaddr_flushes = 0;
  rig.env.on_flush_vaddr_cache = [&]() { ++vaddr_flushes; };
  rig.cpu.exec_budget = 100;
  (void)prism::HelperX86WriteDr(&rig.cpu, 0U, 0x2'0000ULL, 0x1000ULL, 0U);
  EXPECT_FALSE(rig.cpu.trap_pending);
  EXPECT_EQ(rig.sysregs.Dr(0U), 0x2'0000ULL);
  EXPECT_EQ(vaddr_flushes, 1);
  EXPECT_EQ(rig.cpu.exec_budget, 0);

  // With CR4.DE cleared, DR4/DR5 alias DR6/DR7 cleanly.
  ASSERT_TRUE(rig.sysregs.WriteCr4(rig.sysregs.Cr4() & ~prism::kX86Cr4De).ok);
  EXPECT_EQ(prism::HelperX86ReadDr(&rig.cpu, 4U, 0x1000ULL, 0U, 0U), rig.sysregs.Dr(6U));
  EXPECT_EQ(prism::HelperX86ReadDr(&rig.cpu, 5U, 0x1000ULL, 0U, 0U), rig.sysregs.Dr(7U));
  EXPECT_FALSE(rig.cpu.trap_pending);
}

}  // namespace
