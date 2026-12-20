// =============================================================================
// tests/unit/test_x86_hw.cpp — Unit Tests for x86_64 APIC/IOAPIC/MSI Controller
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "hw/intc/x86_apic.hpp"

namespace {

using prism::AddressSpace;
using prism::X86ApicController;

constexpr uint32_t kIoapicRegSel = 0x00U;
constexpr uint32_t kIoapicWin = 0x10U;

constexpr uint32_t kLapicRegId = 0x020U;
constexpr uint32_t kLapicRegVersion = 0x030U;
constexpr uint32_t kLapicRegTpr = 0x080U;
constexpr uint32_t kLapicRegPpr = 0x0A0U;
constexpr uint32_t kLapicRegEoi = 0x0B0U;
constexpr uint32_t kLapicRegLdr = 0x0D0U;
constexpr uint32_t kLapicRegDfr = 0x0E0U;
constexpr uint32_t kLapicRegSvr = 0x0F0U;
constexpr uint32_t kLapicRegIsr0 = 0x100U;
constexpr uint32_t kLapicRegTmr0 = 0x180U;
constexpr uint32_t kLapicRegIrr0 = 0x200U;
constexpr uint32_t kLapicRegEsr = 0x280U;
constexpr uint32_t kLapicRegIcrLo = 0x300U;
constexpr uint32_t kLapicRegIcrHi = 0x310U;
constexpr uint32_t kLapicRegLvtTimer = 0x320U;
constexpr uint32_t kLapicRegTimerIcr = 0x380U;
constexpr uint32_t kLapicRegTimerCcr = 0x390U;
constexpr uint32_t kLapicRegTimerDcr = 0x3E0U;

constexpr uint32_t kSvrEnable = 1U << 8;
constexpr uint32_t kLvtMask = 1U << 16;
constexpr uint32_t kLvtPeriodic = 1U << 17;
constexpr uint32_t kLvtTscDeadline = 2U << 17;

void WriteIoapicReg(X86ApicController& apic, uint8_t reg, uint32_t val) {
  apic.WriteIoapic(kIoapicRegSel, 4U, reg);
  apic.WriteIoapic(kIoapicWin, 4U, val);
}

uint32_t ReadIoapicReg(X86ApicController& apic, uint8_t reg) {
  apic.WriteIoapic(kIoapicRegSel, 4U, reg);
  return static_cast<uint32_t>(apic.ReadIoapic(kIoapicWin, 4U));
}

void ConfigureRedirEntry(X86ApicController& apic, uint32_t gsi, uint32_t lo, uint32_t hi) {
  const auto base = static_cast<uint8_t>(0x10U + gsi * 2U);
  WriteIoapicReg(apic, static_cast<uint8_t>(base + 1U), hi);
  WriteIoapicReg(apic, base, lo);
}

bool TestBit(X86ApicController& apic, uint32_t cpu_id, uint32_t base_reg, uint8_t vec) {
  const uint32_t word =
      static_cast<uint32_t>(apic.PeekLapic(cpu_id, base_reg + ((vec >> 5) * 0x10U), 4U));
  return ((word >> (vec & 31U)) & 1U) != 0U;
}

TEST(X86ApicTest, IoapicDiscoveryEdgeAndLevelRemoteIrrWithEoiRetrigger) {
  AddressSpace bus(0x0000'0000ULL, 0x10000U);
  X86ApicController apic(/*num_cpus=*/2U);
  ASSERT_TRUE(apic.RegisterMmio(bus).IsOk());

  // Verify IOAPIC & LAPIC discovery registers via bus MMIO and per-CPU target.
  WriteIoapicReg(apic, 0x00U, 0x0200'0000U);
  EXPECT_EQ(ReadIoapicReg(apic, 0x00U), 0x0200'0000U);
  EXPECT_EQ(ReadIoapicReg(apic, 0x01U), 0x0017'0011U);  // 24 entries, v0x11
  EXPECT_EQ(ReadIoapicReg(apic, 0x02U), 0x0000'0000U);
  uint64_t phys_val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(X86ApicController::kDefaultIoapicBase + kIoapicWin, 4U, phys_val));
  EXPECT_EQ(phys_val, 0U);
  ASSERT_TRUE(bus.ReadPhys(X86ApicController::kDefaultLapicBase + kLapicRegVersion, 4U, phys_val));
  EXPECT_EQ(phys_val, 0x0005'0014U);
  EXPECT_EQ(apic.PeekLapic(0U, kLapicRegId, 4U), 0x0000'0000U);
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegId, 4U), 0x0100'0000U);
  EXPECT_EQ(apic.PeekLapic(0U, kLapicRegSvr, 4U), 0x0000'00FFU);
  EXPECT_EQ(apic.PeekLapic(0U, kLapicRegDfr, 4U), 0xFFFF'FFFFU);

  auto* cpu0 = apic.CpuApicTarget(0U);
  ASSERT_NE(cpu0, nullptr);
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);

  // Edge-triggered GSI 4 -> vector 0x24 on CPU 0.
  ConfigureRedirEntry(apic, 4U, 0x24U, 0x0000'0000U);
  apic.SetIrq(4U, false);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  apic.SetIrq(4U, true);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  EXPECT_TRUE(apic.HasPendingWake(0U));
  EXPECT_FALSE(TestBit(apic, 0U, kLapicRegTmr0, 0x24U));

  uint8_t vec = 0U;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x24U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  // Staying asserted must NOT re-trigger an edge-triggered line.
  apic.SetIrq(4U, true);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  apic.SetIrq(4U, false);
  apic.SetIrq(4U, true);
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x24U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Level-triggered GSI 16 (active-low bit 13 + level bit 15) -> vector 0x30 on CPU 0.
  // First assert while masked, then unmask -> must deliver immediately!
  ConfigureRedirEntry(apic, 16U, (1U << 16) | (1U << 15) | (1U << 13) | 0x30U, 0x0000'0000U);
  apic.SetIrq(16U, true);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  WriteIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U),
                 (1U << 15) | (1U << 13) | 0x30U);  // Unmask while asserted.
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  EXPECT_TRUE(TestBit(apic, 0U, kLapicRegTmr0, 0x30U));
  EXPECT_NE(ReadIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U)) & (1U << 14), 0U);

  // Guest writes to RO bits (bit 12 delivery status, bit 14 Remote IRR) must be ignored.
  WriteIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U),
                 (1U << 15) | (1U << 13) | (1U << 12) | 0x30U);
  const uint32_t redir_lo = ReadIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U));
  EXPECT_NE(redir_lo & (1U << 14), 0U);
  EXPECT_EQ(redir_lo & (1U << 12), 0U);

  // While Remote IRR is set, re-asserting GSI 16 does not re-latch IRR.
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x30U);
  apic.SetIrq(16U, true);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  // EOI clears TMR and Remote IRR, and immediately re-triggers while line stays asserted.
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  EXPECT_NE(ReadIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U)) & (1U << 14), 0U);

  // Acknowledge, deassert line, and EOI -> Remote IRR clears and stays idle.
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x30U);
  apic.SetIrq(16U, false);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  EXPECT_EQ(ReadIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U)) & (1U << 14), 0U);
  EXPECT_FALSE(TestBit(apic, 0U, kLapicRegTmr0, 0x30U));
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
}

TEST(X86ApicTest, LapicPriorityTprPprIsrNestingSvrAndLowVectorRejection) {
  X86ApicController apic(/*num_cpus=*/1U);
  auto* cpu0 = apic.CpuApicTarget(0U);
  ASSERT_NE(cpu0, nullptr);

  // Vector < 16 must be rejected silently.
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (1U << 18) | 0x0FU);  // Self-IPI vector 15.
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(apic.HasPendingWake(0U));

  // Latch vector 0x41 and vector 0x62 via self-IPI.
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (1U << 18) | 0x41U);
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (1U << 18) | 0x62U);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu0->HasPendingInterrupt(false));  // Masked by IF=0.

  // Software disable via SVR[8]=0 suppresses delivery without dropping latched IRR.
  cpu0->WriteMmio(kLapicRegSvr, 4U, 0xFFU);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(apic.HasPendingWake(0U));
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  EXPECT_TRUE(apic.HasPendingWake(0U));

  // TPR class 0x60 blocks both 0x62 (equal class) and 0x41.
  cpu0->WriteTpr(0x68U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegTpr, 4U), 0x68U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegPpr, 4U), 0x60U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  // Lowering TPR to 0x50 exposes 0x62 while still masking 0x41.
  cpu0->WriteTpr(0x50U);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  uint8_t vec = 0U;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x62U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegPpr, 4U), 0x60U);
  EXPECT_TRUE(TestBit(apic, 0U, kLapicRegIsr0, 0x62U));
  EXPECT_FALSE(TestBit(apic, 0U, kLapicRegIrr0, 0x62U));
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  // EOI pops 0x62; lowering TPR to 0x30 exposes 0x41.
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  cpu0->WriteTpr(0x30U);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x41U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegPpr, 4U), 0x40U);

  // Nested higher-priority 0x80 preempts active 0x41; EOI restores 0x41 then 0x00.
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (1U << 18) | 0x80U);
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x80U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegPpr, 4U), 0x80U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegPpr, 4U), 0x40U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegPpr, 4U), 0x30U);

  // ESR write clears latched error register.
  cpu0->WriteMmio(kLapicRegEsr, 4U, 0x1234U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegEsr, 4U), 0U);
}

TEST(X86ApicTest, TimerModesOneShotPeriodicAndTscDeadline) {
  uint64_t now = 1000ULL;
  int wake_count = 0;
  X86ApicController apic(/*num_cpus=*/1U, [&]() { return now; });
  apic.SetIrqWakeCallback([&]() {
    // Verify callback runs outside `mu_` by querying APIC state directly.
    EXPECT_TRUE(apic.HasPendingWake(0U));
    ++wake_count;
  });

  auto* cpu0 = apic.CpuApicTarget(0U);
  ASSERT_NE(cpu0, nullptr);
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);

  // 1. One-Shot mode with DCR = 0b0001 (divide by 4), ICR = 50 -> 200 ticks.
  cpu0->WriteMmio(kLapicRegTimerDcr, 4U, 0x1U);
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, 0xEFU);
  cpu0->WriteMmio(kLapicRegTimerIcr, 4U, 50U);
  EXPECT_EQ(apic.TimerDeadline(0U), 1200ULL);
  now = 1080ULL;
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegTimerCcr, 4U), 30U);
  apic.SyncCpuTimer(0U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  now = 1200ULL;
  apic.SyncCpuTimer(0U);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegTimerCcr, 4U), 0U);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  EXPECT_EQ(wake_count, 1);
  uint8_t vec = 0U;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0xEFU);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // 2. Periodic mode with DCR = 0b1011 (divide by 1), ICR = 100 -> phase-accurate ticks.
  now = 2000ULL;
  cpu0->WriteMmio(kLapicRegTimerDcr, 4U, 0xBU);
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtPeriodic | 0xEEU);
  cpu0->WriteMmio(kLapicRegTimerIcr, 4U, 100U);
  EXPECT_EQ(apic.TimerDeadline(0U), 2100ULL);

  // Late poll at 2250 fires once and preserves phase (next deadline = 2300, not 2350).
  now = 2250ULL;
  apic.SyncCpuTimer(0U);
  EXPECT_EQ(apic.TimerDeadline(0U), 2300ULL);
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0xEEU);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  now = 2300ULL;
  apic.SyncCpuTimer(0U);
  EXPECT_EQ(apic.TimerDeadline(0U), 2400ULL);
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0xEEU);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // 3. Switching LVT_TIMER mode disarms active periodic timer (Intel SDM §10.5.4.1).
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtTscDeadline | 0xECU);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);

  // Non-zero deadline in past fires immediately.
  now = 5000ULL;
  cpu0->WriteTscDeadline(4900ULL);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0xECU);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Future deadline arms and disarms cleanly when written with 0.
  cpu0->WriteTscDeadline(6000ULL);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 6000ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), 6000ULL);
  cpu0->WriteTscDeadline(0ULL);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);

  // Armed future deadline fires on PollTimer and wakes outside lock.
  const int wakes_before = wake_count;
  cpu0->WriteTscDeadline(7000ULL);
  cpu0->PollTimer(6999ULL);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  cpu0->PollTimer(7000ULL);
  EXPECT_EQ(wake_count, wakes_before + 1);
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0xECU);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Writing IA32_TSC_DEADLINE outside TSC-Deadline mode must be ignored.
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtMask | 0xECU);
  cpu0->WriteTscDeadline(9000ULL);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
}

TEST(X86ApicTest, IcrBroadcastNmiSipiCallbackOutsideLockAndMsiDelivery) {
  X86ApicController apic(/*num_cpus=*/3U);
  std::vector<std::pair<uint32_t, uint8_t>> sipis;
  apic.SetSipiCallback([&](uint32_t target_cpu, uint8_t vector) {
    // Re-entering `apic` inside SIPI callback proves `mu_` is not held.
    EXPECT_EQ(apic.PeekLapic(target_cpu, kLapicRegId, 4U), target_cpu << 24);
    sipis.emplace_back(target_cpu, vector);
  });

  for (uint32_t c = 0U; c < 3U; ++c) {
    apic.CpuApicTarget(c)->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  }

  auto* cpu0 = apic.CpuApicTarget(0U);
  auto* cpu1 = apic.CpuApicTarget(1U);
  auto* cpu2 = apic.CpuApicTarget(2U);

  // All-excluding-self Fixed IPI (shorthand `11`, vector 0x55).
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (3U << 18) | 0x55U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu1->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu2->HasPendingInterrupt(true));
  uint8_t vec = 0U;
  ASSERT_TRUE(cpu1->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x55U);
  ASSERT_TRUE(cpu2->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x55U);
  cpu1->WriteMmio(kLapicRegEoi, 4U, 0U);
  cpu2->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Physical NMI delivery to CPU 2.
  cpu0->WriteMmio(kLapicRegIcrHi, 4U, 2U << 24);
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (4U << 8) | 0x00U);
  EXPECT_TRUE(cpu2->HasPendingNmi());
  EXPECT_TRUE(apic.HasPendingWake(2U));
  cpu2->ConsumePendingNmi();
  EXPECT_FALSE(cpu2->HasPendingNmi());
  EXPECT_FALSE(apic.HasPendingWake(2U));

  // SIPI delivery to CPU 1 (vector 0x08 -> real-mode entry 0x8000).
  cpu0->WriteMmio(kLapicRegIcrHi, 4U, 1U << 24);
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (6U << 8) | 0x08U);
  ASSERT_EQ(sipis.size(), 1U);
  EXPECT_EQ(sipis[0].first, 1U);
  EXPECT_EQ(sipis[0].second, 0x08U);

  // PCIe MSI physical delivery to CPU 1 (vector 0x71).
  apic.WriteMsi(0xFEE0'1000ULL, 0x71U, /*requester_id=*/0x08U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu1->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu2->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu1->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x71U);
  cpu1->WriteMmio(kLapicRegEoi, 4U, 0U);

  // PCIe MSI logical flat delivery (CPU 0 LDR=0x01, CPU 2 LDR=0x04; mask=0x05).
  cpu0->WriteMmio(kLapicRegDfr, 4U, 0xFFFF'FFFFU);
  cpu0->WriteMmio(kLapicRegLdr, 4U, 0x0100'0000U);
  cpu2->WriteMmio(kLapicRegDfr, 4U, 0xFFFF'FFFFU);
  cpu2->WriteMmio(kLapicRegLdr, 4U, 0x0400'0000U);
  apic.WriteMsi(0xFEE0'5004ULL, 0x72U, 0U);  // DM=1 (bit 2), Dest=0x05.
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu2->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x72U);
  ASSERT_TRUE(cpu2->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x72U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);
  cpu2->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Out-of-aperture MSI writes must be silently dropped.
  apic.WriteMsi(0xFEF0'0000ULL, 0x73U, 0U);
  apic.WriteMsi(0xFEDF'F000ULL, 0x73U, 0U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu2->HasPendingInterrupt(true));

  // Verify `Reset()` restores all LAPIC/IOAPIC state to defaults.
  ConfigureRedirEntry(apic, 4U, 0x24U, 0U);
  cpu0->WriteTpr(0x40U);
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtTscDeadline | 0xECU);
  cpu0->WriteTscDeadline(12345ULL);
  apic.Reset();

  EXPECT_EQ(ReadIoapicReg(apic, 0x00U), 0U);
  EXPECT_EQ(ReadIoapicReg(apic, 0x10U + 4U * 2U), 0x0001'0000U);
  EXPECT_EQ(cpu0->ReadTpr(), 0U);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  EXPECT_EQ(apic.PeekLapic(0U, kLapicRegSvr, 4U), 0x0000'00FFU);
  EXPECT_EQ(apic.PeekLapic(0U, kLapicRegLvtTimer, 4U), 0x0001'0000U);
  EXPECT_EQ(cpu0->ReadApicBase(), X86ApicController::kDefaultLapicBase |
                                      X86ApicController::kApicBaseEnableBit |
                                      X86ApicController::kApicBaseBspBit);
  EXPECT_EQ(cpu1->ReadApicBase(),
            X86ApicController::kDefaultLapicBase | X86ApicController::kApicBaseEnableBit);
  EXPECT_FALSE(apic.HasPendingWake(0U));
}

TEST(X86ApicTest, MaskedOrDisabledTimerHidesDeadlineAndUnmaskDropsStaleExpiration) {
  uint64_t now = 1000ULL;
  int wake_count = 0;
  X86ApicController apic(/*num_cpus=*/1U, [&]() { return now; });
  apic.SetIrqWakeCallback([&]() { ++wake_count; });

  auto* cpu0 = apic.CpuApicTarget(0U);
  ASSERT_NE(cpu0, nullptr);
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  cpu0->WriteMmio(kLapicRegTimerDcr, 4U, 0xBU);  // Divide by 1.

  // 1. Masked One-Shot still counts down `TIMER_CCR` internally but hides `TimerDeadline()`.
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtMask | 0xEFU);
  cpu0->WriteMmio(kLapicRegTimerIcr, 4U, 200U);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  now = 1080ULL;
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegTimerCcr, 4U), 120U);

  // Unmasking after expiration must disarm without firing a stale interrupt.
  now = 1250ULL;
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, 0xEFU);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  EXPECT_EQ(cpu0->ReadMmio(kLapicRegTimerCcr, 4U), 0U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_EQ(wake_count, 0);

  // 2. Masked Periodic hides deadline; unmasking after past-due advances phase with no stale IRQ.
  now = 2000ULL;
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtMask | kLvtPeriodic | 0xEEU);
  cpu0->WriteMmio(kLapicRegTimerIcr, 4U, 100U);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  now = 2250ULL;
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtPeriodic | 0xEEU);
  EXPECT_EQ(apic.TimerDeadline(0U), 2300ULL);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  // 3. TSC-Deadline hidden when masked, SVR[8]==0, or APIC_BASE[11]==0.
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtMask | kLvtTscDeadline | 0xECU);
  cpu0->WriteTscDeadline(3000ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtTscDeadline | 0xECU);
  EXPECT_EQ(apic.TimerDeadline(0U), 3000ULL);

  // Disabling SVR[8] hides deadline; re-enabling after expiration drops stale IRQ.
  cpu0->WriteMmio(kLapicRegSvr, 4U, 0xFFU);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  now = 3100ULL;
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  // Disabling APIC_BASE[11] hides deadline; re-enabling after expiration drops stale IRQ.
  cpu0->WriteTscDeadline(4000ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), 4000ULL);
  const uint64_t base_en = cpu0->ReadApicBase();
  cpu0->WriteApicBase(base_en & ~X86ApicController::kApicBaseEnableBit);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  now = 4100ULL;
  cpu0->WriteApicBase(base_en);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_EQ(wake_count, 0);
}

TEST(X86ApicTest, WriteApicBasePreservesBspAndDisabledLapicBlocksIrrAndRemoteIrr) {
  uint64_t now = 1000ULL;
  X86ApicController apic(/*num_cpus=*/2U, [&]() { return now; });
  auto* cpu0 = apic.CpuApicTarget(0U);
  auto* cpu1 = apic.CpuApicTarget(1U);
  ASSERT_NE(cpu0, nullptr);
  ASSERT_NE(cpu1, nullptr);

  // BSP bit 8 is read-only: cannot clear on CPU 0 or set on AP CPU 1.
  const uint64_t new_base = 0xFEE1'0000ULL | X86ApicController::kApicBaseEnableBit;
  cpu0->WriteApicBase(new_base);
  EXPECT_EQ(cpu0->ReadApicBase(), new_base | X86ApicController::kApicBaseBspBit);
  cpu1->WriteApicBase(new_base | X86ApicController::kApicBaseBspBit);
  EXPECT_EQ(cpu1->ReadApicBase(), new_base);

  // Globally disable CPU 0 (`APIC_BASE[11] = 0`).
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  cpu0->WriteApicBase(0xFEE1'0000ULL);
  ConfigureRedirEntry(apic, 16U, (1U << 15) | (1U << 13) | 0x30U, 0x0000'0000U);

  // Level IOAPIC IRQ, MSI, and Fixed IPI must NOT latch IRR or Remote IRR on disabled CPU 0.
  apic.SetIrq(16U, true);
  EXPECT_EQ(ReadIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U)) & (1U << 14), 0U);
  apic.WriteMsi(0xFEE0'0000ULL, 0x71U, 0U);
  cpu1->WriteMmio(kLapicRegIcrHi, 4U, 0U);
  cpu1->WriteMmio(kLapicRegIcrLo, 4U, 0x55U);

  // Re-enabling CPU 0 must expose zero stranded IRR vectors; Remote IRR remained clear
  // so subsequent assertion delivers cleanly.
  cpu0->WriteApicBase(0xFEE1'0000ULL | X86ApicController::kApicBaseEnableBit);
  EXPECT_FALSE(TestBit(apic, 0U, kLapicRegIrr0, 0x30U));
  EXPECT_FALSE(TestBit(apic, 0U, kLapicRegIrr0, 0x71U));
  EXPECT_FALSE(TestBit(apic, 0U, kLapicRegIrr0, 0x55U));
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  apic.SetIrq(16U, true);
  EXPECT_TRUE(TestBit(apic, 0U, kLapicRegIrr0, 0x30U));
  EXPECT_NE(ReadIoapicReg(apic, static_cast<uint8_t>(0x10U + 16U * 2U)) & (1U << 14), 0U);
  uint8_t irq_vec = 0U;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(irq_vec));
  EXPECT_EQ(irq_vec, 0x30U);
  apic.SetIrq(16U, false);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Verify `AcknowledgePendingVector` polls an expired armed timer directly.
  cpu0->WriteMmio(kLapicRegLvtTimer, 4U, kLvtTscDeadline | 0xECU);
  cpu0->WriteTscDeadline(1500ULL);
  uint8_t vec = 0U;
  now = 1499ULL;
  EXPECT_FALSE(cpu0->AcknowledgePendingVector(vec));
  now = 1500ULL;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0xECU);
  EXPECT_EQ(cpu0->ReadTscDeadline(), 0ULL);
  EXPECT_EQ(apic.TimerDeadline(0U), UINT64_MAX);
}

}  // namespace
