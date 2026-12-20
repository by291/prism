// =============================================================================
// tests/unit/test_x86_hw.cpp — Unit Tests for x86_64 APIC & Q35 I/O Peripherals
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "hw/intc/x86_apic.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"
#include "hw/x86/x86_acpi_pm.hpp"
#include "hw/x86/x86_cmos_rtc.hpp"
#include "hw/x86/x86_pci_io.hpp"
#include "hw/x86/x86_uart_port.hpp"

namespace {

using prism::AddressSpace;
using prism::IoPortSpace;
using prism::PciDevice;
using prism::PciDeviceId;
using prism::PciHostBridge;
using prism::X86AcpiPm;
using prism::X86ApicController;
using prism::X86CmosRtc;
using prism::X86PciIo;
using prism::X86UartPort;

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

TEST(X86ApicTest, InitSipiCallbackOrderingBroadcastClusterAndMsiRedirectionHint) {
  X86ApicController apic(/*num_cpus=*/4U);
  std::vector<std::string> events;
  apic.SetInitCallback([&](uint32_t target_cpu) {
    // Re-entering `apic` proves `mu_` is not held during INIT callback.
    EXPECT_EQ(apic.PeekLapic(target_cpu, kLapicRegId, 4U), target_cpu << 24);
    events.push_back("init:" + std::to_string(target_cpu));
  });
  apic.SetSipiCallback([&](uint32_t target_cpu, uint8_t vector) {
    EXPECT_EQ(apic.PeekLapic(target_cpu, kLapicRegId, 4U), target_cpu << 24);
    events.push_back("sipi:" + std::to_string(target_cpu) + ":" + std::to_string(vector));
  });
  apic.SetIrqWakeCallback([&]() { events.push_back("wake"); });

  auto* cpu0 = apic.CpuApicTarget(0U);
  auto* cpu1 = apic.CpuApicTarget(1U);
  auto* cpu2 = apic.CpuApicTarget(2U);
  auto* cpu3 = apic.CpuApicTarget(3U);

  for (uint32_t c = 0U; c < 4U; ++c) {
    apic.CpuApicTarget(c)->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  }

  // 1. All-excluding-self INIT assert invokes `on_init_cb_` for CPUs 1..3 strictly before `wake`.
  events.clear();
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (3U << 18) | (1U << 14) | (5U << 8));
  EXPECT_EQ(events, (std::vector<std::string>{"init:1", "init:2", "init:3", "wake"}));

  // Legacy INIT level de-assert (`level=0, trigger=1`) must be ignored completely.
  events.clear();
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (3U << 18) | (1U << 15) | (5U << 8));
  EXPECT_TRUE(events.empty());

  // 2. All-excluding-self SIPI broadcast invokes `on_sipi_cb_` for CPUs 1..3 strictly before
  //    `wake`.
  events.clear();
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (3U << 18) | (1U << 14) | (6U << 8) | 0x08U);
  EXPECT_EQ(events, (std::vector<std::string>{"sipi:1:8", "sipi:2:8", "sipi:3:8", "wake"}));

  // 3. Re-enable LAPICs after INIT-SIPI-SIPI (mirroring `setup_local_APIC()`)
  //    and verify cluster logical mode (`DFR = 0x0000'0000`) broadcast `0xFF`.
  for (uint32_t c = 1U; c < 4U; ++c) {
    EXPECT_EQ(apic.PeekLapic(c, kLapicRegSvr, 4U), 0x0000'00FFU);
    apic.CpuApicTarget(c)->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  }
  cpu0->WriteMmio(kLapicRegDfr, 4U, 0x0000'0000U);
  cpu0->WriteMmio(kLapicRegLdr, 4U, 0x0100'0000U);  // Cluster 0, bit 0
  cpu1->WriteMmio(kLapicRegDfr, 4U, 0x0000'0000U);
  cpu1->WriteMmio(kLapicRegLdr, 4U, 0x0200'0000U);  // Cluster 0, bit 1
  cpu2->WriteMmio(kLapicRegDfr, 4U, 0x0000'0000U);
  cpu2->WriteMmio(kLapicRegLdr, 4U, 0x1100'0000U);  // Cluster 1, bit 0
  cpu3->WriteMmio(kLapicRegDfr, 4U, 0x0000'0000U);
  cpu3->WriteMmio(kLapicRegLdr, 4U, 0x1200'0000U);  // Cluster 1, bit 1

  apic.WriteMsi(0xFEEF'F004ULL, 0x61U, 0U);         // DM=1, RH=0, Dest=0xFF (cluster broadcast).
  for (uint32_t c = 0U; c < 4U; ++c) {
    uint8_t vec = 0U;
    ASSERT_TRUE(apic.CpuApicTarget(c)->AcknowledgePendingVector(vec)) << "cpu=" << c;
    EXPECT_EQ(vec, 0x61U);
    apic.CpuApicTarget(c)->WriteMmio(kLapicRegEoi, 4U, 0U);
  }

  // Targeted cluster match (`0x12` matches only CPU 3).
  apic.WriteMsi(0xFEE1'2004ULL, 0x62U, 0U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu2->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu3->HasPendingInterrupt(true));
  uint8_t vec = 0U;
  ASSERT_TRUE(cpu3->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x62U);
  cpu3->WriteMmio(kLapicRegEoi, 4U, 0U);

  // 4. Redirection Hint (`RH=1`, bit 3) selects a single lowest-PPR SVR-enabled target CPU.
  cpu0->WriteTpr(0x80U);
  cpu1->WriteMmio(kLapicRegSvr, 4U, 0xFFU);  // Software-disabled APIC must be skipped.
  cpu2->WriteTpr(0x20U);                     // Lowest PPR among enabled CPUs.
  cpu3->WriteTpr(0x50U);
  apic.WriteMsi(0xFEEF'F00CULL, 0x63U, 0U);  // DM=1, RH=1, Dest=0xFF, Fixed -> LowestPrio.
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu2->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu3->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu2->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x63U);
  cpu2->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Physical RH=1 (`DM=0, RH=1, Dest=0xFF`) also picks the single lowest-PPR enabled target.
  cpu2->WriteTpr(0x70U);
  cpu3->WriteTpr(0x10U);
  apic.WriteMsi(0xFEEF'F008ULL, 0x64U, 0U);  // DM=0, RH=1, Dest=0xFF, Fixed -> LowestPrio.
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu2->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu3->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu3->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x64U);
  cpu3->WriteMmio(kLapicRegEoi, 4U, 0U);

  // Explicit LowestPrio delivery mode skips software-disabled CPU 1 even with lowest TPR.
  cpu1->WriteTpr(0x00U);
  cpu0->WriteTpr(0x40U);
  cpu2->WriteTpr(0x40U);
  cpu3->WriteTpr(0x30U);
  apic.WriteMsi(0xFEEF'F004ULL, (1U << 8) | 0x65U, 0U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu2->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu3->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu3->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x65U);
  cpu3->WriteMmio(kLapicRegEoi, 4U, 0U);

  // 5. INIT resets all Intel SDM Table 10-7 LAPIC registers (SVR[8]=0, LDR=0,
  //    DFR=0xFFFFFFFF, masked LVTs, timer ICR/DCR, ESR) while preserving APIC ID
  //    and IA32_APIC_BASE, so an INIT-parked AP with TPR=0 cannot absorb a
  //    subsequent LowestPrio / RH=1 MSI.
  cpu1->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xEFU);
  cpu1->WriteMmio(kLapicRegLdr, 4U, 0x0200'0000U);
  cpu1->WriteMmio(kLapicRegDfr, 4U, 0x0000'0000U);
  cpu1->WriteMmio(kLapicRegLvtTimer, 4U, 0x40U);
  cpu1->WriteMmio(kLapicRegTimerDcr, 4U, 0x03U);
  cpu1->WriteMmio(kLapicRegTimerIcr, 4U, 1000U);
  cpu1->WriteTpr(0x00U);
  cpu0->WriteTpr(0x60U);
  cpu2->WriteTpr(0x60U);
  cpu3->WriteTpr(0x20U);

  const uint64_t saved_cpu1_base = cpu1->ReadApicBase();
  cpu0->WriteMmio(kLapicRegIcrHi, 4U, 1U << 24);
  cpu0->WriteMmio(kLapicRegIcrLo, 4U, (1U << 14) | (5U << 8));  // INIT assert CPU 1.

  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegId, 4U), 1U << 24);
  EXPECT_EQ(cpu1->ReadApicBase(), saved_cpu1_base);
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegSvr, 4U), 0x0000'00FFU);
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegLdr, 4U), 0U);
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegDfr, 4U), 0xFFFF'FFFFU);
  for (uint32_t lvt_off : {0x320U, 0x330U, 0x340U, 0x350U, 0x360U, 0x370U}) {
    EXPECT_EQ(apic.PeekLapic(1U, lvt_off, 4U), 0x0001'0000U) << "lvt_off=0x" << std::hex << lvt_off;
  }
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegTimerIcr, 4U), 0U);
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegTimerDcr, 4U), 0U);
  EXPECT_EQ(apic.PeekLapic(1U, kLapicRegEsr, 4U), 0U);

  // Physical RH=1 broadcast must skip INIT-parked CPU 1 (TPR=0, SVR[8]=0) and route to CPU 3.
  apic.WriteMsi(0xFEEF'F008ULL, 0x66U, 0U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu1->HasPendingInterrupt(true));
  EXPECT_FALSE(cpu2->HasPendingInterrupt(true));
  EXPECT_TRUE(cpu3->HasPendingInterrupt(true));
  ASSERT_TRUE(cpu3->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x66U);
  cpu3->WriteMmio(kLapicRegEoi, 4U, 0U);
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

// =============================================================================
// Q35 I/O Port Peripheral Tests (`X86HwTest`)
// =============================================================================

namespace {

void WriteCmos(IoPortSpace& io, uint8_t reg, uint8_t val) {
  io.Write(X86CmosRtc::kBasePort, 1U, reg);
  io.Write(static_cast<uint16_t>(X86CmosRtc::kBasePort + 1U), 1U, val);
}

uint8_t ReadCmos(IoPortSpace& io, uint8_t reg) {
  io.Write(X86CmosRtc::kBasePort, 1U, reg);
  return static_cast<uint8_t>(io.Read(static_cast<uint16_t>(X86CmosRtc::kBasePort + 1U), 1U));
}

uint8_t PeekCmos(IoPortSpace& io, uint8_t reg) {
  io.Write(X86CmosRtc::kBasePort, 1U, reg);
  return static_cast<uint8_t>(io.Peek(static_cast<uint16_t>(X86CmosRtc::kBasePort + 1U), 1U));
}

}  // namespace

TEST(X86HwTest, AllQ35PortPeripheralsRegisterDisjointlyAndResetCleanly) {
  X86ApicController apic(/*num_cpus=*/1U);
  PciHostBridge pci_host(
      0xC000'0000ULL, 0x2FEF'0000ULL, 0x1'0000'0000ULL, 0x4'0000'0000ULL,
      [&](uint32_t irq, bool level) { apic.SetIrq(irq, level); },
      /*irq_base=*/16U);

  X86UartPort com1(apic);
  X86CmosRtc rtc(apic);
  X86AcpiPm acpi_pm([]() { return 0ULL; }, 1'000'000'000ULL);
  X86PciIo pci_io(pci_host);

  IoPortSpace io;
  ASSERT_TRUE(
      io.RegisterPortRange(X86AcpiPm::kPitBase, X86AcpiPm::kPitSize, acpi_pm.PitDevice()).IsOk());
  ASSERT_TRUE(
      io.RegisterPortRange(X86AcpiPm::kPortBBase, X86AcpiPm::kPortBSize, acpi_pm.PortBDevice())
          .IsOk());
  ASSERT_TRUE(io.RegisterPortRange(X86CmosRtc::kBasePort, X86CmosRtc::kPortCount, &rtc).IsOk());
  ASSERT_TRUE(io.RegisterPortRange(X86UartPort::kCom1Base, X86UartPort::kCom1Size, &com1).IsOk());
  ASSERT_TRUE(
      io.RegisterPortRange(X86AcpiPm::kAcpiPmBase, X86AcpiPm::kAcpiPmSize, acpi_pm.AcpiPmDevice())
          .IsOk());
  ASSERT_TRUE(io.RegisterPortRange(X86PciIo::kBasePort, X86PciIo::kPortCount, &pci_io).IsOk());

  // Duplicate overlapping registration must be rejected.
  EXPECT_FALSE(io.RegisterPortRange(0x0CF9U, 1U, &pci_io).IsOk());

  // Dirty registers across all 4 peripherals, then reset all via `IoPortSpace::ResetAll()`.
  io.Write(static_cast<uint16_t>(X86UartPort::kCom1Base + 7U), 1U, 0x5AU);  // COM1 SCR
  WriteCmos(io, 0x20U, 0xABU);
  io.Write(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1En), 2U, 0x1234U);
  io.Write(X86AcpiPm::kPortBBase, 1U, 0x03U);
  io.Write(X86PciIo::kBasePort, 4U, 0x8000'0000U);

  io.ResetAll();

  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86UartPort::kCom1Base + 7U), 1U), 0U);
  EXPECT_EQ(ReadCmos(io, 0x20U), 0U);
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1En), 2U), 0U);
  EXPECT_EQ(io.Read(X86AcpiPm::kPortBBase, 1U) & 0x03U, 0U);
  EXPECT_EQ(io.Read(X86PciIo::kBasePort, 4U), 0U);
}

TEST(X86HwTest, UartPortCom1TxRxAndGsi4ThroughIoapic) {
  X86ApicController apic(/*num_cpus=*/1U);
  auto* cpu0 = apic.CpuApicTarget(0U);
  ASSERT_NE(cpu0, nullptr);
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  ConfigureRedirEntry(apic, X86UartPort::kCom1Irq, 0x24U, 0U);

  X86UartPort com1(apic);
  std::string tx_out;
  com1.Console()->SetTxCallback([&](uint8_t byte) { tx_out.push_back(static_cast<char>(byte)); });

  IoPortSpace io;
  ASSERT_TRUE(io.RegisterPortRange(X86UartPort::kCom1Base, X86UartPort::kCom1Size, &com1).IsOk());

  // 1-byte TX writes.
  io.Write(X86UartPort::kCom1Base, 1U, 'O');
  io.Write(X86UartPort::kCom1Base, 1U, 'K');
  EXPECT_EQ(tx_out, "OK");

  // Enable RX interrupts (`IER.RX_ENABLE = 1`), verify `Peek` preserves RBR and `Read` pops it.
  io.Write(static_cast<uint16_t>(X86UartPort::kCom1Base + 1U), 1U, 0x01U);
  EXPECT_FALSE(cpu0->HasPendingInterrupt(true));

  com1.Console()->PushRxByte('Q');
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  uint8_t vec = 0U;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x24U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  EXPECT_EQ(io.Peek(X86UartPort::kCom1Base, 1U), 'Q');
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86UartPort::kCom1Base + 5U), 1U) & 0x61U, 0x61U);
  EXPECT_EQ(io.Read(X86UartPort::kCom1Base, 1U), 'Q');
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86UartPort::kCom1Base + 5U), 1U) & 0x01U, 0U);

  // Verify 2-byte lane read merges `LSR` (+5) and `MSR` (+6) cleanly.
  io.Write(static_cast<uint16_t>(X86UartPort::kCom1Base + 7U), 1U, 0xA5U);
  const uint32_t pair = io.Read(static_cast<uint16_t>(X86UartPort::kCom1Base + 5U), 2U);
  EXPECT_EQ(pair & 0xFFU, 0x60U);
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86UartPort::kCom1Base + 7U), 1U), 0xA5U);
}

TEST(X86HwTest, CmosRtcUtcBcdBinaryCenturyAndAlarmSchedulingWithGsi8) {
  // 2026-12-20 14:35:50 UTC (Sunday -> weekday 1).
  constexpr uint64_t kTestEpoch = 1797777350ULL;
  uint64_t now_sec = kTestEpoch;

  X86ApicController apic(/*num_cpus=*/1U);
  auto* cpu0 = apic.CpuApicTarget(0U);
  ASSERT_NE(cpu0, nullptr);
  cpu0->WriteMmio(kLapicRegSvr, 4U, kSvrEnable | 0xFFU);
  ConfigureRedirEntry(apic, X86CmosRtc::kDefaultIrq, 0x28U, 0U);

  X86CmosRtc rtc(apic, X86CmosRtc::kDefaultIrq, [&]() { return now_sec; });
  uint64_t next_tid = 1ULL;
  uint64_t last_delay_ms = 0ULL;
  uint64_t canceled_count = 0ULL;
  std::function<void()> saved_on_fire;
  rtc.SetAlarmScheduler(
      [&](uint64_t delay_ms, std::function<void()> on_fire) {
        last_delay_ms = delay_ms;
        saved_on_fire = std::move(on_fire);
        return next_tid++;
      },
      [&](uint64_t /*tid*/) { ++canceled_count; });

  IoPortSpace io;
  ASSERT_TRUE(io.RegisterPortRange(X86CmosRtc::kBasePort, X86CmosRtc::kPortCount, &rtc).IsOk());

  // Port 0x70 is write-only and returns 0xFF.
  EXPECT_EQ(io.Read(X86CmosRtc::kBasePort, 1U), 0xFFU);

  // Verify default BCD UTC date/time, century 0x32, UIP=0, VRT=1.
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegA) & X86CmosRtc::kRegAUip, 0U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegD), X86CmosRtc::kRegDVrt);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegSeconds), 0x50U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegMinutes), 0x35U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegHours), 0x14U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegDayOfWeek), 0x01U);  // Sunday = 1
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegDayOfMonth), 0x20U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegMonth), 0x12U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegYear), 0x26U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegCentury), 0x20U);

  // Switch to binary + 12-hour mode (`DM=1`, `24/12=0`).
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegBDm);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegSeconds), 50U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegMinutes), 35U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegHours), 0x82U);  // 2 PM in 12-hour mode
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegYear), 26U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegCentury), 20U);

  // Restore 24h BCD mode and test `SET` transaction updating year + century atomically.
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegBSet | X86CmosRtc::kRegB24h);
  WriteCmos(io, X86CmosRtc::kRegCentury, 0x21U);
  WriteCmos(io, X86CmosRtc::kRegYear, 0x35U);
  WriteCmos(io, X86CmosRtc::kRegMonth, 0x01U);
  WriteCmos(io, X86CmosRtc::kRegDayOfMonth, 0x15U);
  WriteCmos(io, X86CmosRtc::kRegHours, 0x08U);
  WriteCmos(io, X86CmosRtc::kRegMinutes, 0x20U);
  WriteCmos(io, X86CmosRtc::kRegSeconds, 0x00U);
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegB24h);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegCentury), 0x21U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegYear), 0x35U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegMonth), 0x01U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegDayOfMonth), 0x15U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegHours), 0x08U);

  // Arm alarm 5 seconds in the future using wildcard hour/minute.
  WriteCmos(io, X86CmosRtc::kRegHoursAlarm, 0xFFU);
  WriteCmos(io, X86CmosRtc::kRegMinutesAlarm, 0xFFU);
  WriteCmos(io, X86CmosRtc::kRegSecondsAlarm, 0x05U);
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegB24h | X86CmosRtc::kRegBAie);
  EXPECT_EQ(last_delay_ms, 5000ULL);
  ASSERT_TRUE(saved_on_fire);

  // Advance clock by 5 seconds and fire the scheduled alarm callback.
  now_sec += 5ULL;
  saved_on_fire();
  EXPECT_TRUE(cpu0->HasPendingInterrupt(true));
  uint8_t vec = 0U;
  ASSERT_TRUE(cpu0->AcknowledgePendingVector(vec));
  EXPECT_EQ(vec, 0x28U);
  cpu0->WriteMmio(kLapicRegEoi, 4U, 0U);

  // `PeekPort` must preserve `RegC` and GSI 8; `ReadPort` clears both.
  EXPECT_EQ(PeekCmos(io, X86CmosRtc::kRegC), X86CmosRtc::kRegCIrqf | X86CmosRtc::kRegCAf);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegC), X86CmosRtc::kRegCIrqf | X86CmosRtc::kRegCAf);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegC), 0U);

  // Detaching scheduler drains and cancels the active timer.
  rtc.SetAlarmScheduler({}, {});
  EXPECT_GE(canceled_count, 1ULL);

  // Verify leap-year rollover (`2024-02-29 23:59:59` Thu -> `2024-03-01 00:00:00` Fri)
  // and 12-hour midnight (`0x12`) / noon (`0x92`) BCD encoding.
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegBSet | X86CmosRtc::kRegB24h);
  WriteCmos(io, X86CmosRtc::kRegCentury, 0x20U);
  WriteCmos(io, X86CmosRtc::kRegYear, 0x24U);
  WriteCmos(io, X86CmosRtc::kRegMonth, 0x02U);
  WriteCmos(io, X86CmosRtc::kRegDayOfMonth, 0x29U);
  WriteCmos(io, X86CmosRtc::kRegHours, 0x23U);
  WriteCmos(io, X86CmosRtc::kRegMinutes, 0x59U);
  WriteCmos(io, X86CmosRtc::kRegSeconds, 0x59U);
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegB24h);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegDayOfWeek), 0x05U);  // Thursday
  now_sec += 1ULL;
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegMonth), 0x03U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegDayOfMonth), 0x01U);
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegDayOfWeek), 0x06U);  // Friday
  WriteCmos(io, X86CmosRtc::kRegB, 0x00U);                    // 12-hour BCD
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegHours), 0x12U);      // 12:00 AM (midnight)
  WriteCmos(io, X86CmosRtc::kRegB, X86CmosRtc::kRegB24h);
  WriteCmos(io, X86CmosRtc::kRegHours, 0x12U);
  WriteCmos(io, X86CmosRtc::kRegB, 0x00U);                // 12-hour BCD
  EXPECT_EQ(ReadCmos(io, X86CmosRtc::kRegHours), 0x92U);  // 12:00 PM (noon)
}

TEST(X86HwTest, AcpiPmTimerScalingPoweroffOutsideLockAndPitCh2Calibration) {
  constexpr uint64_t kCounterHz = 1'000'000'000ULL;
  uint64_t ticks = 0ULL;
  int poweroff_code = -1;

  X86AcpiPm acpi_pm([&]() { return ticks; }, kCounterHz,
                    [&](int code) {
                      poweroff_code = code;
                      // Re-entering `Reset()` inside the poweroff callback proves `mu_` is not
                      // held.
                      acpi_pm.Reset();
                    });

  IoPortSpace io;
  ASSERT_TRUE(
      io.RegisterPortRange(X86AcpiPm::kAcpiPmBase, X86AcpiPm::kAcpiPmSize, acpi_pm.AcpiPmDevice())
          .IsOk());
  ASSERT_TRUE(
      io.RegisterPortRange(X86AcpiPm::kPitBase, X86AcpiPm::kPitSize, acpi_pm.PitDevice()).IsOk());
  ASSERT_TRUE(
      io.RegisterPortRange(X86AcpiPm::kPortBBase, X86AcpiPm::kPortBSize, acpi_pm.PortBDevice())
          .IsOk());

  // 1. Exact `3,579,545 Hz` `PM_TMR` scaling including large uptime without overflow.
  ticks = 1'000'000'000ULL;  // 1 second
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPmTmr), 4U),
            X86AcpiPm::kPmTimerFreqHz);
  ticks = 10'000'000'000'000ULL;  // 10,000 seconds (exceeds 64-bit `ticks * 3579545`!)
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPmTmr), 4U),
            static_cast<uint32_t>(10'000ULL * X86AcpiPm::kPmTimerFreqHz));

  // 2. `PM1_EN` RW and `PM1a_CNT` S5 poweroff (`SLP_EN | SLP_TYP=5`).
  io.Write(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1En), 2U, 0x0101U);
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1En), 2U),
            0x0101U);
  // Non-S5 sleep type must NOT invoke poweroff callback.
  io.Write(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1Cnt), 2U,
           X86AcpiPm::kPm1CntSlpEn | (3U << X86AcpiPm::kPm1CntSlpTypShift));
  EXPECT_EQ(poweroff_code, -1);
  // S5 soft-off triggers callback outside lock and resets PM registers cleanly.
  io.Write(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1Cnt), 2U,
           X86AcpiPm::kPm1CntSlpEn | (X86AcpiPm::kSlpTypS5 << X86AcpiPm::kPm1CntSlpTypShift));
  EXPECT_EQ(poweroff_code, 0);
  EXPECT_EQ(io.Read(static_cast<uint16_t>(X86AcpiPm::kAcpiPmBase + X86AcpiPm::kRegPm1En), 2U), 0U);

  // 3. PIT ch2 calibration: program mode 0 lo/hi reload = 1193 (~1 ms), toggle GATE2.
  ticks = 5'000'000ULL;
  io.Write(static_cast<uint16_t>(X86AcpiPm::kPitBase + 3U), 1U, 0xB0U);
  io.Write(static_cast<uint16_t>(X86AcpiPm::kPitBase + 2U), 1U, 1193U & 0xFFU);
  io.Write(static_cast<uint16_t>(X86AcpiPm::kPitBase + 2U), 1U, (1193U >> 8) & 0xFFU);
  EXPECT_EQ(io.Read(X86AcpiPm::kPortBBase, 1U) & X86AcpiPm::kPortBOut2, 0U);

  // Refresh bit (bit 4) toggles on ReadPort and remains stable on PeekPort.
  const uint32_t pb_read1 = io.Read(X86AcpiPm::kPortBBase, 1U);
  const uint32_t pb_peek = io.Peek(X86AcpiPm::kPortBBase, 1U);
  const uint32_t pb_read2 = io.Read(X86AcpiPm::kPortBBase, 1U);
  EXPECT_EQ(pb_peek & X86AcpiPm::kPortBRefresh, pb_read1 & X86AcpiPm::kPortBRefresh);
  EXPECT_NE(pb_read2 & X86AcpiPm::kPortBRefresh, pb_read1 & X86AcpiPm::kPortBRefresh);

  // Raise GATE2 and advance 500 us -> OUT2 still 0, latch reads ~597 remaining ticks.
  io.Write(X86AcpiPm::kPortBBase, 1U, X86AcpiPm::kPortBGate2);
  ticks += 500'000ULL;
  EXPECT_EQ(io.Read(X86AcpiPm::kPortBBase, 1U) & X86AcpiPm::kPortBOut2, 0U);
  io.Write(static_cast<uint16_t>(X86AcpiPm::kPitBase + 3U), 1U, 0x80U);  // Latch ch2.
  const uint32_t lo = io.Read(static_cast<uint16_t>(X86AcpiPm::kPitBase + 2U), 1U);
  const uint32_t hi = io.Read(static_cast<uint16_t>(X86AcpiPm::kPitBase + 2U), 1U);
  EXPECT_EQ(lo | (hi << 8), 597U);

  // Advance past 1 ms -> OUT2 latches 1.
  ticks += 600'000ULL;
  EXPECT_NE(io.Read(X86AcpiPm::kPortBBase, 1U) & X86AcpiPm::kPortBOut2, 0U);
}

namespace {

class DummyPciEndpoint final : public PciDevice {
 public:
  explicit DummyPciEndpoint(const PciDeviceId& id) : PciDevice(id) {
    EXPECT_TRUE(RegisterBar(/*bar_idx=*/0U, /*size=*/4096ULL, /*is_64bit=*/false,
                            /*prefetchable=*/false));
  }
  uint64_t BarRead(uint8_t /*bar_idx*/, uint64_t /*offset*/, uint8_t /*size*/) override {
    return 0ULL;
  }
  uint64_t BarPeek(uint8_t /*bar_idx*/, uint64_t /*offset*/, uint8_t /*size*/) override {
    return 0ULL;
  }
  void BarWrite(uint8_t /*bar_idx*/, uint64_t /*offset*/, uint8_t /*size*/,
                uint64_t /*value*/) override {}
};

}  // namespace

TEST(X86HwTest, PciIoType1ConfigReadsHostBridgeAndTriggers0x0Cf9ResetOutsideLock) {
  X86ApicController apic(/*num_cpus=*/1U);
  PciHostBridge pci_host(
      0xC000'0000ULL, 0x2FEF'0000ULL, 0x1'0000'0000ULL, 0x4'0000'0000ULL,
      [&](uint32_t irq, bool level) { apic.SetIrq(irq, level); },
      /*irq_base=*/16U);

  PciDeviceId ep_id{};
  ep_id.vendor_id = 0x1234U;
  ep_id.device_id = 0x5678U;
  ep_id.class_code = 0x020000U;
  ep_id.interrupt_pin = 1U;
  auto ep = std::make_unique<DummyPciEndpoint>(ep_id);
  DummyPciEndpoint* ep_ptr = ep.get();
  const auto slot_res = pci_host.AttachDevice(std::move(ep));
  ASSERT_TRUE(slot_res.IsOk());
  ASSERT_EQ(slot_res.Value(), 1U);

  int reset_count = 0;
  X86PciIo pci_io(pci_host, [&]() {
    ++reset_count;
    // Re-entering `Reset()` inside `on_reset` proves `X86PciIo::mu_` is not held.
    pci_io.Reset();
  });

  IoPortSpace io;
  ASSERT_TRUE(io.RegisterPortRange(X86PciIo::kBasePort, X86PciIo::kPortCount, &pci_io).IsOk());

  // With CONFIG_ADDRESS[31] == 0, reads float high (`0xFFFFFFFF`).
  EXPECT_EQ(io.Read(0x0CFCU, 4U), 0xFFFF'FFFFU);
  EXPECT_EQ(io.Read(0x0CFCU, 2U), 0xFFFFU);
  EXPECT_EQ(io.Read(0x0CFCU, 1U), 0xFFU);

  // Enable `00:00.0`, reg `0x00`: verify 4/2/1-byte lane reads of Red Hat `0x1B36:0x0008`.
  io.Write(0x0CF8U, 4U, 0x8000'0003U);  // Low 2 bits must be masked off.
  EXPECT_EQ(io.Peek(0x0CF8U, 4U), 0x8000'0000U);
  EXPECT_EQ(io.Read(0x0CF8U, 4U), 0x8000'0000U);
  EXPECT_EQ(io.Read(0x0CFCU, 4U), 0x0008'1B36U);
  EXPECT_EQ(io.Read(0x0CFCU, 2U), 0x1B36U);
  EXPECT_EQ(io.Read(0x0CFEU, 2U), 0x0008U);
  EXPECT_EQ(io.Read(0x0CFDU, 1U), 0x1BU);

  // Non-zero register offset read on `00:00.0`: reg `0x08` Class Code (`0x060000 << 8`).
  io.Write(0x0CF8U, 4U, 0x8000'0008U);
  EXPECT_EQ(io.Peek(0x0CFCU, 4U), 0x0600'0000U);
  EXPECT_EQ(io.Read(0x0CFCU, 4U), 0x0600'0000U);

  // Config reads & writes on endpoint slot `00:01.0` verify Type-1 dev/reg shift & propagation.
  io.Write(0x0CF8U, 4U, 0x8000'0800U);
  EXPECT_EQ(io.Read(0x0CFCU, 4U), 0x5678'1234U);
  io.Write(0x0CF8U, 4U, 0x8000'0808U);
  EXPECT_EQ(io.Read(0x0CFCU, 4U), 0x0200'0000U);

  io.Write(0x0CF8U, 4U, 0x8000'0804U);
  const uint16_t cmd = PciDevice::kCmdMemorySpace | PciDevice::kCmdBusMaster;
  io.Write(0x0CFCU, 2U, cmd);
  EXPECT_EQ(io.Peek(0x0CFCU, 2U), cmd);
  EXPECT_EQ(io.Read(0x0CFCU, 2U), cmd);
  EXPECT_EQ(ep_ptr->Command(), cmd);

  io.Write(0x0CF8U, 4U, 0x8000'083CU);
  EXPECT_EQ(io.Peek(0x0CF8U, 4U), 0x8000'083CU);
  io.Write(0x0CFCU, 1U, 0x0BU);
  EXPECT_EQ(io.Peek(0x0CFCU, 1U), 0x0BU);
  EXPECT_EQ(io.Read(0x0CFCU, 1U), 0x0BU);

  // Non-existent function `00:02.0` returns all-1s via ECAM.
  io.Write(0x0CF8U, 4U, 0x8000'1000U);
  EXPECT_EQ(io.Read(0x0CFCU, 4U), 0xFFFF'FFFFU);

  // Verify `0x0CF9` `SYS_RST` alone (0x02) does not reset; `RST_CPU` (0x06) triggers callback.
  io.Write(0x0CF9U, 1U, 0x02U);
  EXPECT_EQ(io.Read(0x0CF9U, 1U), 0x02U);
  EXPECT_EQ(reset_count, 0);
  io.Write(0x0CF9U, 1U, 0x06U);
  EXPECT_EQ(reset_count, 1);
  EXPECT_EQ(io.Read(0x0CF9U, 1U), 0U);  // Cleared by re-entrant `pci_io.Reset()`.
}

}  // namespace
