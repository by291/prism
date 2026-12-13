// =============================================================================
// tests/unit/test_arm_hw.cpp — Unit Tests for GICv3, PL011 UART, and PL031 RTC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <string>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/intc/gicv3.hpp"
#include "hw/misc/pl011.hpp"
#include "hw/misc/pl031.hpp"

namespace {

using prism::AddressSpace;
using prism::Gicv3;
using prism::Pl011;
using prism::Pl031;

constexpr uint16_t kIccPmrEl1 = prism::EncodeA64SysRegKey(3, 0, 4, 6, 0);
constexpr uint16_t kIccDirEl1 = prism::EncodeA64SysRegKey(3, 0, 12, 11, 1);
constexpr uint16_t kIccRprEl1 = prism::EncodeA64SysRegKey(3, 0, 12, 11, 3);
constexpr uint16_t kIccSgi1rEl1 = prism::EncodeA64SysRegKey(3, 0, 12, 11, 5);
constexpr uint16_t kIccIar1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 0);
constexpr uint16_t kIccEoir1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 1);
constexpr uint16_t kIccHppir1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 2);
constexpr uint16_t kIccCtlrEl1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 4);
constexpr uint16_t kIccSreEl1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 5);
constexpr uint16_t kIccIgrpen1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 7);

TEST(ArmHwTest, Gicv3DistributorRedistributorPriorityMaskingEoiModeAndSgiIpi) {
  AddressSpace bus(0x4000'0000ULL, 0x10000U);
  Gicv3 gic(/*num_cpus=*/2U);
  ASSERT_TRUE(gic.RegisterMmio(bus).IsOk());

  int wake_count = 0;
  gic.SetIrqWakeCallback([&]() { ++wake_count; });

  // 1. Verify mandatory GICv3 discovery IDs (`PIDR2` ArchRev=3, `GICR_TYPER.Last`, `WAKER`).
  EXPECT_EQ((gic.ReadGicd(0xFFE8ULL, 4U) >> 4) & 0xFU, 3U);
  EXPECT_EQ((gic.ReadGicr(0xFFE8ULL, 4U) >> 4) & 0xFU, 3U);
  const uint64_t typer0 = gic.ReadGicr(0x0008ULL, 8U);
  const uint64_t typer1 = gic.ReadGicr(Gicv3::kGicrStride + 0x0008ULL, 8U);
  EXPECT_EQ(typer0 & (1ULL << 4), 0ULL);      // CPU 0 is NOT Last.
  EXPECT_NE(typer1 & (1ULL << 4), 0ULL);      // CPU 1 IS Last.
  EXPECT_EQ((typer1 >> 32) & 0xFFULL, 1ULL);  // Aff0 == 1.

  // Clear `GICR_WAKER.ProcessorSleep` -> `ChildrenAsleep` drops immediately.
  EXPECT_EQ(gic.ReadGicr(0x0014ULL, 4U), 0x6ULL);
  gic.WriteGicr(0x0014ULL, 4U, 0ULL);
  EXPECT_EQ(gic.ReadGicr(0x0014ULL, 4U), 0ULL);

  // 2. Enable GICD Group 1, enable SPI 33 routed to CPU 1 at priority 0x40.
  gic.WriteGicd(0x0000ULL, 4U, 0x13ULL);
  gic.WriteGicd(0x0104ULL, 4U, 1ULL << (33U - 32U));  // ISENABLER1 bit 1 = INTID 33
  gic.WriteGicd(0x0400ULL + 33U, 1U, 0x40ULL);        // Byte write priority
  gic.WriteGicd(0x6000ULL + 33U * 8U, 8U, 1ULL);      // IROUTER33 -> CPU 1

  auto* cpu0 = gic.CpuGicTarget(0U);
  auto* cpu1 = gic.CpuGicTarget(1U);
  ASSERT_NE(cpu0, nullptr);
  ASSERT_NE(cpu1, nullptr);

  uint64_t val = 0ULL;
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccSreEl1, val));
  EXPECT_EQ(val & 1ULL, 1ULL);

  // Verify `ICC_AP0R0..3_EL1` (`3,0,12,8,4..7`) read/write (probed by Linux
  // 6.12 `gic_cpu_sys_reg_init` when `ICC_CTLR_EL1.PRIbits == 7`).
  for (uint8_t op2 = 4U; op2 <= 7U; ++op2) {
    const uint16_t key = prism::EncodeA64SysRegKey(3, 0, 12, 8, op2);
    const uint64_t pattern = 0x10U + op2;
    ASSERT_TRUE(cpu1->WriteIccSysReg(key, pattern));
    ASSERT_TRUE(cpu1->ReadIccSysReg(key, val));
    EXPECT_EQ(val, pattern);
    ASSERT_TRUE(cpu1->WriteIccSysReg(key, 0ULL));
  }

  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccPmrEl1, 0x80ULL));
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccIgrpen1El1, 1ULL));

  // Asserting SPI 33 wakes CPU 1 and surfaces INTID 33 on `ICC_IAR1_EL1`.
  gic.SetIrq(33U, true);
  EXPECT_FALSE(gic.IrqPending(0U));
  EXPECT_TRUE(gic.IrqPending(1U));
  EXPECT_GT(wake_count, 0);

  // Lowering `PMR` to `0x40` masks SPI 33 (`0x40 < 0x40` is false).
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccPmrEl1, 0x40ULL));
  EXPECT_FALSE(gic.IrqPending(1U));
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccPmrEl1, 0xF0ULL));
  EXPECT_TRUE(gic.IrqPending(1U));

  // Test `EOImode = 1` (split priority drop via `EOIR1` and deactivate via `DIR`).
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccCtlrEl1, 1ULL << 1));
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccHppir1El1, val));
  EXPECT_EQ(val, 33ULL);
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccIar1El1, val));
  EXPECT_EQ(val, 33ULL);
  EXPECT_FALSE(gic.IrqPending(1U));  // Active, not re-offered!
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccRprEl1, val));
  EXPECT_EQ(val, 0x40ULL);

  // `EOIR1` drops running priority back to `0xFF`, but keeps SPI 33 active until `DIR`.
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccEoir1El1, 33ULL));
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccRprEl1, val));
  EXPECT_EQ(val, 0xFFULL);
  EXPECT_FALSE(gic.IrqPending(1U));

  // Deassert level line and write `ICC_DIR_EL1` -> cleanly idle!
  gic.SetIrq(33U, false);
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccDirEl1, 33ULL));
  EXPECT_FALSE(gic.IrqPending(1U));

  // 3. `ICC_SGI1R_EL1` unicast SGI #5 from CPU 0 -> CPU 1.
  gic.WriteGicr(Gicv3::kGicrStride + 0x10100ULL, 4U, 1ULL << 5);  // Enable SGI 5 on CPU 1
  gic.WriteGicr(Gicv3::kGicrStride + 0x10400ULL + 5U, 1U, 0x20ULL);
  const uint64_t sgi_val = (5ULL << 24) | (1ULL << 1);            // INTID=5, TargetList=CPU 1
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccSgi1rEl1, sgi_val));
  EXPECT_TRUE(gic.IrqPending(1U));
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccIar1El1, val));
  EXPECT_EQ(val, 5ULL);
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccEoir1El1, 5ULL));
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccDirEl1, 5ULL));
  EXPECT_FALSE(gic.IrqPending(1U));

  // 4. Generic Timer PPI 27 live refresh across `IAR1` / `EOIR1` (zero spurious storm).
  bool vtimer_line = true;
  gic.SetCpuTimerPoll(0U, [&](bool& vt, bool& pt) {
    vt = vtimer_line;
    pt = false;
  });
  gic.WriteGicr(0x10100ULL, 4U, 1ULL << Gicv3::kPpiVtimer);
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccPmrEl1, 0xF0ULL));
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccIgrpen1El1, 1ULL));
  ASSERT_TRUE(cpu0->ReadIccSysReg(kIccIar1El1, val));
  EXPECT_EQ(val, static_cast<uint64_t>(Gicv3::kPpiVtimer));
  // Simulate handler reprogramming `CNTV_CVAL` (lowering line) BEFORE `EOIR1`.
  vtimer_line = false;
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccEoir1El1, Gicv3::kPpiVtimer));
  EXPECT_FALSE(gic.IrqPending(0U));
}

TEST(ArmHwTest, Pl011PrimeCellIdsTxRxFifoAndIrqLifecycle) {
  Gicv3 gic(1U);
  gic.WriteGicd(0x0000ULL, 4U, 0x13ULL);
  gic.WriteGicd(0x0104ULL, 4U, 1ULL << (Pl011::kDefaultIrq - 32U));
  auto* cpu0 = gic.CpuGicTarget(0U);
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccPmrEl1, 0xF0ULL));
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccIgrpen1El1, 1ULL));

  std::string tx_out;
  Pl011 uart(gic, Pl011::kDefaultIrq, [&](uint8_t b) { tx_out.push_back(static_cast<char>(b)); });

  // PrimeCell ID verification (`PID0=0x11`, `CID3=0xB1`).
  EXPECT_EQ(uart.Read(0xFE0ULL, 4U), 0x11ULL);
  EXPECT_EQ(uart.Read(0xFF0ULL, 4U), 0x0DULL);
  EXPECT_EQ(uart.Read(0xFFCULL, 4U), 0xB1ULL);

  // TX writes emit synchronously and `UARTFR` reports TXFE + RXFE.
  uart.Write(Pl011::kRegDr, 4U, 'H');
  uart.Write(Pl011::kRegDr, 4U, 'i');
  EXPECT_EQ(tx_out, "Hi");
  EXPECT_EQ(uart.Read(Pl011::kRegFr, 4U), static_cast<uint64_t>(Pl011::kFrTxfe | Pl011::kFrRxfe));

  // Unmask RX IRQ (`RXIM`), push bytes, `Peek` without popping, then pop and verify IRQ drops.
  uart.Write(Pl011::kRegImsc, 4U, Pl011::kIntRx);
  EXPECT_FALSE(gic.IrqPending(0U));
  uart.PushRxByte('A');
  uart.PushRxByte('B');
  EXPECT_TRUE(gic.IrqPending(0U));
  EXPECT_EQ(uart.Peek(Pl011::kRegDr, 4U), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Read(Pl011::kRegDr, 4U), static_cast<uint64_t>('A'));
  EXPECT_TRUE(gic.IrqPending(0U));
  EXPECT_EQ(uart.Read(Pl011::kRegDr, 4U), static_cast<uint64_t>('B'));
  EXPECT_FALSE(gic.IrqPending(0U));

  // Unmask TX IRQ (`TXIM`), verify asserted, clear via `UARTICR` (`TXIC`).
  uart.Write(Pl011::kRegImsc, 4U, Pl011::kIntTx);
  EXPECT_TRUE(gic.IrqPending(0U));
  uart.Write(Pl011::kRegIcr, 4U, Pl011::kIntTx);
  EXPECT_FALSE(gic.IrqPending(0U));
}

TEST(ArmHwTest, Pl031PrimeCellIdsTimeOffsetAndAlarmScheduler) {
  Gicv3 gic(1U);
  gic.WriteGicd(0x0000ULL, 4U, 0x13ULL);
  gic.WriteGicd(0x0104ULL, 4U, 1ULL << (Pl031::kDefaultIrq - 32U));
  auto* cpu0 = gic.CpuGicTarget(0U);
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccPmrEl1, 0xF0ULL));
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccIgrpen1El1, 1ULL));

  uint64_t fake_utc = 1'700'000'000ULL;
  Pl031 rtc(gic, Pl031::kDefaultIrq, [&]() { return fake_utc; });

  EXPECT_EQ(rtc.Read(0xFE0ULL, 4U), 0x31ULL);
  EXPECT_EQ(rtc.Read(0xFFCULL, 4U), 0xB1ULL);
  EXPECT_EQ(rtc.Read(Pl031::kRegDr, 4U), 1'700'000'000ULL);

  // `RTCLR` updates guest offset cleanly.
  rtc.Write(Pl031::kRegLr, 4U, 1'700'000'100ULL);
  EXPECT_EQ(rtc.Read(Pl031::kRegDr, 4U), 1'700'000'100ULL);

  // Alarm match scheduling + firing + W1C clear.
  uint64_t scheduled_delay_ms = 0ULL;
  std::function<void()> fire_cb;
  uint64_t cancelled_id = 0ULL;
  rtc.SetAlarmScheduler(
      [&](uint64_t delay_ms, std::function<void()> cb) -> uint64_t {
        scheduled_delay_ms = delay_ms;
        fire_cb = std::move(cb);
        return 42ULL;
      },
      [&](uint64_t tid) { cancelled_id = tid; });

  rtc.Write(Pl031::kRegImsc, 4U, 1ULL);
  rtc.Write(Pl031::kRegMr, 4U, 1'700'000'105ULL);
  EXPECT_EQ(scheduled_delay_ms, 5000ULL);
  ASSERT_TRUE(static_cast<bool>(fire_cb));
  EXPECT_FALSE(gic.IrqPending(0U));

  fake_utc += 5ULL;
  fire_cb();
  EXPECT_TRUE(gic.IrqPending(0U));
  EXPECT_EQ(rtc.Read(Pl031::kRegMis, 4U), 1ULL);

  rtc.Write(Pl031::kRegIcr, 4U, 1ULL);
  EXPECT_FALSE(gic.IrqPending(0U));

  // Arm another alarm and verify `Reset()` cancels the scheduled host timer.
  rtc.Write(Pl031::kRegMr, 4U, 1'700'000'200ULL);
  rtc.Reset();
  EXPECT_EQ(cancelled_id, 42ULL);
}

}  // namespace
