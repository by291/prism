// =============================================================================
// tests/unit/test_arm_hw.cpp — Unit Tests for GICv3, PL011 UART, and PL031 RTC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/intc/gicv3.hpp"
#include "hw/intc/gicv3_its.hpp"
#include "hw/misc/pl011.hpp"
#include "hw/misc/pl031.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"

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

TEST(ArmHwTest, Gicv3ItsCommandQueueLpiRoutingAndPciRequesterIdMsix) {
  constexpr uint64_t kDramBase = 0x4000'0000ULL;
  constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;
  auto bus_res = AddressSpace::Create(kDramBase, kDramSize);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace bus = std::move(bus_res).Value();

  Gicv3 gic(2U);
  int wake_count = 0;
  gic.SetIrqWakeCallback([&]() { ++wake_count; });
  ASSERT_TRUE(gic.RegisterMmio(bus).IsOk());

  // 1. Verify LPI / ITS capability bits and register read/write contracts.
  EXPECT_NE(gic.ReadGicd(0x0004ULL, 4U) & (1ULL << 17), 0ULL);                  // GICD_TYPER.LPIS
  EXPECT_NE(gic.ReadGicr(0x0008ULL, 8U) & 1ULL, 0ULL);                          // GICR_TYPER.PLPIS
  EXPECT_EQ(gic.ReadGits(prism::Gicv3Its::kRegPidr2, 4U), 0x3BULL);
  EXPECT_NE(gic.ReadGits(prism::Gicv3Its::kRegCtlr, 4U) & (1ULL << 31), 0ULL);  // Quiescent

  const uint64_t its_typer = gic.ReadGits(prism::Gicv3Its::kRegTyper, 8U);
  EXPECT_EQ(its_typer & 1ULL, 1ULL);          // Physical = 1
  EXPECT_EQ((its_typer >> 19) & 1ULL, 0ULL);  // PTA = 0 (Processor_Number)
  EXPECT_EQ((gic.ReadGits(prism::Gicv3Its::kRegBaser0, 8U) >> 56) & 7ULL, 1ULL);  // Devices
  EXPECT_EQ((gic.ReadGits(prism::Gicv3Its::kRegBaser0 + 8ULL, 8U) >> 56) & 7ULL, 4ULL);

  // 2. Configure shared LPI `PROPBASER` (at `kDramBase + 0x10000`, 16-bit IDs -> 0x0F)
  //    and per-CPU `PENDBASER`, verifying split 32-bit access + `PTZ` clearing.
  constexpr uint64_t kPropBase = kDramBase + 0x0001'0000ULL;
  constexpr uint64_t kPendBase0 = kDramBase + 0x0002'0000ULL;
  constexpr uint64_t kPendBase1 = kDramBase + 0x0003'0000ULL;
  constexpr uint64_t kCmdRingBase = kDramBase + 0x0004'0000ULL;

  gic.WriteGicr(0x0070ULL, 4U, static_cast<uint32_t>(kPropBase | 0x0FULL));
  gic.WriteGicr(0x0074ULL, 4U, static_cast<uint32_t>(kPropBase >> 32));
  EXPECT_EQ(gic.ReadGicr(0x0070ULL, 8U), kPropBase | 0x0FULL);
  gic.WriteGicr(0x0078ULL, 8U, kPendBase0 | (uint64_t{1} << 62));  // Set PTZ
  EXPECT_EQ(gic.ReadGicr(0x0078ULL, 8U), kPendBase0);              // PTZ cleared on readback
  gic.WriteGicr(0x0000ULL, 4U, 1ULL);                              // EnableLPIs CPU 0

  gic.WriteGicr(Gicv3::kGicrStride + 0x0070ULL, 8U, kPropBase | 0x0FULL);
  gic.WriteGicr(Gicv3::kGicrStride + 0x0078ULL, 8U, kPendBase1);
  gic.WriteGicr(Gicv3::kGicrStride + 0x0000ULL, 4U, 1ULL);  // EnableLPIs CPU 1

  auto* cpu0 = gic.CpuGicTarget(0U);
  auto* cpu1 = gic.CpuGicTarget(1U);
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccPmrEl1, 0xF0ULL));
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccIgrpen1El1, 1ULL));
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccPmrEl1, 0xF0ULL));
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccIgrpen1El1, 1ULL));

  // Enable LPI 8192 (prio 0x40) and LPI 8200 (prio 0x20) in guest DRAM `PROPBASER`.
  uint8_t* prop_ram = bus.DramHostPtr(kPropBase, 0x10000U);
  ASSERT_NE(prop_ram, nullptr);
  prop_ram[0] = 0x40U | 0x01U;  // LPI 8192: enabled, prio 0x40
  prop_ram[8] = 0x20U | 0x01U;  // LPI 8200: enabled, prio 0x20

  // 3. Configure ITS command queue (`CBASER` 1 page = 4 KiB) and enqueue commands:
  //    `MAPC(icid=0->cpu0)`, `MAPC(icid=1->cpu1)`, `MAPD(dev=0x08)`, `MAPD(dev=0x10)`,
  //    `MAPTI(dev=0x08, ev=0 -> lpi=8192, icid=0)`, `MAPTI(dev=0x10, ev=3 -> lpi=8200, icid=1)`,
  //    `INVALL(icid=0)`, `INVALL(icid=1)`, `SYNC`.
  uint8_t* ring_ram = bus.DramHostPtr(kCmdRingBase, 4096U);
  ASSERT_NE(ring_ram, nullptr);
  uint64_t cmd_off = 0ULL;
  auto push_cmd = [&](uint64_t dw0, uint64_t dw1, uint64_t dw2, uint64_t dw3) {
    std::memcpy(ring_ram + cmd_off + 0U, &dw0, 8U);
    std::memcpy(ring_ram + cmd_off + 8U, &dw1, 8U);
    std::memcpy(ring_ram + cmd_off + 16U, &dw2, 8U);
    std::memcpy(ring_ram + cmd_off + 24U, &dw3, 8U);
    cmd_off += 32ULL;
  };

  gic.WriteGits(prism::Gicv3Its::kRegCbaser, 8U, kCmdRingBase | (uint64_t{1} << 63));
  push_cmd(prism::Gicv3Its::kCmdMapc, 0ULL, (uint64_t{1} << 63) | (0ULL << 16) | 0ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdMapc, 0ULL, (uint64_t{1} << 63) | (1ULL << 16) | 1ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdMapd | (0x08ULL << 32), 0ULL, uint64_t{1} << 63, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdMapd | (0x10ULL << 32), 0ULL, uint64_t{1} << 63, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdMapti | (0x08ULL << 32), (8192ULL << 32) | 0ULL, 0ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdMapti | (0x10ULL << 32), (8200ULL << 32) | 3ULL, 1ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdInvall, 0ULL, 0ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdInvall, 0ULL, 1ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdSync, 0ULL, 0ULL, 0ULL);

  // Queue commands while disabled -> `CWRITER` advances, then enabling `GITS_CTLR`
  // drains the ring immediately (`CREADR == CWRITER`).
  gic.WriteGits(prism::Gicv3Its::kRegCwriter, 8U, cmd_off);
  EXPECT_EQ(gic.ReadGits(prism::Gicv3Its::kRegCreadr, 8U), 0ULL);
  gic.WriteGits(prism::Gicv3Its::kRegCtlr, 4U, 1ULL);
  EXPECT_EQ(gic.ReadGits(prism::Gicv3Its::kRegCreadr, 8U), cmd_off);

  // 4. Wire `PciHostBridge` with Requester-ID-aware MSI sink -> `Gicv3::WriteMsi`.
  class DummyMsixPci final : public prism::PciDevice {
   public:
    DummyMsixPci()
        : prism::PciDevice(prism::PciDeviceId{.vendor_id = 0x1AF4U,
                                              .device_id = 0x1041U,
                                              .revision_id = 1U,
                                              .class_code = 0x020000U,
                                              .subsystem_vendor_id = 0x1AF4U,
                                              .subsystem_id = 1U,
                                              .interrupt_pin = 1U}) {
      RegisterBar(0U, 0x2000ULL, /*is_64bit=*/true, /*prefetchable=*/false);
      EnableMsix(/*num_vectors=*/4U, /*table_bar=*/0U, /*table_offset=*/0U, /*pba_bar=*/0U,
                 /*pba_offset=*/0x1000U);
    }
    uint64_t BarRead(uint8_t, uint64_t off, uint8_t sz) override {
      return (off < 0x1000U) ? ReadMsixTable(off, sz) : ReadMsixPba(off - 0x1000U, sz);
    }
    uint64_t BarPeek(uint8_t, uint64_t off, uint8_t sz) override { return BarRead(0U, off, sz); }
    void BarWrite(uint8_t, uint64_t off, uint8_t sz, uint64_t val) override {
      if (off < 0x1000U) {
        WriteMsixTable(off, sz, val);
      }
    }
    void TriggerVector(uint16_t vec) { TriggerMsix(vec); }
  };

  prism::PciHostBridge pci(
      0x1000'0000ULL, 0x2EFF'0000ULL, 0x4'0000'0000ULL, 0x4'0000'0000ULL,
      [&](uint32_t irq, bool lvl) { gic.SetIrq(irq, lvl); }, 35U);
  pci.SetMsiWriteWithIdSink(
      [&](uint64_t addr, uint32_t data, uint32_t req_id) { gic.WriteMsi(addr, data, req_id); });

  auto dev1 = std::make_unique<DummyMsixPci>();
  auto dev2 = std::make_unique<DummyMsixPci>();
  DummyMsixPci* raw1 = dev1.get();
  DummyMsixPci* raw2 = dev2.get();
  ASSERT_EQ(pci.AttachDevice(std::move(dev1)).Value(), 1U);  // BDF requester_id = 0x08
  ASSERT_EQ(pci.AttachDevice(std::move(dev2)).Value(), 2U);  // BDF requester_id = 0x10

  const uint64_t translater = Gicv3::kDefaultGitsBase + prism::Gicv3Its::kTranslaterOffset;
  // Program MSI-X table entry 0 on slot 1 (ev=0) and entry 1 on slot 2 (ev=3), enable MSI-X.
  raw1->BarWrite(0U, 0U, 8U, translater);
  raw1->BarWrite(0U, 8U, 4U, 0U);
  raw1->BarWrite(0U, 12U, 4U, 0U);  // unmasked
  raw1->ConfigWrite(0x42U, 2U, prism::PciDevice::kMsixCtrlEnable);

  raw2->BarWrite(0U, 16U, 8U, translater);
  raw2->BarWrite(0U, 24U, 4U, 3U);
  raw2->BarWrite(0U, 28U, 4U, 0U);  // unmasked
  raw2->ConfigWrite(0x42U, 2U, prism::PciDevice::kMsixCtrlEnable);

  // Trigger Slot 1 -> LPI 8192 on CPU 0; Trigger Slot 2 -> LPI 8200 on CPU 1!
  raw1->TriggerVector(0U);
  EXPECT_TRUE(gic.IrqPending(0U));
  EXPECT_FALSE(gic.IrqPending(1U));

  uint64_t iar = 0ULL;
  ASSERT_TRUE(cpu0->ReadIccSysReg(kIccIar1El1, iar));
  EXPECT_EQ(iar, 8192ULL);
  EXPECT_FALSE(gic.IrqPending(0U));  // Edge-cleared immediately (no Active state)
  ASSERT_TRUE(cpu0->WriteIccSysReg(kIccEoir1El1, 8192ULL));

  raw2->TriggerVector(1U);
  EXPECT_TRUE(gic.IrqPending(1U));
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccIar1El1, iar));
  EXPECT_EQ(iar, 8200ULL);
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccEoir1El1, 8200ULL));

  // 5. Verify `MOVI` migrates `(dev=0x08, ev=0)` from CPU 0 -> CPU 1, and `INT` fires it!
  push_cmd(prism::Gicv3Its::kCmdMovi | (0x08ULL << 32), 0ULL, 1ULL, 0ULL);
  push_cmd(prism::Gicv3Its::kCmdInt | (0x08ULL << 32), 0ULL, 0ULL, 0ULL);
  gic.WriteGits(prism::Gicv3Its::kRegCwriter, 8U, cmd_off);
  EXPECT_FALSE(gic.IrqPending(0U));
  EXPECT_TRUE(gic.IrqPending(1U));
  ASSERT_TRUE(cpu1->ReadIccSysReg(kIccIar1El1, iar));
  EXPECT_EQ(iar, 8192ULL);
  ASSERT_TRUE(cpu1->WriteIccSysReg(kIccEoir1El1, 8192ULL));

  // 6. Verify `Reset()` clears LPI enable & ITS state cleanly for warm reboot.
  gic.Reset();
  EXPECT_EQ(gic.ReadGicr(0x0000ULL, 4U), 0ULL);
  EXPECT_EQ(gic.ReadGits(prism::Gicv3Its::kRegCtlr, 4U) & 1ULL, 0ULL);
  EXPECT_GT(wake_count, 0);
}

}  // namespace
