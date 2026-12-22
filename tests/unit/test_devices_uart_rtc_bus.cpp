// =============================================================================
// tests/unit/test_devices_uart_rtc_bus.cpp — UART, Goldfish RTC & Bus Tests
// =============================================================================

#include "unit/devices_test_helpers.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/intc/plic.hpp"
#include "hw/misc/goldfish_rtc.hpp"
#include "hw/misc/rtc_alarm_timer.hpp"
#include "hw/misc/serial_fifo_core.hpp"
#include "hw/misc/uart16550.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace {

using namespace prism::test_devices;
using prism::Uart16550;

TEST(DevicesTest, Uart16550TxCallbackThreIrqRxFifoAndDlab) {
  Plic plic;
  plic.Write(10ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 10);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  Uart16550 uart(plic, 10U);
  std::vector<uint8_t> tx_bytes;
  uart.SetTxCallback([&](uint8_t byte) { tx_bytes.push_back(byte); });

  // Initial LSR has THRE | TEMT (0x60) and DR == 0.
  EXPECT_EQ(uart.Read(5ULL, 1), 0x60ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0x01ULL);

  // DLAB == 1 switches +0/+1 to DLL/DLM without affecting IER or THR.
  uart.Write(3ULL, 1, 0x80ULL);
  uart.Write(0ULL, 1, 0x03ULL);
  uart.Write(1ULL, 1, 0x00ULL);
  EXPECT_EQ(uart.Read(0ULL, 1), 0x03ULL);
  EXPECT_EQ(uart.Read(1ULL, 1), 0x00ULL);
  uart.Write(3ULL, 1, 0x03ULL);  // 8N1, DLAB = 0.

  // Scratchpad R/W.
  uart.Write(7ULL, 1, 0xA5ULL);
  EXPECT_EQ(uart.Read(7ULL, 1), 0xA5ULL);

  // Enable FIFO + RX/TX interrupts (mirrors `xv6` `uartinit()`).
  uart.Write(2ULL, 1, 0x07ULL);
  uart.Write(1ULL, 1, 0x03ULL);
  EXPECT_TRUE(plic.SeipPending());

  // Reading IIR reports THRE (0xC2 with FIFO enabled) and clears `thre_ip_`.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC2ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC1ULL);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());

  // Writing THR invokes TX callback and raises TX-empty interrupt.
  uart.Write(0ULL, 1, 'H');
  ASSERT_EQ(tx_bytes.size(), 1U);
  EXPECT_EQ(tx_bytes[0], static_cast<uint8_t>('H'));
  EXPECT_TRUE(plic.SeipPending());

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC2ULL);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());

  // `push_rx_byte` sets LSR.DR, raises IRQ 10, and reading RBR returns the byte.
  uart.PushRxByte('x');
  uart.PushRxByte('y');
  EXPECT_EQ(uart.Read(5ULL, 1) & 0x01ULL, 0x01ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC4ULL);  // RX Data Available (0x04) | FIFO (0xC0).

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(0ULL, 1), static_cast<uint64_t>('x'));
  EXPECT_EQ(uart.Read(5ULL, 1) & 0x01ULL, 0x01ULL);

  // Complete while `'y'` is still in RX FIFO -> level-triggered re-assertion.
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_TRUE(plic.SeipPending());

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(0ULL, 1), static_cast<uint64_t>('y'));
  EXPECT_EQ(uart.Read(5ULL, 1) & 0x01ULL, 0x00ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC1ULL);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());
}

TEST(DevicesTest, CrossPageDmaCodePageInvalidationAndAddressSpaceMmioDispatch) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Clint clint;
  Plic plic;
  Uart16550 uart(plic, Uart16550::kDefaultIrq);

  std::vector<uint64_t> invalidated_pages;
  VirtioBlkTestRig rig(bus, plic, prism::virt_map::kVirtioBlkIrq,
                       [&](uint64_t page) { invalidated_pages.push_back(page); });
  rig.backend->AttachMemoryImage(std::vector<uint8_t>(16ULL * 1024ULL, 0U));
  VirtioMmioDevice& blk = rig.dev;

  ASSERT_TRUE(bus.RegisterMmio(Clint::kBaseAddr, Clint::kSize, &clint).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(Plic::kBaseAddr, Plic::kSize, &plic).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(Uart16550::kBaseAddr, Uart16550::kSize, &uart).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(prism::virt_map::kVirtioBlkBase, VirtioMmioDevice::kSize, &blk).IsOk());

  // Verify bus MMIO dispatch across all 4 QEMU `virt` devices.
  uint64_t val = 0;
  ASSERT_TRUE(bus.WritePhys(Clint::kBaseAddr + Clint::kMtimecmpOffset, 8, 50ULL));
  ASSERT_TRUE(bus.ReadPhys(Clint::kBaseAddr + Clint::kMtimecmpOffset, 8, val));
  EXPECT_EQ(val, 50ULL);

  ASSERT_TRUE(bus.WritePhys(Plic::kBaseAddr + 4ULL, 4, 2ULL));
  ASSERT_TRUE(bus.ReadPhys(Plic::kBaseAddr + 4ULL, 4, val));
  EXPECT_EQ(val, 2ULL);

  std::string uart_out;
  uart.SetTxCallback([&](uint8_t byte) { uart_out.push_back(static_cast<char>(byte)); });
  ASSERT_TRUE(bus.WritePhys(Uart16550::kBaseAddr + Uart16550::kRegRbrThrDll, 1, 'O'));
  ASSERT_TRUE(bus.WritePhys(Uart16550::kBaseAddr + Uart16550::kRegRbrThrDll, 1, 'K'));
  EXPECT_EQ(uart_out, "OK");

  ASSERT_TRUE(
      bus.ReadPhys(prism::virt_map::kVirtioBlkBase + VirtioMmioDevice::kRegMagicValue, 4, val));
  EXPECT_EQ(val, VirtioMmioDevice::kMagicValue);

  // Scatter-gather write (2 x 512 B) + cross-page DMA read spanning `[0x80005E00, 0x80006200)`.
  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kSgPart1Paddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kSgPart2Paddr = kDramBase + 0x4800ULL;
  constexpr uint64_t kCrossPageReadPaddr = kDramBase + 0x5E00ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x7000ULL;

  SetupVirtioV2Queue(blk, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  uint8_t* part1 = bus.DramHostPtr(kSgPart1Paddr, 512U);
  uint8_t* part2 = bus.DramHostPtr(kSgPart2Paddr, 512U);
  ASSERT_NE(part1, nullptr);
  ASSERT_NE(part2, nullptr);
  for (size_t i = 0; i < 512U; ++i) {
    part1[i] = static_cast<uint8_t>((i + 0x11U) & 0xFFU);
    part2[i] = static_cast<uint8_t>((i + 0x77U) & 0xFFU);
  }

  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTOut, 2ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kSgPart1Paddr, 512U, kVirtqDescFlagNext, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kSgPart2Paddr, 512U, kVirtqDescFlagNext, 3U);
  WriteVirtqDesc(bus, kDescPaddr, 3U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  ASSERT_TRUE(
      bus.WritePhys(prism::virt_map::kVirtioBlkBase + VirtioMmioDevice::kRegQueueNotify, 4, 0ULL));
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  // Mark only the second page (`0x8000_6000`) as a code page; first page (`0x8000_5000`) is data.
  bus.MarkCodePage(kDramBase + 0x6000ULL);
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 2ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kCrossPageReadPaddr, 1024U,
                 kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 6ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 2U);
  ASSERT_TRUE(
      bus.WritePhys(prism::virt_map::kVirtioBlkBase + VirtioMmioDevice::kRegQueueNotify, 4, 0ULL));
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  const uint8_t* read_back = bus.DramHostPtr(kCrossPageReadPaddr, 1024U);
  ASSERT_NE(read_back, nullptr);
  EXPECT_EQ(std::memcmp(read_back, part1, 512U), 0);
  EXPECT_EQ(std::memcmp(read_back + 512U, part2, 512U), 0);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kDramBase + 0x6000ULL);
}

TEST(DevicesTest, Uart16550LoopbackModeAndMsrReflection) {
  Plic plic;
  Uart16550 uart(plic, Uart16550::kDefaultIrq);

  std::string host_tx;
  uart.SetTxCallback([&](uint8_t byte) { host_tx.push_back(static_cast<char>(byte)); });

  // Enable NS16550A loopback (`MCR_LOOP = 0x10`) with RTS|OUT1|OUT2 (`0x1E`), matching
  // Linux `serial8250` autoconfig probe: `MSR[7:4]` must reflect `DCD|RI|DSR|CTS`.
  uart.Write(Uart16550::kRegMcr, 1, 0x1EULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegMsr, 1) & 0xF0ULL, 0xD0ULL);  // DCD|RI|CTS (DTR=0)
  uart.Write(Uart16550::kRegMcr, 1, 0x1FULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegMsr, 1) & 0xF0ULL, 0xF0ULL);  // DCD|RI|DSR|CTS
  uart.Write(Uart16550::kRegMcr, 1, 0x10ULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegMsr, 1) & 0xF0ULL, 0x00ULL);

  // Under `MCR_LOOP`, writing `THR` loops into `RBR` without invoking host `tx_callback_`.
  uart.Write(Uart16550::kRegRbrThrDll, 1, 'L');
  EXPECT_TRUE(host_tx.empty());
  EXPECT_EQ(uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, Uart16550::kLsrDataReady);
  EXPECT_EQ(uart.Read(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('L'));

  // Disabling `MCR_LOOP` restores normal host TX delivery.
  uart.Write(Uart16550::kRegMcr, 1, 0x00ULL);
  uart.Write(Uart16550::kRegRbrThrDll, 1, 'N');
  EXPECT_EQ(host_tx, "N");
}

TEST(DevicesTest, Uart16550PeekDoesNotPopRxFifoOrClearThre) {
  Plic plic;
  Uart16550 uart(plic, Uart16550::kDefaultIrq);

  // Configure PLIC for UART IRQ 10 on S-mode context 1 so we can observe live IRQ state.
  plic.Write(static_cast<uint64_t>(Uart16550::kDefaultIrq) * 4ULL, 4, 1ULL);
  plic.Write(Plic::kEnableBase + 1ULL * Plic::kEnableStride, 4, 1ULL << Uart16550::kDefaultIrq);
  plic.Write(Plic::kContextBase + 1ULL * Plic::kContextStride, 4, 0ULL);

  // 1. Peeking `RBR` must return the head byte without popping `rx_fifo_` or dropping RX IRQ.
  uart.Write(Uart16550::kRegIerDlm, 1, Uart16550::kIerRxEnable);
  uart.PushRxByte('A');
  EXPECT_TRUE(plic.SeipPending(0U));

  EXPECT_EQ(uart.Peek(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Peek(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Peek(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, Uart16550::kLsrDataReady);
  EXPECT_TRUE(plic.SeipPending(0U));

  // A real `Read` still receives `'A'` and drains the RX FIFO.
  EXPECT_EQ(uart.Read(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, 0ULL);
  EXPECT_FALSE(plic.SeipPending(0U));

  // 2. Peeking `IIR` when `THRE` is pending must report `0x02` without clearing `thre_ip_`.
  uart.Write(Uart16550::kRegIerDlm, 1, Uart16550::kIerTxEnable);
  EXPECT_TRUE(plic.SeipPending(0U));

  EXPECT_EQ(uart.Peek(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x02ULL);
  EXPECT_EQ(uart.Peek(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x02ULL);
  EXPECT_TRUE(plic.SeipPending(0U));

  // A real `Read` of `IIR` clears `thre_ip_` and deasserts the PLIC IRQ line.
  EXPECT_EQ(uart.Read(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x02ULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x01ULL);
  EXPECT_FALSE(plic.SeipPending(0U));
}

TEST(DevicesTest, GoldfishRtcAtomicLatchOffsetAlarmAndReset) {
  Plic plic;
  const uint32_t kRtcIrq = prism::GoldfishRtc::kDefaultIrq;
  plic.Write(static_cast<uint64_t>(kRtcIrq) * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << kRtcIrq);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  uint64_t mock_now_ns = 0x0000'0005'FFFF'FFF0ULL;
  prism::GoldfishRtc rtc(plic, kRtcIrq, [&]() { return mock_now_ns; });

  // 1. Atomic 64-bit `TIME_LOW` / `TIME_HIGH` latch survives a carry between reads.
  const uint64_t lo = rtc.Read(prism::GoldfishRtc::kRegTimeLow, 4);
  mock_now_ns = 0x0000'0006'0000'0010ULL;  // Crosses 32-bit boundary before TIME_HIGH read!
  const uint64_t hi = rtc.Read(prism::GoldfishRtc::kRegTimeHigh, 4);
  EXPECT_EQ((hi << 32) | lo, 0x0000'0005'FFFF'FFF0ULL);

  // `Peek(TIME_LOW)` must NOT mutate `time_high_latch_`.
  EXPECT_EQ(rtc.Peek(prism::GoldfishRtc::kRegTimeLow, 4), 0x0000'0010ULL);
  EXPECT_EQ(rtc.Peek(prism::GoldfishRtc::kRegTimeHigh, 4), 0x0000'0005ULL);

  // 2. Writing `TIME_HIGH` / `TIME_LOW` updates guest time offset cleanly.
  rtc.Write(prism::GoldfishRtc::kRegTimeHigh, 4, 0x0000'0010ULL);
  rtc.Write(prism::GoldfishRtc::kRegTimeLow, 4, 0x0000'1000ULL);
  EXPECT_EQ(rtc.CurrentTimeNs(), 0x0000'0010'0000'1000ULL);

  // 3. Scheduled future alarm fires via host scheduler callback and raises PLIC IRQ 11.
  uint64_t scheduled_delay_ms = 0ULL;
  uint64_t next_tid = 1ULL;
  uint64_t canceled_tid = 0ULL;
  std::function<void()> pending_fire;
  rtc.SetAlarmScheduler(
      [&](uint64_t delay_ms, std::function<void()> cb) {
        scheduled_delay_ms = delay_ms;
        pending_fire = std::move(cb);
        return next_tid++;
      },
      [&](uint64_t tid) { canceled_tid = tid; });

  rtc.Write(prism::GoldfishRtc::kRegIrqEnabled, 4, 1ULL);
  const uint64_t alarm_ts = rtc.CurrentTimeNs() + 25'000'000ULL;      // +25 ms
  rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, alarm_ts >> 32);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);  // Not armed until ALARM_LOW.
  rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, alarm_ts & 0xFFFF'FFFFULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);
  EXPECT_EQ(scheduled_delay_ms, 25ULL);
  EXPECT_FALSE(plic.SeipPending());
  ASSERT_TRUE(static_cast<bool>(pending_fire));

  pending_fire();
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);
  EXPECT_TRUE(plic.SeipPending());

  rtc.Write(prism::GoldfishRtc::kRegClearInterrupt, 4, 1ULL);
  EXPECT_FALSE(plic.SeipPending());

  // 4. Arming an already-expired alarm fires immediately, and `CLEAR_ALARM` / `Reset`
  //    cancel pending timers cleanly.
  const uint64_t past_ts = rtc.CurrentTimeNs() - 1000ULL;
  rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, past_ts >> 32);
  rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, past_ts & 0xFFFF'FFFFULL);
  EXPECT_TRUE(plic.SeipPending());

  const uint64_t future_ts = rtc.CurrentTimeNs() + 50'000'000ULL;
  rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, future_ts >> 32);
  rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, future_ts & 0xFFFF'FFFFULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);

  prism::Device& rtc_dev = rtc;
  rtc_dev.Reset();
  EXPECT_EQ(canceled_tid, 2ULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegIrqEnabled, 4), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
  EXPECT_EQ(rtc.CurrentTimeNs(), mock_now_ns);
}

TEST(DevicesTest, GoldfishRtcHandlesUint64MaxAlarmWithoutWrapAndCancelsStaleTimerOnDetach) {
  static_assert(prism::GoldfishRtc::kMaxTimerDelayMs == 24ULL * 60ULL * 60ULL * 1000ULL);
  constexpr uint64_t kMaxTimerDelayMs = prism::GoldfishRtc::kMaxTimerDelayMs;

  // 1. `TIME = 0`, `ALARM = UINT64_MAX` must clamp to `kMaxTimerDelayMs` without
  //    overflow wrapping to 1 ms, and invoking a clamped callback before
  //    `UINT64_MAX` must re-arm rather than raising a premature IRQ.
  {
    Plic plic;
    const uint32_t kRtcIrq = prism::GoldfishRtc::kDefaultIrq;
    plic.Write(static_cast<uint64_t>(kRtcIrq) * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << kRtcIrq);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    uint64_t mock_now_ns = 0ULL;
    prism::GoldfishRtc rtc(plic, kRtcIrq, [&]() { return mock_now_ns; });

    std::vector<uint64_t> scheduled_delays;
    uint64_t next_tid = 1ULL;
    std::function<void()> pending_fire;
    rtc.SetAlarmScheduler(
        [&](uint64_t delay_ms, std::function<void()> cb) {
          scheduled_delays.push_back(delay_ms);
          pending_fire = std::move(cb);
          return next_tid++;
        },
        [](uint64_t /*tid*/) {});

    rtc.Write(prism::GoldfishRtc::kRegIrqEnabled, 4, 1ULL);
    rtc.Write(prism::GoldfishRtc::kRegTimeHigh, 4, 0ULL);
    rtc.Write(prism::GoldfishRtc::kRegTimeLow, 4, 0ULL);
    rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, 0xFFFF'FFFFULL);
    rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, 0xFFFF'FFFFULL);

    ASSERT_EQ(scheduled_delays.size(), 1U);
    EXPECT_EQ(scheduled_delays[0], kMaxTimerDelayMs);
    EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);
    EXPECT_FALSE(plic.SeipPending());
    ASSERT_TRUE(static_cast<bool>(pending_fire));

    // Clamped fire before `UINT64_MAX`: must re-arm instead of firing IRQ early.
    mock_now_ns = kMaxTimerDelayMs * 1'000'000ULL;
    auto first_fire = std::move(pending_fire);
    first_fire();
    EXPECT_FALSE(plic.SeipPending());
    EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);
    ASSERT_EQ(scheduled_delays.size(), 2U);
    EXPECT_EQ(scheduled_delays[1], kMaxTimerDelayMs);

    // Advance within 5 ms of `UINT64_MAX`, fire clamped callback -> re-arms with
    // exact remaining 5 ms (non-clamped), whose callback raises the IRQ.
    mock_now_ns = std::numeric_limits<uint64_t>::max() - 5'000'000ULL;
    auto second_fire = std::move(pending_fire);
    second_fire();
    EXPECT_FALSE(plic.SeipPending());
    ASSERT_EQ(scheduled_delays.size(), 3U);
    EXPECT_EQ(scheduled_delays[2], 5ULL);

    auto final_fire = std::move(pending_fire);
    final_fire();
    EXPECT_TRUE(plic.SeipPending());
    EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);
  }

  // 2. Concurrent `SetAlarmScheduler({}, {})` while a `schedule_cb` call is
  //    blocked in-flight must wait for `schedule_cb` and cancel the stale
  //    newly-returned timer ID via the paired `cancel_cb` (zero leaked timers).
  {
    Plic plic;
    uint64_t mock_now_ns = 0ULL;
    prism::GoldfishRtc rtc(plic, prism::GoldfishRtc::kDefaultIrq, [&]() { return mock_now_ns; });

    std::promise<void> schedule_entered;
    std::promise<void> allow_schedule_return;
    auto schedule_entered_fut = schedule_entered.get_future();
    auto allow_return_fut = allow_schedule_return.get_future();

    std::mutex cancel_mu;
    std::vector<uint64_t> canceled_ids;

    rtc.SetAlarmScheduler(
        [&](uint64_t /*delay_ms*/, std::function<void()> /*cb*/) -> uint64_t {
          schedule_entered.set_value();
          allow_return_fut.wait();
          return 42ULL;
        },
        [&](uint64_t tid) {
          std::lock_guard<std::mutex> lock(cancel_mu);
          canceled_ids.push_back(tid);
        });

    std::thread arm_thread([&]() {
      rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, 0ULL);
      rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, 50'000'000ULL);
    });

    ASSERT_EQ(schedule_entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    std::atomic<bool> detach_finished{false};
    std::thread detach_thread([&]() {
      rtc.SetAlarmScheduler({}, {});
      detach_finished.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(detach_finished.load(std::memory_order_acquire));

    allow_schedule_return.set_value();
    arm_thread.join();
    detach_thread.join();

    EXPECT_TRUE(detach_finished.load(std::memory_order_acquire));
    std::lock_guard<std::mutex> lock(cancel_mu);
    EXPECT_EQ(canceled_ids, (std::vector<uint64_t>{42ULL}));
  }
}

TEST(HwPrimitivesTest, RtcAlarmTimerScheduleCancelGenerationAndDrainBarrier) {
  static_assert(prism::RtcAlarmTimer::kMaxTimerDelayMs == 24ULL * 60ULL * 60ULL * 1000ULL);

  // 1. Clamping to kMaxTimerDelayMs and stale-generation rejection.
  {
    std::mutex mu;
    prism::RtcAlarmTimer timer;
    std::vector<uint64_t> delays;
    std::vector<uint64_t> canceled_ids;
    std::vector<std::function<void()>> fired_cbs;
    uint64_t next_id = 1ULL;

    timer.SetScheduler(
        mu,
        [&](uint64_t delay_ms, std::function<void()> on_fire) -> uint64_t {
          delays.push_back(delay_ms);
          fired_cbs.push_back(std::move(on_fire));
          return next_id++;
        },
        [&](uint64_t tid) { canceled_ids.push_back(tid); });

    int live_fires = 0;
    bool last_clamped = false;
    auto on_fire = [&](uint64_t gen, bool clamped) {
      std::lock_guard<std::mutex> lock(mu);
      if (!timer.ConsumeFireLocked(gen)) {
        return;
      }
      ++live_fires;
      last_clamped = clamped;
    };

    // Oversized delay clamps to kMaxTimerDelayMs and reports clamped=true.
    prism::RtcAlarmTimer::PendingAction a1;
    {
      std::lock_guard<std::mutex> lock(mu);
      a1 = timer.ArmAfterMsLocked(prism::RtcAlarmTimer::kMaxTimerDelayMs + 5'000ULL, on_fire);
    }
    timer.ExecuteAction(mu, std::move(a1));
    ASSERT_EQ(delays.size(), 1U);
    EXPECT_EQ(delays[0], prism::RtcAlarmTimer::kMaxTimerDelayMs);

    // Superseding with a second arm cancels timer #1 and invalidates its callback.
    prism::RtcAlarmTimer::PendingAction a2;
    {
      std::lock_guard<std::mutex> lock(mu);
      a2 = timer.ArmAfterMsLocked(25ULL, on_fire);
    }
    timer.ExecuteAction(mu, std::move(a2));
    ASSERT_EQ(delays.size(), 2U);
    EXPECT_EQ(delays[1], 25ULL);
    EXPECT_EQ(canceled_ids, (std::vector<uint64_t>{1ULL}));

    // Invoking superseded timer #1 callback must be rejected.
    fired_cbs[0]();
    EXPECT_EQ(live_fires, 0);

    // Invoking active timer #2 callback succeeds with clamped=false.
    fired_cbs[1]();
    EXPECT_EQ(live_fires, 1);
    EXPECT_FALSE(last_clamped);
    // Double-firing the consumed callback is ignored.
    fired_cbs[1]();
    EXPECT_EQ(live_fires, 1);

    timer.SetScheduler(mu, {}, {});
  }

  // 2. Concurrent SetScheduler({}, {}) waits for an in-flight out-of-lock
  //    schedule_cb and cancels the newly returned timer ID without leaking.
  {
    std::mutex mu;
    prism::RtcAlarmTimer timer;
    std::promise<void> entered;
    std::promise<void> release;
    auto entered_fut = entered.get_future();
    auto release_fut = release.get_future();

    std::mutex cancel_mu;
    std::vector<uint64_t> canceled_ids;

    timer.SetScheduler(
        mu,
        [&](uint64_t /*delay_ms*/, std::function<void()> /*on_fire*/) -> uint64_t {
          entered.set_value();
          release_fut.wait();
          return 99ULL;
        },
        [&](uint64_t tid) {
          std::lock_guard<std::mutex> lock(cancel_mu);
          canceled_ids.push_back(tid);
        });

    std::thread arm_thread([&]() {
      prism::RtcAlarmTimer::PendingAction act;
      {
        std::lock_guard<std::mutex> lock(mu);
        act = timer.ArmAfterMsLocked(50ULL, [](uint64_t, bool) {});
      }
      timer.ExecuteAction(mu, std::move(act));
    });

    ASSERT_EQ(entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    std::atomic<bool> detach_done{false};
    std::thread detach_thread([&]() {
      timer.SetScheduler(mu, {}, {});
      detach_done.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(detach_done.load(std::memory_order_acquire));

    release.set_value();
    arm_thread.join();
    detach_thread.join();

    EXPECT_TRUE(detach_done.load(std::memory_order_acquire));
    std::lock_guard<std::mutex> lock(cancel_mu);
    EXPECT_EQ(canceled_ids, (std::vector<uint64_t>{99ULL}));
  }

  // 3. Overlapping SetScheduler: a timer committed by a concurrent SetScheduler
  //    while a detaching SetScheduler({}, {}) is parked in the drain wait must
  //    be both cancelled and invalidated (`++generation_`) so its callback
  //    cannot pass ConsumeFireLocked(gen) after detach returns.
  {
    bool saw_defensive_capture = false;
    int live_fires = 0;

    for (int attempt = 0; attempt < 200 && !saw_defensive_capture; ++attempt) {
      std::mutex mu;
      prism::RtcAlarmTimer timer;
      std::function<void()> captured_fire_cb;
      std::atomic<bool> canceled_by_detach{false};
      std::atomic<std::thread::id> detach_tid{};
      std::promise<void> reattach_started;
      auto reattach_started_fut = reattach_started.get_future();

      {
        std::lock_guard<std::mutex> lock(mu);
        timer.BeginActionLocked();
      }

      std::thread detach_thread([&]() {
        detach_tid.store(std::this_thread::get_id(), std::memory_order_release);
        timer.SetScheduler(mu, {}, {});
      });

      // Let detach_thread park in timer_op_cv_.wait(...) while pending_timer_ops_ == 1.
      prism::test::SleepMs(5);

      std::thread reattach_thread;
      {
        std::lock_guard<std::mutex> lock(mu);
        reattach_thread = std::thread([&]() {
          reattach_started.set_value();
          timer.SetScheduler(
              mu,
              [&](uint64_t /*delay_ms*/, std::function<void()> on_fire) -> uint64_t {
                captured_fire_cb = std::move(on_fire);
                return 77ULL;
              },
              [&](uint64_t tid) {
                if (tid == 77ULL &&
                    std::this_thread::get_id() == detach_tid.load(std::memory_order_acquire)) {
                  canceled_by_detach.store(true, std::memory_order_release);
                }
              },
              [&]() {
                return timer.ArmAfterMsLocked(
                    50ULL,
                    [&](uint64_t gen, bool /*clamped*/) {
                      std::lock_guard<std::mutex> fire_lock(mu);
                      if (timer.ConsumeFireLocked(gen)) {
                        ++live_fires;
                      }
                    },
                    /*track_op=*/false);
              });
        });

        ASSERT_EQ(reattach_started_fut.wait_for(std::chrono::seconds(5)),
                  std::future_status::ready);
        // Let reattach_thread queue on mu before releasing the drain barrier so
        // it tends to acquire mu ahead of detach_thread waking from the CV.
        prism::test::SleepMs(5);
        timer.FinishActionLocked();
      }

      reattach_thread.join();
      detach_thread.join();

      if (canceled_by_detach.load(std::memory_order_acquire)) {
        saw_defensive_capture = true;
        ASSERT_TRUE(static_cast<bool>(captured_fire_cb));
        captured_fire_cb();
        EXPECT_EQ(live_fires, 0);
      } else {
        timer.SetScheduler(mu, {}, {});
      }
    }

    EXPECT_TRUE(saw_defensive_capture);
  }
}

TEST(HwPrimitivesTest, SerialFifoCoreBoundedRxAndTxCopy) {
  prism::SerialFifoCore fifo(3U);
  EXPECT_TRUE(fifo.RxEmpty());
  EXPECT_FALSE(fifo.RxFull());
  EXPECT_EQ(fifo.RxSize(), 0U);
  EXPECT_EQ(fifo.Capacity(), 3U);

  uint8_t byte = 0U;
  EXPECT_FALSE(fifo.PeekRx(byte));
  EXPECT_FALSE(fifo.PopRx(byte));

  EXPECT_TRUE(fifo.PushRx('A'));
  EXPECT_TRUE(fifo.PushRx('B'));
  EXPECT_TRUE(fifo.PushRx('C'));
  EXPECT_TRUE(fifo.RxFull());
  EXPECT_FALSE(fifo.PushRx('D'));  // Dropped when full.
  EXPECT_EQ(fifo.RxSize(), 3U);

  // PeekRx is non-destructive; PopRx drains in FIFO order.
  EXPECT_TRUE(fifo.PeekRx(byte));
  EXPECT_EQ(byte, 'A');
  EXPECT_EQ(fifo.RxSize(), 3U);

  EXPECT_TRUE(fifo.PopRx(byte));
  EXPECT_EQ(byte, 'A');
  EXPECT_FALSE(fifo.RxFull());
  EXPECT_TRUE(fifo.PopRx(byte));
  EXPECT_EQ(byte, 'B');

  fifo.ClearRx();
  EXPECT_TRUE(fifo.RxEmpty());
  EXPECT_EQ(fifo.RxSize(), 0U);
  EXPECT_FALSE(fifo.PopRx(byte));

  std::string out;
  EXPECT_FALSE(static_cast<bool>(fifo.CopyTxCallback()));
  fifo.SetTxCallback([&](uint8_t b) { out.push_back(static_cast<char>(b)); });
  auto copied_cb = fifo.CopyTxCallback();
  ASSERT_TRUE(static_cast<bool>(copied_cb));
  fifo.SetTxCallback({});
  copied_cb('X');
  copied_cb('Y');
  EXPECT_EQ(out, "XY");
}

}  // namespace
