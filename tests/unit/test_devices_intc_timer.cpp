// =============================================================================
// tests/unit/test_devices_intc_timer.cpp — CLINT, PLIC, SiFive Test & Timer Tests
// =============================================================================

#include "unit/devices_test_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <thread>

#include "common/wait_helpers.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/intc/clint.hpp"
#include "hw/intc/plic.hpp"
#include "hw/misc/goldfish_rtc.hpp"
#include "hw/misc/system_counter.hpp"
#include "hw/misc/uart16550.hpp"
#include "hw/sifive/sifive_test.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace {

using namespace prism::test_devices;
using prism::Uart16550;

TEST(DevicesTest, ClintTimerAndSoftwareInterrupts) {
  Clint clint;

  // On reset, `mtime == 0` and `mtimecmp == UINT64_MAX` so MTIP does not fire.
  EXPECT_EQ(clint.Mtime(), 0ULL);
  EXPECT_FALSE(clint.MtipPending());
  EXPECT_FALSE(clint.MsipPending());

  // `msip[0]` only uses bit 0.
  clint.Write(0x0000ULL, 4, 1ULL);
  EXPECT_TRUE(clint.MsipPending());
  EXPECT_EQ(clint.Read(0x0000ULL, 4), 1ULL);

  clint.Write(0x0000ULL, 4, 0xFFFF'FFFEULL);
  EXPECT_FALSE(clint.MsipPending());
  EXPECT_EQ(clint.Read(0x0000ULL, 4), 0ULL);

  clint.Write(0x0000ULL, 4, 0x3ULL);
  EXPECT_TRUE(clint.MsipPending());
  EXPECT_EQ(clint.Read(0x0000ULL, 4), 1ULL);
  clint.Write(0x0000ULL, 4, 0ULL);
  EXPECT_FALSE(clint.MsipPending());

  // 64-bit `mtimecmp[0]` and `advance_ticks`.
  clint.Write(0x4000ULL, 8, 100ULL);
  EXPECT_EQ(clint.Read(0x4000ULL, 8), 100ULL);

  clint.AdvanceTicks(99ULL);
  EXPECT_EQ(clint.Mtime(), 99ULL);
  EXPECT_FALSE(clint.MtipPending());

  clint.AdvanceTicks(1ULL);
  EXPECT_EQ(clint.Mtime(), 100ULL);
  EXPECT_TRUE(clint.MtipPending());

  // Writing a higher `mtimecmp` clears `mtip_pending()`.
  clint.Write(0x4000ULL, 8, 200ULL);
  EXPECT_FALSE(clint.MtipPending());

  // Split 32-bit lo/hi accesses for both `mtimecmp` and `mtime`.
  clint.Write(0x4004ULL, 4, 0x0000'0001ULL);
  clint.Write(0x4000ULL, 4, 0x0000'0010ULL);
  EXPECT_EQ(clint.Read(0x4000ULL, 8), 0x0000'0001'0000'0010ULL);
  EXPECT_EQ(clint.Read(0x4000ULL, 4), 0x0000'0010ULL);
  EXPECT_EQ(clint.Read(0x4004ULL, 4), 0x0000'0001ULL);

  clint.Write(0xBFF8ULL, 4, 0x0000'000FULL);
  clint.Write(0xBFFCULL, 4, 0x0000'0001ULL);
  EXPECT_EQ(clint.Mtime(), 0x0000'0001'0000'000FULL);
  EXPECT_EQ(clint.Read(0xBFF8ULL, 4), 0x0000'000FULL);
  EXPECT_EQ(clint.Read(0xBFFCULL, 4), 0x0000'0001ULL);
  EXPECT_FALSE(clint.MtipPending());

  clint.AdvanceTicks(1ULL);
  EXPECT_EQ(clint.Mtime(), 0x0000'0001'0000'0010ULL);
  EXPECT_TRUE(clint.MtipPending());
}

TEST(DevicesTest, PlicPriorityThresholdClaimCompleteAndLevelReassert) {
  Plic plic;

  // IRQ 0 priority is hardwired to 0.
  plic.Write(0x0000ULL, 4, 7ULL);
  EXPECT_EQ(plic.Read(0x0000ULL, 4), 0ULL);

  // Enable IRQ 10 in S-mode context 1 (`xv6` layout) with priority 1, threshold 0.
  plic.Write(10ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 10);
  plic.Write(kPlicSThreshold, 4, 0ULL);
  EXPECT_FALSE(plic.MeipPending());
  EXPECT_FALSE(plic.SeipPending());

  // Raise IRQ 10 -> `seip_pending() == true`.
  plic.SetIrq(10U, true);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_FALSE(plic.MeipPending());
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 1ULL << 10);

  // Reading S-context `CLAIM` returns 10 and clears pending while in-flight.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 0ULL);

  // Writing `10` to `COMPLETE` while line is still asserted re-latches pending.
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 1ULL << 10);

  // Claim, lower line, then complete -> stays de-asserted.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  plic.SetIrq(10U, false);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 0ULL);

  // Priority ordering, lowest-IRQ tie-breaking, and threshold filtering in M-mode context 0.
  plic.Write(1ULL * 4ULL, 4, 3ULL);
  plic.Write(2ULL * 4ULL, 4, 5ULL);
  plic.Write(5ULL * 4ULL, 4, 5ULL);
  plic.Write(kPlicMEnableBase, 4, (1ULL << 1) | (1ULL << 2) | (1ULL << 5));
  plic.Write(kPlicMThreshold, 4, 0ULL);

  plic.SetIrq(1U, true);
  plic.SetIrq(2U, true);
  plic.SetIrq(5U, true);
  EXPECT_TRUE(plic.MeipPending());

  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 2ULL);  // Priority 5, lowest ID between 2 and 5.
  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 5ULL);  // Priority 5.

  // Threshold == 3 blocks priority 3 (IRQ 1).
  plic.Write(kPlicMThreshold, 4, 3ULL);
  EXPECT_FALSE(plic.MeipPending());
  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 0ULL);

  plic.Write(kPlicMThreshold, 4, 2ULL);
  EXPECT_TRUE(plic.MeipPending());
  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 1ULL);
  EXPECT_FALSE(plic.MeipPending());

  plic.SetIrq(1U, false);
  plic.SetIrq(2U, false);
  plic.SetIrq(5U, false);
  plic.Write(kPlicMClaim, 4, 2ULL);
  plic.Write(kPlicMClaim, 4, 5ULL);
  plic.Write(kPlicMClaim, 4, 1ULL);
  EXPECT_FALSE(plic.MeipPending());
}

TEST(DevicesTest, SifiveTestPoweroffPassFailResetAndRead) {
  std::vector<int> exit_codes;
  prism::SifiveTest finisher([&](int code) { exit_codes.push_back(code); });

  // Reads always return 0 (QEMU `sifive_test` behavior).
  EXPECT_EQ(finisher.Read(0, 4), 0ULL);
  EXPECT_EQ(finisher.Read(8, 4), 0ULL);

  // Non-zero offset writes are ignored.
  finisher.Write(4, 4, prism::SifiveTest::kFinisherPass);
  EXPECT_TRUE(exit_codes.empty());

  // PASS (`0x5555`) -> exit code 0.
  finisher.Write(0, 4, prism::SifiveTest::kFinisherPass);
  ASSERT_EQ(exit_codes.size(), 1U);
  EXPECT_EQ(exit_codes[0], 0);

  // FAIL (`(7 << 16) | 0x3333`) -> exit code 7.
  finisher.Write(0, 4, (7ULL << 16) | prism::SifiveTest::kFinisherFail);
  ASSERT_EQ(exit_codes.size(), 2U);
  EXPECT_EQ(exit_codes[1], 7);

  // FAIL with upper 16 bits zero (`0x3333`) -> non-zero exit code 1.
  finisher.Write(0, 4, prism::SifiveTest::kFinisherFail);
  ASSERT_EQ(exit_codes.size(), 3U);
  EXPECT_EQ(exit_codes[2], 1);

  // RESET (`0x7777`) -> exit code 0.
  finisher.Write(0, 4, prism::SifiveTest::kFinisherReset);
  ASSERT_EQ(exit_codes.size(), 4U);
  EXPECT_EQ(exit_codes[3], 0);
}

TEST(DevicesTest, MultiHartClintMsipMtimecmpAdvanceToAndIpiWake) {
  std::vector<uint32_t> woken_harts;
  Clint clint(/*num_harts=*/4U, [&](uint32_t hart_id) { woken_harts.push_back(hart_id); });

  // Each hart starts with `msip == 0` and `mtimecmp == UINT64_MAX`.
  for (uint32_t h = 0U; h < 4U; ++h) {
    EXPECT_FALSE(clint.MsipPending(h));
    EXPECT_FALSE(clint.MtipPending(h));
  }

  // Write `msip[2] = 1` at `kMsipOffset + 2 * 4` -> wakes hart 2 only.
  clint.Write(Clint::kMsipOffset + 8ULL, 4, 1ULL);
  EXPECT_FALSE(clint.MsipPending(0U));
  EXPECT_FALSE(clint.MsipPending(1U));
  EXPECT_TRUE(clint.MsipPending(2U));
  EXPECT_FALSE(clint.MsipPending(3U));
  ASSERT_EQ(woken_harts.size(), 1U);
  EXPECT_EQ(woken_harts[0], 2U);

  // Clearing `msip[2] = 0` must not fire a spurious IPI wake.
  clint.Write(Clint::kMsipOffset + 8ULL, 4, 0ULL);
  EXPECT_FALSE(clint.MsipPending(2U));
  EXPECT_EQ(woken_harts.size(), 1U);

  // Independent `mtimecmp[h]` registers at `0x4000 + 8 * h` and monotonic `AdvanceTo`.
  clint.Write(Clint::kMtimecmpOffset + 0ULL, 8, 100ULL);
  clint.Write(Clint::kMtimecmpOffset + 8ULL, 8, 50ULL);
  clint.Write(Clint::kMtimecmpOffset + 24ULL, 8, 200ULL);

  clint.AdvanceTo(60ULL);
  EXPECT_EQ(clint.Mtime(), 60ULL);
  EXPECT_FALSE(clint.MtipPending(0U));
  EXPECT_TRUE(clint.MtipPending(1U));
  EXPECT_FALSE(clint.MtipPending(3U));

  // `AdvanceTo` with a smaller timestamp must NEVER move `mtime` backwards.
  clint.AdvanceTo(10ULL);
  EXPECT_EQ(clint.Mtime(), 60ULL);

  clint.AdvanceTo(100ULL);
  EXPECT_TRUE(clint.MtipPending(0U));
  EXPECT_TRUE(clint.MtipPending(1U));
  EXPECT_FALSE(clint.MtipPending(3U));
}

TEST(DevicesTest, MultiHartPlicContextsClaimCompleteAndWakeCallback) {
  uint32_t wake_count = 0U;
  Plic plic(/*num_harts=*/4U, [&]() { ++wake_count; });

  // Configure IRQ 10 priority = 1; enable ONLY on Hart 2 S-mode context (`2*2 + 1 = 5`).
  constexpr uint32_t kHart2SCtx = 5U;
  plic.Write(10ULL * 4ULL, 4, 1ULL);
  plic.Write(Plic::kEnableBase + kHart2SCtx * Plic::kEnableStride, 4, 1ULL << 10);
  plic.Write(Plic::kContextBase + kHart2SCtx * Plic::kContextStride, 4, 0ULL);

  plic.SetIrq(10U, true);
  EXPECT_FALSE(plic.SeipPending(0U));
  EXPECT_FALSE(plic.SeipPending(1U));
  EXPECT_TRUE(plic.SeipPending(2U));
  EXPECT_FALSE(plic.MeipPending(2U));
  EXPECT_FALSE(plic.SeipPending(3U));
  EXPECT_GE(wake_count, 1U);

  // Hart 0 claiming returns 0; Hart 2 S-mode claiming returns IRQ 10.
  EXPECT_EQ(plic.Read(Plic::kContextBase + 1ULL * Plic::kContextStride + 4ULL, 4), 0ULL);
  EXPECT_EQ(plic.Read(Plic::kContextBase + kHart2SCtx * Plic::kContextStride + 4ULL, 4), 10ULL);
  EXPECT_FALSE(plic.SeipPending(2U));

  // Complete on Hart 2 S-mode while line is lowered clears cleanly.
  plic.SetIrq(10U, false);
  plic.Write(Plic::kContextBase + kHart2SCtx * Plic::kContextStride + 4ULL, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending(2U));
}

TEST(DevicesTest, ClintWallClockModeTracksMonotonicTimebaseAndIgnoresManualAdvance) {
  Clint clint(/*num_harts=*/2U);
  clint.EnableWallClock(10'000'000ULL);
  EXPECT_TRUE(clint.WallClockEnabled());
  EXPECT_EQ(clint.WallClockHz(), 10'000'000ULL);

  const uint64_t t0 = clint.Mtime();
  // Manual `AdvanceTicks` and `AdvanceTo` must be no-ops in wall-clock mode.
  clint.AdvanceTicks(1'000'000'000ULL);
  clint.AdvanceTo(t0 + 500'000'000ULL);
  const uint64_t t1 = clint.Mtime();
  EXPECT_LT(t1 - t0, 50'000'000ULL);

  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  const uint64_t t2 = clint.Mtime();
  EXPECT_GT(t2, t1);
  // MMIO read of `mtime` (`+0xBFF8`) must match live wall-clock ticks.
  EXPECT_GE(clint.Read(Clint::kMtimeOffset, 8), t2);
}

TEST(DevicesTest, ClintConcurrentResetAndWallClockMtimeIsRaceFree) {
  Clint clint(/*num_harts=*/2U);
  clint.EnableWallClock(10'000'000ULL);

  std::promise<void> reader_started;
  auto reader_started_fut = reader_started.get_future();
  std::atomic<bool> stop_reader{false};

  std::thread reader([&]() {
    bool signaled = false;
    while (!stop_reader.load(std::memory_order_acquire)) {
      const uint64_t now = clint.Mtime();
      EXPECT_LT(now, 100'000'000'000ULL);
      EXPECT_FALSE(clint.MtipPending(0U));
      if (!signaled) {
        reader_started.set_value();
        signaled = true;
      }
    }
  });

  ASSERT_EQ(reader_started_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  for (int i = 0; i < 2000; ++i) {
    clint.Reset();
  }
  stop_reader.store(true, std::memory_order_release);
  reader.join();

  EXPECT_TRUE(clint.WallClockEnabled());
  EXPECT_EQ(clint.WallClockHz(), 10'000'000ULL);
  EXPECT_LT(clint.Mtime(), 100'000'000'000ULL);
}

TEST(DevicesTest, PlicPeekClaimDoesNotMutatePendingOrClaimed) {
  Plic plic(/*num_harts=*/1U);
  constexpr uint32_t kIrq = 10U;
  constexpr uint64_t kClaimOffset = Plic::kContextBase + 1ULL * Plic::kContextStride + 4ULL;

  plic.Write(static_cast<uint64_t>(kIrq) * 4ULL, 4, 2ULL);
  plic.Write(Plic::kEnableBase + 1ULL * Plic::kEnableStride, 4, 1ULL << kIrq);
  plic.Write(Plic::kContextBase + 1ULL * Plic::kContextStride, 4, 0ULL);
  plic.SetIrq(kIrq, true);
  EXPECT_TRUE(plic.SeipPending(0U));

  // Repeated `Peek` calls on the claim register must return `kIrq` without claiming it.
  EXPECT_EQ(plic.Peek(kClaimOffset, 4), static_cast<uint64_t>(kIrq));
  EXPECT_EQ(plic.Peek(kClaimOffset, 4), static_cast<uint64_t>(kIrq));
  EXPECT_TRUE(plic.SeipPending(0U));

  // A subsequent real `Read` still claims `kIrq` and lowers `SEIP`.
  EXPECT_EQ(plic.Read(kClaimOffset, 4), static_cast<uint64_t>(kIrq));
  EXPECT_FALSE(plic.SeipPending(0U));
}

TEST(DevicesTest, PlicMatchesVirtMapGeometryAndEnforcesNumSources) {
  // Default PLIC geometry must match the unified QEMU `virt` platform map.
  Plic default_plic(/*num_harts=*/1U);
  EXPECT_EQ(Plic::kBaseAddr, prism::virt_map::kPlicBase);
  EXPECT_EQ(Plic::kSize, prism::virt_map::kPlicSize);
  EXPECT_EQ(default_plic.NumSources(), prism::virt_map::kPlicNumSources);

  // Source at `num_sources` (`95`) is valid; source `96` (`> num_sources`) is ignored.
  default_plic.Write(95ULL * 4ULL, 4, 3ULL);
  default_plic.Write(96ULL * 4ULL, 4, 7ULL);
  EXPECT_EQ(default_plic.Read(95ULL * 4ULL, 4), 3ULL);
  EXPECT_EQ(default_plic.Read(96ULL * 4ULL, 4), 0ULL);

  // Enable word 2 (`IRQs 64..95`) accepts bit 31 (`IRQ 95`), while word 3 (`96..127`) is 0.
  default_plic.Write(kPlicMEnableBase + 2ULL * 4ULL, 4, 1ULL << 31);
  default_plic.Write(kPlicMEnableBase + 3ULL * 4ULL, 4, 0xFFFF'FFFFULL);
  EXPECT_EQ(default_plic.Read(kPlicMEnableBase + 2ULL * 4ULL, 4), 1ULL << 31);
  EXPECT_EQ(default_plic.Read(kPlicMEnableBase + 3ULL * 4ULL, 4), 0ULL);

  default_plic.SetIrq(96U, true);
  EXPECT_FALSE(default_plic.MeipPending());
  default_plic.SetIrq(95U, true);
  EXPECT_TRUE(default_plic.MeipPending());
  EXPECT_EQ(default_plic.Read(kPlicMClaim, 4), 95ULL);

  // Custom non-32-aligned `num_sources` (`34`) masks off bits above IRQ 34 in word 1.
  Plic small_plic(/*num_harts=*/1U, {}, /*num_sources=*/34U);
  EXPECT_EQ(small_plic.NumSources(), 34U);
  small_plic.Write(kPlicMEnableBase + 4ULL, 4, 0xFFFF'FFFFULL);
  EXPECT_EQ(small_plic.Read(kPlicMEnableBase + 4ULL, 4), 0x7ULL);  // Bits 0..2 = IRQs 32..34.
}

TEST(DevicesTest, PlatformPeripheralsResetClearsGuestStateAndIrqs) {
  // 1. CLINT reset clears MSIP/mtime and restores mtimecmp to UINT64_MAX while
  //    preserving wall-clock mode configuration.
  Clint clint(/*num_harts=*/2U);
  clint.Write(Clint::kMsipOffset, 4, 1ULL);
  clint.Write(Clint::kMsipOffset + 4ULL, 4, 1ULL);
  clint.Write(Clint::kMtimecmpOffset, 8, 50ULL);
  clint.AdvanceTicks(100ULL);
  EXPECT_TRUE(clint.MsipPending(0U));
  EXPECT_TRUE(clint.MsipPending(1U));
  EXPECT_TRUE(clint.MtipPending(0U));

  prism::Device& clint_dev = clint;
  clint_dev.Reset();
  EXPECT_FALSE(clint.MsipPending(0U));
  EXPECT_FALSE(clint.MsipPending(1U));
  EXPECT_FALSE(clint.MtipPending(0U));
  EXPECT_EQ(clint.Mtime(), 0ULL);
  EXPECT_EQ(clint.Mtimecmp(0U), std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(clint.Mtimecmp(1U), std::numeric_limits<uint64_t>::max());

  clint.EnableWallClock(10'000'000ULL);
  clint.Write(Clint::kMtimeOffset, 8, 1'000'000'000ULL);
  EXPECT_GE(clint.Mtime(), 1'000'000'000ULL);
  clint_dev.Reset();
  EXPECT_TRUE(clint.WallClockEnabled());
  EXPECT_LT(clint.Mtime(), 100'000'000ULL);

  // 2. UART reset clears RX FIFO, registers, and deasserts its PLIC IRQ while
  //    preserving its registered TX callback.
  Plic plic(/*num_harts=*/1U);
  Uart16550 uart(plic, Uart16550::kDefaultIrq);
  std::string tx_out;
  uart.SetTxCallback([&](uint8_t b) { tx_out.push_back(static_cast<char>(b)); });

  plic.Write(Uart16550::kDefaultIrq * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << Uart16550::kDefaultIrq);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  uart.Write(Uart16550::kRegIerDlm, 1, Uart16550::kIerRxEnable | Uart16550::kIerTxEnable);
  uart.Write(Uart16550::kRegScr, 1, 0xA5ULL);
  uart.PushRxByte('Z');
  EXPECT_TRUE(plic.SeipPending(0U));

  prism::Device& uart_dev = uart;
  uart_dev.Reset();
  EXPECT_FALSE(plic.SeipPending(0U));
  EXPECT_EQ(uart.Read(Uart16550::kRegScr, 1), 0ULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, 0ULL);

  uart.Write(Uart16550::kRegRbrThrDll, 1, 'K');
  EXPECT_EQ(tx_out, "K");

  // 3. PLIC reset zeroes priorities, enables, pending/claimed state, and thresholds.
  plic.SetIrq(Uart16550::kDefaultIrq, true);
  EXPECT_TRUE(plic.SeipPending(0U));
  prism::Device& plic_dev = plic;
  plic_dev.Reset();
  EXPECT_FALSE(plic.SeipPending(0U));
  EXPECT_EQ(plic.Read(Uart16550::kDefaultIrq * 4ULL, 4), 0ULL);
  EXPECT_EQ(plic.Read(kPlicSEnableBase, 4), 0ULL);

  // 4. SiFive Test reset preserves its poweroff callback wiring.
  int poweroff_code = -1;
  prism::SifiveTest finisher([&](int code) { poweroff_code = code; });
  prism::Device& finisher_dev = finisher;
  finisher_dev.Reset();
  finisher.Write(0ULL, 4, prism::SifiveTest::kFinisherPass);
  EXPECT_EQ(poweroff_code, 0);
}

TEST(DevicesTest, SifiveTestDistinctResetCallbackAndPoweroffFallback) {
  int poweroff_calls = 0;
  int last_exit_code = -1;
  int reset_calls = 0;

  prism::SifiveTest dev_with_reset(
      [&](int code) {
        ++poweroff_calls;
        last_exit_code = code;
      },
      [&]() { ++reset_calls; });

  // Reset (`0x7777`) invokes `on_reset` without firing `on_poweroff`.
  dev_with_reset.Write(0ULL, 4, prism::SifiveTest::kFinisherReset);
  EXPECT_EQ(reset_calls, 1);
  EXPECT_EQ(poweroff_calls, 0);

  // Pass (`0x5555`) and Fail (`(7 << 16) | 0x3333`) still invoke `on_poweroff`.
  dev_with_reset.Write(0ULL, 4, prism::SifiveTest::kFinisherPass);
  EXPECT_EQ(poweroff_calls, 1);
  EXPECT_EQ(last_exit_code, 0);

  dev_with_reset.Write(0ULL, 4, (7ULL << 16) | prism::SifiveTest::kFinisherFail);
  EXPECT_EQ(poweroff_calls, 2);
  EXPECT_EQ(last_exit_code, 7);

  // Without an explicit `on_reset`, `0x7777` falls back to `on_poweroff(0)`.
  int fallback_calls = 0;
  int fallback_code = -1;
  prism::SifiveTest dev_fallback([&](int code) {
    ++fallback_calls;
    fallback_code = code;
  });
  dev_fallback.Write(0ULL, 4, prism::SifiveTest::kFinisherReset);
  EXPECT_EQ(fallback_calls, 1);
  EXPECT_EQ(fallback_code, 0);
}

TEST(HwPrimitivesTest, SystemCounterDeterministicAndWallClockModes) {
  prism::SystemCounter counter(1'000'000ULL);
  EXPECT_FALSE(counter.WallClockEnabled());
  EXPECT_EQ(counter.FreqHz(), 1'000'000ULL);
  EXPECT_EQ(counter.Now(), 0ULL);

  // Deterministic tick progression, monotonic AdvanceTo, SetTicks, and Reset.
  counter.AdvanceTicks(250ULL);
  EXPECT_EQ(counter.Now(), 250ULL);
  counter.AdvanceTo(100ULL);  // Must not jump backwards.
  EXPECT_EQ(counter.Now(), 250ULL);
  counter.AdvanceTo(600ULL);
  EXPECT_EQ(counter.Now(), 600ULL);
  counter.SetTicks(42ULL);
  EXPECT_EQ(counter.Now(), 42ULL);
  counter.Reset();
  EXPECT_EQ(counter.Now(), 0ULL);

  // Wall-clock mode tracks steady_clock monotonically, ignores manual advances,
  // and Reset() rebases cleanly without tearing down wall-clock mode.
  counter.EnableWallClock(1'000'000ULL);
  EXPECT_TRUE(counter.WallClockEnabled());
  EXPECT_EQ(counter.FreqHz(), 1'000'000ULL);

  const uint64_t t0 = counter.Now();
  counter.AdvanceTicks(5'000'000ULL);
  counter.AdvanceTo(t0 + 5'000'000ULL);
  const uint64_t t1 = counter.Now();
  EXPECT_LT(t1 - t0, 500'000ULL);

  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  const uint64_t t2 = counter.Now();
  EXPECT_GT(t2, t1);

  counter.Reset();
  EXPECT_TRUE(counter.WallClockEnabled());
  EXPECT_EQ(counter.FreqHz(), 1'000'000ULL);
  const uint64_t r0 = counter.Now();
  EXPECT_LT(r0, t2);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_GT(counter.Now(), r0);
}

}  // namespace
