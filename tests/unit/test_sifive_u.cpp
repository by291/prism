// =============================================================================
// tests/unit/test_sifive_u.cpp — Unit Tests for SiFive FU540 Peripherals & PLIC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "core/sifive_u_map.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_ccache.hpp"
#include "devices/sifive_gpio.hpp"
#include "devices/sifive_otp.hpp"
#include "devices/sifive_prci.hpp"
#include "devices/sifive_uart.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::AddressSpace;
using prism::Plic;
using prism::PlicContextLayout;
using prism::SifiveCCache;
using prism::SifiveGpio;
using prism::SifiveOtp;
using prism::SifivePrci;
using prism::SifiveUart;

TEST(SifiveUDevicesTest, AsymmetricPlicMapsHart0MOnlyAndU54MSContexts) {
  namespace sm = prism::sifive_u_map;

  Plic plic(/*num_harts=*/3U, {}, sm::kPlicNumSources, sm::kPlicBase, sm::kPlicSize,
            PlicContextLayout::HART0_M_ONLY);

  EXPECT_EQ(plic.NumHarts(), 3U);
  EXPECT_EQ(plic.NumContexts(), 5U);  // ctx 0 (H0 M), 1/2 (H1 M/S), 3/4 (H2 M/S)
  EXPECT_EQ(plic.NumSources(), sm::kPlicNumSources);
  EXPECT_EQ(plic.ContextFor(0U, false), 0U);
  EXPECT_EQ(plic.ContextFor(0U, true), Plic::kNoContext);
  EXPECT_EQ(plic.ContextFor(1U, false), 1U);
  EXPECT_EQ(plic.ContextFor(1U, true), 2U);
  EXPECT_EQ(plic.ContextFor(2U, false), 3U);
  EXPECT_EQ(plic.ContextFor(2U, true), 4U);

  AddressSpace bus(sm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(plic.RegisterMmio(bus).IsOk());

  // Enable IRQ 4 (UART0) on Hart 1 S-mode context (ctx 2) and Hart 0 M-mode (ctx 0).
  plic.Write(Plic::kPriorityBase + sm::kUart0Irq * 4ULL, 4U, 3U);
  plic.Write(Plic::kEnableBase + 2ULL * Plic::kEnableStride, 4U, 1ULL << sm::kUart0Irq);
  plic.Write(Plic::kEnableBase + 0ULL * Plic::kEnableStride, 4U, 1ULL << sm::kUart0Irq);

  plic.SetIrq(sm::kUart0Irq, true);
  EXPECT_TRUE(plic.MeipPending(0U));
  EXPECT_FALSE(plic.SeipPending(0U));  // E51 has no S-mode PLIC context.
  EXPECT_FALSE(plic.MeipPending(1U));
  EXPECT_TRUE(plic.SeipPending(1U));
  EXPECT_FALSE(plic.SeipPending(2U));

  // Claim on ctx 2 (Hart 1 S-mode) claims IRQ 4 and clears pending on both ctx 0 & ctx 2.
  EXPECT_EQ(plic.Read(Plic::kContextBase + 2ULL * Plic::kContextStride + 4ULL, 4U), sm::kUart0Irq);
  EXPECT_FALSE(plic.MeipPending(0U));
  EXPECT_FALSE(plic.SeipPending(1U));

  plic.SetIrq(sm::kUart0Irq, false);
  plic.Write(Plic::kContextBase + 2ULL * Plic::kContextStride + 4ULL, 4U, sm::kUart0Irq);
  EXPECT_FALSE(plic.SeipPending(1U));
}

TEST(SifiveUDevicesTest, SifiveUartTxRxWatermarksPeekAndFifoCap) {
  Plic plic(2U, {}, 53U, Plic::kBaseAddr, Plic::kSize, PlicContextLayout::HART0_M_ONLY);
  plic.Write(Plic::kPriorityBase + 4ULL * 4ULL, 4U, 1U);
  plic.Write(Plic::kEnableBase + 2ULL * Plic::kEnableStride, 4U, 1ULL << 4U);

  SifiveUart uart(plic, 4U);
  std::string tx_log;
  uart.SetTxCallback([&](uint8_t b) { tx_log.push_back(static_cast<char>(b)); });

  // Empty RX returns `EMPTY` bit 31.
  EXPECT_EQ(uart.Read(SifiveUart::kRegRxData, 4U), SifiveUart::kRxDataEmpty);

  // TX delivers synchronously even before `txctrl.TXEN`, keeping TX FIFO non-full.
  uart.Write(SifiveUart::kRegTxData, 4U, 'H');
  uart.Write(SifiveUart::kRegTxData, 4U, 'i');
  EXPECT_EQ(tx_log, "Hi");
  EXPECT_EQ(uart.Read(SifiveUart::kRegTxData, 4U), 0ULL);

  // TX watermark: `txcnt = 1` + `ie.TXWM = 1` raises IRQ because TX FIFO is empty (`0 < 1`).
  uart.Write(SifiveUart::kRegTxCtrl, 4U, (1ULL << 16U) | 1ULL);
  uart.Write(SifiveUart::kRegIe, 4U, SifiveUart::kIrqTxWm);
  EXPECT_EQ(uart.Read(SifiveUart::kRegIp, 4U) & SifiveUart::kIrqTxWm, SifiveUart::kIrqTxWm);
  EXPECT_TRUE(plic.SeipPending(1U));

  // Switch to RX watermark (`rxcnt = 0`, `ie.RXWM = 1`): empty FIFO deasserts IRQ.
  uart.Write(SifiveUart::kRegIe, 4U, SifiveUart::kIrqRxWm);
  EXPECT_FALSE(plic.SeipPending(1U));

  // Push two RX bytes -> IRQ asserts; `Peek()` does not pop; `Read()` drains FIFO.
  uart.PushRxByte('A');
  uart.PushRxByte('B');
  EXPECT_TRUE(plic.SeipPending(1U));
  EXPECT_EQ(uart.Peek(SifiveUart::kRegRxData, 4U), 'A');
  EXPECT_EQ(uart.Read(SifiveUart::kRegRxData, 4U), 'A');
  EXPECT_TRUE(plic.SeipPending(1U));
  EXPECT_EQ(uart.Read(SifiveUart::kRegRxData, 4U), 'B');
  EXPECT_FALSE(plic.SeipPending(1U));
  EXPECT_EQ(uart.Read(SifiveUart::kRegRxData, 4U), SifiveUart::kRxDataEmpty);

  // Bounded FIFO cap (`kMaxRxFifoBytes`) drops overflow safely.
  for (size_t i = 0; i < SifiveUart::kMaxRxFifoBytes + 64U; ++i) {
    uart.PushRxByte(static_cast<uint8_t>(i & 0xFFU));
  }
  size_t drained = 0U;
  while ((uart.Read(SifiveUart::kRegRxData, 4U) & SifiveUart::kRxDataEmpty) == 0ULL) {
    ++drained;
  }
  EXPECT_EQ(drained, SifiveUart::kMaxRxFifoBytes);
}

TEST(SifiveUDevicesTest, SifivePrciMaintainsLockAndReadyBits) {
  SifivePrci prci;

  EXPECT_NE(prci.Read(SifivePrci::kRegHfxoscCfg, 4U) & SifivePrci::kHfxoscRdy, 0ULL);
  EXPECT_NE(prci.Read(SifivePrci::kRegCorePllCfg0, 4U) & SifivePrci::kPllLock, 0ULL);
  EXPECT_NE(prci.Read(SifivePrci::kRegDdrPllCfg0, 4U) & SifivePrci::kPllLock, 0ULL);
  EXPECT_NE(prci.Read(SifivePrci::kRegGemgxlPllCfg0, 4U) & SifivePrci::kPllLock, 0ULL);

  // Writing new PLL divider parameters preserves `PLLLOCK` on readback.
  prci.Write(SifivePrci::kRegCorePllCfg0, 4U, 0x0211'0EC0U);
  EXPECT_EQ(prci.Read(SifivePrci::kRegCorePllCfg0, 4U), 0x8211'0EC0U);

  prci.Write(SifivePrci::kRegCoreClkSel, 4U, 1U);
  EXPECT_EQ(prci.Read(SifivePrci::kRegCoreClkSel, 4U), 1ULL);

  prci.Reset();
  EXPECT_EQ(prci.Read(SifivePrci::kRegCoreClkSel, 4U), 0ULL);
}

TEST(SifiveUDevicesTest, SifiveGpioPullupPreventsOutenGlitchAndTriggersActiveLowResetPoweroff) {
  namespace sm = prism::sifive_u_map;

  Plic plic(2U, {}, sm::kPlicNumSources, Plic::kBaseAddr, Plic::kSize,
            PlicContextLayout::HART0_M_ONLY);
  const uint32_t pullup_mask = (1U << sm::kGpioResetPin) | (1U << sm::kGpioPoweroffPin);
  SifiveGpio gpio(plic, sm::kGpioIrqBase, pullup_mask);

  int reset_calls = 0;
  int poweroff_calls = 0;
  gpio.SetActiveLowOutputCallback(sm::kGpioResetPin, [&]() { ++reset_calls; });
  gpio.SetActiveLowOutputCallback(sm::kGpioPoweroffPin, [&]() { ++poweroff_calls; });

  // OpenSBI `sifive_gpio_direction_output()` writes `OUTEN` BEFORE `OUTVAL`.
  // Configuring pin 10 as an inactive HIGH output must NOT glitch LOW or fire reset!
  gpio.Write(SifiveGpio::kRegOutputEn, 4U, 1ULL << sm::kGpioResetPin);
  EXPECT_EQ(reset_calls, 0);
  gpio.Write(SifiveGpio::kRegOutputVal, 4U, pullup_mask);
  EXPECT_EQ(reset_calls, 0);

  // Driving pin 10 LOW (`output_val[10] = 0`) fires `on_reset` exactly once.
  gpio.Write(SifiveGpio::kRegOutputVal, 4U, 1ULL << sm::kGpioPoweroffPin);
  EXPECT_EQ(reset_calls, 1);
  EXPECT_EQ(poweroff_calls, 0);

  // Re-writing while still LOW does not double-fire.
  gpio.Write(SifiveGpio::kRegOutputVal, 4U, 1ULL << sm::kGpioPoweroffPin);
  EXPECT_EQ(reset_calls, 1);

  // Driving pin 11 LOW fires `on_poweroff` once.
  gpio.Write(SifiveGpio::kRegOutputEn, 4U, pullup_mask);
  EXPECT_EQ(poweroff_calls, 0);
  gpio.Write(SifiveGpio::kRegOutputVal, 4U, 0ULL);
  EXPECT_EQ(poweroff_calls, 1);
}

TEST(SifiveUDevicesTest, SifiveOtpSerialAndCCacheConfigRegister) {
  SifiveOtp otp(/*serial=*/0x1234U);

  // With `pce == 0`, `pdout` returns `0xFF`.
  otp.Write(SifiveOtp::kRegPa, 4U, SifiveOtp::kSerialWordIdx);
  EXPECT_EQ(otp.Read(SifiveOtp::kRegPdout, 4U), 0xFFULL);

  // With `pce == 1 && pwe == 0`, `pdout` reads serial and inverted serial.
  otp.Write(SifiveOtp::kRegPce, 4U, 1U);
  EXPECT_EQ(otp.Read(SifiveOtp::kRegPdout, 4U), 0x1234ULL);
  otp.Write(SifiveOtp::kRegPa, 4U, SifiveOtp::kSerialInvWordIdx);
  EXPECT_EQ(otp.Read(SifiveOtp::kRegPdout, 4U), static_cast<uint64_t>(~0x1234U));

  // Unprogrammed fuse reads `0xFFFF_FFFF`.
  otp.Write(SifiveOtp::kRegPa, 4U, 0U);
  EXPECT_EQ(otp.Read(SifiveOtp::kRegPdout, 4U), 0xFFFF'FFFFULL);

  // CCache `config` packs `(lgBlockBytes=6 << 24) | (lgSets=10 << 16) | (ways=16 << 8) | banks=4`.
  SifiveCCache ccache;
  EXPECT_EQ(ccache.Read(SifiveCCache::kRegConfig, 4U), 0x060A'1004ULL);
  EXPECT_EQ(ccache.Read(SifiveCCache::kRegWayEnable, 4U), 0ULL);

  // `wayenable` is monotonic and clamped to `15` until `Reset()`.
  ccache.Write(SifiveCCache::kRegWayEnable, 4U, 7U);
  EXPECT_EQ(ccache.Read(SifiveCCache::kRegWayEnable, 4U), 7ULL);
  ccache.Write(SifiveCCache::kRegWayEnable, 4U, 3U);
  EXPECT_EQ(ccache.Read(SifiveCCache::kRegWayEnable, 4U), 7ULL);
  ccache.Write(SifiveCCache::kRegWayEnable, 4U, 99U);
  EXPECT_EQ(ccache.Read(SifiveCCache::kRegWayEnable, 4U), 15ULL);
  ccache.Write(SifiveCCache::kRegFlush64, 8U, 0x8000'0000ULL);
  ccache.Reset();
  EXPECT_EQ(ccache.Read(SifiveCCache::kRegWayEnable, 4U), 0ULL);
}

}  // namespace
