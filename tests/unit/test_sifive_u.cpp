// =============================================================================
// tests/unit/test_sifive_u.cpp — Unit Tests for SiFive FU540 Peripherals & PLIC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/sifive_u_map.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_ccache.hpp"
#include "devices/sifive_gpio.hpp"
#include "devices/sifive_lim_sram.hpp"
#include "devices/sifive_otp.hpp"
#include "devices/sifive_pdma.hpp"
#include "devices/sifive_prci.hpp"
#include "devices/sifive_pwm.hpp"
#include "devices/sifive_uart.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::AddressSpace;
using prism::Plic;
using prism::PlicContextLayout;
using prism::SifiveCCache;
using prism::SifiveGpio;
using prism::SifiveLimSram;
using prism::SifiveOtp;
using prism::SifivePdma;
using prism::SifivePrci;
using prism::SifivePwm;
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

TEST(SifiveUDevicesTest, SifiveLimSramLazyAllocationReadWriteAndReset) {
  SifiveLimSram lim(/*size=*/64ULL * 1024ULL);

  // Reading or writing zero before first non-zero write keeps host RAM unallocated.
  EXPECT_FALSE(lim.IsAllocated());
  EXPECT_EQ(lim.Read(0ULL, 8U), 0ULL);
  lim.Write(16ULL, 4U, 0ULL);
  EXPECT_FALSE(lim.IsAllocated());

  // 1/2/4/8-byte little-endian accesses materialize backing SRAM cleanly.
  lim.Write(0ULL, 8U, 0x0123'4567'89AB'CDEFULL);
  EXPECT_TRUE(lim.IsAllocated());
  EXPECT_EQ(lim.Read(0ULL, 8U), 0x0123'4567'89AB'CDEFULL);
  EXPECT_EQ(lim.Read(0ULL, 4U), 0x89AB'CDEFULL);
  EXPECT_EQ(lim.Read(4ULL, 4U), 0x0123'4567ULL);
  EXPECT_EQ(lim.Read(1ULL, 2U), 0xAB'CDULL);
  EXPECT_EQ(lim.Peek(7ULL, 1U), 0x01ULL);

  // Out-of-bounds accesses are ignored safely.
  lim.Write(64ULL * 1024ULL - 2ULL, 4U, 0xDEAD'BEEFULL);
  EXPECT_EQ(lim.Read(64ULL * 1024ULL - 2ULL, 4U), 0ULL);

  lim.Reset();
  EXPECT_FALSE(lim.IsAllocated());
  EXPECT_EQ(lim.Read(0ULL, 8U), 0ULL);
}

TEST(SifiveUDevicesTest, SifivePwmComparatorsStickyIrqsAndReset) {
  namespace sm = prism::sifive_u_map;

  Plic plic(2U, {}, sm::kPlicNumSources, sm::kPlicBase, sm::kPlicSize,
            PlicContextLayout::HART0_M_ONLY);
  // Enable PWM0 comparator 1 IRQ (`kPwm0IrqBase + 1 = 43`) on Hart 1 S-mode (ctx 2).
  const uint32_t cmp1_irq = sm::kPwm0IrqBase + 1U;
  plic.Write(Plic::kPriorityBase + cmp1_irq * 4ULL, 4U, 1U);
  plic.Write(Plic::kEnableBase + 2ULL * Plic::kEnableStride + (cmp1_irq / 32U) * 4ULL, 4U,
             1ULL << (cmp1_irq % 32U));

  SifivePwm pwm(plic, sm::kPwm0IrqBase);

  // Set comparator thresholds with `pwmscale = 2` (`pwms = pwmcount >> 2`).
  pwm.Write(SifivePwm::kRegCmp0, 4U, 100U);
  pwm.Write(SifivePwm::kRegCmp1, 4U, 50U);
  pwm.Write(SifivePwm::kRegCfg, 4U, 2U | SifivePwm::kCfgSticky);
  pwm.Write(SifivePwm::kRegCount, 4U, 120U);  // pwms = 30 (< 50)
  EXPECT_EQ(pwm.Read(SifivePwm::kRegScaled, 4U), 30ULL);
  EXPECT_FALSE(plic.SeipPending(1U));

  // Cross comparator 1 (`pwmcount = 200` -> `pwms = 50 >= 50`): asserts IRQ 43.
  pwm.Write(SifivePwm::kRegCount, 4U, 200U);
  EXPECT_EQ(pwm.Read(SifivePwm::kRegScaled, 4U), 50ULL);
  EXPECT_NE(pwm.Read(SifivePwm::kRegCfg, 4U) & (1U << (SifivePwm::kCfgCmpIpShift + 1U)), 0ULL);
  EXPECT_TRUE(plic.SeipPending(1U));

  // Sticky mode keeps IP bit latched even when `pwmcount` drops below threshold,
  // until software explicitly writes 0 to the IP bit in `pwmcfg`.
  pwm.Write(SifivePwm::kRegCount, 4U, 40U);  // pwms = 10 (< 50)
  EXPECT_TRUE(plic.SeipPending(1U));
  pwm.Write(SifivePwm::kRegCfg, 4U, 2U | SifivePwm::kCfgSticky);
  EXPECT_FALSE(plic.SeipPending(1U));

  pwm.Reset();
  EXPECT_EQ(pwm.Peek(SifivePwm::kRegCfg, 4U), 0ULL);
  EXPECT_EQ(pwm.Peek(SifivePwm::kRegCount, 4U), 0ULL);
}

TEST(SifiveUDevicesTest, SifivePdmaCopyIrqsSmcBroadcastAndFault) {
  namespace sm = prism::sifive_u_map;

  AddressSpace bus(sm::kDramBase, 64ULL * 1024ULL);
  Plic plic(2U, {}, sm::kPlicNumSources, sm::kPlicBase, sm::kPlicSize,
            PlicContextLayout::HART0_M_ONLY);

  // Enable PDMA channel 0 DONE (IRQ 23) and ERR (IRQ 24) on Hart 1 S-mode (ctx 2).
  const uint32_t done_irq = sm::kPdmaIrqBase;
  const uint32_t err_irq = sm::kPdmaIrqBase + 1U;
  plic.Write(Plic::kPriorityBase + done_irq * 4ULL, 4U, 1U);
  plic.Write(Plic::kPriorityBase + err_irq * 4ULL, 4U, 1U);
  plic.Write(Plic::kEnableBase + 2ULL * Plic::kEnableStride, 4U,
             (1ULL << done_irq) | (1ULL << err_irq));

  std::vector<uint64_t> smc_pages;
  SifivePdma pdma(bus, plic, sm::kPdmaIrqBase, [&](uint64_t page) { smc_pages.push_back(page); });

  // Seed 259 bytes (intentionally unaligned tail) at `DRAM + 0x100` -> copy to `DRAM + 0x2000`.
  const uint64_t src_addr = sm::kDramBase + 0x100ULL;
  const uint64_t dst_addr = sm::kDramBase + 0x2000ULL;
  constexpr uint64_t kCopyLen = 259ULL;
  for (uint64_t i = 0; i < kCopyLen; ++i) {
    ASSERT_TRUE(bus.WritePhys(src_addr + i, 1U, (i * 37ULL + 11ULL) & 0xFFULL));
  }

  pdma.Write(SifivePdma::kRegNextSrc, 8U, src_addr);
  pdma.Write(SifivePdma::kRegNextDest, 8U, dst_addr);
  pdma.Write(SifivePdma::kRegNextBytes, 8U, kCopyLen);
  pdma.Write(SifivePdma::kRegControl, 4U,
             SifivePdma::kCtrlClaim | SifivePdma::kCtrlRun | SifivePdma::kCtrlDoneIe |
                 SifivePdma::kCtrlErrIe);

  const uint64_t ctrl = pdma.Read(SifivePdma::kRegControl, 4U);
  EXPECT_NE(ctrl & SifivePdma::kCtrlDone, 0ULL);
  EXPECT_EQ(ctrl & SifivePdma::kCtrlErr, 0ULL);
  EXPECT_EQ(ctrl & SifivePdma::kCtrlRun, 0ULL);
  EXPECT_EQ(pdma.Read(SifivePdma::kRegExecBytes, 8U), 0ULL);
  EXPECT_TRUE(plic.SeipPending(1U));
  ASSERT_EQ(smc_pages.size(), 1U);
  EXPECT_EQ(smc_pages[0], dst_addr);

  for (uint64_t i = 0; i < kCopyLen; ++i) {
    uint64_t byte = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(dst_addr + i, 1U, byte));
    EXPECT_EQ(byte, (i * 37ULL + 11ULL) & 0xFFULL);
  }

  // Clear DONE status -> PLIC IRQ deasserts cleanly.
  pdma.Write(SifivePdma::kRegControl, 4U, SifivePdma::kCtrlClaim | SifivePdma::kCtrlDoneIe);
  EXPECT_FALSE(plic.SeipPending(1U));

  // Transfer from an unmapped physical address sets ERR and raises ERR IRQ.
  pdma.Write(SifivePdma::kRegNextSrc, 8U, 0xFFFF'0000ULL);
  pdma.Write(SifivePdma::kRegNextDest, 8U, dst_addr);
  pdma.Write(SifivePdma::kRegNextBytes, 8U, 16ULL);
  pdma.Write(SifivePdma::kRegControl, 4U,
             SifivePdma::kCtrlClaim | SifivePdma::kCtrlRun | SifivePdma::kCtrlErrIe);
  EXPECT_NE(pdma.Read(SifivePdma::kRegControl, 4U) & SifivePdma::kCtrlErr, 0ULL);
  EXPECT_TRUE(plic.SeipPending(1U));

  pdma.Reset();
  EXPECT_FALSE(plic.SeipPending(1U));
}

}  // namespace
