// =============================================================================
// tests/unit/test_sifive_u.cpp — Unit Tests for SiFive FU540 Peripherals & PLIC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "host/net/net_backend.hpp"
#include "hw/intc/plic.hpp"
#include "hw/sifive/cadence_gem.hpp"
#include "hw/sifive/sd_spi_card.hpp"
#include "hw/sifive/sifive_ccache.hpp"
#include "hw/sifive/sifive_gpio.hpp"
#include "hw/sifive/sifive_lim_sram.hpp"
#include "hw/sifive/sifive_otp.hpp"
#include "hw/sifive/sifive_pdma.hpp"
#include "hw/sifive/sifive_prci.hpp"
#include "hw/sifive/sifive_pwm.hpp"
#include "hw/sifive/sifive_qspi.hpp"
#include "hw/sifive/sifive_uart.hpp"
#include "hw/sifive/spi_nor_flash.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"

namespace {

using prism::AddressSpace;
using prism::CadenceGem;
using prism::NetBackend;
using prism::Plic;
using prism::PlicContextLayout;
using prism::SdSpiCard;
using prism::SifiveCCache;
using prism::SifiveGemGxl;
using prism::SifiveGpio;
using prism::SifiveLimSram;
using prism::SifiveOtp;
using prism::SifivePdma;
using prism::SifivePrci;
using prism::SifivePwm;
using prism::SifiveQspi;
using prism::SifiveUart;
using prism::SpiNorFlash;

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

TEST(SifiveUDevicesTest, SifiveQspiAndSpiNorFlashJedecProgramReadErase) {
  namespace sm = prism::sifive_u_map;

  Plic plic(2U, {}, sm::kPlicNumSources, sm::kPlicBase, sm::kPlicSize,
            PlicContextLayout::HART0_M_ONLY);
  SpiNorFlash flash;
  SifiveQspi qspi(plic, sm::kQspi0Irq, &flash);

  auto xfer = [&](const std::vector<uint8_t>& tx) -> std::vector<uint8_t> {
    std::vector<uint8_t> rx;
    rx.reserve(tx.size());
    qspi.Write(SifiveQspi::kRegCsMode, 4U, SifiveQspi::kCsModeHold);
    for (uint8_t b : tx) {
      qspi.Write(SifiveQspi::kRegTxData, 4U, b);
      const uint64_t r = qspi.Read(SifiveQspi::kRegRxData, 4U);
      EXPECT_EQ(r & SifiveQspi::kRxDataEmpty, 0ULL);
      rx.push_back(static_cast<uint8_t>(r & 0xFFU));
    }
    qspi.Write(SifiveQspi::kRegCsMode, 4U, SifiveQspi::kCsModeAuto);
    return rx;
  };

  // Linux `spi-sifive.c` writes all-ones to `csdef` to probe `num_cs` (must report 1 CS line).
  qspi.Write(SifiveQspi::kRegCsDef, 4U, 0xFFFF'FFFFU);
  EXPECT_EQ(qspi.Read(SifiveQspi::kRegCsDef, 4U), 0x1ULL);

  // Unwritten flash stays sparsely unallocated and returns JEDEC ID `9D 70 19`.
  EXPECT_EQ(flash.AllocatedPageCount(), 0U);
  const auto id = xfer({0x9FU, 0x00U, 0x00U, 0x00U});
  ASSERT_EQ(id.size(), 4U);
  EXPECT_EQ(id[1], 0x9DU);
  EXPECT_EQ(id[2], 0x70U);
  EXPECT_EQ(id[3], 0x19U);

  // JESD216 RDSFDP (`0x5A` + 3-byte addr + 1 dummy byte) returns `"SFDP"` signature.
  const auto sfdp = xfer({0x5AU, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U});
  ASSERT_EQ(sfdp.size(), 9U);
  EXPECT_EQ(sfdp[5], 0x53U);
  EXPECT_EQ(sfdp[6], 0x46U);
  EXPECT_EQ(sfdp[7], 0x44U);
  EXPECT_EQ(sfdp[8], 0x50U);

  // Unprogrammed bytes read `0xFF`.
  const auto blank = xfer({0x03U, 0x00U, 0x10U, 0x00U, 0x00U, 0x00U});
  EXPECT_EQ(blank[4], 0xFFU);
  EXPECT_EQ(blank[5], 0xFFU);

  // WREN + Page Program at `0x001000` -> NOR AND-mask programming.
  (void)xfer({0x06U});
  EXPECT_NE(xfer({0x05U, 0x00U})[1] & SpiNorFlash::kSrWel, 0U);
  (void)xfer({0x02U, 0x00U, 0x10U, 0x00U, 0xAAU, 0x55U});
  EXPECT_EQ(flash.AllocatedPageCount(), 1U);
  EXPECT_EQ(xfer({0x05U, 0x00U})[1] & SpiNorFlash::kSrWel, 0U);

  // FAST_READ (1 dummy byte) reads back `0xAA, 0x55`.
  const auto fast = xfer({0x0BU, 0x00U, 0x10U, 0x00U, 0x00U, 0x00U, 0x00U});
  EXPECT_EQ(fast[5], 0xAAU);
  EXPECT_EQ(fast[6], 0x55U);

  // Second program without erase only clears bits (`0xAA & 0x0F == 0x0A`).
  (void)xfer({0x06U});
  (void)xfer({0x02U, 0x00U, 0x10U, 0x00U, 0x0FU});
  EXPECT_EQ(xfer({0x03U, 0x00U, 0x10U, 0x00U, 0x00U})[4], 0x0AU);

  // 4 KiB sector erase releases the page back to `0xFF`.
  (void)xfer({0x06U});
  (void)xfer({0x20U, 0x00U, 0x10U, 0x00U});
  EXPECT_EQ(flash.AllocatedPageCount(), 0U);
  EXPECT_EQ(xfer({0x03U, 0x00U, 0x10U, 0x00U, 0x00U})[4], 0xFFU);
}

TEST(SifiveUDevicesTest, SifiveQspiAndSdSpiCardInitSingleAndMultiBlockReadWrite) {
  namespace sm = prism::sifive_u_map;

  Plic plic(2U, {}, sm::kPlicNumSources, sm::kPlicBase, sm::kPlicSize,
            PlicContextLayout::HART0_M_ONLY);

  // 1 MiB SDHC in-memory image (2 * 512 KiB -> SDHC CSD v2.0).
  std::vector<uint8_t> img(1024U * 1024U, 0U);
  for (size_t i = 0; i < 512U; ++i) {
    img[512U + i] = static_cast<uint8_t>((i * 7U + 3U) & 0xFFU);
  }
  auto sd = SdSpiCard::CreateInMemory(std::move(img));
  ASSERT_TRUE(sd->IsSdhc());
  SifiveQspi qspi(plic, sm::kQspi2Irq, sd.get());

  auto shift = [&](uint8_t tx) -> uint8_t {
    qspi.Write(SifiveQspi::kRegTxData, 4U, tx);
    const uint64_t r = qspi.Read(SifiveQspi::kRegRxData, 4U);
    EXPECT_EQ(r & SifiveQspi::kRxDataEmpty, 0ULL);
    return static_cast<uint8_t>(r & 0xFFU);
  };

  auto send_cmd = [&](uint8_t cmd, uint32_t arg) -> uint8_t {
    (void)shift(0xFFU);
    (void)shift(static_cast<uint8_t>(0x40U | cmd));
    (void)shift(static_cast<uint8_t>((arg >> 24U) & 0xFFU));
    (void)shift(static_cast<uint8_t>((arg >> 16U) & 0xFFU));
    (void)shift(static_cast<uint8_t>((arg >> 8U) & 0xFFU));
    (void)shift(static_cast<uint8_t>(arg & 0xFFU));
    (void)shift(0x95U);
    for (int i = 0; i < 16; ++i) {
      const uint8_t r = shift(0xFFU);
      if ((r & 0x80U) == 0U) {
        return r;
      }
    }
    return 0xFFU;
  };

  qspi.Write(SifiveQspi::kRegCsMode, 4U, SifiveQspi::kCsModeHold);

  // SD v2.0 init sequence: CMD0 -> CMD8 -> repeated CMD55 + ACMD41 -> CMD58 (SDHC CCS=1).
  EXPECT_EQ(send_cmd(0U, 0U), 0x01U);
  EXPECT_EQ(send_cmd(8U, 0x0000'01AAU), 0x01U);
  EXPECT_EQ(shift(0xFFU), 0x00U);
  EXPECT_EQ(shift(0xFFU), 0x00U);
  EXPECT_EQ(shift(0xFFU), 0x01U);
  EXPECT_EQ(shift(0xFFU), 0xAAU);
  // Repeating CMD55 before ACMD41 must re-arm APP_CMD cleanly without illegal-command error.
  EXPECT_EQ(send_cmd(55U, 0U), 0x01U);
  EXPECT_EQ(send_cmd(55U, 0U), 0x01U);
  EXPECT_EQ(send_cmd(41U, 0x4000'0000U), 0x00U);
  EXPECT_EQ(send_cmd(58U, 0U), 0x00U);
  const uint8_t ocr0 = shift(0xFFU);
  (void)shift(0xFFU);
  (void)shift(0xFFU);
  (void)shift(0xFFU);
  EXPECT_EQ(ocr0 & 0xC0U, 0xC0U);  // Power-up ready + SDHC CCS=1.

  // Single-block read (CMD17) of sector 1.
  EXPECT_EQ(send_cmd(17U, 1U), 0x00U);
  EXPECT_EQ(shift(0xFFU), 0xFEU);
  for (size_t i = 0; i < 512U; ++i) {
    EXPECT_EQ(shift(0xFFU), static_cast<uint8_t>((i * 7U + 3U) & 0xFFU));
  }
  (void)shift(0xFFU);  // CRC16 hi
  (void)shift(0xFFU);  // CRC16 lo

  // Single-block write (CMD24) to sector 2, then multi-block read (CMD18 + CMD12) of sectors 1..2.
  EXPECT_EQ(send_cmd(24U, 2U), 0x00U);
  (void)shift(0xFEU);
  for (size_t i = 0; i < 512U; ++i) {
    (void)shift(static_cast<uint8_t>((i ^ 0x5AU) & 0xFFU));
  }
  (void)shift(0x00U);
  (void)shift(0x00U);
  EXPECT_EQ(shift(0xFFU) & 0x1FU, 0x05U);  // Data accepted token.

  EXPECT_EQ(send_cmd(18U, 1U), 0x00U);
  // Sector 1
  EXPECT_EQ(shift(0xFFU), 0xFEU);
  for (size_t i = 0; i < 512U; ++i) {
    EXPECT_EQ(shift(0xFFU), static_cast<uint8_t>((i * 7U + 3U) & 0xFFU));
  }
  (void)shift(0xFFU);
  (void)shift(0xFFU);
  // Sector 2
  EXPECT_EQ(shift(0xFFU), 0xFEU);
  for (size_t i = 0; i < 512U; ++i) {
    EXPECT_EQ(shift(0xFFU), static_cast<uint8_t>((i ^ 0x5AU) & 0xFFU));
  }
  (void)shift(0xFFU);
  (void)shift(0xFFU);
  // CMD12 STOP_TRANSMISSION emits Ncr + stuff byte `0xFF` followed by R1 `0x00`.
  (void)shift(0x4CU);
  (void)shift(0x00U);
  (void)shift(0x00U);
  (void)shift(0x00U);
  (void)shift(0x00U);
  (void)shift(0x61U);
  EXPECT_EQ(shift(0xFFU), 0xFFU);
  EXPECT_EQ(shift(0xFFU), 0xFFU);
  EXPECT_EQ(shift(0xFFU), 0x00U);

  qspi.Write(SifiveQspi::kRegCsMode, 4U, SifiveQspi::kCsModeAuto);
  EXPECT_EQ(sd->InMemoryImage()[2U * 512U + 13U], static_cast<uint8_t>((13U ^ 0x5AU) & 0xFFU));
}

namespace {

class LoopbackMockNetBackend final : public NetBackend {
 public:
  void SetRxCallback(RxFrameCallback cb) override { rx_cb_ = std::move(cb); }
  void SendFrame(std::span<const uint8_t> frame) override {
    tx_frames_.emplace_back(frame.begin(), frame.end());
  }
  void Reset() override { ++reset_count_; }

  std::vector<std::vector<uint8_t>> tx_frames_;
  RxFrameCallback rx_cb_;
  int reset_count_ = 0;
};

}  // namespace

TEST(SifiveUDevicesTest, CadenceGemMdioPhyTxRx64BitRingAndGemGxl) {
  namespace sm = prism::sifive_u_map;

  AddressSpace bus(sm::kDramBase, 128ULL * 1024ULL);
  Plic plic(2U, {}, sm::kPlicNumSources, sm::kPlicBase, sm::kPlicSize,
            PlicContextLayout::HART0_M_ONLY);
  // Enable GEM IRQ 53 on Hart 1 S-mode context (ctx 2).
  plic.Write(Plic::kPriorityBase + sm::kGemIrq * 4ULL, 4U, 1U);
  plic.Write(Plic::kEnableBase + 2ULL * Plic::kEnableStride + (sm::kGemIrq / 32U) * 4ULL, 4U,
             1ULL << (sm::kGemIrq % 32U));

  LoopbackMockNetBackend net;
  std::vector<uint64_t> smc_pages;
  CadenceGem gem(bus, plic, sm::kGemIrq, &net, [&](uint64_t page) { smc_pages.push_back(page); });

  // Verify GEM identity, capabilities, and GEMGXL TX clock selector.
  EXPECT_EQ(gem.Read(CadenceGem::kRegMid, 4U), CadenceGem::kModuleId);
  EXPECT_EQ(gem.Read(CadenceGem::kRegDesignCfg6, 4U), CadenceGem::kDesignCfg6);
  EXPECT_EQ(gem.Read(CadenceGem::kRegNwSr, 4U), CadenceGem::kNwSrMdioIdle);

  SifiveGemGxl gem_gxl;
  gem_gxl.Write(SifiveGemGxl::kRegTxClkSel, 4U, 1U);
  EXPECT_EQ(gem_gxl.Read(SifiveGemGxl::kRegTxClkSel, 4U), 1ULL);
  gem_gxl.Reset();
  EXPECT_EQ(gem_gxl.Read(SifiveGemGxl::kRegTxClkSel, 4U), 0ULL);

  // Clause-22 MDIO: PHY 0 BMSR (reg 1) reports Link Up + AN Complete; PHY 1 returns 0xFFFF.
  auto mdio_read = [&](uint32_t phy, uint32_t reg) -> uint16_t {
    const uint32_t cmd = (1U << 30U) | (2U << 28U) | (phy << 23U) | (reg << 18U) | (2U << 16U);
    gem.Write(CadenceGem::kRegPhyMaint, 4U, cmd);
    return static_cast<uint16_t>(gem.Read(CadenceGem::kRegPhyMaint, 4U) & 0xFFFFU);
  };
  EXPECT_EQ(mdio_read(0U, 1U), 0x796DU);
  EXPECT_EQ(mdio_read(0U, 2U), 0x0141U);
  EXPECT_EQ(mdio_read(1U, 1U), 0xFFFFU);
  // Masked `MGMT` IRQ must not leak into `ISR` (Linux `macb_interrupt()` loops while `ISR != 0`).
  EXPECT_EQ(gem.Read(CadenceGem::kRegIsr, 4U), 0ULL);

  // Configure 64-bit descriptors (`ADDR64 = 1`, `RXBUFSZ = 24 * 64 = 1536`),
  // `RXOFFS = 2`, `FCS_REMOVE = 1`, and enable TXCOMP + RXCOMP IRQs.
  const uint64_t tx_ring = sm::kDramBase + 0x1000ULL;
  const uint64_t rx_ring = sm::kDramBase + 0x2000ULL;
  const uint64_t tx_buf0 = sm::kDramBase + 0x4000ULL;
  const uint64_t tx_buf1 = sm::kDramBase + 0x4800ULL;
  const uint64_t rx_buf0 = sm::kDramBase + 0x6000ULL;

  gem.Write(CadenceGem::kRegDmaCfg, 4U,
            CadenceGem::kDmaCfgAddr64 | (24U << CadenceGem::kDmaCfgRxBufSzShift));
  gem.Write(CadenceGem::kRegNwCfg, 4U,
            (2U << CadenceGem::kNwCfgRxOffsShift) | CadenceGem::kNwCfgFcsRemove);
  gem.Write(CadenceGem::kRegTbqph, 4U, tx_ring >> 32U);
  gem.Write(CadenceGem::kRegTbqp, 4U, tx_ring & 0xFFFF'FFFFULL);
  gem.Write(CadenceGem::kRegRbqph, 4U, rx_ring >> 32U);
  gem.Write(CadenceGem::kRegRbqp, 4U, rx_ring & 0xFFFF'FFFFULL);
  gem.Write(CadenceGem::kRegIsr, 4U, 0xFFFF'FFFFU);  // Clear MGMT IRQ.
  gem.Write(CadenceGem::kRegIer, 4U, CadenceGem::kIrqTxComp | CadenceGem::kIrqRxComp);

  // Build a 2-fragment scatter-gather TX frame (14-byte header + 16-byte payload).
  for (size_t i = 0; i < 14U; ++i) {
    ASSERT_TRUE(bus.WritePhys(tx_buf0 + i, 1U, static_cast<uint64_t>(0x10U + i)));
  }
  for (size_t i = 0; i < 16U; ++i) {
    ASSERT_TRUE(bus.WritePhys(tx_buf1 + i, 1U, static_cast<uint64_t>(0xA0U + i)));
  }
  // Desc 0 (first fragment, non-last).
  ASSERT_TRUE(bus.WritePhys(tx_ring + 0ULL, 4U, tx_buf0 & 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(tx_ring + 4ULL, 4U, 14U));
  ASSERT_TRUE(bus.WritePhys(tx_ring + 8ULL, 4U, tx_buf0 >> 32U));
  // Desc 1 (last fragment + wrap).
  ASSERT_TRUE(bus.WritePhys(tx_ring + 16ULL, 4U, tx_buf1 & 0xFFFF'FFFFULL));
  ASSERT_TRUE(
      bus.WritePhys(tx_ring + 20ULL, 4U, 16U | CadenceGem::kTxDescLast | CadenceGem::kTxDescWrap));
  ASSERT_TRUE(bus.WritePhys(tx_ring + 24ULL, 4U, tx_buf1 >> 32U));

  gem.Write(CadenceGem::kRegNwCtrl, 4U,
            CadenceGem::kNwCtrlRxEn | CadenceGem::kNwCtrlTxEn | CadenceGem::kNwCtrlStartTx);

  ASSERT_EQ(net.tx_frames_.size(), 1U);
  ASSERT_EQ(net.tx_frames_[0].size(), 30U);
  EXPECT_EQ(net.tx_frames_[0][0], 0x10U);
  EXPECT_EQ(net.tx_frames_[0][14], 0xA0U);
  EXPECT_TRUE(plic.SeipPending(1U));

  // First TX descriptor must have `TX_USED` set; W1C `ISR` clears PLIC IRQ.
  uint64_t desc0_ctrl = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(tx_ring + 4ULL, 4U, desc0_ctrl));
  EXPECT_NE(desc0_ctrl & CadenceGem::kTxDescUsed, 0ULL);
  gem.Write(CadenceGem::kRegIsr, 4U, CadenceGem::kIrqTxComp);
  EXPECT_FALSE(plic.SeipPending(1U));

  // Prepare 1 free 64-bit RX descriptor with WRAP bit and deliver an inbound unicast frame.
  ASSERT_TRUE(
      bus.WritePhys(rx_ring + 0ULL, 4U, (rx_buf0 & 0xFFFF'FFFFULL) | CadenceGem::kRxDescWrap));
  ASSERT_TRUE(bus.WritePhys(rx_ring + 4ULL, 4U, 0U));
  ASSERT_TRUE(bus.WritePhys(rx_ring + 8ULL, 4U, rx_buf0 >> 32U));

  std::vector<uint8_t> inbound(64U, 0x5AU);
  std::copy(CadenceGem::kDefaultMac.begin(), CadenceGem::kDefaultMac.end(), inbound.begin());
  smc_pages.clear();
  gem.ReceiveFrame(inbound);

  EXPECT_TRUE(plic.SeipPending(1U));
  EXPECT_FALSE(smc_pages.empty());

  uint64_t rx_addr_lo = 0ULL;
  uint64_t rx_ctrl = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(rx_ring + 0ULL, 4U, rx_addr_lo));
  ASSERT_TRUE(bus.ReadPhys(rx_ring + 4ULL, 4U, rx_ctrl));
  EXPECT_NE(rx_addr_lo & CadenceGem::kRxDescUsed, 0ULL);
  EXPECT_NE(rx_ctrl & CadenceGem::kRxDescSof, 0ULL);
  EXPECT_NE(rx_ctrl & CadenceGem::kRxDescEof, 0ULL);
  EXPECT_NE(rx_ctrl & CadenceGem::kRxDescSarMatch, 0ULL);
  EXPECT_EQ(rx_ctrl & CadenceGem::kRxDescLenMask, 64ULL);

  // Verify `RXOFFS = 2` placed MAC byte 0 at `rx_buf0 + 2`.
  uint64_t first_mac_byte = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(rx_buf0 + 2ULL, 1U, first_mac_byte));
  EXPECT_EQ(first_mac_byte, CadenceGem::kDefaultMac[0]);

  // Reset must clear GEM IRQ without touching `net_backend_->Reset()`.
  gem.Reset();
  EXPECT_FALSE(plic.SeipPending(1U));
  EXPECT_EQ(net.reset_count_, 0);
}

}  // namespace
