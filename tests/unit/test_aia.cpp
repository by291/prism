// =============================================================================
// tests/unit/test_aia.cpp — RISC-V AIA (IMSIC, APLIC, AiaController) Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "hw/intc/aia_controller.hpp"
#include "hw/intc/aplic.hpp"
#include "hw/intc/imsic.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace {

using prism::AddressSpace;
using prism::AiaController;
using prism::Aplic;
using prism::Imsic;
using prism::ImsicCsrTarget;

TEST(ImsicTest, MmioDoorbellsIndirectRegsThresholdAndAtomicClaim) {
  std::atomic<int> wakes{0};
  Imsic imsic(/*num_harts=*/2U, [&] { wakes.fetch_add(1, std::memory_order_relaxed); });

  ImsicCsrTarget* h0 = imsic.HartCsrTarget(0U);
  ImsicCsrTarget* h1 = imsic.HartCsrTarget(1U);
  ASSERT_NE(h0, nullptr);
  ASSERT_NE(h1, nullptr);
  EXPECT_EQ(imsic.HartCsrTarget(2U), nullptr);

  // Legal RV64 indirect selectors: `0x70`, `0x72`, even `0x80..0xBE`/`0xC0..0xFE`.
  EXPECT_TRUE(h0->IsValidSelector(0x70U));
  EXPECT_TRUE(h0->IsValidSelector(0x72U));
  EXPECT_FALSE(h0->IsValidSelector(0x71U));
  EXPECT_TRUE(h0->IsValidSelector(0x80U));
  EXPECT_TRUE(h0->IsValidSelector(0x88U));
  EXPECT_FALSE(h0->IsValidSelector(0x81U));
  EXPECT_TRUE(h0->IsValidSelector(0xC0U));
  EXPECT_TRUE(h0->IsValidSelector(0xFEU));
  EXPECT_FALSE(h0->IsValidSelector(0xC1U));

  // Even registers beyond 255 IDs (`0x88`, `0xC8`) are RO-0 and ignore writes.
  h0->WriteIndirect(/*is_machine=*/false, 0x88U, 0xFFFF'FFFFULL);
  EXPECT_EQ(h0->ReadIndirect(/*is_machine=*/false, 0x88U), 0ULL);
  h0->WriteIndirect(/*is_machine=*/false, 0xC8U, 0xFFFF'FFFFULL);
  EXPECT_EQ(h0->ReadIndirect(/*is_machine=*/false, 0xC8U), 0ULL);

  // Enable delivery and IDs 1..255 on Hart 0 S-file (`eie0`, `eie2`).
  h0->WriteIndirect(false, Imsic::kSelEiDelivery, 1ULL);
  h0->WriteIndirect(false, Imsic::kSelEiThreshold, 0ULL);
  h0->WriteIndirect(false, 0xC0U, ~uint64_t{0});  // bit 0 hardwired 0
  EXPECT_EQ(h0->ReadIndirect(false, 0xC0U), ~uint64_t{1});
  h0->WriteIndirect(false, 0xC2U, ~uint64_t{0});

  // Deliver ID 70 (LE) and ID 5 (BE: `0x05000000`) to Hart 0 S-file via `WriteMsi`.
  imsic.WriteMsi(Imsic::kSBaseAddr + Imsic::kRegSetEipNumLe, 70U);
  imsic.WriteMsi(Imsic::kSBaseAddr + Imsic::kRegSetEipNumBe, 0x0500'0000U);
  // Out-of-aperture MSI write must be silently dropped.
  imsic.WriteMsi(0x1000'0000ULL, 1U);

  EXPECT_TRUE(imsic.SeipPending(0U));
  EXPECT_FALSE(imsic.SeipPending(1U));
  EXPECT_GE(wakes.load(), 1);

  // Smallest ID (5) wins over ID 70; peek does not clear, claim atomically clears.
  EXPECT_EQ(h0->ReadTopei(false), (5ULL << 16U) | 5ULL);
  EXPECT_EQ(h0->ClaimTopei(false), (5ULL << 16U) | 5ULL);
  EXPECT_TRUE(imsic.SeipPending(0U));

  // Setting `eithreshold = 64` masks ID 70 (`70 >= 64`); clearing threshold re-exposes it.
  h0->WriteIndirect(false, Imsic::kSelEiThreshold, 64ULL);
  EXPECT_FALSE(imsic.SeipPending(0U));
  EXPECT_EQ(h0->ReadTopei(false), 0ULL);

  h0->WriteIndirect(false, Imsic::kSelEiThreshold, 0ULL);
  EXPECT_TRUE(imsic.SeipPending(0U));
  EXPECT_EQ(h0->ClaimTopei(false), (70ULL << 16U) | 70ULL);
  EXPECT_FALSE(imsic.SeipPending(0U));

  // `Reset()` clears all files cleanly.
  imsic.DeliverInterrupt(0U, true, 1U);
  h0->WriteIndirect(true, Imsic::kSelEiDelivery, 1ULL);
  h0->WriteIndirect(true, 0xC0U, 2ULL);
  EXPECT_TRUE(imsic.MeipPending(0U));
  imsic.Reset();
  EXPECT_FALSE(imsic.MeipPending(0U));
  EXPECT_EQ(h0->ReadIndirect(true, Imsic::kSelEiDelivery), 0ULL);
}

TEST(ImsicTest, ConcurrentSmpDeliveryAndClaimStress) {
  Imsic imsic(/*num_harts=*/2U);
  ImsicCsrTarget* h1 = imsic.HartCsrTarget(1U);
  ASSERT_NE(h1, nullptr);

  h1->WriteIndirect(false, Imsic::kSelEiDelivery, 1ULL);
  h1->WriteIndirect(false, Imsic::kSelEiThreshold, 0ULL);
  for (uint32_t sel = 0xC0U; sel <= 0xC6U; sel += 2U) {
    h1->WriteIndirect(false, sel, ~uint64_t{0});
  }

  std::atomic<bool> done{false};
  std::atomic<uint64_t> claimed{0U};

  std::thread consumer([&]() {
    while (!done.load(std::memory_order_acquire) || imsic.SeipPending(1U)) {
      if (h1->ClaimTopei(false) != 0ULL) {
        claimed.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  const uint64_t h1_s_addr = Imsic::kSBaseAddr + Imsic::kHartStride;
  for (uint32_t round = 0U; round < 50U; ++round) {
    for (uint32_t id = 1U; id <= 64U; ++id) {
      imsic.WriteMsi(h1_s_addr, id);
    }
  }

  done.store(true, std::memory_order_release);
  consumer.join();

  EXPECT_GT(claimed.load(), 0U);
  EXPECT_FALSE(imsic.SeipPending(1U));
}

TEST(AplicTest, DirectModeLevelEdgeDelegationIdcAndPeek) {
  auto bus_res = AddressSpace::Create(prism::virt_map::kDramBase, 4ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace& bus = bus_res.Value();

  std::atomic<int> wakes{0};
  AiaController aia(/*enable_imsic=*/false, /*num_harts=*/2U,
                    [&] { wakes.fetch_add(1, std::memory_order_relaxed); });
  EXPECT_FALSE(aia.ImsicEnabled());
  ASSERT_TRUE(aia.RegisterMmio(bus).IsOk());

  constexpr uint64_t kM = prism::virt_map::kAplicMBase;
  constexpr uint64_t kS = prism::virt_map::kAplicSBase;

  // 1. Before delegation, S-APLIC source 10 is RO-0.
  ASSERT_TRUE(bus.WritePhys(kS + 10U * 4U, 4U, Aplic::kSmLevel1));
  uint64_t val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kS + 10U * 4U, 4U, val));
  EXPECT_EQ(val, 0ULL);

  // Pre-assert UART IRQ 10 before delegation & sourcecfg to verify pre-asserted
  // level latch survives delegation + `sourcecfg = LEVEL1`.
  aia.SetIrq(10U, true);

  // 2. Delegate sources 10 and 11 from M-APLIC to S-APLIC (child 0).
  ASSERT_TRUE(bus.WritePhys(kM + 10U * 4U, 4U, Aplic::kSourceCfgDelegate));
  ASSERT_TRUE(bus.WritePhys(kM + 11U * 4U, 4U, Aplic::kSourceCfgDelegate));

  // Enable S-APLIC Direct mode (`domaincfg = IE`), configure source 10 = LEVEL1
  // (hart 1, prio 4) and source 11 = EDGE1 (hart 1, prio 2).
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegDomainCfg, 4U, Aplic::kDomainCfgIe));
  ASSERT_TRUE(bus.ReadPhys(kS + Aplic::kRegDomainCfg, 4U, val));
  EXPECT_EQ(val, Aplic::kDomainCfgRoTop | Aplic::kDomainCfgIe);

  // Reserved SM=2 must WARL-legalize to INACTIVE (0).
  ASSERT_TRUE(bus.WritePhys(kS + 10U * 4U, 4U, 2U));
  ASSERT_TRUE(bus.ReadPhys(kS + 10U * 4U, 4U, val));
  EXPECT_EQ(val, Aplic::kSmInactive);

  ASSERT_TRUE(bus.WritePhys(kS + 10U * 4U, 4U, Aplic::kSmLevel1));
  ASSERT_TRUE(bus.WritePhys(kS + 11U * 4U, 4U, Aplic::kSmEdge1));
  ASSERT_TRUE(bus.WritePhys(kS + 0x3000U + 10U * 4U, 4U, (1U << 18U) | 4U));
  ASSERT_TRUE(bus.WritePhys(kS + 0x3000U + 11U * 4U, 4U, (1U << 18U) | 2U));
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegSetIeNum, 4U, 10U));
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegSetIeNum, 4U, 11U));

  // Enable Hart 1 IDC (`idelivery = 1`, `ithreshold = 0`).
  const uint64_t idc1 = kS + Aplic::kRegIdcBase + Aplic::kIdcStride;
  ASSERT_TRUE(bus.WritePhys(idc1 + Aplic::kIdcDelivery, 4U, 1U));
  ASSERT_TRUE(bus.WritePhys(idc1 + Aplic::kIdcThreshold, 4U, 0U));

  // Pre-asserted source 10 must be pending on Hart 1 immediately!
  EXPECT_TRUE(aia.SeipPending(1U));
  EXPECT_FALSE(aia.SeipPending(0U));
  EXPECT_GE(wakes.load(), 1);

  // Fire edge source 11 (higher priority 2 < 4): `Peek` on `claimi` must be side-effect-free.
  aia.SetIrq(11U, true);
  uint64_t peeked = 0ULL;
  ASSERT_TRUE(bus.PeekPhys(idc1 + Aplic::kIdcClaimi, 4U, peeked));
  EXPECT_EQ(peeked, (11ULL << 16U) | 2ULL);

  // Real `claimi` read returns source 11 and clears edge pending, revealing source 10.
  ASSERT_TRUE(bus.ReadPhys(idc1 + Aplic::kIdcClaimi, 4U, val));
  EXPECT_EQ(val, (11ULL << 16U) | 2ULL);
  ASSERT_TRUE(bus.ReadPhys(idc1 + Aplic::kIdcTopi, 4U, val));
  EXPECT_EQ(val, (10ULL << 16U) | 4ULL);

  // Direct-mode level source stays pending across `claimi` until device deasserts line.
  ASSERT_TRUE(bus.ReadPhys(idc1 + Aplic::kIdcClaimi, 4U, val));
  EXPECT_EQ(val, (10ULL << 16U) | 4ULL);
  EXPECT_TRUE(aia.SeipPending(1U));

  aia.SetIrq(10U, false);
  EXPECT_FALSE(aia.SeipPending(1U));

  // `iforce = 1` asserts SEIP even when `domaincfg.IE == 0`, cleared by `claimi`.
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegDomainCfg, 4U, 0U));
  ASSERT_TRUE(bus.WritePhys(idc1 + Aplic::kIdcForce, 4U, 1U));
  EXPECT_TRUE(aia.SeipPending(1U));
  ASSERT_TRUE(bus.ReadPhys(idc1 + Aplic::kIdcClaimi, 4U, val));
  EXPECT_EQ(val, 0ULL);
  EXPECT_FALSE(aia.SeipPending(1U));
}

TEST(AplicTest, MsiModeAddrCfgFormulaLockGenmsiAndLevelEoi) {
  auto bus_res = AddressSpace::Create(prism::virt_map::kDramBase, 4ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace& bus = bus_res.Value();

  AiaController aia(/*enable_imsic=*/true, /*num_harts=*/2U);
  EXPECT_TRUE(aia.ImsicEnabled());
  ASSERT_TRUE(aia.RegisterMmio(bus).IsOk());

  ImsicCsrTarget* h0 = aia.HartImsicTarget(0U);
  ImsicCsrTarget* h1 = aia.HartImsicTarget(1U);
  ASSERT_NE(h0, nullptr);
  ASSERT_NE(h1, nullptr);

  // Enable S-IMSIC delivery on Hart 1 for IDs 1..63.
  h1->WriteIndirect(false, Imsic::kSelEiDelivery, 1ULL);
  h1->WriteIndirect(false, Imsic::kSelEiThreshold, 0ULL);
  h1->WriteIndirect(false, 0xC0U, ~uint64_t{0});

  constexpr uint64_t kM = prism::virt_map::kAplicMBase;
  constexpr uint64_t kS = prism::virt_map::kAplicSBase;

  // Program M-APLIC `mmsiaddrcfg/h` & `smsiaddrcfg/h` and lock (`L = bit 31`).
  ASSERT_TRUE(bus.WritePhys(kM + Aplic::kRegMMsiAddrCfg, 4U, prism::virt_map::kImsicMBase >> 12U));
  ASSERT_TRUE(bus.WritePhys(kM + Aplic::kRegSMsiAddrCfg, 4U, prism::virt_map::kImsicSBase >> 12U));
  ASSERT_TRUE(bus.WritePhys(kM + Aplic::kRegSMsiAddrCfgH, 4U, 0U));
  ASSERT_TRUE(bus.WritePhys(kM + Aplic::kRegMMsiAddrCfgH, 4U, 0x8000'0000U | (1U << 12U)));

  // Once locked (`L=1`), `mmsiaddrcfgh` reads `0x80000000` and the others read `0`.
  uint64_t val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kM + Aplic::kRegMMsiAddrCfg, 4U, val));
  EXPECT_EQ(val, 0ULL);
  ASSERT_TRUE(bus.ReadPhys(kM + Aplic::kRegMMsiAddrCfgH, 4U, val));
  EXPECT_EQ(val, 0x8000'0000ULL);
  ASSERT_TRUE(bus.ReadPhys(kM + Aplic::kRegSMsiAddrCfg, 4U, val));
  EXPECT_EQ(val, 0ULL);

  // Delegate source 10 (UART) to S-APLIC, enable MSI mode (`IE | DM`) on S-APLIC.
  ASSERT_TRUE(bus.WritePhys(kM + 10U * 4U, 4U, Aplic::kSourceCfgDelegate));
  ASSERT_TRUE(
      bus.WritePhys(kS + Aplic::kRegDomainCfg, 4U, Aplic::kDomainCfgIe | Aplic::kDomainCfgDm));
  ASSERT_TRUE(bus.WritePhys(kS + 10U * 4U, 4U, Aplic::kSmLevel1));
  // Route source 10 -> Hart 1, EIID 12.
  ASSERT_TRUE(bus.WritePhys(kS + 0x3000U + 10U * 4U, 4U, (1U << 18U) | 12U));
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegSetIeNum, 4U, 10U));

  // Rising edge emits MSI EIID 12 to Hart 1 S-IMSIC and clears APLIC pending.
  aia.SetIrq(10U, true);
  EXPECT_TRUE(aia.SeipPending(1U));
  EXPECT_EQ(h1->ClaimTopei(false), (12ULL << 16U) | 12ULL);
  EXPECT_FALSE(aia.SeipPending(1U));

  // Linux EOI re-trigger (`setipnum_le` = 10 while level line is STILL high)
  // must emit a second MSI EIID 12!
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegSetIpNumLe, 4U, 10U));
  EXPECT_TRUE(aia.SeipPending(1U));
  EXPECT_EQ(h1->ClaimTopei(false), (12ULL << 16U) | 12ULL);

  // After device lowers line, `setipnum_le` = 10 must NOT emit a spurious MSI.
  aia.SetIrq(10U, false);
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegSetIpNumLe, 4U, 10U));
  EXPECT_FALSE(aia.SeipPending(1U));

  // `genmsi` emits EIID 19 directly to Hart 1 S-IMSIC.
  ASSERT_TRUE(bus.WritePhys(kS + Aplic::kRegGenMsi, 4U, (1U << 18U) | 19U));
  EXPECT_TRUE(aia.SeipPending(1U));
  EXPECT_EQ(h1->ClaimTopei(false), (19ULL << 16U) | 19ULL);

  // `Reset()` unlocks `mmsiaddrcfgh.L = 0` for clean warm reboot.
  aia.Reset();
  ASSERT_TRUE(bus.ReadPhys(kM + Aplic::kRegMMsiAddrCfgH, 4U, val));
  EXPECT_EQ(val & 0x8000'0000ULL, 0ULL);
}

}  // namespace
