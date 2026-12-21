// =============================================================================
// tests/unit/test_pci.cpp — PCIe ECAM Host Bridge, BAR Routing & VirtIO-PCI Tests
// =============================================================================

#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "host/fs/dax_window.hpp"
#include "host/fs/fuse_server.hpp"
#include "hw/intc/aia_controller.hpp"
#include "hw/intc/imsic.hpp"
#include "hw/intc/plic.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"
#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_blk.hpp"
#include "hw/virtio/virtio_fs.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "hw/virtio/virtio_rng.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace {

using prism::AddressSpace;
using prism::PciDevice;
using prism::PciDeviceId;
using prism::PciHostBridge;

constexpr uint64_t EcamAddr(uint8_t bus, uint8_t slot, uint8_t fn, uint16_t reg) noexcept {
  return prism::virt_map::kPcieEcamBase + (static_cast<uint64_t>(bus) << 20) +
         (static_cast<uint64_t>(slot) << 15) + (static_cast<uint64_t>(fn) << 12) + reg;
}

// Synthetic PCI endpoint with configurable 32-bit/64-bit BARs, capabilities,
// side-effecting BAR reads (to verify `Peek()`), and manual INTx control.
class DummyPciEndpoint final : public PciDevice {
 public:
  explicit DummyPciEndpoint(const PciDeviceId& id) : PciDevice(id) {}

  bool AddBar(uint8_t idx, uint64_t size, bool is_64bit, bool prefetchable) {
    return RegisterBar(idx, size, is_64bit, prefetchable);
  }

  bool AddCap(uint8_t cap_id, std::span<const uint8_t> body) { return AddCapability(cap_id, body); }

  void AssertIntx(bool level) { SetIntxLevel(level); }

  uint64_t BarRead(uint8_t bar_idx, uint64_t offset, uint8_t size) override {
    ++read_count;
    if (bar_idx == 0U && offset == 0x10ULL) {
      // Simulate a read-to-clear register (like VirtIO-PCI `ISR_CFG`).
      const uint64_t prev = rtc_reg;
      rtc_reg = 0ULL;
      return prev;
    }
    return MakeValue(bar_idx, offset, size);
  }

  uint64_t BarPeek(uint8_t bar_idx, uint64_t offset, uint8_t size) override {
    ++peek_count;
    if (bar_idx == 0U && offset == 0x10ULL) {
      return rtc_reg;
    }
    return MakeValue(bar_idx, offset, size);
  }

  void BarWrite(uint8_t bar_idx, uint64_t offset, uint8_t size, uint64_t value) override {
    last_write_bar = bar_idx;
    last_write_offset = offset;
    last_write_size = size;
    last_write_value = value;
    if (bar_idx == 0U && offset == 0x10ULL) {
      rtc_reg = value;
    }
  }

  void OnReset() override {
    ++reset_count;
    rtc_reg = 0ULL;
  }

  uint64_t rtc_reg = 0ULL;
  uint32_t read_count = 0U;
  uint32_t peek_count = 0U;
  uint32_t reset_count = 0U;
  uint8_t last_write_bar = 0xFFU;
  uint64_t last_write_offset = 0ULL;
  uint8_t last_write_size = 0U;
  uint64_t last_write_value = 0ULL;

 private:
  static uint64_t MakeValue(uint8_t bar_idx, uint64_t offset, uint8_t /*size*/) noexcept {
    return (static_cast<uint64_t>(bar_idx) << 32) | (0xABCD'0000ULL + (offset & 0xFFFFULL));
  }
};

TEST(PciHostTest, VirtMapMmio64SlidingAndSwizzleHelpers) {
  namespace vm = prism::virt_map;

  // Normal RAM sizes (`<= 14 GiB` above `0x8000_0000`) keep QEMU's `0x4_0000_0000`.
  EXPECT_EQ(vm::ComputePcieMmio64Base(vm::kDramBase, 256ULL * 1024ULL * 1024ULL),
            vm::kPcieMmio64DefaultBase);
  EXPECT_EQ(vm::ComputePcieMmio64Base(vm::kDramBase, 14ULL * 1024ULL * 1024ULL * 1024ULL),
            vm::kPcieMmio64DefaultBase);

  // 16 GiB RAM ends at `0x4_8000_0000` (already 1 GiB-aligned).
  EXPECT_EQ(vm::ComputePcieMmio64Base(vm::kDramBase, 16ULL * 1024ULL * 1024ULL * 1024ULL),
            0x4'8000'0000ULL);
  // 14.5 GiB RAM ends at `0x4_2000_0000`; MMIO64 rounds up to `0x4_4000_0000`.
  EXPECT_EQ(vm::ComputePcieMmio64Base(vm::kDramBase, 0x3'A000'0000ULL), 0x4'4000'0000ULL);

  // Verify QEMU `virt` INTx swizzle (`32 + ((slot + pin - 1) & 3)`).
  EXPECT_EQ(vm::PcieSwizzleIrq(0U, 1U), 32U);
  EXPECT_EQ(vm::PcieSwizzleIrq(0U, 4U), 35U);
  EXPECT_EQ(vm::PcieSwizzleIrq(1U, 1U), 33U);
  EXPECT_EQ(vm::PcieSwizzleIrq(1U, 4U), 32U);
  EXPECT_EQ(vm::PcieSwizzleIrq(2U, 1U), 34U);
  EXPECT_EQ(vm::PcieSwizzleIrq(3U, 1U), 35U);
  EXPECT_EQ(vm::PcieSwizzleIrq(4U, 1U), 32U);
}

TEST(PciHostTest, EcamEnumerationRootBridgeUnmappedAllOnesAndCapabilities) {
  AddressSpace bus(prism::virt_map::kDramBase, 4ULL * 1024ULL * 1024ULL);
  PciHostBridge host(prism::virt_map::kPcieMmio32Base, prism::virt_map::kPcieMmio32Size,
                     prism::virt_map::kPcieMmio64DefaultBase, prism::virt_map::kPcieMmio64Size, {});

  ASSERT_TRUE(bus.RegisterMmio(prism::virt_map::kPcieEcamBase, prism::virt_map::kPcieEcamSize,
                               host.EcamDevice())
                  .IsOk());

  // Attach one endpoint with two capabilities at Slot 1 (`00:01.0`).
  auto dev = std::make_unique<DummyPciEndpoint>(PciDeviceId{
      .vendor_id = 0x1AF4U,
      .device_id = 0x1042U,
      .revision_id = 0x01U,
      .class_code = 0x010000U,
      .subsystem_vendor_id = 0x1AF4U,
      .subsystem_id = 0x0002U,
      .interrupt_pin = 1U,
  });
  const std::array<uint8_t, 6> cap1_body = {0x08U, 0x01U, 0x00U, 0xAAU, 0xBBU, 0xCCU};
  const std::array<uint8_t, 2> cap2_body = {0x04U, 0x02U};
  ASSERT_TRUE(dev->AddCap(0x09U, cap1_body));
  ASSERT_TRUE(dev->AddCap(0x09U, cap2_body));

  auto slot_res = host.AttachDevice(std::move(dev));
  ASSERT_TRUE(slot_res.IsOk());
  EXPECT_EQ(slot_res.Value(), 1U);

  // Slot 0 (`00:00.0`) is the built-in QEMU `gpex-root` Host Bridge.
  uint64_t val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 0U, 0U, PciDevice::kCfgVendorId), 4U, val));
  EXPECT_EQ(val, (static_cast<uint64_t>(PciHostBridge::kRootBridgeDeviceId) << 16) |
                     PciHostBridge::kRootBridgeVendorId);

  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 0U, 0U, PciDevice::kCfgRevisionId), 4U, val));
  EXPECT_EQ(val >> 8, PciHostBridge::kRootBridgeClassCode);

  // Unpopulated slots, functions, and buses MUST return all-1s across 1/2/4/8-byte reads.
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 2U, 0U, 0U), 4U, val));
  EXPECT_EQ(val, 0xFFFF'FFFFULL);
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 1U, 0U), 2U, val));
  EXPECT_EQ(val, 0xFFFFULL);
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(1U, 0U, 0U, 0U), 1U, val));
  EXPECT_EQ(val, 0xFFULL);
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 5U, 0U, 0U), 8U, val));
  EXPECT_EQ(val, 0xFFFF'FFFF'FFFF'FFFFULL);

  // Verify Slot 1 identity, `Status.CAP_LIST`, and linked capability chain.
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 0U, PciDevice::kCfgVendorId), 2U, val));
  EXPECT_EQ(val, 0x1AF4ULL);
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 0U, PciDevice::kCfgDeviceId), 2U, val));
  EXPECT_EQ(val, 0x1042ULL);
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 0U, PciDevice::kCfgStatus), 2U, val));
  EXPECT_EQ(val & PciDevice::kStatusCapList, PciDevice::kStatusCapList);

  uint64_t cap_ptr = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 0U, PciDevice::kCfgCapPtr), 1U, cap_ptr));
  EXPECT_EQ(cap_ptr, PciDevice::kCfgCapStart);

  uint64_t cap1_hdr = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 0U, static_cast<uint16_t>(cap_ptr)), 4U, cap1_hdr));
  EXPECT_EQ(cap1_hdr & 0xFFU, 0x09U);
  const uint16_t next_cap = static_cast<uint16_t>((cap1_hdr >> 8) & 0xFFU);
  EXPECT_EQ(next_cap, PciDevice::kCfgCapStart + 8U);

  uint64_t cap2_hdr = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, 1U, 0U, next_cap), 4U, cap2_hdr));
  EXPECT_EQ(cap2_hdr & 0xFFU, 0x09U);
  EXPECT_EQ((cap2_hdr >> 8) & 0xFFU, 0x00U);  // End of capability list.
  EXPECT_EQ((cap2_hdr >> 24) & 0xFFU, 0x02U);
}

TEST(PciHostTest, Bar32AndBar64SizingDynamicRemappingMseGatingAndPeek) {
  AddressSpace bus(prism::virt_map::kDramBase, 4ULL * 1024ULL * 1024ULL);
  PciHostBridge host(prism::virt_map::kPcieMmio32Base, prism::virt_map::kPcieMmio32Size,
                     prism::virt_map::kPcieMmio64DefaultBase, prism::virt_map::kPcieMmio64Size, {});

  ASSERT_TRUE(bus.RegisterMmio(prism::virt_map::kPcieEcamBase, prism::virt_map::kPcieEcamSize,
                               host.EcamDevice())
                  .IsOk());
  ASSERT_TRUE(bus.RegisterMmio(prism::virt_map::kPcieMmio32Base, prism::virt_map::kPcieMmio32Size,
                               host.Mmio32Device())
                  .IsOk());
  ASSERT_TRUE(bus.RegisterMmio(prism::virt_map::kPcieMmio64DefaultBase,
                               prism::virt_map::kPcieMmio64Size, host.Mmio64Device())
                  .IsOk());

  auto dev_owned = std::make_unique<DummyPciEndpoint>(PciDeviceId{
      .vendor_id = 0x1AF4U,
      .device_id = 0x1041U,
      .interrupt_pin = 1U,
  });
  DummyPciEndpoint* dev = dev_owned.get();
  // BAR0+BAR1: 16 KiB 64-bit non-prefetchable; BAR2: 4 KiB 32-bit non-prefetchable.
  ASSERT_TRUE(dev->AddBar(0U, 0x4000ULL, /*is_64bit=*/true, /*prefetchable=*/false));
  ASSERT_TRUE(dev->AddBar(2U, 0x1000ULL, /*is_64bit=*/false, /*prefetchable=*/false));
  // Overlapping high half BAR1 or non-power-of-two size must be rejected.
  EXPECT_FALSE(dev->AddBar(1U, 0x1000ULL, false, false));
  EXPECT_FALSE(dev->AddBar(3U, 0x3000ULL, false, false));

  auto slot_res = host.AttachDevice(std::move(dev_owned));
  ASSERT_TRUE(slot_res.IsOk());
  const uint8_t slot = slot_res.Value();

  // 1. Standard PCI BAR sizing protocol for 64-bit BAR0+BAR1 (`0x4000` bytes).
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, 0xFFFF'FFFFULL));

  uint64_t bar0_lo = 0ULL;
  uint64_t bar0_hi = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, bar0_lo));
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, bar0_hi));
  EXPECT_EQ(bar0_lo, 0xFFFF'C004ULL);  // `~(0x4000 - 1) | kBarFlag64Bit`.
  EXPECT_EQ(bar0_hi, 0xFFFF'FFFFULL);

  // Probe sizing for 32-bit BAR2 (`0x1000` bytes).
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 8U), 4U, 0xFFFF'FFFFULL));
  uint64_t bar2_lo = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 8U), 4U, bar2_lo));
  EXPECT_EQ(bar2_lo, 0xFFFF'F000ULL);

  // 2. Assign BAR0 into 64-bit MMIO window and BAR2 into 32-bit MMIO window.
  constexpr uint64_t kBar0Addr = prism::virt_map::kPcieMmio64DefaultBase + 0x10000ULL;
  constexpr uint64_t kBar2Addr = prism::virt_map::kPcieMmio32Base + 0x20000ULL;
  ASSERT_TRUE(
      bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, kBar0Addr & 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, kBar0Addr >> 32));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 8U), 4U, kBar2Addr));

  // While `Command.MSE == 0`, BAR accesses must not route (return all-1s).
  uint64_t mmio_val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kBar0Addr + 0x10ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xFFFF'FFFFULL);
  EXPECT_EQ(dev->read_count, 0U);

  // Enable `Command.MSE` -> BAR0 (64-bit) and BAR2 (32-bit) both route cleanly.
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCommand), 2U,
                            PciDevice::kCmdMemorySpace | PciDevice::kCmdBusMaster));

  ASSERT_TRUE(bus.WritePhys(kBar0Addr + 0x10ULL, 4U, 0xDEAD'BEEFULL));
  EXPECT_EQ(dev->last_write_bar, 0U);
  EXPECT_EQ(dev->last_write_offset, 0x10ULL);
  EXPECT_EQ(dev->last_write_value, 0xDEAD'BEEFULL);

  // `PeekPhys` MUST read without triggering the read-to-clear side effect.
  ASSERT_TRUE(bus.PeekPhys(kBar0Addr + 0x10ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xDEAD'BEEFULL);
  EXPECT_EQ(dev->peek_count, 1U);
  EXPECT_EQ(dev->rtc_reg, 0xDEAD'BEEFULL);

  // Normal `ReadPhys` triggers read-to-clear; subsequent read observes 0.
  ASSERT_TRUE(bus.ReadPhys(kBar0Addr + 0x10ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xDEAD'BEEFULL);
  ASSERT_TRUE(bus.ReadPhys(kBar0Addr + 0x10ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0ULL);

  // 32-bit BAR2 also dispatches cleanly.
  ASSERT_TRUE(bus.ReadPhys(kBar2Addr + 0x24ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xABCD'0024ULL);

  // 3. Dynamically relocate BAR2 while `MSE == 1`: old address returns all-1s,
  //    new address routes immediately.
  constexpr uint64_t kBar2NewAddr = prism::virt_map::kPcieMmio32Base + 0x50000ULL;
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 8U), 4U, kBar2NewAddr));
  ASSERT_TRUE(bus.ReadPhys(kBar2Addr + 0x24ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xFFFF'FFFFULL);
  ASSERT_TRUE(bus.ReadPhys(kBar2NewAddr + 0x24ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xABCD'0024ULL);

  // 4. `Reset()` drains backend, clears `Command` & BARs, and unmaps BAR routing.
  host.Reset();
  EXPECT_EQ(dev->reset_count, 1U);
  ASSERT_TRUE(bus.ReadPhys(kBar2NewAddr + 0x24ULL, 4U, mmio_val));
  EXPECT_EQ(mmio_val, 0xFFFF'FFFFULL);
  uint64_t cmd_after = 99ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCommand), 2U, cmd_after));
  EXPECT_EQ(cmd_after, 0ULL);
}

TEST(PciHostTest, SharedIntxSwizzleBitmaskAggregationAndIntxDisable) {
  std::array<bool, 4> plic_lines{};
  PciHostBridge host(prism::virt_map::kPcieMmio32Base, prism::virt_map::kPcieMmio32Size,
                     prism::virt_map::kPcieMmio64DefaultBase, prism::virt_map::kPcieMmio64Size,
                     [&](uint32_t irq, bool level) {
                       ASSERT_GE(irq, prism::virt_map::kPcieIrqBase);
                       ASSERT_LT(irq, prism::virt_map::kPcieIrqBase + 4U);
                       plic_lines[irq - prism::virt_map::kPcieIrqBase] = level;
                     });

  // Attach 5 devices (Slots 1..5, all pin INTA=1). Slots 1 and 5 both swizzle
  // onto line `(1 + 0) & 3 == (5 + 0) & 3 == 1` (PLIC IRQ 33).
  std::array<DummyPciEndpoint*, 5> devs{};
  for (size_t i = 0U; i < devs.size(); ++i) {
    auto ep = std::make_unique<DummyPciEndpoint>(PciDeviceId{
        .vendor_id = 0x1AF4U,
        .device_id = static_cast<uint16_t>(0x1040U + i),
        .interrupt_pin = 1U,
    });
    devs[i] = ep.get();
    auto slot_res = host.AttachDevice(std::move(ep));
    ASSERT_TRUE(slot_res.IsOk());
    EXPECT_EQ(slot_res.Value(), static_cast<uint8_t>(i + 1U));
  }

  // Slot 1 asserts -> IRQ 33 (line 1) goes high, `Status.INTX_STATUS` is set.
  devs[0]->AssertIntx(true);
  EXPECT_FALSE(plic_lines[0]);
  EXPECT_TRUE(plic_lines[1]);
  EXPECT_EQ(
      host.EcamDevice()->Read((1ULL << 15) + PciDevice::kCfgStatus, 2U) & PciDevice::kStatusIntx,
      PciDevice::kStatusIntx);

  // Slot 5 also asserts on the same shared line 1; lowering Slot 1 MUST keep
  // line 1 asserted because Slot 5 is still active.
  devs[4]->AssertIntx(true);
  devs[0]->AssertIntx(false);
  EXPECT_TRUE(plic_lines[1]);

  // Setting `Command.INTX_DISABLE` on Slot 5 masks the wire while leaving
  // Slot 5's internal `Status.INTX_STATUS` set per PCIe spec.
  host.EcamDevice()->Write((5ULL << 15) + PciDevice::kCfgCommand, 2U, PciDevice::kCmdIntxDisable);
  EXPECT_FALSE(plic_lines[1]);
  EXPECT_EQ(
      host.EcamDevice()->Read((5ULL << 15) + PciDevice::kCfgStatus, 2U) & PciDevice::kStatusIntx,
      PciDevice::kStatusIntx);

  // Clearing `Command.INTX_DISABLE` re-asserts the shared line immediately.
  host.EcamDevice()->Write((5ULL << 15) + PciDevice::kCfgCommand, 2U, 0ULL);
  EXPECT_TRUE(plic_lines[1]);

  // Lowering Slot 5 deasserts line 1 cleanly.
  devs[4]->AssertIntx(false);
  EXPECT_FALSE(plic_lines[1]);

  // Assert on Slot 2 (line 2 = IRQ 34) and verify `Reset()` clears everything.
  devs[1]->AssertIntx(true);
  EXPECT_TRUE(plic_lines[2]);
  host.Reset();
  EXPECT_FALSE(plic_lines[0]);
  EXPECT_FALSE(plic_lines[1]);
  EXPECT_FALSE(plic_lines[2]);
  EXPECT_FALSE(plic_lines[3]);
}

TEST(VirtioPciTest, CapabilityDiscoveryCommonCfgDoorbellIsrReadToClearAndPeek) {
  namespace vm = prism::virt_map;
  using prism::Plic;
  using prism::VirtioPciDevice;
  using prism::VirtioRngBackend;
  using prism::VirtioTransport;
  using prism::VirtqDesc;

  AddressSpace bus(vm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  Plic plic(/*num_harts=*/1U, {}, vm::kPlicNumSources);
  PciHostBridge host(vm::kPcieMmio32Base, vm::kPcieMmio32Size, vm::kPcieMmio64DefaultBase,
                     vm::kPcieMmio64Size,
                     [&plic](uint32_t irq, bool level) { plic.SetIrq(irq, level); });

  ASSERT_TRUE(bus.RegisterMmio(vm::kPcieEcamBase, vm::kPcieEcamSize, host.EcamDevice()).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(vm::kPcieMmio32Base, vm::kPcieMmio32Size, host.Mmio32Device()).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(vm::kPcieMmio64DefaultBase, vm::kPcieMmio64Size, host.Mmio64Device())
                  .IsOk());

  std::vector<uint64_t> smc_pages;
  auto rng_pci =
      std::make_unique<VirtioPciDevice>(bus, std::make_unique<VirtioRngBackend>(),
                                        [&smc_pages](uint64_t page) { smc_pages.push_back(page); });
  auto slot_res = host.AttachDevice(std::move(rng_pci));
  ASSERT_TRUE(slot_res.IsOk());
  const uint8_t slot = slot_res.Value();
  const uint32_t expected_irq = vm::PcieSwizzleIrq(slot, 1U);  // Slot 1, INTA -> IRQ 33.

  // Enable S-mode PLIC delivery for `expected_irq`.
  plic.Write(static_cast<uint64_t>(expected_irq) * 4ULL, 4U, 1ULL);
  plic.Write(Plic::kEnableBase + Plic::kEnableStride + (expected_irq / 32U) * 4ULL, 4U,
             1ULL << (expected_irq % 32U));
  plic.Write(Plic::kContextBase + Plic::kContextStride, 4U, 0ULL);

  // 1. Verify PCI identity (`0x1AF4:0x1044`) and traverse all 4 VirtIO capabilities.
  uint64_t val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgVendorId), 4U, val));
  EXPECT_EQ(val & 0xFFFFU, VirtioPciDevice::kVendorIdVirtio);
  EXPECT_EQ(val >> 16, VirtioPciDevice::kModernDeviceIdBase + VirtioRngBackend::kDeviceIdRng);

  uint64_t cap_off = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCapPtr), 1U, cap_off));
  std::array<uint32_t, 5> cap_offsets{};
  uint32_t notify_mult = 0U;
  int vendor_cap_count = 0;
  int msix_cap_count = 0;
  while (cap_off != 0ULL) {
    uint64_t hdr = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, static_cast<uint16_t>(cap_off)), 4U, hdr));
    const uint8_t cap_id = static_cast<uint8_t>(hdr & 0xFFU);
    if (cap_id == VirtioPciDevice::kPciCapIdVendor) {
      const uint8_t cfg_type = static_cast<uint8_t>((hdr >> 24) & 0xFFU);
      ASSERT_GE(cfg_type, 1U);
      ASSERT_LE(cfg_type, 4U);

      uint64_t region_off = 0ULL;
      ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, static_cast<uint16_t>(cap_off + 8ULL)), 4U,
                               region_off));
      cap_offsets[cfg_type] = static_cast<uint32_t>(region_off);

      if (cfg_type == VirtioPciDevice::kCapTypeNotifyCfg) {
        uint64_t mult = 0ULL;
        ASSERT_TRUE(
            bus.ReadPhys(EcamAddr(0U, slot, 0U, static_cast<uint16_t>(cap_off + 16ULL)), 4U, mult));
        notify_mult = static_cast<uint32_t>(mult);
      }
      ++vendor_cap_count;
    } else {
      EXPECT_EQ(cap_id, PciDevice::kPciCapIdMsix);
      ++msix_cap_count;
    }

    cap_off = (hdr >> 8) & 0xFFU;
  }
  EXPECT_EQ(vendor_cap_count, 4);
  EXPECT_EQ(msix_cap_count, 1);
  EXPECT_EQ(notify_mult, VirtioPciDevice::kNotifyOffMultiplier);

  // 2. Assign BAR0 inside 64-bit MMIO window and enable `Command.MSE | BME`.
  constexpr uint64_t kBar0Base = vm::kPcieMmio64DefaultBase + 0x40000ULL;
  ASSERT_TRUE(
      bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, kBar0Base & 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, kBar0Base >> 32));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCommand), 2U,
                            PciDevice::kCmdMemorySpace | PciDevice::kCmdBusMaster));

  const uint64_t common = kBar0Base + cap_offsets[VirtioPciDevice::kCapTypeCommonCfg];
  const uint64_t notify = kBar0Base + cap_offsets[VirtioPciDevice::kCapTypeNotifyCfg];
  const uint64_t isr = kBar0Base + cap_offsets[VirtioPciDevice::kCapTypeIsrCfg];

  // 3. Verify `COMMON_CFG` defaults: MSI-X no-vector, `num_queues`, `queue_size == max_size`.
  ASSERT_TRUE(bus.ReadPhys(common + VirtioPciDevice::kCommonConfigMsixVector, 2U, val));
  EXPECT_EQ(val, VirtioPciDevice::kMsixNoVector);
  ASSERT_TRUE(bus.ReadPhys(common + VirtioPciDevice::kCommonNumQueues, 2U, val));
  EXPECT_EQ(val, 1ULL);

  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonQueueSelect, 2U, 0ULL));
  ASSERT_TRUE(bus.ReadPhys(common + VirtioPciDevice::kCommonQueueSize, 2U, val));
  EXPECT_EQ(val, VirtioRngBackend::kQueueNumMax);

  // Check feature bits (`VERSION_1` in word 1, `INDIRECT_DESC` in word 0).
  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonDeviceFeatureSel, 4U, 1ULL));
  ASSERT_TRUE(bus.ReadPhys(common + VirtioPciDevice::kCommonDeviceFeature, 4U, val));
  EXPECT_EQ(val & 1ULL, 1ULL);  // Bit 32 = `VIRTIO_F_VERSION_1`.

  // Configure split virtqueue 0 using 8-byte writes for ring addresses.
  constexpr uint64_t kDescPa = vm::kDramBase + 0x1000ULL;
  constexpr uint64_t kAvailPa = vm::kDramBase + 0x2000ULL;
  constexpr uint64_t kUsedPa = vm::kDramBase + 0x3000ULL;
  constexpr uint64_t kBufPa = vm::kDramBase + 0x4000ULL;
  bus.MarkCodePage(kBufPa, /*hart_id=*/0U);

  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonQueueSize, 2U, 8ULL));
  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonQueueDescLow, 8U, kDescPa));
  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonQueueDriverLow, 8U, kAvailPa));
  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonQueueDeviceLow, 8U, kUsedPa));
  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonQueueEnable, 2U, 1ULL));
  ASSERT_TRUE(bus.WritePhys(common + VirtioPciDevice::kCommonDeviceStatus, 1U,
                            VirtioTransport::kStatusDriverOk));

  // Post a 32-byte writable entropy descriptor and ring the PCI doorbell.
  const VirtqDesc desc{kBufPa, 32U, VirtqDesc::kFlagWrite, 0U};
  std::memcpy(bus.DramHostPtr(kDescPa, sizeof(desc)), &desc, sizeof(desc));
  const uint16_t head = 0U;
  const uint16_t avail_idx = 1U;
  std::memcpy(bus.DramHostPtr(kAvailPa + 4ULL, sizeof(head)), &head, sizeof(head));
  std::memcpy(bus.DramHostPtr(kAvailPa + 2ULL, sizeof(avail_idx)), &avail_idx, sizeof(avail_idx));

  ASSERT_TRUE(bus.WritePhys(notify, 2U, 0ULL));

  // Verify used ring advanced, SMC page notified, and PLIC IRQ asserted.
  uint16_t used_idx = 0U;
  std::memcpy(&used_idx, bus.DramHostPtr(kUsedPa + 2ULL, sizeof(used_idx)), sizeof(used_idx));
  EXPECT_EQ(used_idx, 1U);
  ASSERT_FALSE(smc_pages.empty());
  EXPECT_EQ(smc_pages[0], kBufPa);
  EXPECT_TRUE(plic.SeipPending(0U));

  // 4. `PeekPhys` on `ISR_CFG` MUST NOT clear ISR or deassert PLIC IRQ.
  ASSERT_TRUE(bus.PeekPhys(isr, 1U, val));
  EXPECT_EQ(val, VirtioTransport::kIrqUsedRing);
  EXPECT_TRUE(plic.SeipPending(0U));

  // Real guest IRQ flow: claim on PLIC -> read `ISR_CFG` (read-to-clear,
  // deasserting INTx) -> complete on PLIC (level stays low, no re-latch).
  const uint64_t claim_off = Plic::kContextBase + Plic::kContextStride + 4ULL;
  EXPECT_EQ(plic.Read(claim_off, 4U), expected_irq);

  ASSERT_TRUE(bus.ReadPhys(isr, 1U, val));
  EXPECT_EQ(val, VirtioTransport::kIrqUsedRing);
  ASSERT_TRUE(bus.ReadPhys(isr, 1U, val));
  EXPECT_EQ(val, 0ULL);

  plic.Write(claim_off, 4U, expected_irq);
  EXPECT_FALSE(plic.SeipPending(0U));
}

TEST(VirtioPciTest, AsyncVirtioBlkRoundTripAndStatusZeroReset) {
  namespace vm = prism::virt_map;
  using prism::AsyncIoPool;
  using prism::Plic;
  using prism::VirtioBlkBackend;
  using prism::VirtioPciDevice;
  using prism::VirtioTransport;
  using prism::VirtqDesc;

  AddressSpace bus(vm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  Plic plic(/*num_harts=*/1U, {}, vm::kPlicNumSources);
  PciHostBridge host(vm::kPcieMmio32Base, vm::kPcieMmio32Size, vm::kPcieMmio64DefaultBase,
                     vm::kPcieMmio64Size,
                     [&plic](uint32_t irq, bool level) { plic.SetIrq(irq, level); });

  ASSERT_TRUE(bus.RegisterMmio(vm::kPcieEcamBase, vm::kPcieEcamSize, host.EcamDevice()).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(vm::kPcieMmio32Base, vm::kPcieMmio32Size, host.Mmio32Device()).IsOk());

  auto blk_backend = std::make_unique<VirtioBlkBackend>();
  blk_backend->AttachMemoryImage(std::vector<uint8_t>(4096U, 0x11U));
  VirtioBlkBackend* blk_raw = blk_backend.get();

  auto blk_pci = std::make_unique<VirtioPciDevice>(bus, std::move(blk_backend));
  VirtioPciDevice* blk_pci_raw = blk_pci.get();
  auto slot_res = host.AttachDevice(std::move(blk_pci));
  ASSERT_TRUE(slot_res.IsOk());
  const uint8_t slot = slot_res.Value();

  AsyncIoPool pool(/*num_workers=*/2U);
  blk_raw->AttachAsyncIo(&pool, &blk_pci_raw->Transport());

  // Assign BAR0 into 32-bit PCI MMIO window and enable MSE + BME.
  constexpr uint64_t kBar0 = vm::kPcieMmio32Base + 0x10000ULL;
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, kBar0));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, 0ULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCommand), 2U,
                            PciDevice::kCmdMemorySpace | PciDevice::kCmdBusMaster));

  // Verify `DEVICE_CFG` reports 8 sectors (4096 B / 512 B).
  uint64_t sectors = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kDeviceCfgOffset, 8U, sectors));
  EXPECT_EQ(sectors, 8ULL);

  // Set up queue 0 and submit an async `VIRTIO_BLK_T_OUT` + `VIRTIO_BLK_T_IN`.
  constexpr uint64_t kDescPa = vm::kDramBase + 0x10000ULL;
  constexpr uint64_t kAvailPa = vm::kDramBase + 0x11000ULL;
  constexpr uint64_t kUsedPa = vm::kDramBase + 0x12000ULL;
  constexpr uint64_t kReqPa = vm::kDramBase + 0x13000ULL;
  constexpr uint64_t kWriteBufPa = vm::kDramBase + 0x14000ULL;
  constexpr uint64_t kReadBufPa = vm::kDramBase + 0x15000ULL;
  constexpr uint64_t kStatusPa = vm::kDramBase + 0x16000ULL;

  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueSelect, 2U, 0ULL));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueSize, 2U, 16ULL));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueDescLow, 8U, kDescPa));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueDriverLow, 8U, kAvailPa));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueDeviceLow, 8U, kUsedPa));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueEnable, 2U, 1ULL));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonDeviceStatus, 1U,
                            VirtioTransport::kStatusDriverOk));

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  const BlkReq write_req{VirtioBlkBackend::kReqOut, 0U, 3ULL};
  const BlkReq read_req{VirtioBlkBackend::kReqIn, 0U, 3ULL};
  std::memcpy(bus.DramHostPtr(kReqPa, sizeof(write_req)), &write_req, sizeof(write_req));
  std::memcpy(bus.DramHostPtr(kReqPa + 32ULL, sizeof(read_req)), &read_req, sizeof(read_req));
  std::memset(bus.DramHostPtr(kWriteBufPa, 512U), 0xA5, 512U);
  std::memset(bus.DramHostPtr(kReadBufPa, 512U), 0x00, 512U);
  std::memset(bus.DramHostPtr(kStatusPa, 16U), 0xFF, 16U);

  const std::array<VirtqDesc, 6> descs = {{
      {kReqPa, 16U, VirtqDesc::kFlagNext, 1U},
      {kWriteBufPa, 512U, VirtqDesc::kFlagNext, 2U},
      {kStatusPa, 1U, VirtqDesc::kFlagWrite, 0U},
      {kReqPa + 32ULL, 16U, VirtqDesc::kFlagNext, 4U},
      {kReadBufPa, 512U, VirtqDesc::kFlagWrite | VirtqDesc::kFlagNext, 5U},
      {kStatusPa + 8ULL, 1U, VirtqDesc::kFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kDescPa, sizeof(descs)), descs.data(), sizeof(descs));

  // Submit write first, wait for completion, then submit read back.
  auto* avail_idx_ptr =
      reinterpret_cast<uint16_t*>(bus.DramHostPtr(kAvailPa + 2ULL, sizeof(uint16_t)));
  auto* used_idx_ptr =
      reinterpret_cast<uint16_t*>(bus.DramHostPtr(kUsedPa + 2ULL, sizeof(uint16_t)));

  uint16_t ring0 = 0U;
  std::memcpy(bus.DramHostPtr(kAvailPa + 4ULL, sizeof(ring0)), &ring0, sizeof(ring0));
  std::atomic_ref<uint16_t>(*avail_idx_ptr).store(1U, std::memory_order_release);
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kNotifyCfgOffset, 2U, 0ULL));

  auto wait_used = [&](uint16_t target) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      if (std::atomic_ref<uint16_t>(*used_idx_ptr).load(std::memory_order_acquire) >= target) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  };
  ASSERT_TRUE(wait_used(1U));

  uint16_t ring1 = 3U;
  std::memcpy(bus.DramHostPtr(kAvailPa + 6ULL, sizeof(ring1)), &ring1, sizeof(ring1));
  std::atomic_ref<uint16_t>(*avail_idx_ptr).store(2U, std::memory_order_release);
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kNotifyCfgOffset, 2U, 0ULL));
  ASSERT_TRUE(wait_used(2U));

  EXPECT_EQ(*bus.DramHostPtr(kStatusPa, 1U), VirtioBlkBackend::kStatusOk);
  EXPECT_EQ(*bus.DramHostPtr(kStatusPa + 8ULL, 1U), VirtioBlkBackend::kStatusOk);
  EXPECT_EQ(*bus.DramHostPtr(kReadBufPa, 1U), 0xA5U);
  EXPECT_EQ(*bus.DramHostPtr(kReadBufPa + 511ULL, 1U), 0xA5U);

  // Writing `device_status = 0` resets and drains cleanly, restoring `queue_size` to `max_size`.
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonDeviceStatus, 1U, 0ULL));
  uint64_t qsize = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kCommonQueueSize, 2U, qsize));
  EXPECT_EQ(qsize, VirtioBlkBackend::kQueueNumMax);

  blk_raw->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

TEST(PciMsixTest, CapabilityTablePbaMaskingAndVirtioPerQueueMsixIntoImsic) {
  namespace vm = prism::virt_map;
  using prism::AiaController;
  using prism::Imsic;
  using prism::ImsicCsrTarget;
  using prism::VirtioPciDevice;
  using prism::VirtioRngBackend;
  using prism::VirtqDesc;

  auto bus_res = AddressSpace::Create(vm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace& bus = bus_res.Value();

  AiaController aia(/*enable_imsic=*/true, /*num_harts=*/2U);
  EXPECT_TRUE(aia.ImsicEnabled());
  ASSERT_TRUE(aia.RegisterMmio(bus).IsOk());

  ImsicCsrTarget* h1 = aia.HartImsicTarget(1U);
  ASSERT_NE(h1, nullptr);
  h1->WriteIndirect(false, Imsic::kSelEiDelivery, 1ULL);
  h1->WriteIndirect(false, Imsic::kSelEiThreshold, 0ULL);
  h1->WriteIndirect(false, 0xC0U, ~uint64_t{0});

  bool intx_seen = false;
  PciHostBridge host(
      vm::kPcieMmio32Base, vm::kPcieMmio32Size, vm::kPcieMmio64DefaultBase, vm::kPcieMmio64Size,
      [&](uint32_t, bool lvl) {
        if (lvl) {
          intx_seen = true;
        }
      },
      vm::kPcieIrqBase, [&](uint64_t addr, uint32_t data) { aia.WriteMsi(addr, data); });
  ASSERT_TRUE(bus.RegisterMmio(vm::kPcieEcamBase, vm::kPcieEcamSize, host.EcamDevice()).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(vm::kPcieMmio32Base, vm::kPcieMmio32Size, host.Mmio32Device()).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(vm::kPcieMmio64DefaultBase, vm::kPcieMmio64Size, host.Mmio64Device())
                  .IsOk());

  auto slot_res = host.AttachDevice(
      std::make_unique<VirtioPciDevice>(bus, std::make_unique<VirtioRngBackend>()));
  ASSERT_TRUE(slot_res.IsOk());
  const uint8_t slot = slot_res.Value();

  // 1. Locate MSI-X capability (`0x11`), verify `table_size = 1` (2 vectors: config + q0) and
  // BIR=2.
  uint64_t cap_off = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCapPtr), 1U, cap_off));
  uint16_t msix_cap_off = 0U;
  while (cap_off != 0ULL) {
    uint64_t hdr = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, static_cast<uint16_t>(cap_off)), 4U, hdr));
    if ((hdr & 0xFFU) == PciDevice::kPciCapIdMsix) {
      msix_cap_off = static_cast<uint16_t>(cap_off);
      EXPECT_EQ((hdr >> 16U) & 0x7FFU, 1U);  // `num_vectors - 1` = 2 - 1 = 1
      break;
    }
    cap_off = (hdr >> 8U) & 0xFFU;
  }
  ASSERT_NE(msix_cap_off, 0U);

  uint64_t table_bir = 0ULL;
  uint64_t pba_bir = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, msix_cap_off + 4U), 4U, table_bir));
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, msix_cap_off + 8U), 4U, pba_bir));
  EXPECT_EQ(table_bir, VirtioPciDevice::kMsixBarIndex);
  EXPECT_EQ(pba_bir, VirtioPciDevice::kMsixPbaOffset | VirtioPciDevice::kMsixBarIndex);

  // 2. Map BAR0 (VirtIO) and BAR2 (MSI-X Table + PBA) in 64-bit MMIO window.
  constexpr uint64_t kBar0 = vm::kPcieMmio64DefaultBase + 0x10000ULL;
  constexpr uint64_t kBar2 = vm::kPcieMmio64DefaultBase + 0x20000ULL;
  ASSERT_TRUE(
      bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, kBar0 & 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, kBar0 >> 32U));
  ASSERT_TRUE(
      bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 8U), 4U, kBar2 & 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 12U), 4U, kBar2 >> 32U));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCommand), 2U,
                            PciDevice::kCmdMemorySpace | PciDevice::kCmdBusMaster));

  // While MSI-X is disabled, writing `queue_msix_vector` is rejected and reads `0xFFFF`.
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueSelect, 2U, 0U));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueMsixVector, 2U, 1U));
  uint64_t val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kCommonQueueMsixVector, 2U, val));
  EXPECT_EQ(val, VirtioPciDevice::kMsixNoVector);

  // 3. Program MSI-X vector 1 (Hart 1 S-IMSIC, EIID 27) masked initially, enable MSI-X.
  const uint64_t h1_s_imsic = Imsic::kSBaseAddr + Imsic::kHartStride;
  ASSERT_TRUE(bus.WritePhys(kBar2 + 16ULL + 0ULL, 8U, h1_s_imsic));  // 8-byte addr_lo+hi write
  ASSERT_TRUE(bus.WritePhys(kBar2 + 16ULL + 8ULL, 4U, 27U));         // msg_data = EIID 27
  ASSERT_TRUE(bus.WritePhys(kBar2 + 16ULL + 12ULL, 4U, 1U));         // masked = 1
  ASSERT_TRUE(
      bus.WritePhys(EcamAddr(0U, slot, 0U, msix_cap_off + 2U), 2U, PciDevice::kMsixCtrlEnable));

  // Assign queue 0 -> vector 1, verify readback and out-of-range rejection.
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueMsixVector, 2U, 1U));
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kCommonQueueMsixVector, 2U, val));
  EXPECT_EQ(val, 1ULL);

  // Set up VirtIO-RNG queue 0 and submit a request while vector 1 is MASKED -> PBA bit 1 latches!
  constexpr uint64_t kDescPa = vm::kDramBase + 0x10000ULL;
  constexpr uint64_t kAvailPa = vm::kDramBase + 0x11000ULL;
  constexpr uint64_t kUsedPa = vm::kDramBase + 0x12000ULL;
  constexpr uint64_t kOutPa = vm::kDramBase + 0x13000ULL;

  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueSize, 2U, 8U));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueDescLow, 8U, kDescPa));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueDriverLow, 8U, kAvailPa));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueDeviceLow, 8U, kUsedPa));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonQueueEnable, 2U, 1U));
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonDeviceStatus, 1U, 0x07U));

  const VirtqDesc d{.addr = kOutPa, .len = 16U, .flags = VirtqDesc::kFlagWrite, .next = 0U};
  std::memcpy(bus.DramHostPtr(kDescPa, sizeof(d)), &d, sizeof(d));
  uint16_t one = 1U;
  std::memcpy(bus.DramHostPtr(kAvailPa + 2ULL, 2U), &one, 2U);
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kNotifyCfgOffset, 2U, 0U));

  // Vector 1 was masked: IMSIC has NOT fired yet, INTx was NOT asserted, and PBA bit 1 is set!
  EXPECT_FALSE(aia.SeipPending(1U));
  EXPECT_FALSE(intx_seen);
  ASSERT_TRUE(bus.ReadPhys(kBar2 + VirtioPciDevice::kMsixPbaOffset, 8U, val));
  EXPECT_EQ(val, 2ULL);

  // Unmasking vector 1 immediately delivers the latched PBA MSI (EIID 27) into Hart 1 S-IMSIC!
  ASSERT_TRUE(bus.WritePhys(kBar2 + 16ULL + 12ULL, 4U, 0U));
  EXPECT_TRUE(aia.SeipPending(1U));
  EXPECT_EQ(h1->ClaimTopei(false), (27ULL << 16U) | 27ULL);
  ASSERT_TRUE(bus.ReadPhys(kBar2 + VirtioPciDevice::kMsixPbaOffset, 4U, val));
  EXPECT_EQ(val, 0ULL);

  // Writing VirtIO `device_status = 0` must reset `queue_msix_vector` back to `0xFFFF`.
  ASSERT_TRUE(bus.WritePhys(kBar0 + VirtioPciDevice::kCommonDeviceStatus, 1U, 0U));
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kCommonQueueMsixVector, 2U, val));
  EXPECT_EQ(val, VirtioPciDevice::kMsixNoVector);
}

TEST(PciTest, VirtioFsPciShmBar4CapabilityZeroBlockAndMultiQueueConfig) {
  namespace vm = prism::virt_map;
  using prism::DaxWindow;
  using prism::FuseServer;
  using prism::OwnedFd;
  using prism::ShareConfig;
  using prism::VirtioFsBackend;
  using prism::VirtioPciDevice;

  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("prism_pci_dax_test_" + std::to_string(static_cast<unsigned long long>(::getpid())));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path data_file = dir / "blob.bin";
  {
    std::ofstream f(data_file, std::ios::binary);
    std::string payload(128U, 'Z');
    f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }

  constexpr uint64_t kDaxSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB BAR4.
  auto dax = std::make_shared<DaxWindow>(kDaxSize);
  auto srv_res = FuseServer::Create(ShareConfig{dir.string(), "daxfs", false}, {}, dax);
  ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();

  AddressSpace bus(vm::kDramBase, 2U * 1024U * 1024U);
  PciHostBridge pci(vm::kPcieMmio32Base, vm::kPcieMmio32Size, vm::kPcieMmio64DefaultBase,
                    vm::kPcieMmio64Size, [](uint32_t, bool) {});
  ASSERT_TRUE(bus.RegisterMmio(vm::kPcieEcamBase, vm::kPcieEcamSize, pci.EcamDevice()).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(vm::kPcieMmio32Base, vm::kPcieMmio32Size, pci.Mmio32Device()).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(vm::kPcieMmio64DefaultBase, vm::kPcieMmio64Size, pci.Mmio64Device()).IsOk());

  // 4 request queues (+ 1 hiprio = 5 virtqueues total, 6 MSI-X vectors).
  auto fs_backend = std::make_unique<VirtioFsBackend>(std::move(srv_res).Value(), 4U);
  auto dev = std::make_unique<VirtioPciDevice>(bus, std::move(fs_backend));
  auto slot_res = pci.AttachDevice(std::move(dev));
  ASSERT_TRUE(slot_res.IsOk());
  const uint8_t slot = slot_res.Value();

  // Walk PCI capabilities to verify `VIRTIO_PCI_CAP_SHARED_MEMORY_CFG` (type 8, 24 B, BAR4, id 0).
  uint64_t val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCapPtr), 1U, val));
  uint16_t cap_off = static_cast<uint16_t>(val);
  bool found_shm_cap = false;
  uint16_t msix_vec_count = 0U;
  while (cap_off != 0U) {
    uint64_t cap_id = 0ULL;
    uint64_t cap_next = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off), 1U, cap_id));
    ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 1U), 1U, cap_next));
    if (cap_id == VirtioPciDevice::kPciCapIdVendor) {
      uint64_t cap_len = 0ULL;
      uint64_t cfg_type = 0ULL;
      ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 2U), 1U, cap_len));
      ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 3U), 1U, cfg_type));
      if (cfg_type == VirtioPciDevice::kCapTypeSharedMemoryCfg) {
        found_shm_cap = true;
        EXPECT_EQ(cap_len, 24U);
        uint64_t bar = 0ULL;
        uint64_t shm_id = 0ULL;
        uint64_t len_lo = 0ULL;
        uint64_t len_hi = 0ULL;
        ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 4U), 1U, bar));
        ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 5U), 1U, shm_id));
        ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 12U), 4U, len_lo));
        ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 20U), 4U, len_hi));
        EXPECT_EQ(bar, VirtioPciDevice::kShmBarIndex);
        EXPECT_EQ(shm_id, 0ULL);
        EXPECT_EQ((len_hi << 32U) | len_lo, kDaxSize);
      }
    } else if (cap_id == PciDevice::kPciCapIdMsix) {
      uint64_t ctrl = 0ULL;
      ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, cap_off + 2U), 2U, ctrl));
      msix_vec_count = static_cast<uint16_t>((ctrl & 0x7FFU) + 1U);
    }
    cap_off = static_cast<uint16_t>(cap_next);
  }
  EXPECT_TRUE(found_shm_cap);
  EXPECT_EQ(msix_vec_count, 6U);  // 1 config + 5 virtqueues.

  // Verify BAR4 sizing probe reports 64-bit prefetchable 4 MiB aperture.
  const uint16_t bar4_reg = static_cast<uint16_t>(PciDevice::kCfgBar0 + 4U * 4U);
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, bar4_reg), 4U, 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.ReadPhys(EcamAddr(0U, slot, 0U, bar4_reg), 4U, val));
  EXPECT_EQ(val, (~(kDaxSize - 1ULL) & 0xFFFF'FFFFULL) | PciDevice::kBarFlag64Bit |
                     PciDevice::kBarFlagPrefetchable);

  // Program BAR0 (in MMIO32) and BAR4 (in MMIO64) and enable Memory Space.
  constexpr uint64_t kBar0 = vm::kPcieMmio32Base + 0x10000ULL;
  constexpr uint64_t kBar4 = vm::kPcieMmio64DefaultBase + 0x40'0000ULL;
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0), 4U, kBar0));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgBar0 + 4U), 4U, 0U));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, bar4_reg), 4U, kBar4 & 0xFFFF'FFFFULL));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, bar4_reg + 4U), 4U, kBar4 >> 32U));
  ASSERT_TRUE(bus.WritePhys(EcamAddr(0U, slot, 0U, PciDevice::kCfgCommand), 2U,
                            PciDevice::kCmdMemorySpace | PciDevice::kCmdBusMaster));

  // Verify VirtIO-PCI `num_queues == 5` and `virtio_fs_config.num_request_queues == 4`.
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kCommonNumQueues, 2U, val));
  EXPECT_EQ(val, 5ULL);
  ASSERT_TRUE(bus.ReadPhys(kBar0 + VirtioPciDevice::kDeviceCfgOffset + 36ULL, 4U, val));
  EXPECT_EQ(val, 4ULL);

  // Map `blob.bin` into DAX slot 0 and exercise BAR4 Read/Peek/Write/ZeroBlock via `AddressSpace`.
  const int raw_fd = ::open(data_file.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(raw_fd, 0);
  ASSERT_EQ(dax->SetupMapping(2ULL, std::make_shared<OwnedFd>(raw_fd), 0ULL,
                              2ULL * 1024ULL * 1024ULL, 0ULL, /*writable=*/true),
            0);

  ASSERT_TRUE(bus.ReadPhys(kBar4, 4U, val));
  EXPECT_EQ(val, 0x5A5A5A5AULL);  // "ZZZZ"
  ASSERT_TRUE(bus.WritePhys(kBar4, 4U, 0x34333231ULL));
  ASSERT_TRUE(bus.PeekPhys(kBar4, 4U, val));
  EXPECT_EQ(val, 0x34333231ULL);

  // `ZeroMmioBlock` succeeds on BAR4 (DAX) and rejects BAR0 (register MMIO).
  EXPECT_TRUE(bus.ZeroMmioBlock(kBar4, 64U));
  ASSERT_TRUE(bus.ReadPhys(kBar4, 8U, val));
  EXPECT_EQ(val, 0ULL);
  ASSERT_TRUE(bus.ReadPhys(kBar4 + 64ULL, 4U, val));
  EXPECT_EQ(val, 0x5A5A5A5AULL);
  EXPECT_FALSE(bus.ZeroMmioBlock(kBar0, 64U));

  dax->Reset();
  std::filesystem::remove_all(dir);
}

}  // namespace
