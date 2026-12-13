// =============================================================================
// tests/unit/test_pci.cpp — PCIe ECAM Host Bridge, BAR Routing & VirtIO-PCI Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/virt_map.hpp"
#include "mmu/address_space.hpp"
#include "pci/pci_device.hpp"
#include "pci/pci_host.hpp"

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

}  // namespace
