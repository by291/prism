#pragma once

// =============================================================================
// tests/unit/devices_test_helpers.hpp — Shared Device, MMIO & VirtIO Test Helpers
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

#include "core/mmu/address_space.hpp"
#include "core/types.hpp"
#include "hw/intc/clint.hpp"
#include "hw/intc/plic.hpp"
#include "hw/virtio/virtio_blk.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace prism::test_devices {

using prism::AddressSpace;
using prism::Clint;
using prism::kPageMask;
using prism::kPageSize;
using prism::Plic;
using prism::VirtioBlkBackend;
using prism::VirtioDeviceBackend;
using prism::VirtioMmioDevice;
using prism::VirtioTransportAccess;
using prism::VirtqChain;
using prism::VirtqDesc;
using prism::VirtqueueConfig;

// QEMU `virt` PLIC register offsets used by `xv6-riscv` (`kernel/plic.c`).
inline constexpr uint64_t kPlicPendingBase = 0x001000ULL;
inline constexpr uint64_t kPlicMEnableBase = 0x002000ULL;
inline constexpr uint64_t kPlicSEnableBase = 0x002080ULL;
inline constexpr uint64_t kPlicMThreshold = 0x200000ULL;
inline constexpr uint64_t kPlicMClaim = 0x200004ULL;
inline constexpr uint64_t kPlicSThreshold = 0x201000ULL;
inline constexpr uint64_t kPlicSClaim = 0x201004ULL;

// VirtIO-MMIO v2 offsets & constants (`xv6-riscv` `kernel/virtio.h`).
inline constexpr uint64_t kVirtioMagicValue = 0x000ULL;
inline constexpr uint64_t kVirtioVersion = 0x004ULL;
inline constexpr uint64_t kVirtioDeviceId = 0x008ULL;
inline constexpr uint64_t kVirtioVendorId = 0x00CULL;
inline constexpr uint64_t kVirtioDeviceFeatures = 0x010ULL;
inline constexpr uint64_t kVirtioDeviceFeaturesSel = 0x014ULL;
inline constexpr uint64_t kVirtioDriverFeatures = 0x020ULL;
inline constexpr uint64_t kVirtioDriverFeaturesSel = 0x024ULL;
inline constexpr uint64_t kVirtioQueueSel = 0x030ULL;
inline constexpr uint64_t kVirtioQueueNumMax = 0x034ULL;
inline constexpr uint64_t kVirtioQueueNum = 0x038ULL;
inline constexpr uint64_t kVirtioQueueReady = 0x044ULL;
inline constexpr uint64_t kVirtioQueueNotify = 0x050ULL;
inline constexpr uint64_t kVirtioInterruptStatus = 0x060ULL;
inline constexpr uint64_t kVirtioInterruptAck = 0x064ULL;
inline constexpr uint64_t kVirtioStatus = 0x070ULL;
inline constexpr uint64_t kVirtioQueueDescLow = 0x080ULL;
inline constexpr uint64_t kVirtioQueueDescHigh = 0x084ULL;
inline constexpr uint64_t kVirtioQueueDriverLow = 0x090ULL;
inline constexpr uint64_t kVirtioQueueDriverHigh = 0x094ULL;
inline constexpr uint64_t kVirtioQueueDeviceLow = 0x0A0ULL;
inline constexpr uint64_t kVirtioQueueDeviceHigh = 0x0A4ULL;
inline constexpr uint64_t kVirtioConfigGen = 0x0FCULL;
inline constexpr uint64_t kVirtioConfigCapacity = 0x100ULL;

inline constexpr uint32_t kVirtioStatusAcknowledge = 1U;
inline constexpr uint32_t kVirtioStatusDriver = 2U;
inline constexpr uint32_t kVirtioStatusDriverOk = 4U;
inline constexpr uint32_t kVirtioStatusFeaturesOk = 8U;

inline constexpr uint16_t kVirtqDescFlagNext = 1U;
inline constexpr uint16_t kVirtqDescFlagWrite = 2U;
inline constexpr uint16_t kVirtqDescFlagIndirect = 4U;

inline constexpr uint32_t kVirtioBlkTIn = 0U;
inline constexpr uint32_t kVirtioBlkTOut = 1U;
inline constexpr uint32_t kVirtioBlkTFlush = 4U;

inline constexpr uint8_t kVirtioBlkSOk = 0U;
inline constexpr uint8_t kVirtioBlkSIoErr = 1U;
inline constexpr uint8_t kVirtioBlkSUnsupp = 2U;

inline void WriteDramU16(AddressSpace& bus, uint64_t paddr, uint16_t v) {
  ASSERT_TRUE(bus.WritePhys(paddr, 2, v));
}

inline void WriteDramU32(AddressSpace& bus, uint64_t paddr, uint32_t v) {
  ASSERT_TRUE(bus.WritePhys(paddr, 4, v));
}

inline void WriteDramU64(AddressSpace& bus, uint64_t paddr, uint64_t v) {
  ASSERT_TRUE(bus.WritePhys(paddr, 8, v));
}

inline uint16_t ReadDramU16(AddressSpace& bus, uint64_t paddr) {
  uint64_t out = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 2, out));
  return static_cast<uint16_t>(out);
}

inline uint32_t ReadDramU32(AddressSpace& bus, uint64_t paddr) {
  uint64_t out = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 4, out));
  return static_cast<uint32_t>(out);
}

inline uint8_t ReadDramU8(AddressSpace& bus, uint64_t paddr) {
  uint64_t out = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 1, out));
  return static_cast<uint8_t>(out);
}

inline void WriteVirtqDesc(AddressSpace& bus, uint64_t desc_table, uint16_t idx, uint64_t addr,
                           uint32_t len, uint16_t flags, uint16_t next) {
  const uint64_t base = desc_table + static_cast<uint64_t>(idx) * 16ULL;
  WriteDramU64(bus, base + 0ULL, addr);
  WriteDramU32(bus, base + 8ULL, len);
  WriteDramU16(bus, base + 12ULL, flags);
  WriteDramU16(bus, base + 14ULL, next);
}

inline void WriteVirtioBlkReq(AddressSpace& bus, uint64_t paddr, uint32_t type, uint64_t sector) {
  WriteDramU32(bus, paddr + 0ULL, type);
  WriteDramU32(bus, paddr + 4ULL, 0U);
  WriteDramU64(bus, paddr + 8ULL, sector);
}

struct VirtioBlkTestRig {
  VirtioBlkBackend* backend = nullptr;
  VirtioMmioDevice dev;

  VirtioBlkTestRig(AddressSpace& bus, Plic& plic, uint32_t irq = prism::virt_map::kVirtioBlkIrq,
                   std::function<void(uint64_t paddr)> on_code_page_write = {})
      : dev(bus, plic, irq, std::make_unique<VirtioBlkBackend>(), std::move(on_code_page_write)) {
    backend = static_cast<VirtioBlkBackend*>(dev.Backend());
  }
};

inline void SetupVirtioV2Queue(VirtioMmioDevice& dev, uint32_t queue_num, uint64_t desc_paddr,
                               uint64_t avail_paddr, uint64_t used_paddr, uint32_t queue_idx = 0U) {
  if (queue_idx == 0U) {
    dev.Write(kVirtioStatus, 4, 0U);
    uint32_t status = kVirtioStatusAcknowledge | kVirtioStatusDriver;
    dev.Write(kVirtioStatus, 4, status);

    dev.Write(kVirtioDeviceFeaturesSel, 4, 0U);
    const uint32_t feat_lo = static_cast<uint32_t>(dev.Read(kVirtioDeviceFeatures, 4));
    dev.Write(kVirtioDriverFeaturesSel, 4, 0U);
    dev.Write(kVirtioDriverFeatures, 4, feat_lo);

    dev.Write(kVirtioDeviceFeaturesSel, 4, 1U);
    const uint32_t feat_hi = static_cast<uint32_t>(dev.Read(kVirtioDeviceFeatures, 4));
    EXPECT_NE(feat_hi & 1U, 0U);
    dev.Write(kVirtioDriverFeaturesSel, 4, 1U);
    dev.Write(kVirtioDriverFeatures, 4, feat_hi & 1U);

    status |= kVirtioStatusFeaturesOk;
    dev.Write(kVirtioStatus, 4, status);
    ASSERT_NE(dev.Read(kVirtioStatus, 4) & kVirtioStatusFeaturesOk, 0ULL);
  }

  dev.Write(kVirtioQueueSel, 4, queue_idx);
  ASSERT_GE(dev.Read(kVirtioQueueNumMax, 4), queue_num);
  dev.Write(kVirtioQueueNum, 4, queue_num);

  dev.Write(kVirtioQueueDescLow, 4, static_cast<uint32_t>(desc_paddr));
  dev.Write(kVirtioQueueDescHigh, 4, static_cast<uint32_t>(desc_paddr >> 32));
  dev.Write(kVirtioQueueDriverLow, 4, static_cast<uint32_t>(avail_paddr));
  dev.Write(kVirtioQueueDriverHigh, 4, static_cast<uint32_t>(avail_paddr >> 32));
  dev.Write(kVirtioQueueDeviceLow, 4, static_cast<uint32_t>(used_paddr));
  dev.Write(kVirtioQueueDeviceHigh, 4, static_cast<uint32_t>(used_paddr >> 32));
  dev.Write(kVirtioQueueReady, 4, 1U);

  if (queue_idx == 0U) {
    const uint32_t cur_status = static_cast<uint32_t>(dev.Read(kVirtioStatus, 4));
    dev.Write(kVirtioStatus, 4, cur_status | kVirtioStatusDriverOk);
  }
}

}  // namespace prism::test_devices
