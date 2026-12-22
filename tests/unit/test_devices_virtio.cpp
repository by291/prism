// =============================================================================
// tests/unit/test_devices_virtio.cpp — VirtIO-MMIO, Blk, Net, Console & RNG Tests
// =============================================================================

#include "unit/devices_test_helpers.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/intc/plic.hpp"
#include "hw/misc/uart16550.hpp"
#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_blk.hpp"
#include "hw/virtio/virtio_console.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "hw/virtio/virtio_net.hpp"
#include "hw/virtio/virtio_rng.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace {

using namespace prism::test_devices;
using prism::AsyncIoPool;
using prism::Uart16550;

TEST(DevicesTest, VirtioBlkMmioV2HandshakeSectorRoundTripAndCodePageHook) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 128ULL * 1024ULL;
  AddressSpace bus(kDramBase, kDramSize);

  Plic plic;
  plic.Write(1ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::vector<uint64_t> invalidated_code_pages;
  VirtioBlkTestRig rig(bus, plic, 1U,
                       [&](uint64_t page_paddr) { invalidated_code_pages.push_back(page_paddr); });
  rig.backend->AttachMemoryImage(std::vector<uint8_t>(64ULL * 1024ULL, 0U));
  VirtioMmioDevice& blk = rig.dev;

  // Verify VirtIO-MMIO v2 identity and disk capacity registers.
  EXPECT_EQ(blk.Read(kVirtioMagicValue, 4), 0x74726976ULL);
  EXPECT_EQ(blk.Read(kVirtioVersion, 4), 2ULL);
  EXPECT_EQ(blk.Read(kVirtioDeviceId, 4), 2ULL);
  EXPECT_EQ(blk.Read(kVirtioVendorId, 4), 0x554D4551ULL);
  EXPECT_EQ(blk.Read(kVirtioConfigGen, 4), 0ULL);
  EXPECT_EQ(blk.Read(kVirtioConfigCapacity, 8), (64ULL * 1024ULL) / 512ULL);

  constexpr uint32_t kQueueNum = 8U;
  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kWriteBufPaddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kReadBufPaddr = kDramBase + 0x5000ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x6000ULL;

  SetupVirtioV2Queue(blk, kQueueNum, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Prepare 1024-byte deterministic payload for sector 5 write.
  std::array<uint8_t, 1024> expected{};
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
  }
  uint8_t* write_ptr = bus.DramHostPtr(kWriteBufPaddr, expected.size());
  ASSERT_NE(write_ptr, nullptr);
  std::memcpy(write_ptr, expected.data(), expected.size());

  // Submit 3-descriptor write request (VIRTIO_BLK_T_OUT = 1) at sector 5.
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTOut, 5ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kWriteBufPaddr, 1024U, kVirtqDescFlagNext, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);  // avail.ring[0] = head 0.
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);  // avail.idx = 1.
  blk.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 1ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 4ULL), 0U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 8ULL), 1U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);
  EXPECT_TRUE(invalidated_code_pages.empty());

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 1ULL);
  blk.Write(kVirtioInterruptAck, 4, 1ULL);
  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 0ULL);
  plic.Write(kPlicSClaim, 4, 1ULL);
  EXPECT_FALSE(plic.SeipPending());

  // Mark destination buffer page as a compiled JIT code page before DMA read-in.
  bus.MarkCodePage(kReadBufPaddr);

  // Submit 3-descriptor read request (VIRTIO_BLK_T_IN = 0) at sector 5.
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 5ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kReadBufPaddr, 1024U,
                 kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 6ULL, 0U);  // avail.ring[1] = head 0.
  WriteDramU16(bus, kAvailPaddr + 2ULL, 2U);  // avail.idx = 2.
  blk.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 1ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 2U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 12ULL), 0U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 16ULL), 1025U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  const uint8_t* read_ptr = bus.DramHostPtr(kReadBufPaddr, expected.size());
  ASSERT_NE(read_ptr, nullptr);
  EXPECT_EQ(std::memcmp(read_ptr, expected.data(), expected.size()), 0);
  ASSERT_EQ(invalidated_code_pages.size(), 1U);
  EXPECT_EQ(invalidated_code_pages[0], kReadBufPaddr & ~kPageMask);

  // ACK + COMPLETE clears PLIC IRQ 1.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 1ULL);
  blk.Write(kVirtioInterruptAck, 4, 1ULL);
  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 0ULL);
  plic.Write(kPlicSClaim, 4, 1ULL);
  EXPECT_FALSE(plic.SeipPending());

  // Flush, out-of-range IOERR, unsupported op, and Status=0 device reset.
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTFlush, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 8ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 3U);
  blk.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 128ULL);  // Beyond 128-sector disk.
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kReadBufPaddr + kPageSize, 512U,
                 kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 10ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 4U);
  blk.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);

  WriteVirtioBlkReq(bus, kReqPaddr, 99U, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 12ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 5U);
  blk.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSUnsupp);

  // Writing Status = 0 resets device state and clears PLIC IRQ line.
  blk.Write(kVirtioStatus, 4, 0U);
  EXPECT_EQ(blk.Read(kVirtioStatus, 4), 0ULL);
  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
}

TEST(DevicesTest, VirtioBlkFileBackedImagePersistence) {
  namespace fs = std::filesystem;
  const fs::path temp_path = fs::temp_directory_path() / "prism_test_virtio_blk_disk.img";
  std::error_code ec;
  fs::remove(temp_path, ec);

  {
    std::ofstream create_file(temp_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(create_file.is_open());
    std::vector<uint8_t> zeros(8192U, 0U);
    create_file.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(zeros.size()));
    ASSERT_TRUE(create_file.good());
  }

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Plic plic;

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kBufPaddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x5000ULL;

  // Phase 1: write 512 bytes to sector 3 on file-backed disk.
  {
    VirtioBlkTestRig rig(bus, plic);
    EXPECT_FALSE(rig.backend->AttachImage(
        (fs::temp_directory_path() / "nonexistent_prism_img.bin").string()));
    ASSERT_TRUE(rig.backend->AttachImage(temp_path.string()));
    VirtioMmioDevice& blk = rig.dev;
    EXPECT_EQ(blk.Read(kVirtioConfigCapacity, 8), 16ULL);

    SetupVirtioV2Queue(blk, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);
    uint8_t* buf = bus.DramHostPtr(kBufPaddr, 512U);
    ASSERT_NE(buf, nullptr);
    for (size_t i = 0; i < 512U; ++i) {
      buf[i] = static_cast<uint8_t>(0xE0U ^ (i & 0xFFU));
    }

    WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTOut, 3ULL);
    ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
    WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    WriteVirtqDesc(bus, kDescPaddr, 1U, kBufPaddr, 512U, kVirtqDescFlagNext, 2U);
    WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
    WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
    blk.Write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);
  }

  // Phase 2: re-open the same file in a fresh VirtioBlkBackend and verify persisted bytes.
  {
    AddressSpace bus2(kDramBase, 64ULL * 1024ULL);
    Plic plic2;
    VirtioBlkTestRig rig2(bus2, plic2);
    ASSERT_TRUE(rig2.backend->AttachImage(temp_path.string()));
    VirtioMmioDevice& blk2 = rig2.dev;

    SetupVirtioV2Queue(blk2, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);
    WriteVirtioBlkReq(bus2, kReqPaddr, kVirtioBlkTIn, 3ULL);
    ASSERT_TRUE(bus2.WritePhys(kStatusPaddr, 1, 0xFFULL));
    WriteVirtqDesc(bus2, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    WriteVirtqDesc(bus2, kDescPaddr, 1U, kBufPaddr, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                   2U);
    WriteVirtqDesc(bus2, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus2, kAvailPaddr + 4ULL, 0U);
    WriteDramU16(bus2, kAvailPaddr + 2ULL, 1U);
    blk2.Write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(ReadDramU8(bus2, kStatusPaddr), kVirtioBlkSOk);

    const uint8_t* buf2 = bus2.DramHostPtr(kBufPaddr, 512U);
    ASSERT_NE(buf2, nullptr);
    for (size_t i = 0; i < 512U; ++i) {
      EXPECT_EQ(buf2[i], static_cast<uint8_t>(0xE0U ^ (i & 0xFFU)));
    }
  }

  fs::remove(temp_path, ec);
}

TEST(DevicesTest, VirtioBlkUnattachedDeviceIdZeroAndFlushFeatureBit) {
  AddressSpace bus(0x8000'0000ULL, 64ULL * 1024ULL);
  Plic plic;
  VirtioBlkTestRig rig(bus, plic);
  VirtioMmioDevice& blk = rig.dev;

  // Unattached VirtIO-MMIO slot must advertise `DeviceID == 0` per VirtIO 1.2 §4.2.2.
  EXPECT_FALSE(rig.backend->HasImage());
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegDeviceId, 4), 0ULL);

  // Attaching an image restores `DeviceID == 2` and advertises `VIRTIO_BLK_F_FLUSH` (bit 9)
  // plus transport-level `VIRTIO_F_INDIRECT_DESC` (bit 28) and `VIRTIO_F_VERSION_1` (bit 32).
  rig.backend->AttachMemoryImage(std::vector<uint8_t>(4096U, 0U));
  EXPECT_TRUE(rig.backend->HasImage());
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegDeviceId, 4), VirtioBlkBackend::kDeviceIdBlk);

  blk.Write(VirtioMmioDevice::kRegDeviceFeaturesSel, 4, 0U);
  const uint64_t feat0 = blk.Read(VirtioMmioDevice::kRegDeviceFeatures, 4);
  EXPECT_EQ(feat0 & (1ULL << 9), 1ULL << 9);    // VIRTIO_BLK_F_FLUSH
  EXPECT_EQ(feat0 & (1ULL << 28), 1ULL << 28);  // VIRTIO_F_INDIRECT_DESC
  blk.Write(VirtioMmioDevice::kRegDeviceFeaturesSel, 4, 1U);
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegDeviceFeatures, 4) & 1ULL, 1ULL);  // VIRTIO_F_VERSION_1
}

TEST(DevicesTest, VirtioBlkUnalignedRingAddressesFallbackCleanly) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Plic plic;
  VirtioBlkTestRig rig(bus, plic);
  VirtioMmioDevice& blk = rig.dev;

  std::vector<uint8_t> image(4096U, 0U);
  image[0] = 0x5AU;
  image[511] = 0xA5U;
  rig.backend->AttachMemoryImage(std::move(image));

  // Place `avail` and `used` rings at odd physical addresses to exercise the
  // non-`atomic_ref` unaligned fallback path without alignment UB.
  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1001ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2001ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataPaddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x5000ULL;

  SetupVirtioV2Queue(blk, 4U, kDescPaddr, kAvailPaddr, kUsedPaddr);
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kDataPaddr, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kDataPaddr + 0ULL), 0x5AU);
  EXPECT_EQ(ReadDramU8(bus, kDataPaddr + 511ULL), 0xA5U);

  uint64_t used_idx = 0;
  ASSERT_TRUE(bus.ReadPhys(kUsedPaddr + 2ULL, 2, used_idx));
  EXPECT_EQ(used_idx, 1ULL);
}

TEST(DevicesTest, VirtioMmioMultiQueueIndirectDescriptorsAsyncPushAndReset) {
  // Minimal 2-queue fake backend (Queue 0 = RX, Queue 1 = TX) exercising all
  // VirtioMmioDevice transport capabilities independently of VirtioBlkBackend.
  class FakeDualQueueBackend final : public VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 99U; }
    uint64_t DeviceFeatures() const noexcept override { return 1ULL << 5; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }

    uint64_t ReadConfig(uint64_t offset, uint8_t size) const override {
      if (offset == 0ULL && size == 4U) {
        return config_reg;
      }
      return 0ULL;
    }

    void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) override {
      if (offset == 0ULL && size == 4U) {
        config_reg = static_cast<uint32_t>(value);
      }
    }

    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      if (queue_idx != 1U) {
        return;
      }

      VirtqChain chain;
      bool handled = false;
      while (transport.PopAvail(1U, chain)) {
        std::string payload;
        for (const VirtqDesc& d : chain.descs) {
          std::string chunk(d.len, '\0');
          if (transport.DmaRead(d.addr, chunk.data(), d.len)) {
            payload.append(chunk);
          }
        }
        tx_messages.push_back(std::move(payload));
        ASSERT_TRUE(transport.PushUsed(1U, chain.head_idx, 0U));
        handled = true;
      }

      if (handled) {
        transport.RaiseUsedIrq();
      }
    }

    void OnReset() override { ++reset_count; }

    std::array<VirtqueueConfig, 2> queues_ = {{
        VirtqueueConfig{.max_size = 64U},
        VirtqueueConfig{.max_size = 32U},
    }};
    uint32_t config_reg = 0x1234'5678U;
    std::vector<std::string> tx_messages;
    uint32_t reset_count = 0U;
  };

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;
  plic.Write(2ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 2);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::vector<uint64_t> invalidated_pages;
  auto backend_ptr = std::make_unique<FakeDualQueueBackend>();
  FakeDualQueueBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 2U, std::move(backend_ptr),
                       [&](uint64_t page) { invalidated_pages.push_back(page); });

  // 1. Multi-queue selection & out-of-range QueueSel behavior.
  dev.Write(kVirtioQueueSel, 4, 0U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), 64ULL);
  dev.Write(kVirtioQueueSel, 4, 1U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), 32ULL);
  dev.Write(kVirtioQueueSel, 4, 2U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), 0ULL);

  // Config-space read/write + Peek parity.
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase, 4), 0x1234'5678ULL);
  dev.Write(VirtioMmioDevice::kRegConfigBase, 4, 0xCAFE'BABEULL);
  EXPECT_EQ(dev.Peek(VirtioMmioDevice::kRegConfigBase, 4), 0xCAFE'BABEULL);

  // Configure Queue 0 (RX) and Queue 1 (TX).
  constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
  constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
  constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
  constexpr uint64_t kTxDesc = kDramBase + 0x3000ULL;
  constexpr uint64_t kTxAvail = kDramBase + 0x4000ULL;
  constexpr uint64_t kTxUsed = kDramBase + 0x5000ULL;
  constexpr uint64_t kIndirectTbl = kDramBase + 0x6000ULL;
  constexpr uint64_t kPayloadA = kDramBase + 0x7000ULL;
  constexpr uint64_t kPayloadB = kDramBase + 0x7100ULL;
  constexpr uint64_t kRxBuf = kDramBase + 0x8000ULL;

  SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, /*queue_idx=*/0U);
  SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, /*queue_idx=*/1U);

  // 2. Valid VIRTQ_DESC_F_INDIRECT chain on TX queue (2 chained indirect entries).
  std::memcpy(bus.DramHostPtr(kPayloadA, 5), "hello", 5);
  std::memcpy(bus.DramHostPtr(kPayloadB, 6), "_virt!", 6);
  WriteVirtqDesc(bus, kIndirectTbl, 0U, kPayloadA, 5U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kIndirectTbl, 1U, kPayloadB, 6U, 0U, 0U);
  WriteVirtqDesc(bus, kTxDesc, 0U, kIndirectTbl, 32U, kVirtqDescFlagIndirect, 0U);
  WriteDramU16(bus, kTxAvail + 4ULL, 0U);
  WriteDramU16(bus, kTxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, 1U);

  ASSERT_EQ(backend->tx_messages.size(), 1U);
  EXPECT_EQ(backend->tx_messages[0], "hello_virt!");
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), VirtioMmioDevice::kIrqUsedRing);
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // 3. Reject malformed indirect descriptors cleanly (unaligned len, NEXT|INDIRECT,
  //    nested INDIRECT, and cyclic indirect `next`).
  uint16_t tx_avail_idx = 1U;
  auto submit_bad_tx = [&](uint16_t slot, uint64_t addr, uint32_t len, uint16_t flags) {
    WriteVirtqDesc(bus, kTxDesc, slot, addr, len, flags, 0U);
    WriteDramU16(bus, kTxAvail + 4ULL + static_cast<uint64_t>(tx_avail_idx % 8U) * 2ULL, slot);
    ++tx_avail_idx;
    WriteDramU16(bus, kTxAvail + 2ULL, tx_avail_idx);
    dev.Write(kVirtioQueueNotify, 4, 1U);
  };

  submit_bad_tx(1U, kIndirectTbl, 10U, kVirtqDescFlagIndirect);                       // len % 16
  submit_bad_tx(2U, kIndirectTbl, 32U, kVirtqDescFlagIndirect | kVirtqDescFlagNext);  // NEXT+IND
  WriteVirtqDesc(bus, kIndirectTbl, 0U, kIndirectTbl, 16U, kVirtqDescFlagIndirect, 0U);
  submit_bad_tx(3U, kIndirectTbl, 16U, kVirtqDescFlagIndirect);                       // nested
  WriteVirtqDesc(bus, kIndirectTbl, 0U, kPayloadA, 4U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kIndirectTbl, 1U, kPayloadB, 4U, kVirtqDescFlagNext, 0U);
  submit_bad_tx(4U, kIndirectTbl, 32U, kVirtqDescFlagIndirect);  // cycle

  EXPECT_EQ(backend->tx_messages.size(), 1U);
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);

  // 4. Async host RX push via `WithLockedAccess` + SMC code-page notification.
  bus.MarkCodePage(kRxBuf);
  WriteVirtqDesc(bus, kRxDesc, 0U, kRxBuf, 64U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kRxAvail + 4ULL, 0U);
  WriteDramU16(bus, kRxAvail + 2ULL, 1U);

  bool rx_pushed = false;
  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    VirtqChain rx_chain;
    ASSERT_TRUE(access.PopAvail(0U, rx_chain));
    ASSERT_EQ(rx_chain.descs.size(), 1U);
    const char msg[] = "async_rx";
    ASSERT_TRUE(access.DmaWrite(rx_chain.descs[0].addr, msg, sizeof(msg) - 1U));
    ASSERT_TRUE(access.PushUsed(0U, rx_chain.head_idx, sizeof(msg) - 1U));
    access.RaiseUsedIrq();
    rx_pushed = true;
  });

  EXPECT_TRUE(rx_pushed);
  EXPECT_EQ(std::memcmp(bus.DramHostPtr(kRxBuf, 8), "async_rx", 8), 0);
  EXPECT_EQ(ReadDramU16(bus, kRxUsed + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kRxUsed + 8ULL), 8U);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kRxBuf);
  EXPECT_TRUE(plic.SeipPending());
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // 5. Config-change IRQ increments `ConfigGeneration` and asserts bit 1.
  dev.WithLockedAccess([](VirtioTransportAccess& access) { access.NotifyConfigChange(); });
  EXPECT_EQ(dev.Read(kVirtioConfigGen, 4), 1ULL);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), VirtioMmioDevice::kIrqConfigChange);
  EXPECT_TRUE(plic.SeipPending());

  // 6. `Device::Reset()` clears all queues, generation, status, and PLIC IRQ.
  const uint32_t resets_before = backend->reset_count;
  prism::Device& dev_iface = dev;
  dev_iface.Reset();
  EXPECT_EQ(backend->reset_count, resets_before + 1U);
  EXPECT_EQ(dev.Read(kVirtioStatus, 4), 0ULL);
  EXPECT_EQ(dev.Read(kVirtioConfigGen, 4), 0ULL);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
  dev.Write(kVirtioQueueSel, 4, 0U);
  EXPECT_EQ(dev.Read(kVirtioQueueReady, 4), 0ULL);
  dev.Write(kVirtioQueueSel, 4, 1U);
  EXPECT_EQ(dev.Read(kVirtioQueueReady, 4), 0ULL);
}

TEST(DevicesTest, VirtioRngFillsWritableChainsAndNotifiesCodePages) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Plic plic;
  plic.Write(2ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 2);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::vector<uint64_t> invalidated_pages;
  VirtioMmioDevice dev(bus, plic, 2U, std::make_unique<prism::VirtioRngBackend>(),
                       [&](uint64_t page) { invalidated_pages.push_back(page); });

  EXPECT_EQ(dev.Read(kVirtioDeviceId, 4), prism::VirtioRngBackend::kDeviceIdRng);
  dev.Write(kVirtioQueueSel, 4, 0U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), prism::VirtioRngBackend::kQueueNumMax);

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kBuf1Paddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kBuf2Paddr = kDramBase + 0x4000ULL;

  SetupVirtioV2Queue(dev, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Mark only page 2 (`kBuf2Paddr`) as a JIT code page and submit a 2-segment
  // writable chain totaling 64 random bytes.
  bus.MarkCodePage(kBuf2Paddr);
  WriteVirtqDesc(bus, kDescPaddr, 0U, kBuf1Paddr, 32U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kBuf2Paddr, 32U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 8ULL), 64U);
  EXPECT_TRUE(plic.SeipPending());
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kBuf2Paddr);

  // Verify the filled 64 bytes are not all zeros (probability 2^-512).
  uint8_t or_accum = 0U;
  const uint8_t* p1 = bus.DramHostPtr(kBuf1Paddr, 32U);
  const uint8_t* p2 = bus.DramHostPtr(kBuf2Paddr, 32U);
  ASSERT_NE(p1, nullptr);
  ASSERT_NE(p2, nullptr);
  for (size_t i = 0U; i < 32U; ++i) {
    or_accum |= p1[i] | p2[i];
  }
  EXPECT_NE(or_accum, 0U);
}

TEST(DevicesTest, VirtioConsoleTxRxBufferingResizeConfigIrqAndReset) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;
  plic.Write(3ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 3);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::string tx_output;
  std::vector<uint64_t> invalidated_pages;
  auto backend_ptr = std::make_unique<prism::VirtioConsoleBackend>(
      [&](uint8_t b) { tx_output.push_back(static_cast<char>(b)); }, /*cols=*/100U, /*rows=*/30U);
  prism::VirtioConsoleBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 3U, std::move(backend_ptr),
                       [&](uint64_t page) { invalidated_pages.push_back(page); });

  EXPECT_EQ(dev.Read(kVirtioDeviceId, 4), prism::VirtioConsoleBackend::kDeviceIdConsole);
  EXPECT_FALSE(dev.IsDriverOkAndQueueReady(prism::VirtioConsoleBackend::kQueueRx));

  // Verify `VIRTIO_CONSOLE_F_SIZE` and initial `cols`/`rows` config registers.
  dev.Write(kVirtioDeviceFeaturesSel, 4, 0U);
  EXPECT_NE(dev.Read(kVirtioDeviceFeatures, 4) & prism::VirtioConsoleBackend::kFeatureSize, 0ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 2), 100ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 2), 30ULL);

  constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
  constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
  constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
  constexpr uint64_t kTxDesc = kDramBase + 0x3000ULL;
  constexpr uint64_t kTxAvail = kDramBase + 0x4000ULL;
  constexpr uint64_t kTxUsed = kDramBase + 0x5000ULL;
  constexpr uint64_t kRxBuf = kDramBase + 0x6000ULL;
  constexpr uint64_t kTxBuf = kDramBase + 0x7000ULL;

  SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioConsoleBackend::kQueueRx);
  SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, prism::VirtioConsoleBackend::kQueueTx);
  EXPECT_TRUE(dev.IsDriverOkAndQueueReady(prism::VirtioConsoleBackend::kQueueRx));

  // Buffer bytes while RX queue is ready but has zero posted buffers yet
  // (must queue in `rx_buffer_` and drain on the guest's next Queue 0 notify).
  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    backend->PushRxByte('a', access);
    backend->PushRxByte('b', access);
  });

  // Post RX buffer and notify Queue 0 -> buffered `'a','b'` drain immediately + SMC hook.
  bus.MarkCodePage(kRxBuf);
  WriteVirtqDesc(bus, kRxDesc, 0U, kRxBuf, 16U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kRxAvail + 4ULL, 0U);
  WriteDramU16(bus, kRxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueRx);

  EXPECT_EQ(ReadDramU16(bus, kRxUsed + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kRxUsed + 8ULL), 2U);
  EXPECT_EQ(std::memcmp(bus.DramHostPtr(kRxBuf, 2), "ab", 2), 0);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kRxBuf);
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // TX queue delivers guest bytes to `tx_callback_`.
  std::memcpy(bus.DramHostPtr(kTxBuf, 4), "hi!\n", 4);
  WriteVirtqDesc(bus, kTxDesc, 0U, kTxBuf, 4U, 0U, 0U);
  WriteDramU16(bus, kTxAvail + 4ULL, 0U);
  WriteDramU16(bus, kTxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);

  EXPECT_EQ(tx_output, "hi!\n");
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // Live resize updates `cols`/`rows`, bumps `ConfigGeneration`, and raises `kIrqConfigChange`.
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { backend->SetSize(132U, 43U, &access); });
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 2), 132ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 2), 43ULL);
  EXPECT_EQ(dev.Read(kVirtioConfigGen, 4), 1ULL);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), VirtioMmioDevice::kIrqConfigChange);
  EXPECT_TRUE(plic.SeipPending());

  // Reset clears queue readiness and IRQs while preserving current terminal dimensions.
  dev.Reset();
  EXPECT_FALSE(dev.IsDriverOkAndQueueReady(prism::VirtioConsoleBackend::kQueueRx));
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 2), 132ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 2), 43ULL);
}

TEST(DevicesTest, VirtioNetConfigTxRxBufferingSmcAndReset) {
  class MockNetBackend final : public prism::NetBackend {
   public:
    void SetRxCallback(RxFrameCallback cb) override { rx_cb = std::move(cb); }
    void SendFrame(std::span<const uint8_t> frame) override {
      tx_frames.emplace_back(frame.begin(), frame.end());
    }
    void Reset() override { ++reset_calls; }

    RxFrameCallback rx_cb;
    std::vector<std::vector<uint8_t>> tx_frames;
    uint32_t reset_calls = 0U;
  };

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 1024ULL * 1024ULL);
  Plic plic;
  plic.Write(0x000010ULL, 4, 1U);  // Source 4 priority = 1 (Slot 3 -> PLIC IRQ 4).
  plic.Write(kPlicSEnableBase, 4, 1U << 4);
  plic.Write(kPlicSThreshold, 4, 0U);

  std::vector<uint64_t> invalidated_pages;
  MockNetBackend mock_net;
  const std::array<uint8_t, 6> custom_mac = {0x52U, 0x54U, 0x00U, 0xABU, 0xCDU, 0xEFU};
  auto owned_backend = std::make_unique<prism::VirtioNetBackend>(&mock_net, custom_mac);
  prism::VirtioNetBackend* backend = owned_backend.get();
  VirtioMmioDevice dev(bus, plic, 4U, std::move(owned_backend),
                       [&](uint64_t paddr) { invalidated_pages.push_back(paddr); });

  // 1. Device ID, feature bits (`MAC` | `STATUS` | `VERSION_1`), MAC & LINK_UP config space.
  EXPECT_EQ(dev.Read(kVirtioDeviceId, 4), prism::VirtioNetBackend::kDeviceIdNet);
  dev.Write(kVirtioDeviceFeaturesSel, 4, 0U);
  const uint64_t feat_lo = dev.Read(kVirtioDeviceFeatures, 4);
  EXPECT_NE(feat_lo & prism::VirtioNetBackend::kFeatureMac, 0ULL);
  EXPECT_NE(feat_lo & prism::VirtioNetBackend::kFeatureStatus, 0ULL);

  for (size_t i = 0U; i < 6U; ++i) {
    EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + i, 1), custom_mac[i]);
  }
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 6ULL, 2),
            prism::VirtioNetBackend::kStatusLinkUp);

  // Inbound frames before queue setup are silently dropped (not buffered across probe).
  std::vector<uint8_t> eth_frame(20U, 0x42U);
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { backend->PushRxFrame(eth_frame, access); });

  // 2. Configure RX queue (0) and TX queue (1).
  constexpr uint64_t kRxDesc = kDramBase + 0x1000ULL;
  constexpr uint64_t kRxAvail = kDramBase + 0x2000ULL;
  constexpr uint64_t kRxUsed = kDramBase + 0x3000ULL;
  constexpr uint64_t kRxBuf1 = kDramBase + 0x4000ULL;
  constexpr uint64_t kRxBuf2 = kDramBase + 0x5000ULL;

  constexpr uint64_t kTxDesc = kDramBase + 0x6000ULL;
  constexpr uint64_t kTxAvail = kDramBase + 0x7000ULL;
  constexpr uint64_t kTxUsed = kDramBase + 0x8000ULL;
  constexpr uint64_t kTxHdrBuf = kDramBase + 0x9000ULL;
  constexpr uint64_t kTxPayloadBuf = kDramBase + 0xA000ULL;

  SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioNetBackend::kQueueRx);
  SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, prism::VirtioNetBackend::kQueueTx);

  // 3. Push RX frame while Queue 0 is ready but has no descriptors -> buffered, then drained on
  //    refill across a 2-descriptor scatter-gather chain + SMC code-page notification.
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { backend->PushRxFrame(eth_frame, access); });

  bus.MarkCodePage(kRxBuf2);
  WriteVirtqDesc(bus, kRxDesc, 0U, kRxBuf1, prism::VirtioNetBackend::kVirtioNetHdrSize,
                 kVirtqDescFlagWrite | kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kRxDesc, 1U, kRxBuf2, 64U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kRxAvail + 4ULL, 0U);
  WriteDramU16(bus, kRxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioNetBackend::kQueueRx);

  EXPECT_EQ(ReadDramU16(bus, kRxUsed + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kRxUsed + 8ULL),
            prism::VirtioNetBackend::kVirtioNetHdrSize + eth_frame.size());
  EXPECT_EQ(ReadDramU16(bus, kRxBuf1 + 10ULL), 1U);  // `num_buffers = 1` in `virtio_net_hdr_v1`.
  EXPECT_EQ(
      std::memcmp(bus.DramHostPtr(kRxBuf2, eth_frame.size()), eth_frame.data(), eth_frame.size()),
      0);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kRxBuf2);
  EXPECT_TRUE(plic.SeipPending());
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // 4. TX scatter-gather chain (12-byte header in desc 0 + 18-byte L2 frame in desc 1) strips
  //    `virtio_net_hdr_v1` and forwards the raw Ethernet frame to `NetBackend::SendFrame`.
  std::vector<uint8_t> tx_payload(18U, 0x99U);
  std::memset(bus.DramHostPtr(kTxHdrBuf, prism::VirtioNetBackend::kVirtioNetHdrSize), 0,
              prism::VirtioNetBackend::kVirtioNetHdrSize);
  std::memcpy(bus.DramHostPtr(kTxPayloadBuf, tx_payload.size()), tx_payload.data(),
              tx_payload.size());
  WriteVirtqDesc(bus, kTxDesc, 0U, kTxHdrBuf, prism::VirtioNetBackend::kVirtioNetHdrSize,
                 kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kTxDesc, 1U, kTxPayloadBuf, static_cast<uint32_t>(tx_payload.size()), 0U, 0U);
  WriteDramU16(bus, kTxAvail + 4ULL, 0U);
  WriteDramU16(bus, kTxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioNetBackend::kQueueTx);

  ASSERT_EQ(mock_net.tx_frames.size(), 1U);
  EXPECT_EQ(mock_net.tx_frames[0], tx_payload);
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);

  // 5. Guest `Status = 0` NIC reset clears NIC queues/RX buffer without calling
  // `NetBackend::Reset`.
  dev.Write(kVirtioStatus, 4, 0U);
  EXPECT_EQ(mock_net.reset_calls, 0U);
  EXPECT_FALSE(dev.IsDriverOkAndQueueReady(prism::VirtioNetBackend::kQueueRx));
}

TEST(VirtioMmioTest, TwoPhaseResetGateBlocksGuestReinitUntilDrainCompletes) {
  class DrainBlockingBackend final : public VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 42U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t, VirtioTransportAccess&) override {}

    void OnReset() override { reset_gen.fetch_add(1U, std::memory_order_release); }

    void DrainAsync() override {
      if (drain_calls.fetch_add(1U, std::memory_order_acq_rel) == 0U) {
        drain_entered.set_value();
        release_drain.get_future().wait();
      }
    }

    std::array<VirtqueueConfig, 1> queues_ = {{VirtqueueConfig{.max_size = 16U}}};
    std::atomic<uint64_t> reset_gen{0ULL};
    std::atomic<uint32_t> drain_calls{0U};
    std::promise<void> drain_entered;
    std::promise<void> release_drain;
  };

  AddressSpace bus(0x8000'0000ULL, 64ULL * 1024ULL);
  Plic plic;
  auto backend_ptr = std::make_unique<DrainBlockingBackend>();
  DrainBlockingBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

  dev.Write(VirtioMmioDevice::kRegStatus, 4, VirtioMmioDevice::kStatusDriverOk);
  ASSERT_EQ(dev.Read(VirtioMmioDevice::kRegStatus, 4), VirtioMmioDevice::kStatusDriverOk);

  // Trigger guest `Status = 0` reset on a background thread; `DrainAsync()`
  // blocks outside `VirtioMmioDevice::mu_`.
  auto drain_entered_fut = backend->drain_entered.get_future();
  std::thread reset_thread([&]() { dev.Write(VirtioMmioDevice::kRegStatus, 4, 0U); });
  ASSERT_EQ(drain_entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);

  // 1. `WithLockedAccess` must NOT deadlock while `DrainAsync()` is running.
  bool worker_locked_ok = false;
  dev.WithLockedAccess([&](VirtioTransportAccess& /*access*/) { worker_locked_ok = true; });
  EXPECT_TRUE(worker_locked_ok);

  // 2. Per VirtIO 1.2 §4.2.2.1, `Status` must read non-zero until `DrainAsync()` finishes,
  //    and non-reset guest MMIO writes must be ignored while `resetting_` is active.
  EXPECT_NE(dev.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);
  dev.Write(VirtioMmioDevice::kRegStatus, 4, VirtioMmioDevice::kStatusDriverOk);
  dev.Write(VirtioMmioDevice::kRegQueueSel, 4, 0U);
  dev.Write(VirtioMmioDevice::kRegQueueNum, 4, 8U);
  dev.Write(VirtioMmioDevice::kRegQueueReady, 4, 1U);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegQueueReady, 4), 0ULL);

  // 3. Releasing `DrainAsync()` completes the reset and clears `Status` to `0`.
  backend->release_drain.set_value();
  reset_thread.join();
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);
  EXPECT_EQ(backend->reset_gen.load(std::memory_order_acquire), 1ULL);
}

TEST(VirtioMmioTest, RejectsNonPowerOfTwoQueueNumAndOverflowingRingAddresses) {
  class FakeRingBackend final : public VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 77U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      ++notify_count;
      VirtqChain chain;
      if (transport.PopAvail(queue_idx, chain)) {
        ++pop_succeeded;
      }
      if (transport.PushUsed(queue_idx, 0U, 128U)) {
        ++push_succeeded;
      }
    }

    std::array<VirtqueueConfig, 2> queues_ = {{
        VirtqueueConfig{.max_size = 65536U},
        VirtqueueConfig{.max_size = 32U},
    }};
    uint32_t notify_count = 0U;
    uint32_t pop_succeeded = 0U;
    uint32_t push_succeeded = 0U;
  };

  // Map guest DRAM at physical address `0ULL` so 64-bit address wraparound past
  // `UINT64_MAX` would visibly alias `[0, 64)` if unchecked.
  AddressSpace bus(0ULL, 64ULL * 1024ULL);
  Plic plic;
  auto backend_ptr = std::make_unique<FakeRingBackend>();
  FakeRingBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

  auto queue_size = [&](uint32_t qidx) {
    uint32_t sz = 0U;
    dev.WithLockedAccess([&](VirtioTransportAccess& access) { sz = access.QueueSize(qidx); });
    return sz;
  };

  // 1. VirtIO 1.2 §2.6 power-of-two and `<= 32768` enforcement on `QueueNum`.
  dev.Write(kVirtioQueueSel, 4, 0U);
  for (uint32_t bad_qnum : {3U, 6U, 0U, 65536U}) {
    dev.Write(kVirtioQueueNum, 4, bad_qnum);
    EXPECT_EQ(queue_size(0U), 0U);
  }

  dev.Write(kVirtioQueueNum, 4, 4U);
  EXPECT_EQ(queue_size(0U), 4U);

  for (uint32_t bad_qnum : {3U, 6U, 0U, 65536U}) {
    dev.Write(kVirtioQueueNum, 4, bad_qnum);
    EXPECT_EQ(queue_size(0U), 4U);
  }

  dev.Write(kVirtioQueueNum, 4, 16U);
  EXPECT_EQ(queue_size(0U), 16U);

  dev.Write(kVirtioQueueSel, 4, 1U);
  dev.Write(kVirtioQueueNum, 4, 64U);  // Exceeds queue 1 `max_size == 32`.
  EXPECT_EQ(queue_size(1U), 0U);
  dev.Write(kVirtioQueueNum, 4, 32U);
  EXPECT_EQ(queue_size(1U), 32U);

  // 2. Overflowing `QueueDriver` / `QueueDevice` near `UINT64_MAX` must fail
  //    safely without wrapping into physical address 0.
  constexpr uint64_t kNearMax1 = std::numeric_limits<uint64_t>::max() - 1ULL;
  constexpr uint64_t kNearMax4 = std::numeric_limits<uint64_t>::max() - 4ULL;
  constexpr uint64_t kNearMax6 = std::numeric_limits<uint64_t>::max() - 6ULL;

  std::memset(bus.DramHostPtr(0ULL, 64ULL), 0xA5, 64ULL);
  SetupVirtioV2Queue(dev, 4U, 0x1000ULL, kNearMax1, kNearMax1, /*queue_idx=*/0U);
  dev.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(backend->notify_count, 1U);
  EXPECT_EQ(backend->pop_succeeded, 0U);
  EXPECT_EQ(backend->push_succeeded, 0U);

  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    VirtqChain chain;
    EXPECT_FALSE(access.PopAvail(0U, chain));
    EXPECT_FALSE(access.PushUsed(0U, 0U, 128U));
  });

  // Also verify overflow at `+4` (`avail.ring[0]` / `used.ring[0]`) and `+4+4`.
  SetupVirtioV2Queue(dev, 4U, 0x1000ULL, kNearMax4, kNearMax4, /*queue_idx=*/0U);
  dev.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(backend->pop_succeeded, 0U);
  EXPECT_EQ(backend->push_succeeded, 0U);

  SetupVirtioV2Queue(dev, 4U, 0x1000ULL, kNearMax4, kNearMax6, /*queue_idx=*/0U);
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { EXPECT_FALSE(access.PushUsed(0U, 0U, 128U)); });

  const uint8_t* low_dram = bus.DramHostPtr(0ULL, 64ULL);
  ASSERT_NE(low_dram, nullptr);
  for (size_t i = 0U; i < 64ULL; ++i) {
    EXPECT_EQ(low_dram[i], 0xA5U);
  }
}

TEST(VirtioBlkAsyncTest, ConcurrentReadWriteFlushBarrierSmcAndPersistence) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 256ULL * 1024ULL);
  Plic plic;
  plic.Write(1ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::mutex smc_mu;
  std::vector<uint64_t> smc_pages;
  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr), [&](uint64_t page) {
    std::lock_guard<std::mutex> lock(smc_mu);
    smc_pages.push_back(page);
  });

  // Prepare a 32-sector (16 KiB) backing disk image file on disk.
  const auto tmp_path =
      std::filesystem::temp_directory_path() / "prism_async_blk_concurrent_test.img";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(32U * 512U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }
  ASSERT_TRUE(backend->AttachImage(tmp_path.string()));

  AsyncIoPool pool(/*num_workers=*/4U);
  backend->AttachAsyncIo(&pool, &blk.Transport());

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x8000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0x18000ULL;

  SetupVirtioV2Queue(blk, 64U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  auto wait_used_idx = [&](uint16_t expected) -> bool {
    return prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) == expected;
    });
  };

  // 1. Submit 16 concurrent sector writes followed immediately by a `FLUSH`
  //    barrier in a single `QueueNotify`.
  constexpr uint16_t kNumWrites = 16U;
  for (uint16_t i = 0U; i < kNumWrites; ++i) {
    const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(i) * 32ULL;
    const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
    const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(i) * 16ULL;

    WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTOut, static_cast<uint64_t>(i));
    std::memset(bus.DramHostPtr(data_paddr, 512U), static_cast<int>(0x30U + i), 512U);
    ASSERT_TRUE(bus.WritePhys(status_paddr, 1, 0xFFULL));

    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 0U, req_paddr, 16U, kVirtqDescFlagNext, d0 + 1U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 1U, data_paddr, 512U, kVirtqDescFlagNext, d0 + 2U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(i) * 2ULL, d0);
  }

  // Chain #16: `VIRTIO_BLK_T_FLUSH` barrier.
  const uint64_t flush_req_paddr = kReqBase + static_cast<uint64_t>(kNumWrites) * 32ULL;
  const uint64_t flush_status_paddr = kStatusBase + static_cast<uint64_t>(kNumWrites) * 16ULL;
  WriteVirtioBlkReq(bus, flush_req_paddr, VirtioBlkBackend::kReqFlush, 0ULL);
  ASSERT_TRUE(bus.WritePhys(flush_status_paddr, 1, 0xFFULL));
  const uint16_t flush_d0 = static_cast<uint16_t>(kNumWrites * 3U);
  WriteVirtqDesc(bus, kDescPaddr, flush_d0 + 0U, flush_req_paddr, 16U, kVirtqDescFlagNext,
                 flush_d0 + 1U);
  WriteVirtqDesc(bus, kDescPaddr, flush_d0 + 1U, flush_status_paddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(kNumWrites) * 2ULL, flush_d0);

  WriteDramU16(bus, kAvailPaddr + 2ULL, static_cast<uint16_t>(kNumWrites + 1U));
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(wait_used_idx(static_cast<uint16_t>(kNumWrites + 1U)));
  EXPECT_TRUE(plic.SeipPending());
  for (uint16_t i = 0U; i <= kNumWrites; ++i) {
    EXPECT_EQ(ReadDramU8(bus, kStatusBase + static_cast<uint64_t>(i) * 16ULL), kVirtioBlkSOk);
  }

  // Verify persistence directly from the host file immediately after FLUSH completes.
  {
    std::ifstream in(tmp_path, std::ios::binary);
    std::vector<uint8_t> persisted(kNumWrites * 512U, 0U);
    in.read(reinterpret_cast<char*>(persisted.data()),
            static_cast<std::streamsize>(persisted.size()));
    for (uint16_t i = 0U; i < kNumWrites; ++i) {
      EXPECT_EQ(persisted[static_cast<size_t>(i) * 512U], static_cast<uint8_t>(0x30U + i));
      EXPECT_EQ(persisted[static_cast<size_t>(i) * 512U + 511U], static_cast<uint8_t>(0x30U + i));
    }
  }

  // 2. Async read into a code-marked guest page must trigger SMC invalidation.
  constexpr uint64_t kReadBuf = kDramBase + 0x20000ULL;
  constexpr uint64_t kReadReq = kDramBase + 0x22000ULL;
  constexpr uint64_t kReadStatus = kDramBase + 0x22100ULL;
  bus.MarkCodePage(kReadBuf);
  WriteVirtioBlkReq(bus, kReadReq, kVirtioBlkTIn, 7ULL);
  ASSERT_TRUE(bus.WritePhys(kReadStatus, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReadReq, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kReadBuf, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kReadStatus, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(kNumWrites + 1U) * 2ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, static_cast<uint16_t>(kNumWrites + 2U));
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(wait_used_idx(static_cast<uint16_t>(kNumWrites + 2U)));
  EXPECT_EQ(ReadDramU8(bus, kReadStatus), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kReadBuf + 0ULL), 0x37U);
  EXPECT_EQ(ReadDramU8(bus, kReadBuf + 511ULL), 0x37U);

  {
    std::lock_guard<std::mutex> lock(smc_mu);
    ASSERT_FALSE(smc_pages.empty());
    EXPECT_EQ(smc_pages.front(), kReadBuf);
  }

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
  std::filesystem::remove(tmp_path);
}

TEST(VirtioBlkAsyncTest, BackpressureRedrainWithTinyQueueDepth) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;

  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  std::vector<uint8_t> image(16U * 512U, 0U);
  for (size_t s = 0U; s < 16U; ++s) {
    std::memset(image.data() + s * 512U, static_cast<int>(0xA0U + s), 512U);
  }
  backend->AttachMemoryImage(std::move(image));

  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr));
  AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
  backend->AttachAsyncIo(&pool, &blk.Transport());

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0x8000ULL;

  SetupVirtioV2Queue(blk, 32U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Push 8 read chains at once onto a 1-slot bounded pool; `TryReserve()`
  // backpressure must keep remaining chains in `avail` and re-drain them cleanly.
  constexpr uint16_t kCount = 8U;
  for (uint16_t i = 0U; i < kCount; ++i) {
    const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(i) * 32ULL;
    const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
    const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(i) * 16ULL;

    WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTIn, static_cast<uint64_t>(i));
    ASSERT_TRUE(bus.WritePhys(status_paddr, 1, 0xFFULL));

    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 0U, req_paddr, 16U, kVirtqDescFlagNext, d0 + 1U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 1U, data_paddr, 512U,
                   kVirtqDescFlagNext | kVirtqDescFlagWrite, d0 + 2U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(i) * 2ULL, d0);
  }

  WriteDramU16(bus, kAvailPaddr + 2ULL, kCount);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= kCount;
  }));

  ASSERT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), kCount);
  for (uint16_t i = 0U; i < kCount; ++i) {
    EXPECT_EQ(ReadDramU8(bus, kStatusBase + static_cast<uint64_t>(i) * 16ULL), kVirtioBlkSOk);
    EXPECT_EQ(ReadDramU8(bus, kDataBase + static_cast<uint64_t>(i) * 512ULL),
              static_cast<uint8_t>(0xA0U + i));
  }

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

TEST(VirtioBlkAsyncTest, ResetUnderLoadDropsStaleCompletionsWithoutDeadlock) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;

  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  backend->AttachMemoryImage(std::vector<uint8_t>(32U * 512U, 0x5BU));

  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr));
  AsyncIoPool pool(/*num_workers=*/4U);
  backend->AttachAsyncIo(&pool, &blk.Transport());

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0xC000ULL;

  SetupVirtioV2Queue(blk, 64U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Blast 16 reads + a flush barrier and immediately issue guest `Status = 0`
  // reset mid-flight; reset must drain cleanly with zero deadlock.
  for (uint16_t i = 0U; i < 16U; ++i) {
    const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(i) * 32ULL;
    const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
    const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(i) * 16ULL;

    WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTIn, static_cast<uint64_t>(i));
    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 0U, req_paddr, 16U, kVirtqDescFlagNext, d0 + 1U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 1U, data_paddr, 512U,
                   kVirtqDescFlagNext | kVirtqDescFlagWrite, d0 + 2U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(i) * 2ULL, d0);
  }
  WriteDramU16(bus, kAvailPaddr + 2ULL, 16U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  // Immediately reset while workers are active.
  blk.Write(VirtioMmioDevice::kRegStatus, 4, 0ULL);
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);

  // Poison guest read buffers after reset returns and verify no stale worker
  // touches guest DRAM afterward.
  std::memset(bus.DramHostPtr(kDataBase, 16U * 512U), 0xCC, 16U * 512U);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  for (size_t off = 0U; off < 16U * 512U; off += 512U) {
    EXPECT_EQ(ReadDramU8(bus, kDataBase + off), 0xCCU);
  }

  // Re-initialize the queue and verify fresh post-reset async I/O succeeds cleanly.
  WriteDramU16(bus, kAvailPaddr + 2ULL, 0U);
  WriteDramU16(bus, kUsedPaddr + 2ULL, 0U);
  SetupVirtioV2Queue(blk, 16U, kDescPaddr, kAvailPaddr, kUsedPaddr);
  WriteVirtioBlkReq(bus, kReqBase, kVirtioBlkTIn, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusBase, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqBase, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kDataBase, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusBase, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= 1U;
  }));

  ASSERT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
  EXPECT_EQ(ReadDramU8(bus, kStatusBase), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kDataBase), 0x5BU);

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

TEST(DevicesTest, GuestBufferCapsPreventHostOomInConsoleBlkAndUart) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;

  // 1. VirtioConsoleBackend: huge unmapped TX descriptor (`len = 0xFFFF'FFFFU`) completes
  //    cleanly without host OOM, and valid TX chains exceeding `kMaxTxBytesPerChain`
  //    emit at most `kMaxTxBytesPerChain` bytes.
  {
    AddressSpace bus(kDramBase, 128ULL * 1024ULL);
    Plic plic;
    std::string tx_output;
    auto backend_ptr = std::make_unique<prism::VirtioConsoleBackend>(
        [&](uint8_t b) { tx_output.push_back(static_cast<char>(b)); });
    VirtioMmioDevice dev(bus, plic, 3U, std::move(backend_ptr));

    constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
    constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
    constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
    constexpr uint64_t kTxDesc = kDramBase + 0x3000ULL;
    constexpr uint64_t kTxAvail = kDramBase + 0x4000ULL;
    constexpr uint64_t kTxUsed = kDramBase + 0x5000ULL;
    constexpr uint64_t kTxBuf = kDramBase + 0x10000ULL;

    SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioConsoleBackend::kQueueRx);
    SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, prism::VirtioConsoleBackend::kQueueTx);

    // Chain 0: unmapped TX descriptor claiming 4 GiB completes cleanly without emitting bytes.
    WriteVirtqDesc(bus, kTxDesc, 0U, kDramBase + 0x20000ULL, 0xFFFF'FFFFU, 0U, 0U);
    WriteDramU16(bus, kTxAvail + 4ULL, 0U);
    WriteDramU16(bus, kTxAvail + 2ULL, 1U);
    dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);
    EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);
    EXPECT_TRUE(tx_output.empty());

    // Chain 1: descriptor near end of DRAM claiming 4 GiB also fails DmaRead cleanly without OOM.
    WriteVirtqDesc(bus, kTxDesc, 1U, kDramBase + 128ULL * 1024ULL - 16ULL, 0xFFFF'FFFFU, 0U, 0U);
    WriteDramU16(bus, kTxAvail + 6ULL, 1U);
    WriteDramU16(bus, kTxAvail + 2ULL, 2U);
    dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);
    EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 2U);
    EXPECT_TRUE(tx_output.empty());

    // Chain 2: two valid 40 KiB descriptors (80 KiB total > 64 KiB cap) aliasing `kTxBuf`.
    std::memset(bus.DramHostPtr(kTxBuf, 40960U), 'X', 40960U);
    WriteVirtqDesc(bus, kTxDesc, 2U, kTxBuf, 40960U, kVirtqDescFlagNext, 3U);
    WriteVirtqDesc(bus, kTxDesc, 3U, kTxBuf, 40960U, 0U, 0U);
    WriteDramU16(bus, kTxAvail + 8ULL, 2U);
    WriteDramU16(bus, kTxAvail + 2ULL, 3U);
    dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);
    EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 3U);
    EXPECT_EQ(tx_output.size(), prism::VirtioConsoleBackend::kMaxTxBytesPerChain);
  }

  // 2. VirtioBlkBackend (sync & async): multi-descriptor chain aliasing DRAM to exceed
  //    `kMaxRequestBytes` (4 MiB) returns `kVirtioBlkSIoErr` without allocating > 4 MiB.
  {
    AddressSpace bus(kDramBase, 128ULL * 1024ULL);
    Plic plic;
    VirtioBlkTestRig rig(bus, plic);
    VirtioMmioDevice& blk = rig.dev;

    // 5 MiB disk image so disk bounds do not mask the 4 MiB per-request cap.
    rig.backend->AttachMemoryImage(std::vector<uint8_t>(5U * 1024U * 1024U, 0xABU));

    constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
    constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
    constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
    constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
    constexpr uint64_t kStatusPaddr = kDramBase + 0x4000ULL;
    constexpr uint64_t kDataPaddr = kDramBase + 0x10000ULL;  // 64 KiB buffer in upper half.

    SetupVirtioV2Queue(blk, 128U, kDescPaddr, kAvailPaddr, kUsedPaddr);

    constexpr uint16_t kDataDescs = 65U;  // 65 * 64 KiB = 4 MiB + 64 KiB > kMaxRequestBytes.
    static_assert(65U * 65536U > VirtioBlkBackend::kMaxRequestBytes);

    auto submit_oversized_blk = [&](uint32_t req_type, uint16_t avail_slot, uint16_t avail_idx) {
      WriteVirtioBlkReq(bus, kReqPaddr, req_type, 0ULL);
      ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
      std::memset(bus.DramHostPtr(kDataPaddr, 65536U), 0x11, 65536U);

      WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
      const uint16_t data_flags = (req_type == kVirtioBlkTIn)
                                      ? (kVirtqDescFlagNext | kVirtqDescFlagWrite)
                                      : kVirtqDescFlagNext;
      for (uint16_t i = 0U; i < kDataDescs; ++i) {
        const uint16_t idx = static_cast<uint16_t>(1U + i);
        WriteVirtqDesc(bus, kDescPaddr, idx, kDataPaddr, 65536U, data_flags,
                       static_cast<uint16_t>(idx + 1U));
      }
      WriteVirtqDesc(bus, kDescPaddr, static_cast<uint16_t>(1U + kDataDescs), kStatusPaddr, 1U,
                     kVirtqDescFlagWrite, 0U);
      WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(avail_slot) * 2ULL, 0U);
      WriteDramU16(bus, kAvailPaddr + 2ULL, avail_idx);
      blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    };

    // Sync read & write.
    submit_oversized_blk(kVirtioBlkTIn, 0U, 1U);
    EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);
    EXPECT_EQ(ReadDramU8(bus, kDataPaddr), 0x11U);

    submit_oversized_blk(kVirtioBlkTOut, 1U, 2U);
    EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 2U);
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);

    // Async read & write.
    AsyncIoPool pool(/*num_workers=*/2U);
    rig.backend->AttachAsyncIo(&pool, &blk.Transport());

    submit_oversized_blk(kVirtioBlkTIn, 2U, 3U);
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= 3U;
    }));
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);
    EXPECT_EQ(ReadDramU8(bus, kDataPaddr), 0x11U);

    submit_oversized_blk(kVirtioBlkTOut, 3U, 4U);
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= 4U;
    }));
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);

    rig.backend->AttachAsyncIo(nullptr, nullptr);
    pool.Shutdown();
  }

  // 3. Uart16550: RX FIFO is bounded at `kMaxRxFifoBytes` across both `MCR_LOOP` and `PushRxByte`.
  {
    Plic plic;
    Uart16550 uart(plic, Uart16550::kDefaultIrq);

    auto drain_count = [&]() {
      size_t count = 0U;
      while ((uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady) != 0ULL) {
        (void)uart.Read(Uart16550::kRegRbrThrDll, 1);
        ++count;
      }
      return count;
    };

    uart.Write(Uart16550::kRegMcr, 1, Uart16550::kMcrLoop);
    for (size_t i = 0U; i < Uart16550::kMaxRxFifoBytes + 512U; ++i) {
      uart.Write(Uart16550::kRegRbrThrDll, 1, static_cast<uint64_t>(i & 0xFFU));
    }
    EXPECT_EQ(drain_count(), Uart16550::kMaxRxFifoBytes);

    uart.Write(Uart16550::kRegMcr, 1, 0ULL);
    for (size_t i = 0U; i < Uart16550::kMaxRxFifoBytes + 512U; ++i) {
      uart.PushRxByte(static_cast<uint8_t>(i & 0xFFU));
    }
    EXPECT_EQ(drain_count(), Uart16550::kMaxRxFifoBytes);
  }
}

TEST(DevicesTest, VirtqChainBoundedScatterGatherPartitionAndOverflowGuards) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 64ULL * 1024ULL;
  AddressSpace bus(kDramBase, kDramSize);
  Plic plic;
  VirtioMmioDevice dev(bus, plic, 1U, std::make_unique<VirtioBlkBackend>());

  // 1. `Partition`: valid split, VirtIO 1.2 §2.7.5 ordering rejection, readable
  //    cap rejection, and writable saturation on `UINT32_MAX` descriptors.
  {
    VirtqChain valid{};
    valid.descs = {
        VirtqDesc{.addr = kDramBase, .len = 16U, .flags = 0U},
        VirtqDesc{.addr = kDramBase + 16ULL, .len = 32U, .flags = 0U},
        VirtqDesc{.addr = kDramBase + 64ULL, .len = 128U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase + 256ULL, .len = 256U, .flags = VirtqDesc::kFlagWrite},
    };
    prism::VirtqDescriptorPartition part{};
    ASSERT_TRUE(valid.Partition(64U, 512U, part));
    EXPECT_EQ(part.write_start, 2U);
    EXPECT_EQ(part.total_readable, 48U);
    EXPECT_EQ(part.total_writable, 384U);

    // Readable descriptor following a writable descriptor must be rejected.
    VirtqChain bad_order = valid;
    bad_order.descs.push_back(VirtqDesc{.addr = kDramBase, .len = 4U, .flags = 0U});
    EXPECT_FALSE(bad_order.Partition(1024U, 1024U, part));

    // Readable sum exceeding `max_readable_bytes` must be rejected without overflow.
    VirtqChain huge_read{};
    huge_read.descs = {
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = 0U},
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = 0U},
    };
    EXPECT_FALSE(huge_read.Partition(1024U, 1024U, part));
    EXPECT_FALSE(valid.Partition(47U, 512U, part));

    // Huge writable descriptors saturate cleanly at `max_writable_bytes`.
    VirtqChain huge_write{};
    huge_write.descs = {
        VirtqDesc{.addr = kDramBase, .len = 24U, .flags = 0U},
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = VirtqDesc::kFlagWrite},
    };
    ASSERT_TRUE(huge_write.Partition(64U, 4096U, part));
    EXPECT_EQ(part.write_start, 1U);
    EXPECT_EQ(part.total_readable, 24U);
    EXPECT_EQ(part.total_writable, 4096U);
  }

  // 2. `SumBytes` and `TotalWritableBytes`: direction mismatch, bounds, cap
  //    overflow, and valid summation.
  {
    VirtqChain chain{};
    chain.descs = {
        VirtqDesc{.addr = kDramBase, .len = 16U, .flags = 0U},
        VirtqDesc{.addr = kDramBase, .len = 512U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase, .len = 1024U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase, .len = 1U, .flags = VirtqDesc::kFlagWrite},
    };
    size_t total = 0U;
    ASSERT_TRUE(chain.SumBytes(1U, 3U, /*expect_writable=*/true, 2048U, total));
    EXPECT_EQ(total, 1536U);
    EXPECT_FALSE(chain.SumBytes(1U, 3U, /*expect_writable=*/false, 2048U, total));
    EXPECT_FALSE(chain.SumBytes(0U, 3U, /*expect_writable=*/true, 4096U, total));
    EXPECT_FALSE(chain.SumBytes(1U, 3U, /*expect_writable=*/true, 1535U, total));
    EXPECT_FALSE(chain.SumBytes(3U, 2U, /*expect_writable=*/true, 4096U, total));
    EXPECT_FALSE(chain.SumBytes(1U, 5U, /*expect_writable=*/true, 4096U, total));

    EXPECT_EQ(chain.TotalWritableBytes(0U), 1537U);
    EXPECT_EQ(chain.TotalWritableBytes(2U), 1025U);
    EXPECT_EQ(chain.TotalWritableBytes(10U), 0U);
  }

  // 3. `GatherReadable`, `StreamReadable`, `ScatterWritable`,
  //    `ScatterWritableSpans`, and `ScatterToDescs` via `WithLockedAccess`.
  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    constexpr uint64_t kSrcA = kDramBase + 0x0000ULL;
    constexpr uint64_t kSrcB = kDramBase + 0x2000ULL;
    constexpr uint64_t kDstA = kDramBase + 0x8000ULL;
    constexpr uint64_t kDstB = kDramBase + 0x9000ULL;
    constexpr uint64_t kUnmapped = kDramBase + kDramSize + 0x1000ULL;

    // Seed two source buffers: 5000 bytes at `kSrcA` (> 4 KiB chunk) and 1500 bytes at `kSrcB`.
    std::vector<uint8_t> expected_stream(6500U);
    for (size_t i = 0U; i < expected_stream.size(); ++i) {
      expected_stream[i] = static_cast<uint8_t>((i * 29U + 7U) & 0xFFU);
    }
    ASSERT_TRUE(access.DmaWrite(kSrcA, expected_stream.data(), 5000U));
    ASSERT_TRUE(access.DmaWrite(kSrcB, expected_stream.data() + 5000U, 1500U));

    // `GatherReadable`: multi-descriptor gather skipping zero-len & writable descs.
    VirtqChain gather_chain{};
    gather_chain.descs = {
        VirtqDesc{.addr = kSrcA, .len = 100U, .flags = 0U},
        VirtqDesc{.addr = kUnmapped, .len = 0U, .flags = 0U},
        VirtqDesc{.addr = kDstA, .len = 50U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kSrcB, .len = 200U, .flags = 0U},
    };
    std::vector<uint8_t> gathered = {0xFFU};
    ASSERT_TRUE(gather_chain.GatherReadable(access, gathered, 300U));
    ASSERT_EQ(gathered.size(), 300U);
    EXPECT_EQ(std::memcmp(gathered.data(), expected_stream.data(), 100U), 0);
    EXPECT_EQ(std::memcmp(gathered.data() + 100U, expected_stream.data() + 5000U, 200U), 0);

    // Cap violation clears `dst` and returns `false`.
    EXPECT_FALSE(gather_chain.GatherReadable(access, gathered, 299U));
    EXPECT_TRUE(gathered.empty());

    // DMA error clears `dst` and returns `false`.
    VirtqChain bad_dma_gather{};
    bad_dma_gather.descs = {
        VirtqDesc{.addr = kSrcA, .len = 16U, .flags = 0U},
        VirtqDesc{.addr = kUnmapped, .len = 16U, .flags = 0U},
    };
    gathered = {0xAAU, 0xBBU};
    EXPECT_FALSE(bad_dma_gather.GatherReadable(access, gathered, 64U));
    EXPECT_TRUE(gathered.empty());

    // `StreamReadable`: multi-chunk (> 4 KiB) across 2 descriptors.
    VirtqChain stream_chain{};
    stream_chain.descs = {
        VirtqDesc{.addr = kSrcA, .len = 5000U, .flags = 0U},
        VirtqDesc{.addr = kSrcB, .len = 1500U, .flags = 0U},
    };
    std::vector<uint8_t> streamed;
    size_t chunk_calls = 0U;
    bool dma_ok = false;
    const size_t n_full = stream_chain.StreamReadable(
        access, 16384U,
        [&](std::span<const uint8_t> chunk) {
          ++chunk_calls;
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        },
        dma_ok);
    EXPECT_TRUE(dma_ok);
    EXPECT_EQ(n_full, expected_stream.size());
    EXPECT_GE(chunk_calls, 3U);  // 4096 + 904 + 1500.
    EXPECT_EQ(streamed, expected_stream);

    // `StreamReadable`: clean truncation at `max_bytes` with `dma_ok == true`.
    streamed.clear();
    const size_t n_trunc = stream_chain.StreamReadable(
        access, 4500U,
        [&](std::span<const uint8_t> chunk) {
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        },
        dma_ok);
    EXPECT_TRUE(dma_ok);
    EXPECT_EQ(n_trunc, 4500U);
    EXPECT_EQ(std::memcmp(streamed.data(), expected_stream.data(), 4500U), 0);

    // `StreamReadable`: `UINT64_MAX` address-offset overflow guard (`dma_ok == false`).
    VirtqChain overflow_stream{};
    overflow_stream.descs = {
        VirtqDesc{.addr = std::numeric_limits<uint64_t>::max() - 4ULL, .len = 16U, .flags = 0U},
    };
    streamed.clear();
    const size_t n_overflow = overflow_stream.StreamReadable(
        access, 64U,
        [&](std::span<const uint8_t> chunk) {
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        },
        dma_ok);
    EXPECT_FALSE(dma_ok);
    EXPECT_EQ(n_overflow, 0U);
    EXPECT_TRUE(streamed.empty());

    // `ScatterWritableSpans`: multi-span scatter crossing descriptor boundaries.
    const std::array<uint8_t, 12> hdr = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 20> body = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                                          31, 32, 33, 34, 35, 36, 37, 38, 39, 40};
    const std::array<std::span<const uint8_t>, 2> spans = {hdr, body};

    VirtqChain scatter_chain{};
    scatter_chain.descs = {
        VirtqDesc{.addr = kSrcA, .len = 64U, .flags = 0U},  // Readable (skipped).
        VirtqDesc{.addr = kDstA, .len = 10U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kUnmapped, .len = 0U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDstB, .len = 22U, .flags = VirtqDesc::kFlagWrite},
    };
    size_t written = 0U;
    ASSERT_TRUE(scatter_chain.ScatterWritableSpans(access, spans, written));
    EXPECT_EQ(written, 32U);

    std::array<uint8_t, 10> out_a{};
    std::array<uint8_t, 22> out_b{};
    ASSERT_TRUE(access.DmaRead(kDstA, out_a.data(), out_a.size()));
    ASSERT_TRUE(access.DmaRead(kDstB, out_b.data(), out_b.size()));
    EXPECT_EQ(std::memcmp(out_a.data(), hdr.data(), 10U), 0);
    EXPECT_EQ(std::memcmp(out_b.data(), hdr.data() + 10U, 2U), 0);
    EXPECT_EQ(std::memcmp(out_b.data() + 2U, body.data(), 20U), 0);

    // Partial DMA failure reports exact `out_written` committed before error.
    VirtqChain partial_fail{};
    partial_fail.descs = {
        VirtqDesc{.addr = kDstA, .len = 8U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kUnmapped, .len = 16U, .flags = VirtqDesc::kFlagWrite},
    };
    EXPECT_FALSE(partial_fail.ScatterWritable(access, body, written));
    EXPECT_EQ(written, 8U);

    // `UINT64_MAX` address-offset overflow guard in `ScatterToDescs`.
    const std::array<VirtqDesc, 1> wrap_desc = {
        VirtqDesc{.addr = std::numeric_limits<uint64_t>::max() - 2ULL,
                  .len = 16U,
                  .flags = VirtqDesc::kFlagWrite},
    };
    EXPECT_FALSE(VirtqChain::ScatterToDescs(access, wrap_desc, hdr, written));
    EXPECT_EQ(written, 0U);

    // Valid standalone `ScatterToDescs`.
    const std::array<VirtqDesc, 2> good_descs = {
        VirtqDesc{.addr = kDstA + 64ULL, .len = 5U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDstB + 64ULL, .len = 16U, .flags = VirtqDesc::kFlagWrite},
    };
    ASSERT_TRUE(VirtqChain::ScatterToDescs(access, good_descs, hdr, written));
    EXPECT_EQ(written, hdr.size());
  });

  // 4. `VirtioConsoleBackend::DrainRx` partial-DMA rollback preserves unsent
  //    bytes in exact FIFO order for the subsequent valid RX descriptor.
  {
    AddressSpace cbus(kDramBase, kDramSize);
    Plic cplic;
    auto console_ptr = std::make_unique<prism::VirtioConsoleBackend>();
    prism::VirtioConsoleBackend* console = console_ptr.get();
    VirtioMmioDevice cdev(cbus, cplic, 3U, std::move(console_ptr));

    constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
    constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
    constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
    constexpr uint64_t kRxBuf1 = kDramBase + 0x4000ULL;
    constexpr uint64_t kRxBuf2 = kDramBase + 0x5000ULL;
    constexpr uint64_t kBadAddr = kDramBase + kDramSize + 0x1000ULL;

    SetupVirtioV2Queue(cdev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioConsoleBackend::kQueueRx);

    // Queue "ABCDEFGH" into the console RX FIFO while no RX buffers are posted.
    cdev.WithLockedAccess([&](VirtioTransportAccess& access) {
      for (const char ch : std::string_view("ABCDEFGH")) {
        console->PushRxByte(static_cast<uint8_t>(ch), access);
      }
    });

    // Chain 0: 3 valid writable bytes followed by 5 unmapped bytes -> commits
    // strictly "ABC" and retains "DEFGH" at the front of `rx_buffer_`.
    WriteVirtqDesc(cbus, kRxDesc, 0U, kRxBuf1, 3U, kVirtqDescFlagNext | kVirtqDescFlagWrite, 1U);
    WriteVirtqDesc(cbus, kRxDesc, 1U, kBadAddr, 5U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(cbus, kRxAvail + 4ULL, 0U);
    WriteDramU16(cbus, kRxAvail + 2ULL, 1U);
    cdev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueRx);

    EXPECT_EQ(ReadDramU16(cbus, kRxUsed + 2ULL), 1U);
    EXPECT_EQ(ReadDramU32(cbus, kRxUsed + 8ULL), 3U);
    EXPECT_EQ(std::memcmp(cbus.DramHostPtr(kRxBuf1, 3U), "ABC", 3U), 0);

    // Chain 1: valid 8-byte buffer receives the remaining "DEFGH" intact.
    WriteVirtqDesc(cbus, kRxDesc, 2U, kRxBuf2, 8U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(cbus, kRxAvail + 6ULL, 2U);
    WriteDramU16(cbus, kRxAvail + 2ULL, 2U);
    cdev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueRx);

    EXPECT_EQ(ReadDramU16(cbus, kRxUsed + 2ULL), 2U);
    EXPECT_EQ(ReadDramU32(cbus, kRxUsed + 16ULL), 5U);
    EXPECT_EQ(std::memcmp(cbus.DramHostPtr(kRxBuf2, 5U), "DEFGH", 5U), 0);
  }
}

TEST(VirtioBlkAsyncTest, FlushBarrierResetWithQueuedWritesWakesWithoutDeadlock) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;

  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  backend->AttachMemoryImage(std::vector<uint8_t>(32U * 512U, 0x11U));

  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr));
  AsyncIoPool pool(/*num_workers=*/4U, /*max_queue_depth=*/64U);
  backend->AttachAsyncIo(&pool, &blk.Transport());

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0xC000ULL;

  // Repeatedly enqueue interleaved `kReqOut` writes and `VIRTIO_BLK_T_FLUSH`
  // barriers, then immediately reset mid-flight. Locking `flush_mu_` around
  // `flush_cv_.notify_all()` in `OnReset()` guarantees prompt wakeup with zero
  // deadlock even when queued writes take `VirtioAsyncDispatcher`'s early abort.
  constexpr uint32_t kRounds = 24U;
  for (uint32_t round = 0U; round < kRounds; ++round) {
    WriteDramU16(bus, kAvailPaddr + 2ULL, 0U);
    WriteDramU16(bus, kUsedPaddr + 2ULL, 0U);
    SetupVirtioV2Queue(blk, 64U, kDescPaddr, kAvailPaddr, kUsedPaddr);

    uint16_t avail_count = 0U;
    uint16_t next_desc = 0U;
    for (uint16_t i = 0U; i < 8U; ++i) {
      const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(avail_count) * 32ULL;
      const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
      const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(avail_count) * 16ULL;

      WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTOut, static_cast<uint64_t>(i));
      std::memset(bus.DramHostPtr(data_paddr, 512U), static_cast<int>(0x20U + round), 512U);
      WriteVirtqDesc(bus, kDescPaddr, next_desc + 0U, req_paddr, 16U, kVirtqDescFlagNext,
                     next_desc + 1U);
      WriteVirtqDesc(bus, kDescPaddr, next_desc + 1U, data_paddr, 512U, kVirtqDescFlagNext,
                     next_desc + 2U);
      WriteVirtqDesc(bus, kDescPaddr, next_desc + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
      WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(avail_count) * 2ULL, next_desc);
      next_desc += 3U;
      ++avail_count;

      // Interleave a `VIRTIO_BLK_T_FLUSH` barrier after every 2 writes.
      if ((i & 1U) == 1U) {
        const uint64_t flush_req = kReqBase + static_cast<uint64_t>(avail_count) * 32ULL;
        const uint64_t flush_status = kStatusBase + static_cast<uint64_t>(avail_count) * 16ULL;
        WriteVirtioBlkReq(bus, flush_req, VirtioBlkBackend::kReqFlush, 0ULL);
        WriteVirtqDesc(bus, kDescPaddr, next_desc + 0U, flush_req, 16U, kVirtqDescFlagNext,
                       next_desc + 1U);
        WriteVirtqDesc(bus, kDescPaddr, next_desc + 1U, flush_status, 1U, kVirtqDescFlagWrite, 0U);
        WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(avail_count) * 2ULL,
                     next_desc);
        next_desc += 2U;
        ++avail_count;
      }
    }

    WriteDramU16(bus, kAvailPaddr + 2ULL, avail_count);
    blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

    // Issue guest `Status = 0` reset and assert it returns promptly (no deadlock).
    std::promise<void> reset_done;
    auto reset_fut = reset_done.get_future();
    std::thread reset_thread([&]() {
      blk.Write(VirtioMmioDevice::kRegStatus, 4, 0ULL);
      reset_done.set_value();
    });
    ASSERT_EQ(reset_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    reset_thread.join();
    EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);
  }

  // Verify post-reset `kReqOut` + `VIRTIO_BLK_T_FLUSH` still completes cleanly
  // (confirming `active_write_seqs_` was properly cleared by `on_drained`).
  WriteDramU16(bus, kAvailPaddr + 2ULL, 0U);
  WriteDramU16(bus, kUsedPaddr + 2ULL, 0U);
  SetupVirtioV2Queue(blk, 16U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  WriteVirtioBlkReq(bus, kReqBase, kVirtioBlkTOut, 0ULL);
  std::memset(bus.DramHostPtr(kDataBase, 512U), 0x7DU, 512U);
  ASSERT_TRUE(bus.WritePhys(kStatusBase, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqBase, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kDataBase, 512U, kVirtqDescFlagNext, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusBase, 1U, kVirtqDescFlagWrite, 0U);

  WriteVirtioBlkReq(bus, kReqBase + 32ULL, VirtioBlkBackend::kReqFlush, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusBase + 16ULL, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 3U, kReqBase + 32ULL, 16U, kVirtqDescFlagNext, 4U);
  WriteVirtqDesc(bus, kDescPaddr, 4U, kStatusBase + 16ULL, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 6ULL, 3U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 2U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) == 2U;
  }));
  EXPECT_EQ(ReadDramU8(bus, kStatusBase), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kStatusBase + 16ULL), kVirtioBlkSOk);

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

}  // namespace
