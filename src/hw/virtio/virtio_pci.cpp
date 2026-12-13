// =============================================================================
// hw/virtio/virtio_pci.cpp — Thin VirtIO-PCI Modern 1.2 Transport Adapter (§4.1)
// =============================================================================

#include "hw/virtio/virtio_pci.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

uint32_t ClassCodeForVirtioDevice(uint32_t virtio_dev_id) noexcept {
  switch (virtio_dev_id) {
    case 1U:   // VirtIO-net
      return 0x020000U;
    case 2U:   // VirtIO-blk
      return 0x010000U;
    case 3U:   // VirtIO-console
      return 0x078000U;
    case 4U:   // VirtIO-rng
      return 0x00FF00U;
    case 16U:  // VirtIO-gpu
      return 0x038000U;
    case 18U:  // VirtIO-input
      return 0x098000U;
    case 25U:  // VirtIO-snd
      return 0x040100U;
    case 26U:  // VirtIO-fs
      return 0x018000U;
    default:
      return 0x00FF00U;
  }
}

void WriteLe32(uint8_t* dst, uint32_t val) noexcept {
  dst[0] = static_cast<uint8_t>(val & 0xFFU);
  dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFU);
  dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFU);
  dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFU);
}

void WriteLe16(uint8_t* dst, uint16_t val) noexcept {
  dst[0] = static_cast<uint8_t>(val & 0xFFU);
  dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFU);
}

void WriteLe64(uint8_t* dst, uint64_t val) noexcept {
  WriteLe32(dst, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
  WriteLe32(dst + 4U, static_cast<uint32_t>(val >> 32));
}

}  // namespace

PciDeviceId VirtioPciDevice::BuildPciId(const VirtioDeviceBackend* backend) noexcept {
  const uint32_t dev_id = (backend != nullptr) ? backend->DeviceId() : 0U;
  return PciDeviceId{
      .vendor_id = kVendorIdVirtio,
      .device_id = static_cast<uint16_t>(kModernDeviceIdBase + dev_id),
      .revision_id = kModernRevisionId,
      .class_code = ClassCodeForVirtioDevice(dev_id),
      .subsystem_vendor_id = kVendorIdVirtio,
      .subsystem_id = static_cast<uint16_t>(dev_id),
      .interrupt_pin = 1U,  // INTA; swizzled across PLIC 32..35 by `PciHostBridge`.
  };
}

VirtioPciDevice::VirtioPciDevice(AddressSpace& bus, std::unique_ptr<VirtioDeviceBackend> backend,
                                 std::function<void(uint64_t paddr)> on_code_page_write)
    : PciDevice(BuildPciId(backend.get())),
      num_queues_(backend != nullptr ? static_cast<uint16_t>(backend->QueueConfigs().size()) : 0U),
      queue_msix_vectors_(num_queues_ > 0U ? std::make_unique<std::atomic<uint16_t>[]>(num_queues_)
                                           : nullptr),
      transport_(
          bus, [this](bool level) { SetIntxLevel(level); }, std::move(backend),
          std::move(on_code_page_write), /*init_queue_size_to_max=*/true) {
  ResetMsixVectors();

  (void)RegisterBar(kBarIndex, kBarSize, /*is_64bit=*/true, /*prefetchable=*/false);
  (void)RegisterBar(kMsixBarIndex, kMsixBarSize, /*is_64bit=*/true, /*prefetchable=*/false);

  if (const auto shm = transport_.SharedMemoryRegion();
      shm.has_value() && shm->size >= PciDevice::kMinBarSize && std::has_single_bit(shm->size)) {
    if (RegisterBar(kShmBarIndex, shm->size, /*is_64bit=*/true, /*prefetchable=*/true)) {
      shm_region_ = *shm;
    }
  }

  RegisterVirtioCapabilities();

  const uint16_t msix_vectors = static_cast<uint16_t>(
      std::min<uint32_t>(1U + static_cast<uint32_t>(num_queues_), PciDevice::kMaxMsixVectors));
  (void)EnableMsix(msix_vectors, kMsixBarIndex, kMsixTableOffset, kMsixBarIndex, kMsixPbaOffset);

  transport_.SetMsixHooks(
      [this](uint64_t dirty_queue_mask) -> bool {
        if (!MsixEnabled()) {
          return false;
        }
        for (uint16_t q = 0U; q < num_queues_ && q < 64U; ++q) {
          if ((dirty_queue_mask & (uint64_t{1} << q)) == 0ULL) {
            continue;
          }
          const uint16_t vec = queue_msix_vectors_[q].load(std::memory_order_acquire);
          if (vec != kMsixNoVector) {
            TriggerMsix(vec);
          }
        }
        return true;
      },
      [this]() -> bool {
        if (!MsixEnabled()) {
          return false;
        }
        const uint16_t vec = config_msix_vector_.load(std::memory_order_acquire);
        if (vec != kMsixNoVector) {
          TriggerMsix(vec);
        }
        return true;
      },
      [this]() { ResetMsixVectors(); });
}

void VirtioPciDevice::ResetMsixVectors() noexcept {
  config_msix_vector_.store(kMsixNoVector, std::memory_order_release);
  for (uint16_t q = 0U; q < num_queues_; ++q) {
    queue_msix_vectors_[q].store(kMsixNoVector, std::memory_order_release);
  }
}

void VirtioPciDevice::RegisterVirtioCapabilities() {
  auto add_std_cap = [this](uint8_t cfg_type, uint32_t offset, uint32_t length) {
    // 14-byte body following `[cap_vndr=0x09, cap_next]` -> 16-byte capability.
    std::array<uint8_t, 14> body{};
    body[0] = 16U;       // `cap_len`
    body[1] = cfg_type;  // `cfg_type`
    body[2] = kBarIndex;
    body[3] = 0U;        // `id`
    WriteLe32(body.data() + 6U, offset);
    WriteLe32(body.data() + 10U, length);
    (void)AddCapability(kPciCapIdVendor, body);
  };

  add_std_cap(kCapTypeCommonCfg, kCommonCfgOffset, kRegionLength);

  // `VIRTIO_PCI_CAP_NOTIFY_CFG` appends a 4-byte `notify_off_multiplier` (20 B total).
  {
    std::array<uint8_t, 18> body{};
    body[0] = 20U;  // `cap_len`
    body[1] = kCapTypeNotifyCfg;
    body[2] = kBarIndex;
    body[3] = 0U;
    WriteLe32(body.data() + 6U, kNotifyCfgOffset);
    WriteLe32(body.data() + 10U, kRegionLength);
    WriteLe32(body.data() + 14U, kNotifyOffMultiplier);
    (void)AddCapability(kPciCapIdVendor, body);
  }

  add_std_cap(kCapTypeIsrCfg, kIsrCfgOffset, kRegionLength);
  add_std_cap(kCapTypeDeviceCfg, kDeviceCfgOffset, kRegionLength);

  // VirtIO 1.2 §4.1.4.7 `struct virtio_pci_cap64` (24 B total = 2 B header +
  // 22 B body) advertising an optional shared memory window in BAR4.
  if (shm_region_.has_value()) {
    std::array<uint8_t, 22> body{};
    body[0] = 24U;  // `cap_len`
    body[1] = kCapTypeSharedMemoryCfg;
    body[2] = kShmBarIndex;
    body[3] = shm_region_->id;
    WriteLe32(body.data() + 6U, 0U);   // `offset_lo`
    WriteLe32(body.data() + 10U, static_cast<uint32_t>(shm_region_->size & 0xFFFF'FFFFULL));
    WriteLe32(body.data() + 14U, 0U);  // `offset_hi`
    WriteLe32(body.data() + 18U, static_cast<uint32_t>(shm_region_->size >> 32U));
    (void)AddCapability(kPciCapIdVendor, body);
  }
}

void VirtioPciDevice::OnReset() {
  transport_.Reset();
}

uint64_t VirtioPciDevice::ReadCommonCfg(uint64_t offset, uint8_t size) const {
  if (!IsValidAccessSize(size) || offset >= kCommonCfgSize || size > kCommonCfgSize - offset) {
    return 0ULL;
  }

  // Materialize the 56-byte `virtio_pci_common_cfg` image cleanly so any
  // 1/2/4/8-byte aligned or combined read returns exact little-endian bytes.
  std::array<uint8_t, kCommonCfgSize> cfg{};
  const uint32_t qsel = transport_.ReadQueueSel();
  const uint16_t num_queues = transport_.NumQueues();
  const uint16_t notify_off = (qsel < num_queues) ? static_cast<uint16_t>(qsel) : uint16_t{0U};

  const bool msix_on = MsixEnabled();
  const uint16_t cfg_vec =
      msix_on ? config_msix_vector_.load(std::memory_order_acquire) : kMsixNoVector;
  const uint16_t q_vec = (msix_on && qsel < num_queues_)
                             ? queue_msix_vectors_[qsel].load(std::memory_order_acquire)
                             : kMsixNoVector;

  WriteLe32(cfg.data() + kCommonDeviceFeatureSel, transport_.ReadDeviceFeaturesSel());
  WriteLe32(cfg.data() + kCommonDeviceFeature, transport_.ReadDeviceFeatures());
  WriteLe32(cfg.data() + kCommonDriverFeatureSel, transport_.ReadDriverFeaturesSel());
  WriteLe32(cfg.data() + kCommonDriverFeature, transport_.ReadDriverFeatures());
  WriteLe16(cfg.data() + kCommonConfigMsixVector, cfg_vec);
  WriteLe16(cfg.data() + kCommonNumQueues, num_queues);
  cfg[kCommonDeviceStatus] = transport_.ReadStatus();
  cfg[kCommonConfigGeneration] = transport_.ReadConfigGeneration();
  WriteLe16(cfg.data() + kCommonQueueSelect, static_cast<uint16_t>(qsel));
  WriteLe16(cfg.data() + kCommonQueueSize, static_cast<uint16_t>(transport_.ReadQueueSize()));
  WriteLe16(cfg.data() + kCommonQueueMsixVector, q_vec);
  WriteLe16(cfg.data() + kCommonQueueEnable,
            transport_.ReadQueueReady() ? uint16_t{1U} : uint16_t{0U});
  WriteLe16(cfg.data() + kCommonQueueNotifyOff, notify_off);
  WriteLe64(cfg.data() + kCommonQueueDescLow, transport_.ReadQueueDesc());
  WriteLe64(cfg.data() + kCommonQueueDriverLow, transport_.ReadQueueDriver());
  WriteLe64(cfg.data() + kCommonQueueDeviceLow, transport_.ReadQueueDevice());

  uint64_t out = 0ULL;
  std::memcpy(&out, cfg.data() + offset, size);
  return out;
}

void VirtioPciDevice::WriteCommonCfg(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= kCommonCfgSize || size > kCommonCfgSize - offset) {
    return;
  }

  switch (offset) {
    case kCommonDeviceFeatureSel:
      if (size == 4U) {
        transport_.WriteDeviceFeaturesSel(static_cast<uint32_t>(value));
      }
      return;

    case kCommonDriverFeatureSel:
      if (size == 4U) {
        transport_.WriteDriverFeaturesSel(static_cast<uint32_t>(value));
      }
      return;

    case kCommonDriverFeature:
      if (size == 4U) {
        transport_.WriteDriverFeatures(static_cast<uint32_t>(value));
      }
      return;

    case kCommonConfigMsixVector:
      if (size == 2U) {
        const uint16_t req = static_cast<uint16_t>(value & 0xFFFFU);
        const uint16_t assigned = (MsixEnabled() && req < MsixVectorCount()) ? req : kMsixNoVector;
        config_msix_vector_.store(assigned, std::memory_order_release);
      }
      return;

    case kCommonDeviceStatus:
      if (size == 1U) {
        transport_.WriteStatus(static_cast<uint8_t>(value & 0xFFU));
      }
      return;

    case kCommonQueueSelect:
      if (size == 2U) {
        transport_.WriteQueueSel(static_cast<uint32_t>(value & 0xFFFFU));
      }
      return;

    case kCommonQueueSize:
      if (size == 2U) {
        transport_.WriteQueueSize(static_cast<uint32_t>(value & 0xFFFFU));
      }
      return;

    case kCommonQueueMsixVector:
      if (size == 2U) {
        const uint32_t qsel = transport_.ReadQueueSel();
        if (qsel < num_queues_) {
          const uint16_t req = static_cast<uint16_t>(value & 0xFFFFU);
          const uint16_t assigned =
              (MsixEnabled() && req < MsixVectorCount()) ? req : kMsixNoVector;
          queue_msix_vectors_[qsel].store(assigned, std::memory_order_release);
        }
      }
      return;

    case kCommonQueueEnable:
      if (size == 2U) {
        transport_.WriteQueueReady((value & 0xFFFFU) != 0ULL);
      }
      return;

    case kCommonQueueDescLow:
      if (size == 4U) {
        transport_.WriteQueueDescLow(static_cast<uint32_t>(value));
      } else if (size == 8U) {
        transport_.WriteQueueDesc(value);
      }
      return;

    case kCommonQueueDescHigh:
      if (size == 4U) {
        transport_.WriteQueueDescHigh(static_cast<uint32_t>(value));
      }
      return;

    case kCommonQueueDriverLow:
      if (size == 4U) {
        transport_.WriteQueueDriverLow(static_cast<uint32_t>(value));
      } else if (size == 8U) {
        transport_.WriteQueueDriver(value);
      }
      return;

    case kCommonQueueDriverHigh:
      if (size == 4U) {
        transport_.WriteQueueDriverHigh(static_cast<uint32_t>(value));
      }
      return;

    case kCommonQueueDeviceLow:
      if (size == 4U) {
        transport_.WriteQueueDeviceLow(static_cast<uint32_t>(value));
      } else if (size == 8U) {
        transport_.WriteQueueDevice(value);
      }
      return;

    case kCommonQueueDeviceHigh:
      if (size == 4U) {
        transport_.WriteQueueDeviceHigh(static_cast<uint32_t>(value));
      }
      return;

    default:
      return;
  }
}

uint64_t VirtioPciDevice::BarRead(uint8_t bar_idx, uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size)) {
    return 0ULL;
  }

  if (bar_idx == kShmBarIndex) {
    if (!shm_region_.has_value() || offset >= shm_region_->size ||
        static_cast<uint64_t>(size) > shm_region_->size - offset) {
      return 0ULL;
    }
    return transport_.ReadShm(offset, size);
  }

  if (bar_idx == kMsixBarIndex) {
    if (offset >= kMsixBarSize) {
      return 0ULL;
    }
    if (offset < kMsixPbaOffset) {
      return ReadMsixTable(offset - kMsixTableOffset, size);
    }
    return ReadMsixPba(offset - kMsixPbaOffset, size);
  }

  if (bar_idx != kBarIndex || offset >= kBarSize) {
    return 0ULL;
  }

  if (offset < kNotifyCfgOffset) {
    return ReadCommonCfg(offset - kCommonCfgOffset, size);
  }

  if (offset < kIsrCfgOffset) {
    // Notify region is write-only doorbell space.
    return 0ULL;
  }

  if (offset < kDeviceCfgOffset) {
    // VirtIO 1.2 §4.1.4.5: reading ISR status atomically returns latched bits,
    // clears them to zero, and deasserts the PCI INTx line.
    if (offset == kIsrCfgOffset) {
      return static_cast<uint64_t>(transport_.ConsumeInterruptStatus());
    }
    return 0ULL;
  }

  return transport_.ReadDeviceConfig(offset - kDeviceCfgOffset, size);
}

uint64_t VirtioPciDevice::BarPeek(uint8_t bar_idx, uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size)) {
    return 0ULL;
  }

  if (bar_idx == kShmBarIndex) {
    if (!shm_region_.has_value() || offset >= shm_region_->size ||
        static_cast<uint64_t>(size) > shm_region_->size - offset) {
      return 0ULL;
    }
    return transport_.PeekShm(offset, size);
  }

  if (bar_idx == kMsixBarIndex) {
    if (offset >= kMsixBarSize) {
      return 0ULL;
    }
    if (offset < kMsixPbaOffset) {
      return ReadMsixTable(offset - kMsixTableOffset, size);
    }
    return ReadMsixPba(offset - kMsixPbaOffset, size);
  }

  if (bar_idx != kBarIndex || offset >= kBarSize) {
    return 0ULL;
  }

  if (offset < kNotifyCfgOffset) {
    return ReadCommonCfg(offset - kCommonCfgOffset, size);
  }

  if (offset < kIsrCfgOffset) {
    return 0ULL;
  }

  if (offset < kDeviceCfgOffset) {
    // Side-effect-free debugger peek: MUST NOT clear ISR bits or lower INTx.
    if (offset == kIsrCfgOffset) {
      return static_cast<uint64_t>(transport_.ReadInterruptStatus());
    }
    return 0ULL;
  }

  return transport_.ReadDeviceConfig(offset - kDeviceCfgOffset, size);
}

void VirtioPciDevice::BarWrite(uint8_t bar_idx, uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size)) {
    return;
  }

  if (bar_idx == kShmBarIndex) {
    if (shm_region_.has_value() && offset < shm_region_->size &&
        static_cast<uint64_t>(size) <= shm_region_->size - offset) {
      transport_.WriteShm(offset, size, value);
    }
    return;
  }

  if (bar_idx == kMsixBarIndex) {
    if (offset < kMsixPbaOffset) {
      WriteMsixTable(offset - kMsixTableOffset, size, value);
    }
    return;
  }

  if (bar_idx != kBarIndex || offset >= kBarSize) {
    return;
  }

  if (offset < kNotifyCfgOffset) {
    WriteCommonCfg(offset - kCommonCfgOffset, size, value);
    return;
  }

  if (offset < kIsrCfgOffset) {
    const uint64_t notify_rel = offset - kNotifyCfgOffset;
    const uint32_t queue_idx = static_cast<uint32_t>(notify_rel / kNotifyOffMultiplier);
    transport_.NotifyQueue(queue_idx);
    return;
  }

  if (offset < kDeviceCfgOffset) {
    // ISR status is read-only.
    return;
  }

  transport_.WriteDeviceConfig(offset - kDeviceCfgOffset, size, value);
}

bool VirtioPciDevice::BarZeroBlock(uint8_t bar_idx, uint64_t offset, size_t len) {
  if (bar_idx != kShmBarIndex || !shm_region_.has_value() || len == 0U ||
      offset >= shm_region_->size || static_cast<uint64_t>(len) > shm_region_->size - offset) {
    return false;
  }

  return transport_.ZeroShmBlock(offset, len);
}

}  // namespace prism
