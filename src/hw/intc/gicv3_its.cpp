// =============================================================================
// hw/intc/gicv3_its.cpp — ARM GICv3 Interrupt Translation Service Implementation
// =============================================================================

#include "hw/intc/gicv3_its.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "core/types.hpp"

namespace prism {
namespace {

// GICv3 architectural `PIDR2` (`ArchRev = 3`, JEDEC ARM) and ARM Ltd `IIDR`.
constexpr uint32_t kGicv3Pidr2 = (0x3U << 4) | 0xBU;
constexpr uint32_t kGicv3Iidr = 0x0001'043BU;

// `GITS_BASER<n>` read-only identity fields (`Type` in `[58:56]`, `Entry_Size - 1` in `[52:48]`).
constexpr uint64_t kBaserRoMask = (uint64_t{0x7} << 56) | (uint64_t{0x1F} << 48);
constexpr uint64_t kBaser0Reset = (uint64_t{1} << 56) | (uint64_t{7} << 48);  // Devices, 8B entries
constexpr uint64_t kBaser1Reset =
    (uint64_t{4} << 56) | (uint64_t{7} << 48);  // Collections, 8B entries

// `GITS_CBASER` / `GITS_CWRITER` / `GITS_CREADR` masks.
constexpr uint64_t kCbaserValidBit = uint64_t{1} << 63;
constexpr uint64_t kCbaserAddrMask = 0x000F'FFFF'FFFF'F000ULL;
constexpr uint64_t kCmdOffsetMask = 0x000F'FFE0ULL;  // 32-byte aligned command ring offset

// `GITS_TYPER`:
//   - Physical = 1 (bit 0)
//   - ITT_entry_size = 7 (8 bytes, bits [7:4])
//   - ID_bits = 15 (16-bit EventID / LPI INTID, bits [12:8])
//   - Devbits = 15 (16-bit PCI BDF DeviceID, bits [17:13])
//   - PTA = 0 (bit 19: MAPC target address is `GICR_TYPER.Processor_Number`)
//   - HCC = 0 (bits [31:24]: all collections mapped via `BASER1`)
//   - CIDbits = 15 (bits [35:32]) + CIL = 1 (bit 36): 16-bit Collection IDs
constexpr uint64_t kGitsTyper = (uint64_t{1} << 0) | (uint64_t{7} << 4) | (uint64_t{15} << 8) |
                                (uint64_t{15} << 13) | (uint64_t{15} << 32) | (uint64_t{1} << 36);

uint64_t LoadLe64(const uint8_t* ptr) noexcept {
  uint64_t val = 0ULL;
  std::memcpy(&val, ptr, sizeof(val));
  return val;
}

}  // namespace

Gicv3Its::Gicv3Its(uint32_t num_cpus, Gicv3LpiSink& sink)
    : num_cpus_(std::clamp(num_cpus, 1U, kMaxCpus)), sink_(sink) {
  ResetLocked();
}

void Gicv3Its::ResetLocked() noexcept {
  enabled_ = false;
  cbaser_ = 0ULL;
  cwriter_ = 0ULL;
  creadr_ = 0ULL;
  baser_.fill(0ULL);
  baser_[0] = kBaser0Reset;
  baser_[1] = kBaser1Reset;

  mapped_devices_.clear();
  collections_.clear();
  itt_.clear();
}

uint64_t Gicv3Its::ReadReg64Slice(uint64_t reg, uint64_t offset, uint8_t size) noexcept {
  if (size == 8U && (offset & 7ULL) == 0ULL) {
    return reg;
  }
  const uint64_t shift = (offset & 7ULL) * 8ULL;
  return (reg >> shift) & WidthMask(size);
}

void Gicv3Its::WriteReg64Slice(uint64_t& reg, uint64_t offset, uint8_t size,
                               uint64_t value) noexcept {
  if (size == 8U && (offset & 7ULL) == 0ULL) {
    reg = value;
    return;
  }
  const uint64_t shift = (offset & 7ULL) * 8ULL;
  const uint64_t mask = WidthMask(size) << shift;
  reg = (reg & ~mask) | ((value << shift) & mask);
}

uint64_t Gicv3Its::ReadMmioLocked(uint64_t offset, uint8_t size) const noexcept {
  if (offset == kRegCtlr) {
    // Report `Quiescent = 1` (bit 31) whenever disabled or all queued commands
    // have drained so Linux's `its_force_quiescent()` never stalls.
    const bool quiescent = !enabled_ || (creadr_ == cwriter_);
    return (enabled_ ? 1ULL : 0ULL) | (quiescent ? (uint64_t{1} << 31) : 0ULL);
  }

  if (offset == kRegIidr) {
    return kGicv3Iidr;
  }

  if (offset >= kRegTyper && offset < kRegTyper + 8ULL) {
    return ReadReg64Slice(kGitsTyper, offset, size);
  }

  if (offset >= kRegCbaser && offset < kRegCbaser + 8ULL) {
    return ReadReg64Slice(cbaser_, offset, size);
  }

  if (offset >= kRegCwriter && offset < kRegCwriter + 8ULL) {
    return ReadReg64Slice(cwriter_, offset, size);
  }

  if (offset >= kRegCreadr && offset < kRegCreadr + 8ULL) {
    // Bit 0 (`Stalled`) is always 0 because commands drain synchronously.
    return ReadReg64Slice(creadr_ & kCmdOffsetMask, offset, size);
  }

  if (offset >= kRegBaser0 && offset < kRegBaser0 + 64ULL) {
    const size_t idx = static_cast<size_t>((offset - kRegBaser0) >> 3);
    return ReadReg64Slice(baser_[idx], offset, size);
  }

  if (offset == kRegPidr2) {
    return kGicv3Pidr2;
  }

  return 0ULL;
}

bool Gicv3Its::WriteMmioLocked(uint64_t offset, uint8_t size, uint64_t value,
                               const AddressSpace* bus) {
  if (offset == kRegCtlr) {
    const bool was_enabled = enabled_;
    enabled_ = (value & 1ULL) != 0ULL;
    if (!was_enabled && enabled_) {
      return ProcessCommandsLocked(bus);
    }
    return false;
  }

  if (offset >= kRegCbaser && offset < kRegCbaser + 8ULL) {
    WriteReg64Slice(cbaser_, offset, size, value);
    // Writing `GITS_CBASER` resets the hardware read pointer to the ring start.
    creadr_ = 0ULL;
    return false;
  }

  if (offset >= kRegCwriter && offset < kRegCwriter + 8ULL) {
    WriteReg64Slice(cwriter_, offset, size, value);
    cwriter_ &= kCmdOffsetMask;
    // Drain synchronously on full 64-bit writes or writes touching the low word.
    if (enabled_ && ((offset & 7ULL) == 0ULL)) {
      return ProcessCommandsLocked(bus);
    }
    return false;
  }

  if (offset >= kRegBaser0 && offset < kRegBaser0 + 64ULL) {
    const size_t idx = static_cast<size_t>((offset - kRegBaser0) >> 3);
    if (idx < 2U) {
      // Preserve read-only `Type` and `Entry_Size` while retaining all guest-
      // programmed page-size, shareability, cacheability, indirect, and base bits.
      const uint64_t ro_bits = baser_[idx] & kBaserRoMask;
      WriteReg64Slice(baser_[idx], offset, size, value);
      baser_[idx] = (baser_[idx] & ~kBaserRoMask) | ro_bits;
    }
    return false;
  }

  if (offset == kTranslaterOffset) {
    // Direct MMIO fallback write to `GITS_TRANSLATER` (DeviceID = 0).
    return TranslateMsiLocked(/*device_id=*/0U, static_cast<uint32_t>(value));
  }

  return false;
}

bool Gicv3Its::ResolveCollectionCpuLocked(uint16_t icid, uint32_t& cpu_out) const noexcept {
  const auto it = collections_.find(icid);
  if (it == collections_.end() || it->second >= num_cpus_) {
    return false;
  }
  cpu_out = it->second;
  return true;
}

bool Gicv3Its::TranslateMsiLocked(uint32_t device_id, uint32_t event_id) {
  if (!enabled_) {
    return false;
  }
  if (!mapped_devices_.contains(device_id)) {
    return false;
  }

  const auto it = itt_.find(MakeIttKey(device_id, event_id));
  if (it == itt_.end()) {
    return false;
  }

  uint32_t target_cpu = 0U;
  if (!ResolveCollectionCpuLocked(it->second.icid, target_cpu)) {
    return false;
  }

  return sink_.SetLpiPendingLocked(target_cpu, it->second.pintid, true);
}

bool Gicv3Its::ProcessCommandsLocked(const AddressSpace* bus) {
  if (!enabled_ || bus == nullptr || (cbaser_ & kCbaserValidBit) == 0ULL) {
    return false;
  }

  const uint64_t ring_base = cbaser_ & kCbaserAddrMask;
  const uint64_t ring_bytes = ((cbaser_ & 0xFFULL) + 1ULL) * 4096ULL;
  if (ring_bytes == 0ULL || cwriter_ >= ring_bytes) {
    return false;
  }

  bool any_wake = false;
  uint32_t processed = 0U;
  while (creadr_ != cwriter_ && processed < kMaxCommandsPerDrain) {
    if (creadr_ + 32ULL > ring_bytes) {
      creadr_ = 0ULL;
      if (creadr_ == cwriter_) {
        break;
      }
    }

    const uint8_t* const cmd_ptr = bus->DramHostPtr(ring_base + creadr_, 32U);
    if (cmd_ptr == nullptr) {
      // Malformed command ring pointing outside guest DRAM: advance to stop spinning.
      creadr_ = cwriter_;
      break;
    }

    const uint64_t dw0 = LoadLe64(cmd_ptr + 0U);
    const uint64_t dw1 = LoadLe64(cmd_ptr + 8U);
    const uint64_t dw2 = LoadLe64(cmd_ptr + 16U);
    const uint64_t dw3 = LoadLe64(cmd_ptr + 24U);

    if (ExecuteCommandLocked(dw0, dw1, dw2, dw3)) {
      any_wake = true;
    }

    creadr_ = (creadr_ + 32ULL) % ring_bytes;
    ++processed;
  }

  return any_wake;
}

bool Gicv3Its::ExecuteCommandLocked(uint64_t dw0, uint64_t dw1, uint64_t dw2, uint64_t dw3) {
  const uint8_t opcode = static_cast<uint8_t>(dw0 & 0xFFULL);
  const uint32_t dev_id = static_cast<uint32_t>(dw0 >> 32);

  switch (opcode) {
    case kCmdMapd: {
      const bool valid = ((dw2 >> 63) & 1ULL) != 0ULL;
      if (valid) {
        mapped_devices_.insert(dev_id);
      } else {
        mapped_devices_.erase(dev_id);
        for (auto it = itt_.begin(); it != itt_.end();) {
          if (static_cast<uint32_t>(it->first >> 32) == dev_id) {
            uint32_t cpu_id = 0U;
            if (ResolveCollectionCpuLocked(it->second.icid, cpu_id)) {
              (void)sink_.DiscardLpiLocked(cpu_id, it->second.pintid);
            }
            it = itt_.erase(it);
          } else {
            ++it;
          }
        }
      }
      return false;
    }

    case kCmdMapc: {
      const uint16_t icid = static_cast<uint16_t>(dw2 & 0xFFFFULL);
      const uint32_t target_cpu = static_cast<uint32_t>((dw2 >> 16) & 0xFFFFULL);
      const bool valid = ((dw2 >> 63) & 1ULL) != 0ULL;
      if (!valid) {
        collections_.erase(icid);
        return false;
      }
      if (target_cpu < num_cpus_) {
        const auto prev = collections_.find(icid);
        const bool moved = (prev != collections_.end() && prev->second != target_cpu);
        const uint32_t old_cpu = moved ? prev->second : target_cpu;
        collections_[icid] = target_cpu;

        if (moved) {
          bool wake = false;
          for (const auto& [key, entry] : itt_) {
            (void)key;
            if (entry.icid == icid && sink_.MoveLpiLocked(old_cpu, target_cpu, entry.pintid)) {
              wake = true;
            }
          }
          return wake;
        }
      }
      return false;
    }

    case kCmdMapti:
    case kCmdMapi: {
      if (!mapped_devices_.contains(dev_id)) {
        return false;
      }
      const uint32_t event_id = static_cast<uint32_t>(dw1 & 0xFFFF'FFFFULL);
      const uint32_t pintid = (opcode == kCmdMapti) ? static_cast<uint32_t>(dw1 >> 32) : event_id;
      const uint16_t icid = static_cast<uint16_t>(dw2 & 0xFFFFULL);
      if (pintid < kFirstLpi || pintid >= kMaxIntidExclusive) {
        return false;
      }

      itt_[MakeIttKey(dev_id, event_id)] = IttEntry{.pintid = pintid, .icid = icid};

      uint32_t target_cpu = 0U;
      if (ResolveCollectionCpuLocked(icid, target_cpu)) {
        return sink_.RefreshLpiConfigLocked(target_cpu, pintid);
      }
      return false;
    }

    case kCmdInv: {
      const uint32_t event_id = static_cast<uint32_t>(dw1 & 0xFFFF'FFFFULL);
      const auto it = itt_.find(MakeIttKey(dev_id, event_id));
      if (it == itt_.end()) {
        return false;
      }
      uint32_t target_cpu = 0U;
      if (ResolveCollectionCpuLocked(it->second.icid, target_cpu)) {
        return sink_.RefreshLpiConfigLocked(target_cpu, it->second.pintid);
      }
      return false;
    }

    case kCmdInvall: {
      const uint16_t icid = static_cast<uint16_t>(dw2 & 0xFFFFULL);
      uint32_t target_cpu = 0U;
      if (ResolveCollectionCpuLocked(icid, target_cpu)) {
        return sink_.RefreshAllLpiConfigsLocked(target_cpu);
      }
      return false;
    }

    case kCmdDiscard: {
      const uint32_t event_id = static_cast<uint32_t>(dw1 & 0xFFFF'FFFFULL);
      const auto it = itt_.find(MakeIttKey(dev_id, event_id));
      if (it == itt_.end()) {
        return false;
      }
      uint32_t target_cpu = 0U;
      if (ResolveCollectionCpuLocked(it->second.icid, target_cpu)) {
        (void)sink_.DiscardLpiLocked(target_cpu, it->second.pintid);
      }
      itt_.erase(it);
      return false;
    }

    case kCmdClear: {
      const uint32_t event_id = static_cast<uint32_t>(dw1 & 0xFFFF'FFFFULL);
      const auto it = itt_.find(MakeIttKey(dev_id, event_id));
      if (it == itt_.end()) {
        return false;
      }
      uint32_t target_cpu = 0U;
      if (ResolveCollectionCpuLocked(it->second.icid, target_cpu)) {
        return sink_.SetLpiPendingLocked(target_cpu, it->second.pintid, false);
      }
      return false;
    }

    case kCmdInt: {
      const uint32_t event_id = static_cast<uint32_t>(dw1 & 0xFFFF'FFFFULL);
      return TranslateMsiLocked(dev_id, event_id);
    }

    case kCmdMovi: {
      const uint32_t event_id = static_cast<uint32_t>(dw1 & 0xFFFF'FFFFULL);
      const uint16_t new_icid = static_cast<uint16_t>(dw2 & 0xFFFFULL);
      const auto it = itt_.find(MakeIttKey(dev_id, event_id));
      if (it == itt_.end()) {
        return false;
      }
      uint32_t old_cpu = 0U;
      uint32_t new_cpu = 0U;
      const bool had_old = ResolveCollectionCpuLocked(it->second.icid, old_cpu);
      it->second.icid = new_icid;
      if (ResolveCollectionCpuLocked(new_icid, new_cpu) && had_old && old_cpu != new_cpu) {
        return sink_.MoveLpiLocked(old_cpu, new_cpu, it->second.pintid);
      }
      return false;
    }

    case kCmdMovall: {
      const uint32_t rd1 = static_cast<uint32_t>((dw2 >> 16) & 0xFFFFULL);
      const uint32_t rd2 = static_cast<uint32_t>((dw3 >> 16) & 0xFFFFULL);
      if (rd1 >= num_cpus_ || rd2 >= num_cpus_ || rd1 == rd2) {
        return false;
      }
      bool wake = false;
      for (auto& [icid, cpu] : collections_) {
        if (cpu == rd1) {
          cpu = rd2;
        }
      }
      for (const auto& [key, entry] : itt_) {
        (void)key;
        uint32_t cpu_id = 0U;
        if (ResolveCollectionCpuLocked(entry.icid, cpu_id) && cpu_id == rd2) {
          if (sink_.MoveLpiLocked(rd1, rd2, entry.pintid)) {
            wake = true;
          }
        }
      }
      return wake;
    }

    case kCmdSync:
    default:
      return false;
  }
}

}  // namespace prism
