// =============================================================================
// hw/virtio/virtio_input.cpp — VirtIO 1.2 §5.8 Keyboard & Absolute Tablet Backend
// =============================================================================

#include "hw/virtio/virtio_input.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string_view>

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 2> kInputQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioInputBackend::kEventQueueMax},
    VirtqueueConfig{.max_size = VirtioInputBackend::kStatusQueueMax},
}};

struct InputDevidsWire {
  uint16_t bustype = 0x06U;  // `BUS_VIRTUAL`.
  uint16_t vendor = 0x0627U;
  uint16_t product = 0x0001U;
  uint16_t version = 0x0001U;
};
static_assert(sizeof(InputDevidsWire) == 8U);

struct InputAbsInfoWire {
  uint32_t min = 0U;
  uint32_t max = 0U;
  uint32_t fuzz = 0U;
  uint32_t flat = 0U;
  uint32_t res = 0U;
};
static_assert(sizeof(InputAbsInfoWire) == 20U);

struct InputEventWire {
  uint16_t type = 0U;
  uint16_t code = 0U;
  uint32_t value = 0U;
};
static_assert(sizeof(InputEventWire) == 8U);

void SetBit(std::array<uint8_t, VirtioInputBackend::kPayloadMaxBytes>& bitmap,
            uint16_t bit) noexcept {
  const size_t byte_idx = static_cast<size_t>(bit) / 8U;
  if (byte_idx < bitmap.size()) {
    bitmap[byte_idx] |= static_cast<uint8_t>(1U << (bit & 7U));
  }
}

uint8_t TrimmedBitmapSize(
    const std::array<uint8_t, VirtioInputBackend::kPayloadMaxBytes>& bitmap) noexcept {
  for (size_t i = bitmap.size(); i > 0U; --i) {
    if (bitmap[i - 1U] != 0U) {
      return static_cast<uint8_t>(i);
    }
  }
  return 0U;
}

}  // namespace

VirtioInputBackend::VirtioInputBackend(VirtioInputKind kind) : kind_(kind) {}

uint32_t VirtioInputBackend::DeviceId() const noexcept {
  return kDeviceIdInput;
}

uint64_t VirtioInputBackend::DeviceFeatures() const noexcept {
  return 0ULL;
}

std::span<const VirtqueueConfig> VirtioInputBackend::QueueConfigs() const noexcept {
  return kInputQueueConfigs;
}

void VirtioInputBackend::RefreshConfigPayload() {
  payload_.fill(0U);
  payload_size_ = 0U;

  auto set_string = [this](std::string_view text) {
    const size_t n = std::min(text.size(), payload_.size());
    std::memcpy(payload_.data(), text.data(), n);
    payload_size_ = static_cast<uint8_t>(n);
  };

  switch (select_) {
    case kCfgIdName:
      set_string(kind_ == VirtioInputKind::KEYBOARD ? "prism-rv VirtIO Keyboard"
                                                    : "prism-rv VirtIO Tablet");
      return;

    case kCfgIdSerial:
      set_string(kind_ == VirtioInputKind::KEYBOARD ? "prism-kbd-0" : "prism-tablet-0");
      return;

    case kCfgIdDevids: {
      InputDevidsWire ids{};
      ids.product = (kind_ == VirtioInputKind::KEYBOARD) ? uint16_t{0x0001U} : uint16_t{0x0002U};
      std::memcpy(payload_.data(), &ids, sizeof(ids));
      payload_size_ = static_cast<uint8_t>(sizeof(ids));
      return;
    }

    case kCfgPropBits:
      // No special input properties required for standard keyboard/tablet.
      return;

    case kCfgEvBits:
      if (subsel_ == kEvSyn) {
        SetBit(payload_, kSynReport);
        payload_size_ = TrimmedBitmapSize(payload_);
        return;
      }

      if (kind_ == VirtioInputKind::KEYBOARD) {
        if (subsel_ == kEvKey) {
          // Advertise standard Linux keyboard codes (`KEY_ESC=1` .. `KEY_COMPOSE=127`).
          for (uint16_t key = 1U; key <= 127U; ++key) {
            SetBit(payload_, key);
          }
          payload_size_ = TrimmedBitmapSize(payload_);
        } else if (subsel_ == kEvRep) {
          SetBit(payload_, 0U);  // `REP_DELAY`
          SetBit(payload_, 1U);  // `REP_PERIOD`
          payload_size_ = TrimmedBitmapSize(payload_);
        }
      } else {
        if (subsel_ == kEvKey) {
          SetBit(payload_, kBtnLeft);
          SetBit(payload_, kBtnRight);
          SetBit(payload_, kBtnMiddle);
          payload_size_ = TrimmedBitmapSize(payload_);
        } else if (subsel_ == kEvRel) {
          SetBit(payload_, kRelHwheel);
          SetBit(payload_, kRelWheel);
          payload_size_ = TrimmedBitmapSize(payload_);
        } else if (subsel_ == kEvAbs) {
          SetBit(payload_, kAbsX);
          SetBit(payload_, kAbsY);
          payload_size_ = TrimmedBitmapSize(payload_);
        }
      }
      return;

    case kCfgAbsInfo:
      if (kind_ == VirtioInputKind::TABLET && (subsel_ == kAbsX || subsel_ == kAbsY)) {
        InputAbsInfoWire abs{};
        abs.min = 0U;
        abs.max = kTabletAbsMax;
        std::memcpy(payload_.data(), &abs, sizeof(abs));
        payload_size_ = static_cast<uint8_t>(sizeof(abs));
      }
      return;

    default:
      return;
  }
}

uint64_t VirtioInputBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (size == 0U || offset >= kConfigSize) {
    return 0ULL;
  }

  std::array<uint8_t, kConfigSize> cfg{};
  cfg[0] = select_;
  cfg[1] = subsel_;
  cfg[2] = payload_size_;
  std::memcpy(cfg.data() + kPayloadOffset, payload_.data(), payload_.size());

  uint64_t out = 0ULL;
  const size_t copy_len = std::min<size_t>(size, cfg.size() - static_cast<size_t>(offset));
  std::memcpy(&out, cfg.data() + offset, copy_len);
  return out;
}

void VirtioInputBackend::WriteConfig(uint64_t offset, uint8_t size, uint64_t value) {
  if (size == 0U || offset >= kPayloadOffset) {
    return;
  }

  bool changed = false;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint64_t reg = offset + i;
    const uint8_t b = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
    if (reg == 0ULL) {
      select_ = b;
      changed = true;
    } else if (reg == 1ULL) {
      subsel_ = b;
      changed = true;
    }
  }

  if (changed) {
    RefreshConfigPayload();
  }
}

void VirtioInputBackend::PushEvents(std::span<const InputEvent> events,
                                    VirtioTransportAccess& transport) {
  for (const InputEvent& ev : events) {
    if (pending_events_.size() >= kMaxPendingEvents) {
      pending_events_.pop_front();
    }
    pending_events_.push_back(ev);
  }

  DrainEvents(transport);
}

void VirtioInputBackend::DrainEvents(VirtioTransportAccess& transport) {
  if (pending_events_.empty() || !transport.QueueReady(kQueueEvent)) {
    return;
  }

  VirtqChain chain{};
  chain.descs.reserve(2U);
  bool pushed_any = false;

  while (!pending_events_.empty() && transport.PopAvail(kQueueEvent, chain)) {
    const InputEvent ev = pending_events_.front();
    const InputEventWire wire{.type = ev.type, .code = ev.code, .value = ev.value};

    std::array<uint8_t, sizeof(InputEventWire)> raw{};
    std::memcpy(raw.data(), &wire, sizeof(wire));

    size_t written = 0U;
    if (chain.ScatterWritable(transport, raw, written) && written == sizeof(InputEventWire)) {
      pending_events_.pop_front();
      if (transport.PushUsed(kQueueEvent, chain.head_idx, static_cast<uint32_t>(written))) {
        pushed_any = true;
      }
    } else {
      if (transport.PushUsed(kQueueEvent, chain.head_idx, 0U)) {
        pushed_any = true;
      }
      break;
    }
  }

  if (pushed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioInputBackend::DrainStatusQueue(VirtioTransportAccess& transport) {
  VirtqChain chain{};
  chain.descs.reserve(2U);
  bool pushed_any = false;

  while (transport.PopAvail(kQueueStatus, chain)) {
    if (transport.PushUsed(kQueueStatus, chain.head_idx, 0U)) {
      pushed_any = true;
    }
  }

  if (pushed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioInputBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx == kQueueEvent) {
    DrainEvents(transport);
  } else if (queue_idx == kQueueStatus) {
    DrainStatusQueue(transport);
  }
}

void VirtioInputBackend::OnReset() {
  select_ = kCfgUnset;
  subsel_ = 0U;
  payload_size_ = 0U;
  payload_.fill(0U);
  pending_events_.clear();
}

}  // namespace prism
