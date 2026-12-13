#pragma once

// =============================================================================
// hw/virtio/virtio_input.hpp — VirtIO 1.2 §5.8 Keyboard & Absolute Tablet Backend
// =============================================================================
//
// Implements the VirtIO 1.2 §5.8 input peripheral (`DeviceID = 18`, PCI
// `0x1AF4:0x1052`, class `0x098000`) compatible with upstream Linux
// `virtio_input.ko` + `evdev.ko`:
//   - Two ergonomic device profiles selected via `VirtioInputKind`:
//       * `KEYBOARD`: full standard Linux `EV_KEY` bitmap (`KEY_ESC..KEY_COMPOSE`)
//         plus `EV_SYN` and `EV_REP`.
//       * `TABLET`:   absolute pointer (`ABS_X`/`ABS_Y` in `0..32767`),
//         `BTN_LEFT`/`BTN_RIGHT`/`BTN_MIDDLE`, and vertical/horizontal scroll
//         wheel (`REL_WHEEL`/`REL_HWHEEL`) — ideal for 1:1 cursor sync over VNC.
//   - Standard 136-byte config space (`select`, `subsel`, `size`, `u[128]`).
//   - Two split virtqueues:
//       * Queue `0` (`eventq`,  `max_size = 64`): host -> guest 8-byte events
//         buffered in a bounded FIFO (`kMaxPendingEvents = 512`) drained under
//         `VirtioTransport::WithLockedAccess`.
//       * Queue `1` (`statusq`, `max_size = 16`): guest -> host LED/status acks.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>

#include "host/display/display_backend.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

// Supported VirtIO-Input device personalities.
enum class VirtioInputKind : uint8_t {
  KEYBOARD,
  TABLET,
};

// VirtIO 1.2 §5.8 input peripheral backend (keyboard or absolute tablet).
class VirtioInputBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdInput = 18U;
  static constexpr uint32_t kQueueEvent = 0U;
  static constexpr uint32_t kQueueStatus = 1U;
  static constexpr uint32_t kEventQueueMax = 64U;
  static constexpr uint32_t kStatusQueueMax = 16U;
  static constexpr size_t kMaxPendingEvents = 512U;

  // Absolute tablet axis range (`0..32767`, matching QEMU `virtio-tablet`).
  static constexpr uint32_t kTabletAbsMax = evdev::kTabletAbsMax;

  // VirtIO 1.2 §5.8.2 `virtio_input_config_select` selectors.
  static constexpr uint8_t kCfgUnset = 0x00U;
  static constexpr uint8_t kCfgIdName = 0x01U;
  static constexpr uint8_t kCfgIdSerial = 0x02U;
  static constexpr uint8_t kCfgIdDevids = 0x03U;
  static constexpr uint8_t kCfgPropBits = 0x10U;
  static constexpr uint8_t kCfgEvBits = 0x11U;
  static constexpr uint8_t kCfgAbsInfo = 0x12U;

  // Linux input event types (`include/uapi/linux/input-event-codes.h`),
  // aliased from `prism::evdev` for convenience in device code and unit tests.
  static constexpr uint16_t kEvSyn = evdev::kEvSyn;
  static constexpr uint16_t kEvKey = evdev::kEvKey;
  static constexpr uint16_t kEvRel = evdev::kEvRel;
  static constexpr uint16_t kEvAbs = evdev::kEvAbs;
  static constexpr uint16_t kEvRep = evdev::kEvRep;

  static constexpr uint16_t kSynReport = evdev::kSynReport;
  static constexpr uint16_t kRelHwheel = evdev::kRelHwheel;
  static constexpr uint16_t kRelWheel = evdev::kRelWheel;
  static constexpr uint16_t kAbsX = evdev::kAbsX;
  static constexpr uint16_t kAbsY = evdev::kAbsY;
  static constexpr uint16_t kBtnLeft = evdev::kBtnLeft;
  static constexpr uint16_t kBtnRight = evdev::kBtnRight;
  static constexpr uint16_t kBtnMiddle = evdev::kBtnMiddle;

  // VirtIO 1.2 §5.8.2 config space layout (`select`, `subsel`, `size`, `reserved[5]`, `u[128]`).
  static constexpr size_t kConfigSize = 136U;
  static constexpr size_t kPayloadOffset = 8U;
  static constexpr size_t kPayloadMaxBytes = 128U;

  explicit VirtioInputBackend(VirtioInputKind kind);

  VirtioInputKind Kind() const noexcept { return kind_; }

  // Enqueues one batch of input events and immediately drains any posted guest
  // `eventq` descriptors. Must be invoked under `VirtioTransport::WithLockedAccess`.
  void PushEvents(std::span<const InputEvent> events, VirtioTransportAccess& transport);

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;

 private:
  void RefreshConfigPayload();
  void DrainEvents(VirtioTransportAccess& transport);
  void DrainStatusQueue(VirtioTransportAccess& transport);

  VirtioInputKind kind_ = VirtioInputKind::KEYBOARD;
  uint8_t select_ = kCfgUnset;
  uint8_t subsel_ = 0U;
  uint8_t payload_size_ = 0U;
  std::array<uint8_t, kPayloadMaxBytes> payload_{};

  std::deque<InputEvent> pending_events_;
};

}  // namespace prism
