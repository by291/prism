#pragma once

// =============================================================================
// host/display/display_backend.hpp — Pluggable Display & Input Host Backend Contract
// =============================================================================
//
// Decouples VirtIO display and input device models (`VirtioGpuBackend` and
// `VirtioInputBackend` in `prism_devices`) from concrete host presentation
// frontends (such as `VncServer` in Layer 3 `prism_display`, or deterministic
// in-memory capture sinks in unit tests).
//
// PIXEL FORMAT INVARIANT:
//   `PresentFrame()` transfers canonical 32-bpp little-endian `B8G8R8X8`
//   pixels (`[B, G, R, X]` bytes per pixel). This matches Linux DRM
//   `DRM_FORMAT_XRGB8888`, `VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM`, and standard
//   little-endian 32-bpp VNC clients with zero byte-swapping on the hot path.
//
// THREADING CONTRACT:
// 1. `PresentFrame()` and `BlankDisplay()` may be invoked from any CPU hart
//    thread while holding `VirtioTransport::mu_`. Implementations MUST be
//    non-blocking and MUST NOT perform blocking socket/GUI syscalls or
//    re-enter `VirtioTransport` synchronously on the caller's thread.
// 2. `Reset()` clears guest-visible framebuffer contents during warm reboot
//    while preserving static host state (e.g. listening sockets and active VNC
//    viewers). It MUST ONLY be called while the owning `IoEventLoop` is
//    stopped — NEVER from inside `VirtioGpuBackend::OnReset()`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <span>

namespace prism {

// Axis-aligned rectangle in framebuffer pixel coordinates.
struct DisplayRect {
  uint32_t x = 0U;
  uint32_t y = 0U;
  uint32_t width = 0U;
  uint32_t height = 0U;
};

// Single Linux evdev / VirtIO 1.2 §5.8.6 input event tuple (`8 bytes` on wire).
struct InputEvent {
  uint16_t type = 0U;
  uint16_t code = 0U;
  uint32_t value = 0U;
};

// Standard Linux `evdev` input event types, axis codes, button codes, and
// tablet coordinate bounds (`include/uapi/linux/input-event-codes.h`). Shared
// between host presentation backends (e.g. `VncServer`) and `VirtioInputBackend`
// so host display servers have zero dependency on emulated hardware headers.
namespace evdev {

inline constexpr uint16_t kEvSyn = 0x00U;
inline constexpr uint16_t kEvKey = 0x01U;
inline constexpr uint16_t kEvRel = 0x02U;
inline constexpr uint16_t kEvAbs = 0x03U;
inline constexpr uint16_t kEvRep = 0x14U;

inline constexpr uint16_t kSynReport = 0x00U;
inline constexpr uint16_t kRelHwheel = 0x06U;
inline constexpr uint16_t kRelWheel = 0x08U;
inline constexpr uint16_t kAbsX = 0x00U;
inline constexpr uint16_t kAbsY = 0x01U;
inline constexpr uint16_t kBtnLeft = 0x110U;
inline constexpr uint16_t kBtnRight = 0x111U;
inline constexpr uint16_t kBtnMiddle = 0x112U;

// Absolute tablet axis ceiling (`0..32767`, matching QEMU `virtio-tablet`).
inline constexpr uint32_t kTabletAbsMax = 32767U;

}  // namespace evdev

// Abstract host display & input frontend plugged into `VirtioGpuBackend` and `Machine`.
class DisplaySink {
 public:
  using InputEventCallback = std::function<void(std::span<const InputEvent> events)>;

  virtual ~DisplaySink() = default;

  // Preferred initial scanout width & height advertised by `GET_DISPLAY_INFO`.
  virtual uint32_t PreferredWidth() const noexcept = 0;
  virtual uint32_t PreferredHeight() const noexcept = 0;

  // Presents a 32-bpp little-endian `B8G8R8X8` scanout framebuffer along with
  // the dirty sub-rectangle just flushed by the guest GPU driver.
  virtual void PresentFrame(uint32_t fb_width, uint32_t fb_height, uint32_t stride_bytes,
                            std::span<const uint8_t> bgrx_pixels, const DisplayRect& dirty) = 0;

  // Blanks the scanout to black (e.g. `SET_SCANOUT(resource_id = 0)` or reset).
  virtual void BlankDisplay() = 0;

  // Binds callbacks invoked on the host I/O thread when keyboard or pointer
  // events arrive from the host viewer.
  virtual void SetKeyboardCallback(InputEventCallback cb) = 0;
  virtual void SetPointerCallback(InputEventCallback cb) = 0;

  // Resets guest-visible display contents during warm reboot while preserving
  // host listeners/connections. Caller guarantees `IoEventLoop` is stopped.
  virtual void Reset() = 0;
};

}  // namespace prism
