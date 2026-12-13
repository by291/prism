#pragma once

// =============================================================================
// host/display/vnc_server.hpp — Zero-Dependency RFB 3.8 (VNC) Display Server
// =============================================================================
//
// Implements a pure C++20 RFC 6143 (RFB 3.3 / 3.7 / 3.8) VNC server backed by
// `IoEventLoop` (`libuv`), serving as the concrete Layer 3 `DisplaySink` for
// `VirtioGpuBackend` and input source for `VirtioInputBackend`:
//   - Zero external VNC/GUI dependencies: POSIX non-blocking TCP socket +
//     `IoEventLoop` readiness polling (`kRead` / `kWrite`) on the shared host
//     I/O thread.
//   - Zero-copy fast path for canonical 32-bpp little-endian `B8G8R8X8`
//     viewers, plus general `SetPixelFormat` translation (8/16/32-bpp,
//     little/big-endian) and `DesktopSize` (`-223`) dynamic resize.
//   - Dirty-rectangle union coalescing under `fb_mu_` so rapid guest flushes
//     never flood the I/O thread or overflow the bounded 32 MiB TX buffer.
//   - `KeyEvent` (X11 keysym -> Linux `KEY_*`) and `PointerEvent` (absolute
//     `0..32767` tablet coordinates + buttons + scroll wheel) injection.
//   - Preserves the bound listening socket and active client across warm
//     reboot (`Reset()` blanks the framebuffer cleanly while `IoEventLoop` is
//     stopped).
//
// LOCK ORDERING (verified acyclic for TSan):
//   - `VirtioTransport::mu_` -> `VncServer::fb_mu_` -> `IoEventLoop::task_mu_`
//   - `VncServer::cb_mu_` is a leaf lock copied before invoking callbacks.
//   - Keyboard/pointer callbacks run strictly on the `IoEventLoop` thread
//     without holding `fb_mu_` or `cb_mu_`.
// =============================================================================

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "core/status.hpp"
#include "host/display/display_backend.hpp"
#include "host/display/vnc_config.hpp"
#include "host/io/io_event_loop.hpp"

namespace prism {

// Event-driven RFB 3.8 VNC server implementing `DisplaySink`.
class VncServer final : public DisplaySink {
 public:
  static constexpr size_t kMaxTxBufferBytes = 32U * 1024U * 1024U;
  static constexpr size_t kMaxRxBufferBytes = 2U * 1024U * 1024U;
  static constexpr uint32_t kMaxCutTextBytes = 1024U * 1024U;

  // Creates and binds the non-blocking TCP listening socket immediately so
  // `BoundPort()` is known prior to starting `IoEventLoop` (supporting `:0`).
  static Result<std::unique_ptr<VncServer>> Create(const VncConfig& cfg);

  ~VncServer() override;

  VncServer(const VncServer&) = delete;
  VncServer& operator=(const VncServer&) = delete;

  // Attaches the listening socket to `loop`. Must be called before `loop.Start()`
  // or safely from any thread while detached.
  void AttachToEventLoop(IoEventLoop& loop);

  // Detaches listener and active client watches synchronously from `IoEventLoop`
  // so no posted tasks or callbacks remain in flight after return.
  void DetachFromEventLoop();

  const std::string& BoundHost() const noexcept { return bind_host_; }
  uint16_t BoundPort() const noexcept { return bound_port_; }

  // `DisplaySink` implementation.
  uint32_t PreferredWidth() const noexcept override { return pref_width_; }
  uint32_t PreferredHeight() const noexcept override { return pref_height_; }
  void PresentFrame(uint32_t fb_width, uint32_t fb_height, uint32_t stride_bytes,
                    std::span<const uint8_t> bgrx_pixels, const DisplayRect& dirty) override;
  void BlankDisplay() override;
  void SetKeyboardCallback(InputEventCallback cb) override;
  void SetPointerCallback(InputEventCallback cb) override;
  void Reset() override;

 private:
  enum class ClientPhase : uint8_t {
    WAIT_VERSION,
    WAIT_SEC_TYPE,
    WAIT_VNC_AUTH,
    WAIT_CLIENT_INIT,
    RUNNING,
  };

  struct PixelFormat {
    uint8_t bpp = 32U;
    uint8_t depth = 24U;
    bool big_endian = false;
    bool true_color = true;
    uint16_t red_max = 255U;
    uint16_t green_max = 255U;
    uint16_t blue_max = 255U;
    uint8_t red_shift = 16U;
    uint8_t green_shift = 8U;
    uint8_t blue_shift = 0U;

    bool IsNativeBgrx() const noexcept {
      return bpp == 32U && !big_endian && true_color && red_max == 255U && green_max == 255U &&
             blue_max == 255U && red_shift == 16U && green_shift == 8U && blue_shift == 0U;
    }
  };

  VncServer(int listen_fd, std::string bind_host, uint16_t bound_port, uint32_t width,
            uint32_t height, std::string password);

  // Methods below run strictly on the `IoEventLoop` thread (or while stopped).
  void OnListenReadable();
  void OnClientEvents(PollEvents revents);
  void DisconnectClientOnLoop();
  void QueueTxOnLoop(std::span<const uint8_t> bytes);
  void FlushTxOnLoop();
  void UpdateClientWatchOnLoop();
  void ParseClientRxOnLoop();
  void SendServerInitOnLoop();
  void TrySendFramebufferUpdateOnLoop();
  void DispatchKeyEventOnLoop(bool down, uint32_t keysym);
  void DispatchPointerEventOnLoop(uint8_t button_mask, uint16_t x, uint16_t y);
  void ScheduleFlushLocked();

  int listen_fd_ = -1;
  std::string bind_host_;
  uint16_t bound_port_ = 0U;
  uint32_t pref_width_ = VncConfig::kDefaultWidth;
  uint32_t pref_height_ = VncConfig::kDefaultHeight;
  std::string password_;  // Empty = `SecurityType::None`; non-empty = `VncAuth`.

  // Framebuffer + dirty rectangle state shared between CPU hart threads and I/O thread.
  mutable std::mutex fb_mu_;
  uint32_t fb_width_ = VncConfig::kDefaultWidth;
  uint32_t fb_height_ = VncConfig::kDefaultHeight;
  std::vector<uint8_t> fb_bgrx_;
  bool fb_dirty_ = false;
  DisplayRect fb_dirty_rect_{};
  bool fb_size_changed_ = false;
  bool flush_posted_ = false;
  IoEventLoop* loop_ = nullptr;
  std::shared_ptr<std::atomic<bool>> attach_active_;

  // Input callbacks (copied under `cb_mu_` before invocation).
  mutable std::mutex cb_mu_;
  InputEventCallback kbd_cb_;
  InputEventCallback ptr_cb_;

  // Single active VNC client state (owned exclusively by the `IoEventLoop` thread).
  // `loop_on_thread_` is mutated strictly inside `RunOnLoopSync` barriers so
  // callbacks running on the I/O thread prior to `DetachFromEventLoop()` always
  // see the live `IoEventLoop*` and can synchronously `RemoveFd()` before `::close()`.
  IoEventLoop* loop_on_thread_ = nullptr;
  WatchId listen_watch_ = kInvalidWatchId;
  int client_fd_ = -1;
  WatchId client_watch_ = kInvalidWatchId;
  PollEvents client_interest_ = PollEvents::kNone;
  ClientPhase client_phase_ = ClientPhase::WAIT_VERSION;
  uint16_t client_minor_ver_ = 8U;
  std::array<uint8_t, 16> auth_challenge_{};
  PixelFormat client_pf_{};
  bool supports_desktop_size_ = false;
  bool supports_hextile_ = false;
  bool update_requested_ = false;
  DisplayRect req_rect_{};
  uint32_t client_width_ = 0U;
  uint32_t client_height_ = 0U;
  uint8_t prev_button_mask_ = 0U;

  std::vector<uint8_t> rx_buf_;
  std::vector<uint8_t> tx_buf_;
  size_t tx_offset_ = 0U;
};

}  // namespace prism
