// =============================================================================
// host/display/vnc_server.cpp — Zero-Dependency RFB 3.8 (VNC) Server Transport
// =============================================================================
//
// Owns TCP listener lifecycle, `IoEventLoop` readiness watches, framebuffer
// dirty-rectangle coalescing, and non-blocking RX/TX buffering. RFB handshake,
// message parsing, Raw/Hextile framebuffer encoding, and input dispatch live in
// `vnc_protocol.cpp`.
// =============================================================================

#include "host/display/vnc_server.hpp"

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <string_view>
#include <utility>

#include "core/posix_socket.hpp"

namespace prism {
namespace {

constexpr std::string_view kRfbServerVersion = "RFB 003.008\n";

void IgnoreSigpipeOnce() noexcept {
  static std::once_flag once;
  std::call_once(once, []() { ::signal(SIGPIPE, SIG_IGN); });
}

DisplayRect UnionRects(const DisplayRect& a, const DisplayRect& b) noexcept {
  if (a.width == 0U || a.height == 0U) {
    return b;
  }
  if (b.width == 0U || b.height == 0U) {
    return a;
  }

  const uint32_t x0 = std::min(a.x, b.x);
  const uint32_t y0 = std::min(a.y, b.y);
  const uint32_t x1 = std::max(a.x + a.width, b.x + b.width);
  const uint32_t y1 = std::max(a.y + a.height, b.y + b.height);
  return DisplayRect{.x = x0, .y = y0, .width = x1 - x0, .height = y1 - y0};
}

}  // namespace

Result<std::unique_ptr<VncServer>> VncServer::Create(const VncConfig& cfg) {
  IgnoreSigpipeOnce();

  if (cfg.width < VncConfig::kMinWidth || cfg.width > VncConfig::kMaxWidth ||
      cfg.height < VncConfig::kMinHeight || cfg.height > VncConfig::kMaxHeight) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VncServer: display size {}x{} outside allowed bounds", cfg.width,
                          cfg.height);
  }

  if (cfg.bind_host.empty()) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "VncServer: invalid IPv4 bind address ''");
  }

  const std::string resolved_host = (cfg.bind_host == "localhost") ? "127.0.0.1" : cfg.bind_host;
  auto sock_res = OpenTcpListenSocket(resolved_host, cfg.port, /*backlog=*/4, "VncServer");
  if (!sock_res.IsOk()) {
    return sock_res.GetStatus();
  }

  const TcpListenSocket sock = sock_res.Value();
  return std::unique_ptr<VncServer>(
      new VncServer(sock.fd, resolved_host, sock.bound_port, cfg.width, cfg.height, cfg.password));
}

VncServer::VncServer(int listen_fd, std::string bind_host, uint16_t bound_port, uint32_t width,
                     uint32_t height, std::string password)
    : listen_fd_(listen_fd),
      bind_host_(std::move(bind_host)),
      bound_port_(bound_port),
      pref_width_(width),
      pref_height_(height),
      password_(std::move(password)),
      fb_width_(width),
      fb_height_(height),
      fb_bgrx_(static_cast<size_t>(width) * height * 4U, 0U) {}

VncServer::~VncServer() {
  DetachFromEventLoop();

  if (client_fd_ >= 0) {
    ::close(client_fd_);
    client_fd_ = -1;
  }

  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void VncServer::AttachToEventLoop(IoEventLoop& loop) {
  DetachFromEventLoop();

  auto token = std::make_shared<std::atomic<bool>>(true);
  {
    std::lock_guard<std::mutex> lock(fb_mu_);
    loop_ = &loop;
    attach_active_ = token;
    flush_posted_ = false;
  }

  loop.RunOnLoopSync([this, &loop]() {
    loop_on_thread_ = &loop;
    if (listen_fd_ >= 0) {
      listen_watch_ = loop.AddFd(listen_fd_, PollEvents::kRead,
                                 [this](int /*fd*/, PollEvents /*ev*/) { OnListenReadable(); });
    }
    if (client_fd_ >= 0) {
      client_interest_ = PollEvents::kNone;
      UpdateClientWatchOnLoop();
      TrySendFramebufferUpdateOnLoop();
    }
  });
}

void VncServer::DetachFromEventLoop() {
  IoEventLoop* loop = nullptr;
  {
    std::lock_guard<std::mutex> lock(fb_mu_);
    if (attach_active_ != nullptr) {
      attach_active_->store(false, std::memory_order_release);
      attach_active_.reset();
    }
    loop = loop_;
    loop_ = nullptr;
    flush_posted_ = false;
  }

  if (loop == nullptr) {
    return;
  }

  loop->RunOnLoopSync([this, loop]() {
    if (listen_watch_ != kInvalidWatchId) {
      loop->RemoveFd(listen_watch_);
      listen_watch_ = kInvalidWatchId;
    }
    if (client_watch_ != kInvalidWatchId) {
      loop->RemoveFd(client_watch_);
      client_watch_ = kInvalidWatchId;
      client_interest_ = PollEvents::kNone;
    }
    loop_on_thread_ = nullptr;
  });
}

void VncServer::SetKeyboardCallback(InputEventCallback cb) {
  std::lock_guard<std::mutex> lock(cb_mu_);
  kbd_cb_ = std::move(cb);
}

void VncServer::SetPointerCallback(InputEventCallback cb) {
  std::lock_guard<std::mutex> lock(cb_mu_);
  ptr_cb_ = std::move(cb);
}

void VncServer::ScheduleFlushLocked() {
  if (loop_ == nullptr || attach_active_ == nullptr || flush_posted_) {
    return;
  }

  flush_posted_ = true;
  std::shared_ptr<std::atomic<bool>> token = attach_active_;
  IoEventLoop* const loop = loop_;
  loop->Post([this, token = std::move(token)]() {
    if (!token->load(std::memory_order_acquire)) {
      return;
    }

    {
      std::lock_guard<std::mutex> lock(fb_mu_);
      flush_posted_ = false;
    }
    TrySendFramebufferUpdateOnLoop();
  });
}

void VncServer::PresentFrame(uint32_t fb_width, uint32_t fb_height, uint32_t stride_bytes,
                             std::span<const uint8_t> bgrx_pixels, const DisplayRect& dirty) {
  if (fb_width == 0U || fb_height == 0U || fb_width > VncConfig::kMaxWidth ||
      fb_height > VncConfig::kMaxHeight) {
    return;
  }

  const size_t dst_stride = static_cast<size_t>(fb_width) * 4U;
  if (stride_bytes < dst_stride) {
    return;
  }

  std::lock_guard<std::mutex> lock(fb_mu_);

  if (fb_width != fb_width_ || fb_height != fb_height_) {
    fb_width_ = fb_width;
    fb_height_ = fb_height;
    fb_bgrx_.assign(dst_stride * fb_height, 0U);
    fb_size_changed_ = true;
    fb_dirty_ = true;
    fb_dirty_rect_ = DisplayRect{.x = 0U, .y = 0U, .width = fb_width, .height = fb_height};
  }

  // Clamp dirty rectangle to framebuffer bounds and copy modified rows.
  const uint32_t rx0 = std::min(dirty.x, fb_width);
  const uint32_t ry0 = std::min(dirty.y, fb_height);
  const uint32_t rx1 = std::min(rx0 + std::min(dirty.width, fb_width - rx0), fb_width);
  const uint32_t ry1 = std::min(ry0 + std::min(dirty.height, fb_height - ry0), fb_height);
  if (rx0 >= rx1 || ry0 >= ry1) {
    return;
  }

  const size_t copy_bytes = static_cast<size_t>(rx1 - rx0) * 4U;
  for (uint32_t y = ry0; y < ry1; ++y) {
    const size_t src_off = static_cast<size_t>(y) * stride_bytes + static_cast<size_t>(rx0) * 4U;
    if (src_off > bgrx_pixels.size() || copy_bytes > bgrx_pixels.size() - src_off) {
      break;
    }
    const size_t dst_off = static_cast<size_t>(y) * dst_stride + static_cast<size_t>(rx0) * 4U;
    std::memcpy(fb_bgrx_.data() + dst_off, bgrx_pixels.data() + src_off, copy_bytes);
  }

  const DisplayRect clamped{.x = rx0, .y = ry0, .width = rx1 - rx0, .height = ry1 - ry0};
  fb_dirty_rect_ = fb_dirty_ ? UnionRects(fb_dirty_rect_, clamped) : clamped;
  fb_dirty_ = true;
  ScheduleFlushLocked();
}

void VncServer::BlankDisplay() {
  std::lock_guard<std::mutex> lock(fb_mu_);
  std::fill(fb_bgrx_.begin(), fb_bgrx_.end(), uint8_t{0U});
  fb_dirty_ = true;
  fb_dirty_rect_ = DisplayRect{.x = 0U, .y = 0U, .width = fb_width_, .height = fb_height_};
  ScheduleFlushLocked();
}

void VncServer::Reset() {
  std::lock_guard<std::mutex> lock(fb_mu_);
  if (fb_width_ != pref_width_ || fb_height_ != pref_height_) {
    fb_width_ = pref_width_;
    fb_height_ = pref_height_;
    fb_bgrx_.assign(static_cast<size_t>(fb_width_) * fb_height_ * 4U, 0U);
    fb_size_changed_ = true;
  } else {
    std::fill(fb_bgrx_.begin(), fb_bgrx_.end(), uint8_t{0U});
  }

  fb_dirty_ = true;
  fb_dirty_rect_ = DisplayRect{.x = 0U, .y = 0U, .width = fb_width_, .height = fb_height_};
  prev_button_mask_ = 0U;
}

// =============================================================================
// I/O Thread Socket Readiness & Buffering
// =============================================================================

void VncServer::OnListenReadable() {
  while (true) {
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (errno == EINTR) {
        continue;
      }
      return;
    }

    if (!SetSocketNonBlocking(fd)) {
      ::close(fd);
      continue;
    }
    DisableSocketSigPipe(fd);

    const int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    // Replace any stale previous viewer cleanly.
    DisconnectClientOnLoop();

    client_fd_ = fd;
    client_phase_ = ClientPhase::WAIT_VERSION;
    client_minor_ver_ = 8U;
    client_pf_ = PixelFormat{};
    supports_desktop_size_ = false;
    supports_hextile_ = false;
    update_requested_ = false;
    req_rect_ = {};
    prev_button_mask_ = 0U;
    rx_buf_.clear();
    tx_buf_.clear();
    tx_offset_ = 0U;

    QueueTxOnLoop(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(kRfbServerVersion.data()), kRfbServerVersion.size()));
    UpdateClientWatchOnLoop();
  }
}

void VncServer::DisconnectClientOnLoop() {
  if (client_watch_ != kInvalidWatchId && loop_on_thread_ != nullptr) {
    loop_on_thread_->RemoveFd(client_watch_);
  }
  client_watch_ = kInvalidWatchId;
  client_interest_ = PollEvents::kNone;

  if (client_fd_ >= 0) {
    ::close(client_fd_);
    client_fd_ = -1;
  }

  rx_buf_.clear();
  tx_buf_.clear();
  tx_offset_ = 0U;
  update_requested_ = false;
  prev_button_mask_ = 0U;
}

void VncServer::UpdateClientWatchOnLoop() {
  if (client_fd_ < 0 || loop_on_thread_ == nullptr) {
    return;
  }

  PollEvents desired = PollEvents::kRead;
  if (tx_offset_ < tx_buf_.size()) {
    desired = desired | PollEvents::kWrite;
  }

  if (client_watch_ == kInvalidWatchId) {
    client_interest_ = desired;
    client_watch_ = loop_on_thread_->AddFd(
        client_fd_, desired, [this](int /*fd*/, PollEvents ev) { OnClientEvents(ev); });
  } else if (desired != client_interest_) {
    client_interest_ = desired;
    (void)loop_on_thread_->UpdateFd(client_watch_, desired);
  }
}

void VncServer::QueueTxOnLoop(std::span<const uint8_t> bytes) {
  if (client_fd_ < 0 || bytes.empty()) {
    return;
  }

  const size_t pending = tx_buf_.size() - tx_offset_;
  if (pending > kMaxTxBufferBytes || bytes.size() > kMaxTxBufferBytes - pending) {
    // Drop hopelessly slow viewer rather than growing host memory unboundedly.
    DisconnectClientOnLoop();
    return;
  }

  if (tx_offset_ > 0U && tx_offset_ == tx_buf_.size()) {
    tx_buf_.clear();
    tx_offset_ = 0U;
  } else if (tx_offset_ >= 65536U && tx_offset_ * 2U >= tx_buf_.size()) {
    tx_buf_.erase(tx_buf_.begin(), tx_buf_.begin() + static_cast<ptrdiff_t>(tx_offset_));
    tx_offset_ = 0U;
  }

  tx_buf_.insert(tx_buf_.end(), bytes.begin(), bytes.end());
  FlushTxOnLoop();
}

void VncServer::FlushTxOnLoop() {
  while (client_fd_ >= 0 && tx_offset_ < tx_buf_.size()) {
    const size_t remaining = tx_buf_.size() - tx_offset_;
    const ssize_t n =
        ::send(client_fd_, tx_buf_.data() + tx_offset_, remaining, SendFlagsNoSigPipe());
    if (n > 0) {
      tx_offset_ += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      break;
    }

    DisconnectClientOnLoop();
    return;
  }

  if (tx_offset_ == tx_buf_.size()) {
    tx_buf_.clear();
    tx_offset_ = 0U;
  }

  UpdateClientWatchOnLoop();
}

void VncServer::OnClientEvents(PollEvents revents) {
  if (HasEvent(revents, PollEvents::kError) || HasEvent(revents, PollEvents::kHangUp)) {
    DisconnectClientOnLoop();
    return;
  }

  if (HasEvent(revents, PollEvents::kWrite)) {
    FlushTxOnLoop();
    if (client_fd_ < 0) {
      return;
    }
  }

  if (HasEvent(revents, PollEvents::kRead)) {
    std::array<uint8_t, 4096> chunk{};
    while (client_fd_ >= 0) {
      const ssize_t n = ::recv(client_fd_, chunk.data(), chunk.size(), 0);
      if (n > 0) {
        if (rx_buf_.size() + static_cast<size_t>(n) > kMaxRxBufferBytes) {
          DisconnectClientOnLoop();
          return;
        }
        rx_buf_.insert(rx_buf_.end(), chunk.data(), chunk.data() + n);
        continue;
      }
      if (n == 0) {
        DisconnectClientOnLoop();
        return;
      }
      if (errno == EINTR) {
        continue;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }

      DisconnectClientOnLoop();
      return;
    }

    ParseClientRxOnLoop();
  }
}

}  // namespace prism
