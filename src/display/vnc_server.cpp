// =============================================================================
// display/vnc_server.cpp — Zero-Dependency RFB 3.8 (VNC) Server Implementation
// =============================================================================

#include "display/vnc_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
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

#include "core/host_entropy.hpp"
#include "devices/virtio_input.hpp"
#include "display/vnc_auth.hpp"
#include "display/vnc_keymap.hpp"

namespace prism {
namespace {

constexpr std::string_view kRfbServerVersion = "RFB 003.008\n";
constexpr std::string_view kServerName = "prism-rv";
constexpr int32_t kEncodingRaw = 0;
constexpr int32_t kEncodingHextile = 5;
constexpr int32_t kEncodingDesktopSize = -223;

// RFC 6143 §7.7.4 Hextile tile subencoding flags.
constexpr uint8_t kHextileRaw = 0x01U;
constexpr uint8_t kHextileBgSpecified = 0x02U;
constexpr uint8_t kHextileFgSpecified = 0x04U;
constexpr uint8_t kHextileAnySubrects = 0x08U;

void IgnoreSigpipeOnce() noexcept {
  static std::once_flag once;
  std::call_once(once, []() { ::signal(SIGPIPE, SIG_IGN); });
}

bool ConfigureNonBlockingSocket(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    return false;
  }

  const int fd_flags = ::fcntl(fd, F_GETFD, 0);
  if (fd_flags >= 0) {
    (void)::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
  }

#ifdef SO_NOSIGPIPE
  const int one = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  return true;
}

uint16_t ReadBe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

uint32_t ReadBe32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

void AppendBe16(std::vector<uint8_t>& dst, uint16_t val) {
  dst.push_back(static_cast<uint8_t>((val >> 8) & 0xFFU));
  dst.push_back(static_cast<uint8_t>(val & 0xFFU));
}

void AppendBe32(std::vector<uint8_t>& dst, uint32_t val) {
  dst.push_back(static_cast<uint8_t>((val >> 24) & 0xFFU));
  dst.push_back(static_cast<uint8_t>((val >> 16) & 0xFFU));
  dst.push_back(static_cast<uint8_t>((val >> 8) & 0xFFU));
  dst.push_back(static_cast<uint8_t>(val & 0xFFU));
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

  const std::string resolved_host = (cfg.bind_host == "localhost") ? "127.0.0.1" : cfg.bind_host;
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg.port);
  if (::inet_pton(AF_INET, resolved_host.c_str(), &addr.sin_addr) != 1) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "VncServer: invalid IPv4 bind address '{}'",
                          cfg.bind_host);
  }

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "VncServer: socket() failed: {}",
                          std::strerror(errno));
  }

  const int reuse = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  if (!ConfigureNonBlockingSocket(fd)) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "VncServer: fcntl(O_NONBLOCK) failed: {}",
                          std::strerror(err));
  }

  if (::bind(fd, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "VncServer: failed to bind {}:{}: {}", resolved_host,
                          cfg.port, std::strerror(err));
  }

  if (::listen(fd, 4) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "VncServer: listen() failed: {}",
                          std::strerror(err));
  }

  struct sockaddr_in bound_addr{};
  socklen_t bound_len = sizeof(bound_addr);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound_addr), &bound_len) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "VncServer: getsockname() failed: {}",
                          std::strerror(err));
  }

  const uint16_t bound_port = ntohs(bound_addr.sin_port);
  return std::unique_ptr<VncServer>(
      new VncServer(fd, resolved_host, bound_port, cfg.width, cfg.height, cfg.password));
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
// I/O Thread RFB 3.8 Protocol Handling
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

    if (!ConfigureNonBlockingSocket(fd)) {
      ::close(fd);
      continue;
    }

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
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    const ssize_t n = ::send(client_fd_, tx_buf_.data() + tx_offset_, remaining, flags);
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

void VncServer::SendServerInitOnLoop() {
  uint32_t w = 0U;
  uint32_t h = 0U;
  {
    std::lock_guard<std::mutex> lock(fb_mu_);
    w = fb_width_;
    h = fb_height_;
    fb_size_changed_ = false;
    fb_dirty_ = true;
    fb_dirty_rect_ = DisplayRect{.x = 0U, .y = 0U, .width = w, .height = h};
  }

  client_width_ = w;
  client_height_ = h;

  std::vector<uint8_t> init;
  init.reserve(24U + kServerName.size());
  AppendBe16(init, static_cast<uint16_t>(w));
  AppendBe16(init, static_cast<uint16_t>(h));

  // Canonical 32-bpp little-endian BGRX pixel format (16 bytes).
  init.push_back(32U);  // bits-per-pixel
  init.push_back(24U);  // depth
  init.push_back(0U);   // big-endian-flag = false
  init.push_back(1U);   // true-color-flag = true
  AppendBe16(init, 255U);
  AppendBe16(init, 255U);
  AppendBe16(init, 255U);
  init.push_back(16U);  // red-shift
  init.push_back(8U);   // green-shift
  init.push_back(0U);   // blue-shift
  init.push_back(0U);   // padding[3]
  init.push_back(0U);
  init.push_back(0U);

  AppendBe32(init, static_cast<uint32_t>(kServerName.size()));
  init.insert(init.end(), kServerName.begin(), kServerName.end());
  QueueTxOnLoop(init);
}

void VncServer::ParseClientRxOnLoop() {
  size_t consumed = 0U;

  while (client_fd_ >= 0 && consumed < rx_buf_.size()) {
    const uint8_t* const data = rx_buf_.data() + consumed;
    const size_t avail = rx_buf_.size() - consumed;

    if (client_phase_ == ClientPhase::WAIT_VERSION) {
      if (avail < 12U) {
        break;
      }
      if (std::memcmp(data, "RFB 003.", 8U) != 0) {
        DisconnectClientOnLoop();
        return;
      }

      uint16_t minor = 8U;
      if (data[8] >= '0' && data[8] <= '9' && data[9] >= '0' && data[9] <= '9' && data[10] >= '0' &&
          data[10] <= '9') {
        minor = static_cast<uint16_t>((data[8] - '0') * 100U + (data[9] - '0') * 10U +
                                      (data[10] - '0'));
      }
      client_minor_ver_ = minor;
      consumed += 12U;

      const bool use_vnc_auth = !password_.empty();
      if (minor <= 3U) {
        if (use_vnc_auth) {
          // RFB 3.3: server selects `VncAuth (u32 = 2)` + 16-byte challenge directly.
          FillHostEntropy(auth_challenge_);
          std::array<uint8_t, 20> pkt{};
          pkt[3] = 2U;
          std::memcpy(pkt.data() + 4U, auth_challenge_.data(), auth_challenge_.size());
          QueueTxOnLoop(pkt);
          client_phase_ = ClientPhase::WAIT_VNC_AUTH;
        } else {
          // RFB 3.3: server selects SecurityType::None (`u32 = 1`) directly.
          const std::array<uint8_t, 4> sec = {0U, 0U, 0U, 1U};
          QueueTxOnLoop(sec);
          client_phase_ = ClientPhase::WAIT_CLIENT_INIT;
        }
      } else {
        // RFB 3.7 / 3.8: advertise 1 security type (`None = 1` or `VncAuth = 2`).
        const std::array<uint8_t, 2> sec = {1U, use_vnc_auth ? uint8_t{2U} : uint8_t{1U}};
        QueueTxOnLoop(sec);
        client_phase_ = ClientPhase::WAIT_SEC_TYPE;
      }
      continue;
    }

    if (client_phase_ == ClientPhase::WAIT_SEC_TYPE) {
      const uint8_t chosen = data[0];
      consumed += 1U;
      const uint8_t expected_type = password_.empty() ? 1U : 2U;
      if (chosen != expected_type) {
        DisconnectClientOnLoop();
        return;
      }

      if (chosen == 2U) {
        // RFC 6143 §7.2.2: send 16-byte random DES challenge and await response.
        FillHostEntropy(auth_challenge_);
        QueueTxOnLoop(auth_challenge_);
        client_phase_ = ClientPhase::WAIT_VNC_AUTH;
        continue;
      }

      if (client_minor_ver_ >= 8U) {
        const std::array<uint8_t, 4> ok = {0U, 0U, 0U, 0U};
        QueueTxOnLoop(ok);
      }
      client_phase_ = ClientPhase::WAIT_CLIENT_INIT;
      continue;
    }

    if (client_phase_ == ClientPhase::WAIT_VNC_AUTH) {
      if (avail < 16U) {
        break;
      }

      const std::array<uint8_t, 16> expected = VncEncryptChallenge(password_, auth_challenge_);
      std::span<const uint8_t, 16> got(data, 16U);
      const bool ok_auth = ConstantTimeEquals16(got, expected);
      auth_challenge_.fill(0U);
      consumed += 16U;

      if (!ok_auth) {
        std::vector<uint8_t> fail_pkt;
        AppendBe32(fail_pkt, 1U);  // SecurityResult = failed
        if (client_minor_ver_ >= 8U) {
          constexpr std::string_view kReason = "Authentication failed";
          AppendBe32(fail_pkt, static_cast<uint32_t>(kReason.size()));
          fail_pkt.insert(fail_pkt.end(), kReason.begin(), kReason.end());
        }
        QueueTxOnLoop(fail_pkt);
        DisconnectClientOnLoop();
        return;
      }

      const std::array<uint8_t, 4> ok = {0U, 0U, 0U, 0U};
      QueueTxOnLoop(ok);
      client_phase_ = ClientPhase::WAIT_CLIENT_INIT;
      continue;
    }

    if (client_phase_ == ClientPhase::WAIT_CLIENT_INIT) {
      consumed += 1U;  // `shared-flag` (ignored; single-viewer server).
      client_phase_ = ClientPhase::RUNNING;
      SendServerInitOnLoop();
      continue;
    }

    // `ClientPhase::RUNNING`: dispatch RFB client-to-server messages.
    const uint8_t msg_type = data[0];
    switch (msg_type) {
      case 0U: {  // `SetPixelFormat` (20 bytes)
        if (avail < 20U) {
          goto done_parsing;
        }
        const uint8_t bpp = data[4];
        if (bpp != 8U && bpp != 16U && bpp != 32U) {
          DisconnectClientOnLoop();
          return;
        }
        client_pf_ = PixelFormat{
            .bpp = bpp,
            .depth = data[5],
            .big_endian = data[6] != 0U,
            .true_color = data[7] != 0U,
            .red_max = ReadBe16(data + 8U),
            .green_max = ReadBe16(data + 10U),
            .blue_max = ReadBe16(data + 12U),
            .red_shift = data[14],
            .green_shift = data[15],
            .blue_shift = data[16],
        };
        consumed += 20U;
        break;
      }

      case 2U: {  // `SetEncodings` (`4 + 4*N` bytes)
        if (avail < 4U) {
          goto done_parsing;
        }
        const uint16_t count = ReadBe16(data + 2U);
        if (count > 1024U) {
          DisconnectClientOnLoop();
          return;
        }
        const size_t total = 4U + static_cast<size_t>(count) * 4U;
        if (avail < total) {
          goto done_parsing;
        }

        supports_desktop_size_ = false;
        supports_desktop_size_ = false;
        supports_hextile_ = false;
        for (uint16_t i = 0U; i < count; ++i) {
          const int32_t enc = static_cast<int32_t>(ReadBe32(data + 4U + i * 4U));
          if (enc == kEncodingDesktopSize) {
            supports_desktop_size_ = true;
          } else if (enc == kEncodingHextile) {
            supports_hextile_ = true;
          }
        }
        consumed += total;
        break;
      }

      case 3U: {  // `FramebufferUpdateRequest` (10 bytes)
        if (avail < 10U) {
          goto done_parsing;
        }
        const bool incremental = (data[1] != 0U);
        req_rect_ = DisplayRect{
            .x = ReadBe16(data + 2U),
            .y = ReadBe16(data + 4U),
            .width = ReadBe16(data + 6U),
            .height = ReadBe16(data + 8U),
        };
        consumed += 10U;

        if (!incremental) {
          std::lock_guard<std::mutex> lock(fb_mu_);
          const DisplayRect clamped_req{
              .x = std::min(req_rect_.x, fb_width_),
              .y = std::min(req_rect_.y, fb_height_),
              .width = std::min(req_rect_.width, fb_width_ - std::min(req_rect_.x, fb_width_)),
              .height = std::min(req_rect_.height, fb_height_ - std::min(req_rect_.y, fb_height_)),
          };
          fb_dirty_rect_ = fb_dirty_ ? UnionRects(fb_dirty_rect_, clamped_req) : clamped_req;
          fb_dirty_ = true;
        }

        update_requested_ = true;
        TrySendFramebufferUpdateOnLoop();
        break;
      }

      case 4U: {  // `KeyEvent` (8 bytes)
        if (avail < 8U) {
          goto done_parsing;
        }
        const bool down = (data[1] != 0U);
        const uint32_t keysym = ReadBe32(data + 4U);
        consumed += 8U;
        DispatchKeyEventOnLoop(down, keysym);
        break;
      }

      case 5U: {  // `PointerEvent` (6 bytes)
        if (avail < 6U) {
          goto done_parsing;
        }
        const uint8_t btn_mask = data[1];
        const uint16_t x = ReadBe16(data + 2U);
        const uint16_t y = ReadBe16(data + 4U);
        consumed += 6U;
        DispatchPointerEventOnLoop(btn_mask, x, y);
        break;
      }

      case 6U: {  // `ClientCutText` (`8 + len` bytes)
        if (avail < 8U) {
          goto done_parsing;
        }
        const uint32_t len = ReadBe32(data + 4U);
        if (len > kMaxCutTextBytes) {
          DisconnectClientOnLoop();
          return;
        }
        const size_t total = 8U + static_cast<size_t>(len);
        if (avail < total) {
          goto done_parsing;
        }
        consumed += total;
        break;
      }

      default:
        DisconnectClientOnLoop();
        return;
    }
  }

done_parsing:
  if (consumed > 0U && client_fd_ >= 0) {
    rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + static_cast<ptrdiff_t>(consumed));
  }
}

void VncServer::TrySendFramebufferUpdateOnLoop() {
  if (client_fd_ < 0 || client_phase_ != ClientPhase::RUNNING || !update_requested_) {
    return;
  }

  uint32_t w = 0U;
  uint32_t h = 0U;
  bool send_resize = false;
  DisplayRect rect{};
  std::vector<uint8_t> rect_bgrx;

  {
    std::lock_guard<std::mutex> lock(fb_mu_);
    if (!fb_dirty_ && !fb_size_changed_) {
      return;
    }

    w = fb_width_;
    h = fb_height_;

    if (fb_size_changed_ || w != client_width_ || h != client_height_) {
      fb_size_changed_ = false;
      fb_dirty_ = true;
      fb_dirty_rect_ = DisplayRect{.x = 0U, .y = 0U, .width = w, .height = h};
      if (supports_desktop_size_) {
        // RFC 6143 §7.8.2: `DesktopSize` must be the final rectangle in its
        // `FramebufferUpdate`. Emit it alone and keep `fb_dirty_ = true` so
        // the client's immediate follow-up request fetches the resized pixels.
        send_resize = true;
        client_width_ = w;
        client_height_ = h;
      }
    }

    if (!send_resize) {
      // Clamp dirty rect to active client dimensions.
      const uint32_t max_w = std::min(w, client_width_);
      const uint32_t max_h = std::min(h, client_height_);
      const uint32_t x0 = std::min(fb_dirty_rect_.x, max_w);
      const uint32_t y0 = std::min(fb_dirty_rect_.y, max_h);
      const uint32_t x1 = std::min(fb_dirty_rect_.x + fb_dirty_rect_.width, max_w);
      const uint32_t y1 = std::min(fb_dirty_rect_.y + fb_dirty_rect_.height, max_h);

      fb_dirty_ = false;
      fb_dirty_rect_ = {};

      if (x0 < x1 && y0 < y1) {
        rect = DisplayRect{.x = x0, .y = y0, .width = x1 - x0, .height = y1 - y0};
        const size_t row_bytes = static_cast<size_t>(rect.width) * 4U;
        rect_bgrx.resize(row_bytes * rect.height);
        const size_t fb_stride = static_cast<size_t>(w) * 4U;
        for (uint32_t row = 0U; row < rect.height; ++row) {
          const size_t src_off =
              static_cast<size_t>(rect.y + row) * fb_stride + static_cast<size_t>(rect.x) * 4U;
          std::memcpy(rect_bgrx.data() + static_cast<size_t>(row) * row_bytes,
                      fb_bgrx_.data() + src_off, row_bytes);
        }
      }
    }
  }

  const bool send_pixels = (rect.width > 0U && rect.height > 0U);
  if (!send_resize && !send_pixels) {
    return;
  }

  update_requested_ = false;

  const uint16_t num_rects =
      static_cast<uint16_t>((send_resize ? 1U : 0U) + (send_pixels ? 1U : 0U));
  const size_t bytes_per_pixel = client_pf_.bpp / 8U;
  const size_t raw_est =
      send_pixels ? static_cast<size_t>(rect.width) * rect.height * bytes_per_pixel : 0U;
  std::vector<uint8_t> pkt;
  pkt.reserve(4U + num_rects * 12U +
              (supports_hextile_ ? std::min<size_t>(raw_est, 65536U) : raw_est));

  // `FramebufferUpdate` header (4 bytes).
  pkt.push_back(0U);  // message-type = FramebufferUpdate
  pkt.push_back(0U);  // padding
  AppendBe16(pkt, num_rects);

  if (send_resize) {
    AppendBe16(pkt, 0U);
    AppendBe16(pkt, 0U);
    AppendBe16(pkt, static_cast<uint16_t>(w));
    AppendBe16(pkt, static_cast<uint16_t>(h));
    AppendBe32(pkt, static_cast<uint32_t>(kEncodingDesktopSize));
  }

  if (send_pixels) {
    auto encode_pixel_val = [&](uint8_t b, uint8_t g, uint8_t r) noexcept -> uint32_t {
      if (client_pf_.IsNativeBgrx()) {
        return static_cast<uint32_t>(b) | (static_cast<uint32_t>(g) << 8U) |
               (static_cast<uint32_t>(r) << 16U);
      }
      const uint32_t sr = (static_cast<uint32_t>(r) * client_pf_.red_max + 127U) / 255U;
      const uint32_t sg = (static_cast<uint32_t>(g) * client_pf_.green_max + 127U) / 255U;
      const uint32_t sb = (static_cast<uint32_t>(b) * client_pf_.blue_max + 127U) / 255U;
      return (sr << client_pf_.red_shift) | (sg << client_pf_.green_shift) |
             (sb << client_pf_.blue_shift);
    };

    auto append_pixel = [&](uint32_t pix) {
      if (bytes_per_pixel == 4U) {
        if (client_pf_.big_endian) {
          AppendBe32(pkt, pix);
        } else {
          pkt.push_back(static_cast<uint8_t>(pix & 0xFFU));
          pkt.push_back(static_cast<uint8_t>((pix >> 8U) & 0xFFU));
          pkt.push_back(static_cast<uint8_t>((pix >> 16U) & 0xFFU));
          pkt.push_back(static_cast<uint8_t>((pix >> 24U) & 0xFFU));
        }
      } else if (bytes_per_pixel == 2U) {
        if (client_pf_.big_endian) {
          AppendBe16(pkt, static_cast<uint16_t>(pix));
        } else {
          pkt.push_back(static_cast<uint8_t>(pix & 0xFFU));
          pkt.push_back(static_cast<uint8_t>((pix >> 8U) & 0xFFU));
        }
      } else {
        pkt.push_back(static_cast<uint8_t>(pix & 0xFFU));
      }
    };

    AppendBe16(pkt, static_cast<uint16_t>(rect.x));
    AppendBe16(pkt, static_cast<uint16_t>(rect.y));
    AppendBe16(pkt, static_cast<uint16_t>(rect.width));
    AppendBe16(pkt, static_cast<uint16_t>(rect.height));

    if (supports_hextile_) {
      // RFC 6143 §7.7.4 Hextile encoding (`16x16` tiles): compresses solid UI
      // backgrounds to 1 byte/tile and 2-color text/border tiles into compact
      // 2-byte subrectangles, falling back to tile-local Raw for complex tiles.
      AppendBe32(pkt, static_cast<uint32_t>(kEncodingHextile));

      bool bg_valid = false;
      uint32_t last_bg = 0U;
      bool fg_valid = false;
      uint32_t last_fg = 0U;

      struct Subrect {
        uint8_t x;
        uint8_t y;
        uint8_t w;
        uint8_t h;
      };
      std::array<uint32_t, 256> tile{};
      std::vector<Subrect> subrects;
      subrects.reserve(64U);

      for (uint32_t ty = 0U; ty < rect.height; ty += 16U) {
        const uint32_t th = std::min<uint32_t>(16U, rect.height - ty);
        for (uint32_t tx = 0U; tx < rect.width; tx += 16U) {
          const uint32_t tw = std::min<uint32_t>(16U, rect.width - tx);
          const uint32_t tile_n = tw * th;

          // Load tile pixels in client pixel format and detect 1-color vs 2-color tiles.
          uint32_t c0 = 0U;
          uint32_t c1 = 0U;
          uint32_t count0 = 0U;
          uint32_t count1 = 0U;
          uint32_t distinct = 0U;

          for (uint32_t y = 0U; y < th; ++y) {
            const size_t row_base = (static_cast<size_t>(ty + y) * rect.width + tx) * 4U;
            for (uint32_t x = 0U; x < tw; ++x) {
              const size_t off = row_base + static_cast<size_t>(x) * 4U;
              const uint32_t pix =
                  encode_pixel_val(rect_bgrx[off + 0U], rect_bgrx[off + 1U], rect_bgrx[off + 2U]);
              tile[y * tw + x] = pix;

              if (distinct == 0U) {
                c0 = pix;
                count0 = 1U;
                distinct = 1U;
              } else if (pix == c0) {
                ++count0;
              } else if (distinct == 1U) {
                c1 = pix;
                count1 = 1U;
                distinct = 2U;
              } else if (distinct == 2U && pix == c1) {
                ++count1;
              } else {
                distinct = 3U;
              }
            }
          }

          if (distinct == 1U) {
            // Solid 1-color tile: 1 byte if matching previous background, else `1 + bpp`.
            if (bg_valid && last_bg == c0) {
              pkt.push_back(0U);
            } else {
              pkt.push_back(kHextileBgSpecified);
              append_pixel(c0);
              bg_valid = true;
              last_bg = c0;
            }
            continue;
          }

          bool emitted_subrects = false;
          if (distinct == 2U) {
            // Choose the more frequent color as background so fewer foreground subrects emit.
            const uint32_t bg = (count0 >= count1) ? c0 : c1;
            const uint32_t fg = (count0 >= count1) ? c1 : c0;

            subrects.clear();
            for (uint32_t y = 0U; y < th; ++y) {
              uint32_t x = 0U;
              while (x < tw) {
                if (tile[y * tw + x] == bg) {
                  ++x;
                  continue;
                }
                const uint32_t x0 = x;
                while (x < tw && tile[y * tw + x] != bg) {
                  ++x;
                }
                const uint8_t rx = static_cast<uint8_t>(x0);
                const uint8_t rw = static_cast<uint8_t>(x - x0);
                // Merge vertically with a matching run on the immediately preceding row.
                bool merged = false;
                if (y > 0U) {
                  for (auto it = subrects.rbegin(); it != subrects.rend(); ++it) {
                    if (it->y + it->h < y) {
                      break;
                    }
                    if (it->x == rx && it->w == rw && it->y + it->h == y) {
                      ++it->h;
                      merged = true;
                      break;
                    }
                  }
                }
                if (!merged) {
                  subrects.push_back(Subrect{rx, static_cast<uint8_t>(y), rw, 1U});
                }
              }
            }

            const bool need_bg = (!bg_valid || last_bg != bg);
            const bool need_fg = (!fg_valid || last_fg != fg);
            const size_t subrect_bytes = 1U + (need_bg ? bytes_per_pixel : 0U) +
                                         (need_fg ? bytes_per_pixel : 0U) + 1U +
                                         subrects.size() * 2U;
            const size_t raw_bytes = 1U + static_cast<size_t>(tile_n) * bytes_per_pixel;

            if (!subrects.empty() && subrects.size() <= 255U && subrect_bytes < raw_bytes) {
              uint8_t flags = kHextileAnySubrects;
              if (need_bg) {
                flags |= kHextileBgSpecified;
              }
              if (need_fg) {
                flags |= kHextileFgSpecified;
              }
              pkt.push_back(flags);
              if (need_bg) {
                append_pixel(bg);
                bg_valid = true;
                last_bg = bg;
              }
              if (need_fg) {
                append_pixel(fg);
                fg_valid = true;
                last_fg = fg;
              }
              pkt.push_back(static_cast<uint8_t>(subrects.size()));
              for (const Subrect& sr : subrects) {
                pkt.push_back(static_cast<uint8_t>((sr.x << 4U) | sr.y));
                pkt.push_back(static_cast<uint8_t>(((sr.w - 1U) << 4U) | (sr.h - 1U)));
              }
              emitted_subrects = true;
            }
          }

          if (!emitted_subrects) {
            // Complex tile (3+ colors or dense pattern): fall back to tile-local Raw.
            pkt.push_back(kHextileRaw);
            for (uint32_t i = 0U; i < tile_n; ++i) {
              append_pixel(tile[i]);
            }
            // RFC 6143 §7.7.4: Raw tile invalidates inherited bg/fg colors.
            bg_valid = false;
            fg_valid = false;
          }
        }
      }
    } else {
      AppendBe32(pkt, static_cast<uint32_t>(kEncodingRaw));

      if (client_pf_.IsNativeBgrx()) {
        // Zero-conversion fast path for standard 32-bpp little-endian BGRX clients.
        pkt.insert(pkt.end(), rect_bgrx.begin(), rect_bgrx.end());
      } else {
        const size_t pixel_count = static_cast<size_t>(rect.width) * rect.height;
        for (size_t i = 0U; i < pixel_count; ++i) {
          append_pixel(encode_pixel_val(rect_bgrx[i * 4U + 0U], rect_bgrx[i * 4U + 1U],
                                        rect_bgrx[i * 4U + 2U]));
        }
      }
    }
  }

  QueueTxOnLoop(pkt);
}

void VncServer::DispatchKeyEventOnLoop(bool down, uint32_t keysym) {
  const uint16_t keycode = KeysymToLinuxKeycode(keysym);
  if (keycode == 0U) {
    return;
  }

  InputEventCallback cb;
  {
    std::lock_guard<std::mutex> lock(cb_mu_);
    cb = kbd_cb_;
  }
  if (!cb) {
    return;
  }

  const std::array<InputEvent, 2> events = {{
      InputEvent{.type = VirtioInputBackend::kEvKey, .code = keycode, .value = down ? 1U : 0U},
      InputEvent{
          .type = VirtioInputBackend::kEvSyn, .code = VirtioInputBackend::kSynReport, .value = 0U},
  }};
  cb(events);
}

void VncServer::DispatchPointerEventOnLoop(uint8_t button_mask, uint16_t x, uint16_t y) {
  InputEventCallback cb;
  {
    std::lock_guard<std::mutex> lock(cb_mu_);
    cb = ptr_cb_;
  }
  if (!cb) {
    prev_button_mask_ = button_mask;
    return;
  }

  const uint32_t denom_x = (client_width_ > 1U) ? (client_width_ - 1U) : 1U;
  const uint32_t denom_y = (client_height_ > 1U) ? (client_height_ - 1U) : 1U;
  const uint32_t clamped_x = std::min<uint32_t>(x, denom_x);
  const uint32_t clamped_y = std::min<uint32_t>(y, denom_y);
  const uint32_t abs_x = (clamped_x * VirtioInputBackend::kTabletAbsMax) / denom_x;
  const uint32_t abs_y = (clamped_y * VirtioInputBackend::kTabletAbsMax) / denom_y;

  std::vector<InputEvent> events;
  events.reserve(8U);
  events.push_back(InputEvent{
      .type = VirtioInputBackend::kEvAbs, .code = VirtioInputBackend::kAbsX, .value = abs_x});
  events.push_back(InputEvent{
      .type = VirtioInputBackend::kEvAbs, .code = VirtioInputBackend::kAbsY, .value = abs_y});

  auto emit_button = [&](uint8_t bit, uint16_t btn_code) {
    const bool was = (prev_button_mask_ & bit) != 0U;
    const bool now = (button_mask & bit) != 0U;
    if (was != now) {
      events.push_back(
          InputEvent{.type = VirtioInputBackend::kEvKey, .code = btn_code, .value = now ? 1U : 0U});
    }
  };

  emit_button(0x01U, VirtioInputBackend::kBtnLeft);
  emit_button(0x02U, VirtioInputBackend::kBtnMiddle);
  emit_button(0x04U, VirtioInputBackend::kBtnRight);

  // RFB scroll wheel pulses: bit 3 = wheel up (+1), bit 4 = wheel down (-1).
  if ((button_mask & 0x08U) != 0U && (prev_button_mask_ & 0x08U) == 0U) {
    events.push_back(InputEvent{
        .type = VirtioInputBackend::kEvRel, .code = VirtioInputBackend::kRelWheel, .value = 1U});
  }
  if ((button_mask & 0x10U) != 0U && (prev_button_mask_ & 0x10U) == 0U) {
    events.push_back(InputEvent{.type = VirtioInputBackend::kEvRel,
                                .code = VirtioInputBackend::kRelWheel,
                                .value = static_cast<uint32_t>(-1)});
  }

  prev_button_mask_ = button_mask;
  events.push_back(InputEvent{
      .type = VirtioInputBackend::kEvSyn, .code = VirtioInputBackend::kSynReport, .value = 0U});
  cb(events);
}

}  // namespace prism
