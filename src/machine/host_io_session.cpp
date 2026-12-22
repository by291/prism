// =============================================================================
// machine/host_io_session.cpp — RAII Host Async I/O & Backend Session Owner
// =============================================================================

#include "machine/host_io_session.hpp"

#include <utility>

#include <spdlog/logger.h>

#include "host/audio/audio_config.hpp"
#include "host/audio/host_audio_backend.hpp"
#include "host/display/vnc_config.hpp"
#include "host/display/vnc_server.hpp"
#include "host/io/io_event_loop.hpp"
#include "host/net/user_net_backend.hpp"
#include "machine/gdb_session_controller.hpp"
#include "machine/host_console.hpp"
#include "machine/platform_board.hpp"

namespace prism {

HostIoSession::HostIoSession(bool enable_stdin)
    : console_(std::make_unique<HostConsole>(enable_stdin)) {}

HostIoSession::~HostIoSession() {
  DetachAndStop(/*board=*/nullptr, /*gdb=*/nullptr, /*drain_async_io=*/false,
                /*shutdown_async_io=*/false);
}

Status HostIoSession::InitBackends(const MachineConfig::PlatformConfig& platform,
                                   spdlog::logger* logger) {
  // 1. Optionally initialize user-mode networking (`libslirp` NAT + eager `hostfwd` bind).
  if (platform.net_mode == MachineConfig::NetMode::USER) {
    UserNetConfig net_cfg{};
    net_cfg.hostfwd_rules = platform.hostfwd_rules;
    auto net_res = UserNetBackend::Create(net_cfg);
    if (!net_res.IsOk()) {
      return net_res.GetStatus();
    }
    user_net_ = std::move(net_res).Value();
  }

  // 2. Optionally initialize the RFB 3.8 VNC display server (`--vnc`).
  if (platform.vnc.has_value()) {
    const VncConfig& vnc_cfg = *platform.vnc;
    auto vnc_res = VncServer::Create(vnc_cfg);
    if (!vnc_res.IsOk()) {
      return vnc_res.GetStatus();
    }
    vnc_server_ = std::move(vnc_res).Value();
    if (logger != nullptr) {
      logger->info("[vnc] listening on {}:{} ({}x{})", vnc_server_->BoundHost(),
                   vnc_server_->BoundPort(), vnc_cfg.width, vnc_cfg.height);
    }
  }

  // 3. Optionally initialize the host audio backend (`--audio`).
  if (platform.audio.kind != AudioBackendKind::NONE) {
    auto audio_res = HostAudioBackend::Create(platform.audio);
    if (!audio_res.IsOk()) {
      return audio_res.GetStatus();
    }
    audio_backend_ = std::move(audio_res).Value();
    if (logger != nullptr) {
      if (platform.audio.kind == AudioBackendKind::WAV) {
        logger->info("[audio] VirtIO-snd enabled (wav -> {})", platform.audio.wav_path);
      } else {
        logger->info("[audio] VirtIO-snd enabled (backend={})",
                     AudioBackendKindName(audio_backend_->EffectiveKind()));
      }
    }
  }

  return Status::Ok();
}

Status HostIoSession::CreateEventLoop() {
  auto io_loop_res = IoEventLoop::Create();
  if (!io_loop_res.IsOk()) {
    return io_loop_res.GetStatus();
  }
  io_loop_ = std::move(io_loop_res).Value();
  return Status::Ok();
}

Status HostIoSession::AttachAndStart(PlatformBoard& board, HostIoConsoleCallbacks console_cbs) {
  if (io_loop_ == nullptr) {
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "HostIoSession::AttachAndStart called before CreateEventLoop()");
  }

  board.AttachEventLoop(*io_loop_);
  console_->AttachToEventLoop(
      *io_loop_, std::move(console_cbs.on_rx_byte), std::move(console_cbs.on_exit_requested),
      std::move(console_cbs.on_eof_notify), std::move(console_cbs.on_resize));
  if (user_net_ != nullptr) {
    user_net_->AttachToEventLoop(*io_loop_);
  }
  if (vnc_server_ != nullptr) {
    vnc_server_->AttachToEventLoop(*io_loop_);
  }
  if (audio_backend_ != nullptr) {
    audio_backend_->AttachToEventLoop(*io_loop_);
  }

  const Status io_st = io_loop_->Start();
  if (!io_st.IsOk()) {
    // Roll back every already-attached watcher in strict reverse order so no
    // stale watch or timer callback remains registered on the stopped loop.
    DetachWatchers(&board);
  }
  return io_st;
}

void HostIoSession::DetachWatchers(PlatformBoard* board) {
  if (audio_backend_ != nullptr) {
    audio_backend_->DetachFromEventLoop();
  }
  if (vnc_server_ != nullptr) {
    vnc_server_->DetachFromEventLoop();
  }
  if (user_net_ != nullptr) {
    user_net_->DetachFromEventLoop();
  }
  if (board != nullptr) {
    board->DetachEventLoop();
  }
  if (console_ != nullptr) {
    console_->DetachFromEventLoop();
  }
}

void HostIoSession::DetachAndStop(PlatformBoard* board, GdbSessionController* gdb,
                                  bool drain_async_io, bool shutdown_async_io) {
  // 1. Stop optional board async VirtIO worker pools and detach board timers
  //    strictly BEFORE detaching host watchers or destroying
  //    `smp_`/`cpus_`/`shared_tb_store_` so no background callback fires
  //    during teardown.
  if (board != nullptr) {
    if (shutdown_async_io) {
      board->ShutdownAsyncIo();
    }
    board->DetachEventLoop();
  }

  // 2. Detach all active host watchers (`gdb_`, `audio_backend_`, `vnc_server_`,
  //    `user_net_`, `console_`) before joining the host I/O thread.
  if (gdb != nullptr) {
    gdb->SyncWatch(false);
  }
  DetachWatchers(/*board=*/nullptr);

  // 3. Join the host I/O loop thread cleanly, then optionally drain any
  //    in-flight async VirtIO requests (e.g., before warm reboot or TTY restore).
  if (io_loop_ != nullptr) {
    io_loop_->Stop();
  }
  if (drain_async_io && board != nullptr) {
    board->DrainAsyncIo();
  }
}

void HostIoSession::ResetBackends() {
  if (user_net_ != nullptr) {
    user_net_->Reset();
  }
  if (vnc_server_ != nullptr) {
    vnc_server_->Reset();
  }
  if (audio_backend_ != nullptr) {
    audio_backend_->Reset();
  }
}

std::vector<uint16_t> HostIoSession::BoundHostFwdPorts() const {
  return user_net_ ? user_net_->BoundHostFwdPorts() : std::vector<uint16_t>{};
}

uint16_t HostIoSession::VncBoundPort() const noexcept {
  return vnc_server_ ? vnc_server_->BoundPort() : 0U;
}

}  // namespace prism
