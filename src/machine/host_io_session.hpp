#pragma once

// =============================================================================
// machine/host_io_session.hpp — RAII Host Async I/O & Backend Session Owner
// =============================================================================
//
// Owns all host-side interactive and asynchronous I/O subsystems shared by a
// `Machine` instance in a strict, deterministic lifetime order:
//   - `io_loop_`       (`IoEventLoop` driving fds, timers, and signals)
//   - `console_`       (`HostConsole` raw TTY, stdin polling, and signals)
//   - `user_net_`      (optional `libslirp` user-mode networking)
//   - `vnc_server_`    (optional RFB 3.8 display server)
//   - `audio_backend_` (optional CoreAudio / Null / WAV sink)
//
// LIFETIME & TEARDOWN INVARIANTS:
// 1. Reverse member destruction strictly tears down `audio_backend_` ->
//    `vnc_server_` -> `user_net_` -> `console_` -> `io_loop_` so every watcher
//    and backend detaches before `io_loop_` itself is destroyed.
// 2. `Machine` declares `HostIoSession host_io_` strictly BEFORE `hv_vm_`,
//    `board_`, `shared_tb_store_`, `cpus_`, `smp_`, and `gdb_` so board
//    peripherals holding raw `NetBackend*`/`DisplaySink*`/`AudioSink*`
//    pointers always destruct before `host_io_`.
// 3. `AttachAndStart()` rolls back every already-attached watcher in reverse
//    order (`audio_backend_` -> `vnc_server_` -> `user_net_` -> `board` ->
//    `console_`) if `io_loop_->Start()` fails.
// 4. `DetachAndStop()` is idempotent and serves as the single teardown path
//    across `Machine::Run()`, warm reboot, `~Machine()`, and `~HostIoSession()`.
//
// HEADER HYGIENE: strictly arch-neutral — forward-declares all concrete I/O
// backends, `IoEventLoop`, `HostConsole`, `PlatformBoard`, and
// `GdbSessionController`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "core/status.hpp"
#include "machine/machine_config.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class GdbSessionController;
class HostAudioBackend;
class HostConsole;
class IoEventLoop;
class PlatformBoard;
class UserNetBackend;
class VncServer;

// Console event callbacks wired onto `HostConsole` by `AttachAndStart()`.
struct HostIoConsoleCallbacks {
  std::function<void(uint8_t)> on_rx_byte;
  std::function<void()> on_exit_requested;
  std::function<void()> on_eof_notify;
  std::function<void(uint16_t cols, uint16_t rows)> on_resize;
};

// RAII owner for `IoEventLoop`, `HostConsole`, and optional host I/O backends.
class HostIoSession {
 public:
  explicit HostIoSession(bool enable_stdin = true);
  ~HostIoSession();

  HostIoSession(const HostIoSession&) = delete;
  HostIoSession& operator=(const HostIoSession&) = delete;

  // Initializes optional user-mode networking, VNC server, and audio backend
  // from `platform`, logging startup summaries through `logger` when non-null.
  Status InitBackends(const MachineConfig::PlatformConfig& platform, spdlog::logger* logger);

  // Allocates the portable `IoEventLoop` instance owned by this session.
  Status CreateEventLoop();

  // Attaches `board`, `console_`, and all enabled host backends onto
  // `io_loop_` and starts the host I/O thread. If `io_loop_->Start()` fails,
  // rolls back every attached watcher in reverse order before returning.
  Status AttachAndStart(PlatformBoard& board, HostIoConsoleCallbacks console_cbs);

  // Idempotently tears down optional async VirtIO workers, GDB socket watch,
  // all backend/board/console event-loop attachments, joins the I/O thread, and
  // optionally drains in-flight async I/O before returning.
  void DetachAndStop(PlatformBoard* board, GdbSessionController* gdb, bool drain_async_io,
                     bool shutdown_async_io);

  // Resets optional networking, VNC, and audio backends across warm reboot.
  // Caller guarantees `io_loop_` is stopped.
  void ResetBackends();

  IoEventLoop* IoLoop() noexcept { return io_loop_.get(); }
  const IoEventLoop* IoLoop() const noexcept { return io_loop_.get(); }
  HostConsole* Console() noexcept { return console_.get(); }
  const HostConsole* Console() const noexcept { return console_.get(); }
  UserNetBackend* UserNet() noexcept { return user_net_.get(); }
  const UserNetBackend* UserNet() const noexcept { return user_net_.get(); }
  VncServer* Vnc() noexcept { return vnc_server_.get(); }
  const VncServer* Vnc() const noexcept { return vnc_server_.get(); }
  HostAudioBackend* Audio() noexcept { return audio_backend_.get(); }
  const HostAudioBackend* Audio() const noexcept { return audio_backend_.get(); }

  std::vector<uint16_t> BoundHostFwdPorts() const;
  uint16_t VncBoundPort() const noexcept;

 private:
  void DetachWatchers(PlatformBoard* board);

  // Declared strictly so reverse destruction tears down every watcher/backend
  // (`audio_backend_` -> `vnc_server_` -> `user_net_` -> `console_`) while
  // `io_loop_` is still alive, and destroys `io_loop_` strictly last.
  std::unique_ptr<IoEventLoop> io_loop_;
  std::unique_ptr<HostConsole> console_;
  std::unique_ptr<UserNetBackend> user_net_;
  std::unique_ptr<VncServer> vnc_server_;
  std::unique_ptr<HostAudioBackend> audio_backend_;
};

}  // namespace prism
