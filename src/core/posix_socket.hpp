#pragma once

// =============================================================================
// core/posix_socket.hpp — Portable POSIX TCP Socket Helpers (Header-Clean)
// =============================================================================
//
// Centralizes non-blocking socket setup (`FD_CLOEXEC` + `O_NONBLOCK`),
// cross-platform `SIGPIPE` suppression (`SO_NOSIGPIPE` on macOS/BSD,
// `MSG_NOSIGNAL` on Linux), and IPv4 TCP listening-socket creation for Layer 1
// subsystems (`GdbStub`, `VncServer`, `UserNetBackend`).
//
// HEADER HYGIENE INVARIANT:
//   - Zero POSIX / OS socket headers (`<sys/socket.h>`, `<netinet/in.h>`,
//     `<arpa/inet.h>`, `<fcntl.h>`, `<unistd.h>`) may appear in this header;
//     all platform socket headers are strictly confined to `posix_socket.cpp`.
// =============================================================================

#include <cstdint>
#include <string_view>

#include "core/status.hpp"

namespace prism {

// Result of opening, binding, and listening on an IPv4 TCP socket.
struct TcpListenSocket {
  int fd = -1;
  uint16_t bound_port = 0U;
};

// Marks `fd` close-on-exec (`FD_CLOEXEC`) and non-blocking (`O_NONBLOCK`).
// Returns `false` if `fd < 0` or `fcntl(F_GETFL/F_SETFL)` fails.
bool SetSocketNonBlocking(int fd) noexcept;

// Disables per-socket `SIGPIPE` generation (`SO_NOSIGPIPE`) on platforms that
// support it (macOS/BSD). Safe no-op on Linux (use `SendFlagsNoSigPipe()`) or
// when `fd < 0`.
void DisableSocketSigPipe(int fd) noexcept;

// Returns the platform-appropriate `send(2)` flags to suppress `SIGPIPE`
// (`MSG_NOSIGNAL` on Linux, `0` on platforms without it).
int SendFlagsNoSigPipe() noexcept;

// Opens, configures (`FD_CLOEXEC`, `SO_REUSEADDR`, `SO_NOSIGPIPE`,
// `O_NONBLOCK`), binds, and listens on an IPv4 TCP socket, then queries the
// OS-assigned port via `getsockname()` (supporting ephemeral port `0`).
//
// Host resolution rules:
//   - `""` or `"0.0.0.0"` -> `INADDR_ANY`
//   - `"localhost"`       -> `127.0.0.1` (`INADDR_LOOPBACK`)
//   - Any other string    -> IPv4 literal parsed via `inet_pton(AF_INET, ...)`
//
// Closes the socket descriptor on every error path before returning.
Result<TcpListenSocket> OpenTcpListenSocket(std::string_view bind_host, uint16_t port, int backlog,
                                            std::string_view component);

}  // namespace prism
