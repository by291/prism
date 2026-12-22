// =============================================================================
// core/posix_socket.cpp — Portable POSIX TCP Socket Helpers Implementation
// =============================================================================

#include "core/posix_socket.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string>

namespace prism {

bool SetSocketNonBlocking(int fd) noexcept {
  if (fd < 0) {
    return false;
  }

  // Prevent child processes from inheriting emulator debugger/display sockets.
  const int fd_flags = ::fcntl(fd, F_GETFD, 0);
  if (fd_flags >= 0) {
    (void)::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
  }

  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return false;
  }

  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void DisableSocketSigPipe(int fd) noexcept {
  if (fd < 0) {
    return;
  }

#if defined(SO_NOSIGPIPE)
  const int one = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

int SendFlagsNoSigPipe() noexcept {
#if defined(MSG_NOSIGNAL)
  return MSG_NOSIGNAL;
#else
  return 0;
#endif
}

Result<TcpListenSocket> OpenTcpListenSocket(std::string_view bind_host, uint16_t port, int backlog,
                                            std::string_view component) {
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);

  if (bind_host.empty() || bind_host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (bind_host == "localhost") {
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  } else {
    const std::string host_cstr(bind_host);
    if (::inet_pton(AF_INET, host_cstr.c_str(), &addr.sin_addr) != 1) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "{}: invalid IPv4 bind address '{}'",
                            component, bind_host);
    }
  }

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "{}: socket() failed: {}", component,
                          std::strerror(errno));
  }

  const int reuse = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  DisableSocketSigPipe(fd);

  if (!SetSocketNonBlocking(fd)) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "{}: fcntl(O_NONBLOCK) failed: {}", component,
                          std::strerror(err));
  }

  if (::bind(fd, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(fd);
    const std::string_view display_host =
        bind_host.empty() ? std::string_view("0.0.0.0") : bind_host;
    return Status::Errorf(ErrorCode::IO_ERROR, "{}: failed to bind {}:{}: {}", component,
                          display_host, port, std::strerror(err));
  }

  if (::listen(fd, backlog) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "{}: listen() failed: {}", component,
                          std::strerror(err));
  }

  struct sockaddr_in bound_addr{};
  socklen_t bound_len = sizeof(bound_addr);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound_addr), &bound_len) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "{}: getsockname() failed: {}", component,
                          std::strerror(err));
  }

  return TcpListenSocket{
      .fd = fd,
      .bound_port = ntohs(bound_addr.sin_port),
  };
}

}  // namespace prism
