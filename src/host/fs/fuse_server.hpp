#pragma once

// =============================================================================
// host/fs/fuse_server.hpp — Sandboxed Cross-Platform FUSE v7.31 Filesystem Server
// =============================================================================
//
// Implements a rootless, self-contained FUSE v7.31 protocol engine anchored to
// a single host directory (`root_fd_`) with zero external dependencies (no
// `libfuse`, `macFUSE`, or `vhost-user`).
//
// ARCHITECTURE & LOCKING INVARIANTS:
//   - Wire framing (`fuse_codec`), O(1) sandboxed inode indexing
//     (`SandboxInodeTable`), and handle lifecycle (`FuseHandleTable`) are
//     decomposed into dedicated collaborators.
//   - Strict global lock hierarchy: `inode_mu_` -> `handle_table_.mu_` (NEVER
//     reversed).
//   - Handle-only & lock-free opcodes (`READ`, `WRITE`, `FSYNC`, `FSYNCDIR`,
//     `SYNCFS`, `INTERRUPT`, `FLUSH`, `RELEASE`, `RELEASEDIR`, `READDIR`, and
//     `OPENDIR`'s directory scan) never hold `inode_mu_` across blocking I/O.
//   - `kRootNodeId` (`1`) holds an immutable `O_RDONLY | O_DIRECTORY | O_CLOEXEC`
//     fd for the exported host directory; child dirs use `O_NOFOLLOW | O_DIRECTORY`,
//     non-dirs use `{parent_dir_fd, validated_single_component}` with `O_NOFOLLOW`
//     / `AT_SYMLINK_NOFOLLOW`, and read-only shares reject mutations with `-EROFS`.
// =============================================================================

#include <sys/stat.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "core/status.hpp"
#include "host/fs/dax_window.hpp"
#include "host/fs/fuse_handle_table.hpp"
#include "host/fs/fuse_limits.hpp"
#include "host/fs/fuse_protocol.hpp"
#include "host/fs/sandbox_inode_table.hpp"
#include "host/fs/share_config.hpp"

namespace prism {

// Stateful FUSE v7.31 request processor confined to one host directory.
class FuseServer {
 public:
  // Soft cap on simultaneously open guest file + directory handles.
  static constexpr size_t kMaxOpenHandles = 1024U;

  // Hard cap on a single `FUSE_READ` / `FUSE_READDIR` payload so an untrusted
  // guest cannot trigger a multi-gigabyte host allocation via `in.size` or
  // `max_out_bytes`.
  static constexpr size_t kMaxReadBytes = 256U * 1024U;

  // Opens `cfg.host_path` as the immutable sandbox root and constructs a server.
  // An optional shared `DaxWindow` enables `FUSE_MAP_ALIGNMENT`,
  // `FUSE_SETUPMAPPING`, and `FUSE_REMOVEMAPPING` on PCI VirtIO-fs shares.
  static Result<std::unique_ptr<FuseServer>> Create(
      ShareConfig cfg, FuseServerLimits limits = {},
      std::shared_ptr<DaxWindow> dax_window = nullptr);

  ~FuseServer();

  FuseServer(const FuseServer&) = delete;
  FuseServer& operator=(const FuseServer&) = delete;

  // Processes one serialized FUSE request (`in_bytes`) and writes the binary
  // response (including `FuseOutHeader`) into `out_buf` (capped at `max_out_bytes`).
  //
  // Requests with no FUSE reply (`FUSE_FORGET`, `FUSE_BATCH_FORGET`) clear
  // `out_buf` so the caller completes the virtqueue chain with `bytes_written = 0`.
  void HandleRequest(std::span<const uint8_t> in_bytes, std::vector<uint8_t>& out_buf,
                     size_t max_out_bytes);

  // Closes all guest-opened file/dir handles and resets the inode table back to
  // only `kRootNodeId` (preserving `root_fd_` for post-reboot remounts).
  void Reset();

  const ShareConfig& Config() const noexcept { return cfg_; }
  const FuseServerLimits& Limits() const noexcept { return limits_; }
  const std::shared_ptr<DaxWindow>& Dax() const noexcept { return dax_window_; }
  bool IsInitialized() const noexcept;

  // Inspection helpers for deterministic unit testing (thread-safe).
  size_t LiveInodeCount() const noexcept;
  size_t OpenFileHandleCount() const noexcept;
  size_t OpenDirHandleCount() const noexcept;

 private:
  FuseServer(ShareConfig cfg, FuseServerLimits limits, int root_fd, HostInoKey root_key,
             std::shared_ptr<DaxWindow> dax_window);
  void ResetLocked();

  static int RenameNoReplaceAt(int old_dirfd, const char* old_name, int new_dirfd,
                               const char* new_name) noexcept;

  int32_t StatInode(const InodeEntry& inode, uint64_t fh, bool use_fh, struct stat& out_st) const;

  // Per-opcode handlers. Handlers invoked under `inode_mu_` assume exclusive
  // access to `inodes_`; handle-only handlers (`READ`, `WRITE`, `FSYNC`,
  // `FSYNCDIR`, `FLUSH`, `RELEASE`, `RELEASEDIR`, `OPENDIR`, `READDIR`) manage
  // their own synchronization without blocking metadata operations.
  void HandleInit(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf);
  void HandleLookup(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf);
  void HandleForget(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body);
  void HandleBatchForget(std::span<const uint8_t> body);
  void HandleGetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleSetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleReadlink(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf,
                      size_t max_out_bytes);
  void HandleSymlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleMknod(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleMkdir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleUnlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf, bool is_rmdir);
  void HandleRename(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf, bool is_rename2);
  void HandleLink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf);
  void HandleOpen(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf);
  void HandleCreate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf);
  void HandleRead(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf, size_t max_out_bytes);
  void HandleWrite(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleFlush(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleRelease(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleFsync(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf, bool is_dir);
  void HandleOpendir(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf);
  void HandleReaddir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf, size_t max_out_bytes, bool plus);
  void HandleReleasedir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                        std::vector<uint8_t>& out_buf);
  void HandleStatfs(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf);
  void HandleAccess(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf);
  void HandleFallocate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                       std::vector<uint8_t>& out_buf);
  void HandleSetupMapping(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                          std::vector<uint8_t>& out_buf);
  void HandleRemoveMapping(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                           std::vector<uint8_t>& out_buf);

  ShareConfig cfg_;
  FuseServerLimits limits_{};
  std::shared_ptr<DaxWindow> dax_window_;
  std::atomic<bool> initialized_{false};

  // Protects `inodes_`. Strict global lock order:
  // `inode_mu_` -> `handle_table_.mu_` -> `dax_window_->mu_`.
  mutable std::mutex inode_mu_;
  SandboxInodeTable inodes_;
  FuseHandleTable handle_table_;
};

}  // namespace prism
