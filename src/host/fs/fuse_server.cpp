// =============================================================================
// host/fs/fuse_server.cpp — Sandboxed Cross-Platform FUSE v7.31 Server Core
// =============================================================================
//
// Owns `FuseServer` construction, lifecycle (`Reset` / `ResetLocked`), atomic
// and locked inspection counters, and top-level `HandleRequest` dispatch.
// Metadata and I/O opcode implementations live in `fuse_ops_meta.cpp` and
// `fuse_ops_io.cpp`.
// =============================================================================

#include "host/fs/fuse_server.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <utility>

#include "host/fs/fuse_abi_translate.hpp"
#include "host/fs/fuse_codec.hpp"

namespace prism {

Result<std::unique_ptr<FuseServer>> FuseServer::Create(ShareConfig cfg, FuseServerLimits limits,
                                                       std::shared_ptr<DaxWindow> dax_window) {
  if (const Status st = ValidateShareConfigs({cfg}); !st.IsOk()) {
    return st;
  }

  const int root_fd = ::open(cfg.host_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (root_fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "failed to open VirtIO-fs root directory '{}': {}",
                          cfg.host_path, std::strerror(errno));
  }

  struct stat root_st{};
  if (::fstat(root_fd, &root_st) != 0) {
    const int saved_errno = errno;
    ::close(root_fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "failed to stat VirtIO-fs root directory '{}': {}",
                          cfg.host_path, std::strerror(saved_errno));
  }

  const HostInoKey root_key{root_st.st_dev, root_st.st_ino};
  return std::unique_ptr<FuseServer>(
      new FuseServer(std::move(cfg), limits, root_fd, root_key, std::move(dax_window)));
}

FuseServer::FuseServer(ShareConfig cfg, FuseServerLimits limits, int root_fd, HostInoKey root_key,
                       std::shared_ptr<DaxWindow> dax_window)
    : cfg_(std::move(cfg)),
      limits_(limits),
      dax_window_(std::move(dax_window)),
      inodes_(root_fd, root_key, limits),
      handle_table_(limits) {}

FuseServer::~FuseServer() {
  Reset();
}

void FuseServer::Reset() {
  std::lock_guard<std::mutex> lock(inode_mu_);
  ResetLocked();
}

void FuseServer::ResetLocked() {
  // Always hold `inode_mu_` while calling `handle_table_.Reset()` (strict lock
  // order `inode_mu_` -> `handle_table_.mu_`) so any concurrent lock-free
  // `OPENDIR` that captured `expected_gen` under `inode_mu_` before `Reset()`
  // is guaranteed to observe the bumped `reset_gen_` and abort with `-ESTALE`.
  initialized_.store(false, std::memory_order_release);
  inodes_.Reset();
  handle_table_.Reset();
  if (dax_window_ != nullptr) {
    dax_window_->Reset();
  }
}

bool FuseServer::IsInitialized() const noexcept {
  return initialized_.load(std::memory_order_acquire);
}

size_t FuseServer::LiveInodeCount() const noexcept {
  std::lock_guard<std::mutex> lock(inode_mu_);
  return inodes_.LiveInodeCount();
}

size_t FuseServer::OpenFileHandleCount() const noexcept {
  return handle_table_.OpenFileHandleCount();
}

size_t FuseServer::OpenDirHandleCount() const noexcept {
  return handle_table_.OpenDirHandleCount();
}

void FuseServer::HandleRequest(std::span<const uint8_t> in_bytes, std::vector<uint8_t>& out_buf,
                               size_t max_out_bytes) {
  out_buf.clear();

  fuse::FuseInHeader hdr{};
  std::span<const uint8_t> body;
  if (!fuse_codec::ParseInHeader(in_bytes, hdr, body)) {
    if (max_out_bytes >= sizeof(fuse::FuseOutHeader)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    }
    return;
  }

  // No-reply opcodes (`FORGET` / `BATCH_FORGET`) must leave `out_buf` empty.
  if (hdr.opcode == fuse::kOpForget) {
    std::lock_guard<std::mutex> lock(inode_mu_);
    HandleForget(hdr, body);
    return;
  }

  if (hdr.opcode == fuse::kOpBatchForget) {
    std::lock_guard<std::mutex> lock(inode_mu_);
    HandleBatchForget(body);
    return;
  }

  if (max_out_bytes < sizeof(fuse::FuseOutHeader)) {
    return;
  }

  // Handle-only and lock-free fast paths: these opcodes either touch only
  // `handle_table_` (never acquiring `inode_mu_`), run completely lock-free,
  // or coordinate `handle_table_` and `inode_mu_` internally without holding
  // `inode_mu_` across blocking I/O.
  switch (hdr.opcode) {
    case fuse::kOpRead:
      HandleRead(hdr, body, out_buf, max_out_bytes);
      break;
    case fuse::kOpWrite:
      HandleWrite(hdr, body, out_buf);
      break;
    case fuse::kOpFsync:
      HandleFsync(hdr, body, out_buf, /*is_dir=*/false);
      break;
    case fuse::kOpFsyncdir:
      HandleFsync(hdr, body, out_buf, /*is_dir=*/true);
      break;
    case fuse::kOpSyncfs:
      while (::fsync(inodes_.RootFd()) != 0 && errno == EINTR) {
      }
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
      break;
    case fuse::kOpInterrupt:
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
      break;
    case fuse::kOpFlush:
      HandleFlush(hdr, body, out_buf);
      break;
    case fuse::kOpRelease:
      HandleRelease(hdr, body, out_buf);
      break;
    case fuse::kOpReleasedir:
      HandleReleasedir(hdr, body, out_buf);
      break;
    case fuse::kOpOpendir:
      HandleOpendir(hdr, out_buf);
      break;
    case fuse::kOpReaddir:
      HandleReaddir(hdr, body, out_buf, max_out_bytes, /*plus=*/false);
      break;
    case fuse::kOpReaddirplus:
      HandleReaddir(hdr, body, out_buf, max_out_bytes, /*plus=*/true);
      break;
    case fuse::kOpFallocate:
      HandleFallocate(hdr, body, out_buf);
      break;
    case fuse::kOpSetupMapping:
      HandleSetupMapping(hdr, body, out_buf);
      break;
    case fuse::kOpRemoveMapping:
      HandleRemoveMapping(hdr, body, out_buf);
      break;
    default: {
      std::lock_guard<std::mutex> lock(inode_mu_);
      switch (hdr.opcode) {
        case fuse::kOpInit:
          HandleInit(hdr, body, out_buf);
          break;
        case fuse::kOpDestroy:
          ResetLocked();
          fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
          break;
        case fuse::kOpLookup:
          HandleLookup(hdr, body, out_buf);
          break;
        case fuse::kOpGetattr:
          HandleGetattr(hdr, body, out_buf);
          break;
        case fuse::kOpSetattr:
          HandleSetattr(hdr, body, out_buf);
          break;
        case fuse::kOpReadlink:
          HandleReadlink(hdr, out_buf, max_out_bytes);
          break;
        case fuse::kOpSymlink:
          HandleSymlink(hdr, body, out_buf);
          break;
        case fuse::kOpMknod:
          HandleMknod(hdr, body, out_buf);
          break;
        case fuse::kOpMkdir:
          HandleMkdir(hdr, body, out_buf);
          break;
        case fuse::kOpUnlink:
          HandleUnlink(hdr, body, out_buf, /*is_rmdir=*/false);
          break;
        case fuse::kOpRmdir:
          HandleUnlink(hdr, body, out_buf, /*is_rmdir=*/true);
          break;
        case fuse::kOpRename:
          HandleRename(hdr, body, out_buf, /*is_rename2=*/false);
          break;
        case fuse::kOpRename2:
          HandleRename(hdr, body, out_buf, /*is_rename2=*/true);
          break;
        case fuse::kOpLink:
          HandleLink(hdr, body, out_buf);
          break;
        case fuse::kOpOpen:
          HandleOpen(hdr, body, out_buf);
          break;
        case fuse::kOpCreate:
          HandleCreate(hdr, body, out_buf);
          break;
        case fuse::kOpStatfs:
          HandleStatfs(hdr, out_buf);
          break;
        case fuse::kOpAccess:
          HandleAccess(hdr, body, out_buf);
          break;
        default:
          // Unsupported opcodes (xattrs, POSIX locks, DAX mappings, etc.) cleanly
          // return `-ENOSYS` so the Linux FUSE client disables them permanently.
          fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnosys);
          break;
      }
      break;
    }
  }

  // Defensive guard: never exceed caller's writable virtqueue buffer capacity.
  if (out_buf.size() > max_out_bytes) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEio);
  }
}

}  // namespace prism
