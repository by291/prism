// =============================================================================
// host/fs/fuse_ops_meta.cpp — FUSE v7.31 Inode & Metadata Opcode Handlers
// =============================================================================
//
// Implements `FuseServer` metadata, namespace, lookup, attribute, symlink,
// link, statfs, and access handlers. All methods in this file are invoked
// while holding `inode_mu_` (strict lock order: `inode_mu_` ->
// `handle_table_.mu_` -> `dax_window_->mu_`).
// =============================================================================

// Ensure Linux glibc/musl expose `O_PATH` under strict `-std=c++20`
// (`CMAKE_CXX_EXTENSIONS OFF`) before any standard or POSIX header includes
// `<features.h>`.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "host/fs/fuse_server.hpp"

#include <fcntl.h>
#include <stdio.h>  // `renameat` (POSIX) and `renameatx_np` / `RENAME_EXCL` (macOS)
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <cerrno>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "host/fs/fuse_abi_translate.hpp"
#include "host/fs/fuse_codec.hpp"

namespace prism {

int FuseServer::RenameNoReplaceAt(int old_dirfd, const char* old_name, int new_dirfd,
                                  const char* new_name) noexcept {
#if defined(__APPLE__)
  // APFS/HFS+ provide an atomic non-replacing rename via `RENAME_EXCL`,
  // avoiding TOCTOU races without a `fstatat + renameat` fallback.
  return ::renameatx_np(old_dirfd, old_name, new_dirfd, new_name, RENAME_EXCL);
#elif defined(__linux__)
  // Linux `renameat2(..., RENAME_NOREPLACE)` (`flags == 1U`) is atomic and
  // surfaces `-EOPNOTSUPP` / `-EINVAL` directly on unsupported filesystems.
  return static_cast<int>(::syscall(SYS_renameat2, old_dirfd, old_name, new_dirfd, new_name, 1U));
#else
  (void)old_dirfd;
  (void)old_name;
  (void)new_dirfd;
  (void)new_name;
  errno = ENOTSUP;
  return -1;
#endif
}

int32_t FuseServer::StatInode(const InodeEntry& inode, uint64_t fh, bool use_fh,
                              struct stat& out_st) const {
  // When `FUSE_GETATTR_FH` (or `FATTR_FH`) is set, require strict `fh -> nodeid`
  // ownership in the corresponding handle table (`dir_handles_` for directories
  // to preserve Linux `fstat(dir_fd)`, `file_handles_` for non-directories).
  if (use_fh) {
    if (inode.is_dir) {
      const auto dir_fh = handle_table_.GetDirFd(fh, inode.nodeid);
      if (dir_fh == nullptr) {
        return -fuse::kLinuxEbadf;
      }
      if (inode.dir_fd < 0) {
        return -fuse::kLinuxEstale;
      }
      if (::fstat(inode.dir_fd, &out_st) == 0) {
        return 0;
      }
      return fuse::HostErrnoToLinux(errno);
    }

    const auto file_fh = handle_table_.GetFileFd(fh, inode.nodeid);
    if (file_fh == nullptr || file_fh->fd < 0) {
      return -fuse::kLinuxEbadf;
    }
    if (::fstat(file_fh->fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  if (inode.is_dir) {
    if (inode.dir_fd < 0) {
      return -fuse::kLinuxEstale;
    }
    if (::fstat(inode.dir_fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  int parent_fd = -1;
  std::string name;
  if (inodes_.ResolveNonDirAnchor(inode, parent_fd, name)) {
    if (::fstatat(parent_fd, name.c_str(), &out_st, AT_SYMLINK_NOFOLLOW) == 0) {
      return 0;
    }
    const int saved_errno = errno;
    // If the file was unlinked on disk while still held open by a guest `fh`,
    // fall back to `fstat` on a pinned open descriptor for this inode.
    const auto open_fd = handle_table_.FindOpenFdForNode(inode.nodeid);
    if (open_fd != nullptr && open_fd->fd >= 0 && ::fstat(open_fd->fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(saved_errno);
  }

  const auto open_fd = handle_table_.FindOpenFdForNode(inode.nodeid);
  if (open_fd != nullptr && open_fd->fd >= 0) {
    if (::fstat(open_fd->fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  return -fuse::kLinuxEnoent;
}

void FuseServer::HandleInit(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  fuse::FuseInitIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (in.major != fuse::kKernelVersion) {
    // Ask client to negotiate down to major version 7 if it sent a newer major.
    fuse::FuseInitOut out{};
    out.major = fuse::kKernelVersion;
    out.minor = fuse::kKernelMinorVersion;
    fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
    return;
  }

  uint32_t supported_flags = fuse::kInitAtomicOTrunc | fuse::kInitBigWrites |
                             fuse::kInitDoReaddirplus | fuse::kInitReaddirplusAuto |
                             fuse::kInitMaxPages;
  if (dax_window_ != nullptr) {
    supported_flags |= fuse::kInitMapAlignment;
  }

  fuse::FuseInitOut out{};
  out.major = fuse::kKernelVersion;
  out.minor = std::min(in.minor, fuse::kKernelMinorVersion);
  out.max_readahead = std::min(in.max_readahead, fuse::kMaxReadaheadBytes);
  out.flags = in.flags & supported_flags;
  out.max_background = fuse::kMaxBackground;
  out.congestion_threshold = fuse::kCongestionThreshold;
  out.max_write = fuse::kMaxWriteBytes;
  out.time_gran = 1U;
  out.max_pages = fuse::kMaxPages;
  if (dax_window_ != nullptr && (out.flags & fuse::kInitMapAlignment) != 0U) {
    out.map_alignment = dax_window_->MapAlignmentShift();
  }

  initialized_.store(true, std::memory_order_release);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleLookup(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  size_t off = 0U;
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleForget(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body) {
  fuse::FuseForgetIn in{};
  if (fuse_codec::ReadPod(body, 0U, in)) {
    inodes_.DecrementLookup(hdr.nodeid, in.nlookup);
  }
}

void FuseServer::HandleBatchForget(std::span<const uint8_t> body) {
  fuse::FuseBatchForgetIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    return;
  }

  size_t off = sizeof(fuse::FuseBatchForgetIn);
  for (uint32_t i = 0U; i < in.count; ++i) {
    fuse::FuseForgetOne item{};
    if (!fuse_codec::ReadPod(body, off, item)) {
      break;
    }
    inodes_.DecrementLookup(item.nodeid, item.nlookup);
    off += sizeof(fuse::FuseForgetOne);
  }
}

void FuseServer::HandleGetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  fuse::FuseGetattrIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  struct stat st{};
  const bool use_fh = (in.getattr_flags & fuse::kGetattrFh) != 0U;
  const int32_t err = StatInode(*inode, in.fh, use_fh, st);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse::FuseAttrOut out{};
  out.attr_valid = SandboxInodeTable::kDefaultCacheTtlSec;
  out.attr = fuse::HostStatToFuseAttr(st, inode->nodeid);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleSetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseSetattrIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  // Validate and pin `FATTR_FH` once up front (`inode_mu_` -> `handle_table_.mu_`).
  // Keeping `pinned_fh` alive across all attribute updates and the final `fstat`
  // prevents any race with a concurrent lock-free `RELEASE`/`RELEASEDIR`.
  std::shared_ptr<OwnedFd> pinned_fh;
  int fh_fd = -1;
  const bool has_fh = (in.valid & fuse::kFattrFh) != 0U;
  if (has_fh) {
    if (inode->is_dir) {
      pinned_fh = handle_table_.GetDirFd(in.fh, inode->nodeid);
      if (pinned_fh == nullptr || pinned_fh->fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
    } else {
      pinned_fh = handle_table_.GetFileFd(in.fh, inode->nodeid);
      if (pinned_fh == nullptr || pinned_fh->fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
      fh_fd = pinned_fh->fd;
    }
  }

  int parent_fd = -1;
  std::string name;
  const bool has_anchor = !inode->is_dir && inodes_.ResolveNonDirAnchor(*inode, parent_fd, name);

  // 1. Truncate (`FATTR_SIZE`).
  if ((in.valid & fuse::kFattrSize) != 0U) {
    if (inode->is_dir) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEisdir);
      return;
    }

    // Clamp active DAX `mmap_end` BEFORE `::ftruncate` shrinks the backing file
    // so concurrent guest BAR4 readers never touch truncated pages (SIGBUS-free).
    if (dax_window_ != nullptr) {
      dax_window_->OnInodeTruncate(inode->nodeid, in.size);
    }

    if (fh_fd >= 0) {
      if (::ftruncate(fh_fd, static_cast<off_t>(in.size)) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (has_anchor) {
      const int tmp_fd = ::openat(parent_fd, name.c_str(), O_WRONLY | O_NOFOLLOW | O_CLOEXEC);
      if (tmp_fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      const int rc = ::ftruncate(tmp_fd, static_cast<off_t>(in.size));
      const int saved_errno = errno;
      ::close(tmp_fd);
      if (rc != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
    } else {
      const auto open_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
      if (open_fd == nullptr || open_fd->fd < 0 ||
          ::ftruncate(open_fd->fd, static_cast<off_t>(in.size)) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique,
                                    (open_fd == nullptr || open_fd->fd < 0)
                                        ? -fuse::kLinuxEnoent
                                        : fuse::HostErrnoToLinux(errno));
        return;
      }
    }
  }

  // 2. Mode / permissions (`FATTR_MODE`).
  // On Linux, `fchmodat(..., AT_SYMLINK_NOFOLLOW)` returns `EOPNOTSUPP` even on
  // regular files, so we open with `O_NOFOLLOW` and call `fchmod` instead.
  if ((in.valid & fuse::kFattrMode) != 0U) {
    const auto mode = static_cast<mode_t>(in.mode & 07777U);
    if (fh_fd >= 0) {
      if (::fchmod(fh_fd, mode) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (inode->is_dir) {
      if (::fchmod(inode->dir_fd, mode) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (has_anchor) {
#if defined(__APPLE__)
      // On macOS, verify the anchor is not a symlink (Linux rejects symlink chmod
      // with `EOPNOTSUPP`) and call `fchmodat(..., AT_SYMLINK_NOFOLLOW)` so `0000`
      // files can be chmodded without opening them.
      struct stat link_st{};
      if (::fstatat(parent_fd, name.c_str(), &link_st, AT_SYMLINK_NOFOLLOW) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      if (S_ISLNK(link_st.st_mode)) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
        return;
      }
      if (::fchmodat(parent_fd, name.c_str(), mode, AT_SYMLINK_NOFOLLOW) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
#elif defined(__linux__)
      // On Linux, `fchmodat(..., AT_SYMLINK_NOFOLLOW)` fails with `EOPNOTSUPP` on
      // regular files and `openat(..., O_RDONLY)` fails with `EACCES` on `0000`
      // files. Open an `O_PATH | O_NOFOLLOW` descriptor, reject symlinks, and
      // invoke `chmod` via `/proc/self/fd/<fd>`.
      const int path_fd = ::openat(parent_fd, name.c_str(), O_PATH | O_NOFOLLOW | O_CLOEXEC);
      if (path_fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      struct stat path_st{};
      if (::fstat(path_fd, &path_st) != 0) {
        const int saved_errno = errno;
        ::close(path_fd);
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
      if (S_ISLNK(path_st.st_mode)) {
        ::close(path_fd);
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
        return;
      }
      const std::string proc_path = fmt::format("/proc/self/fd/{}", path_fd);
      int rc = ::chmod(proc_path.c_str(), mode);
      int saved_errno = errno;
      ::close(path_fd);
      if (rc != 0 && saved_errno == ENOENT) {
        // Fall back only when `/proc` is unavailable inside a stripped environment.
        const int tmp_fd = ::openat(parent_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (tmp_fd < 0) {
          fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
          return;
        }
        rc = ::fchmod(tmp_fd, mode);
        saved_errno = errno;
        ::close(tmp_fd);
      }
      if (rc != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
#else
      const int tmp_fd = ::openat(parent_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
      if (tmp_fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      const int rc = ::fchmod(tmp_fd, mode);
      const int saved_errno = errno;
      ::close(tmp_fd);
      if (rc != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
#endif
    } else {
      const auto open_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
      if (open_fd == nullptr || open_fd->fd < 0 || ::fchmod(open_fd->fd, mode) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique,
                                    (open_fd == nullptr || open_fd->fd < 0)
                                        ? -fuse::kLinuxEnoent
                                        : fuse::HostErrnoToLinux(errno));
        return;
      }
    }
  }

  // 3. Timestamps (`FATTR_ATIME` / `FATTR_MTIME` / `*_NOW`).
  const uint32_t time_mask =
      fuse::kFattrAtime | fuse::kFattrMtime | fuse::kFattrAtimeNow | fuse::kFattrMtimeNow;
  if ((in.valid & time_mask) != 0U) {
    struct timespec ts[2] = {};

    if ((in.valid & fuse::kFattrAtimeNow) != 0U) {
      ts[0].tv_nsec = UTIME_NOW;
    } else if ((in.valid & fuse::kFattrAtime) != 0U) {
      ts[0].tv_sec = static_cast<time_t>(in.atime);
      ts[0].tv_nsec = static_cast<long>(in.atimensec);
    } else {
      ts[0].tv_nsec = UTIME_OMIT;
    }

    if ((in.valid & fuse::kFattrMtimeNow) != 0U) {
      ts[1].tv_nsec = UTIME_NOW;
    } else if ((in.valid & fuse::kFattrMtime) != 0U) {
      ts[1].tv_sec = static_cast<time_t>(in.mtime);
      ts[1].tv_nsec = static_cast<long>(in.mtimensec);
    } else {
      ts[1].tv_nsec = UTIME_OMIT;
    }

    int rc = -1;
    if (fh_fd >= 0) {
      rc = ::futimens(fh_fd, ts);
    } else if (inode->is_dir) {
      rc = ::futimens(inode->dir_fd, ts);
    } else if (has_anchor) {
      rc = ::utimensat(parent_fd, name.c_str(), ts, AT_SYMLINK_NOFOLLOW);
    } else {
      const auto open_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
      if (open_fd != nullptr && open_fd->fd >= 0) {
        rc = ::futimens(open_fd->fd, ts);
      } else {
        errno = ENOENT;
      }
    }

    if (rc != 0) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
  }

  // 4. Ownership (`FATTR_UID` / `FATTR_GID`): intentionally accepted as a no-op
  // for unprivileged hosts so guest `tar` / `cp -a` / `apk` succeed cleanly.

  struct stat st{};
  int32_t stat_err = 0;
  if (has_fh) {
    // Stat our already-pinned `OwnedFd` (or `inode->dir_fd` for directories)
    // directly instead of re-querying `handle_table_`.
    const int stat_fd = inode->is_dir ? inode->dir_fd : pinned_fh->fd;
    if (stat_fd < 0) {
      stat_err = inode->is_dir ? -fuse::kLinuxEstale : -fuse::kLinuxEbadf;
    } else if (::fstat(stat_fd, &st) != 0) {
      stat_err = fuse::HostErrnoToLinux(errno);
    }
  } else {
    stat_err = StatInode(*inode, 0ULL, /*use_fh=*/false, st);
  }

  if (stat_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, stat_err);
    return;
  }

  fuse::FuseAttrOut out{};
  out.attr_valid = SandboxInodeTable::kDefaultCacheTtlSec;
  out.attr = fuse::HostStatToFuseAttr(st, inode->nodeid);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleReadlink(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf,
                                size_t max_out_bytes) {
  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (inode->is_dir) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int parent_fd = -1;
  std::string name;
  if (!inodes_.ResolveNonDirAnchor(*inode, parent_fd, name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  const size_t max_link = std::min<size_t>(4096U, max_out_bytes - sizeof(fuse::FuseOutHeader));
  std::vector<uint8_t> link_buf(max_link);
  const ssize_t n =
      ::readlinkat(parent_fd, name.c_str(), reinterpret_cast<char*>(link_buf.data()), max_link);
  if (n < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse_codec::WritePayloadReply(out_buf, hdr.unique,
                                std::span<const uint8_t>(link_buf.data(), static_cast<size_t>(n)));
}

void FuseServer::HandleSymlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  size_t off = 0U;
  std::string_view name;
  std::string_view target;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !fuse_codec::ExtractCString(body, off, target) || target.empty()) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  // Pre-check inode budget before creating on host so limit errors leave no orphan symlink.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const std::string target_str(target);
  if (::symlinkat(target_str.c_str(), parent_dir_fd, name_str.c_str()) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleMknod(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseMknodIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseMknodIn);
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Only regular files are permitted via `MKNOD`; device nodes/FIFOs are refused.
  if ((in.mode & S_IFMT) != 0U && !S_ISREG(in.mode)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEperm);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  // Pre-check inode budget before `openat(O_CREAT)` so limit errors leave no orphan file.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  const int fd = ::openat(parent_dir_fd, name_str.c_str(),
                          O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, mode);
  if (fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }
  ::close(fd);

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleMkdir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseMkdirIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseMkdirIn);
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  // Pre-check directory fd and inode caps before `mkdirat` so limit rejections
  // never leave an orphaned host directory.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/true); cap_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  if (::mkdirat(parent_dir_fd, name_str.c_str(), mode) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleUnlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf, bool is_rmdir) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  size_t off = 0U;
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  const std::string name_str(name);
  struct stat rmdir_st{};
  const bool have_rmdir_st =
      is_rmdir && (::fstatat(parent_dir_fd, name_str.c_str(), &rmdir_st, AT_SYMLINK_NOFOLLOW) == 0);

  const int flags = is_rmdir ? AT_REMOVEDIR : 0;
  if (::unlinkat(parent_dir_fd, name_str.c_str(), flags) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  if (is_rmdir) {
    if (have_rmdir_st) {
      inodes_.EraseDirHostMapping(HostInoKey{rmdir_st.st_dev, rmdir_st.st_ino});
    }
  } else {
    inodes_.DetachChildLink(hdr.nodeid, name);
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleRename(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf, bool is_rename2) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  uint64_t newdir = 0ULL;
  uint32_t flags = 0U;
  size_t off = 0U;

  if (is_rename2) {
    fuse::FuseRename2In in{};
    if (!fuse_codec::ReadPod(body, 0U, in)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
    newdir = in.newdir;
    flags = in.flags;
    off = sizeof(fuse::FuseRename2In);

    if ((flags & ~fuse::kRenameNoReplace) != 0U) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
  } else {
    fuse::FuseRenameIn in{};
    if (!fuse_codec::ReadPod(body, 0U, in)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
    newdir = in.newdir;
    off = sizeof(fuse::FuseRenameIn);
  }

  std::string_view oldname;
  std::string_view newname;
  if (!fuse_codec::ExtractCString(body, off, oldname) ||
      !fuse_codec::ExtractCString(body, off, newname) ||
      !SandboxInodeTable::IsValidSingleComponent(oldname) ||
      !SandboxInodeTable::IsValidSingleComponent(newname)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t old_err = 0;
  const InodeEntry* const old_parent = inodes_.FindDir(hdr.nodeid, old_err);
  if (old_parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, old_err);
    return;
  }
  const int old_dir_fd = old_parent->dir_fd;

  int32_t new_err = 0;
  const InodeEntry* const new_parent = inodes_.FindDir(newdir, new_err);
  if (new_parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, new_err);
    return;
  }
  const int new_dir_fd = new_parent->dir_fd;

  const std::string old_str(oldname);
  const std::string new_str(newname);

  struct stat src_st{};
  const bool src_exists =
      (::fstatat(old_dir_fd, old_str.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) == 0);

  struct stat dst_st{};
  const bool dst_exists =
      (::fstatat(new_dir_fd, new_str.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0);

  const bool same_path = (hdr.nodeid == newdir && oldname == newname);
  const bool same_inode = (src_exists && dst_exists && src_st.st_dev == dst_st.st_dev &&
                           src_st.st_ino == dst_st.st_ino);

#if defined(__APPLE__)
  // On Darwin, `renameatx_np(..., RENAME_EXCL)` returns `0` rather than `EEXIST`
  // when source and destination resolve to the same vnode (self-rename or
  // hardlink to the same file). Reject that case explicitly with `-EEXIST` to
  // match Linux `renameat2(..., RENAME_NOREPLACE)` semantics while still running
  // all cross-inode `RENAME_NOREPLACE` renames atomically in the kernel.
  if ((flags & fuse::kRenameNoReplace) != 0U && dst_exists && (same_path || same_inode)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEexist);
    return;
  }
#endif

  const int rc = ((flags & fuse::kRenameNoReplace) != 0U)
                     ? RenameNoReplaceAt(old_dir_fd, old_str.c_str(), new_dir_fd, new_str.c_str())
                     : ::renameat(old_dir_fd, old_str.c_str(), new_dir_fd, new_str.c_str());
  if (rc != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  // POSIX rename is a no-op when `old` and `new` identify the same directory entry
  // or two hard links to the same inode (`mv a a`, `mv dir dir`, `ln a b; mv a b`).
  // Skip cache erasure and link rewriting in both cases so anchors remain intact.
  if (!same_path && !same_inode) {
    if (dst_exists && S_ISDIR(dst_st.st_mode)) {
      inodes_.EraseDirHostMapping(HostInoKey{dst_st.st_dev, dst_st.st_ino});
    }
    inodes_.MoveChildLink(hdr.nodeid, oldname, newdir, newname);
  }
  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleLink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseLinkIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseLinkIn);
  std::string_view newname;
  if (!fuse_codec::ExtractCString(body, off, newname) ||
      !SandboxInodeTable::IsValidSingleComponent(newname)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const src = inodes_.Find(in.oldnodeid);
  if (src == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (src->is_dir) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEperm);
    return;
  }

  int src_parent_fd = -1;
  std::string src_name;
  if (!inodes_.ResolveNonDirAnchor(*src, src_parent_fd, src_name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  int32_t dst_err = 0;
  const InodeEntry* const dst_parent = inodes_.FindDir(hdr.nodeid, dst_err);
  if (dst_parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, dst_err);
    return;
  }
  const int dst_dir_fd = dst_parent->dir_fd;

  // If the link target's host inode is not already live in `host_ino_to_nodeid_`,
  // `LookupOrInsertChild` would require a new inode slot; enforce the cap before
  // creating a host hard link.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    struct stat src_st{};
    if (::fstatat(src_parent_fd, src_name.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) == 0 &&
        !inodes_.IsReusableCachedInode(src_st)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
      return;
    }
  }

  const std::string new_str(newname);
  // `flags = 0` explicitly avoids `AT_SYMLINK_FOLLOW`.
  if (::linkat(src_parent_fd, src_name.c_str(), dst_dir_fd, new_str.c_str(), 0) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, newname, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleStatfs(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf) {
  struct statvfs st{};
  if (::fstatvfs(inodes_.RootFd(), &st) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseStatfsOut out{};
  out.st.blocks = static_cast<uint64_t>(st.f_blocks);
  out.st.bfree = static_cast<uint64_t>(st.f_bfree);
  out.st.bavail = static_cast<uint64_t>(st.f_bavail);
  out.st.files = static_cast<uint64_t>(st.f_files);
  out.st.ffree = static_cast<uint64_t>(st.f_ffree);
  out.st.bsize = (st.f_bsize > 0) ? static_cast<uint32_t>(st.f_bsize) : 4096U;
  out.st.namelen = (st.f_namemax > 0) ? static_cast<uint32_t>(st.f_namemax) : 255U;
  out.st.frsize = (st.f_frsize > 0) ? static_cast<uint32_t>(st.f_frsize) : out.st.bsize;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleAccess(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  fuse::FuseAccessIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (inodes_.Find(hdr.nodeid) == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  // Linux `W_OK == 2`.
  if (cfg_.read_only && (in.mask & 2U) != 0U) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

}  // namespace prism
