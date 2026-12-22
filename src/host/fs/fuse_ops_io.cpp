// =============================================================================
// host/fs/fuse_ops_io.cpp — FUSE v7.31 File, Directory & DAX I/O Opcode Handlers
// =============================================================================
//
// Implements `FuseServer` open/create, read/write, flush/release/fsync,
// directory handle/snapshot enumeration, fallocate, and DAX mapping handlers.
// Handle-only handlers synchronize solely through `handle_table_` without
// holding `inode_mu_` across blocking I/O; `OPEN`, `CREATE`, `OPENDIR`,
// `READDIRPLUS`, and `SETUPMAPPING` observe the strict lock hierarchy
// `inode_mu_` -> `handle_table_.mu_` -> `dax_window_->mu_`.
// =============================================================================

#include "host/fs/fuse_server.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include "host/fs/fuse_abi_translate.hpp"
#include "host/fs/fuse_codec.hpp"

namespace prism {

void FuseServer::HandleOpen(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  fuse::FuseOpenIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (cfg_.read_only && fuse::LinuxOpenRequestsWrite(in.flags)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  // Reserve a handle slot BEFORE invoking `::openat` (which may carry `O_TRUNC`)
  // so `-EMFILE` never truncates a host file or leaks a descriptor.
  HandleSlotReservation slot;
  if (const int32_t slot_err = handle_table_.TryReserveSlot(slot); slot_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, slot_err);
    return;
  }

  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (inode->is_dir) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEisdir);
    return;
  }

  int parent_fd = -1;
  std::string name;
  if (!inodes_.ResolveNonDirAnchor(*inode, parent_fd, name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  const int host_flags = fuse::LinuxOpenFlagsToHost(in.flags, /*allow_create=*/false);
  if ((host_flags & O_TRUNC) != 0 && dax_window_ != nullptr) {
    // Clamp active DAX mappings before `openat(..., O_TRUNC)` shrinks the file.
    dax_window_->OnInodeTruncate(inode->nodeid, 0ULL);
  }

  const int fd = ::openat(parent_fd, name.c_str(), host_flags);
  if (fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  const uint64_t fh =
      handle_table_.CommitFileHandle(slot, std::make_shared<OwnedFd>(fd), inode->nodeid);

  fuse::FuseOpenOut out{};
  out.fh = fh;
  out.open_flags = 0U;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleCreate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  // Reserve a handle slot BEFORE `::openat(O_CREAT)` or `LookupOrInsertChild`
  // so handle exhaustion never leaves an orphaned host file or leaked `nlookup`.
  HandleSlotReservation slot;
  if (const int32_t slot_err = handle_table_.TryReserveSlot(slot); slot_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, slot_err);
    return;
  }

  fuse::FuseCreateIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseCreateIn);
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

  // Pre-check inode capacity when `FUSE_CREATE` would need a new inode slot
  // (target does not already exist as a live entry in `host_ino_to_nodeid_`).
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    struct stat pre_st{};
    const bool exists_and_reusable =
        ((in.flags & fuse::kLinuxOExcl) == 0U) &&
        (::fstatat(parent_dir_fd, name_str.c_str(), &pre_st, AT_SYMLINK_NOFOLLOW) == 0) &&
        inodes_.IsReusableCachedInode(pre_st);
    if (!exists_and_reusable) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
      return;
    }
  }

  const int host_flags =
      fuse::LinuxOpenFlagsToHost(in.flags | fuse::kLinuxOCreat, /*allow_create=*/true);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  const int fd = ::openat(parent_dir_fd, name_str.c_str(), host_flags, mode);
  if (fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t lookup_err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (lookup_err != 0) {
    ::close(fd);
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, lookup_err);
    return;
  }

  const uint64_t fh =
      handle_table_.CommitFileHandle(slot, std::make_shared<OwnedFd>(fd), entry.nodeid);

  struct CreateReply {
    fuse::FuseEntryOut entry{};
    fuse::FuseOpenOut open{};
  };
  static_assert(sizeof(CreateReply) == sizeof(fuse::FuseEntryOut) + sizeof(fuse::FuseOpenOut));

  CreateReply reply{};
  reply.entry = entry;
  reply.open.fh = fh;
  reply.open.open_flags = 0U;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, reply);
}

void FuseServer::HandleRead(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf, size_t max_out_bytes) {
  fuse::FuseReadIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Pin `OwnedFd` via `handle_table_` without touching `inode_mu_`, then run
  // blocking `::pread` completely unlocked so concurrent workers scale freely.
  const auto owned_fd = handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Cap payload to `kMaxReadBytes` alongside caller's `max_out_bytes` so an
  // untrusted guest passing huge `in.size` + `max_out_bytes` cannot trigger OOM.
  const size_t max_payload =
      std::min<size_t>(kMaxReadBytes, max_out_bytes - sizeof(fuse::FuseOutHeader));
  const size_t req_size = std::min<size_t>(in.size, max_payload);

  out_buf.resize(sizeof(fuse::FuseOutHeader) + req_size);
  uint8_t* const dst = out_buf.data() + sizeof(fuse::FuseOutHeader);

  size_t total = 0U;
  while (total < req_size) {
    const ssize_t n =
        ::pread(owned_fd->fd, dst + total, req_size - total, static_cast<off_t>(in.offset + total));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
    if (n == 0) {
      break;  // EOF.
    }
    total += static_cast<size_t>(n);
  }

  fuse::FuseOutHeader out{};
  out.len = static_cast<uint32_t>(sizeof(fuse::FuseOutHeader) + total);
  out.error = 0;
  out.unique = hdr.unique;
  std::memcpy(out_buf.data(), &out, sizeof(out));
  out_buf.resize(sizeof(fuse::FuseOutHeader) + total);
}

void FuseServer::HandleWrite(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseWriteIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (body.size() - sizeof(fuse::FuseWriteIn) < in.size) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto owned_fd = handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Guard `off_t` addition against signed overflow before passing `in.offset + total`
  // to POSIX `::pwrite`.
  constexpr auto kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (in.offset > kMaxOff || static_cast<uint64_t>(in.size) > kMaxOff - in.offset) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEfbig);
    return;
  }

  const uint8_t* const src = body.data() + sizeof(fuse::FuseWriteIn);
  size_t total = 0U;
  while (total < in.size) {
    const ssize_t n =
        ::pwrite(owned_fd->fd, src + total, in.size - total, static_cast<off_t>(in.offset + total));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
    if (n == 0) {
      if (total == 0U) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEio);
        return;
      }
      break;
    }
    total += static_cast<size_t>(n);
  }

  fuse::FuseWriteOut out{};
  out.size = static_cast<uint32_t>(total);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleFlush(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  fuse::FuseFlushIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!handle_table_.HasFileHandle(in.fh, hdr.nodeid)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleRelease(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  fuse::FuseReleaseIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!handle_table_.ReleaseFile(in.fh, hdr.nodeid)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleFsync(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf, bool is_dir) {
  fuse::FuseFsyncIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto owned_fd = is_dir ? handle_table_.GetDirFd(in.fh, hdr.nodeid)
                               : handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  if (!is_dir && dax_window_ != nullptr) {
    dax_window_->SyncInode(hdr.nodeid);
  }

  while (::fsync(owned_fd->fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleOpendir(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf) {
  // Step 1: Reserve a handle slot and check directory snapshot headroom before
  // touching `inode_mu_` or opening host fds.
  HandleSlotReservation slot;
  if (const int32_t slot_err =
          handle_table_.TryReserveSlot(slot, /*require_dir_snapshot_headroom=*/true);
      slot_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, slot_err);
    return;
  }

  // Step 2: Acquire `inode_mu_` ONLY long enough to validate `hdr.nodeid`,
  // capture `expected_gen` (strict lock order `inode_mu_` -> `handle_table_.mu_`),
  // open an independent open file description for scanning, and duplicate a
  // `keep_fd` retained for `fstatat` / `FUSE_FSYNCDIR`.
  uint64_t expected_gen = 0ULL;
  int scan_fd = -1;
  int keep_fd = -1;
  int32_t prep_err = 0;
  {
    std::lock_guard<std::mutex> lock(inode_mu_);
    int32_t dir_err = 0;
    const InodeEntry* const inode = inodes_.FindDir(hdr.nodeid, dir_err);
    if (inode == nullptr) {
      prep_err = dir_err;
    } else {
      expected_gen = handle_table_.ResetGen();

      // Open an independent kernel open file description (`openat(dir_fd, ".")`)
      // rather than `F_DUPFD_CLOEXEC` so concurrent `OPENDIR`s on the same
      // directory never share or race on a single kernel directory stream offset.
      scan_fd = ::openat(inode->dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
      if (scan_fd < 0) {
        prep_err = fuse::HostErrnoToLinux(errno);
      } else {
        keep_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0);
        if (keep_fd < 0) {
          prep_err = fuse::HostErrnoToLinux(errno);
          ::close(scan_fd);
          scan_fd = -1;
        }
      }
    }
  }

  if (prep_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, prep_err);
    return;
  }

  // Step 3: Completely lock-free directory snapshot scan (`fdopendir` /
  // `readdir` / `fstatat(keep_fd, ...)` / `closedir`).
  auto owned_keep_fd = std::make_shared<OwnedFd>(keep_fd);
  DIR* const dir = ::fdopendir(scan_fd);
  if (dir == nullptr) {
    const int saved_errno = errno;
    ::close(scan_fd);
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
    return;
  }

  std::vector<DirSnapEntry> entries;
  size_t snapshot_bytes = 0U;
  const size_t max_snap_bytes = limits_.max_total_dir_snapshot_bytes;

  while (true) {
    errno = 0;
    struct dirent* const de = ::readdir(dir);
    if (de == nullptr) {
      break;
    }

    const std::string_view entry_name(de->d_name);
    const size_t entry_bytes = sizeof(DirSnapEntry) + entry_name.size();
    if (snapshot_bytes >= max_snap_bytes || entry_bytes > max_snap_bytes - snapshot_bytes) {
      ::closedir(dir);
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnomem);
      return;
    }

    const bool is_dot_entry = (entry_name == "." || entry_name == "..");
    uint32_t d_type = fuse::kLinuxDtUnknown;
    uint64_t host_ino = static_cast<uint64_t>(de->d_ino);

    if (is_dot_entry) {
      // Never call `fstatat` on `.` or `..` (which would escape `root_fd_` on
      // `DT_UNKNOWN` filesystems), and confine root `.`/`..` `ino` to `kRootNodeId`.
      d_type = fuse::kLinuxDtDir;
      if (hdr.nodeid == fuse::kRootNodeId) {
        host_ino = fuse::kRootNodeId;
      }
    } else {
      d_type = fuse_codec::HostDirentTypeToLinux(de->d_type);
      if (d_type == fuse::kLinuxDtUnknown) {
        struct stat st{};
        if (::fstatat(owned_keep_fd->fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
          d_type = fuse::HostModeToLinuxDType(st.st_mode);
        }
      }
    }

    entries.push_back(DirSnapEntry{std::string(entry_name), host_ino, d_type});
    snapshot_bytes += entry_bytes;
  }
  ::closedir(dir);

  // Step 4: Commit under `handle_table_.mu_`, rejecting stale post-reset scans
  // (`-ESTALE`) and aggregate snapshot budget overflows (`-ENOMEM`).
  uint64_t fh = 0ULL;
  const int32_t commit_err =
      handle_table_.CommitDirHandle(slot, expected_gen, std::move(owned_keep_fd), hdr.nodeid,
                                    std::move(entries), snapshot_bytes, fh);
  if (commit_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, commit_err);
    return;
  }

  fuse::FuseOpenOut out{};
  out.fh = fh;
  out.open_flags = 0U;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleReaddir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf, size_t max_out_bytes, bool plus) {
  fuse::FuseReadIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Fetch immutable shared snapshot outside `inode_mu_` so plain `READDIR`
  // runs completely free of `inode_mu_` and `READDIRPLUS` never nests
  // `handle_table_.mu_` around `inode_mu_`.
  const auto entries_ptr = handle_table_.GetDirSnapshot(in.fh, hdr.nodeid);
  if (entries_ptr == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Cap directory payload to `kMaxReadBytes` alongside `in.size` and `max_out_bytes`.
  const size_t max_payload = std::min<size_t>(
      {static_cast<size_t>(in.size), max_out_bytes - sizeof(fuse::FuseOutHeader), kMaxReadBytes});
  std::vector<uint8_t> payload;
  payload.reserve(std::min<size_t>(max_payload, 4096U));

  const auto& entries = *entries_ptr;
  if (!plus) {
    for (size_t idx = static_cast<size_t>(in.offset); idx < entries.size(); ++idx) {
      const DirSnapEntry& item = entries[idx];
      if (!fuse_codec::AppendDirent(payload, max_payload, item.host_ino,
                                    static_cast<uint64_t>(idx + 1U), item.d_type, item.name)) {
        break;
      }
    }
    fuse_codec::WritePayloadReply(out_buf, hdr.unique, payload);
    return;
  }

  {
    std::lock_guard<std::mutex> lock(inode_mu_);
    for (size_t idx = static_cast<size_t>(in.offset); idx < entries.size(); ++idx) {
      const DirSnapEntry& item = entries[idx];

      // Check buffer fit BEFORE `LookupOrInsertChild` so we never leak an
      // `nlookup` reference count for a truncated entry.
      if (fuse_codec::DirentplusRecordSize(item.name.size()) > max_payload - payload.size()) {
        break;
      }

      fuse::FuseEntryOut entry_out{};
      uint64_t dirent_ino = item.host_ino;

      if (item.name == "." || item.name == "..") {
        // Per Linux FUSE `READDIRPLUS` contract, `.` and `..` carry `nodeid = 0`
        // and must NOT increment `nlookup`.
        entry_out.nodeid = 0ULL;
        dirent_ino = item.host_ino;
      } else {
        const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, item.name, entry_out);
        if (err == -fuse::kLinuxEmfile || err == -fuse::kLinuxEnomem) {
          // Standard Linux FUSE `READDIRPLUS` fallback when inode/dir_fd caps
          // saturate: emit `entry_out.nodeid = 0` so entries remain visible and
          // the kernel issues `FUSE_LOOKUP` on demand without inflating `nlookup`.
          entry_out = fuse::FuseEntryOut{};
          entry_out.nodeid = 0ULL;
          dirent_ino = item.host_ino;
        } else if (err != 0) {
          // Skip entries deleted concurrently since `OPENDIR`.
          continue;
        } else {
          dirent_ino = entry_out.nodeid;
        }
      }

      if (!fuse_codec::AppendDirentplus(payload, max_payload, entry_out, dirent_ino,
                                        static_cast<uint64_t>(idx + 1U), item.d_type, item.name)) {
        break;
      }
    }
  }

  fuse_codec::WritePayloadReply(out_buf, hdr.unique, payload);
}

void FuseServer::HandleReleasedir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                                  std::vector<uint8_t>& out_buf) {
  fuse::FuseReleaseIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!handle_table_.ReleaseDir(in.fh, hdr.nodeid)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleFallocate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                                 std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseFallocateIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  constexpr uint64_t kMaxOffT = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (in.length == 0ULL || in.offset > kMaxOffT || in.length > kMaxOffT - in.offset) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if ((in.mode & ~fuse::kFallocFlKeepSize) != 0U) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
    return;
  }

  const auto owned_fd = handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Standard `mode == 0` extends the file size if `offset + length` exceeds EOF;
  // `FALLOC_FL_KEEP_SIZE` preserves `st_size` as a no-op preallocation hint.
  if (in.mode == 0U) {
    struct stat st{};
    if (::fstat(owned_fd->fd, &st) != 0) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }

    const uint64_t cur_size = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
    const uint64_t target_end = in.offset + in.length;
    if (target_end > cur_size && ::ftruncate(owned_fd->fd, static_cast<off_t>(target_end)) != 0) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleSetupMapping(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                                    std::vector<uint8_t>& out_buf) {
  if (dax_window_ == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnosys);
    return;
  }

  fuse::FuseSetupmappingIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  constexpr uint64_t kAllowedFlags = fuse::kSetupmappingFlagWrite | fuse::kSetupmappingFlagRead;
  if ((in.flags & ~kAllowedFlags) != 0ULL) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const bool want_write = (in.flags & fuse::kSetupmappingFlagWrite) != 0ULL;
  if (want_write && cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  auto fd_has_mmap_access = [want_write](int fd) noexcept -> bool {
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) {
      return false;
    }
    const int acc = fl & O_ACCMODE;
    return want_write ? (acc == O_RDWR) : (acc == O_RDONLY || acc == O_RDWR);
  };

  // Prefer the caller's open `fh` when valid and compatible with `mmap`,
  // falling back to opening by `hdr.nodeid` when Linux `fs/fuse/dax.c` sends
  // `fh = UINT64_MAX` / `0` (page-fault path) or an `O_WRONLY` descriptor.
  std::shared_ptr<OwnedFd> target_fd;
  if (in.fh != std::numeric_limits<uint64_t>::max() && in.fh != 0ULL) {
    auto fh_fd = handle_table_.GetFileFd(in.fh, hdr.nodeid);
    if (fh_fd != nullptr && fh_fd->fd >= 0 && fd_has_mmap_access(fh_fd->fd)) {
      target_fd = std::move(fh_fd);
    }
  }

  if (target_fd == nullptr) {
    int32_t resolve_err = 0;
    {
      std::lock_guard<std::mutex> lock(inode_mu_);
      const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
      if (inode == nullptr) {
        resolve_err = -fuse::kLinuxEnoent;
      } else if (inode->is_dir) {
        resolve_err = -fuse::kLinuxEisdir;
      } else {
        int parent_fd = -1;
        std::string name;
        if (inodes_.ResolveNonDirAnchor(*inode, parent_fd, name)) {
          const int open_flags = (want_write ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_CLOEXEC;
          const int raw_fd = ::openat(parent_fd, name.c_str(), open_flags);
          if (raw_fd < 0) {
            resolve_err = fuse::HostErrnoToLinux(errno);
          } else {
            target_fd = std::make_shared<OwnedFd>(raw_fd);
          }
        } else {
          auto fallback_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
          if (fallback_fd == nullptr || fallback_fd->fd < 0) {
            resolve_err = -fuse::kLinuxEnoent;
          } else if (!fd_has_mmap_access(fallback_fd->fd)) {
            resolve_err = -fuse::kLinuxEacces;
          } else {
            target_fd = std::move(fallback_fd);
          }
        }
      }
    }

    if (resolve_err != 0) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, resolve_err);
      return;
    }
  }

  const int32_t map_err = dax_window_->SetupMapping(hdr.nodeid, std::move(target_fd), in.foffset,
                                                    in.len, in.moffset, want_write);
  fuse_codec::WriteErrorReply(out_buf, hdr.unique, map_err);
}

void FuseServer::HandleRemoveMapping(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                                     std::vector<uint8_t>& out_buf) {
  if (dax_window_ == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnosys);
    return;
  }

  fuse::FuseRemovemappingIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  constexpr uint32_t kMaxRemoveEntries = 1024U;
  const size_t avail_bytes = body.size() - sizeof(fuse::FuseRemovemappingIn);
  if (in.count > kMaxRemoveEntries ||
      static_cast<size_t>(in.count) > avail_bytes / sizeof(fuse::FuseRemovemappingOne)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t first_err = 0;
  size_t off = sizeof(fuse::FuseRemovemappingIn);
  for (uint32_t i = 0U; i < in.count; ++i) {
    fuse::FuseRemovemappingOne one{};
    if (!fuse_codec::ReadPod(body, off, one)) {
      first_err = -fuse::kLinuxEinval;
      break;
    }

    const int32_t err = dax_window_->RemoveMapping(one.moffset, one.len);
    if (err != 0 && first_err == 0) {
      first_err = err;
    }
    off += sizeof(fuse::FuseRemovemappingOne);
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, first_err);
}

}  // namespace prism
