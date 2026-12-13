#pragma once

// =============================================================================
// host/fs/dax_window.hpp — VirtIO-fs DAX Shared Memory Cache Window
// =============================================================================
//
// Models one VirtIO-fs DAX shared memory window (`VIRTIO_FS_SHMCAP_ID_CACHE = 0`)
// exposed over a VirtIO-PCI 64-bit prefetchable BAR4 and manipulated by guest
// `FUSE_SETUPMAPPING` / `FUSE_REMOVEMAPPING` requests:
//   - Active file-to-window mappings are kept sorted and pairwise disjoint by
//     `moffset` under `std::shared_mutex mu_` so concurrent vCPU reads/writes
//     run in shared mode while setup/remove/truncate/reset serialize cleanly.
//   - Bytes within the host file's EOF at setup time are backed by host
//     `mmap(MAP_SHARED)` and accessed via C++20 `std::atomic_ref` (race-free
//     under TSan without cross-layer dependencies on `src/mmu/`).
//   - Bytes beyond `mmap_end` (short files inside a 2 MiB DAX slot, appending
//     writes, or post-`ftruncate` tail ranges) transparently fall back to
//     `::pread` / `::pwrite`, structurally eliminating host `SIGBUS`.
//   - Each `mmap` allocation is wrapped in a reference-counted `MappedRegion`
//     so partial-range `FUSE_REMOVEMAPPING` splitting and `::munmap` cleanup
//     outside `mu_` are leak-free and syscall-free on splits.
//
// CONCURRENCY & LOCK HIERARCHY (verified acyclic):
//   - `FuseServer::inode_mu_` -> `FuseHandleTable::mu_` -> `DaxWindow::mu_`
//   - `DaxWindow::mu_` is strictly a leaf lock; `::mmap`, `::munmap`, `::msync`,
//     and `OwnedFd` destruction run outside `mu_`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>

#include "host/fs/fuse_handle_table.hpp"

namespace prism {

// Thread-safe VirtIO-fs DAX mapping window backed by host `mmap(MAP_SHARED)`.
class DaxWindow final {
 public:
  // Minimum DAX window size (2 MiB, matching Linux `FUSE_DAX_SZ = 1 << 21`).
  static constexpr uint64_t kMinWindowSize = 2ULL * 1024ULL * 1024ULL;

  // Constructs a DAX window of `window_size` bytes (clamped up to a power-of-two
  // multiple of `kMinWindowSize` and the host OS page size).
  explicit DaxWindow(uint64_t window_size);
  ~DaxWindow();

  DaxWindow(const DaxWindow&) = delete;
  DaxWindow& operator=(const DaxWindow&) = delete;

  uint64_t Size() const noexcept { return window_size_; }
  size_t HostPageSize() const noexcept { return host_page_size_; }

  // Log2 alignment shift reported in `FuseInitOut::map_alignment` when
  // `FUSE_MAP_ALIGNMENT` is negotiated (`14` on 16 KiB hosts, `12` on 4 KiB).
  uint16_t MapAlignmentShift() const noexcept { return map_alignment_shift_; }

  // Installs a DAX mapping of `[foffset, foffset + len)` from regular file `fd`
  // onto window slice `[moffset, moffset + len)`, evicting or trimming any
  // overlapping prior mappings (matching Linux `fs/fuse/dax.c` slot reclaim).
  // Returns `0` on success or a negative Linux errno (`-EINVAL`, `-EACCES`, ...).
  int32_t SetupMapping(uint64_t nodeid, std::shared_ptr<OwnedFd> fd, uint64_t foffset, uint64_t len,
                       uint64_t moffset, bool writable);

  // Removes or trims all mappings overlapping `[moffset, moffset + len)`.
  // Idempotent on already-unmapped ranges; returns `0` or `-EINVAL`.
  int32_t RemoveMapping(uint64_t moffset, uint64_t len);

  // Clamps `mmap_end` for every active mapping of `nodeid` BEFORE host
  // `::ftruncate` shrinks the file so concurrent readers never hit `SIGBUS`.
  void OnInodeTruncate(uint64_t nodeid, uint64_t new_file_size);

  // Flushes dirty host `mmap` pages (`::msync(..., MS_SYNC)`) for all writable
  // mappings of `nodeid` prior to `FUSE_FSYNC`.
  void SyncInode(uint64_t nodeid) const;

  // Tears down and unmaps all active mappings (called on VirtIO reset / reboot).
  void Reset();

  // Guest physical BAR4 accessors (`size` in `{1, 2, 4, 8}`).
  uint64_t Read(uint64_t offset, uint8_t size) const;
  uint64_t Peek(uint64_t offset, uint8_t size) const;
  void Write(uint64_t offset, uint8_t size, uint64_t value);

  // Zeroes a naturally aligned cache block (`cbo.zero`, 64 B) inside the DAX
  // window. Returns `true` for any in-bounds range (ignoring unmapped or
  // read-only slices cleanly) and `false` only on out-of-bounds offsets.
  bool ZeroBlock(uint64_t offset, size_t len);

  // Inspection helper for unit tests (thread-safe).
  size_t ActiveMappingCount() const noexcept;

 private:
  // Reference-counted host `mmap` allocation unmapped automatically on last drop.
  struct MappedRegion {
    uint8_t* ptr = nullptr;
    size_t len = 0U;

    MappedRegion(uint8_t* base, size_t length) noexcept : ptr(base), len(length) {}
    ~MappedRegion();

    MappedRegion(const MappedRegion&) = delete;
    MappedRegion& operator=(const MappedRegion&) = delete;
  };

  struct Mapping {
    uint64_t moffset = 0ULL;
    uint64_t len = 0ULL;
    uint64_t nodeid = 0ULL;
    uint64_t foffset = 0ULL;
    bool writable = false;
    std::shared_ptr<OwnedFd> fd;
    std::shared_ptr<MappedRegion> region;
    size_t region_offset = 0U;
    uint64_t mmap_end = 0ULL;
  };

  bool IsValidWindowRange(uint64_t moffset, uint64_t len) const noexcept;
  const Mapping* FindMappingLocked(uint64_t offset, size_t len) const noexcept;
  void CarveRangeLocked(uint64_t cut_start, uint64_t cut_len, std::vector<Mapping>& garbage);

  uint64_t window_size_ = kMinWindowSize;
  size_t host_page_size_ = 4096U;
  uint16_t map_alignment_shift_ = 12U;

  mutable std::shared_mutex mu_;
  std::vector<Mapping> mappings_;
};

}  // namespace prism
