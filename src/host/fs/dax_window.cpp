// =============================================================================
// host/fs/dax_window.cpp — VirtIO-fs DAX Shared Memory Cache Window Implementation
// =============================================================================

#include "host/fs/dax_window.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>

#include "core/types.hpp"
#include "host/fs/fuse_abi_translate.hpp"

namespace prism {
namespace {

size_t QueryHostPageSize() noexcept {
  const long raw = ::sysconf(_SC_PAGESIZE);
  if (raw <= 0L) {
    return 4096U;
  }

  const auto page = static_cast<size_t>(raw);
  return std::has_single_bit(page) ? page : 4096U;
}

uint64_t AlignUpU64(uint64_t value, uint64_t alignment) noexcept {
  const uint64_t mask = alignment - 1ULL;
  if (value > std::numeric_limits<uint64_t>::max() - mask) {
    return value;
  }
  return (value + mask) & ~mask;
}

// Race-free little-endian load from `MAP_SHARED` host memory using C++20
// `std::atomic_ref` (naturally aligned fast path with byte-wise fallback).
uint64_t AtomicLoadLe(uint8_t* ptr, uint8_t size) noexcept {
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  if (size == 1U) {
    return static_cast<uint64_t>(std::atomic_ref<uint8_t>(*ptr).load(std::memory_order_relaxed));
  }
  if (size == 2U && (addr & 1U) == 0U) {
    return static_cast<uint64_t>(std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
                                     .load(std::memory_order_relaxed));
  }
  if (size == 4U && (addr & 3U) == 0U) {
    return static_cast<uint64_t>(std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(ptr))
                                     .load(std::memory_order_relaxed));
  }
  if (size == 8U && (addr & 7U) == 0U) {
    return std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
        .load(std::memory_order_relaxed);
  }

  uint64_t out = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint8_t byte = std::atomic_ref<uint8_t>(ptr[i]).load(std::memory_order_relaxed);
    out |= static_cast<uint64_t>(byte) << (static_cast<unsigned>(i) * 8U);
  }
  return out;
}

// Race-free little-endian store into `MAP_SHARED` host memory using C++20
// `std::atomic_ref` (naturally aligned fast path with byte-wise fallback).
void AtomicStoreLe(uint8_t* ptr, uint8_t size, uint64_t value) noexcept {
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  if (size == 1U) {
    std::atomic_ref<uint8_t>(*ptr).store(static_cast<uint8_t>(value), std::memory_order_relaxed);
    return;
  }
  if (size == 2U && (addr & 1U) == 0U) {
    std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
        .store(static_cast<uint16_t>(value), std::memory_order_relaxed);
    return;
  }
  if (size == 4U && (addr & 3U) == 0U) {
    std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(ptr))
        .store(static_cast<uint32_t>(value), std::memory_order_relaxed);
    return;
  }
  if (size == 8U && (addr & 7U) == 0U) {
    std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
        .store(value, std::memory_order_relaxed);
    return;
  }

  for (uint8_t i = 0U; i < size; ++i) {
    const auto byte = static_cast<uint8_t>((value >> (static_cast<unsigned>(i) * 8U)) & 0xFFU);
    std::atomic_ref<uint8_t>(ptr[i]).store(byte, std::memory_order_relaxed);
  }
}

uint64_t PreadLeZeroPadded(int fd, uint64_t file_offset, uint8_t size) noexcept {
  std::array<uint8_t, 8> buf{};
  if (size == 0U || size > buf.size()) {
    return 0ULL;
  }

  size_t done = 0U;
  while (done < size) {
    const size_t remaining = static_cast<size_t>(size) - done;
    const ssize_t n =
        ::pread(fd, buf.data() + done, remaining, static_cast<off_t>(file_offset + done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (n == 0) {
      // Bytes beyond host EOF read cleanly as zero without triggering SIGBUS.
      break;
    }
    done += static_cast<size_t>(n);
  }

  uint64_t out = 0ULL;
  std::memcpy(&out, buf.data(), size);
  return out;
}

void PwriteAll(int fd, uint64_t file_offset, const uint8_t* src, size_t len) noexcept {
  size_t done = 0U;
  while (done < len) {
    const ssize_t n = ::pwrite(fd, src + done, len - done, static_cast<off_t>(file_offset + done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (n == 0) {
      break;
    }
    done += static_cast<size_t>(n);
  }
}

}  // namespace

DaxWindow::MappedRegion::~MappedRegion() {
  if (ptr != nullptr && len > 0U) {
    (void)::munmap(ptr, len);
  }
}

DaxWindow::DaxWindow(uint64_t window_size) : host_page_size_(QueryHostPageSize()) {
  map_alignment_shift_ = static_cast<uint16_t>(std::countr_zero(host_page_size_));

  const uint64_t min_size = std::max<uint64_t>(kMinWindowSize, host_page_size_);
  uint64_t clamped = std::max<uint64_t>(window_size, min_size);
  if (!std::has_single_bit(clamped)) {
    clamped = std::bit_ceil(clamped);
  }
  window_size_ = clamped;
}

DaxWindow::~DaxWindow() {
  Reset();
}

bool DaxWindow::IsValidWindowRange(uint64_t moffset, uint64_t len) const noexcept {
  if (len == 0ULL || moffset > window_size_ || len > window_size_ - moffset) {
    return false;
  }

  const uint64_t align_mask = static_cast<uint64_t>(host_page_size_) - 1ULL;
  return ((moffset | len) & align_mask) == 0ULL;
}

const DaxWindow::Mapping* DaxWindow::FindMappingLocked(uint64_t offset, size_t len) const noexcept {
  if (len == 0U || mappings_.empty()) {
    return nullptr;
  }

  const auto it = std::upper_bound(mappings_.begin(), mappings_.end(), offset,
                                   [](uint64_t key, const Mapping& m) { return key < m.moffset; });
  if (it == mappings_.begin()) {
    return nullptr;
  }

  const Mapping& candidate = *std::prev(it);
  const uint64_t rel = offset - candidate.moffset;
  if (rel < candidate.len && static_cast<uint64_t>(len) <= candidate.len - rel) {
    return &candidate;
  }

  return nullptr;
}

void DaxWindow::CarveRangeLocked(uint64_t cut_start, uint64_t cut_len,
                                 std::vector<Mapping>& garbage) {
  const uint64_t cut_end = cut_start + cut_len;
  std::vector<Mapping> next;
  next.reserve(mappings_.size() + 2U);

  for (Mapping& m : mappings_) {
    const uint64_t m_start = m.moffset;
    const uint64_t m_end = m.moffset + m.len;

    if (m_end <= cut_start || m_start >= cut_end) {
      next.push_back(std::move(m));
      continue;
    }

    // Preserve any un-cut left prefix `[m_start, cut_start)`.
    if (m_start < cut_start) {
      const uint64_t left_len = cut_start - m_start;
      Mapping left{};
      left.moffset = m_start;
      left.len = left_len;
      left.nodeid = m.nodeid;
      left.foffset = m.foffset;
      left.writable = m.writable;
      left.fd = m.fd;
      left.region = m.region;
      left.region_offset = m.region_offset;
      left.mmap_end = std::min(m.mmap_end, left_len);
      next.push_back(std::move(left));
    }

    // Preserve any un-cut right suffix `[cut_end, m_end)`.
    if (m_end > cut_end) {
      const uint64_t delta = cut_end - m_start;
      const uint64_t right_len = m_end - cut_end;
      Mapping right{};
      right.moffset = cut_end;
      right.len = right_len;
      right.nodeid = m.nodeid;
      right.foffset = m.foffset + delta;
      right.writable = m.writable;
      right.fd = m.fd;
      if (m.region != nullptr && delta < m.mmap_end) {
        right.region = m.region;
        right.region_offset = m.region_offset + static_cast<size_t>(delta);
        right.mmap_end = m.mmap_end - delta;
      }
      next.push_back(std::move(right));
    }

    // Defer dropping original `MappedRegion`/`OwnedFd` until after `mu_` releases.
    garbage.push_back(std::move(m));
  }

  mappings_ = std::move(next);
}

int32_t DaxWindow::SetupMapping(uint64_t nodeid, std::shared_ptr<OwnedFd> fd, uint64_t foffset,
                                uint64_t len, uint64_t moffset, bool writable) {
  if (fd == nullptr || fd->fd < 0 || !IsValidWindowRange(moffset, len)) {
    return -fuse::kLinuxEinval;
  }

  const uint64_t align_mask = static_cast<uint64_t>(host_page_size_) - 1ULL;
  constexpr uint64_t kMaxOffT = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if ((foffset & align_mask) != 0ULL || foffset > kMaxOffT || len > kMaxOffT - foffset) {
    return -fuse::kLinuxEinval;
  }

  struct stat st{};
  if (::fstat(fd->fd, &st) != 0) {
    return fuse::HostErrnoToLinux(errno);
  }
  if (!S_ISREG(st.st_mode)) {
    return -fuse::kLinuxEinval;
  }

  // Only host-`mmap` bytes up to the file's current EOF rounded up to host page
  // granularity. Any bytes beyond `avail_bytes` stay strictly on the `pread` /
  // `pwrite` tail path so guest reads/writes past EOF can never trigger SIGBUS.
  const uint64_t file_size = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
  const uint64_t avail_bytes =
      (file_size > foffset) ? std::min<uint64_t>(len, file_size - foffset) : 0ULL;

  std::shared_ptr<MappedRegion> region;
  uint64_t mmap_end = 0ULL;
  if (avail_bytes > 0ULL) {
    const uint64_t map_bytes_u64 =
        std::min<uint64_t>(len, AlignUpU64(avail_bytes, static_cast<uint64_t>(host_page_size_)));
    if (map_bytes_u64 > std::numeric_limits<size_t>::max()) {
      return -fuse::kLinuxEnomem;
    }

    const auto map_len = static_cast<size_t>(map_bytes_u64);
    const int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* const raw =
        ::mmap(nullptr, map_len, prot, MAP_SHARED, fd->fd, static_cast<off_t>(foffset));
    if (raw == MAP_FAILED) {
      return fuse::HostErrnoToLinux(errno);
    }

    region = std::make_shared<MappedRegion>(static_cast<uint8_t*>(raw), map_len);
    mmap_end = avail_bytes;
  }

  Mapping entry{};
  entry.moffset = moffset;
  entry.len = len;
  entry.nodeid = nodeid;
  entry.foffset = foffset;
  entry.writable = writable;
  entry.fd = std::move(fd);
  entry.region = std::move(region);
  entry.region_offset = 0U;
  entry.mmap_end = mmap_end;

  std::vector<Mapping> garbage;
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    CarveRangeLocked(moffset, len, garbage);

    const auto insert_pos =
        std::lower_bound(mappings_.begin(), mappings_.end(), entry.moffset,
                         [](const Mapping& m, uint64_t key) { return m.moffset < key; });
    mappings_.insert(insert_pos, std::move(entry));
  }

  // `garbage` destroys outside `mu_`, executing `::munmap` / `::close` lock-free.
  return 0;
}

int32_t DaxWindow::RemoveMapping(uint64_t moffset, uint64_t len) {
  if (!IsValidWindowRange(moffset, len)) {
    return -fuse::kLinuxEinval;
  }

  std::vector<Mapping> garbage;
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    CarveRangeLocked(moffset, len, garbage);
  }

  return 0;
}

void DaxWindow::OnInodeTruncate(uint64_t nodeid, uint64_t new_file_size) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  for (Mapping& m : mappings_) {
    if (m.nodeid != nodeid) {
      continue;
    }

    const uint64_t new_avail = (new_file_size > m.foffset) ? (new_file_size - m.foffset) : 0ULL;
    if (new_avail < m.mmap_end) {
      m.mmap_end = new_avail;
    }
  }
}

void DaxWindow::SyncInode(uint64_t nodeid) const {
  struct SyncSlice {
    std::shared_ptr<MappedRegion> region;
    size_t offset = 0U;
    size_t len = 0U;
  };

  std::vector<SyncSlice> slices;
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    for (const Mapping& m : mappings_) {
      if (m.nodeid != nodeid || !m.writable || m.region == nullptr || m.mmap_end == 0ULL) {
        continue;
      }

      const uint64_t raw_len = AlignUpU64(m.mmap_end, static_cast<uint64_t>(host_page_size_));
      const size_t avail_region =
          (m.region->len > m.region_offset) ? (m.region->len - m.region_offset) : 0U;
      const size_t sync_len = std::min<size_t>(avail_region, static_cast<size_t>(raw_len));
      if (sync_len > 0U) {
        slices.push_back(SyncSlice{
            .region = m.region,
            .offset = m.region_offset,
            .len = sync_len,
        });
      }
    }
  }

  for (const SyncSlice& slice : slices) {
    (void)::msync(slice.region->ptr + slice.offset, slice.len, MS_SYNC);
  }
}

void DaxWindow::Reset() {
  std::vector<Mapping> garbage;
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    garbage.swap(mappings_);
  }
}

uint64_t DaxWindow::Read(uint64_t offset, uint8_t size) const {
  if (!IsValidAccessSize(size) || offset >= window_size_ ||
      static_cast<uint64_t>(size) > window_size_ - offset) {
    return 0ULL;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  const Mapping* const m = FindMappingLocked(offset, size);
  if (m == nullptr) {
    return 0ULL;
  }

  const uint64_t rel = offset - m->moffset;
  if (m->region != nullptr && rel + size <= m->mmap_end) {
    return AtomicLoadLe(m->region->ptr + m->region_offset + static_cast<size_t>(rel), size);
  }

  // Fallback for bytes past initial EOF or after truncation: zero-padded pread.
  return PreadLeZeroPadded(m->fd->fd, m->foffset + rel, size);
}

uint64_t DaxWindow::Peek(uint64_t offset, uint8_t size) const {
  // Both `AtomicLoadLe` and `::pread` are strictly side-effect-free.
  return Read(offset, size);
}

void DaxWindow::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= window_size_ ||
      static_cast<uint64_t>(size) > window_size_ - offset) {
    return;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  const Mapping* const m = FindMappingLocked(offset, size);
  if (m == nullptr || !m->writable) {
    return;
  }

  const uint64_t rel = offset - m->moffset;
  if (m->region != nullptr && rel + size <= m->mmap_end) {
    AtomicStoreLe(m->region->ptr + m->region_offset + static_cast<size_t>(rel), size, value);
    return;
  }

  // Fallback for writes extending past initial EOF or truncated `mmap_end`.
  std::array<uint8_t, 8> buf{};
  std::memcpy(buf.data(), &value, size);
  PwriteAll(m->fd->fd, m->foffset + rel, buf.data(), size);
}

bool DaxWindow::ZeroBlock(uint64_t offset, size_t len) {
  if (len == 0U || offset >= window_size_ || static_cast<uint64_t>(len) > window_size_ - offset) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  const Mapping* const m = FindMappingLocked(offset, len);
  if (m == nullptr || !m->writable) {
    // Valid in-bounds BAR4 aperture; unmapped or read-only slices silently drop
    // stores without faulting, matching `Write()`.
    return true;
  }

  const uint64_t rel = offset - m->moffset;
  const uint64_t mmap_bytes =
      (m->region != nullptr && rel < m->mmap_end)
          ? std::min<uint64_t>(static_cast<uint64_t>(len), m->mmap_end - rel)
          : 0ULL;

  // Zero the in-EOF `MAP_SHARED` prefix with 8-byte atomic stores where aligned.
  if (mmap_bytes > 0ULL) {
    uint8_t* const dst = m->region->ptr + m->region_offset + static_cast<size_t>(rel);
    size_t done = 0U;
    const auto limit = static_cast<size_t>(mmap_bytes);
    while (done + 8U <= limit) {
      AtomicStoreLe(dst + done, 8U, 0ULL);
      done += 8U;
    }
    while (done < limit) {
      AtomicStoreLe(dst + done, 1U, 0ULL);
      ++done;
    }
  }

  // Zero any remaining tail bytes past `mmap_end` via `::pwrite` (SIGBUS-free).
  if (mmap_bytes < static_cast<uint64_t>(len)) {
    std::array<uint8_t, 64> zeros{};
    size_t remaining = len - static_cast<size_t>(mmap_bytes);
    uint64_t file_off = m->foffset + rel + mmap_bytes;
    while (remaining > 0U) {
      const size_t chunk = std::min(remaining, zeros.size());
      PwriteAll(m->fd->fd, file_off, zeros.data(), chunk);
      file_off += chunk;
      remaining -= chunk;
    }
  }

  return true;
}

size_t DaxWindow::ActiveMappingCount() const noexcept {
  std::shared_lock<std::shared_mutex> lock(mu_);
  return mappings_.size();
}

}  // namespace prism
