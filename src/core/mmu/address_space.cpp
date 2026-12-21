// =============================================================================
// core/mmu/address_space.cpp — Physical Memory Map, DRAM Backing, and Code-Page Set
// =============================================================================

#include "core/mmu/address_space.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>

#include "core/mmu/dram_atomic.hpp"
#include "core/types.hpp"

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#if defined(__SANITIZE_ADDRESS__)
#define PRISM_ASAN_ENABLED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define PRISM_ASAN_ENABLED 1
#else
#define PRISM_ASAN_ENABLED 0
#endif
#else
#define PRISM_ASAN_ENABLED 0
#endif

namespace prism {
namespace {

constexpr bool IsValidDramRange(uint64_t dram_base, size_t dram_size) noexcept {
  if (dram_size == 0) {
    return true;
  }
  const uint64_t span_minus_one = static_cast<uint64_t>(dram_size) - 1ULL;
  return dram_base <= std::numeric_limits<uint64_t>::max() - span_minus_one;
}

#if !PRISM_ASAN_ENABLED
// Allocates a `kDramHugePageAlign` (2 MiB) aligned anonymous mapping by
// over-allocating `size + 2 MiB`, trimming unaligned head/tail pages, and
// advertising `MADV_HUGEPAGE` on Linux before any page is faulted in.
uint8_t* TryAllocateHugeAlignedMmap(size_t size) noexcept {
  constexpr size_t kAlign = AlignedDramBuffer::kDramHugePageAlign;
  if (size < kAlign || (size % kAlign) != 0U ||
      size > std::numeric_limits<size_t>::max() - kAlign) {
    return nullptr;
  }

  const size_t total = size + kAlign;
  void* const raw =
      ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    return nullptr;
  }

  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned_addr = (raw_addr + (kAlign - 1U)) & ~static_cast<uintptr_t>(kAlign - 1U);
  const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
  const size_t suffix = total - prefix - size;

  if (prefix > 0U) {
    (void)::munmap(raw, prefix);
  }
  if (suffix > 0U) {
    (void)::munmap(reinterpret_cast<void*>(aligned_addr + size), suffix);
  }

  auto* const ptr = reinterpret_cast<uint8_t*>(aligned_addr);
#ifdef MADV_HUGEPAGE
  // Hint Linux transparent huge pages BEFORE any byte is touched so Stage-2
  // hypervisor faults (KVM) and host TLB walks map 2 MiB blocks natively.
  (void)::madvise(ptr, size, MADV_HUGEPAGE);
#endif
  return ptr;
}
#endif

}  // namespace

AlignedDramBuffer::AlignedDramBuffer(size_t size) : size_(size) {
  if (size_ == 0U) {
    return;
  }

#if !PRISM_ASAN_ENABLED
  if (uint8_t* const mapped = TryAllocateHugeAlignedMmap(size_); mapped != nullptr) {
    ptr_ = mapped;
    mmap_backed_ = true;
    return;
  }
#endif

  ptr_ = static_cast<uint8_t*>(::operator new(size_, std::align_val_t{kDramPageAlign}));
  std::memset(ptr_, 0, size_);
}

void AlignedDramBuffer::Reset() noexcept {
  if (ptr_ != nullptr) {
    if (mmap_backed_) {
      (void)::munmap(ptr_, size_);
    } else {
      ::operator delete(ptr_, std::align_val_t{kDramPageAlign});
    }
    ptr_ = nullptr;
  }
  size_ = 0U;
  mmap_backed_ = false;
}

void AlignedDramBuffer::ZeroFill() noexcept {
  if (ptr_ == nullptr || size_ == 0U) {
    return;
  }

#if defined(__linux__)
  // On Linux, `MADV_DONTNEED` on private anonymous mappings discards backing
  // pages immediately so subsequent reads/writes fault fresh zeroed THP pages
  // without touching all `size_` bytes during warm reboot.
  if (mmap_backed_ && ::madvise(ptr_, size_, MADV_DONTNEED) == 0) {
    return;
  }
#endif

  std::memset(ptr_, 0, size_);
}

AddressSpace::DramSegment AddressSpace::MakeDramSegment(uint64_t base, size_t size) {
  DramSegment seg{};
  seg.base = base;
  seg.buffer = AlignedDramBuffer(size);

  const uint64_t span_minus_one = static_cast<uint64_t>(size) - 1ULL;
  seg.base_page = base >> kPageShift;
  const uint64_t last_page = (base + span_minus_one) >> kPageShift;
  seg.num_pages = static_cast<size_t>(last_page - seg.base_page + 1ULL);
  seg.code_page_harts = std::make_unique<std::atomic<uint32_t>[]>(seg.num_pages);
  for (size_t i = 0U; i < seg.num_pages; ++i) {
    seg.code_page_harts[i].store(0U, std::memory_order_relaxed);
  }

  return seg;
}

uint8_t* AddressSpace::SegmentHostPtr(DramSegment& seg, uint64_t paddr, size_t len) noexcept {
  if (seg.buffer.empty() || paddr < seg.base) {
    return nullptr;
  }

  const uint64_t offset = paddr - seg.base;
  if (len == 0U) {
    return (offset < seg.buffer.size()) ? (seg.buffer.data() + offset) : nullptr;
  }

  if (len > seg.buffer.size() || offset > seg.buffer.size() - len) {
    return nullptr;
  }

  return seg.buffer.data() + offset;
}

Result<AddressSpace> AddressSpace::Create(uint64_t dram_base, size_t dram_size) {
  if (!IsValidDramRange(dram_base, dram_size)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "AddressSpace DRAM range wraps past 64-bit physical space");
  }
  return AddressSpace(dram_base, dram_size);
}

AddressSpace::AddressSpace(uint64_t dram_base, size_t dram_size) {
  if (!IsValidDramRange(dram_base, dram_size)) {
    assert(false && "AddressSpace DRAM range wraps past 64-bit physical space");
    std::abort();
  }
  if (dram_size > 0U) {
    segments_[0] = MakeDramSegment(dram_base, dram_size);
    segment_count_ = 1U;
  }
}

AddressSpace::AddressSpace(AddressSpace&& other) noexcept
    : segment_count_(std::exchange(other.segment_count_, 0U)),
      mmio_regions_(std::move(other.mmio_regions_)) {
  // Move each active segment field-by-field so `other` retains zero stale base
  // or page-count metadata and avoids touching moved-from objects.
  for (size_t i = 0U; i < segment_count_; ++i) {
    segments_[i].base = std::exchange(other.segments_[i].base, 0ULL);
    segments_[i].buffer = std::move(other.segments_[i].buffer);
    segments_[i].base_page = std::exchange(other.segments_[i].base_page, 0ULL);
    segments_[i].num_pages = std::exchange(other.segments_[i].num_pages, 0U);
    segments_[i].code_page_harts = std::move(other.segments_[i].code_page_harts);
  }
}

AddressSpace& AddressSpace::operator=(AddressSpace&& other) noexcept {
  if (this != &other) {
    for (size_t i = 0U; i < segment_count_; ++i) {
      segments_[i].base = 0ULL;
      segments_[i].buffer.Reset();
      segments_[i].base_page = 0ULL;
      segments_[i].num_pages = 0U;
      segments_[i].code_page_harts.reset();
    }

    segment_count_ = std::exchange(other.segment_count_, 0U);
    for (size_t i = 0U; i < segment_count_; ++i) {
      segments_[i].base = std::exchange(other.segments_[i].base, 0ULL);
      segments_[i].buffer = std::move(other.segments_[i].buffer);
      segments_[i].base_page = std::exchange(other.segments_[i].base_page, 0ULL);
      segments_[i].num_pages = std::exchange(other.segments_[i].num_pages, 0U);
      segments_[i].code_page_harts = std::move(other.segments_[i].code_page_harts);
    }

    mmio_regions_ = std::move(other.mmio_regions_);
  }

  return *this;
}

Status AddressSpace::AddDramSegment(uint64_t base, size_t size) {
  if (size == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "DRAM segment size must be non-zero");
  }
  if (!IsValidDramRange(base, size)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "AddressSpace DRAM segment wraps past 64-bit physical space");
  }
  if (segment_count_ >= kMaxDramSegments) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "AddressSpace exceeds maximum DRAM segment count");
  }

  for (size_t i = 0U; i < segment_count_; ++i) {
    const DramSegment& existing = segments_[i];
    if (RangesOverlap(base, size, existing.base, existing.buffer.size())) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "DRAM segment overlaps existing DRAM segment");
    }
  }

  for (const MmioRegion& region : mmio_regions_) {
    if (RangesOverlap(base, size, region.base, region.size)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "DRAM segment overlaps registered MMIO region");
    }
  }

  // Allocate before publishing `segment_count_` so failure leaves bus unchanged.
  segments_[segment_count_] = MakeDramSegment(base, size);
  ++segment_count_;
  return Status::Ok();
}

AddressSpace::DramSegmentView AddressSpace::DramSegmentAt(size_t index) const noexcept {
  if (index >= segment_count_) {
    return DramSegmentView{};
  }
  DramSegment& seg = segments_[index];
  return DramSegmentView{
      .base = seg.base,
      .host_ptr = seg.buffer.data(),
      .size = seg.buffer.size(),
  };
}

size_t AddressSpace::TotalDramSize() const noexcept {
  size_t total = 0U;
  for (size_t i = 0U; i < segment_count_; ++i) {
    total += segments_[i].buffer.size();
  }
  return total;
}

Status AddressSpace::RegisterMmio(uint64_t base, uint64_t size, Device* dev) {
  if (dev == nullptr || size == 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MMIO device must be non-null with non-zero size");
  }
  if (base > std::numeric_limits<uint64_t>::max() - (size - 1ULL)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MMIO region wraps past 64-bit physical space");
  }

  // Reject any MMIO window overlapping any guest DRAM segment so physical
  // dispatch stays unambiguous and SoftTLB fast paths never alias MMIO registers.
  for (size_t i = 0U; i < segment_count_; ++i) {
    const DramSegment& seg = segments_[i];
    if (!seg.buffer.empty() && RangesOverlap(base, size, seg.base, seg.buffer.size())) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT, "MMIO region overlaps guest DRAM");
    }
  }

  // Maintain `mmio_regions_` sorted by ascending `base` and pairwise disjoint
  // so `FindMmioRegion` can resolve hits via O(log M) binary search.
  const auto insert_pos =
      std::lower_bound(mmio_regions_.begin(), mmio_regions_.end(), base,
                       [](const MmioRegion& region, uint64_t key) { return region.base < key; });

  if (insert_pos != mmio_regions_.begin()) {
    const MmioRegion& prev = *std::prev(insert_pos);
    if (RangesOverlap(prev.base, prev.size, base, size)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "MMIO region overlaps existing MMIO window");
    }
  }

  if (insert_pos != mmio_regions_.end()) {
    if (RangesOverlap(base, size, insert_pos->base, insert_pos->size)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "MMIO region overlaps existing MMIO window");
    }
  }

  mmio_regions_.insert(insert_pos, MmioRegion{base, size, dev});
  return Status::Ok();
}

uint8_t* AddressSpace::DramHostPtr(uint64_t paddr, size_t len) const {
  if (segment_count_ == 0U) {
    return nullptr;
  }

  // Fast path: check segment 0 first so single-segment RV64/AArch64 boards pay
  // zero loop overhead on SoftTLB misses and DMA translations.
  if (uint8_t* ptr = SegmentHostPtr(segments_[0], paddr, len)) {
    return ptr;
  }
  if (segment_count_ <= 1U) {
    return nullptr;
  }

  for (size_t i = 1U; i < segment_count_; ++i) {
    if (uint8_t* ptr = SegmentHostPtr(segments_[i], paddr, len)) {
      return ptr;
    }
  }

  return nullptr;
}

std::optional<Addr> AddressSpace::HostPtrToPhys(const uint8_t* host_ptr) const noexcept {
  if (host_ptr == nullptr || segment_count_ == 0U) {
    return std::nullopt;
  }

  const uintptr_t ptr = reinterpret_cast<uintptr_t>(host_ptr);
  for (size_t i = 0U; i < segment_count_; ++i) {
    const DramSegment& seg = segments_[i];
    const size_t seg_size = seg.buffer.size();
    if (seg_size == 0U) {
      continue;
    }

    const uintptr_t seg_start = reinterpret_cast<uintptr_t>(seg.buffer.data());
    // Overflow-safe half-open interval check `[seg_start, seg_start + seg_size)`
    // using unsigned subtraction (`ptr - seg_start < seg_size`) so high host
    // addresses can never wrap and one-past-end pointers are rejected.
    if (ptr >= seg_start && (ptr - seg_start) < static_cast<uintptr_t>(seg_size)) {
      return seg.base + static_cast<uint64_t>(ptr - seg_start);
    }
  }

  return std::nullopt;
}

const MmioRegion* AddressSpace::FindMmioRegion(uint64_t paddr, size_t len) const noexcept {
  if (len == 0 || mmio_regions_.empty()) {
    return nullptr;
  }

  // Because `mmio_regions_` is strictly sorted and pairwise disjoint by `base`,
  // the only region that can contain `paddr` is the predecessor of the first
  // region with `base > paddr`.
  const auto it =
      std::upper_bound(mmio_regions_.begin(), mmio_regions_.end(), paddr,
                       [](uint64_t addr, const MmioRegion& region) { return addr < region.base; });
  if (it == mmio_regions_.begin()) {
    return nullptr;
  }

  const MmioRegion& candidate = *std::prev(it);
  const uint64_t offset = paddr - candidate.base;
  if (offset < candidate.size && len <= candidate.size - offset) {
    return &candidate;
  }

  return nullptr;
}

bool AddressSpace::IsPhysMapped(uint64_t paddr, size_t len) const {
  if (len == 0) {
    return false;
  }

  return DramHostPtr(paddr, len) != nullptr || FindMmioRegion(paddr, len) != nullptr;
}

bool AddressSpace::ReadPhysCore(uint64_t paddr, uint8_t size, uint64_t& out, bool peek) {
  if (!IsValidAccessSize(size)) {
    return false;
  }

  if (const uint8_t* dram_ptr = DramHostPtr(paddr, size)) {
    out = DramLoadRelaxed(dram_ptr, size);
    return true;
  }

  if (const MmioRegion* region = FindMmioRegion(paddr, size)) {
    const uint64_t offset = paddr - region->base;
    const uint64_t raw = peek ? region->dev->Peek(offset, size) : region->dev->Read(offset, size);
    out = raw & WidthMask(size);
    return true;
  }

  return false;
}

bool AddressSpace::ReadPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  return ReadPhysCore(paddr, size, out, /*peek=*/false);
}

bool AddressSpace::PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  return ReadPhysCore(paddr, size, out, /*peek=*/true);
}

bool AddressSpace::WritePhys(uint64_t paddr, uint8_t size, uint64_t val) {
  if (!IsValidAccessSize(size)) {
    return false;
  }

  if (uint8_t* dram_ptr = DramHostPtr(paddr, size)) {
    DramStoreRelaxed(dram_ptr, size, val);
    return true;
  }

  if (const MmioRegion* region = FindMmioRegion(paddr, size)) {
    const uint64_t offset = paddr - region->base;
    region->dev->Write(offset, size, val & WidthMask(size));
    return true;
  }

  return false;
}

bool AddressSpace::ZeroMmioBlock(uint64_t paddr, size_t len) {
  if (len == 0U) {
    return false;
  }

  if (const MmioRegion* region = FindMmioRegion(paddr, len)) {
    const uint64_t offset = paddr - region->base;
    return region->dev->ZeroBlock(offset, len);
  }

  return false;
}

bool AddressSpace::FindCodePageSlot(uint64_t paddr, size_t& seg_idx,
                                    size_t& page_idx) const noexcept {
  if (segment_count_ == 0U) {
    return false;
  }

  const uint64_t page = paddr >> kPageShift;
  auto match_segment = [page](const DramSegment& seg, size_t& out_page_idx) noexcept -> bool {
    if (seg.num_pages == 0U || !seg.code_page_harts || page < seg.base_page) {
      return false;
    }

    const uint64_t rel_page = page - seg.base_page;
    if (rel_page >= seg.num_pages) {
      return false;
    }

    out_page_idx = static_cast<size_t>(rel_page);
    return true;
  };

  // Fast path: check segment 0 first for single-segment RV64/AArch64 boards.
  if (match_segment(segments_[0], page_idx)) {
    seg_idx = 0U;
    return true;
  }
  if (segment_count_ <= 1U) {
    return false;
  }

  for (size_t i = 1U; i < segment_count_; ++i) {
    if (match_segment(segments_[i], page_idx)) {
      seg_idx = i;
      return true;
    }
  }

  return false;
}

bool AddressSpace::SetCodePageBit(uint64_t paddr, uint32_t bit_index) noexcept {
  size_t seg_idx = 0U;
  size_t page_idx = 0U;
  if (!FindCodePageSlot(paddr, seg_idx, page_idx)) {
    return false;
  }

  const uint32_t bit = uint32_t{1} << bit_index;
  const uint32_t prev =
      segments_[seg_idx].code_page_harts[page_idx].fetch_or(bit, std::memory_order_acq_rel);
  return prev == 0U;
}

void AddressSpace::ClearCodePageBit(uint64_t paddr, uint32_t bit_index) noexcept {
  size_t seg_idx = 0U;
  size_t page_idx = 0U;
  if (!FindCodePageSlot(paddr, seg_idx, page_idx)) {
    return;
  }

  const uint32_t bit = uint32_t{1} << bit_index;
  segments_[seg_idx].code_page_harts[page_idx].fetch_and(~bit, std::memory_order_acq_rel);
}

void AddressSpace::ClearAllCodePageBits(uint32_t bit_index) noexcept {
  const uint32_t bit = uint32_t{1} << bit_index;
  for (size_t s = 0U; s < segment_count_; ++s) {
    DramSegment& seg = segments_[s];
    if (!seg.code_page_harts) {
      continue;
    }

    for (size_t i = 0U; i < seg.num_pages; ++i) {
      // Avoid dirtying clean cache lines on unmarked DRAM pages.
      if ((seg.code_page_harts[i].load(std::memory_order_relaxed) & bit) != 0U) {
        seg.code_page_harts[i].fetch_and(~bit, std::memory_order_acq_rel);
      }
    }
  }
}

bool AddressSpace::MarkCodePage(uint64_t paddr, uint32_t hart_id) {
  if (hart_id >= kMaxHartBits) {
    return false;
  }

  return SetCodePageBit(paddr, hart_id);
}

void AddressSpace::UnmarkCodePage(uint64_t paddr, uint32_t hart_id) noexcept {
  if (hart_id >= kMaxHartBits) {
    return;
  }

  ClearCodePageBit(paddr, hart_id);
}

bool AddressSpace::MarkSharedCodePage(uint64_t paddr) {
  return SetCodePageBit(paddr, kSharedCodePageBit);
}

void AddressSpace::UnmarkSharedCodePage(uint64_t paddr) noexcept {
  ClearCodePageBit(paddr, kSharedCodePageBit);
}

void AddressSpace::ClearAllSharedCodePages() {
  ClearAllCodePageBits(kSharedCodePageBit);
}

uint32_t AddressSpace::CodePageHartMask(uint64_t paddr) const noexcept {
  size_t seg_idx = 0U;
  size_t page_idx = 0U;
  if (!FindCodePageSlot(paddr, seg_idx, page_idx)) {
    return 0U;
  }

  return segments_[seg_idx].code_page_harts[page_idx].load(std::memory_order_acquire);
}

bool AddressSpace::IsCodePage(uint64_t paddr) const {
  return CodePageHartMask(paddr) != 0U;
}

void AddressSpace::ClearAllCodePages(uint32_t hart_id) {
  if (hart_id >= kMaxHartBits) {
    return;
  }

  ClearAllCodePageBits(hart_id);
}

void AddressSpace::ClearDram() {
  for (size_t s = 0U; s < segment_count_; ++s) {
    DramSegment& seg = segments_[s];
    seg.buffer.ZeroFill();

    if (seg.code_page_harts) {
      for (size_t i = 0U; i < seg.num_pages; ++i) {
        if (seg.code_page_harts[i].load(std::memory_order_relaxed) != 0U) {
          seg.code_page_harts[i].store(0U, std::memory_order_release);
        }
      }
    }
  }
}

}  // namespace prism
