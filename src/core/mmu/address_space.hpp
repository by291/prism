#pragma once

// =============================================================================
// core/mmu/address_space.hpp — Physical Memory Map, DRAM Backing, and Code-Page Set
// =============================================================================
//
// Models the guest physical address space (`AddressSpace`) shared by the
// Sv39/Sv48/Sv57 MMU, ELF/firmware loaders, VirtIO DMA, and JIT
// self-modifying-code tracking:
//   - Up to `kMaxDramSegments` disjoint 4 KiB host-page-aligned DRAM segments
//     (`AlignedDramBuffer`), each covering `[base, base + size)`, zero-initialized
//     at creation and exposed via overflow-safe `DramHostPtr(paddr, len)` (with
//     a segment-0 fast path for single-segment RV64/AArch64 boards) for SoftTLB
//     fast-path host translation.
//   - Disjoint MMIO regions registered via `RegisterMmio(base, size, dev)` and
//     dispatched cleanly by `ReadPhys` / `WritePhys` without caching in SoftTLB.
//   - Per-segment, per-4-KiB-page atomic hart bitmask (`MarkCodePage`,
//     `UnmarkCodePage`, `CodePageHartMask`, `IsCodePage`, `ClearAllCodePages`)
//     providing O(1) lock-free detection of DRAM pages currently backed by
//     translated blocks (`TB`s) across up to 31 harts (`0..30`), plus dedicated
//     `SharedTbStore` methods (`MarkSharedCodePage`, `UnmarkSharedCodePage`,
//     `ClearAllSharedCodePages`) using reserved bit 31 (`kSharedCodePageBit`).
//
// ARCHITECTURAL INVARIANTS:
// 1. Every physical address check (`DramHostPtr`, MMIO bounds) uses
//    overflow-safe `offset <= size - len` arithmetic so high 64-bit physical
//    addresses near `UINT64_MAX` can never wrap past bounds.
// 2. Only `1`, `2`, `4`, and `8`-byte widths are valid for `ReadPhys` and
//    `WritePhys`; DRAM accesses route through relaxed-atomic little-endian
//    helpers (`DramLoadRelaxed` / `DramStoreRelaxed`) so concurrent `atomic_ref`
//    PTE/AMO/HTIF accesses remain race-free under C++20 / TSan.
// 3. Code-page tracking operates at 4 KiB (`kPageSize`) physical granularity:
//    bit `h` (`h < kMaxHartBits`) of `code_page_harts_[page_idx]` is 1 iff Hart
//    `h` currently holds at least one compiled TB touching that physical DRAM
//    page, and bit 31 (`kSharedCodePageBit`) tracks `SharedTbStore` residency.
//    All updates use lock-free `std::atomic<uint32_t>` operations
//    (`acq_rel`/`acquire`).
// =============================================================================

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "core/mmio_device.hpp"
#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

// Move-only RAII buffer owning host-page-aligned guest DRAM storage.
//
// For large guest DRAM allocations (`>= 2 MiB` and 2 MiB-aligned, non-ASan),
// `address_space.cpp` allocates 2 MiB-aligned `MAP_PRIVATE | MAP_ANONYMOUS`
// memory with `MADV_HUGEPAGE` on Linux so KVM/HVF can back guest RAM with 2 MiB
// transparent huge pages and avoid eager 256 MiB cold-boot `memset` faults.
// Smaller buffers and ASan builds use `::operator new(size, 16 KiB)` to
// preserve arbitrary test sizes and ASan sub-page redzones while still meeting
// Apple Silicon's 16 KiB `hv_vm_map` alignment requirement.
class AlignedDramBuffer {
 public:
  static constexpr size_t kDramPageAlign = 16384U;
  static constexpr size_t kDramHugePageAlign = 2ULL * 1024ULL * 1024ULL;
  static_assert(kDramPageAlign >= kPageSize && (kDramPageAlign % kPageSize) == 0U,
                "kDramPageAlign must be a non-zero multiple of kPageSize");
  static_assert((kDramHugePageAlign % kDramPageAlign) == 0U,
                "kDramHugePageAlign must be a multiple of kDramPageAlign");

  AlignedDramBuffer() noexcept = default;
  explicit AlignedDramBuffer(size_t size);
  ~AlignedDramBuffer() noexcept { Reset(); }

  AlignedDramBuffer(const AlignedDramBuffer&) = delete;
  AlignedDramBuffer& operator=(const AlignedDramBuffer&) = delete;

  // Move transfers ownership while zeroing `other.ptr_` and `other.size_` so a
  // moved-from `AddressSpace` reports `PrimaryDramSegment() == std::nullopt`,
  // returns `nullptr` from `DramHostPtr`, and destroys cleanly without double-free.
  AlignedDramBuffer(AlignedDramBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0U)),
        mmap_backed_(std::exchange(other.mmap_backed_, false)) {}

  AlignedDramBuffer& operator=(AlignedDramBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      size_ = std::exchange(other.size_, 0U);
      mmap_backed_ = std::exchange(other.mmap_backed_, false);
    }
    return *this;
  }

  void Reset() noexcept;
  void ZeroFill() noexcept;

  uint8_t* data() noexcept { return ptr_; }
  const uint8_t* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0U; }

 private:
  uint8_t* ptr_ = nullptr;
  size_t size_ = 0U;
  bool mmap_backed_ = false;
};

// Registered memory-mapped I/O window forwarding physical accesses to `dev`.
struct MmioRegion {
  uint64_t base = 0;
  uint64_t size = 0;
  Device* dev = nullptr;
};

// Guest physical bus owning up to `kMaxDramSegments` disjoint DRAM segments,
// MMIO device windows, and per-segment compiled code-page bitmaps.
class AddressSpace {
 public:
  static constexpr size_t kMaxDramSegments = 4;

  // Non-owning view of a single registered guest DRAM segment (used when
  // mapping every disjoint RAM slot into a hardware hypervisor VM).
  struct DramSegmentView {
    uint64_t base = 0;
    uint8_t* host_ptr = nullptr;
    size_t size = 0;
  };

  static Result<AddressSpace> Create(uint64_t dram_base, size_t dram_size);

  explicit AddressSpace(uint64_t dram_base, size_t dram_size);

  AddressSpace(const AddressSpace&) = delete;
  AddressSpace& operator=(const AddressSpace&) = delete;

  // Explicit move operations reset moved-from `segment_count_` and segment
  // metadata so moved-from buses report empty DRAM and never alias moved state.
  AddressSpace(AddressSpace&& other) noexcept;
  AddressSpace& operator=(AddressSpace&& other) noexcept;

  // Appends a disjoint guest DRAM segment covering `[base, base + size)`.
  // Rejects `size == 0`, 64-bit wraparound, exceeding `kMaxDramSegments`, or
  // overlap with any existing DRAM segment or registered MMIO window
  // (`ErrorCode::INVALID_ARGUMENT`).
  Status AddDramSegment(uint64_t base, size_t size);

  // Attaches a non-null MMIO `Device` covering `[base, base + size)`.
  // Rejects zero-size/wrapping ranges as well as regions overlapping any
  // registered DRAM segment or previously registered MMIO window
  // (`ErrorCode::INVALID_ARGUMENT`).
  Status RegisterMmio(uint64_t base, uint64_t size, Device* dev);

  // Returns a host pointer into guest DRAM if `[paddr, paddr + len)` lies
  // completely within a single DRAM segment, or `nullptr` otherwise (never
  // returns a pointer for MMIO, unmapped, or straddling physical addresses).
  uint8_t* DramHostPtr(uint64_t paddr, size_t len) const;

  // Reverse-maps a host pointer pointing inside any registered DRAM segment
  // back to its guest physical address, or returns `std::nullopt` for `nullptr`,
  // one-past-end, or pointers outside all DRAM segments.
  std::optional<Addr> HostPtrToPhys(const uint8_t* host_ptr) const noexcept;

  // Returns `true` if `[paddr, paddr + len)` is backed completely by DRAM or by
  // a single registered MMIO window.
  bool IsPhysMapped(uint64_t paddr, size_t len) const;

  // Reads `size` (`1`, `2`, `4`, or `8`) little-endian bytes from physical
  // address `paddr` into `out` (zero-extended). Returns `false` if unmapped or
  // `size` is unsupported.
  bool ReadPhys(uint64_t paddr, uint8_t size, uint64_t& out);

  // Side-effect-free physical read for debuggers: behaves identically to
  // `ReadPhys` on DRAM, and dispatches `Device::Peek` on MMIO regions so
  // inspecting UART/PLIC addresses never mutates device state.
  bool PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out);

  // Writes the low `size` (`1`, `2`, `4`, or `8`) little-endian bytes of `val`
  // to physical address `paddr`. Returns `false` if unmapped or `size` is
  // unsupported.
  bool WritePhys(uint64_t paddr, uint8_t size, uint64_t val);

  // Dispatches a cache-block zero (`cbo.zero`) to a registered MMIO device
  // covering `[paddr, paddr + len)`. Returns `true` iff the device explicitly
  // supports memory-like block zeroing (e.g., PCIe DAX BARs); register MMIO
  // and unmapped addresses return `false`.
  bool ZeroMmioBlock(uint64_t paddr, size_t len);

  // Dedicated bit in `code_page_harts_` reserved exclusively for `SharedTbStore`
  // residency (per-hart bits `0..30` stay strictly isolated from bit 31).
  // Keeping bit 31 set while any live shared TB spans a page ensures
  // `IsCodePage()` never drops to `false` when individual harts unmark their
  // own bit during `DrainPendingSmc`.
  static constexpr uint32_t kSharedCodePageBit = 31U;
  static constexpr uint32_t kMaxHartBits = kSharedCodePageBit;

  // Marks the 4 KiB physical DRAM page containing `paddr` as holding compiled
  // guest code for `hart_id` (`hart_id < kMaxHartBits`). Returns `true` iff
  // the page's bitmask transitioned from `0 -> nonzero` (indicating remote
  // harts may hold cached `SoftTlbEntry::write_tag` entries that must be shot
  // down under SMP). Rejects `hart_id >= kMaxHartBits` with `false`.
  bool MarkCodePage(uint64_t paddr, uint32_t hart_id = 0U);

  // Clears `hart_id`'s code-page marker (`hart_id < kMaxHartBits`) for the
  // single 4 KiB physical DRAM page containing `paddr` after all of that hart's
  // TBs on the page are invalidated.
  void UnmarkCodePage(uint64_t paddr, uint32_t hart_id = 0U) noexcept;

  // Dedicated `SharedTbStore` residency helpers operating exclusively on
  // `kSharedCodePageBit` (bit 31) so per-hart callers can never alias it.
  bool MarkSharedCodePage(uint64_t paddr);
  void UnmarkSharedCodePage(uint64_t paddr) noexcept;
  void ClearAllSharedCodePages();

  // Returns the atomic bitmask of harts that currently hold compiled TBs on the
  // 4 KiB physical DRAM page containing `paddr` (0 if unmapped or unmarked).
  uint32_t CodePageHartMask(uint64_t paddr) const noexcept;

  // Returns `true` if any hart or `SharedTbStore` currently marks the 4 KiB
  // physical DRAM page containing `paddr` as a compiled code page.
  bool IsCodePage(uint64_t paddr) const;

  // Clears `hart_id`'s code-page bit (`hart_id < kMaxHartBits`) across all DRAM
  // pages (typically after flushing that hart's entire JIT translation-block
  // cache).
  void ClearAllCodePages(uint32_t hart_id = 0U);

  // Zero-fills all guest DRAM bytes and clears every hart's code-page tracking
  // bit across DRAM (used during warm reboot before reloading boot images).
  void ClearDram();

  size_t DramSegmentCount() const noexcept { return segment_count_; }
  DramSegmentView DramSegmentAt(size_t index) const noexcept;
  size_t TotalDramSize() const noexcept;

  // Returns the primary (segment 0) DRAM view, or `std::nullopt` when no DRAM
  // segment is registered (e.g. zero-size or moved-from `AddressSpace`).
  std::optional<DramSegmentView> PrimaryDramSegment() const noexcept {
    if (segment_count_ == 0U) {
      return std::nullopt;
    }
    return DramSegmentAt(0U);
  }

 private:
  struct DramSegment {
    uint64_t base = 0;
    AlignedDramBuffer buffer;
    uint64_t base_page = 0;
    size_t num_pages = 0;
    std::unique_ptr<std::atomic<uint32_t>[]> code_page_harts;
  };

  static DramSegment MakeDramSegment(uint64_t base, size_t size);
  static uint8_t* SegmentHostPtr(DramSegment& seg, uint64_t paddr, size_t len) noexcept;

  bool ReadPhysCore(uint64_t paddr, uint8_t size, uint64_t& out, bool peek);
  const MmioRegion* FindMmioRegion(uint64_t paddr, size_t len) const noexcept;
  bool FindCodePageSlot(uint64_t paddr, size_t& seg_idx, size_t& page_idx) const noexcept;
  bool SetCodePageBit(uint64_t paddr, uint32_t bit_index) noexcept;
  void ClearCodePageBit(uint64_t paddr, uint32_t bit_index) noexcept;
  void ClearAllCodePageBits(uint32_t bit_index) noexcept;

  // `mutable` allows `DramHostPtr(...) const` to hand out writable guest RAM
  // pointers for SoftTLB fast paths and DMA without mutating bus topology.
  mutable std::array<DramSegment, kMaxDramSegments> segments_;
  size_t segment_count_ = 0;

  std::vector<MmioRegion> mmio_regions_;
};

}  // namespace prism
