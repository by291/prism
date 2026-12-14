#pragma once

// =============================================================================
// core/mmu/block_range_filter.hpp — Precise Superpage / Block VA Range Filter
// =============================================================================
//
// Tracks cached virtual-address block/superpage ranges (`> 4 KiB`, e.g. 2 MiB
// L2 blocks, 1 GiB L1 blocks, or 16/64 KiB granules) so single-VA TLB
// invalidations (`TLBI VAE1IS`, `sfence.vma vaddr`) on unrelated 4 KiB pages
// (such as Linux `vmalloc`/`fixmap`/`ioremap`) stay O(1) instead of degrading
// into a full SoftTLB + `LocalVaddrCache` wipe:
//   - 2 MiB blocks (`shift == 21`, Linux's primary kernel linear/text block
//     size) use a 1024-bit double-hashed bloom filter that holds hundreds of
//     blocks with zero overflow and O(1) bitwise lookup.
//   - All other block sizes (`12 < shift < 21` or `shift > 21`, such as 64 KiB
//     or 1 GiB blocks) use an exact deduplicated `{base, mask}` list with a
//     conservative `overflow_` fallback if capacity is exceeded.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/types.hpp"

namespace prism {

// Conservative membership filter for cached VA block/superpage mappings.
class BlockRangeFilter {
 public:
  static constexpr size_t kBloom2MWords = 16;
  static constexpr size_t kBloom2MBits = kBloom2MWords * 64U;
  static constexpr size_t kBloom2MMask = kBloom2MBits - 1U;
  static constexpr uint8_t kShift2M = 21U;
  static constexpr size_t kMaxOtherRanges = 16;

  // Records a cached mapping covering `[va & ~((1<<block_shift)-1), +size)`.
  // Values `<= kPageShift` (4 KiB) are ignored; values `>= 64` mark overflow.
  void Record(uint64_t va, uint8_t block_shift) noexcept {
    if (block_shift <= kPageShift || overflow_) {
      return;
    }
    if (block_shift >= 64U) {
      overflow_ = true;
      return;
    }

    if (block_shift == kShift2M) {
      const uint64_t vpn2m = va >> kShift2M;
      const size_t b1 = static_cast<size_t>(vpn2m & kBloom2MMask);
      const size_t b2 = static_cast<size_t>(((vpn2m * 0x9e3779b97f4a7c15ULL) >> 54) & kBloom2MMask);
      bloom_2m_[b1 >> 6U] |= (uint64_t{1} << (b1 & 63U));
      bloom_2m_[b2 >> 6U] |= (uint64_t{1} << (b2 & 63U));
      has_2m_ = true;
      return;
    }

    const uint64_t mask = ~((uint64_t{1} << block_shift) - 1ULL);
    const uint64_t base = va & mask;
    for (size_t i = 0U; i < other_count_; ++i) {
      if (other_ranges_[i].base == base && other_ranges_[i].mask == mask) {
        return;
      }
    }

    if (other_count_ >= kMaxOtherRanges) {
      overflow_ = true;
      return;
    }
    other_ranges_[other_count_++] = Range{base, mask};
  }

  // Conservatively marks that a superpage of unknown size was installed so
  // `MayContain()` returns `true` until `Clear()`.
  void RecordUnknownSize() noexcept { overflow_ = true; }

  // Returns `true` if `va` may overlap any recorded superpage/block range
  // (guaranteed zero false negatives; low false-positive rate for 2 MiB blocks).
  bool MayContain(uint64_t va) const noexcept {
    if (overflow_) {
      return true;
    }

    if (has_2m_) {
      const uint64_t vpn2m = va >> kShift2M;
      const size_t b1 = static_cast<size_t>(vpn2m & kBloom2MMask);
      const size_t b2 = static_cast<size_t>(((vpn2m * 0x9e3779b97f4a7c15ULL) >> 54) & kBloom2MMask);
      if (((bloom_2m_[b1 >> 6U] & (uint64_t{1} << (b1 & 63U))) != 0ULL) &&
          ((bloom_2m_[b2 >> 6U] & (uint64_t{1} << (b2 & 63U))) != 0ULL)) {
        return true;
      }
    }

    for (size_t i = 0U; i < other_count_; ++i) {
      if ((va & other_ranges_[i].mask) == other_ranges_[i].base) {
        return true;
      }
    }

    return false;
  }

  // Returns `true` iff any superpage/block range has been recorded since `Clear()`.
  bool AnyRecorded() const noexcept { return overflow_ || has_2m_ || other_count_ > 0U; }

  // Resets all tracked ranges back to empty.
  void Clear() noexcept {
    if (has_2m_) {
      bloom_2m_.fill(0ULL);
      has_2m_ = false;
    }
    other_count_ = 0U;
    overflow_ = false;
  }

 private:
  struct Range {
    uint64_t base = 0;
    uint64_t mask = 0;
  };

  std::array<uint64_t, kBloom2MWords> bloom_2m_{};
  std::array<Range, kMaxOtherRanges> other_ranges_{};
  size_t other_count_ = 0U;
  bool has_2m_ = false;
  bool overflow_ = false;
};

}  // namespace prism
