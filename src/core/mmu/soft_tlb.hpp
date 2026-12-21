#pragma once

// =============================================================================
// core/mmu/soft_tlb.hpp — Arch-Neutral 4-Bank Direct-Mapped Software TLB
// =============================================================================
//
// Defines the fixed 1024-entry direct-mapped `SoftTlb` and its 32-byte
// `SoftTlbEntry` slot layout shared between guest MMU slow paths (RV64,
// AArch64, x86_64) and emitted host JIT fast paths:
//   - Each `SoftTlbEntry` is `alignas(32)` and exactly 32 bytes so JIT fast
//     paths index `tlb_ptr + (((vaddr >> 12) & 0x3FF) << 5)` using a single
//     bitfield extract + shifted add sequence.
//   - Separate `read_tag`, `write_tag`, and `exec_tag` fields capture page
//     permissions, hardware `A`/`D` readiness, and code-page write protection
//     without extra flag branches on the JIT hot path.
//
// HOST ADDEND & INVALID TAG INVARIANTS:
// 1. Invalid tag sentinel = `kInvalidTlbTag` (`~uint64_t{0}`). Every valid page
//    tag is 4 KiB-aligned (`vaddr & ~kPageMask`, so bits [11:0] are 0 and bit 0
//    is always 0). Because `kInvalidTlbTag` has bit 0 set, `(vaddr & ~0xFFF)
//    == kInvalidTlbTag` is unconditionally false for every possible `vaddr`.
// 2. `host_addend = reinterpret_cast<uintptr_t>(page_host_ptr) - page_vaddr`
//    computed in unsigned `uintptr_t` (modulo 2^64) arithmetic. On a TLB hit,
//    `static_cast<uintptr_t>(vaddr) + host_addend` yields `page_host_ptr +
//    (vaddr & 0xFFF)` directly—even for high-half canonical kernel VAs
//    (`0xFFFF'8000'0000'0000+`)—allowing single-instruction indexed memory ops.
// 3. All valid permission tags in one `SoftTlbEntry` share `host_addend` and
//    therefore MUST belong to the exact same `page_vaddr -> page_host_ptr`
//    mapping; installing a colliding page evicts all prior tags in that slot.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/types.hpp"

namespace prism {

// Sentinel tag with low bit set; cannot match any 4 KiB-aligned virtual page tag.
inline constexpr uint64_t kInvalidTlbTag = ~uint64_t{0};

// Direct-mapped SoftTLB entry read inline by ARM64 JIT load/store/fetch fast paths.
struct alignas(32) SoftTlbEntry {
  uint64_t read_tag = kInvalidTlbTag;
  uint64_t write_tag = kInvalidTlbTag;
  uint64_t exec_tag = kInvalidTlbTag;
  uintptr_t host_addend = 0;
};

static_assert(std::is_standard_layout_v<SoftTlbEntry>,
              "SoftTlbEntry must remain standard-layout for ARM64 JIT offsetof");
static_assert(std::is_trivially_copyable_v<SoftTlbEntry>,
              "SoftTlbEntry must remain trivially copyable");
static_assert(sizeof(SoftTlbEntry) == 32,
              "SoftTlbEntry must be 32 bytes for ARM64 lsl #5 indexing");
static_assert(alignof(SoftTlbEntry) == 32, "SoftTlbEntry must be 32-byte aligned");
static_assert(offsetof(SoftTlbEntry, read_tag) == 0);
static_assert(offsetof(SoftTlbEntry, write_tag) == 8);
static_assert(offsetof(SoftTlbEntry, exec_tag) == 16);
static_assert(offsetof(SoftTlbEntry, host_addend) == 24);

// Privilege / kernel-user-access partition index for the 4-bank `SoftTlb`.
// Separating `USER`, `KERNEL`, `KERNEL_USER_ACCESS`, and `BARE` lets
// user/kernel traps, kernel user-memory access toggles (RV64 `sstatus.SUM`,
// AArch64 `PSTATE.PAN`, x86_64 `SMAP`/`RFLAGS.AC`), and bare-mode transitions
// switch `cpu.tlb_ptr` in O(1) without flushing cached page translations.
enum class TlbBank : uint8_t {
  USER = 0,                // Unprivileged user mode (RV64 U / AArch64 EL0 / x86 CPL=3).
  KERNEL = 1,              // Kernel mode without user-page data access (SUM=0 / PAN=1 / SMAP&&!AC).
  KERNEL_USER_ACCESS = 2,  // Kernel mode with user-page data access (SUM=1 / PAN=0 / !SMAP||AC).
  BARE = 3,                // Bare physical identity mapping (MMU off / RV64 M-mode).
};

// Fixed 4-bank x 1024-entry direct-mapped software TLB caching 4 KiB guest RAM pages.
class SoftTlb {
 public:
  static constexpr size_t kSize = 1024;
  static constexpr size_t kIndexMask = kSize - 1U;
  static constexpr size_t kNumBanks = 4;
  static constexpr size_t kPagedBankCount = 3;
  static constexpr size_t kBitmapWords = kSize / 64U;

  // Permission-tag bitmask accepted by `InstallTags`.
  static constexpr uint8_t kTagRead = 1U << 0;
  static constexpr uint8_t kTagWrite = 1U << 1;
  static constexpr uint8_t kTagExec = 1U << 2;

  explicit SoftTlb(uint8_t address_split_bit = 63U) noexcept;

  // Configures the virtual-address bit distinguishing low-half (`bit == 0`) from
  // high-half (`bit == 1`) translations for `FlushLowHalf*` (default `63U` for
  // canonical high/low split; `55U` for AArch64 `TTBR0`/`TTBR1` with TBI).
  // Flushes all banks if the bit changes so `has_low_half_` never goes stale.
  void SetAddressSplitBit(uint8_t bit) noexcept;
  uint8_t AddressSplitBit() const noexcept { return address_split_bit_; }

  // Selects the active bank exposed by `Data()` and single-bank helpers.
  void SetActiveBank(TlbBank bank) noexcept { active_bank_ = bank; }
  TlbBank ActiveBank() const noexcept { return active_bank_; }

  // Invalidates every entry in a single bank (no-op if that bank is already clean).
  void FlushBank(TlbBank bank) noexcept;

  // Invalidates only non-global entries in `bank`, preserving global kernel
  // mappings across address-space switches.
  void FlushNonGlobalBank(TlbBank bank) noexcept;

  // Invalidates all three paged banks (`USER`, `KERNEL`, `KERNEL_USER_ACCESS`)
  // while keeping the `BARE` bank warm across translation switches/flushes.
  void FlushPaged() noexcept;

  // Invalidates only non-global entries across all three paged banks.
  void FlushNonGlobalPaged() noexcept;

  // Invalidates all entries belonging to the low virtual address half
  // (`((vaddr >> address_split_bit_) & 1) == 0`) across a single bank or all
  // three paged banks. Preserves all high-half kernel entries even when mapped
  // non-global (e.g. KPTI), and returns in O(1) for banks that have not
  // installed any low-half entry.
  void FlushLowHalfBank(TlbBank bank) noexcept;
  void FlushLowHalf() noexcept;

  // Invalidates every entry across all 4 banks.
  void FlushAll() noexcept;

  // Invalidates any cached entry matching the 4 KiB virtual page containing
  // `vaddr` across the paged banks (and the `BARE` bank if currently active).
  void FlushVaddr(uint64_t vaddr) noexcept;

  // Unconditionally stores `kInvalidTlbTag` into the `write_tag` slot indexed
  // by `vaddr` across all 4 banks using `std::atomic_ref<uint64_t>` (`release`),
  // preserving `read_tag`, `exec_tag`, and `host_addend`.
  void ClearWriteTagAtomic(uint64_t vaddr) noexcept;

  // Clears `write_tag` across all 4 banks x 1024 entries atomically via
  // `std::atomic_ref` (safe to call from another hart during wait-free SMP
  // Dekker SMC shootdown without touching owner-private tags or `dirty_`).
  void InvalidateAllWriteTags() noexcept;

  // Atomically loads `write_tag` from the active bank for the slot indexed by `vaddr`.
  uint64_t LoadWriteTagAtomic(uint64_t vaddr) noexcept;

  // Installs one or more permission tags (`kTagRead | kTagWrite | kTagExec`)
  // into `bank` (or the active bank) for the 4 KiB virtual page containing
  // `vaddr`, recording its global bit and optional superpage shift (`0` =
  // unknown/conservative superpage when `is_superpage == true`; e.g. `21`/`30`
  // for 2 MiB / 1 GiB blocks).
  void InstallTagsInBank(TlbBank bank, uint64_t vaddr, uint8_t* page_host_ptr, uint8_t tag_mask,
                         bool is_global = false, bool is_superpage = false,
                         uint8_t superpage_shift = 0U) noexcept;
  void InstallTags(uint64_t vaddr, uint8_t* page_host_ptr, uint8_t tag_mask, bool is_global = false,
                   bool is_superpage = false, uint8_t superpage_shift = 0U) noexcept;

  // Convenience single-tag installers forwarding to `InstallTags`.
  void InstallRead(uint64_t vaddr, uint8_t* page_host_ptr, bool is_global = false,
                   bool is_superpage = false) noexcept;
  void InstallWrite(uint64_t vaddr, uint8_t* page_host_ptr, bool is_global = false,
                    bool is_superpage = false) noexcept;
  void InstallExec(uint64_t vaddr, uint8_t* page_host_ptr, bool is_global = false,
                   bool is_superpage = false) noexcept;

  // Queries whether the cached slot for `vaddr` in `bank` (or the active bank)
  // belongs to a `PTE.G == 1` global mapping or a superpage (`level > 0`).
  bool IsSlotGlobal(TlbBank bank, uint64_t vaddr) const noexcept {
    const size_t idx = IndexFor(vaddr);
    return (global_bits_[BankIndex(bank)][idx >> 6U] & (uint64_t{1} << (idx & 63U))) != 0ULL;
  }
  bool IsSlotSuperpage(TlbBank bank, uint64_t vaddr) const noexcept {
    const size_t idx = IndexFor(vaddr);
    return (superpage_bits_[BankIndex(bank)][idx >> 6U] & (uint64_t{1} << (idx & 63U))) != 0ULL;
  }
  // Returns the recorded block/superpage shift (`> 12`) for a cached superpage
  // slot, or `0` if the slot is not a superpage or its exact shift is unknown.
  uint8_t SlotSuperpageShift(TlbBank bank, uint64_t vaddr) const noexcept {
    if (!IsSlotSuperpage(bank, vaddr)) {
      return 0U;
    }
    return superpage_shift_[BankIndex(bank)][IndexFor(vaddr)];
  }
  bool IsSlotGlobal(uint64_t vaddr) const noexcept { return IsSlotGlobal(active_bank_, vaddr); }
  bool IsSlotSuperpage(uint64_t vaddr) const noexcept {
    return IsSlotSuperpage(active_bank_, vaddr);
  }

  SoftTlbEntry* Data() noexcept { return banks_[BankIndex(active_bank_)].data(); }
  const SoftTlbEntry* Data() const noexcept { return banks_[BankIndex(active_bank_)].data(); }

  SoftTlbEntry* Data(TlbBank bank) noexcept { return banks_[BankIndex(bank)].data(); }
  const SoftTlbEntry* Data(TlbBank bank) const noexcept { return banks_[BankIndex(bank)].data(); }

  SoftTlbEntry& EntryFor(uint64_t vaddr) noexcept {
    return banks_[BankIndex(active_bank_)][IndexFor(vaddr)];
  }
  const SoftTlbEntry& EntryFor(uint64_t vaddr) const noexcept {
    return banks_[BankIndex(active_bank_)][IndexFor(vaddr)];
  }

  SoftTlbEntry& EntryFor(TlbBank bank, uint64_t vaddr) noexcept {
    return banks_[BankIndex(bank)][IndexFor(vaddr)];
  }
  const SoftTlbEntry& EntryFor(TlbBank bank, uint64_t vaddr) const noexcept {
    return banks_[BankIndex(bank)][IndexFor(vaddr)];
  }

  static constexpr size_t IndexFor(uint64_t vaddr) noexcept {
    return static_cast<size_t>((vaddr >> kPageShift) & kIndexMask);
  }

  static constexpr size_t BankIndex(TlbBank bank) noexcept { return static_cast<size_t>(bank); }

 private:
  alignas(32) std::array<std::array<SoftTlbEntry, kSize>, kNumBanks> banks_{};
  std::array<std::array<uint64_t, kBitmapWords>, kNumBanks> global_bits_{};
  std::array<std::array<uint64_t, kBitmapWords>, kNumBanks> superpage_bits_{};
  // Exact block shift (`21`, `30`, etc.) valid only where `superpage_bits_` is 1.
  std::array<std::array<uint8_t, kSize>, kNumBanks> superpage_shift_{};
  std::array<bool, kNumBanks> has_global_{false, false, false, false};
  std::array<bool, kNumBanks> has_low_half_{false, false, false, false};
  std::array<bool, kNumBanks> dirty_{true, true, true, true};
  uint8_t address_split_bit_ = 63U;
  TlbBank active_bank_ = TlbBank::BARE;
};

}  // namespace prism
