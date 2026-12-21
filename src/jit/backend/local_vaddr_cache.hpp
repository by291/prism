#pragma once

// =============================================================================
// jit/backend/local_vaddr_cache.hpp — Per-Hart Lock-Free 3-Bank Vaddr & JumpCache
// =============================================================================
//
// Provides the hart-private virtual-address lookup layer used when `--smp > 1`
// executes against a machine-wide `SharedTbStore`. Every hot-path operation
// (`LookupVaddr`, `BindVaddr`, `UpdateJumpCache`, `SetActivePriv`, `FlushAll`)
// runs 100% lock-free on the owning hart thread with zero cross-hart
// contention:
//
//   - 3 Independent Privilege Banks (`0=USER`, `1=SUPERVISOR`, `2=MACHINE`):
//     Privilege transitions (`ecall`, `sret`, `mret`, traps) switch banks in
//     O(1) by updating `active_priv_idx_` and `cpu.jump_cache_ptr` without
//     flushing any bank.
//   - Generation-Stamped Open-Addressed `vaddr_slots`:
//     `FlushAll()` invalidates all 3 virtual-address tables in O(1) via a
//     generation increment and wipes only dirty 2048-entry `JumpCache` arrays.
//   - Concurrent SMC Safety:
//     `LookupVaddr()` checks `!slot.tb->IsInvalidated()` (acquire load) so a
//     shared TB invalidated by a remote hart's SMC write is never returned as
//     a valid virtual-address hit even before `pending_smc_pages` drains.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/mmu/block_range_filter.hpp"
#include "core/types.hpp"
#include "jit/backend/tb_types.hpp"

namespace prism {

// Per-hart lock-free 3-bank virtual-address table and inline `JumpCache`.
class LocalVaddrCache {
 public:
  static constexpr size_t kNumPrivBanks = prism::kNumPrivBanks;
  static constexpr size_t kInitialVaddrSlots = 4096;
  static constexpr size_t kBloomWords = 64;
  static constexpr size_t kBloomBits = kBloomWords * 64U;
  static constexpr size_t kBloomMask = kBloomBits - 1U;
  static constexpr size_t kMaxSparseJumpClears = 128;
  static constexpr uint16_t kJumpCacheDirtyFull = 0xFFFFU;

  LocalVaddrCache() {
    for (PrivVaddrBank& bank : priv_banks_) {
      bank.vaddr_slots.resize(kInitialVaddrSlots);
      bank.vaddr_gen = 1ULL;
      bank.vaddr_count = 0U;
      bank.dirty_jump_count = kJumpCacheDirtyFull;
      bank.exec_page_bloom.fill(0ULL);
      bank.has_non_global = false;
      bank.superpage_filter.Clear();
      bank.has_low_half_exec = false;
      bank.has_high_half_exec = false;
      bank.has_fp_tb = false;
      ClearJumpCache(bank);
    }
  }

  LocalVaddrCache(const LocalVaddrCache&) = delete;
  LocalVaddrCache& operator=(const LocalVaddrCache&) = delete;

  // Selects the active privilege bank (`0..kNumPrivBanks-1`) without flushing
  // any bank.
  void SetActivePriv(uint8_t priv_bank) noexcept {
    active_priv_idx_ = (priv_bank < kNumPrivBanks) ? priv_bank : kPrivBankMachine;
  }

  uint8_t ActivePrivBank() const noexcept { return static_cast<uint8_t>(active_priv_idx_); }

  // Fast virtual-address lookup in the active privilege bank. Returns `nullptr`
  // on miss or if the referenced shared `CachedTb` has already been invalidated.
  CachedTb* LookupVaddr(uint64_t vaddr) const noexcept {
    const PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
    const size_t mask = bank.vaddr_slots.size() - 1U;
    size_t idx = VaddrHash(vaddr, mask);

    while (true) {
      const VaddrSlot& slot = bank.vaddr_slots[idx];
      if (slot.gen != bank.vaddr_gen) {
        return nullptr;
      }
      if (slot.vaddr == vaddr) {
        if (slot.tb == nullptr || slot.tb->IsInvalidated()) {
          return nullptr;
        }
        return slot.tb;
      }
      idx = (idx + 1U) & mask;
    }
  }

  // Binds `vaddr` -> `tb` in the active privilege bank's `vaddr_slots` and
  // inline `JumpCache`, recording its executable virtual page(s) in the
  // per-bank bloom filter alongside `is_global` and superpage range provenance.
  void BindVaddr(uint64_t vaddr, CachedTb& tb, bool is_global = false, bool is_superpage = false,
                 uint8_t superpage_shift = 0U) {
    if (tb.code.entry == nullptr) {
      return;
    }

    PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
    if ((bank.vaddr_count + 1U) * 2U >= bank.vaddr_slots.size()) {
      RehashVaddrSlots(bank, bank.vaddr_slots.size() * 2U);
    }

    const size_t mask = bank.vaddr_slots.size() - 1U;
    size_t idx = VaddrHash(vaddr, mask);
    while (true) {
      VaddrSlot& slot = bank.vaddr_slots[idx];
      if (slot.gen != bank.vaddr_gen) {
        slot.vaddr = vaddr;
        slot.gen = bank.vaddr_gen;
        slot.tb = &tb;
        ++bank.vaddr_count;
        break;
      }
      if (slot.vaddr == vaddr) {
        slot.tb = &tb;
        break;
      }
      idx = (idx + 1U) & mask;
    }

    WriteJumpCache(bank, vaddr, tb.code.entry);

    MarkExecPage(bank, vaddr);
    MarkVaHalf(bank, vaddr);
    if (tb.phys_page1 != kInvalidPhysPage) {
      MarkExecPage(bank, vaddr + kPageSize);
      MarkVaHalf(bank, vaddr + kPageSize);
    }
    if (!is_global) {
      bank.has_non_global = true;
    }
    if (tb.code.uses_fp) {
      bank.has_fp_tb = true;
    }
    if (is_superpage) {
      if (superpage_shift > kPageShift) {
        bank.superpage_filter.Record(vaddr, superpage_shift);
      } else {
        bank.superpage_filter.RecordUnknownSize();
      }
    }
  }

  // Refreshes the active privilege bank's inline `JumpCache` entry for `vaddr`.
  void UpdateJumpCache(uint64_t vaddr, const CachedTb& tb) noexcept {
    if (tb.code.entry == nullptr || tb.IsInvalidated()) {
      return;
    }

    PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
    WriteJumpCache(bank, vaddr, tb.code.entry);
  }

  // Queries whether `priv_bank` may hold (or have cross-page chained into)
  // any executable TB overlapping `vaddr`'s 4 KiB page. Checks the VA half
  // (`bit[55]`) first to eliminate cross-half bloom false positives (e.g.
  // user-space `sfence.vma vaddr` never spuriously flushes high-half kernel
  // `kPrivBankSupervisor`), then checks the superpage filter and 4 KiB bloom.
  bool MayContainExecPage(uint8_t priv_bank, uint64_t vaddr) const noexcept {
    const PrivVaddrBank& bank = priv_banks_[ClampBank(priv_bank)];
    const bool high_half = ((vaddr >> 55) & 1ULL) != 0ULL;
    if (high_half ? !bank.has_high_half_exec : !bank.has_low_half_exec) {
      return false;
    }
    if (bank.superpage_filter.MayContain(vaddr)) {
      return true;
    }
    const uint64_t vpn = vaddr >> kPageShift;
    const size_t b1 = static_cast<size_t>(vpn & kBloomMask);
    const size_t b2 = static_cast<size_t>(((vpn * 0x9e3779b97f4a7c15ULL) >> 52) & kBloomMask);
    return ((bank.exec_page_bloom[b1 >> 6U] & (uint64_t{1} << (b1 & 63U))) != 0ULL) &&
           ((bank.exec_page_bloom[b2 >> 6U] & (uint64_t{1} << (b2 & 63U))) != 0ULL);
  }

  // Queries whether `priv_bank` may contain any executable TB overlapping
  // `vaddr`'s aligned `1ULL << inv_page_shift` invalidation range (4 KiB pages
  // at `inv_page_shift <= kPageShift`, multi-page aligned ranges up to 512 KiB
  // for `kPageShift < inv_page_shift < 20`, or conservative VA-half-filtered
  // hit for `inv_page_shift >= 20`).
  bool MayContainExecPageRange(
      uint8_t priv_bank, uint64_t vaddr,
      uint8_t inv_page_shift = static_cast<uint8_t>(kPageShift)) const noexcept {
    if (inv_page_shift <= kPageShift) {
      return MayContainExecPage(priv_bank, vaddr);
    }
    const PrivVaddrBank& bank = priv_banks_[ClampBank(priv_bank)];
    const bool high_half = ((vaddr >> 55) & 1ULL) != 0ULL;
    if (high_half ? !bank.has_high_half_exec : !bank.has_low_half_exec) {
      return false;
    }
    if (inv_page_shift >= 20U) {
      return true;
    }
    if (bank.superpage_filter.MayContain(vaddr)) {
      return true;
    }
    const uint64_t range_bytes = uint64_t{1} << inv_page_shift;
    const uint64_t base = vaddr & ~(range_bytes - 1ULL);
    const size_t num_pages = size_t{1} << (inv_page_shift - kPageShift);
    for (size_t k = 0U; k < num_pages; ++k) {
      if (MayContainExecPage(priv_bank, base + (static_cast<uint64_t>(k) * kPageSize))) {
        return true;
      }
    }
    return false;
  }

  // Selectively flushes `kPrivBankUser` and/or `kPrivBankSupervisor` banks
  // affected by a VA-scoped TLB invalidation (`sfence.vma vaddr` / `TLBI VAE1` /
  // `INVLPG`) spanning `1ULL << inv_page_shift` bytes. When `asid_scoped` is
  // true, skips a global-only supervisor bank. Returns a bitmask of flushed
  // banks (`1 << priv_bank`).
  uint8_t FlushPageBanks(uint64_t vaddr, uint8_t inv_page_shift, bool asid_scoped) noexcept {
    uint8_t flushed_mask = 0U;
    if (IsBankActive(kPrivBankUser) &&
        MayContainExecPageRange(kPrivBankUser, vaddr, inv_page_shift)) {
      ClearBank(kPrivBankUser, /*reset_exec_tracking=*/true);
      flushed_mask |= static_cast<uint8_t>(1U << kPrivBankUser);
    }
    if (IsBankActive(kPrivBankSupervisor) && (!asid_scoped || HasNonGlobal(kPrivBankSupervisor)) &&
        MayContainExecPageRange(kPrivBankSupervisor, vaddr, inv_page_shift)) {
      ClearBank(kPrivBankSupervisor, /*reset_exec_tracking=*/true);
      flushed_mask |= static_cast<uint8_t>(1U << kPrivBankSupervisor);
    }
    if (flushed_mask != 0U) {
      ++vaddr_flush_count_;
    }
    return flushed_mask;
  }

  // Returns `true` if `priv_bank` bound any non-global (`PTE.G == 0`) TB
  // since its last full bank clear/unchain.
  bool HasNonGlobal(uint8_t priv_bank) const noexcept {
    return priv_banks_[ClampBank(priv_bank)].has_non_global;
  }

  // Returns `true` if `priv_bank` bound any low-half (`bit[55] == 0`) TB
  // since its last full bank clear/unchain.
  bool HasLowHalfExec(uint8_t priv_bank) const noexcept {
    return priv_banks_[ClampBank(priv_bank)].has_low_half_exec;
  }

  // Returns `true` if `priv_bank` currently has any bound vaddr/jump entries
  // or tracked executable pages.
  bool IsBankActive(uint8_t priv_bank) const noexcept {
    const PrivVaddrBank& bank = priv_banks_[ClampBank(priv_bank)];
    return bank.vaddr_count > 0U || bank.dirty_jump_count > 0U || bank.has_non_global ||
           bank.superpage_filter.AnyRecorded();
  }

  // Clears a single privilege bank's `vaddr_slots` and dirty `jump_cache`.
  // Only resets `exec_page_bloom`, `has_non_global`, and `superpage_filter` when
  // `reset_exec_tracking == true` (i.e. when any cross-page edges for `priv_bank`
  // have also been unchained).
  void ClearBank(uint8_t priv_bank, bool reset_exec_tracking = true) noexcept {
    PrivVaddrBank& bank = priv_banks_[ClampBank(priv_bank)];
    InvalidateVaddrSlots(bank);
    ClearJumpCache(bank);
    if (reset_exec_tracking) {
      bank.exec_page_bloom.fill(0ULL);
      bank.has_non_global = false;
      bank.superpage_filter.Clear();
      bank.has_low_half_exec = false;
      bank.has_high_half_exec = false;
      bank.has_fp_tb = false;
    }
  }

  // Flushes a single privilege bank (resetting exec tracking) and bumps
  // `vaddr_flush_count_`.
  void FlushBank(uint8_t priv_bank) noexcept {
    ClearBank(priv_bank, /*reset_exec_tracking=*/true);
    ++vaddr_flush_count_;
  }

  // Flushes non-global banks (`kPrivBankUser`, plus `kPrivBankSupervisor` iff
  // it bound any non-global TB) while keeping global supervisor and machine
  // banks warm. Returns `true` iff at least one bank was flushed.
  bool FlushNonGlobal() noexcept {
    bool flushed = false;
    if (IsBankActive(kPrivBankUser)) {
      ClearBank(kPrivBankUser, /*reset_exec_tracking=*/true);
      flushed = true;
    }
    if (HasNonGlobal(kPrivBankSupervisor)) {
      ClearBank(kPrivBankSupervisor, /*reset_exec_tracking=*/true);
      flushed = true;
    }
    if (flushed) {
      ++vaddr_flush_count_;
    }
    return flushed;
  }

  // Flushes low-half (`TTBR0_EL1`, `bit[55] == 0`) banks: always clears
  // `kPrivBankUser`, and clears `kPrivBankSupervisor` ONLY if it bound any
  // low-half TB (e.g. early-boot identity map). Keeps high-half `TTBR1_EL1`
  // kernel entries warm even under KPTI.
  // Returns a bitmask of flushed banks (`1 << priv_bank`).
  uint8_t FlushLowHalfNonGlobal() noexcept {
    uint8_t flushed_mask = 0U;
    if (IsBankActive(kPrivBankUser)) {
      ClearBank(kPrivBankUser, /*reset_exec_tracking=*/true);
      flushed_mask |= static_cast<uint8_t>(1U << kPrivBankUser);
    }
    if (HasLowHalfExec(kPrivBankSupervisor)) {
      ClearBank(kPrivBankSupervisor, /*reset_exec_tracking=*/true);
      flushed_mask |= static_cast<uint8_t>(1U << kPrivBankSupervisor);
    }
    if (flushed_mask != 0U) {
      ++vaddr_flush_count_;
    }
    return flushed_mask;
  }

  // Clears virtual lookup tables (`vaddr_slots` + `jump_cache`) for
  // specialization-flag changes (e.g., `CPACR_EL1.FPEN` `0b01 <-> 0b11` or
  // RV64 `mstatus.FS`/`fcsr.frm`) where page tables are unchanged and live
  // cross-page edges stay valid (since `ClassifyTbChain` forbids chaining
  // across differing `TbKey::flags`). When `fp_only == true`, skips banks that
  // have not bound any FP-sensitive TB (keeping FP-free kernel/OpenSBI banks
  // completely warm across `mstatus.FS` switches).
  void ClearSpecVaddr(bool user_only, bool fp_only = false) noexcept {
    auto clear_if_needed = [&](uint8_t priv_bank) noexcept {
      PrivVaddrBank& bank = priv_banks_[priv_bank];
      if (!IsBankActive(priv_bank)) {
        return;
      }
      if (fp_only && !bank.has_fp_tb) {
        return;
      }
      ClearBank(priv_bank, /*reset_exec_tracking=*/false);
      bank.has_fp_tb = false;
    };

    if (user_only) {
      clear_if_needed(kPrivBankUser);
      return;
    }
    for (uint8_t i = 0U; i < kNumPrivBanks; ++i) {
      clear_if_needed(i);
    }
  }

  // Invalidates all 3 virtual-address tables in O(1) and wipes dirty
  // `JumpCache`s WITHOUT incrementing `vaddr_flush_count_`. Pass
  // `reset_exec_tracking = false` when cross-page direct jumps remain live in
  // `CodeCache` (e.g. `TbCache::InvalidatePhysPage`), and `true` when all
  // cross-page edges are also torn down (e.g. `TbCache::FlushAll`).
  void ClearEntries(bool reset_exec_tracking = false) noexcept {
    for (size_t i = 0U; i < kNumPrivBanks; ++i) {
      PrivVaddrBank& bank = priv_banks_[i];
      InvalidateVaddrSlots(bank);
      ClearJumpCache(bank);
      if (reset_exec_tracking) {
        bank.exec_page_bloom.fill(0ULL);
        bank.has_non_global = false;
        bank.superpage_filter.Clear();
        bank.has_low_half_exec = false;
        bank.has_high_half_exec = false;
        bank.has_fp_tb = false;
      }
    }
  }

  // Invalidates all 3 virtual-address tables in O(1), wipes dirty `JumpCache`s,
  // resets exec tracking across all 3 banks, and increments `vaddr_flush_count_`.
  void FlushAll() noexcept {
    ClearEntries(/*reset_exec_tracking=*/true);
    ++vaddr_flush_count_;
  }

  JumpCacheEntry* JumpCacheData() noexcept {
    return priv_banks_[active_priv_idx_].jump_cache.data();
  }
  const JumpCacheEntry* JumpCacheData() const noexcept {
    return priv_banks_[active_priv_idx_].jump_cache.data();
  }

  JumpCacheEntry* JumpCacheData(uint8_t priv_bank) noexcept {
    return priv_banks_[ClampBank(priv_bank)].jump_cache.data();
  }
  const JumpCacheEntry* JumpCacheData(uint8_t priv_bank) const noexcept {
    return priv_banks_[ClampBank(priv_bank)].jump_cache.data();
  }

  uint64_t VaddrFlushCount() const noexcept { return vaddr_flush_count_; }

 private:
  static constexpr size_t ClampBank(uint8_t priv_bank) noexcept {
    return (priv_bank < kNumPrivBanks) ? priv_bank : kPrivBankMachine;
  }
  struct VaddrSlot {
    uint64_t vaddr = 0;
    uint64_t gen = 0;
    CachedTb* tb = nullptr;
  };

  struct PrivVaddrBank {
    std::vector<VaddrSlot> vaddr_slots;
    uint64_t vaddr_gen = 1;
    size_t vaddr_count = 0;
    alignas(16) std::array<JumpCacheEntry, kJumpCacheSize> jump_cache{};
    std::array<uint16_t, kMaxSparseJumpClears> dirty_jump_indices{};
    uint16_t dirty_jump_count = kJumpCacheDirtyFull;
    std::array<uint64_t, kBloomWords> exec_page_bloom{};
    BlockRangeFilter superpage_filter{};
    bool has_non_global = false;
    bool has_low_half_exec = false;
    bool has_high_half_exec = false;
    bool has_fp_tb = false;
  };

  static void MarkVaHalf(PrivVaddrBank& bank, uint64_t vaddr) noexcept {
    if (((vaddr >> 55) & 1ULL) == 0ULL) {
      bank.has_low_half_exec = true;
    } else {
      bank.has_high_half_exec = true;
    }
  }

  static void WriteJumpCache(PrivVaddrBank& bank, uint64_t vaddr, void* entry) noexcept {
    const size_t jc_idx = prism::JumpCacheIndex(vaddr);
    const bool was_empty = (bank.jump_cache[jc_idx].vaddr == kInvalidJumpVaddr);
    bank.jump_cache[jc_idx] = JumpCacheEntry{vaddr, entry};
    if (was_empty && bank.dirty_jump_count != kJumpCacheDirtyFull) {
      if (bank.dirty_jump_count < kMaxSparseJumpClears) {
        bank.dirty_jump_indices[bank.dirty_jump_count++] = static_cast<uint16_t>(jc_idx);
      } else {
        bank.dirty_jump_count = kJumpCacheDirtyFull;
      }
    }
  }

  static void MarkExecPage(PrivVaddrBank& bank, uint64_t vaddr) noexcept {
    const uint64_t vpn = vaddr >> kPageShift;
    const size_t b1 = static_cast<size_t>(vpn & kBloomMask);
    const size_t b2 = static_cast<size_t>(((vpn * 0x9e3779b97f4a7c15ULL) >> 52) & kBloomMask);
    bank.exec_page_bloom[b1 >> 6U] |= (uint64_t{1} << (b1 & 63U));
    bank.exec_page_bloom[b2 >> 6U] |= (uint64_t{1} << (b2 & 63U));
  }

  static size_t VaddrHash(uint64_t vaddr, size_t mask) noexcept {
    return static_cast<size_t>(((vaddr * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
  }

  static void ClearJumpCache(PrivVaddrBank& bank) noexcept {
    if (bank.dirty_jump_count == 0U) {
      return;
    }
    // Sparse clear when <= 128 distinct slots were populated (typical for
    // short-lived user processes such as `/bin/true`), avoiding a 32 KiB
    // memset on every `sfence.vma` / context switch.
    if (bank.dirty_jump_count != kJumpCacheDirtyFull) {
      for (uint16_t i = 0U; i < bank.dirty_jump_count; ++i) {
        bank.jump_cache[bank.dirty_jump_indices[i]] = JumpCacheEntry{kInvalidJumpVaddr, nullptr};
      }
    } else {
      bank.jump_cache.fill(JumpCacheEntry{kInvalidJumpVaddr, nullptr});
    }
    bank.dirty_jump_count = 0U;
  }

  static void InvalidateVaddrSlots(PrivVaddrBank& bank) noexcept {
    bank.vaddr_count = 0U;
    ++bank.vaddr_gen;
    if (bank.vaddr_gen == 0ULL) {
      for (VaddrSlot& slot : bank.vaddr_slots) {
        slot.gen = 0ULL;
      }
      bank.vaddr_gen = 1ULL;
    }
  }

  static void RehashVaddrSlots(PrivVaddrBank& bank, size_t new_capacity) {
    std::vector<VaddrSlot> next(new_capacity);
    const size_t mask = new_capacity - 1U;

    for (const VaddrSlot& old : bank.vaddr_slots) {
      if (old.gen != bank.vaddr_gen) {
        continue;
      }
      size_t idx = VaddrHash(old.vaddr, mask);
      while (next[idx].gen == bank.vaddr_gen) {
        idx = (idx + 1U) & mask;
      }
      next[idx] = old;
    }

    bank.vaddr_slots = std::move(next);
  }

  std::array<PrivVaddrBank, kNumPrivBanks> priv_banks_{};
  size_t active_priv_idx_ = 2U;  // Starts in Machine mode.
  uint64_t vaddr_flush_count_ = 0;
};

}  // namespace prism
