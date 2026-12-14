// =============================================================================
// jit/backend/tb_cache.cpp — Single-Hart Translation Block Cache Façade
// =============================================================================

#include "jit/backend/tb_cache.hpp"

#include "core/stats.hpp"

namespace prism {

TbCache::TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats)
    : code_cache_(code_cache), backend_(backend), stats_(stats) {}

TbCache::ChainKind TbCache::ClassifyChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept {
  return ClassifyTbChain(from_tb, to_tb);
}

CachedTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                          uint64_t phys_page1, bool is_global, bool is_superpage,
                          uint8_t superpage_shift) {
  // Support both unified 3-argument callers (where `key.phys_page1` is already
  // populated) and legacy 4-argument callers passing `phys_page1` separately.
  TbKey effective_key = key;
  if (effective_key.phys_page1 == kInvalidPhysPage && phys_page1 != kInvalidPhysPage) {
    effective_key.phys_page1 = phys_page1;
  }

  // `Insert()` intentionally leaves `stats_->tbs_compiled` untouched: callers
  // increment `tbs_compiled` directly when compiling a new TB.
  CachedTb* const stored = phys_index_.Insert(effective_key, tb);
  if (stored == nullptr) {
    return nullptr;
  }

  vaddr_cache_.BindVaddr(vaddr, *stored, is_global, is_superpage, superpage_shift);
  return stored;
}

Status TbCache::Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb) {
  bool newly_chained = false;
  const Status status = phys_index_.Chain(from_tb, slot, to_tb, /*allow_cross_page=*/true, backend_,
                                          code_cache_, &newly_chained);
  if (!status.IsOk()) {
    return status;
  }

  // Only charge chain counters when a patch was actually applied (new or
  // re-targeted edge); no-op / already-chained calls leave counters unchanged.
  if (newly_chained) {
    ++chain_count_;
    if (stats_ != nullptr) {
      ++stats_->direct_chain_hits;
    }
  }

  return Status::Ok();
}

void TbCache::FlushVaddrCache() {
  // O(1) generation bump across all 3 privilege banks + dirty `JumpCache` wipes
  // (incrementing `VaddrFlushCount()`), followed by batched unchaining of all
  // cross-page direct jumps. Valid physical `0x...FFE` straddle TBs stay cached
  // in `phys_index_` because `TbKey` already incorporates `phys_page1`.
  vaddr_cache_.FlushAll();
  phys_index_.UnchainCrossPage(backend_, code_cache_);
}

void TbCache::FlushNonGlobalVaddrCache() {
  const bool flush_user = vaddr_cache_.IsBankActive(kPrivBankUser);
  const bool flush_sup = vaddr_cache_.HasNonGlobal(kPrivBankSupervisor);
  if (!vaddr_cache_.FlushNonGlobal()) {
    return;
  }
  if (flush_user) {
    phys_index_.UnchainCrossPagePriv(kPrivBankUser, backend_, code_cache_);
  }
  if (flush_sup) {
    phys_index_.UnchainCrossPagePriv(kPrivBankSupervisor, backend_, code_cache_);
  }
}

void TbCache::FlushLowHalfNonGlobalVaddrCache() {
  const uint8_t flushed_mask = vaddr_cache_.FlushLowHalfNonGlobal();
  if ((flushed_mask & (1U << kPrivBankUser)) != 0U) {
    phys_index_.UnchainCrossPagePriv(kPrivBankUser, backend_, code_cache_);
  }
  if ((flushed_mask & (1U << kPrivBankSupervisor)) != 0U) {
    phys_index_.UnchainCrossPagePriv(kPrivBankSupervisor, backend_, code_cache_);
  }
}

void TbCache::FlushSpecVaddrCache(bool user_only, bool fp_only) {
  // Page-table mappings did not change and `ClassifyTbChain` guarantees all
  // live direct branches connect matching `TbKey::flags`, so clearing virtual
  // lookup tables alone is sufficient (zero machine-code unpatching).
  vaddr_cache_.ClearSpecVaddr(user_only, fp_only);
}

void TbCache::FlushVaddrPage(uint64_t vaddr, bool napot_active, bool asid_scoped) {
  const uint8_t flushed_mask = vaddr_cache_.FlushPageBanks(vaddr, napot_active, asid_scoped);
  if ((flushed_mask & (1U << kPrivBankUser)) != 0U) {
    phys_index_.UnchainCrossPagePriv(kPrivBankUser, backend_, code_cache_);
  }
  if ((flushed_mask & (1U << kPrivBankSupervisor)) != 0U) {
    phys_index_.UnchainCrossPagePriv(kPrivBankSupervisor, backend_, code_cache_);
  }
}

size_t TbCache::InvalidatePhysPage(uint64_t paddr) {
  const size_t invalidated_count = phys_index_.InvalidatePhysPage(paddr, backend_, code_cache_);

  if (invalidated_count > 0U) {
    // Wipe lookup tables WITHOUT resetting exec bloom / non-global / superpage
    // tracking, because cross-page direct jumps on unaffected pages stay live.
    vaddr_cache_.ClearEntries(/*reset_exec_tracking=*/false);

    ++page_invalidation_count_;
    if (stats_ != nullptr) {
      ++stats_->page_invalidations;
    }
  }

  return invalidated_count;
}

void TbCache::FlushAll() {
  // Tear down physical metadata and vaddr/`JumpCache` mappings before resetting
  // `CodeCache` so no pointer can outlive its backing machine code, WITHOUT
  // inflating `VaddrFlushCount()`.
  phys_index_.Clear();
  vaddr_cache_.ClearEntries(/*reset_exec_tracking=*/true);
  code_cache_.Reset();

  ++flush_count_;
  if (stats_ != nullptr) {
    ++stats_->code_cache_flushes;
  }
}

}  // namespace prism
