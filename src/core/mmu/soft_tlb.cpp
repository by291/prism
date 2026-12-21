// =============================================================================
// core/mmu/soft_tlb.cpp — 4-Bank Direct-Mapped Software TLB Implementation
// =============================================================================

#include "core/mmu/soft_tlb.hpp"

#include <atomic>
#include <bit>
#include <cassert>

namespace prism {

SoftTlb::SoftTlb(uint8_t address_split_bit) noexcept : address_split_bit_(address_split_bit) {
  assert(address_split_bit_ <= 63U && "SoftTlb address_split_bit must be <= 63");
  FlushAll();
}

void SoftTlb::SetAddressSplitBit(uint8_t bit) noexcept {
  assert(bit <= 63U && "SoftTlb address_split_bit must be <= 63");
  if (bit != address_split_bit_) {
    FlushAll();
    address_split_bit_ = bit;
  }
}

void SoftTlb::FlushBank(TlbBank bank) noexcept {
  const size_t bank_idx = BankIndex(bank);
  if (!dirty_[bank_idx]) {
    return;
  }

  // Use relaxed atomic stores across the 1024 slots followed by a single
  // trailing release fence (replacing 1024 ARM64 `stlr` instructions with one
  // `dmb ish`) while staying strictly TSan-clean against concurrent remote
  // `InvalidateAllWriteTags()` shootdowns.
  for (SoftTlbEntry& entry : banks_[bank_idx]) {
    entry.read_tag = kInvalidTlbTag;
    std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_relaxed);
    entry.exec_tag = kInvalidTlbTag;
    entry.host_addend = 0;
  }
  std::atomic_thread_fence(std::memory_order_release);

  global_bits_[bank_idx].fill(0ULL);
  superpage_bits_[bank_idx].fill(0ULL);
  has_global_[bank_idx] = false;
  has_low_half_[bank_idx] = false;
  dirty_[bank_idx] = false;
}

void SoftTlb::FlushNonGlobalBank(TlbBank bank) noexcept {
  const size_t bank_idx = BankIndex(bank);
  if (!dirty_[bank_idx]) {
    return;
  }

  // Fast path: when no global mappings exist in this bank (e.g. `USER` bank or
  // guests like `xv6` whose kernel PTEs have `G == 0`), clear the whole bank.
  if (!has_global_[bank_idx]) {
    FlushBank(bank);
    return;
  }

  auto& slots = banks_[bank_idx];
  const auto& gbits = global_bits_[bank_idx];
  auto& spbits = superpage_bits_[bank_idx];

  for (size_t word = 0U; word < kBitmapWords; ++word) {
    uint64_t non_global = ~gbits[word];
    if (non_global == 0ULL) {
      continue;
    }

    spbits[word] &= gbits[word];
    const size_t base_slot = word * 64U;
    while (non_global != 0ULL) {
      const size_t bit = static_cast<size_t>(std::countr_zero(non_global));
      SoftTlbEntry& entry = slots[base_slot + bit];
      entry.read_tag = kInvalidTlbTag;
      std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_relaxed);
      entry.exec_tag = kInvalidTlbTag;
      entry.host_addend = 0;
      non_global &= (non_global - 1ULL);
    }
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void SoftTlb::FlushLowHalfBank(TlbBank bank) noexcept {
  const size_t bank_idx = BankIndex(bank);
  if (!dirty_[bank_idx] || !has_low_half_[bank_idx]) {
    return;
  }

  // `TlbBank::USER` exclusively holds EL0/U-mode low-half mappings, so flushing
  // all low-half entries in `USER` is identical to `FlushBank(USER)`.
  if (bank == TlbBank::USER) {
    FlushBank(bank);
    return;
  }

  auto& slots = banks_[bank_idx];
  auto& gbits = global_bits_[bank_idx];
  auto& spbits = superpage_bits_[bank_idx];
  bool cleared_any = false;

  for (size_t i = 0U; i < kSize; ++i) {
    SoftTlbEntry& entry = slots[i];
    std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);
    const uint64_t wtag = write_tag_atom.load(std::memory_order_relaxed);
    const uint64_t active_tag = (entry.read_tag != kInvalidTlbTag)
                                    ? entry.read_tag
                                    : ((wtag != kInvalidTlbTag) ? wtag : entry.exec_tag);

    // Clear every cached virtual page in the low half (`bit[address_split_bit_] == 0`),
    // including global early-boot idmap pages, while preserving all high-half kernel
    // entries even when mapped non-global (e.g. KPTI).
    if (active_tag != kInvalidTlbTag && ((active_tag >> address_split_bit_) & 1ULL) == 0ULL) {
      entry.read_tag = kInvalidTlbTag;
      write_tag_atom.store(kInvalidTlbTag, std::memory_order_relaxed);
      entry.exec_tag = kInvalidTlbTag;
      entry.host_addend = 0;
      const uint64_t mask = ~(uint64_t{1} << (i & 63U));
      gbits[i >> 6U] &= mask;
      spbits[i >> 6U] &= mask;
      cleared_any = true;
    }
  }

  if (cleared_any) {
    std::atomic_thread_fence(std::memory_order_release);
  }
  has_low_half_[bank_idx] = false;
}

void SoftTlb::FlushLowHalf() noexcept {
  FlushLowHalfBank(TlbBank::USER);
  FlushLowHalfBank(TlbBank::KERNEL);
  FlushLowHalfBank(TlbBank::KERNEL_USER_ACCESS);
}

void SoftTlb::FlushPaged() noexcept {
  FlushBank(TlbBank::USER);
  FlushBank(TlbBank::KERNEL);
  FlushBank(TlbBank::KERNEL_USER_ACCESS);
}

void SoftTlb::FlushNonGlobalPaged() noexcept {
  FlushNonGlobalBank(TlbBank::USER);
  FlushNonGlobalBank(TlbBank::KERNEL);
  FlushNonGlobalBank(TlbBank::KERNEL_USER_ACCESS);
}

void SoftTlb::FlushAll() noexcept {
  for (size_t b = 0U; b < kNumBanks; ++b) {
    FlushBank(static_cast<TlbBank>(b));
  }
}

void SoftTlb::FlushVaddr(uint64_t vaddr) noexcept {
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  const size_t slot_idx = IndexFor(vaddr);

  auto flush_bank_slot = [&](size_t bank_idx) noexcept {
    if (!dirty_[bank_idx]) {
      return;
    }

    SoftTlbEntry& entry = banks_[bank_idx][slot_idx];
    std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);

    if (entry.read_tag == page_vaddr ||
        write_tag_atom.load(std::memory_order_relaxed) == page_vaddr ||
        entry.exec_tag == page_vaddr) {
      entry.read_tag = kInvalidTlbTag;
      write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
      entry.exec_tag = kInvalidTlbTag;
      entry.host_addend = 0;
      const uint64_t mask = ~(uint64_t{1} << (slot_idx & 63U));
      global_bits_[bank_idx][slot_idx >> 6U] &= mask;
      superpage_bits_[bank_idx][slot_idx >> 6U] &= mask;
    }
  };

  // Flush `vaddr` across all paged banks (`USER`, `KERNEL`, `KERNEL_USER_ACCESS`).
  for (size_t b = 0U; b < kPagedBankCount; ++b) {
    flush_bank_slot(b);
  }

  // Also flush the `BARE` bank if the caller explicitly targets it while active.
  if (active_bank_ == TlbBank::BARE) {
    flush_bank_slot(BankIndex(TlbBank::BARE));
  }
}

void SoftTlb::ClearWriteTagAtomic(uint64_t vaddr) noexcept {
  const size_t slot_idx = IndexFor(vaddr);

  // Clear `write_tag` across all 4 banks so an inactive bank (e.g., `USER` or
  // `KERNEL_USER_ACCESS`) can never retain a stale writable entry for a code page.
  for (size_t b = 0U; b < kNumBanks; ++b) {
    std::atomic_ref<uint64_t>(banks_[b][slot_idx].write_tag)
        .store(kInvalidTlbTag, std::memory_order_release);
  }
}

void SoftTlb::InvalidateAllWriteTags() noexcept {
  // Touch ONLY `write_tag` atomically across all 4 banks so a remote hart can
  // shoot down stale write permissions without racing on owner-private
  // `read_tag`, `exec_tag`, `host_addend`, or `dirty_`.
  for (auto& bank : banks_) {
    for (SoftTlbEntry& entry : bank) {
      std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_release);
    }
  }
}

uint64_t SoftTlb::LoadWriteTagAtomic(uint64_t vaddr) noexcept {
  return std::atomic_ref<uint64_t>(banks_[BankIndex(active_bank_)][IndexFor(vaddr)].write_tag)
      .load(std::memory_order_relaxed);
}

void SoftTlb::InstallRead(uint64_t vaddr, uint8_t* page_host_ptr, bool is_global,
                          bool is_superpage) noexcept {
  InstallTags(vaddr, page_host_ptr, kTagRead, is_global, is_superpage);
}

void SoftTlb::InstallWrite(uint64_t vaddr, uint8_t* page_host_ptr, bool is_global,
                           bool is_superpage) noexcept {
  InstallTags(vaddr, page_host_ptr, kTagWrite, is_global, is_superpage);
}

void SoftTlb::InstallExec(uint64_t vaddr, uint8_t* page_host_ptr, bool is_global,
                          bool is_superpage) noexcept {
  InstallTags(vaddr, page_host_ptr, kTagExec, is_global, is_superpage);
}

void SoftTlb::InstallTags(uint64_t vaddr, uint8_t* page_host_ptr, uint8_t tag_mask, bool is_global,
                          bool is_superpage, uint8_t superpage_shift) noexcept {
  InstallTagsInBank(active_bank_, vaddr, page_host_ptr, tag_mask, is_global, is_superpage,
                    superpage_shift);
}

void SoftTlb::InstallTagsInBank(TlbBank bank, uint64_t vaddr, uint8_t* page_host_ptr,
                                uint8_t tag_mask, bool is_global, bool is_superpage,
                                uint8_t superpage_shift) noexcept {
  if (page_host_ptr == nullptr || tag_mask == 0U) {
    return;
  }

  const size_t bank_idx = BankIndex(bank);
  const size_t slot_idx = IndexFor(vaddr);
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  // Unsigned `uintptr_t` subtraction wraps modulo 2^64 so `vaddr + addend`
  // recovers `page_host_ptr + (vaddr & 0xFFF)` even for negative/high-half VAs.
  const uintptr_t addend =
      reinterpret_cast<uintptr_t>(page_host_ptr) - static_cast<uintptr_t>(page_vaddr);

  SoftTlbEntry& entry = banks_[bank_idx][slot_idx];
  std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);
  const uint64_t cur_write_tag = write_tag_atom.load(std::memory_order_relaxed);

  const bool same_mapping =
      (entry.host_addend == addend) &&
      (entry.read_tag == page_vaddr || cur_write_tag == page_vaddr || entry.exec_tag == page_vaddr);
  if (!same_mapping) {
    entry.read_tag = kInvalidTlbTag;
    write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
    entry.exec_tag = kInvalidTlbTag;
    entry.host_addend = addend;
  }

  if ((tag_mask & kTagRead) != 0U) {
    entry.read_tag = page_vaddr;
  }
  if ((tag_mask & kTagExec) != 0U) {
    entry.exec_tag = page_vaddr;
  }
  if ((tag_mask & kTagWrite) != 0U) {
    write_tag_atom.store(page_vaddr, std::memory_order_release);
  }

  const size_t word = slot_idx >> 6U;
  const uint64_t bit = uint64_t{1} << (slot_idx & 63U);
  if (is_global) {
    global_bits_[bank_idx][word] |= bit;
    has_global_[bank_idx] = true;
  } else {
    global_bits_[bank_idx][word] &= ~bit;
  }
  if (((page_vaddr >> address_split_bit_) & 1ULL) == 0ULL) {
    has_low_half_[bank_idx] = true;
  }

  if (is_superpage) {
    superpage_bits_[bank_idx][word] |= bit;
    superpage_shift_[bank_idx][slot_idx] = superpage_shift;
  } else {
    superpage_bits_[bank_idx][word] &= ~bit;
  }

  dirty_[bank_idx] = true;
}

}  // namespace prism
