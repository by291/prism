// =============================================================================
// core/arch/aarch64/a64_debug_unit.cpp — Architectural AArch64 Hardware Debug Unit
// =============================================================================

#include "core/arch/aarch64/a64_debug_unit.hpp"

#include <algorithm>

#include "core/cpu/watchpoint.hpp"

namespace prism {
namespace {

// ARMv8-A Table D13-25 (`DBGBCR.PMC` / `DBGWCR.PAC` bits `[2:1]`):
//   - bit 0 (`0b01`): EL1 enabled
//   - bit 1 (`0b10`): EL0 enabled
//   - `0b11`: both EL0 and EL1 enabled
constexpr bool PrivFieldMatchesEl(uint8_t priv_field, uint8_t el) noexcept {
  if (el == 0U) {
    return (priv_field & 2U) != 0U;
  }
  if (el == 1U) {
    return (priv_field & 1U) != 0U;
  }
  return false;
}

}  // namespace

void A64DebugUnit::Reset() noexcept {
  bp_slots_.fill(BpSlot{});
  wp_slots_.fill(WpSlot{});
  exec_mask_ = 0U;
  data_mask_ = 0U;
  ss_ = false;
  kde_ = false;
  mde_ = false;
  oslk_ = false;
  dlk_ = false;
}

void A64DebugUnit::Rebuild(uint64_t mdscr_el1, uint64_t oslsr_el1, uint64_t osdlr_el1,
                           const std::array<uint64_t, kNumBpSlots>& dbgbvr,
                           const std::array<uint64_t, kNumBpSlots>& dbgbcr,
                           const std::array<uint64_t, kNumWpSlots>& dbgwvr,
                           const std::array<uint64_t, kNumWpSlots>& dbgwcr) noexcept {
  ss_ = (mdscr_el1 & kA64MdscrSs) != 0ULL;
  kde_ = (mdscr_el1 & kA64MdscrKde) != 0ULL;
  mde_ = (mdscr_el1 & kA64MdscrMde) != 0ULL;
  oslk_ = (oslsr_el1 & kA64OslsrOslk) != 0ULL;
  dlk_ = (osdlr_el1 & kA64OsdlrDlk) != 0ULL;

  // Decode the 4 hardware instruction breakpoint slots (`DBGBVR/BCR 0..3_EL1`).
  uint8_t next_exec = 0U;
  for (size_t i = 0U; i < kNumBpSlots; ++i) {
    const uint64_t bcr = dbgbcr[i];
    const bool e = (bcr & 1ULL) != 0ULL;
    const uint8_t pmc = static_cast<uint8_t>((bcr >> 1) & 3ULL);
    const uint8_t bas = static_cast<uint8_t>((bcr >> 5) & 0xFULL);
    const uint8_t bt = static_cast<uint8_t>((bcr >> 20) & 0xFULL);

    // Enabled iff `E == 1`, `BT == 0b0000` (unlinked VA match), `BAS != 0`, and
    // `PMC != 0b00` (at least one of EL0/EL1 selected).
    const bool enabled = e && (bt == 0U) && (bas != 0U) && (pmc != 0U);
    bp_slots_[i] = BpSlot{
        .raw_bvr = dbgbvr[i],
        .pmc = pmc,
        .bas = bas,
        .bt = bt,
        .enabled = enabled,
    };
    if (enabled) {
      next_exec = static_cast<uint8_t>(next_exec | static_cast<uint8_t>(1U << i));
    }
  }

  // Decode the 4 hardware data watchpoint slots (`DBGWVR/WCR 0..3_EL1`).
  uint8_t next_data = 0U;
  for (size_t i = 0U; i < kNumWpSlots; ++i) {
    const uint64_t wcr = dbgwcr[i];
    const bool e = (wcr & 1ULL) != 0ULL;
    const uint8_t pac = static_cast<uint8_t>((wcr >> 1) & 3ULL);
    const uint8_t lsc = static_cast<uint8_t>((wcr >> 3) & 3ULL);
    const uint8_t bas = static_cast<uint8_t>((wcr >> 5) & 0xFFULL);
    const bool wt_linked = ((wcr >> 20) & 1ULL) != 0ULL;
    const uint8_t mask = static_cast<uint8_t>((wcr >> 24) & 0x1FULL);

    // ARMv8-A §D13.3.19: Linked watchpoints (`WT == 1`) are unsupported,
    // `MASK == 1` and `MASK == 2` are reserved (explicitly disabled), and when
    // `MASK == 0`, `BAS == 0` disables matching.
    const bool mask_reserved = (mask == 1U) || (mask == 2U);
    const bool bas_empty = (mask == 0U) && (bas == 0U);
    const bool enabled =
        e && !wt_linked && (pac != 0U) && (lsc != 0U) && !mask_reserved && !bas_empty;

    wp_slots_[i] = WpSlot{
        .raw_wvr = dbgwvr[i],
        .pac = pac,
        .lsc = lsc,
        .bas = bas,
        .mask = mask,
        .enabled = enabled,
    };
    if (enabled) {
      next_data = static_cast<uint8_t>(next_data | static_cast<uint8_t>(1U << i));
    }
  }

  exec_mask_ = next_exec;
  data_mask_ = next_data;
}

bool A64DebugUnit::NeedsSingleStepOnPageSlow(Addr pc, uint64_t pstate,
                                             uint64_t tcr_el1) const noexcept {
  const uint8_t el = a64::CurrentEl(pstate);
  if (el > 1U || (el == 1U && !kde_)) {
    return false;
  }

  // Software Step active for this EL: every instruction must execute
  // individually so `Active-not-pending` -> `Active-pending` transitions and
  // `SOFT_STEP_*` delivery stay exact.
  if (ss_) {
    return true;
  }

  if (!mde_ || exec_mask_ == 0U) {
    return false;
  }

  const Addr page_base = a64::CanonicalizeA64Pc(pc, tcr_el1) & ~kPageMask;
  for (size_t i = 0U; i < kNumBpSlots; ++i) {
    if ((exec_mask_ & static_cast<uint8_t>(1U << i)) == 0U) {
      continue;
    }
    const BpSlot& slot = bp_slots_[i];
    if (!PrivFieldMatchesEl(slot.pmc, el)) {
      continue;
    }
    const Addr bvr_page = a64::CanonicalizeA64Pc(slot.raw_bvr, tcr_el1) & ~kPageMask;
    if (bvr_page == page_base) {
      return true;
    }
  }
  return false;
}

bool A64DebugUnit::HasDataWatchOnPageSlow(Addr vaddr, uint8_t el, uint64_t tcr_el1) const noexcept {
  if (el > 1U || (el == 1U && !kde_)) {
    return false;
  }

  const Addr canon_va = a64::CanonicalizeDataVa(vaddr, tcr_el1);
  const Addr page_start = canon_va & ~kPageMask;
  const Addr page_end = page_start | kPageMask;

  for (size_t i = 0U; i < kNumWpSlots; ++i) {
    if ((data_mask_ & static_cast<uint8_t>(1U << i)) == 0U) {
      continue;
    }
    const WpSlot& slot = wp_slots_[i];
    if (!PrivFieldMatchesEl(slot.pac, el)) {
      continue;
    }

    const Addr canon_wvr = a64::CanonicalizeDataVa(slot.raw_wvr, tcr_el1);
    Addr slot_start = 0ULL;
    Addr slot_end = 0ULL;
    if (slot.mask >= 3U) {
      // Naturally aligned `2^MASK` byte window (`MASK` in `[3..31]`, up to
      // 2 GiB): `slot_start + (range_size - 1)` never overflows 64-bit unsigned.
      const uint64_t range_size = uint64_t{1} << slot.mask;
      slot_start = canon_wvr & ~(range_size - 1ULL);
      slot_end = slot_start + (range_size - 1ULL);
    } else {
      // `MASK == 0`: 8-byte naturally aligned doubleword filtered by `BAS`.
      slot_start = canon_wvr & ~7ULL;
      slot_end = slot_start + 7ULL;
    }

    if (slot_start <= page_end && page_start <= slot_end) {
      return true;
    }
  }
  return false;
}

bool A64DebugUnit::MatchExec(Addr pc, uint8_t el, uint64_t pstate,
                             uint64_t tcr_el1) const noexcept {
  if (!mde_ || exec_mask_ == 0U || !DebugExceptionsEnabled(el, pstate)) {
    return false;
  }

  const Addr canon_pc = a64::CanonicalizeA64Pc(pc, tcr_el1) & ~3ULL;
  for (size_t i = 0U; i < kNumBpSlots; ++i) {
    if ((exec_mask_ & static_cast<uint8_t>(1U << i)) == 0U) {
      continue;
    }
    const BpSlot& slot = bp_slots_[i];
    if (!PrivFieldMatchesEl(slot.pmc, el)) {
      continue;
    }
    const Addr canon_bvr = a64::CanonicalizeA64Pc(slot.raw_bvr, tcr_el1) & ~3ULL;
    if (canon_pc == canon_bvr) {
      return true;
    }
  }
  return false;
}

bool A64DebugUnit::MatchData(Addr vaddr, size_t size, bool is_read, bool is_write, uint8_t el,
                             uint64_t pstate, uint64_t tcr_el1,
                             Addr& matched_raw_va) const noexcept {
  if (!mde_ || data_mask_ == 0U || size == 0U || (!is_read && !is_write) ||
      !DebugExceptionsEnabled(el, pstate)) {
    return false;
  }

  const Addr canon_start = a64::CanonicalizeDataVa(vaddr, tcr_el1);
  const Addr canon_end = detail::InclusiveRangeEnd(canon_start, static_cast<uint64_t>(size));

  for (size_t i = 0U; i < kNumWpSlots; ++i) {
    if ((data_mask_ & static_cast<uint8_t>(1U << i)) == 0U) {
      continue;
    }
    const WpSlot& slot = wp_slots_[i];
    if (!PrivFieldMatchesEl(slot.pac, el)) {
      continue;
    }

    // `LSC[0]` matches loads; `LSC[1]` matches stores; LSE RMW passes both
    // `is_read = true` and `is_write = true`.
    const bool rw_match =
        (is_read && ((slot.lsc & 1U) != 0U)) || (is_write && ((slot.lsc & 2U) != 0U));
    if (!rw_match) {
      continue;
    }

    const Addr canon_wvr = a64::CanonicalizeDataVa(slot.raw_wvr, tcr_el1);
    if (slot.mask >= 3U) {
      const uint64_t range_size = uint64_t{1} << slot.mask;
      const Addr slot_start = canon_wvr & ~(range_size - 1ULL);
      const Addr slot_end = slot_start + (range_size - 1ULL);
      if (canon_start <= slot_end && slot_start <= canon_end) {
        const Addr hit_canon = std::max(canon_start, slot_start);
        matched_raw_va = vaddr + (hit_canon - canon_start);
        return true;
      }
      continue;
    }

    // `MASK == 0`: match individual bytes in the 8-byte aligned doubleword
    // selected by `DBGWCR.BAS[7:0]`.
    const Addr base = canon_wvr & ~7ULL;
    const Addr slot_end = base + 7ULL;
    if (canon_start <= slot_end && base <= canon_end) {
      const Addr ov_start = std::max(canon_start, base);
      const Addr ov_end = std::min(canon_end, slot_end);
      const uint8_t first_idx = static_cast<uint8_t>(ov_start - base);
      const uint8_t last_idx = static_cast<uint8_t>(ov_end - base);
      for (uint8_t idx = first_idx; idx <= last_idx; ++idx) {
        if (((slot.bas >> idx) & 1U) != 0U) {
          matched_raw_va = vaddr + ((base + static_cast<Addr>(idx)) - canon_start);
          return true;
        }
      }
    }
  }

  return false;
}

}  // namespace prism
