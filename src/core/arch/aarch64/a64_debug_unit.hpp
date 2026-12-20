#pragma once

// =============================================================================
// core/arch/aarch64/a64_debug_unit.hpp — Architectural AArch64 Hardware Debug Unit
// =============================================================================
//
// Self-contained Layer 0 implementation of the ARMv8-A Ch. D2 / D13 EL1/EL0
// hardware debug breakpoint, watchpoint, and Software Step unit
// (`MDSCR_EL1`, `OSLSR_EL1`, `OSDLR_EL1`, `DBGBVR/BCR 0..3_EL1`,
// `DBGWVR/WCR 0..3_EL1`):
//   - Eagerly decodes the 4 hardware breakpoint slots (`DBGBVR/BCR 0..3`) and
//     4 hardware watchpoint slots (`DBGWVR/WCR 0..3`) plus global debug control
//     gates (`SS`, `KDE`, `MDE`, `OSLK`, `DLK`) whenever any debug system
//     register changes or resets.
//   - Provides single-branch O(1) cold-state checks (`NeedsSingleStepOnPage`,
//     `HasDataWatchOnPage`, `HasAnyExec`, `HasAnyData`) so idle guests incur
//     0.0% JIT hot-path overhead.
//   - Intentionally ignores `PSTATE.D` inside `NeedsSingleStepOnPage` and
//     `HasDataWatchOnPage` so toggling `DAIF` never requires flushing
//     `TbCache`, `JumpCache`, or `SoftTlb`; live `PSTATE.D` masking is enforced
//     inside `DebugExceptionsEnabled`, `MatchExec`, and `MatchData`.
//   - Keeps `A64DebugUnit` strictly decoupled from `A64SysRegBank`, `A64Mmu`,
//     and `CpuState`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/types.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// Architectural `MDSCR_EL1` / `OSLSR_EL1` / `OSDLR_EL1` Bit Layouts (ARMv8-A Ch. D13)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kA64MdscrSs = uint64_t{1} << 0;     // Software Step enable.
inline constexpr uint64_t kA64MdscrTdcc = uint64_t{1} << 12;  // Trap DCC access from EL0.
inline constexpr uint64_t kA64MdscrKde = uint64_t{1} << 13;   // Local debug enable (EL1).
inline constexpr uint64_t kA64MdscrHde = uint64_t{1} << 14;   // Halting debug enable (RES0).
inline constexpr uint64_t kA64MdscrMde = uint64_t{1} << 15;   // Monitor debug events (BP/WP).

// Writable `MDSCR_EL1` mask (`SS | TDCC | KDE | MDE`; `HDE` stays 0 since
// external halting debug is unimplemented).
inline constexpr uint64_t kA64MdscrWritableMask =
    kA64MdscrSs | kA64MdscrTdcc | kA64MdscrKde | kA64MdscrMde;  // `0x0000'B001ULL`.

inline constexpr uint64_t kA64OslsrOslk = uint64_t{1} << 1;     // OS Lock status (`1` = locked).
inline constexpr uint64_t kA64OsdlrDlk = uint64_t{1} << 0;      // OS Double Lock (`1` = locked).

// Canonical `ESR_EL1.ISS` Debug Fault Status Code (`IFSC`/`DFSC = 0b100010`).
inline constexpr uint32_t kA64DebugIssFsc = 0x22U;

// Per-vCPU AArch64 hardware debug slot bank (`DBGBVR/BCR 0..3` + `DBGWVR/WCR 0..3`
// + `MDSCR_EL1` / `OSLSR_EL1` / `OSDLR_EL1`).
class A64DebugUnit {
 public:
  static constexpr size_t kNumBpSlots = 4U;
  static constexpr size_t kNumWpSlots = 4U;

  // Eagerly decoded hardware breakpoint slot (`DBGBVR[i]` + `DBGBCR[i]`).
  struct BpSlot {
    Addr raw_bvr = 0ULL;  // Raw `DBGBVR<n>_EL1` (canonicalized against live `TCR_EL1`).
    uint8_t pmc = 0U;     // `DBGBCR.PMC[2:1]`: bit 0 = EL1, bit 1 = EL0.
    uint8_t bas = 0U;     // `DBGBCR.BAS[8:5]`.
    uint8_t bt = 0U;      // `DBGBCR.BT[23:20]` (`0b0000` = unlinked VA match).
    bool enabled = false;
  };

  // Eagerly decoded hardware watchpoint slot (`DBGWVR[i]` + `DBGWCR[i]`).
  struct WpSlot {
    Addr raw_wvr = 0ULL;  // Raw `DBGWVR<n>_EL1` (canonicalized against live `TCR_EL1`).
    uint8_t pac = 0U;     // `DBGWCR.PAC[2:1]`: bit 0 = EL1, bit 1 = EL0.
    uint8_t lsc = 0U;     // `DBGWCR.LSC[4:3]`: bit 0 = load, bit 1 = store.
    uint8_t bas = 0U;     // `DBGWCR.BAS[12:5]` (8-bit byte mask when `mask == 0`).
    uint8_t mask = 0U;    // `DBGWCR.MASK[28:24]` (`0` = `BAS`, `3..31` = `2^mask` range).
    bool enabled = false;
  };

  A64DebugUnit() noexcept = default;

  // Resets all control flags, breakpoint/watchpoint slots, and active bitmasks
  // to cold-boot idle state (`OSLK = 0`, `DLK = 0`, all slots disabled).
  void Reset() noexcept;

  // Rebuilds all decoded control gates, 4 breakpoint slots, 4 watchpoint slots,
  // and cached `exec_mask_` / `data_mask_` bitmasks from live system registers.
  void Rebuild(uint64_t mdscr_el1, uint64_t oslsr_el1, uint64_t osdlr_el1,
               const std::array<uint64_t, kNumBpSlots>& dbgbvr,
               const std::array<uint64_t, kNumBpSlots>& dbgbcr,
               const std::array<uint64_t, kNumWpSlots>& dbgwvr,
               const std::array<uint64_t, kNumWpSlots>& dbgwcr) noexcept;

  // O(1) cold-state control & active predicates.
  [[nodiscard]] bool SoftStepEnabled() const noexcept { return ss_; }
  [[nodiscard]] bool KdeEnabled() const noexcept { return kde_; }
  [[nodiscard]] bool MdeEnabled() const noexcept { return mde_; }
  [[nodiscard]] bool OsLocked() const noexcept { return oslk_ || dlk_; }
  [[nodiscard]] bool HasAnyExec() const noexcept {
    return !oslk_ && !dlk_ && mde_ && exec_mask_ != 0U;
  }
  [[nodiscard]] bool HasAnyData() const noexcept {
    return !oslk_ && !dlk_ && mde_ && data_mask_ != 0U;
  }

  // Direct read-only slot inspection for unit tests.
  [[nodiscard]] const BpSlot& BpSlotAt(size_t idx) const noexcept { return bp_slots_[idx]; }
  [[nodiscard]] const WpSlot& WpSlotAt(size_t idx) const noexcept { return wp_slots_[idx]; }

  // ARMv8-A §D2.7 debug exception enable predicate:
  //   - `OSLK == 1 || DLK == 1` suppresses ALL debug exceptions.
  //   - `EL0`: always enabled (`PSTATE.D` and `MDSCR_EL1.KDE` NEVER mask EL0).
  //   - `EL1`: enabled iff `MDSCR_EL1.KDE == 1 && PSTATE.D == 0`.
  [[nodiscard]] bool DebugExceptionsEnabled(uint8_t el, uint64_t pstate) const noexcept {
    if (oslk_ || dlk_) {
      return false;
    }
    if (el == 0U) {
      return true;
    }
    if (el == 1U) {
      return kde_ && ((pstate & a64::kPstateD) == 0ULL);
    }
    return false;
  }

  // Returns `true` iff execution at `pc` under `(pstate, tcr_el1)` must
  // single-step via `RunIrInterpBlock(..., max_insns_override=1U)` and refuse
  // direct TB chaining / `JumpCache` installation. Intentionally ignores
  // `PSTATE.D` so toggling `DAIF` never requires flushing `TbCache`/`JumpCache`.
  [[nodiscard]] bool NeedsSingleStepOnPage(Addr pc, uint64_t pstate,
                                           uint64_t tcr_el1) const noexcept {
    if (oslk_ || dlk_ || (!ss_ && (!mde_ || exec_mask_ == 0U))) {
      return false;
    }
    return NeedsSingleStepOnPageSlow(pc, pstate, tcr_el1);
  }

  // Returns `true` iff any enabled watchpoint (`DBGWVR/WCR`) targeting `el`
  // overlaps the 4 KiB canonical virtual page containing `vaddr`. Intentionally
  // ignores `PSTATE.D` so toggling `DAIF` never requires flushing `SoftTlb`.
  [[nodiscard]] bool HasDataWatchOnPage(Addr vaddr, uint8_t el, uint64_t tcr_el1) const noexcept {
    if (oslk_ || dlk_ || !mde_ || data_mask_ == 0U) {
      return false;
    }
    return HasDataWatchOnPageSlow(vaddr, el, tcr_el1);
  }

  // Returns `true` iff an enabled `DBGBVR/BCR` breakpoint matches instruction
  // fetch at `pc` in `(el, pstate, tcr_el1)`. Canonicalizes both `pc` and
  // `DBGBVR[i]` for TBI (`CanonicalizeA64Pc`) before comparing 4-byte aligned
  // addresses.
  [[nodiscard]] bool MatchExec(Addr pc, uint8_t el, uint64_t pstate,
                               uint64_t tcr_el1) const noexcept;

  // Returns `true` iff an enabled `DBGWVR/WCR` watchpoint matches a data access
  // `[vaddr, vaddr + size)` with read/write flags `(is_read, is_write)` in
  // `(el, pstate, tcr_el1)`. Canonicalizes both `vaddr` and `DBGWVR[i]` for TBI
  // (`CanonicalizeDataVa`) during overlap matching, and writes the raw
  // (un-canonicalized, preserving any top-byte tag) lowest matched byte address
  // inside `[vaddr, vaddr + size)` into `matched_raw_va`.
  [[nodiscard]] bool MatchData(Addr vaddr, size_t size, bool is_read, bool is_write, uint8_t el,
                               uint64_t pstate, uint64_t tcr_el1,
                               Addr& matched_raw_va) const noexcept;

 private:
  [[nodiscard]] bool NeedsSingleStepOnPageSlow(Addr pc, uint64_t pstate,
                                               uint64_t tcr_el1) const noexcept;
  [[nodiscard]] bool HasDataWatchOnPageSlow(Addr vaddr, uint8_t el,
                                            uint64_t tcr_el1) const noexcept;

  std::array<BpSlot, kNumBpSlots> bp_slots_{};
  std::array<WpSlot, kNumWpSlots> wp_slots_{};
  uint8_t exec_mask_ = 0U;
  uint8_t data_mask_ = 0U;
  bool ss_ = false;
  bool kde_ = false;
  bool mde_ = false;
  bool oslk_ = false;
  bool dlk_ = false;
};

}  // namespace prism
