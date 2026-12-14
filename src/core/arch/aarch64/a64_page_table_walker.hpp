#pragma once

// =============================================================================
// core/arch/aarch64/a64_page_table_walker.hpp — VMSAv8-64 Stage-1 Page Walker
// =============================================================================
//
// Implements the pure ARMv8-A VMSAv8-64 Stage-1 address translation walk for
// EL1/EL0 across 4 KiB, 16 KiB, and 64 KiB translation granules:
//   - Dual VA split (`TTBR0_EL1` low half vs. `TTBR1_EL1` high half) with
//     `EPD0`/`EPD1`, `T0SZ`/`T1SZ` (`16..39`), and Top Byte Ignore (`TBI`/`TBID`).
//   - Hierarchical table attributes (`APTable`, `PXNTable`, `UXNTable`),
//     `AF` Access Flag checks, exact ARMv8-A `AP[2:1]`/`PXN`/`UXN`/`WXN`/`PAN`
//     permission checks (supporting EL1 shared-RO and EL0 Execute-Only pages),
//     and `MAIR_EL1` Normal vs. Device memory classification.
//   - Exact ARMv8-A Fault Status Codes (`A64Fsc`) and `ESR_EL1` syndromes.
// =============================================================================

#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/types.hpp"

namespace prism {

class AddressSpace;

// Memory access kind passed to `WalkVmsa64Stage1`.
enum class A64AccessType : uint8_t {
  LOAD = 0,
  STORE = 1,
  FETCH = 2,
};

// Snapshot of Stage-1 MMU configuration needed for a single walk.
struct A64WalkConfig {
  uint64_t ttbr0_el1 = 0ULL;
  uint64_t ttbr1_el1 = 0ULL;
  uint64_t tcr_el1 = 0ULL;
  uint64_t mair_el1 = 0ULL;
  uint64_t sctlr_el1 = 0ULL;
  uint8_t current_el = 1U;      // Active CPU EL (`0` or `1`).
  bool unprivileged = false;    // `true` for `LDTR`/`STTR`/`AT S1E0*` at EL1.
  bool pan = false;             // Active `PSTATE.PAN`.
  bool is_cache_maint = false;  // `true` for `DC ZVA` / cache maintenance faults.
};

// Output of a Stage-1 VMSAv8-64 translation walk.
struct A64WalkResult {
  bool ok = false;
  Addr paddr = 0ULL;
  Addr canonical_vaddr = 0ULL;  // VA after TBI stripping (for `SoftTlb` tags).
  uint8_t page_shift = 12U;     // Active granule shift (`12`, `14`, or `16`).
  uint8_t level = 3U;           // Leaf lookup level (`1`, `2`, or `3`).
  bool is_block = false;        // `true` for L1/L2 block descriptors (`level < 3`).
  bool is_global = false;       // `true` when leaf `nG == 0`.
  bool is_device = false;       // `true` when `MAIR_EL1[AttrIndx]` is Device memory.
  uint8_t mair_attr = 0U;       // Raw 8-bit `MAIR_EL1` attribute byte (for `PAR_EL1`).
  uint8_t sh = 0U;              // Leaf `SH[1:0]` shareability field (for `PAR_EL1`).
  bool readable = false;        // Effective data read permission at current bank.
  bool writable = false;        // Effective data write permission at current bank.
  bool executable = false;      // Effective instruction fetch permission at current bank.

  // Returns the exact architectural mapping size shift (`12` for 4 KiB L3,
  // `21` for 2 MiB L2, `30` for 1 GiB L1, `25`/`29` for 16K/64K L2 blocks).
  constexpr uint8_t EffectiveBlockShift() const noexcept {
    const uint8_t stride = (page_shift > 3U) ? static_cast<uint8_t>(page_shift - 3U) : 9U;
    const uint8_t levels_above_l3 = (level < 3U) ? static_cast<uint8_t>(3U - level) : 0U;
    return static_cast<uint8_t>(page_shift + (levels_above_l3 * stride));
  }

  // Fault diagnostics populated when `ok == false`.
  A64Fsc fsc = A64Fsc::TRANSLATION_L0;
  A64Ec ec = A64Ec::DATA_ABORT_SAME;
  uint32_t iss = 0U;
};

// Returns the active Stage-1 granule page shift (`12`, `14`, or `16`) for the
// VA half selected by `vaddr`, or `0` if the `TG0`/`TG1` encoding is reserved.
uint8_t DecodeA64GranuleShift(uint64_t tcr_el1, bool high_half) noexcept;

// Performs a pure VMSAv8-64 Stage-1 translation walk of `vaddr` against `bus`.
A64WalkResult WalkVmsa64Stage1(AddressSpace& bus, const A64WalkConfig& cfg, Addr vaddr,
                               A64AccessType access) noexcept;

}  // namespace prism
