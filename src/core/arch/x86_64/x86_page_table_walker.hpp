#pragma once

// =============================================================================
// core/arch/x86_64/x86_page_table_walker.hpp — IA-32e 4-Level Page Table Walker
// =============================================================================
//
// Implements the Intel SDM Vol. 3A §4.5 IA-32e 4-level paging walker
// (`PML4 -> PDPT -> PD -> PT`) for x86_64 canonical virtual addresses:
//   - Supports 4 KiB (`PT`), 2 MiB (`PD.PS`), and 1 GiB (`PDPT.PS`, gated by
//     `X86CpuFeatures::pdpe1gb`) mappings across the 40-bit physical address
//     space (`X86SysRegBank::kPhysAddrBits`).
//   - Enforces `P`, `R/W`, `U/S`, `G` (`CR4.PGE`), `NX` (`EFER.NXE`), `CR0.WP`,
//     `CR4.SMEP`, `CR4.SMAP` + `RFLAGS.AC`, and architectural reserved bits
//     (PA bits `[51:40]`, `NX = 1 && !EFER.NXE`, `PML4E.PS`, and misaligned
//     2 MiB / 1 GiB leaf address bits `[20:13]` / `[29:13]`).
//   - Emits exact architectural `#PF` error codes (`P | W | U | RSVD | I`) and
//     performs atomic `A`/`D` updates via `std::atomic_ref<uint64_t>` CAS on
//     DRAM-backed paging-structure entries when `update_ad == true`.
// =============================================================================

#include <cstdint>

#include "core/types.hpp"

namespace prism {

class AddressSpace;
class X86SysRegBank;

// Architectural `#PF` error-code bitmasks (Intel SDM Vol. 3A §4.7).
inline constexpr uint32_t kX86PfErrPresent = 1U << 0;  // 0 = not present, 1 = protection/RSVD.
inline constexpr uint32_t kX86PfErrWrite = 1U << 1;    // 0 = read, 1 = write.
inline constexpr uint32_t kX86PfErrUser = 1U << 2;     // 0 = CPL < 3, 1 = CPL == 3.
inline constexpr uint32_t kX86PfErrRsvd = 1U << 3;     // 1 = reserved bit set (with P == 1).
inline constexpr uint32_t kX86PfErrExec = 1U << 4;     // 1 = instruction fetch.

// Memory access kind passed to `WalkX86PageTable`.
enum class X86AccessType : uint8_t {
  READ = 0,
  WRITE = 1,
  EXEC = 2,
};

// Output of a 4-level IA-32e page-table walk.
struct X86WalkResult {
  bool ok = false;             // `true` iff translation and access checks passed.
  Addr paddr = 0ULL;           // Translated guest physical address.
  bool writable = false;       // Effective write permission for current bank.
  bool executable = false;     // Effective execute permission for current bank.
  bool user = false;           // `true` iff all walked entries set `U/S = 1`.
  bool global = false;         // `true` iff `CR4.PGE == 1` and leaf sets `G = 1`.
  uint8_t page_shift = 12U;    // Leaf size shift (`12` = 4K, `21` = 2M, `30` = 1G).
  uint32_t pf_error_code = 0;  // Architectural `#PF` error code when `ok == false`.
  bool readable = false;       // Effective data-read permission for current bank.
  bool dirty = false;          // `true` iff leaf `D == 1` after the walk (guards `write_tag`).
};

// Performs a 4-level IA-32e translation walk of `vaddr` against `bus`.
//
// Invariants:
// - When `CR0.PG == 0`, returns an identity mapping (`paddr = vaddr`) subject
//   to the 40-bit physical address bound.
// - Callers must check `IsCanonicalX86Addr(vaddr)` beforehand to distinguish
//   `#SS(0)` vs. `#GP(0)`; non-canonical inputs return `{ok = false}`.
// - When `update_ad == false` (e.g., GDB inspection or pre-flight cross-page
//   validation), no paging-structure entries are mutated and `PeekPhys` is used
//   for non-DRAM entries.
X86WalkResult WalkX86PageTable(AddressSpace& bus, const X86SysRegBank& sysregs, uint64_t rflags,
                               Addr vaddr, X86AccessType access, bool update_ad = true) noexcept;

}  // namespace prism
