#pragma once

// =============================================================================
// core/arch/riscv/csr_internal.hpp — Internal RISC-V Static CSR Table Interface
// =============================================================================
//
// Exposes the `.rodata` built-in RV64 CSR table and its O(1) `consteval`-
// validated lookup interface (defined in `csr_table.cpp`) to `csr.cpp` along
// with shared `sstatus`/interrupt bitmasks.
// =============================================================================

#include <cstdint>
#include <span>

#include "core/arch/riscv/csr.hpp"

namespace prism::csr_detail {

// Base `sstatus` view over `mstatus` (`SIE`, `SPIE`, `SPP`, `SUM`, `MXR`,
// and read-only `UXL`). When `IsaExt::F` is enabled, `sstatus` additionally
// exposes writable `FS` ([14:13]) and read-only derived `SD` (bit 63).
inline constexpr uint64_t kSstatusBaseWriteMask =
    csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp | csr::kMstatusSum | csr::kMstatusMxr;
inline constexpr uint64_t kSstatusBaseReadMask = kSstatusBaseWriteMask | csr::kMstatusUxlMask;

// Delegatable & supervisor-visible interrupts: `SSIP` (1), `STIP` (5), `SEIP` (9).
inline constexpr uint64_t kSupervisorIrqMask = csr::kIrqSsip | csr::kIrqStip | csr::kIrqSeip;

// Virtual supervisor interrupt enable mask in `mvien` (AIA Spec §5.3):
// bits 1 (`SSIP`) and 9 (`SEIP`) are writable; bit 5 (`STIP`) is read-only zero.
inline constexpr uint64_t kMvienWritableMask = csr::kIrqSsip | csr::kIrqSeip;

// Single `.rodata` dispatch entry in the built-in RV64 CSR table.
struct BuiltinCsrEntry {
  using ReadFn = uint64_t (*)(const CsrBank&, const CpuState&, uint16_t addr);
  using WriteFn = uint8_t (*)(CsrBank&, CpuState&, uint16_t addr, uint64_t val);
  using CanAccessFn = bool (*)(const CsrBank&, const CpuState&, uint16_t addr);

  CsrMeta meta;
  uint8_t write_changes;   // Static `csr_change::*` OR'd with `write(...)` return.
  CanAccessFn can_access;  // Nullable dynamic runtime access gate.
  ReadFn read;             // Non-null for every built-in CSR.
  WriteFn write;           // Null iff `meta.read_only == true`.
};

// Returns the built-in CSR entry for `addr`, or `nullptr` if unmapped or out of range.
const BuiltinCsrEntry* LookupBuiltinCsr(uint16_t addr) noexcept;

// Returns the full `.rodata` array of built-in RV64 CSR dispatch entries.
std::span<const BuiltinCsrEntry> AllBuiltinCsrs() noexcept;

// Returns the compile-time projected `CsrMeta` span matching `AllBuiltinCsrs()`.
std::span<const CsrMeta> AllBuiltinCsrMetas() noexcept;

}  // namespace prism::csr_detail
