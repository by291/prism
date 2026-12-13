#pragma once

// =============================================================================
// debug/gdb_target_xml.hpp — Static-CSR-Driven GDB Target XML Description
// =============================================================================
//
// Generates the GDB Remote Serial Protocol `qXfer:features:read` XML annexes
// (`target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml`,
// `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml`) directly from
// `IsaConfig` and declarative `GdbCsrEntry` metadata.
//
// ARCHITECTURAL INVARIANTS:
// 1. Pure metadata path: `BuildDefaultGdbCsrList()` derives GDB-visible CSRs
//    strictly from `CsrBank::BuiltinCsrs()` and `CsrBank::IsImplementedForIsa()`
//    without instantiating a hart or invoking live CSR read callbacks.
// 2. Canonical GDB register numbering: GPRs `0..31`, `pc` at `32`, FPRs
//    `33..64` (64-bit `riscv_double` when `D` is enabled, 32-bit `ieee_single`
//    when only `F` is enabled, omitted otherwise), virtual `priv` at `65`, and
//    architectural CSRs at `65 + csr_addr`.
// 3. Header hygiene: exposes only standard library headers plus `core` and
//    `debug` contracts; third-party formatting headers stay confined to `.cpp`.
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/arch/riscv/isa_config.hpp"

namespace prism {

// Canonical GDB RSP register numbers for RISC-V RV64GC targets (matches QEMU
// and GNU GDB `riscv:rv64`):
//   - `0..31`           : GPRs `x0..x31` (`zero`..`t6`, 64-bit LE)
//   - `32`              : `pc` (64-bit LE)
//   - `33..64`          : FPRs `f0..f31` (`ft0`..`ft11`, 64-bit if D else 32-bit)
//   - `65`              : virtual `priv` register (64-bit LE: 0=U, 1=S, 3=M)
//   - `65 + csr_addr`   : architectural 12-bit CSRs (`csr_addr` in `0x001..0xFFF`)
inline constexpr uint32_t kGdbRegCountGpr = 32U;
inline constexpr uint32_t kGdbRegPc = 32U;
inline constexpr uint32_t kGdbRegCountCore = 33U;  // `x0..x31` + `pc` in `g`/`G` packets.
inline constexpr uint32_t kGdbRegFprBase = 33U;
inline constexpr uint32_t kGdbRegCountFpr = 32U;
inline constexpr uint32_t kGdbRegPriv = 65U;
inline constexpr uint32_t kGdbRegCsrBase = 65U;  // CSR `addr` sits at `65 + addr`.

// Declarative CSR descriptor published in `riscv-64bit-csr.xml`.
struct GdbCsrEntry {
  uint16_t addr = 0;
  const char* name = "";
};

// Builds the default list of GDB-visible architectural CSRs for `isa` directly
// from `CsrBank::BuiltinCsrs()` without instantiating a hart or invoking live
// CSR read callbacks.
std::vector<GdbCsrEntry> BuildDefaultGdbCsrList(const IsaConfig& isa);

// Generates the complete map of GDB Remote Serial Protocol `qXfer:features:read`
// XML annexes (`target.xml`, `riscv-64bit-cpu.xml`, optional
// `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml`).
std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap(
    const IsaConfig& isa, std::span<const GdbCsrEntry> csrs);

}  // namespace prism
