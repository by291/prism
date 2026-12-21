#pragma once

// =============================================================================
// machine/arch/riscv/riscv_gdb.hpp — RISC-V RV64 GDB Target XML & Register Bank
// =============================================================================
//
// Implements the canonical GNU GDB `riscv:rv64` Target Description XML schema
// (`target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml`,
// `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml`) and register
// serialization for `RiscvCpu`:
//   - Core `g`/`G` register set (`0..32`, 33 × 8 B = 264 bytes):
//       * `0..31`           : GPRs `x0..x31` (`zero`..`t6`, 64-bit LE)
//       * `32`              : `pc` (`code_ptr`, 64-bit LE)
//   - Extended `p`/`P` registers:
//       * `33..64`          : FPRs `f0..f31` (`ft0`..`ft11`, 64-bit if `D`
//                             enabled, 32-bit if only `F` enabled, omitted else)
//       * `65`              : virtual `priv` register (64-bit LE: 0=U, 1=S, 3=M)
//       * `65 + csr_addr`   : architectural 12-bit CSRs (`0x001..0xFFF`)
//
// ARCHITECTURAL INVARIANTS:
// 1. Pure metadata path: `BuildDefaultGdbCsrList()` derives GDB-visible CSRs
//    strictly from `CsrBank::BuiltinCsrs()` and `CsrBank::IsImplementedForIsa()`
//    without instantiating a hart or invoking live CSR read callbacks.
// 2. Heterogeneous board support (e.g. FU540 E51 + U54): `ReadRiscvGdbReg()`
//    returns `0` for FPRs/CSRs advertised in the shared Target XML schema but
//    absent on the focused hart, while `WriteRiscvGdbReg()` rejects writes to
//    unimplemented registers cleanly.
// 3. Header hygiene: exposes only standard library headers plus `core`
//    contracts; third-party formatting headers stay confined to `.cpp`.
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/arch/riscv/isa_config.hpp"

namespace prism {

struct CpuContext;
class CsrBank;
class Mmu;
struct RuntimeEnv;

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

// Reads RV64 GDB register `regnum` in little-endian byte order, honoring the
// shared `schema_isa` and `schema_csr_addrs` on heterogeneous boards.
bool ReadRiscvGdbReg(const CpuContext& ctx, const CsrBank& csrs, const IsaConfig& schema_isa,
                     const std::unordered_set<uint16_t>& schema_csr_addrs, uint32_t regnum,
                     std::vector<uint8_t>& out);

// Writes RV64 GDB register `regnum` from little-endian `data`, maintaining
// architectural invariants (`x0` hardwired zero, WFI wake on PC write, F-only
// NaN-boxing + `mstatus.FS` dirtying, privilege/TLB/JIT coherence on `priv`
// and CSR writes).
bool WriteRiscvGdbReg(CpuContext& ctx, CsrBank& csrs, Mmu& mmu, RuntimeEnv& env,
                      const IsaConfig& schema_isa, uint32_t regnum, std::span<const uint8_t> data);

}  // namespace prism
