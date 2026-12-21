#pragma once

// =============================================================================
// machine/arch/aarch64/a64_gdb.hpp — AArch64 GDB Target XML & Register Bank
// =============================================================================
//
// Implements the canonical GNU GDB `aarch64` Target Description XML schema
// (`target.xml` plus `aarch64-sysregs.xml`) and register serialization for
// `Aarch64Cpu` (`0..86`):
//   - Core `g`/`G` register set (`0..33`, 33 × 8 B + 4 B = 268 bytes):
//       * `0..30`  (8 B):  `x0..x30`
//       * `31`     (8 B):  `sp` (`data_ptr`)
//       * `32`     (8 B):  `pc` (`code_ptr`)
//       * `33`     (4 B):  `cpsr` (PSTATE + NZCV, preserving `PSTATE.SS`)
//   - FPU/NEON registers (`org.gnu.gdb.aarch64.fpu`):
//       * `34..65` (16 B): `v0..v31` (`aarch64v` union)
//       * `66`     (4 B):  `fpsr`
//       * `67`     (4 B):  `fpcr`
//   - EL1/EL0 debugging system registers (`org.prism.aarch64.sysregs`):
//       * `68..86` (8 B):  `sctlr_el1`, `ttbr0_el1`, `ttbr1_el1`, `tcr_el1`,
//                          `mair_el1`, `vbar_el1`, `elr_el1`, `spsr_el1`,
//                          `esr_el1`, `far_el1`, `sp_el0`, `sp_el1`,
//                          `tpidr_el0`, `tpidr_el1`, `mpidr_el1`, `currentel`,
//                          `cntvct_el0`, `cntv_ctl_el0`, `cntv_cval_el0`
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace prism {

struct CpuContext;
class A64Mmu;
class A64SysRegBank;

// Canonical GNU GDB `aarch64` register numbering (`0..86`).
inline constexpr uint32_t kA64GdbRegCountCore =
    34U;  // X0..X30 (0..30), SP (31), PC (32), CPSR (33)
inline constexpr uint32_t kA64GdbRegSp = 31U;
inline constexpr uint32_t kA64GdbRegPc = 32U;
inline constexpr uint32_t kA64GdbRegCpsr = 33U;
inline constexpr uint32_t kA64GdbRegV0 = 34U;
inline constexpr uint32_t kA64GdbRegFpsr = 66U;
inline constexpr uint32_t kA64GdbRegFpcr = 67U;
inline constexpr uint32_t kA64GdbRegSysBase = 68U;
inline constexpr uint32_t kA64GdbRegSysCount = 19U;

// Returns the 2-document GDB Target Description XML map (`target.xml` and
// `aarch64-sysregs.xml`).
std::unordered_map<std::string, std::string> BuildA64GdbTargetXmlMap();

// Returns the serialized byte width of core register `regnum` (`0..33`) in
// `g`/`G` packets, or `0` if `regnum >= kA64GdbRegCountCore`.
size_t A64GdbCoreRegByteSize(uint32_t regnum) noexcept;

// Reads AArch64 GDB register `regnum` (`0..86`) in little-endian byte order.
bool ReadA64GdbReg(const CpuContext& ctx, const A64SysRegBank& sysregs, uint32_t regnum,
                   std::vector<uint8_t>& out);

// Writes AArch64 GDB register `regnum` (`0..86`) from little-endian `data`,
// maintaining architectural invariants (EL0/EL1 stack-pointer banking,
// `PSTATE.SS` preservation on `cpsr` writes, SoftTLB and JIT privilege sync).
bool WriteA64GdbReg(CpuContext& ctx, A64SysRegBank& sysregs, A64Mmu& mmu, uint32_t regnum,
                    std::span<const uint8_t> data);

}  // namespace prism
