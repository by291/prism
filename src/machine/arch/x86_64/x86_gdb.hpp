#pragma once

// =============================================================================
// machine/arch/x86_64/x86_gdb.hpp — i386:x86-64 GDB Target XML & Register Bank
// =============================================================================
//
// Implements the canonical GNU GDB `i386:x86-64` Target Description XML schema
// (`target.xml` plus 4 annexes: `64bit-core.xml`, `64bit-sse.xml`,
// `64bit-segments.xml`, `x86_64-sysregs.xml`) and register serialization for
// `X86Cpu` (`0..70`):
//   - Core `g`/`G` register set (`0..56`, `536` bytes = `1072` hex chars):
//       * `0..15`  (8 B):  `rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp, r8..r15`
//                          (mapped via explicit canonical-to-ModR/M table)
//       * `16`     (8 B):  `rip` (`code_ptr`)
//       * `17`     (4 B):  `eflags` (`i386_eflags`)
//       * `18..23` (4 B):  `cs, ss, ds, es, fs, gs`
//       * `24..31` (10 B): `st0..st7` (`i387_ext`, rotated through `X86FpuState::Top()`)
//       * `32..39` (4 B):  `fctrl, fstat, ftag, fiseg, fioff, foseg, fooff, fop`
//       * `40..55` (16 B): `xmm0..xmm15` (`vec128`)
//       * `56`     (4 B):  `mxcsr` (`i386_mxcsr`, masked by `kX86MxcsrValidMask`)
//   - Extended `p`/`P` registers (`57..70`, 8 B each):
//       * `57..58`: `fs_base, gs_base` (`org.gnu.gdb.i386.segments`)
//       * `59..70`: `kernel_gs_base, cr0, cr2, cr3, cr4, cr8, efer, star, lstar,
//                    sfmask, apic_base, tsc` (`org.prism.x86_64.sysregs`)
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace prism {

struct CpuContext;
class X86Mmu;
struct X86RuntimeEnv;
class X86SysRegBank;

// Canonical GNU GDB `i386:x86-64` register numbering (`0..70`).
inline constexpr uint32_t kX86GdbRegGprBase = 0U;   // 0..15: rax..r15 in GNU GDB order.
inline constexpr uint32_t kX86GdbRegRip = 16U;      // 16: 64-bit RIP (`code_ptr`).
inline constexpr uint32_t kX86GdbRegEflags = 17U;   // 17: 32-bit EFLAGS (`i386_eflags`).
inline constexpr uint32_t kX86GdbRegSegBase = 18U;  // 18..23: cs, ss, ds, es, fs, gs (4 B each).
inline constexpr uint32_t kX86GdbRegCs = 18U;
inline constexpr uint32_t kX86GdbRegSs = 19U;
inline constexpr uint32_t kX86GdbRegDs = 20U;
inline constexpr uint32_t kX86GdbRegEs = 21U;
inline constexpr uint32_t kX86GdbRegFs = 22U;
inline constexpr uint32_t kX86GdbRegGs = 23U;
inline constexpr uint32_t kX86GdbRegStBase = 24U;   // 24..31: st0..st7 (10 B each).
inline constexpr uint32_t kX86GdbRegFctrl = 32U;    // 32: x87 control word (`fcw`).
inline constexpr uint32_t kX86GdbRegFstat = 33U;    // 33: x87 status word (`fsw`).
inline constexpr uint32_t kX86GdbRegFtag = 34U;     // 34: legacy 16-bit x87 tag word.
inline constexpr uint32_t kX86GdbRegFiseg = 35U;    // 35: x87 instruction code segment (`fcs`).
inline constexpr uint32_t kX86GdbRegFioff = 36U;    // 36: x87 instruction pointer low 32b (`fip`).
inline constexpr uint32_t kX86GdbRegFoseg = 37U;    // 37: x87 operand data segment (`fds`).
inline constexpr uint32_t kX86GdbRegFooff = 38U;    // 38: x87 operand pointer low 32b (`fdp`).
inline constexpr uint32_t kX86GdbRegFop = 39U;      // 39: x87 last opcode (`fop[10:0]`).
inline constexpr uint32_t kX86GdbRegXmmBase = 40U;  // 40..55: xmm0..xmm15 (16 B each).
inline constexpr uint32_t kX86GdbRegMxcsr = 56U;    // 56: 32-bit MXCSR (`i386_mxcsr`).

// Core `g`/`G` register count (`0..56`, total `536` bytes = `1072` hex chars).
inline constexpr uint32_t kX86GdbCoreRegCount = 57U;
inline constexpr size_t kX86GdbCorePacketBytes = 536U;

// Extended segment bases (`org.gnu.gdb.i386.segments`) and system registers
// (`org.prism.x86_64.sysregs`), accessed via `p`/`P`.
inline constexpr uint32_t kX86GdbRegFsBase = 57U;
inline constexpr uint32_t kX86GdbRegGsBase = 58U;
inline constexpr uint32_t kX86GdbRegSysBase = 59U;
inline constexpr uint32_t kX86GdbRegKernelGsBase = 59U;
inline constexpr uint32_t kX86GdbRegCr0 = 60U;
inline constexpr uint32_t kX86GdbRegCr2 = 61U;
inline constexpr uint32_t kX86GdbRegCr3 = 62U;
inline constexpr uint32_t kX86GdbRegCr4 = 63U;
inline constexpr uint32_t kX86GdbRegCr8 = 64U;
inline constexpr uint32_t kX86GdbRegEfer = 65U;
inline constexpr uint32_t kX86GdbRegStar = 66U;
inline constexpr uint32_t kX86GdbRegLstar = 67U;
inline constexpr uint32_t kX86GdbRegSfmask = 68U;
inline constexpr uint32_t kX86GdbRegApicBase = 69U;
inline constexpr uint32_t kX86GdbRegTsc = 70U;
inline constexpr uint32_t kX86GdbRegSysCount = 12U;
inline constexpr uint32_t kX86GdbTotalRegCount = 71U;

// Returns the 5-document GDB Target Description XML map (`target.xml`,
// `64bit-core.xml`, `64bit-sse.xml`, `64bit-segments.xml`, `x86_64-sysregs.xml`).
std::unordered_map<std::string, std::string> BuildX86GdbTargetXmlMap();

// Returns the serialized byte width of core register `regnum` (`0..56`) in
// `g`/`G` packets, or `0` if `regnum >= kX86GdbCoreRegCount`.
size_t X86GdbCoreRegByteSize(uint32_t regnum) noexcept;

// Reads x86_64 GDB register `regnum` (`0..70`) in little-endian byte order.
bool ReadX86GdbReg(const CpuContext& ctx, const X86SysRegBank& sysregs, const X86RuntimeEnv& env,
                   uint32_t regnum, std::vector<uint8_t>& out);

// Writes x86_64 GDB register `regnum` (`0..70`) from little-endian `data`,
// preserving architectural invariants (RFLAGS reserved bit 1, MXCSR valid mask,
// segment descriptor caches, MSR/CR validation, TLB and JIT cache coherence).
bool WriteX86GdbReg(CpuContext& ctx, X86SysRegBank& sysregs, X86Mmu& mmu, uint32_t regnum,
                    std::span<const uint8_t> data);

}  // namespace prism
