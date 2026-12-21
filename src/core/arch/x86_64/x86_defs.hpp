#pragma once

// =============================================================================
// core/arch/x86_64/x86_defs.hpp — x86_64 Architectural Constants & Hot Slots
// =============================================================================
//
// Defines the foundational x86_64 architectural types, bitfields, MSR addresses,
// exception vectors, lazy-condition-code operators, and Translation Block
// specialization flags in Layer 0 (`core`):
//   - `X86Gpr` / `X86Seg` / `X86ExecMode`: canonical hardware GPR indices
//     (`RAX = 0` .. `R15 = 15`), segment selectors (`ES = 0` .. `GS = 5`),
//     and execution modes (`LONG_64`, `PROT_32`, `REAL_16`).
//   - `x86_slot::*` & `X86*` inline accessors: x86_64 slot assignments into the
//     arch-neutral `CpuState::arch_u64` hot register bank (`0..7`).
//   - `X86CcOp`: lazy RFLAGS condition-code evaluator operations.
//   - `X86Exception`: architectural x86 exception vector numbers (`#DE`..`#XM`).
//   - `kX86Rflags*`, `kX86Cr0*`, `kX86Cr4*`, `kX86Efer*`, `kX86Msr*`,
//     `kX86DefaultRflags`, `kX86DefaultMxcsr`: Intel SDM / AMD APM bitmasks,
//     MSR indices, and reset values.
//   - `IsCanonicalX86Addr`: 48-bit canonical virtual address sign-extension check.
//   - `PackX86TrapCode` / `UnpackX86Trap*` / `MakeX86Exception`: shared
//     `TrapCause` encoding for `X86Mmu` and `X86Trap`.
//   - `X86TbSpecFlags`: packed 32-bit `TbKey::flags` specialization word
//     with universal `straddle` at bit 31 (`kTbSpecFlagStraddle`).
// =============================================================================

#include <cstdint>

#include "core/cpu/cpu_state.hpp"
#include "core/types.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// x86_64 Architectural Register & Execution Mode Encodings
// -----------------------------------------------------------------------------

// Hardware GPR index encoding matching ModR/M `reg`/`rm` + REX.{R,B} (`0..15`).
enum class X86Gpr : uint8_t {
  RAX = 0,
  RCX = 1,
  RDX = 2,
  RBX = 3,
  RSP = 4,
  RBP = 5,
  RSI = 6,
  RDI = 7,
  R8 = 8,
  R9 = 9,
  R10 = 10,
  R11 = 11,
  R12 = 12,
  R13 = 13,
  R14 = 14,
  R15 = 15,
};

// Hardware segment register encoding matching ModR/M `sreg` (`0..5`).
enum class X86Seg : uint8_t {
  ES = 0,
  CS = 1,
  SS = 2,
  DS = 3,
  FS = 4,
  GS = 5,
};

// Effective x86_64 execution mode driving decode width and address-size defaults.
enum class X86ExecMode : uint8_t {
  LONG_64 = 0,  // IA-32e 64-bit mode (`EFER.LMA == 1 && CS.L == 1`).
  PROT_32 = 1,  // 32-bit protected mode or compatibility mode (`CS.D == 1`).
  REAL_16 = 2,  // 16-bit real/protected code segment (`!LMA && !PE` or `CS.D == 0`).
};

// -----------------------------------------------------------------------------
// x86_64 hot-slot mapping into `CpuState::arch_u64[kNumArchHotU64]`
// -----------------------------------------------------------------------------

namespace x86_slot {

inline constexpr uint8_t kCcOp = 0;    // Active `X86CcOp` lazy-flags operation tag.
inline constexpr uint8_t kCcDst = 1;   // Lazy condition-code destination operand/result.
inline constexpr uint8_t kCcSrc = 2;   // Lazy condition-code first source operand.
inline constexpr uint8_t kCcSrc2 = 3;  // Lazy condition-code second source / carry-in.
inline constexpr uint8_t kRflags = 4;  // Materialized `RFLAGS` (system + non-lazy flags).
inline constexpr uint8_t kFsBase = 5;  // Active `FS` segment base (`MSR_FS_BASE`).
inline constexpr uint8_t kGsBase = 6;  // Active `GS` segment base (`MSR_GS_BASE`).
inline constexpr uint8_t kMxcsr = 7;   // SSE/AVX SIMD control and status register (`MXCSR`).

static_assert(kCcOp < kNumArchHotU64 && kCcDst < kNumArchHotU64 && kCcSrc < kNumArchHotU64 &&
                  kCcSrc2 < kNumArchHotU64 && kRflags < kNumArchHotU64 &&
                  kFsBase < kNumArchHotU64 && kGsBase < kNumArchHotU64 && kMxcsr < kNumArchHotU64,
              "x86_64 hot slots must fit within CpuState::arch_u64");

}  // namespace x86_slot

// Typed inline accessors for x86_64 registers stored in `CpuState::arch_u64`.
inline constexpr uint64_t& X86CcOpSlot(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcOp];
}
inline constexpr const uint64_t& X86CcOpSlot(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcOp];
}
inline constexpr uint64_t& X86CcDst(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcDst];
}
inline constexpr const uint64_t& X86CcDst(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcDst];
}
inline constexpr uint64_t& X86CcSrc(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcSrc];
}
inline constexpr const uint64_t& X86CcSrc(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcSrc];
}
inline constexpr uint64_t& X86CcSrc2(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcSrc2];
}
inline constexpr const uint64_t& X86CcSrc2(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kCcSrc2];
}
inline constexpr uint64_t& X86Rflags(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kRflags];
}
inline constexpr const uint64_t& X86Rflags(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kRflags];
}
inline constexpr uint64_t& X86FsBase(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kFsBase];
}
inline constexpr const uint64_t& X86FsBase(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kFsBase];
}
inline constexpr uint64_t& X86GsBase(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kGsBase];
}
inline constexpr const uint64_t& X86GsBase(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kGsBase];
}
inline constexpr uint64_t& X86Mxcsr(CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kMxcsr];
}
inline constexpr const uint64_t& X86Mxcsr(const CpuState& cpu) noexcept {
  return cpu.arch_u64[x86_slot::kMxcsr];
}

// -----------------------------------------------------------------------------
// Lazy Condition-Code Evaluator Operation Tags (`x86_slot::kCcOp`)
// -----------------------------------------------------------------------------

enum class X86CcOp : uint8_t {
  EFLAGS = 0,  // Arithmetic flags already materialized in `x86_slot::kRflags`.

  ADD8 = 1,
  ADD16 = 2,
  ADD32 = 3,
  ADD64 = 4,

  SUB8 = 5,
  SUB16 = 6,
  SUB32 = 7,
  SUB64 = 8,

  LOGIC8 = 9,
  LOGIC16 = 10,
  LOGIC32 = 11,
  LOGIC64 = 12,

  INC8 = 13,
  INC16 = 14,
  INC32 = 15,
  INC64 = 16,

  DEC8 = 17,
  DEC16 = 18,
  DEC32 = 19,
  DEC64 = 20,

  SHL8 = 21,
  SHL16 = 22,
  SHL32 = 23,
  SHL64 = 24,

  SHR8 = 25,
  SHR16 = 26,
  SHR32 = 27,
  SHR64 = 28,

  SAR8 = 29,
  SAR16 = 30,
  SAR32 = 31,
  SAR64 = 32,

  ADC32 = 33,
  ADC64 = 34,

  SBB32 = 35,
  SBB64 = 36,
};

// -----------------------------------------------------------------------------
// Architectural x86_64 Exception Vectors (Intel SDM Vol. 3A Table 6-1)
// -----------------------------------------------------------------------------

enum class X86Exception : uint8_t {
  DE = 0,   // #DE: Divide Error.
  DB = 1,   // #DB: Debug Exception.
  NMI = 2,  // Non-Maskable Interrupt.
  BP = 3,   // #BP: Breakpoint (`INT3`).
  OF = 4,   // #OF: Overflow (`INTO`).
  BR = 5,   // #BR: BOUND Range Exceeded.
  UD = 6,   // #UD: Invalid Opcode.
  NM = 7,   // #NM: Device Not Available (no math coprocessor).
  DF = 8,   // #DF: Double Fault.
  CSO = 9,  // Coprocessor Segment Overrun (reserved).
  TS = 10,  // #TS: Invalid TSS.
  NP = 11,  // #NP: Segment Not Present.
  SS = 12,  // #SS: Stack-Segment Fault.
  GP = 13,  // #GP: General Protection Fault.
  PF = 14,  // #PF: Page Fault.
  // Vector 15 is reserved by Intel.
  MF = 16,  // #MF: x87 FPU Floating-Point Error.
  AC = 17,  // #AC: Alignment Check.
  MC = 18,  // #MC: Machine Check.
  XM = 19,  // #XM (#XF): SIMD Floating-Point Exception.
};

// -----------------------------------------------------------------------------
// RFLAGS Bit Layout (Intel SDM Vol. 1 §3.4.3)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kX86RflagsCf = uint64_t{1} << 0;         // Carry Flag.
inline constexpr uint64_t kX86RflagsReserved1 = uint64_t{1} << 1;  // Reserved, always 1.
inline constexpr uint64_t kX86RflagsPf = uint64_t{1} << 2;         // Parity Flag.
inline constexpr uint64_t kX86RflagsAf = uint64_t{1} << 4;         // Auxiliary Carry Flag.
inline constexpr uint64_t kX86RflagsZf = uint64_t{1} << 6;         // Zero Flag.
inline constexpr uint64_t kX86RflagsSf = uint64_t{1} << 7;         // Sign Flag.
inline constexpr uint64_t kX86RflagsTf = uint64_t{1} << 8;         // Trap Flag (single-step).
inline constexpr uint64_t kX86RflagsIf = uint64_t{1} << 9;         // Interrupt Enable Flag.
inline constexpr uint64_t kX86RflagsDf = uint64_t{1} << 10;        // Direction Flag.
inline constexpr uint64_t kX86RflagsOf = uint64_t{1} << 11;        // Overflow Flag.
inline constexpr uint64_t kX86RflagsIoplShift = 12U;               // I/O Privilege Level shift.
inline constexpr uint64_t kX86RflagsIoplMask = uint64_t{3} << 12;  // IOPL[13:12].
inline constexpr uint64_t kX86RflagsNt = uint64_t{1} << 14;        // Nested Task.
inline constexpr uint64_t kX86RflagsRf = uint64_t{1} << 16;        // Resume Flag.
inline constexpr uint64_t kX86RflagsVm = uint64_t{1} << 17;        // Virtual-8086 Mode.
inline constexpr uint64_t kX86RflagsAc = uint64_t{1} << 18;        // Alignment Check / SMAP.
inline constexpr uint64_t kX86RflagsId = uint64_t{1} << 21;        // CPUID Identification Flag.

inline constexpr uint64_t kX86RflagsArithMask =
    kX86RflagsCf | kX86RflagsPf | kX86RflagsAf | kX86RflagsZf | kX86RflagsSf | kX86RflagsOf;

// Architectural RFLAGS bits preserved by materialization (bit 1 is always forced
// to 1; reserved bits 3, 5, 15, and [63:22] are cleared).
inline constexpr uint64_t kX86RflagsValidMask =
    kX86RflagsArithMask | kX86RflagsReserved1 | kX86RflagsTf | kX86RflagsIf | kX86RflagsDf |
    kX86RflagsIoplMask | kX86RflagsNt | kX86RflagsRf | kX86RflagsVm | kX86RflagsAc | kX86RflagsId;

inline constexpr uint64_t kX86DefaultRflags = 0x2ULL;    // Bit 1 reserved-1 on reset.
inline constexpr uint64_t kX86DefaultMxcsr = 0x1F80ULL;  // Mask bits [12:7], round-to-nearest.

// -----------------------------------------------------------------------------
// MXCSR Bit Layout (Intel SDM Vol. 1 §10.2.3)
// -----------------------------------------------------------------------------

inline constexpr uint32_t kX86MxcsrIe = uint32_t{1} << 0;       // Invalid Operation Flag.
inline constexpr uint32_t kX86MxcsrDe = uint32_t{1} << 1;       // Denormal Flag.
inline constexpr uint32_t kX86MxcsrZe = uint32_t{1} << 2;       // Divide-by-Zero Flag.
inline constexpr uint32_t kX86MxcsrOe = uint32_t{1} << 3;       // Overflow Flag.
inline constexpr uint32_t kX86MxcsrUe = uint32_t{1} << 4;       // Underflow Flag.
inline constexpr uint32_t kX86MxcsrPe = uint32_t{1} << 5;       // Precision Flag.
inline constexpr uint32_t kX86MxcsrExcMask = 0x3FU;             // Sticky exception flags [5:0].
inline constexpr uint32_t kX86MxcsrDaz = uint32_t{1} << 6;      // Denormals Are Zeros.
inline constexpr uint32_t kX86MxcsrIm = uint32_t{1} << 7;       // Invalid Operation Mask.
inline constexpr uint32_t kX86MxcsrDm = uint32_t{1} << 8;       // Denormal Operation Mask.
inline constexpr uint32_t kX86MxcsrZm = uint32_t{1} << 9;       // Divide-by-Zero Mask.
inline constexpr uint32_t kX86MxcsrOm = uint32_t{1} << 10;      // Overflow Mask.
inline constexpr uint32_t kX86MxcsrUm = uint32_t{1} << 11;      // Underflow Mask.
inline constexpr uint32_t kX86MxcsrPm = uint32_t{1} << 12;      // Precision Mask.
inline constexpr uint32_t kX86MxcsrMaskAll = 0x1F80U;           // Exception mask bits [12:7].
inline constexpr uint32_t kX86MxcsrRcShift = 13U;               // Rounding Control shift.
inline constexpr uint32_t kX86MxcsrRcMask = uint32_t{3} << 13;  // RC[14:13].
inline constexpr uint32_t kX86MxcsrFtz = uint32_t{1} << 15;     // Flush To Zero.
inline constexpr uint32_t kX86MxcsrValidMask = 0xFFFFU;         // Implemented bits [15:0].

// -----------------------------------------------------------------------------
// x87 FPU Control & Status Word Bit Layouts (Intel SDM Vol. 1 §§8.1.3, 8.1.5)
// -----------------------------------------------------------------------------

inline constexpr uint16_t kX86DefaultFcw = 0x037FU;            // All masked, PC=64b, RC=RN.
inline constexpr uint16_t kX86FcwIm = uint16_t{1} << 0;        // Invalid Operation Mask.
inline constexpr uint16_t kX86FcwExcMask = 0x003FU;            // IM..PM mask bits [5:0].
inline constexpr uint16_t kX86FcwPcShift = 8U;                 // Precision Control shift.
inline constexpr uint16_t kX86FcwPcMask = uint16_t{3} << 8;    // PC[9:8].
inline constexpr uint16_t kX86FcwRcShift = 10U;                // Rounding Control shift.
inline constexpr uint16_t kX86FcwRcMask = uint16_t{3} << 10;   // RC[11:10].

inline constexpr uint16_t kX86FswIe = uint16_t{1} << 0;        // Invalid Operation Flag.
inline constexpr uint16_t kX86FswDe = uint16_t{1} << 1;        // Denormalized Operand Flag.
inline constexpr uint16_t kX86FswZe = uint16_t{1} << 2;        // Zero Divide Flag.
inline constexpr uint16_t kX86FswOe = uint16_t{1} << 3;        // Overflow Flag.
inline constexpr uint16_t kX86FswUe = uint16_t{1} << 4;        // Underflow Flag.
inline constexpr uint16_t kX86FswPe = uint16_t{1} << 5;        // Precision Flag.
inline constexpr uint16_t kX86FswExcMask = 0x003FU;            // Sticky exception flags [5:0].
inline constexpr uint16_t kX86FswSf = uint16_t{1} << 6;        // Stack Fault.
inline constexpr uint16_t kX86FswEs = uint16_t{1} << 7;        // Exception Summary Status.
inline constexpr uint16_t kX86FswC0 = uint16_t{1} << 8;        // Condition Code 0.
inline constexpr uint16_t kX86FswC1 = uint16_t{1} << 9;        // Condition Code 1.
inline constexpr uint16_t kX86FswC2 = uint16_t{1} << 10;       // Condition Code 2.
inline constexpr uint16_t kX86FswTopShift = 11U;               // Top of Stack Pointer shift.
inline constexpr uint16_t kX86FswTopMask = uint16_t{7} << 11;  // TOP[13:11].
inline constexpr uint16_t kX86FswC3 = uint16_t{1} << 14;       // Condition Code 3.
inline constexpr uint16_t kX86FswBusy = uint16_t{1} << 15;     // FPU Busy (mirrors ES).

// -----------------------------------------------------------------------------
// Control Registers CR0 / CR4 & Extended Feature Enable MSR (EFER)
// -----------------------------------------------------------------------------

// CR0 bitmasks (Intel SDM Vol. 3A §2.5).
inline constexpr uint64_t kX86Cr0Pe = uint64_t{1} << 0;   // Protection Enable.
inline constexpr uint64_t kX86Cr0Mp = uint64_t{1} << 1;   // Monitor Coprocessor.
inline constexpr uint64_t kX86Cr0Em = uint64_t{1} << 2;   // Emulation.
inline constexpr uint64_t kX86Cr0Ts = uint64_t{1} << 3;   // Task Switched.
inline constexpr uint64_t kX86Cr0Et = uint64_t{1} << 4;   // Extension Type.
inline constexpr uint64_t kX86Cr0Ne = uint64_t{1} << 5;   // Numeric Error.
inline constexpr uint64_t kX86Cr0Wp = uint64_t{1} << 16;  // Write Protect.
inline constexpr uint64_t kX86Cr0Am = uint64_t{1} << 18;  // Alignment Mask.
inline constexpr uint64_t kX86Cr0Nw = uint64_t{1} << 29;  // Not Write-through.
inline constexpr uint64_t kX86Cr0Cd = uint64_t{1} << 30;  // Cache Disable.
inline constexpr uint64_t kX86Cr0Pg = uint64_t{1} << 31;  // Paging.

// CR4 bitmasks (Intel SDM Vol. 3A §2.5).
inline constexpr uint64_t kX86Cr4De = uint64_t{1} << 3;           // Debugging Extensions.
inline constexpr uint64_t kX86Cr4Pse = uint64_t{1} << 4;          // Page Size Extension.
inline constexpr uint64_t kX86Cr4Pae = uint64_t{1} << 5;          // Physical Address Extension.
inline constexpr uint64_t kX86Cr4Mce = uint64_t{1} << 6;          // Machine Check Enable.
inline constexpr uint64_t kX86Cr4Pge = uint64_t{1} << 7;          // Page Global Enable.
inline constexpr uint64_t kX86Cr4Osfxsr = uint64_t{1} << 9;       // OS Support for FXSAVE/FXRSTOR.
inline constexpr uint64_t kX86Cr4Osxmmexcpt = uint64_t{1} << 10;  // OS Unmasked SIMD FP Exceptions.
inline constexpr uint64_t kX86Cr4Fsgsbase = uint64_t{1} << 16;    // Enable RDFSBASE/WRFSBASE etc.
inline constexpr uint64_t kX86Cr4Pcide = uint64_t{1} << 17;       // PCID-Enable.
inline constexpr uint64_t kX86Cr4Smep = uint64_t{1} << 20;        // Supervisor Mode Execution Prev.
inline constexpr uint64_t kX86Cr4Smap = uint64_t{1} << 21;        // Supervisor Mode Access Prev.

// IA32_EFER bitmasks (Intel SDM Vol. 3A §2.2.1).
inline constexpr uint64_t kX86EferSce = uint64_t{1} << 0;   // System Call Extensions.
inline constexpr uint64_t kX86EferLme = uint64_t{1} << 8;   // Long Mode Enable.
inline constexpr uint64_t kX86EferLma = uint64_t{1} << 10;  // Long Mode Active.
inline constexpr uint64_t kX86EferNxe = uint64_t{1} << 11;  // No-Execute Enable.

// -----------------------------------------------------------------------------
// Model-Specific Register (MSR) Addresses (Intel SDM Vol. 4)
// -----------------------------------------------------------------------------

inline constexpr uint32_t kX86MsrPlatformId = 0x0000'0017U;    // IA32_PLATFORM_ID (RO).
inline constexpr uint32_t kX86MsrApicBase = 0x0000'001BU;      // IA32_APIC_BASE.
inline constexpr uint32_t kX86MsrTscAdjust = 0x0000'003BU;     // IA32_TSC_ADJUST.
inline constexpr uint32_t kX86MsrBiosSignId = 0x0000'008BU;    // IA32_BIOS_SIGN_ID (ucode rev).
inline constexpr uint32_t kX86MsrMtrrCap = 0x0000'00FEU;       // IA32_MTRRCAP.
inline constexpr uint32_t kX86MsrSysenterCs = 0x0000'0174U;    // IA32_SYSENTER_CS.
inline constexpr uint32_t kX86MsrSysenterEsp = 0x0000'0175U;   // IA32_SYSENTER_ESP.
inline constexpr uint32_t kX86MsrSysenterEip = 0x0000'0176U;   // IA32_SYSENTER_EIP.
inline constexpr uint32_t kX86MsrMiscEnable = 0x0000'01A0U;    // IA32_MISC_ENABLE.
inline constexpr uint32_t kX86MsrDebugCtl = 0x0000'01D9U;      // IA32_DEBUGCTL.
inline constexpr uint32_t kX86MsrPat = 0x0000'0277U;           // IA32_PAT.
inline constexpr uint32_t kX86MsrMtrrDefType = 0x0000'02FFU;   // IA32_MTRR_DEF_TYPE.
inline constexpr uint32_t kX86MsrTscDeadline = 0x0000'06E0U;   // IA32_TSC_DEADLINE.
inline constexpr uint32_t kX86MsrEfer = 0xC000'0080U;          // IA32_EFER.
inline constexpr uint32_t kX86MsrStar = 0xC000'0081U;          // IA32_STAR.
inline constexpr uint32_t kX86MsrLstar = 0xC000'0082U;         // IA32_LSTAR.
inline constexpr uint32_t kX86MsrCstar = 0xC000'0083U;         // IA32_CSTAR.
inline constexpr uint32_t kX86MsrSfmask = 0xC000'0084U;        // IA32_FMASK / SFMASK.
inline constexpr uint32_t kX86MsrFsBase = 0xC000'0100U;        // IA32_FS_BASE.
inline constexpr uint32_t kX86MsrGsBase = 0xC000'0101U;        // IA32_GS_BASE.
inline constexpr uint32_t kX86MsrKernelGsBase = 0xC000'0102U;  // IA32_KERNEL_GS_BASE.
inline constexpr uint32_t kX86MsrTscAux = 0xC000'0103U;        // IA32_TSC_AUX.

// -----------------------------------------------------------------------------
// Canonical 48-Bit Virtual Address Check
// -----------------------------------------------------------------------------

// Arch-specific `mem_flags` bits carried in `IrInst::imm` / `PackMemArg[31:24]`.
inline constexpr uint8_t kX86MemFlagSsSeg = uint8_t{1} << 0;  // SS-segment access (`#SS(0)`).

// Returns `true` iff `addr` is a 48-bit canonical address (bits [63:48] equal
// the sign extension of bit 47).
constexpr bool IsCanonicalX86Addr(uint64_t addr) noexcept {
  return (static_cast<int64_t>(addr << 16) >> 16) == static_cast<int64_t>(addr);
}

// -----------------------------------------------------------------------------
// Trap Packing Helpers (`TrapCause::code` / `TrapCause::tval`)
// -----------------------------------------------------------------------------
//
// Packed 64-bit `TrapCause::code` layout shared by `X86Mmu` and `X86Trap` so
// both components agree on vector/error-code encoding without circular headers:
//   - Bits [7:0]   (`vector`):         x86 exception or interrupt vector (`0..255`).
//   - Bit  8       (`has_error_code`): 1 when hardware pushes an error code.
//   - Bits [63:32] (`error_code`):     32-bit architectural error code (e.g., `#PF`).

inline constexpr uint64_t kX86TrapVectorMask = 0xFFULL;
inline constexpr uint64_t kX86TrapHasErrorBit = uint64_t{1} << 8;
inline constexpr uint32_t kX86TrapErrorShift = 32U;

constexpr uint64_t PackX86TrapCode(uint8_t vector, bool has_error_code,
                                   uint32_t error_code = 0U) noexcept {
  return static_cast<uint64_t>(vector) | (has_error_code ? kX86TrapHasErrorBit : 0ULL) |
         (static_cast<uint64_t>(error_code) << kX86TrapErrorShift);
}

constexpr uint8_t UnpackX86TrapVector(uint64_t code) noexcept {
  return static_cast<uint8_t>(code & kX86TrapVectorMask);
}

constexpr bool UnpackX86TrapHasErrorCode(uint64_t code) noexcept {
  return (code & kX86TrapHasErrorBit) != 0ULL;
}

constexpr uint32_t UnpackX86TrapErrorCode(uint64_t code) noexcept {
  return static_cast<uint32_t>((code >> kX86TrapErrorShift) & 0xFFFF'FFFFULL);
}

constexpr TrapCause MakeX86Exception(X86Exception vec, bool has_err = false, uint32_t err = 0U,
                                     Addr cr2 = 0ULL) noexcept {
  return TrapCause::RawException(PackX86TrapCode(static_cast<uint8_t>(vec), has_err, err), cr2);
}

// -----------------------------------------------------------------------------
// Translation Block Specialization Flags (`TbKey::flags`)
// -----------------------------------------------------------------------------
//
// Packed 32-bit key layout:
//   - Bit 0       (`cpl`):         Effective 1-bit privilege (`0` = ring 0, `1` = user/CPL3).
//   - Bits 2:1    (`mode`):        `X86ExecMode` (`0=LONG_64`, `1=PROT_32`, `2=REAL_16`).
//   - Bit 3       (`pg`):          Paging active (`CR0.PG == 1`).
//   - Bit 4       (`sse_en`):      SSE instructions enabled (`!CR0.EM && CR4.OSFXSR`).
//   - Bit 5       (`fsgsbase_en`): `RDFSBASE`/`WRGSBASE` enabled (`CR4.FSGSBASE == 1`).
//   - Bit 6       (`pcrel`):       VA-page-independent TB encoding (`cpu.pc_page_base`).
//   - Bit 7       (`fp_ts`):       Task Switched (`CR0.TS == 1`).
//   - Bit 8       (`fp_em`):       FPU Emulation (`CR0.EM == 1`).
//   - Bit 9       (`fp_mp`):       Monitor Coprocessor (`CR0.MP == 1`).
//   - Bit 10      (`osfxsr`):      OS FXSAVE/FXRSTOR support (`CR4.OSFXSR == 1`).
//   - Bits 23:16  (`isa_profile`): Board-assigned CPU feature profile (`0..255`).
//   - Bit 31      (`straddle`):    Universal `kTbSpecFlagStraddle` (page-crossing TB).
struct X86TbSpecFlags {
  uint8_t cpl = 0U;                         // 0 = supervisor (CPL0), 1 = user (CPL3).
  X86ExecMode mode = X86ExecMode::LONG_64;  // Active x86 decode mode.
  bool pg = false;                          // Paging active (`CR0.PG`).
  bool sse_en = false;                      // SSE enabled (`!CR0.EM && CR4.OSFXSR`).
  bool fsgsbase_en = false;                 // `CR4.FSGSBASE` enabled.
  bool pcrel = false;                       // VA-page-independent TB encoding.
  uint8_t isa_profile = 0U;                 // Board-assigned CPU profile (`0..255`).
  bool straddle = false;                    // Page-straddling TB (universal bit 31).
  // Appended after `straddle` to keep existing C++20 designated initializers valid.
  bool fp_ts = false;   // Bit 7: `CR0.TS == 1`.
  bool fp_em = false;   // Bit 8: `CR0.EM == 1`.
  bool fp_mp = false;   // Bit 9: `CR0.MP == 1`.
  bool osfxsr = false;  // Bit 10: `CR4.OSFXSR == 1`.

  static constexpr uint32_t kCplShift = 0U;
  static constexpr uint32_t kCplMask = uint32_t{1} << kCplShift;
  static constexpr uint32_t kModeShift = 1U;
  static constexpr uint32_t kModeMask = uint32_t{3} << kModeShift;
  static constexpr uint32_t kPgMask = uint32_t{1} << 3;
  static constexpr uint32_t kSseEnMask = uint32_t{1} << 4;
  static constexpr uint32_t kFsgsbaseEnMask = uint32_t{1} << 5;
  static constexpr uint32_t kPcrelMask = uint32_t{1} << 6;
  static constexpr uint32_t kFpTsMask = uint32_t{1} << 7;
  static constexpr uint32_t kFpEmMask = uint32_t{1} << 8;
  static constexpr uint32_t kFpMpMask = uint32_t{1} << 9;
  static constexpr uint32_t kOsfxsrMask = uint32_t{1} << 10;
  static constexpr uint32_t kIsaProfileShift = 16U;
  static constexpr uint32_t kIsaProfileMask = uint32_t{0xFF} << kIsaProfileShift;
  static constexpr uint32_t kStraddleMask = kTbSpecFlagStraddle;

  // Compile-time invariants: all specialization fields must be pairwise disjoint
  // and `straddle` must occupy universal bit 31 (`kTbSpecFlagStraddle`).
  static_assert((uint64_t{kCplMask} + kModeMask + kPgMask + kSseEnMask + kFsgsbaseEnMask +
                 kPcrelMask + kFpTsMask + kFpEmMask + kFpMpMask + kOsfxsrMask + kIsaProfileMask +
                 kStraddleMask) == (uint64_t{kCplMask} | kModeMask | kPgMask | kSseEnMask |
                                    kFsgsbaseEnMask | kPcrelMask | kFpTsMask | kFpEmMask |
                                    kFpMpMask | kOsfxsrMask | kIsaProfileMask | kStraddleMask),
                "X86TbSpecFlags bitfields must not overlap");
  static_assert(kStraddleMask == kTbSpecFlagStraddle,
                "X86TbSpecFlags::straddle must align with kTbSpecFlagStraddle");

  constexpr bool operator==(const X86TbSpecFlags&) const noexcept = default;

  constexpr uint32_t Pack() const noexcept {
    return ((static_cast<uint32_t>(cpl) << kCplShift) & kCplMask) |
           ((static_cast<uint32_t>(mode) << kModeShift) & kModeMask) | (pg ? kPgMask : 0U) |
           (sse_en ? kSseEnMask : 0U) | (fsgsbase_en ? kFsgsbaseEnMask : 0U) |
           (pcrel ? kPcrelMask : 0U) | (fp_ts ? kFpTsMask : 0U) | (fp_em ? kFpEmMask : 0U) |
           (fp_mp ? kFpMpMask : 0U) | (osfxsr ? kOsfxsrMask : 0U) |
           ((static_cast<uint32_t>(isa_profile) << kIsaProfileShift) & kIsaProfileMask) |
           (straddle ? kStraddleMask : 0U);
  }

  static constexpr X86TbSpecFlags Unpack(uint32_t bits) noexcept {
    X86TbSpecFlags f{};
    f.cpl = static_cast<uint8_t>((bits & kCplMask) >> kCplShift);
    f.mode = static_cast<X86ExecMode>((bits & kModeMask) >> kModeShift);
    f.pg = (bits & kPgMask) != 0U;
    f.sse_en = (bits & kSseEnMask) != 0U;
    f.fsgsbase_en = (bits & kFsgsbaseEnMask) != 0U;
    f.pcrel = (bits & kPcrelMask) != 0U;
    f.fp_ts = (bits & kFpTsMask) != 0U;
    f.fp_em = (bits & kFpEmMask) != 0U;
    f.fp_mp = (bits & kFpMpMask) != 0U;
    f.osfxsr = (bits & kOsfxsrMask) != 0U;
    f.isa_profile = static_cast<uint8_t>((bits & kIsaProfileMask) >> kIsaProfileShift);
    f.straddle = (bits & kStraddleMask) != 0U;
    return f;
  }
};

}  // namespace prism
