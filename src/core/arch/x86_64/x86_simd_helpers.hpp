#pragma once

// =============================================================================
// core/arch/x86_64/x86_simd_helpers.hpp — x86_64 MMX, SSE-SSE4.2 & x87 Helpers
// =============================================================================
//
// C-ABI execution helpers and argument-packing codecs for x86_64 floating-point,
// MMX, SSE..SSE4.2 SIMD, FXSAVE/FXRSTOR, x87, CRC32C, and CLTS instructions.
//
// Every helper conforms to Prism's uniform 5-parameter C-ABI signature
// (`HelperFn`):
//   `uint64_t fn(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) noexcept`
//
// Architectural invariants:
//   - `XMM0..15` live in `CpuState::fpr[0..15]` (lo) and `vreg_hi[0..15]` (hi).
//   - `MM0..7` physically alias `X86FpuState::st_phys[0..7].mant`; MMX writes
//     force `TOP = 0`, `ftw_abridged = 0xFF`, and `sign_exp = 0xFFFF`.
//   - Legacy 16-byte `m128` memory operands and `FXSAVE`/`FXRSTOR` enforce
//     16-byte alignment (`#GP(0)`) after canonical-address validation.
//   - All memory loads precede architectural mutation; unmasked `#XM` and `#MF`
//     faults leave destination registers untouched.
// =============================================================================

#include <cstdint>

#include "core/cpu/cpu_state.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// XMM / MMX Memory Transfer Ops (`HelperX86LoadXmm` / `HelperX86StoreXmm`)
// -----------------------------------------------------------------------------

enum class X86XmmMemOp : uint8_t {
  FULL128 = 0,           // 16B full XMM load/store (`MOVAPS`/`APD`/`UPS`/`UPD`/`DQA`/`DQU`).
  LO64_ZERO_HI = 1,      // 8B load zeroing `dst[127:64]`, or 8B low-qword store (`MOVQ`/`MOVSD`).
  LO64_PRESERVE_HI = 2,  // 8B load preserving `dst[127:64]` (`MOVLPS`/`MOVLPD`).
  HI64_PRESERVE_LO = 3,  // 8B load/store on `dst[127:64]` preserving low qword (`MOVHPS`/`MOVHPD`).
  LO32_ZERO_HI = 4,      // 4B load zero-extending to 128b, or 4B low-dword store (`MOVSS`/`MOVD`).
  MM64 = 5,              // 8B MMX load/store aliasing `st_phys[reg].mant`.
  MM32 = 6,              // 4B MMX load (zero-ext to 64b) / store (`MOVD mm, m32`).
  MOVDDUP_64 = 7,        // 8B load duplicating qword to both lanes (`MOVDDUP`).
};

// `a1`: [3:0] X86XmmMemOp, [7:4] reg (0..15), [8] align16, [9] is_ss_seg, [31:16] insns.
constexpr uint64_t PackX86XmmMemArg(X86XmmMemOp op, uint8_t reg, bool align16, bool is_ss_seg,
                                    uint16_t insns) noexcept {
  return (static_cast<uint64_t>(op) & 0xFULL) | ((static_cast<uint64_t>(reg) & 0xFULL) << 4) |
         (align16 ? (uint64_t{1} << 8) : 0ULL) | (is_ss_seg ? (uint64_t{1} << 9) : 0ULL) |
         (static_cast<uint64_t>(insns) << 16);
}

// -----------------------------------------------------------------------------
// Scalar & Packed SSE / SSE2 / SSE3 / SSE4.1 FP Ops (`HelperX86SseFpExec`)
// -----------------------------------------------------------------------------

enum class X86SseFpOp : uint8_t {
  // Arithmetic (`SS` / `SD` preserve upper dst lanes; `PS` / `PD` require 16B m128 align).
  ADD_SS = 0,
  ADD_SD = 1,
  ADD_PS = 2,
  ADD_PD = 3,
  SUB_SS = 4,
  SUB_SD = 5,
  SUB_PS = 6,
  SUB_PD = 7,
  MUL_SS = 8,
  MUL_SD = 9,
  MUL_PS = 10,
  MUL_PD = 11,
  DIV_SS = 12,
  DIV_SD = 13,
  DIV_PS = 14,
  DIV_PD = 15,
  MIN_SS = 16,
  MIN_SD = 17,
  MIN_PS = 18,
  MIN_PD = 19,
  MAX_SS = 20,
  MAX_SD = 21,
  MAX_PS = 22,
  MAX_PD = 23,
  SQRT_SS = 24,
  SQRT_SD = 25,
  SQRT_PS = 26,
  SQRT_PD = 27,
  RCP_SS = 28,
  RCP_PS = 29,
  RSQRT_SS = 30,
  RSQRT_PS = 31,

  // SSE3 horizontal / alternating ops (16B m128 align).
  ADDSUB_PS = 32,
  ADDSUB_PD = 33,
  HADD_PS = 34,
  HADD_PD = 35,
  HSUB_PS = 36,
  HSUB_PD = 37,

  // SSE4.1 rounding & dot-product ops.
  ROUND_SS = 38,
  ROUND_SD = 39,
  ROUND_PS = 40,
  ROUND_PD = 41,
  DP_PS = 42,
  DP_PD = 43,

  // Compares (`CMP*` uses `imm8 & 7`; `COMI*`/`UCOMI*` write `RFLAGS` and set `EFLAGS`).
  CMP_SS = 44,
  CMP_SD = 45,
  CMP_PS = 46,
  CMP_PD = 47,
  COMISS = 48,
  UCOMISS = 49,
  COMISD = 50,
  UCOMISD = 51,

  // Precision, integer, and MMX conversions.
  CVTSS2SD = 52,
  CVTSD2SS = 53,
  CVTPS2PD = 54,
  CVTPD2PS = 55,
  CVTSI2SS = 56,
  CVTSI2SD = 57,
  CVTSS2SI = 58,
  CVTSD2SI = 59,
  CVTTSS2SI = 60,
  CVTTSD2SI = 61,
  CVTDQ2PS = 62,
  CVTPS2DQ = 63,
  CVTTPS2DQ = 64,
  CVTDQ2PD = 65,
  CVTPD2DQ = 66,
  CVTTPD2DQ = 67,
  CVTPI2PS = 68,
  CVTPS2PI = 69,
  CVTTPS2PI = 70,
  CVTPI2PD = 71,
  CVTPD2PI = 72,
  CVTTPD2PI = 73,

  // SSE3 lane-duplicating moves.
  MOVSLDUP = 74,
  MOVSHDUP = 75,
  MOVDDUP = 76,
};

// `a0`: [7:0] X86SseFpOp, [11:8] dst, [15:12] src, [23:16] imm8,
//       [24] is_mem, [25] is_ss_seg, [26] is_64_gpr.
constexpr uint64_t PackX86SseFpArg(X86SseFpOp op, uint8_t dst, uint8_t src, uint8_t imm8,
                                   bool is_mem, bool is_ss_seg, bool is_64_gpr) noexcept {
  return (static_cast<uint64_t>(op) & 0xFFULL) | ((static_cast<uint64_t>(dst) & 0xFULL) << 8) |
         ((static_cast<uint64_t>(src) & 0xFULL) << 12) |
         ((static_cast<uint64_t>(imm8) & 0xFFULL) << 16) | (is_mem ? (uint64_t{1} << 24) : 0ULL) |
         (is_ss_seg ? (uint64_t{1} << 25) : 0ULL) | (is_64_gpr ? (uint64_t{1} << 26) : 0ULL);
}

// -----------------------------------------------------------------------------
// MMX & SSE2 / SSSE3 / SSE4.1 / SSE4.2 Packed Integer Ops (`HelperX86SimdIntExec`)
// -----------------------------------------------------------------------------

enum class X86SimdIntOp : uint8_t {
  // Packed add / subtract (wrapping and saturating).
  PADDB = 0,
  PADDW = 1,
  PADDD = 2,
  PADDQ = 3,
  PADDSB = 4,
  PADDSW = 5,
  PADDUSB = 6,
  PADDUSW = 7,
  PSUBB = 8,
  PSUBW = 9,
  PSUBD = 10,
  PSUBQ = 11,
  PSUBSB = 12,
  PSUBSW = 13,
  PSUBUSB = 14,
  PSUBUSW = 15,

  // Multiplies, averages, SAD, horizontal min.
  PMULLW = 16,
  PMULHW = 17,
  PMULHUW = 18,
  PMULUDQ = 19,
  PMULDQ = 20,
  PMULLD = 21,
  PMADDWD = 22,
  PMADDUBSW = 23,
  PMULHRSW = 24,
  PAVGB = 25,
  PAVGW = 26,
  PSADBW = 27,
  MPSADBW = 28,
  PHMINPOSUW = 29,

  // Packed min / max.
  PMINUB = 30,
  PMINSW = 31,
  PMINSB = 32,
  PMINSD = 33,
  PMINUW = 34,
  PMINUD = 35,
  PMAXUB = 36,
  PMAXSW = 37,
  PMAXSB = 38,
  PMAXSD = 39,
  PMAXUW = 40,
  PMAXUD = 41,

  // SSSE3 horizontal ALU, sign, and absolute value.
  PHADDW = 42,
  PHADDD = 43,
  PHADDSW = 44,
  PHSUBW = 45,
  PHSUBD = 46,
  PHSUBSW = 47,
  PSIGNB = 48,
  PSIGNW = 49,
  PSIGND = 50,
  PABSB = 51,
  PABSW = 52,
  PABSD = 53,

  // Bitwise ops (MMX and memory-operand XMM forms).
  PAND = 54,
  PANDN = 55,
  POR = 56,
  PXOR = 57,

  // Packed element and byte shifts (`*_IMM` takes count from `imm8`).
  PSLLW = 58,
  PSLLD = 59,
  PSLLQ = 60,
  PSLLW_IMM = 61,
  PSLLD_IMM = 62,
  PSLLQ_IMM = 63,
  PSRLW = 64,
  PSRLD = 65,
  PSRLQ = 66,
  PSRLW_IMM = 67,
  PSRLD_IMM = 68,
  PSRLQ_IMM = 69,
  PSRAW = 70,
  PSRAD = 71,
  PSRAW_IMM = 72,
  PSRAD_IMM = 73,
  PSLLDQ = 74,
  PSRLDQ = 75,

  // Compares, masks, and `PTEST`.
  PCMPEQB = 76,
  PCMPEQW = 77,
  PCMPEQD = 78,
  PCMPEQQ = 79,
  PCMPGTB = 80,
  PCMPGTW = 81,
  PCMPGTD = 82,
  PCMPGTQ = 83,
  PMOVMSKB = 84,
  MOVMSKPS = 85,
  MOVMSKPD = 86,
  PTEST = 87,

  // Floating-point lane shuffles / unpacks / half moves.
  UNPCKLPS = 88,
  UNPCKHPS = 89,
  UNPCKLPD = 90,
  UNPCKHPD = 91,
  SHUFPS = 92,
  SHUFPD = 93,
  MOVHLPS = 94,
  MOVLHPS = 95,

  // Integer unpacks, packs, shuffles, and align.
  PUNPCKLBW = 96,
  PUNPCKLWD = 97,
  PUNPCKLDQ = 98,
  PUNPCKLQDQ = 99,
  PUNPCKHBW = 100,
  PUNPCKHWD = 101,
  PUNPCKHDQ = 102,
  PUNPCKHQDQ = 103,
  PACKSSWB = 104,
  PACKSSDW = 105,
  PACKUSWB = 106,
  PACKUSDW = 107,
  PSHUFD = 108,
  PSHUFHW = 109,
  PSHUFLW = 110,
  PSHUFW = 111,
  PSHUFB = 112,
  PALIGNR = 113,

  // SSE4.1 blends (`*V*` implicitly read mask register `XMM0`).
  BLENDPS = 114,
  BLENDPD = 115,
  BLENDVPS = 116,
  BLENDVPD = 117,
  PBLENDVB = 118,
  PBLENDW = 119,

  // SSE4.1 sign / zero extensions (narrower `m16`/`m32`/`m64` loads, no 16B align).
  PMOVSXBW = 120,
  PMOVSXBD = 121,
  PMOVSXBQ = 122,
  PMOVSXWD = 123,
  PMOVSXWQ = 124,
  PMOVSXDQ = 125,
  PMOVZXBW = 126,
  PMOVZXBD = 127,
  PMOVZXBQ = 128,
  PMOVZXWD = 129,
  PMOVZXWQ = 130,
  PMOVZXDQ = 131,

  // Element insert / extract (narrower memory operands, no 16B align).
  PINSRB = 132,
  PINSRW = 133,
  PINSRD = 134,
  PINSRQ = 135,
  PEXTRB = 136,
  PEXTRW = 137,
  PEXTRD = 138,
  PEXTRQ = 139,
  INSERTPS = 140,
  EXTRACTPS = 141,

  // MMX <-> XMM moves and masked non-temporal stores (`ea` in `a1`).
  MOVQ2DQ = 142,
  MOVDQ2Q = 143,
  MASKMOVQ = 144,
  MASKMOVDQU = 145,

  // SSE4.2 string / text processing (`dst` = src1, `src` = src2/m128, writes `XMM0`/`RCX`+flags).
  PCMPESTRM = 146,
  PCMPESTRI = 147,
  PCMPISTRM = 148,
  PCMPISTRI = 149,
};

// `a0`: [7:0] X86SimdIntOp, [11:8] dst, [15:12] src, [23:16] imm8,
//       [24] is_mmx, [25] is_mem, [26] is_ss_seg, [27] is_64_gpr.
constexpr uint64_t PackX86SimdIntArg(X86SimdIntOp op, uint8_t dst, uint8_t src, uint8_t imm8,
                                     bool is_mmx, bool is_mem, bool is_ss_seg,
                                     bool is_64_gpr) noexcept {
  return (static_cast<uint64_t>(op) & 0xFFULL) | ((static_cast<uint64_t>(dst) & 0xFULL) << 8) |
         ((static_cast<uint64_t>(src) & 0xFULL) << 12) |
         ((static_cast<uint64_t>(imm8) & 0xFFULL) << 16) | (is_mmx ? (uint64_t{1} << 24) : 0ULL) |
         (is_mem ? (uint64_t{1} << 25) : 0ULL) | (is_ss_seg ? (uint64_t{1} << 26) : 0ULL) |
         (is_64_gpr ? (uint64_t{1} << 27) : 0ULL);
}

// -----------------------------------------------------------------------------
// x87 (`D8..DF`), `FWAIT`, and `EMMS` (`HelperX86X87Exec`)
// -----------------------------------------------------------------------------

enum class X86X87Op : uint8_t {
  FWAIT = 0,
  EMMS = 1,

  FLD_MEM = 2,      // `mem_size` in {4, 8, 10}.
  FLD_REG = 3,      // `subop_or_reg` = ST(i).
  FILD_MEM = 4,     // `mem_size` in {2, 4, 8}.
  FBLD_MEM = 5,     // `mem_size` = 10.
  FLD_CONST = 6,    // `subop_or_reg` = X87Const.

  FST_MEM = 7,      // `mem_size` in {4, 8}.
  FSTP_MEM = 8,     // `mem_size` in {4, 8, 10}.
  FST_REG = 9,      // `subop_or_reg` = ST(i).
  FSTP_REG = 10,    // `subop_or_reg` = ST(i).
  FIST_MEM = 11,    // `mem_size` in {2, 4}.
  FISTP_MEM = 12,   // `mem_size` in {2, 4, 8}.
  FISTTP_MEM = 13,  // `mem_size` in {2, 4, 8} (SSE3 truncating int store).
  FBSTP_MEM = 14,   // `mem_size` = 10.

  FXCH = 15,        // `subop_or_reg` = ST(i).
  ARITH_MEM = 16,   // `subop_or_reg` = X87ArithOp, `mem_size` in {4, 8}.
  ARITH_INT = 17,   // `subop_or_reg` = X87ArithOp, `mem_size` in {2, 4}.
  ARITH_REG = 18,   // `subop_or_reg` = X87ArithOp, `mem_size` = PackX87RegArithSub().

  FSQRT = 19,
  FCHS = 20,
  FABS = 21,
  FRNDINT = 22,
  FPREM = 23,
  FPREM1 = 24,
  FSCALE = 25,
  FXTRACT = 26,

  FCOM_MEM = 27,    // `mem_size` in {4, 8}; `subop_or_reg` = pop_count (0/1).
  FICOM_MEM = 28,   // `mem_size` in {2, 4}; `subop_or_reg` = pop_count (0/1).
  FCOM_REG = 29,    // `subop_or_reg` = ST(i); `mem_size` = pop_count (0/1/2).
  FUCOM_REG = 30,   // `subop_or_reg` = ST(i); `mem_size` = pop_count (0/1/2).
  FCOMI_REG = 31,   // `subop_or_reg` = ST(i); `mem_size` = pop (0/1).
  FUCOMI_REG = 32,  // `subop_or_reg` = ST(i); `mem_size` = pop (0/1).
  FTST = 33,
  FXAM = 34,
  FCMOV = 35,  // `subop_or_reg` = ST(i); `mem_size` = cond (0..7: B,E,BE,U,NB,NE,NBE,NU).

  FSIN = 36,
  FCOS = 37,
  FSINCOS = 38,
  FPTAN = 39,
  FPATAN = 40,
  FYL2X = 41,
  FYL2XP1 = 42,
  F2XM1 = 43,

  FNINIT = 44,
  FLDCW = 45,       // `mem_size` = 2.
  FNSTCW = 46,      // `mem_size` = 2.
  FNSTSW_MEM = 47,  // `mem_size` = 2.
  FNSTSW_AX = 48,   // Writes `AX` (low 16 bits of `RAX`).
  FNCLEX = 49,
  FFREE = 50,       // `subop_or_reg` = ST(i); `mem_size` = pop (0/1 for FFREEP).
  FDECSTP = 51,
  FINCSTP = 52,
  FNSAVE = 53,   // `mem_size` = 108.
  FRSTOR = 54,   // `mem_size` = 108.
  FNSTENV = 55,  // `mem_size` = 28.
  FLDENV = 56,   // `mem_size` = 28.
};

// Packs `(dst_st, src_st, pop)` into the 8-bit `mem_size` field of `X86X87Op::ARITH_REG`.
constexpr uint8_t PackX87RegArithSub(uint8_t dst_st, uint8_t src_st, bool pop) noexcept {
  return static_cast<uint8_t>((dst_st & 7U) | ((src_st & 7U) << 3) | (pop ? 0x40U : 0U));
}

// `a0`: [7:0] X86X87Op, [11:8] subop_or_reg, [19:12] mem_size,
//       [20] is_ss_seg, [21] check_pending_mf, [32:22] fop (11-bit x87 opcode).
constexpr uint64_t PackX86X87Arg(X86X87Op op, uint8_t subop_or_reg, uint8_t mem_size,
                                 bool is_ss_seg, bool check_pending_mf,
                                 uint16_t fop = 0U) noexcept {
  return (static_cast<uint64_t>(op) & 0xFFULL) |
         ((static_cast<uint64_t>(subop_or_reg) & 0xFULL) << 8) |
         ((static_cast<uint64_t>(mem_size) & 0xFFULL) << 12) |
         (is_ss_seg ? (uint64_t{1} << 20) : 0ULL) |
         (check_pending_mf ? (uint64_t{1} << 21) : 0ULL) |
         ((static_cast<uint64_t>(fop) & 0x07FFULL) << 22);
}

// -----------------------------------------------------------------------------
// `FXSAVE` / `FXRSTOR` / `LDMXCSR` / `STMXCSR` (`HelperX86FxsaveFxrstor`)
// -----------------------------------------------------------------------------

enum class X86FxStateOp : uint8_t {
  FXSAVE = 0,
  FXRSTOR = 1,
  LDMXCSR = 2,
  STMXCSR = 3,
};

// `a0`: [3:0] X86FxStateOp, [4] is_64 (FXSAVE64/FXRSTOR64), [5] is_ss_seg.
constexpr uint64_t PackX86FxStateArg(X86FxStateOp op, bool is_64, bool is_ss_seg) noexcept {
  return (static_cast<uint64_t>(op) & 0xFULL) | (is_64 ? (uint64_t{1} << 4) : 0ULL) |
         (is_ss_seg ? (uint64_t{1} << 5) : 0ULL);
}

// -----------------------------------------------------------------------------
// Direct C-ABI Helper Declarations (all follow `HelperFn`)
// -----------------------------------------------------------------------------

// `a0 = vaddr, a1 = PackX86XmmMemArg(...), a2 = pc, a3 = unused -> 0`
uint64_t HelperX86LoadXmm(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                          uint64_t unused) noexcept;
// `a0 = vaddr, a1 = PackX86XmmMemArg(...), a2 = pc, a3 = unused -> 0`
uint64_t HelperX86StoreXmm(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t unused) noexcept;

// `a0 = PackX86SseFpArg(...), a1 = ea_or_unused, a2 = pc, a3 = insns -> 0`
uint64_t HelperX86SseFpExec(CpuState* cpu, uint64_t packed, uint64_t ea, uint64_t pc,
                            uint64_t insns) noexcept;

// `a0 = PackX86SimdIntArg(...), a1 = ea_or_unused, a2 = pc, a3 = insns -> 0`
uint64_t HelperX86SimdIntExec(CpuState* cpu, uint64_t packed, uint64_t ea, uint64_t pc,
                              uint64_t insns) noexcept;

// `a0 = PackX86X87Arg(...), a1 = ea_or_unused, a2 = pc, a3 = insns -> 0`
uint64_t HelperX86X87Exec(CpuState* cpu, uint64_t packed, uint64_t ea, uint64_t pc,
                          uint64_t insns) noexcept;

// `a0 = PackX86FxStateArg(...), a1 = vaddr, a2 = pc, a3 = insns -> 0`
uint64_t HelperX86FxsaveFxrstor(CpuState* cpu, uint64_t packed, uint64_t vaddr, uint64_t pc,
                                uint64_t insns) noexcept;

// `a0 = acc, a1 = data, a2 = bytes (1/2/4/8), a3 = unused -> zero-ext 32-bit CRC32C`
uint64_t HelperX86Crc32(CpuState* cpu, uint64_t acc, uint64_t data, uint64_t bytes,
                        uint64_t unused) noexcept;

// `a0 = pc, a1 = insns, a2..a3 = unused -> 0` (CPL 0; clears `CR0.TS`)
uint64_t HelperX86Clts(CpuState* cpu, uint64_t pc, uint64_t insns, uint64_t unused1,
                       uint64_t unused2) noexcept;

}  // namespace prism
