// =============================================================================
// jit/frontend/x86_64/x86_decoder.cpp — Table-Driven x86_64 Instruction Decoder
// =============================================================================
//
// Implements `DecodeX86Insn` via four compile-time 256-entry opcode maps
// (`kMap1`, `kMap0F`, `kMap0F38`, `kMap0F3A`) and focused group decoders for
// `Grp1`..`Grp15`.
//
// Key invariants:
//   - Every byte read funnels through `ByteReader::ReadByte`, which checks
//     `pos >= kX86MaxInsnLen` (`TOO_LONG_GP`) before `pos >= max_len`
//     (`NEED_MORE_BYTES`). Thus the decoder never reads past `max_len` and
//     reports `#GP` as soon as a 16th byte would be required even when the
//     caller only supplied 15 bytes.
//   - In `LONG_64`, only a `REX` byte immediately preceding the opcode (or
//     escape byte `0x0F`) remains active; any subsequent legacy prefix clears
//     `has_rex` and all `rex_*` fields per Intel SDM Vol. 2A §2.2.1.
//   - SIB activation checks `raw_rm == 4` (not REX-extended `rm`), and
//     index suppression checks `raw_index == 4 && !rex_x` so `R12` remains a
//     valid scaled index when `REX.X == 1`.
// =============================================================================

#include "jit/frontend/x86_64/x86_decoder.hpp"

#include <array>

namespace prism {
namespace {

// -----------------------------------------------------------------------------
// Compact `constexpr` Opcode Map Entry Schema
// -----------------------------------------------------------------------------

enum class OpSizeRule : uint8_t {
  NONE = 0,          // Implicit width; leaves `op_size` at 0 (or 8 for fixed-64 sys ops).
  BYTE,              // Always 8-bit (`1`).
  WORD,              // Always 16-bit (`2`).
  FULL,              // Standard `v`: `LONG_64` REX.W->8 / 66->2 / else 4; 32/16 obey 66.
  DEFAULT_64_STACK,  // `LONG_64` 66->2 / else 8 (PUSH/POP/PUSHF/POPF/LEAVE).
  NO_W_64,           // `LONG_64` always 8 (near CALL/JMP/RET/Jcc/LOOP/JRCXZ).
  NO_64_FULL,        // Max 32-bit even with REX.W (IN/OUT/INS/OUTS: 66->2 / else 4).
  FORCE_64_LONG,     // `LONG_64` always 8, else 4 (MOV CR*/DR*).
};

enum class ImmRule : uint8_t {
  NONE = 0,
  IMM_8U,     // 1-byte unsigned immediate.
  IMM_8S,     // 1-byte immediate sign-extended to 64 bits.
  IMM_16,     // 2-byte unsigned immediate (RET imm16).
  IMM_Z,      // 2 bytes if `op_size == 2`, else 4 bytes (sign-extended if `op_size == 8`).
  IMM_V,      // Matches `op_size`: 2, 4, or 8 bytes (MOV r, imm).
  IMM_MOFFS,  // Matches `addr_size`: 2, 4, or 8 bytes (MOV rAX, moffs).
  REL_8,      // 1-byte signed relative offset stored in `disp`.
  REL_Z,      // 2 bytes if 16-bit non-long mode, else 4 bytes; stored in `disp`.
  PTR_FAR,    // Direct far pointer: 2B/4B offset in `imm` + 2B selector in `imm2`.
};

enum class EntryKind : uint8_t {
  INVALID = 0,
  DIRECT,          // Standard opcode entry dispatched via `op` + `form`.
  OP_REG,          // Low 3 bits of opcode + `REX.B` encode `reg` (PUSH/POP/MOV imm/BSWAP/XCHG).
  INVALID_IN_64,   // Valid in `PROT_32`/`REAL_16`, `#UD` in `LONG_64` (e.g., 06/07/0E/16/17/1E/1F).
  MOVSXD_OR_UD,    // `63`: MOVSXD in `LONG_64`, unimplemented (#UD) in non-64.
  XCHG_OR_NOP,     // `90..97`: `90` (!REX.B) -> NOP / F3 PAUSE; otherwise XCHG r, rAX.
  INC_DEC_OR_REX,  // `40..4F`: INC/DEC in `PROT_32`/`REAL_16` (unreachable as opcode in `LONG_64`).
  GRP1,            // 80..83 (82 invalid in LONG_64).
  GRP1A,           // 8F (/0 = POP).
  GRP2,            // C0/C1/D0..D3 (shifts/rotates).
  GRP3,            // F6/F7 (TEST/NOT/NEG/MUL/IMUL/DIV/IDIV).
  GRP4,            // FE (/0 = INC, /1 = DEC).
  GRP5,            // FF (/0=INC, /1=DEC, /2=CALL, /4=JMP, /6=PUSH).
  GRP6,            // 0F 00 (SLDT/STR/LLDT/LTR/VERR/VERW).
  GRP7,            // 0F 01 (SGDT/SIDT/LGDT/LIDT/INVLPG/SWAPGS/RDTSCP/CLAC/STAC).
  GRP8,            // 0F BA (BT/BTS/BTR/BTC imm8).
  GRP9,            // 0F C7 (/1 mem = CMPXCHG8B/16B).
  GRP11,           // C6/C7 (/0 = MOV r/m, imm).
  GRP15,           // 0F AE (LFENCE/MFENCE/SFENCE/CLFLUSH/CLFLUSHOPT/RD|WR{FS,GS}BASE).
  MOVBE_LOAD,      // 0F 38 F0 (no F2/F3, mem only) / F2 [66] 0F 38 F0 (CRC32 r, r/m8).
  MOVBE_STORE,     // 0F 38 F1 (no F2/F3, mem only) / F2 [66] 0F 38 F1 (CRC32 r, r/m16/32/64).
  POPCNT_F3,       // F3 0F B8.
  BSF_OR_TZCNT,    // 0F BC / F3 0F BC.
  BSR_OR_LZCNT,    // 0F BD / F3 0F BD.
  MOV_CR,          // 0F 20 / 0F 22 (mod ignored, no SIB/disp).
  MOV_DR,          // 0F 21 / 0F 23 (mod ignored, no SIB/disp).
  MOV_FROM_SREG,   // 8C.
  MOV_TO_SREG,     // 8E.
  LEA_OP,          // 8D (mem only).
  SEG_STACK_OP,    // 0F A0/A1/A8/A9 (PUSH/POP FS/GS).
  CC_OP,           // 70..7F, 0F 80..8F, 0F 40..4F, 0F 90..9F (`cc = opcode & 0x0F`).
  NO_LOCK_OP,      // Standalone op rejecting LOCK (FWAIT, CLTS).
  X87_ESC,         // D8..DF x87 escape decoder (mem + reg encodings).
  PREFETCH_OP,     // 0F 18 /0..7 hint/NOP (rejects LOCK).
  EMMS_OP,         // 0F 77 (no 66/F2/F3/LOCK).
  MOVNTI_OP,       // 0F C3 (mem only, no 66/F2/F3/LOCK).
  GRP12,           // 0F 71 (PSRLW/PSRAW/PSLLW imm8, reg only, 00/66).
  GRP13,           // 0F 72 (PSRLD/PSRAD/PSLLD imm8, reg only, 00/66).
  GRP14,           // 0F 73 (PSRLQ/PSRLDQ/PSLLQ/PSLLDQ imm8, reg only, 00/66).
  SIMD_MMX_OR_66,  // 00 (MMX, 8B) or 66 (XMM, 16B); rejects F2/F3/LOCK (`aux` flags).
  SIMD_66_ONLY,    // 66 mandatory (SSE4.1/4.2 & PUNPCK*QDQ); rejects 00/F2/F3/LOCK.
  SIMD_QUAD,       // Dispatches via `kSimdQuadTable[aux]` on mandatory prefix.
  SIMD_12,         // 0F 12: MOVLPS/MOVHLPS/MOVLPD/MOVSLDUP/MOVDDUP.
  SIMD_16,         // 0F 16: MOVHPS/MOVLHPS/MOVHPD/MOVSHDUP.
  SIMD_CVT_SI,     // 0F 2A/2C/2D: CVT*PI*/CVT*SI* (`REX.W` governs GPR side on F2/F3).
  SIMD_MOVD_LOAD,  // 0F 6E: MOVD/MOVQ mm/xmm, r/m32/64 (00/66).
  SIMD_MOVD_STORE,  // 0F 7E: MOVD/MOVQ r/m32/64, mm/xmm (00/66) or MOVQ xmm, xmm/m64 (F3).
  SIMD_D6,          // 0F D6: 66 MOVQ store, F3 MOVQ2DQ (reg), F2 MOVDQ2Q (reg).
  SIMD_PEXTR_DQ,    // 66 [REX.W] 0F 3A 16: PEXTRD/PEXTRQ r/m32/64, xmm, imm8.
  SIMD_PINSR_DQ,    // 66 [REX.W] 0F 3A 22: PINSRD/PINSRQ xmm, r/m32/64, imm8.
};

// `aux` flag bits for `SIMD_MMX_OR_66` / `SIMD_66_ONLY` table entries.
enum SimdEntryFlag : uint8_t {
  kSimdFlagNone = 0U,
  kSimdMmxSrc4 = 1U << 0,       // MMX form reads `m32` (PUNPCKL{BW,WD,DQ}).
  kSimdMemOnly = 1U << 1,       // Reject `mod == 3` with INVALID_UD.
  kSimdDstIsMem = 1U << 2,      // `dst_is_mem = out.is_mem` (RM_REG stores).
  kSimdSrc1 = 1U << 3,          // Fixed `src_size = 1`.
  kSimdSrc2 = 1U << 4,          // Fixed `src_size = 2`.
  kSimdSrc4 = 1U << 5,          // Fixed `src_size = 4`.
  kSimdSrc8 = 1U << 6,          // Fixed `src_size = 8`.
  kSimdOpMatchesSrc = 1U << 7,  // For PEXTRB/PEXTRW/EXTRACTPS: `op_size = src_size, src_size = 16`.
};

struct SimdQuadEntry {
  X86OpKind op_none;
  X86OpKind op_66;
  X86OpKind op_f3;
  X86OpKind op_f2;
  uint8_t op_sz_none;
  uint8_t op_sz_66;
  uint8_t op_sz_f3;
  uint8_t op_sz_f2;
  uint8_t src_sz_none;
  uint8_t src_sz_66;
  uint8_t src_sz_f3;
  uint8_t src_sz_f2;
  X86OperandForm form;
  uint8_t flags;  // `kSimdQuadRegOnly` / `kSimdQuadMemOnly` / `kSimdQuadDstIsMem`.
};

enum SimdQuadFlag : uint8_t {
  kSimdQuadNone = 0U,
  kSimdQuadRegOnly = 1U << 0,
  kSimdQuadMemOnly = 1U << 1,
  kSimdQuadDstIsMem = 1U << 2,
};

constexpr std::array<SimdQuadEntry, 42> kSimdQuadTable = {{
    // 0: 0F 10 (load)
    {X86OpKind::MOVUPS, X86OpKind::MOVUPD, X86OpKind::MOVSS, X86OpKind::MOVSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 1: 0F 11 (store)
    {X86OpKind::MOVUPS, X86OpKind::MOVUPD, X86OpKind::MOVSS, X86OpKind::MOVSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::RM_REG, kSimdQuadDstIsMem},
    // 2: 0F 13 (MOVLPS/MOVLPD store, mem-only)
    {X86OpKind::MOVLPS, X86OpKind::MOVLPD, X86OpKind::INVALID, X86OpKind::INVALID, 8, 8, 0, 0, 8, 8,
     0, 0, X86OperandForm::RM_REG, kSimdQuadMemOnly | kSimdQuadDstIsMem},
    // 3: 0F 14 (UNPCKLPS/PD)
    {X86OpKind::UNPCKLPS, X86OpKind::UNPCKLPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0,
     16, 16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 4: 0F 15 (UNPCKHPS/PD)
    {X86OpKind::UNPCKHPS, X86OpKind::UNPCKHPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0,
     16, 16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 5: 0F 17 (MOVHPS/MOVHPD store, mem-only)
    {X86OpKind::MOVHPS, X86OpKind::MOVHPD, X86OpKind::INVALID, X86OpKind::INVALID, 8, 8, 0, 0, 8, 8,
     0, 0, X86OperandForm::RM_REG, kSimdQuadMemOnly | kSimdQuadDstIsMem},
    // 6: 0F 28 (MOVAPS/APD load)
    {X86OpKind::MOVAPS, X86OpKind::MOVAPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16,
     16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 7: 0F 29 (MOVAPS/APD store)
    {X86OpKind::MOVAPS, X86OpKind::MOVAPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16,
     16, 0, 0, X86OperandForm::RM_REG, kSimdQuadDstIsMem},
    // 8: 0F 2B (MOVNTPS/PD, mem-only)
    {X86OpKind::MOVNTPS, X86OpKind::MOVNTPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0,
     16, 16, 0, 0, X86OperandForm::RM_REG, kSimdQuadMemOnly | kSimdQuadDstIsMem},
    // 9: 0F 2E (UCOMISS/SD)
    {X86OpKind::UCOMISS, X86OpKind::UCOMISD, X86OpKind::INVALID, X86OpKind::INVALID, 4, 8, 0, 0, 4,
     8, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 10: 0F 2F (COMISS/SD)
    {X86OpKind::COMISS, X86OpKind::COMISD, X86OpKind::INVALID, X86OpKind::INVALID, 4, 8, 0, 0, 4, 8,
     0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 11: 0F 50 (MOVMSKPS/PD, reg-only)
    {X86OpKind::MOVMSKPS, X86OpKind::MOVMSKPD, X86OpKind::INVALID, X86OpKind::INVALID, 4, 4, 0, 0,
     16, 16, 0, 0, X86OperandForm::REG_RM, kSimdQuadRegOnly},
    // 12: 0F 51 (SQRT*)
    {X86OpKind::SQRTPS, X86OpKind::SQRTPD, X86OpKind::SQRTSS, X86OpKind::SQRTSD, 16, 16, 4, 8, 16,
     16, 4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 13: 0F 52 (RSQRT*)
    {X86OpKind::RSQRTPS, X86OpKind::INVALID, X86OpKind::RSQRTSS, X86OpKind::INVALID, 16, 0, 4, 0,
     16, 0, 4, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 14: 0F 53 (RCP*)
    {X86OpKind::RCPPS, X86OpKind::INVALID, X86OpKind::RCPSS, X86OpKind::INVALID, 16, 0, 4, 0, 16, 0,
     4, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 15: 0F 54 (ANDP*)
    {X86OpKind::ANDPS, X86OpKind::ANDPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16,
     16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 16: 0F 55 (ANDNP*)
    {X86OpKind::ANDNPS, X86OpKind::ANDNPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16,
     16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 17: 0F 56 (ORP*)
    {X86OpKind::ORPS, X86OpKind::ORPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16, 16,
     0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 18: 0F 57 (XORP*)
    {X86OpKind::XORPS, X86OpKind::XORPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16,
     16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 19: 0F 58 (ADD*)
    {X86OpKind::ADDPS, X86OpKind::ADDPD, X86OpKind::ADDSS, X86OpKind::ADDSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 20: 0F 59 (MUL*)
    {X86OpKind::MULPS, X86OpKind::MULPD, X86OpKind::MULSS, X86OpKind::MULSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 21: 0F 5A (CVTPS2PD/PD2PS/SS2SD/SD2SS)
    {X86OpKind::CVTPS2PD, X86OpKind::CVTPD2PS, X86OpKind::CVTSS2SD, X86OpKind::CVTSD2SS, 16, 16, 8,
     4, 8, 16, 4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 22: 0F 5B (CVTDQ2PS/PS2DQ/TTPS2DQ)
    {X86OpKind::CVTDQ2PS, X86OpKind::CVTPS2DQ, X86OpKind::CVTTPS2DQ, X86OpKind::INVALID, 16, 16, 16,
     0, 16, 16, 16, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 23: 0F 5C (SUB*)
    {X86OpKind::SUBPS, X86OpKind::SUBPD, X86OpKind::SUBSS, X86OpKind::SUBSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 24: 0F 5D (MIN*)
    {X86OpKind::MINPS, X86OpKind::MINPD, X86OpKind::MINSS, X86OpKind::MINSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 25: 0F 5E (DIV*)
    {X86OpKind::DIVPS, X86OpKind::DIVPD, X86OpKind::DIVSS, X86OpKind::DIVSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 26: 0F 5F (MAX*)
    {X86OpKind::MAXPS, X86OpKind::MAXPD, X86OpKind::MAXSS, X86OpKind::MAXSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 27: 0F 6F (MOVQ/MOVDQA/MOVDQU load)
    {X86OpKind::MOVQ, X86OpKind::MOVDQA, X86OpKind::MOVDQU, X86OpKind::INVALID, 8, 16, 16, 0, 8, 16,
     16, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 28: 0F 70 (PSHUF{W,D,HW,LW}, imm8)
    {X86OpKind::PSHUFW, X86OpKind::PSHUFD, X86OpKind::PSHUFHW, X86OpKind::PSHUFLW, 8, 16, 16, 16, 8,
     16, 16, 16, X86OperandForm::REG_RM, kSimdQuadNone},
    // 29: 0F 7C (HADDPD/HADDPS)
    {X86OpKind::INVALID, X86OpKind::HADDPD, X86OpKind::INVALID, X86OpKind::HADDPS, 0, 16, 0, 16, 0,
     16, 0, 16, X86OperandForm::REG_RM, kSimdQuadNone},
    // 30: 0F 7D (HSUBPD/HSUBPS)
    {X86OpKind::INVALID, X86OpKind::HSUBPD, X86OpKind::INVALID, X86OpKind::HSUBPS, 0, 16, 0, 16, 0,
     16, 0, 16, X86OperandForm::REG_RM, kSimdQuadNone},
    // 31: 0F 7F (MOVQ/MOVDQA/MOVDQU store)
    {X86OpKind::MOVQ, X86OpKind::MOVDQA, X86OpKind::MOVDQU, X86OpKind::INVALID, 8, 16, 16, 0, 8, 16,
     16, 0, X86OperandForm::RM_REG, kSimdQuadDstIsMem},
    // 32: 0F C2 (CMP{PS,PD,SS,SD}, imm8)
    {X86OpKind::CMPPS, X86OpKind::CMPPD, X86OpKind::CMPSS, X86OpKind::CMPSD, 16, 16, 4, 8, 16, 16,
     4, 8, X86OperandForm::REG_RM, kSimdQuadNone},
    // 33: 0F C4 (PINSRW, imm8)
    {X86OpKind::PINSRW, X86OpKind::PINSRW, X86OpKind::INVALID, X86OpKind::INVALID, 8, 16, 0, 0, 2,
     2, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 34: 0F C5 (PEXTRW, reg-only, imm8)
    {X86OpKind::PEXTRW, X86OpKind::PEXTRW, X86OpKind::INVALID, X86OpKind::INVALID, 4, 4, 0, 0, 8,
     16, 0, 0, X86OperandForm::REG_RM, kSimdQuadRegOnly},
    // 35: 0F C6 (SHUF{PS,PD}, imm8)
    {X86OpKind::SHUFPS, X86OpKind::SHUFPD, X86OpKind::INVALID, X86OpKind::INVALID, 16, 16, 0, 0, 16,
     16, 0, 0, X86OperandForm::REG_RM, kSimdQuadNone},
    // 36: 0F D0 (ADDSUB{PD,PS})
    {X86OpKind::INVALID, X86OpKind::ADDSUBPD, X86OpKind::INVALID, X86OpKind::ADDSUBPS, 0, 16, 0, 16,
     0, 16, 0, 16, X86OperandForm::REG_RM, kSimdQuadNone},
    // 37: 0F D7 (PMOVMSKB, reg-only)
    {X86OpKind::PMOVMSKB, X86OpKind::PMOVMSKB, X86OpKind::INVALID, X86OpKind::INVALID, 4, 4, 0, 0,
     8, 16, 0, 0, X86OperandForm::REG_RM, kSimdQuadRegOnly},
    // 38: 0F E6 (CVTTPD2DQ/CVTDQ2PD/CVTPD2DQ)
    {X86OpKind::INVALID, X86OpKind::CVTTPD2DQ, X86OpKind::CVTDQ2PD, X86OpKind::CVTPD2DQ, 0, 16, 16,
     16, 0, 16, 8, 16, X86OperandForm::REG_RM, kSimdQuadNone},
    // 39: 0F E7 (MOVNTQ/MOVNTDQ, mem-only)
    {X86OpKind::MOVNTQ, X86OpKind::MOVNTDQ, X86OpKind::INVALID, X86OpKind::INVALID, 8, 16, 0, 0, 8,
     16, 0, 0, X86OperandForm::RM_REG, kSimdQuadMemOnly | kSimdQuadDstIsMem},
    // 40: 0F F0 (LDDQU, mem-only, F2)
    {X86OpKind::INVALID, X86OpKind::INVALID, X86OpKind::INVALID, X86OpKind::LDDQU, 0, 0, 0, 16, 0,
     0, 0, 16, X86OperandForm::REG_RM, kSimdQuadMemOnly},
    // 41: 0F F7 (MASKMOVQ/MASKMOVDQU, reg-only)
    {X86OpKind::MASKMOVQ, X86OpKind::MASKMOVDQU, X86OpKind::INVALID, X86OpKind::INVALID, 8, 16, 0,
     0, 8, 16, 0, 0, X86OperandForm::REG_RM, kSimdQuadRegOnly},
}};

struct OpcodeEntry {
  EntryKind kind = EntryKind::INVALID;
  X86OpKind op = X86OpKind::INVALID;
  X86OperandForm form = X86OperandForm::NONE;
  OpSizeRule size = OpSizeRule::NONE;
  ImmRule imm = ImmRule::NONE;
  bool has_modrm = false;
  bool dst_is_mem = false;
  uint8_t src_size_fixed = 0U;  // Non-zero overrides `src_size` (MOVZX/MOVSX/LAR/LSL).
  uint8_t aux = 0U;             // Group variant or segment register index.
};

using OpcodeTable = std::array<OpcodeEntry, 256>;

constexpr OpcodeEntry Direct(X86OpKind op, X86OperandForm form = X86OperandForm::NONE,
                             OpSizeRule size = OpSizeRule::NONE, ImmRule imm = ImmRule::NONE,
                             bool has_modrm = false, bool dst_is_mem = false,
                             uint8_t src_size_fixed = 0U) noexcept {
  return OpcodeEntry{EntryKind::DIRECT, op,         form,           size, imm,
                     has_modrm,         dst_is_mem, src_size_fixed, 0U};
}

constexpr OpcodeEntry OpReg(X86OpKind op, X86OperandForm form, OpSizeRule size,
                            ImmRule imm = ImmRule::NONE) noexcept {
  return OpcodeEntry{EntryKind::OP_REG, op, form, size, imm, false, false, 0U, 0U};
}

constexpr OpcodeEntry CcEntry(X86OpKind op, X86OperandForm form, OpSizeRule size,
                              ImmRule imm = ImmRule::NONE, bool has_modrm = false,
                              bool dst_is_mem = false) noexcept {
  return OpcodeEntry{EntryKind::CC_OP, op, form, size, imm, has_modrm, dst_is_mem, 0U, 0U};
}

constexpr OpcodeEntry Grp(EntryKind kind, OpSizeRule size = OpSizeRule::NONE,
                          ImmRule imm = ImmRule::NONE, uint8_t aux = 0U) noexcept {
  return OpcodeEntry{kind, X86OpKind::INVALID, X86OperandForm::NONE, size, imm, true, false, 0U,
                     aux};
}

constexpr OpcodeEntry SimdMmx66(X86OpKind op, ImmRule imm = ImmRule::NONE,
                                uint8_t flags = kSimdFlagNone) noexcept {
  return OpcodeEntry{EntryKind::SIMD_MMX_OR_66,
                     op,
                     X86OperandForm::REG_RM,
                     OpSizeRule::NONE,
                     imm,
                     true,
                     false,
                     0U,
                     flags};
}

constexpr OpcodeEntry Simd66(X86OpKind op, X86OperandForm form = X86OperandForm::REG_RM,
                             ImmRule imm = ImmRule::NONE, uint8_t flags = kSimdFlagNone) noexcept {
  return OpcodeEntry{
      EntryKind::SIMD_66_ONLY, op, form, OpSizeRule::NONE, imm, true, false, 0U, flags};
}

constexpr OpcodeEntry SimdQuad(uint8_t table_idx, ImmRule imm = ImmRule::NONE) noexcept {
  return OpcodeEntry{EntryKind::SIMD_QUAD,
                     X86OpKind::INVALID,
                     X86OperandForm::NONE,
                     OpSizeRule::NONE,
                     imm,
                     true,
                     false,
                     0U,
                     table_idx};
}

// -----------------------------------------------------------------------------
// Compile-Time 4-Map Opcode Tables (`kMap1`, `kMap0F`, `kMap0F38`, `kMap0F3A`)
// -----------------------------------------------------------------------------

consteval OpcodeTable BuildMap1() {
  OpcodeTable t{};

  // 00..3F: Standard 8-ALU grid (ADD, OR, ADC, SBB, AND, SUB, XOR, CMP).
  constexpr std::array<X86OpKind, 8> kAlu = {
      X86OpKind::ADD, X86OpKind::OR,  X86OpKind::ADC, X86OpKind::SBB,
      X86OpKind::AND, X86OpKind::SUB, X86OpKind::XOR, X86OpKind::CMP,
  };
  for (size_t i = 0; i < 8; ++i) {
    const size_t base = i * 8U;
    const X86OpKind op = kAlu[i];
    const bool writes_dst = (op != X86OpKind::CMP);
    t[base + 0] =
        Direct(op, X86OperandForm::RM_REG, OpSizeRule::BYTE, ImmRule::NONE, true, writes_dst);
    t[base + 1] =
        Direct(op, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, writes_dst);
    t[base + 2] = Direct(op, X86OperandForm::REG_RM, OpSizeRule::BYTE, ImmRule::NONE, true, false);
    t[base + 3] = Direct(op, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true, false);
    t[base + 4] = Direct(op, X86OperandForm::REG_IMM, OpSizeRule::BYTE, ImmRule::IMM_8U);
    t[base + 5] = Direct(op, X86OperandForm::REG_IMM, OpSizeRule::FULL, ImmRule::IMM_Z);
  }

  // Legacy segment PUSH/POP opcodes (valid only in 16/32-bit modes, `#UD` in LONG_64).
  t[0x06] = {EntryKind::INVALID_IN_64,
             X86OpKind::PUSH_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::ES)};
  t[0x07] = {EntryKind::INVALID_IN_64,
             X86OpKind::POP_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::ES)};
  t[0x0E] = {EntryKind::INVALID_IN_64,
             X86OpKind::PUSH_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::CS)};
  t[0x16] = {EntryKind::INVALID_IN_64,
             X86OpKind::PUSH_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::SS)};
  t[0x17] = {EntryKind::INVALID_IN_64,
             X86OpKind::POP_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::SS)};
  t[0x1E] = {EntryKind::INVALID_IN_64,
             X86OpKind::PUSH_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::DS)};
  t[0x1F] = {EntryKind::INVALID_IN_64,
             X86OpKind::POP_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::DS)};

  // 40..4F: INC/DEC in 32/16-bit modes (consumed as REX prefixes in LONG_64).
  for (size_t i = 0; i < 8; ++i) {
    t[0x40 + i] = {EntryKind::INC_DEC_OR_REX, X86OpKind::INC, X86OperandForm::REG_ONLY,
                   OpSizeRule::FULL};
    t[0x48 + i] = {EntryKind::INC_DEC_OR_REX, X86OpKind::DEC, X86OperandForm::REG_ONLY,
                   OpSizeRule::FULL};
  }

  // 50..5F: PUSH/POP r.
  for (size_t i = 0; i < 8; ++i) {
    t[0x50 + i] = OpReg(X86OpKind::PUSH, X86OperandForm::REG_ONLY, OpSizeRule::DEFAULT_64_STACK);
    t[0x58 + i] = OpReg(X86OpKind::POP, X86OperandForm::REG_ONLY, OpSizeRule::DEFAULT_64_STACK);
  }

  // 63..6F: MOVSXD, PUSH imm, IMUL imm, INS/OUTS.
  t[0x63] = {EntryKind::MOVSXD_OR_UD, X86OpKind::MOVSXD, X86OperandForm::REG_RM,
             OpSizeRule::FULL,        ImmRule::NONE,     true};
  t[0x68] = Direct(X86OpKind::PUSH, X86OperandForm::IMM_ONLY, OpSizeRule::DEFAULT_64_STACK,
                   ImmRule::IMM_Z);
  t[0x69] =
      Direct(X86OpKind::IMUL, X86OperandForm::REG_RM_IMM, OpSizeRule::FULL, ImmRule::IMM_Z, true);
  t[0x6A] = Direct(X86OpKind::PUSH, X86OperandForm::IMM_ONLY, OpSizeRule::DEFAULT_64_STACK,
                   ImmRule::IMM_8S);
  t[0x6B] =
      Direct(X86OpKind::IMUL, X86OperandForm::REG_RM_IMM, OpSizeRule::FULL, ImmRule::IMM_8S, true);
  t[0x6C] = Direct(X86OpKind::INS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0x6D] = Direct(X86OpKind::INS, X86OperandForm::STRING, OpSizeRule::NO_64_FULL);
  t[0x6E] = Direct(X86OpKind::OUTS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0x6F] = Direct(X86OpKind::OUTS, X86OperandForm::STRING, OpSizeRule::NO_64_FULL);

  // 70..7F: Short Jcc rel8.
  for (size_t i = 0; i < 16; ++i) {
    t[0x70 + i] =
        CcEntry(X86OpKind::JCC, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_8);
  }

  // 80..8F: Grp1, TEST, XCHG, MOV, LEA, Grp1A.
  t[0x80] = Grp(EntryKind::GRP1, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0x81] = Grp(EntryKind::GRP1, OpSizeRule::FULL, ImmRule::IMM_Z);
  t[0x82] = Grp(EntryKind::GRP1, OpSizeRule::BYTE, ImmRule::IMM_8U, 1U);  // Invalid in LONG_64.
  t[0x83] = Grp(EntryKind::GRP1, OpSizeRule::FULL, ImmRule::IMM_8S);
  t[0x84] = Direct(X86OpKind::TEST, X86OperandForm::RM_REG, OpSizeRule::BYTE, ImmRule::NONE, true);
  t[0x85] = Direct(X86OpKind::TEST, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true);
  t[0x86] =
      Direct(X86OpKind::XCHG, X86OperandForm::RM_REG, OpSizeRule::BYTE, ImmRule::NONE, true, true);
  t[0x87] =
      Direct(X86OpKind::XCHG, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, true);
  t[0x88] =
      Direct(X86OpKind::MOV, X86OperandForm::RM_REG, OpSizeRule::BYTE, ImmRule::NONE, true, true);
  t[0x89] =
      Direct(X86OpKind::MOV, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, true);
  t[0x8A] = Direct(X86OpKind::MOV, X86OperandForm::REG_RM, OpSizeRule::BYTE, ImmRule::NONE, true);
  t[0x8B] = Direct(X86OpKind::MOV, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true);
  t[0x8C] = Grp(EntryKind::MOV_FROM_SREG, OpSizeRule::FULL);
  t[0x8D] = Grp(EntryKind::LEA_OP, OpSizeRule::FULL);
  t[0x8E] = Grp(EntryKind::MOV_TO_SREG, OpSizeRule::WORD);
  t[0x8F] = Grp(EntryKind::GRP1A, OpSizeRule::DEFAULT_64_STACK);

  // 90..9F: NOP/PAUSE/XCHG, CBW..CDQE, CWD..CQO, PUSHF/POPF, SAHF/LAHF.
  for (size_t i = 0; i < 8; ++i) {
    t[0x90 + i] = {EntryKind::XCHG_OR_NOP, X86OpKind::XCHG, X86OperandForm::TWO_REGS,
                   OpSizeRule::FULL};
  }
  t[0x98] = Direct(X86OpKind::CBW_CWDE_CDQE, X86OperandForm::NONE, OpSizeRule::FULL);
  t[0x99] = Direct(X86OpKind::CWD_CDQ_CQO, X86OperandForm::NONE, OpSizeRule::FULL);
  t[0x9A] = {EntryKind::INVALID_IN_64,
             X86OpKind::CALL_FAR,
             X86OperandForm::FAR_PTR,
             OpSizeRule::FULL,
             ImmRule::PTR_FAR,
             false,
             false,
             0U,
             0U};
  t[0x9B] = {EntryKind::NO_LOCK_OP, X86OpKind::FWAIT, X86OperandForm::NONE, OpSizeRule::NONE};
  t[0x9C] = Direct(X86OpKind::PUSHF, X86OperandForm::NONE, OpSizeRule::DEFAULT_64_STACK);
  t[0x9D] = Direct(X86OpKind::POPF, X86OperandForm::NONE, OpSizeRule::DEFAULT_64_STACK);
  t[0x9E] = Direct(X86OpKind::SAHF, X86OperandForm::NONE, OpSizeRule::BYTE);
  t[0x9F] = Direct(X86OpKind::LAHF, X86OperandForm::NONE, OpSizeRule::BYTE);

  // A0..AF: MOV moffs, string ops, TEST acc, imm.
  t[0xA0] =
      Direct(X86OpKind::MOV, X86OperandForm::MOFFS_TO_ACC, OpSizeRule::BYTE, ImmRule::IMM_MOFFS);
  t[0xA1] =
      Direct(X86OpKind::MOV, X86OperandForm::MOFFS_TO_ACC, OpSizeRule::FULL, ImmRule::IMM_MOFFS);
  t[0xA2] = Direct(X86OpKind::MOV, X86OperandForm::ACC_TO_MOFFS, OpSizeRule::BYTE,
                   ImmRule::IMM_MOFFS, false, true);
  t[0xA3] = Direct(X86OpKind::MOV, X86OperandForm::ACC_TO_MOFFS, OpSizeRule::FULL,
                   ImmRule::IMM_MOFFS, false, true);
  t[0xA4] = Direct(X86OpKind::MOVS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0xA5] = Direct(X86OpKind::MOVS, X86OperandForm::STRING, OpSizeRule::FULL);
  t[0xA6] = Direct(X86OpKind::CMPS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0xA7] = Direct(X86OpKind::CMPS, X86OperandForm::STRING, OpSizeRule::FULL);
  t[0xA8] = Direct(X86OpKind::TEST, X86OperandForm::REG_IMM, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0xA9] = Direct(X86OpKind::TEST, X86OperandForm::REG_IMM, OpSizeRule::FULL, ImmRule::IMM_Z);
  t[0xAA] = Direct(X86OpKind::STOS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0xAB] = Direct(X86OpKind::STOS, X86OperandForm::STRING, OpSizeRule::FULL);
  t[0xAC] = Direct(X86OpKind::LODS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0xAD] = Direct(X86OpKind::LODS, X86OperandForm::STRING, OpSizeRule::FULL);
  t[0xAE] = Direct(X86OpKind::SCAS, X86OperandForm::STRING, OpSizeRule::BYTE);
  t[0xAF] = Direct(X86OpKind::SCAS, X86OperandForm::STRING, OpSizeRule::FULL);

  // B0..BF: MOV r, imm (B8..BF supports full 64-bit immediate when REX.W == 1).
  for (size_t i = 0; i < 8; ++i) {
    t[0xB0 + i] = OpReg(X86OpKind::MOV, X86OperandForm::REG_IMM, OpSizeRule::BYTE, ImmRule::IMM_8U);
    t[0xB8 + i] = OpReg(X86OpKind::MOV, X86OperandForm::REG_IMM, OpSizeRule::FULL, ImmRule::IMM_V);
  }

  // C0..CF: Grp2, RET, Grp11, LEAVE, INT3/INT/IRET.
  t[0xC0] = Grp(EntryKind::GRP2, OpSizeRule::BYTE, ImmRule::IMM_8U, 0U);
  t[0xC1] = Grp(EntryKind::GRP2, OpSizeRule::FULL, ImmRule::IMM_8U, 0U);
  t[0xC2] = Direct(X86OpKind::RET, X86OperandForm::IMM_ONLY, OpSizeRule::NO_W_64, ImmRule::IMM_16);
  t[0xC3] = Direct(X86OpKind::RET, X86OperandForm::NONE, OpSizeRule::NO_W_64);
  // C4/C5: VEX prefixes are explicitly unsupported (`#UD`) in LONG_64.
  t[0xC4] = OpcodeEntry{};
  t[0xC5] = OpcodeEntry{};
  t[0xC6] = Grp(EntryKind::GRP11, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0xC7] = Grp(EntryKind::GRP11, OpSizeRule::FULL, ImmRule::IMM_Z);
  t[0xC9] = Direct(X86OpKind::LEAVE, X86OperandForm::NONE, OpSizeRule::DEFAULT_64_STACK);
  t[0xCA] = Direct(X86OpKind::RETF, X86OperandForm::IMM_ONLY, OpSizeRule::FULL, ImmRule::IMM_16);
  t[0xCB] = Direct(X86OpKind::RETF, X86OperandForm::NONE, OpSizeRule::FULL);
  t[0xCC] = Direct(X86OpKind::INT3, X86OperandForm::NONE, OpSizeRule::NONE);
  t[0xCD] = Direct(X86OpKind::INT, X86OperandForm::IMM_ONLY, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0xCF] = Direct(X86OpKind::IRET, X86OperandForm::NONE, OpSizeRule::FULL);

  // D0..D3: Grp2 shift/rotate by 1 (aux=1) or CL (aux=2).
  t[0xD0] = Grp(EntryKind::GRP2, OpSizeRule::BYTE, ImmRule::NONE, 1U);
  t[0xD1] = Grp(EntryKind::GRP2, OpSizeRule::FULL, ImmRule::NONE, 1U);
  t[0xD2] = Grp(EntryKind::GRP2, OpSizeRule::BYTE, ImmRule::NONE, 2U);
  t[0xD3] = Grp(EntryKind::GRP2, OpSizeRule::FULL, ImmRule::NONE, 2U);

  // D8..DF: x87 FPU escape opcodes (memory and register encodings).
  for (size_t esc = 0xD8U; esc <= 0xDFU; ++esc) {
    t[esc] = Grp(EntryKind::X87_ESC);
  }

  // E0..EF: LOOP/JRCXZ, IN/OUT, CALL/JMP rel.
  t[0xE0] =
      Direct(X86OpKind::LOOPNE, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_8);
  t[0xE1] =
      Direct(X86OpKind::LOOPE, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_8);
  t[0xE2] =
      Direct(X86OpKind::LOOP, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_8);
  t[0xE3] =
      Direct(X86OpKind::JRCXZ, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_8);
  t[0xE4] = Direct(X86OpKind::IN, X86OperandForm::ACC_IMM_IO, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0xE5] =
      Direct(X86OpKind::IN, X86OperandForm::ACC_IMM_IO, OpSizeRule::NO_64_FULL, ImmRule::IMM_8U);
  t[0xE6] = Direct(X86OpKind::OUT, X86OperandForm::ACC_IMM_IO, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0xE7] =
      Direct(X86OpKind::OUT, X86OperandForm::ACC_IMM_IO, OpSizeRule::NO_64_FULL, ImmRule::IMM_8U);
  t[0xE8] =
      Direct(X86OpKind::CALL, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_Z);
  t[0xE9] = Direct(X86OpKind::JMP, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_Z);
  t[0xEA] = {EntryKind::INVALID_IN_64,
             X86OpKind::JMP_FAR,
             X86OperandForm::FAR_PTR,
             OpSizeRule::FULL,
             ImmRule::PTR_FAR,
             false,
             false,
             0U,
             0U};
  t[0xEB] = Direct(X86OpKind::JMP, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_8);
  t[0xEC] = Direct(X86OpKind::IN, X86OperandForm::ACC_DX_IO, OpSizeRule::BYTE);
  t[0xED] = Direct(X86OpKind::IN, X86OperandForm::ACC_DX_IO, OpSizeRule::NO_64_FULL);
  t[0xEE] = Direct(X86OpKind::OUT, X86OperandForm::ACC_DX_IO, OpSizeRule::BYTE);
  t[0xEF] = Direct(X86OpKind::OUT, X86OperandForm::ACC_DX_IO, OpSizeRule::NO_64_FULL);

  // F4..FF: HLT, flag ops, Grp3, Grp4, Grp5.
  t[0xF4] = Direct(X86OpKind::HLT);
  t[0xF5] = Direct(X86OpKind::CMC);
  t[0xF6] = Grp(EntryKind::GRP3, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0xF7] = Grp(EntryKind::GRP3, OpSizeRule::FULL, ImmRule::IMM_Z);
  t[0xF8] = Direct(X86OpKind::CLC);
  t[0xF9] = Direct(X86OpKind::STC);
  t[0xFA] = Direct(X86OpKind::CLI);
  t[0xFB] = Direct(X86OpKind::STI);
  t[0xFC] = Direct(X86OpKind::CLD);
  t[0xFD] = Direct(X86OpKind::STD);
  t[0xFE] = Grp(EntryKind::GRP4, OpSizeRule::BYTE);
  t[0xFF] = Grp(EntryKind::GRP5, OpSizeRule::FULL);

  return t;
}

consteval OpcodeTable BuildMap0F() {
  OpcodeTable t{};

  // System / descriptor / control / debug registers.
  t[0x00] = Grp(EntryKind::GRP6);
  t[0x01] = Grp(EntryKind::GRP7);
  t[0x02] = Direct(X86OpKind::LAR, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true,
                   false, 2U);
  t[0x03] = Direct(X86OpKind::LSL, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true,
                   false, 2U);
  t[0x05] = Direct(X86OpKind::SYSCALL);
  t[0x06] = {EntryKind::NO_LOCK_OP, X86OpKind::CLTS, X86OperandForm::NONE, OpSizeRule::NONE};
  t[0x07] = Direct(X86OpKind::SYSRET);
  t[0x08] = {EntryKind::NO_LOCK_OP, X86OpKind::INVD, X86OperandForm::NONE, OpSizeRule::NONE};
  t[0x09] = {EntryKind::NO_LOCK_OP, X86OpKind::WBINVD, X86OperandForm::NONE, OpSizeRule::NONE};
  t[0x0B] = Direct(X86OpKind::UD2);

  // 0F 10..17: SSE/SSE2/SSE3 moves and unpacks.
  t[0x10] = SimdQuad(0U);
  t[0x11] = SimdQuad(1U);
  t[0x12] = Grp(EntryKind::SIMD_12);
  t[0x13] = SimdQuad(2U);
  t[0x14] = SimdQuad(3U);
  t[0x15] = SimdQuad(4U);
  t[0x16] = Grp(EntryKind::SIMD_16);
  t[0x17] = SimdQuad(5U);

  // 0F 18 /0..7: PREFETCH hints (valid as NOP hints; LOCK -> #UD).
  t[0x18] = Grp(EntryKind::PREFETCH_OP);

  // Reserved NOP / CET ENDBR64/32 (`0F 1E /r`) and multi-byte NOP (`0F 1F /r`).
  t[0x1E] = Direct(X86OpKind::NOP, X86OperandForm::NONE, OpSizeRule::NONE, ImmRule::NONE, true);
  t[0x1F] = Direct(X86OpKind::NOP, X86OperandForm::NONE, OpSizeRule::NONE, ImmRule::NONE, true);

  // Control and debug register moves (mod ignored, no SIB/disp).
  t[0x20] = {EntryKind::MOV_CR,         X86OpKind::MOV_FROM_CR, X86OperandForm::REG_CR,
             OpSizeRule::FORCE_64_LONG, ImmRule::NONE,          true};
  t[0x21] = {EntryKind::MOV_DR,         X86OpKind::MOV_FROM_DR, X86OperandForm::REG_DR,
             OpSizeRule::FORCE_64_LONG, ImmRule::NONE,          true};
  t[0x22] = {EntryKind::MOV_CR,         X86OpKind::MOV_TO_CR, X86OperandForm::CR_REG,
             OpSizeRule::FORCE_64_LONG, ImmRule::NONE,        true};
  t[0x23] = {EntryKind::MOV_DR,         X86OpKind::MOV_TO_DR, X86OperandForm::DR_REG,
             OpSizeRule::FORCE_64_LONG, ImmRule::NONE,        true};

  // 0F 28..2F: Aligned/NT SSE moves, conversions, and scalar compares.
  t[0x28] = SimdQuad(6U);
  t[0x29] = SimdQuad(7U);
  t[0x2A] = Grp(EntryKind::SIMD_CVT_SI);
  t[0x2B] = SimdQuad(8U);
  t[0x2C] = Grp(EntryKind::SIMD_CVT_SI);
  t[0x2D] = Grp(EntryKind::SIMD_CVT_SI);
  t[0x2E] = SimdQuad(9U);
  t[0x2F] = SimdQuad(10U);

  // MSRs and TSC.
  t[0x30] = Direct(X86OpKind::WRMSR);
  t[0x31] = Direct(X86OpKind::RDTSC);
  t[0x32] = Direct(X86OpKind::RDMSR);

  // 0F 40..4F: CMOVcc.
  for (size_t i = 0; i < 16; ++i) {
    t[0x40 + i] =
        CcEntry(X86OpKind::CMOVCC, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true);
  }

  // 0F 50..5F: SSE/SSE2 FP masks, sqrt/rcp/rsqrt, bitwise, arithmetic, and conversions.
  for (size_t i = 0; i < 16; ++i) {
    t[0x50 + i] = SimdQuad(static_cast<uint8_t>(11U + i));
  }

  // 0F 60..7F: MMX/SSE2 packed integer, MOVD/MOVQ, PSHUF*, Grp12..14, EMMS, and HADD/HSUB.
  t[0x60] = SimdMmx66(X86OpKind::PUNPCKLBW, ImmRule::NONE, kSimdMmxSrc4);
  t[0x61] = SimdMmx66(X86OpKind::PUNPCKLWD, ImmRule::NONE, kSimdMmxSrc4);
  t[0x62] = SimdMmx66(X86OpKind::PUNPCKLDQ, ImmRule::NONE, kSimdMmxSrc4);
  t[0x63] = SimdMmx66(X86OpKind::PACKSSWB);
  t[0x64] = SimdMmx66(X86OpKind::PCMPGTB);
  t[0x65] = SimdMmx66(X86OpKind::PCMPGTW);
  t[0x66] = SimdMmx66(X86OpKind::PCMPGTD);
  t[0x67] = SimdMmx66(X86OpKind::PACKUSWB);
  t[0x68] = SimdMmx66(X86OpKind::PUNPCKHBW);
  t[0x69] = SimdMmx66(X86OpKind::PUNPCKHWD);
  t[0x6A] = SimdMmx66(X86OpKind::PUNPCKHDQ);
  t[0x6B] = SimdMmx66(X86OpKind::PACKSSDW);
  t[0x6C] = Simd66(X86OpKind::PUNPCKLQDQ);
  t[0x6D] = Simd66(X86OpKind::PUNPCKHQDQ);
  t[0x6E] = Grp(EntryKind::SIMD_MOVD_LOAD);
  t[0x6F] = SimdQuad(27U);
  t[0x70] = SimdQuad(28U, ImmRule::IMM_8U);
  t[0x71] = Grp(EntryKind::GRP12, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0x72] = Grp(EntryKind::GRP13, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0x73] = Grp(EntryKind::GRP14, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0x74] = SimdMmx66(X86OpKind::PCMPEQB);
  t[0x75] = SimdMmx66(X86OpKind::PCMPEQW);
  t[0x76] = SimdMmx66(X86OpKind::PCMPEQD);
  t[0x77] = {EntryKind::EMMS_OP, X86OpKind::EMMS, X86OperandForm::NONE, OpSizeRule::NONE};
  t[0x7C] = SimdQuad(29U);
  t[0x7D] = SimdQuad(30U);
  t[0x7E] = Grp(EntryKind::SIMD_MOVD_STORE);
  t[0x7F] = SimdQuad(31U);

  // 0F 80..8F: Near Jcc rel32/rel16.
  for (size_t i = 0; i < 16; ++i) {
    t[0x80 + i] =
        CcEntry(X86OpKind::JCC, X86OperandForm::REL_BRANCH, OpSizeRule::NO_W_64, ImmRule::REL_Z);
  }

  // 0F 90..9F: SETcc r/m8.
  for (size_t i = 0; i < 16; ++i) {
    t[0x90 + i] = CcEntry(X86OpKind::SETCC, X86OperandForm::RM_ONLY, OpSizeRule::BYTE,
                          ImmRule::NONE, true, true);
  }

  // PUSH/POP FS & GS, CPUID, bit test, double shifts.
  t[0xA0] = {EntryKind::SEG_STACK_OP,
             X86OpKind::PUSH_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::FS)};
  t[0xA1] = {EntryKind::SEG_STACK_OP,
             X86OpKind::POP_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::FS)};
  t[0xA2] = Direct(X86OpKind::CPUID);
  t[0xA3] =
      Direct(X86OpKind::BT, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, false);
  t[0xA4] = Direct(X86OpKind::SHLD, X86OperandForm::RM_REG_IMM, OpSizeRule::FULL, ImmRule::IMM_8U,
                   true, true);
  t[0xA5] = Direct(X86OpKind::SHLD, X86OperandForm::RM_REG_CL, OpSizeRule::FULL, ImmRule::NONE,
                   true, true);
  t[0xA8] = {EntryKind::SEG_STACK_OP,
             X86OpKind::PUSH_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::GS)};
  t[0xA9] = {EntryKind::SEG_STACK_OP,
             X86OpKind::POP_SEG,
             X86OperandForm::NONE,
             OpSizeRule::DEFAULT_64_STACK,
             ImmRule::NONE,
             false,
             false,
             0U,
             static_cast<uint8_t>(X86Seg::GS)};
  t[0xAB] =
      Direct(X86OpKind::BTS, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, true);
  t[0xAC] = Direct(X86OpKind::SHRD, X86OperandForm::RM_REG_IMM, OpSizeRule::FULL, ImmRule::IMM_8U,
                   true, true);
  t[0xAD] = Direct(X86OpKind::SHRD, X86OperandForm::RM_REG_CL, OpSizeRule::FULL, ImmRule::NONE,
                   true, true);

  // Grp15 (fences, CLFLUSH/OPT, FS/GSBASE), IMUL, CMPXCHG, BTR/BTC, MOVZX/MOVSX.
  t[0xAE] = Grp(EntryKind::GRP15);
  t[0xAF] = Direct(X86OpKind::IMUL, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true);
  t[0xB0] = Direct(X86OpKind::CMPXCHG, X86OperandForm::RM_REG, OpSizeRule::BYTE, ImmRule::NONE,
                   true, true);
  t[0xB1] = Direct(X86OpKind::CMPXCHG, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE,
                   true, true);
  t[0xB3] =
      Direct(X86OpKind::BTR, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, true);
  t[0xB6] = Direct(X86OpKind::MOVZX, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true,
                   false, 1U);
  t[0xB7] = Direct(X86OpKind::MOVZX, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true,
                   false, 2U);
  t[0xB8] = {EntryKind::POPCNT_F3, X86OpKind::POPCNT, X86OperandForm::REG_RM,
             OpSizeRule::FULL,     ImmRule::NONE,     true};
  t[0xBA] = Grp(EntryKind::GRP8, OpSizeRule::FULL, ImmRule::IMM_8U);
  t[0xBB] =
      Direct(X86OpKind::BTC, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, true);
  t[0xBC] = {EntryKind::BSF_OR_TZCNT, X86OpKind::BSF, X86OperandForm::REG_RM,
             OpSizeRule::FULL,        ImmRule::NONE,  true};
  t[0xBD] = {EntryKind::BSR_OR_LZCNT, X86OpKind::BSR, X86OperandForm::REG_RM,
             OpSizeRule::FULL,        ImmRule::NONE,  true};
  t[0xBE] = Direct(X86OpKind::MOVSX, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true,
                   false, 1U);
  t[0xBF] = Direct(X86OpKind::MOVSX, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true,
                   false, 2U);

  // XADD, Grp9 (CMPXCHG8B/16B), BSWAP.
  t[0xC0] =
      Direct(X86OpKind::XADD, X86OperandForm::RM_REG, OpSizeRule::BYTE, ImmRule::NONE, true, true);
  t[0xC1] =
      Direct(X86OpKind::XADD, X86OperandForm::RM_REG, OpSizeRule::FULL, ImmRule::NONE, true, true);
  t[0xC2] = SimdQuad(32U, ImmRule::IMM_8U);
  t[0xC3] = Grp(EntryKind::MOVNTI_OP);
  t[0xC4] = SimdQuad(33U, ImmRule::IMM_8U);
  t[0xC5] = SimdQuad(34U, ImmRule::IMM_8U);
  t[0xC6] = SimdQuad(35U, ImmRule::IMM_8U);
  t[0xC7] = Grp(EntryKind::GRP9);
  for (size_t i = 0; i < 8; ++i) {
    t[0xC8 + i] = OpReg(X86OpKind::BSWAP, X86OperandForm::REG_ONLY, OpSizeRule::FULL);
  }

  // 0F D0..FE: SSE2/SSE3/MMX packed integer, shifts, ADDSUB*, LDDQU, NT stores, MASKMOV*.
  t[0xD0] = SimdQuad(36U);
  t[0xD1] = SimdMmx66(X86OpKind::PSRLW);
  t[0xD2] = SimdMmx66(X86OpKind::PSRLD);
  t[0xD3] = SimdMmx66(X86OpKind::PSRLQ);
  t[0xD4] = SimdMmx66(X86OpKind::PADDQ);
  t[0xD5] = SimdMmx66(X86OpKind::PMULLW);
  t[0xD6] = Grp(EntryKind::SIMD_D6);
  t[0xD7] = SimdQuad(37U);
  t[0xD8] = SimdMmx66(X86OpKind::PSUBUSB);
  t[0xD9] = SimdMmx66(X86OpKind::PSUBUSW);
  t[0xDA] = SimdMmx66(X86OpKind::PMINUB);
  t[0xDB] = SimdMmx66(X86OpKind::PAND);
  t[0xDC] = SimdMmx66(X86OpKind::PADDUSB);
  t[0xDD] = SimdMmx66(X86OpKind::PADDUSW);
  t[0xDE] = SimdMmx66(X86OpKind::PMAXUB);
  t[0xDF] = SimdMmx66(X86OpKind::PANDN);
  t[0xE0] = SimdMmx66(X86OpKind::PAVGB);
  t[0xE1] = SimdMmx66(X86OpKind::PSRAW);
  t[0xE2] = SimdMmx66(X86OpKind::PSRAD);
  t[0xE3] = SimdMmx66(X86OpKind::PAVGW);
  t[0xE4] = SimdMmx66(X86OpKind::PMULHUW);
  t[0xE5] = SimdMmx66(X86OpKind::PMULHW);
  t[0xE6] = SimdQuad(38U);
  t[0xE7] = SimdQuad(39U);
  t[0xE8] = SimdMmx66(X86OpKind::PSUBSB);
  t[0xE9] = SimdMmx66(X86OpKind::PSUBSW);
  t[0xEA] = SimdMmx66(X86OpKind::PMINSW);
  t[0xEB] = SimdMmx66(X86OpKind::POR);
  t[0xEC] = SimdMmx66(X86OpKind::PADDSB);
  t[0xED] = SimdMmx66(X86OpKind::PADDSW);
  t[0xEE] = SimdMmx66(X86OpKind::PMAXSW);
  t[0xEF] = SimdMmx66(X86OpKind::PXOR);
  t[0xF0] = SimdQuad(40U);
  t[0xF1] = SimdMmx66(X86OpKind::PSLLW);
  t[0xF2] = SimdMmx66(X86OpKind::PSLLD);
  t[0xF3] = SimdMmx66(X86OpKind::PSLLQ);
  t[0xF4] = SimdMmx66(X86OpKind::PMULUDQ);
  t[0xF5] = SimdMmx66(X86OpKind::PMADDWD);
  t[0xF6] = SimdMmx66(X86OpKind::PSADBW);
  t[0xF7] = SimdQuad(41U);
  t[0xF8] = SimdMmx66(X86OpKind::PSUBB);
  t[0xF9] = SimdMmx66(X86OpKind::PSUBW);
  t[0xFA] = SimdMmx66(X86OpKind::PSUBD);
  t[0xFB] = SimdMmx66(X86OpKind::PSUBQ);
  t[0xFC] = SimdMmx66(X86OpKind::PADDB);
  t[0xFD] = SimdMmx66(X86OpKind::PADDW);
  t[0xFE] = SimdMmx66(X86OpKind::PADDD);

  return t;
}

consteval OpcodeTable BuildMap0F38() {
  OpcodeTable t{};

  // SSSE3: both MMX (no prefix) and XMM (0x66).
  t[0x00] = SimdMmx66(X86OpKind::PSHUFB);
  t[0x01] = SimdMmx66(X86OpKind::PHADDW);
  t[0x02] = SimdMmx66(X86OpKind::PHADDD);
  t[0x03] = SimdMmx66(X86OpKind::PHADDSW);
  t[0x04] = SimdMmx66(X86OpKind::PMADDUBSW);
  t[0x05] = SimdMmx66(X86OpKind::PHSUBW);
  t[0x06] = SimdMmx66(X86OpKind::PHSUBD);
  t[0x07] = SimdMmx66(X86OpKind::PHSUBSW);
  t[0x08] = SimdMmx66(X86OpKind::PSIGNB);
  t[0x09] = SimdMmx66(X86OpKind::PSIGNW);
  t[0x0A] = SimdMmx66(X86OpKind::PSIGND);
  t[0x0B] = SimdMmx66(X86OpKind::PMULHRSW);
  t[0x1C] = SimdMmx66(X86OpKind::PABSB);
  t[0x1D] = SimdMmx66(X86OpKind::PABSW);
  t[0x1E] = SimdMmx66(X86OpKind::PABSD);

  // SSE4.1 (0x66 mandatory).
  t[0x10] = Simd66(X86OpKind::PBLENDVB);
  t[0x14] = Simd66(X86OpKind::BLENDVPS);
  t[0x15] = Simd66(X86OpKind::BLENDVPD);
  t[0x17] = Simd66(X86OpKind::PTEST);
  t[0x20] = Simd66(X86OpKind::PMOVSXBW, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc8);
  t[0x21] = Simd66(X86OpKind::PMOVSXBD, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc4);
  t[0x22] = Simd66(X86OpKind::PMOVSXBQ, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc2);
  t[0x23] = Simd66(X86OpKind::PMOVSXWD, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc8);
  t[0x24] = Simd66(X86OpKind::PMOVSXWQ, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc4);
  t[0x25] = Simd66(X86OpKind::PMOVSXDQ, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc8);
  t[0x28] = Simd66(X86OpKind::PMULDQ);
  t[0x29] = Simd66(X86OpKind::PCMPEQQ);
  t[0x2A] = Simd66(X86OpKind::MOVNTDQA, X86OperandForm::REG_RM, ImmRule::NONE, kSimdMemOnly);
  t[0x2B] = Simd66(X86OpKind::PACKUSDW);
  t[0x30] = Simd66(X86OpKind::PMOVZXBW, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc8);
  t[0x31] = Simd66(X86OpKind::PMOVZXBD, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc4);
  t[0x32] = Simd66(X86OpKind::PMOVZXBQ, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc2);
  t[0x33] = Simd66(X86OpKind::PMOVZXWD, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc8);
  t[0x34] = Simd66(X86OpKind::PMOVZXWQ, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc4);
  t[0x35] = Simd66(X86OpKind::PMOVZXDQ, X86OperandForm::REG_RM, ImmRule::NONE, kSimdSrc8);
  t[0x38] = Simd66(X86OpKind::PMINSB);
  t[0x39] = Simd66(X86OpKind::PMINSD);
  t[0x3A] = Simd66(X86OpKind::PMINUW);
  t[0x3B] = Simd66(X86OpKind::PMINUD);
  t[0x3C] = Simd66(X86OpKind::PMAXSB);
  t[0x3D] = Simd66(X86OpKind::PMAXSD);
  t[0x3E] = Simd66(X86OpKind::PMAXUW);
  t[0x3F] = Simd66(X86OpKind::PMAXUD);
  t[0x40] = Simd66(X86OpKind::PMULLD);
  t[0x41] = Simd66(X86OpKind::PHMINPOSUW);

  // SSE4.2: PCMPGTQ (0x66) and CRC32 (F2 [66]) coexisting with MOVBE ([66]).
  t[0x37] = Simd66(X86OpKind::PCMPGTQ);
  t[0xF0] = {EntryKind::MOVBE_LOAD,
             X86OpKind::MOVBE,
             X86OperandForm::REG_RM,
             OpSizeRule::FULL,
             ImmRule::NONE,
             true,
             false};
  t[0xF1] = {EntryKind::MOVBE_STORE,
             X86OpKind::MOVBE,
             X86OperandForm::RM_REG,
             OpSizeRule::FULL,
             ImmRule::NONE,
             true,
             true};
  return t;
}

consteval OpcodeTable BuildMap0F3A() {
  OpcodeTable t{};

  // SSSE3: PALIGNR (both MMX no-prefix and XMM 0x66, imm8).
  t[0x0F] = SimdMmx66(X86OpKind::PALIGNR, ImmRule::IMM_8U);

  // SSE4.1 (0x66 mandatory, all imm8).
  t[0x08] = Simd66(X86OpKind::ROUNDPS, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x09] = Simd66(X86OpKind::ROUNDPD, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x0A] = Simd66(X86OpKind::ROUNDSS, X86OperandForm::REG_RM, ImmRule::IMM_8U, kSimdSrc4);
  t[0x0B] = Simd66(X86OpKind::ROUNDSD, X86OperandForm::REG_RM, ImmRule::IMM_8U, kSimdSrc8);
  t[0x0C] = Simd66(X86OpKind::BLENDPS, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x0D] = Simd66(X86OpKind::BLENDPD, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x0E] = Simd66(X86OpKind::PBLENDW, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x14] = Simd66(X86OpKind::PEXTRB, X86OperandForm::RM_REG, ImmRule::IMM_8U,
                   kSimdDstIsMem | kSimdSrc1 | kSimdOpMatchesSrc);
  t[0x15] = Simd66(X86OpKind::PEXTRW, X86OperandForm::RM_REG, ImmRule::IMM_8U,
                   kSimdDstIsMem | kSimdSrc2 | kSimdOpMatchesSrc);
  t[0x16] = Grp(EntryKind::SIMD_PEXTR_DQ, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0x17] = Simd66(X86OpKind::EXTRACTPS, X86OperandForm::RM_REG, ImmRule::IMM_8U,
                   kSimdDstIsMem | kSimdSrc4 | kSimdOpMatchesSrc);
  t[0x20] = Simd66(X86OpKind::PINSRB, X86OperandForm::REG_RM, ImmRule::IMM_8U, kSimdSrc1);
  t[0x21] = Simd66(X86OpKind::INSERTPS, X86OperandForm::REG_RM, ImmRule::IMM_8U, kSimdSrc4);
  t[0x22] = Grp(EntryKind::SIMD_PINSR_DQ, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0x40] = Simd66(X86OpKind::DPPS, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x41] = Simd66(X86OpKind::DPPD, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x42] = Simd66(X86OpKind::MPSADBW, X86OperandForm::REG_RM, ImmRule::IMM_8U);

  // SSE4.2 (0x66 mandatory, all imm8).
  t[0x60] = Simd66(X86OpKind::PCMPESTRM, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x61] = Simd66(X86OpKind::PCMPESTRI, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x62] = Simd66(X86OpKind::PCMPISTRM, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  t[0x63] = Simd66(X86OpKind::PCMPISTRI, X86OperandForm::REG_RM, ImmRule::IMM_8U);
  return t;
}

constexpr OpcodeTable kMap1 = BuildMap1();
constexpr OpcodeTable kMap0F = BuildMap0F();
constexpr OpcodeTable kMap0F38 = BuildMap0F38();
constexpr OpcodeTable kMap0F3A = BuildMap0F3A();

// -----------------------------------------------------------------------------
// Bounded Byte Reader Enforcing the 15-Byte Limit
// -----------------------------------------------------------------------------

struct ByteReader {
  const uint8_t* data = nullptr;
  size_t max_len = 0U;
  size_t pos = 0U;

  // Checks the architectural 15-byte limit before `max_len` so an instruction
  // that already consumed 15 bytes and still requires another reports #GP even
  // when the caller's slice ends at byte 15.
  X86DecodeStatus ReadByte(uint8_t& out) noexcept {
    if (pos >= kX86MaxInsnLen) {
      return X86DecodeStatus::TOO_LONG_GP;
    }
    if (data == nullptr || pos >= max_len) {
      return X86DecodeStatus::NEED_MORE_BYTES;
    }
    out = data[pos++];
    return X86DecodeStatus::OK;
  }

  X86DecodeStatus ReadLe(uint8_t count, uint64_t& out) noexcept {
    uint64_t val = 0ULL;
    for (uint8_t i = 0; i < count; ++i) {
      uint8_t b = 0U;
      const X86DecodeStatus st = ReadByte(b);
      if (st != X86DecodeStatus::OK) {
        return st;
      }
      val |= static_cast<uint64_t>(b) << (static_cast<unsigned>(i) * 8U);
    }
    out = val;
    return X86DecodeStatus::OK;
  }
};

// -----------------------------------------------------------------------------
// Operand / Address Width & Prefix Helpers
// -----------------------------------------------------------------------------

constexpr uint8_t ComputeAddrSize(X86ExecMode mode, bool p67) noexcept {
  switch (mode) {
    case X86ExecMode::LONG_64:
      return p67 ? 4U : 8U;
    case X86ExecMode::PROT_32:
      return p67 ? 2U : 4U;
    case X86ExecMode::REAL_16:
      return p67 ? 4U : 2U;
  }
  return 8U;
}

constexpr uint8_t ComputeOpSize(OpSizeRule rule, X86ExecMode mode, const X86Prefixes& p) noexcept {
  switch (rule) {
    case OpSizeRule::NONE:
      return 0U;
    case OpSizeRule::BYTE:
      return 1U;
    case OpSizeRule::WORD:
      return 2U;
    case OpSizeRule::FULL:
      if (mode == X86ExecMode::LONG_64) {
        return p.rex_w ? 8U : (p.p66 ? 2U : 4U);
      }
      if (mode == X86ExecMode::PROT_32) {
        return p.p66 ? 2U : 4U;
      }
      return p.p66 ? 4U : 2U;
    case OpSizeRule::DEFAULT_64_STACK:
      if (mode == X86ExecMode::LONG_64) {
        return p.p66 ? 2U : 8U;
      }
      if (mode == X86ExecMode::PROT_32) {
        return p.p66 ? 2U : 4U;
      }
      return p.p66 ? 4U : 2U;
    case OpSizeRule::NO_W_64:
      if (mode == X86ExecMode::LONG_64) {
        return 8U;
      }
      if (mode == X86ExecMode::PROT_32) {
        return p.p66 ? 2U : 4U;
      }
      return p.p66 ? 4U : 2U;
    case OpSizeRule::NO_64_FULL:
      if (mode == X86ExecMode::REAL_16) {
        return p.p66 ? 4U : 2U;
      }
      return p.p66 ? 2U : 4U;
    case OpSizeRule::FORCE_64_LONG:
      return (mode == X86ExecMode::LONG_64) ? 8U : 4U;
  }
  return 0U;
}

constexpr void ClearRex(X86Prefixes& p) noexcept {
  p.has_rex = false;
  p.rex = 0U;
  p.rex_w = false;
  p.rex_r = false;
  p.rex_x = false;
  p.rex_b = false;
}

constexpr int64_t SignExtend(uint64_t val, uint8_t size_bytes) noexcept {
  switch (size_bytes) {
    case 1U:
      return static_cast<int64_t>(static_cast<int8_t>(static_cast<uint8_t>(val)));
    case 2U:
      return static_cast<int64_t>(static_cast<int16_t>(static_cast<uint16_t>(val)));
    case 4U:
      return static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(val)));
    default:
      return static_cast<int64_t>(val);
  }
}

// -----------------------------------------------------------------------------
// ModR/M, SIB, and Displacement Decoder
// -----------------------------------------------------------------------------

X86DecodeStatus DecodeModRm(ByteReader& r, X86ExecMode mode, X86DecodedInsn& out, uint8_t& raw_reg,
                            uint8_t& raw_rm, uint8_t& raw_modrm, bool ignore_mod) noexcept {
  const X86DecodeStatus st = r.ReadByte(raw_modrm);
  if (st != X86DecodeStatus::OK) {
    return st;
  }

  const uint8_t mod = static_cast<uint8_t>((raw_modrm >> 6) & 0x03U);
  raw_reg = static_cast<uint8_t>((raw_modrm >> 3) & 0x07U);
  raw_rm = static_cast<uint8_t>(raw_modrm & 0x07U);

  out.has_modrm = true;
  out.modrm_raw = raw_modrm;
  out.modrm_mod = mod;
  out.reg = static_cast<uint8_t>(raw_reg | (out.prefixes.rex_r ? 8U : 0U));
  out.rm = static_cast<uint8_t>(raw_rm | (out.prefixes.rex_b ? 8U : 0U));

  if (ignore_mod || mod == 3U) {
    out.is_mem = false;
    return X86DecodeStatus::OK;
  }

  out.is_mem = true;
  uint8_t disp_size = 0U;

  if (out.addr_size == 2U) {
    // 16-bit addressing (Intel SDM Vol. 2A Table 2-1).
    out.mem_scale = 1U;
    if (mod == 0U && raw_rm == 6U) {
      disp_size = 2U;
    } else {
      constexpr uint8_t kNone = 0xFFU;
      constexpr std::array<uint8_t, 8> kBase16 = {
          static_cast<uint8_t>(X86Gpr::RBX), static_cast<uint8_t>(X86Gpr::RBX),
          static_cast<uint8_t>(X86Gpr::RBP), static_cast<uint8_t>(X86Gpr::RBP),
          static_cast<uint8_t>(X86Gpr::RSI), static_cast<uint8_t>(X86Gpr::RDI),
          static_cast<uint8_t>(X86Gpr::RBP), static_cast<uint8_t>(X86Gpr::RBX),
      };
      constexpr std::array<uint8_t, 8> kIndex16 = {
          static_cast<uint8_t>(X86Gpr::RSI),
          static_cast<uint8_t>(X86Gpr::RDI),
          static_cast<uint8_t>(X86Gpr::RSI),
          static_cast<uint8_t>(X86Gpr::RDI),
          kNone,
          kNone,
          kNone,
          kNone,
      };
      out.has_base = true;
      out.mem_base = kBase16[raw_rm];
      if (kIndex16[raw_rm] != kNone) {
        out.has_index = true;
        out.mem_index = kIndex16[raw_rm];
      }
      disp_size = (mod == 1U) ? 1U : ((mod == 2U) ? 2U : 0U);
    }
  } else {
    // 32/64-bit addressing (Intel SDM Vol. 2A Tables 2-2 & 2-3).
    // SIB is triggered on unextended `raw_rm == 4` (so `R12` also requires SIB).
    if (raw_rm == 4U) {
      uint8_t sib = 0U;
      const X86DecodeStatus sib_st = r.ReadByte(sib);
      if (sib_st != X86DecodeStatus::OK) {
        return sib_st;
      }

      const uint8_t scale_bits = static_cast<uint8_t>((sib >> 6) & 0x03U);
      const uint8_t raw_index = static_cast<uint8_t>((sib >> 3) & 0x07U);
      const uint8_t raw_base = static_cast<uint8_t>(sib & 0x07U);
      out.mem_scale = static_cast<uint8_t>(1U << scale_bits);

      // Index `4` suppresses indexing only when `REX.X == 0`; `REX.X == 1` selects `R12`.
      if (raw_index != 4U || out.prefixes.rex_x) {
        out.has_index = true;
        out.mem_index = static_cast<uint8_t>(raw_index | (out.prefixes.rex_x ? 8U : 0U));
      }

      // Base `5` with `mod == 0` encodes disp32-only (no base register).
      if (raw_base == 5U && mod == 0U) {
        out.has_base = false;
        disp_size = 4U;
      } else {
        out.has_base = true;
        out.mem_base = static_cast<uint8_t>(raw_base | (out.prefixes.rex_b ? 8U : 0U));
        disp_size = (mod == 1U) ? 1U : ((mod == 2U) ? 4U : 0U);
      }
    } else if (raw_rm == 5U && mod == 0U) {
      out.has_base = false;
      out.has_index = false;
      out.is_rip_rel = (mode == X86ExecMode::LONG_64);
      disp_size = 4U;
    } else {
      out.has_base = true;
      out.mem_base = static_cast<uint8_t>(raw_rm | (out.prefixes.rex_b ? 8U : 0U));
      disp_size = (mod == 1U) ? 1U : ((mod == 2U) ? 4U : 0U);
    }
  }

  if (disp_size > 0U) {
    uint64_t raw_disp = 0ULL;
    const X86DecodeStatus disp_st = r.ReadLe(disp_size, raw_disp);
    if (disp_st != X86DecodeStatus::OK) {
      return disp_st;
    }
    out.disp_size = disp_size;
    out.disp = SignExtend(raw_disp, disp_size);
  }
  return X86DecodeStatus::OK;
}

// -----------------------------------------------------------------------------
// Immediate / Relative-Branch Reader
// -----------------------------------------------------------------------------

X86DecodeStatus DecodeImm(ByteReader& r, ImmRule rule, X86ExecMode mode,
                          X86DecodedInsn& out) noexcept {
  uint8_t bytes = 0U;
  bool sign_extend_imm = false;
  bool into_disp = false;

  switch (rule) {
    case ImmRule::NONE:
      return X86DecodeStatus::OK;
    case ImmRule::IMM_8U:
      bytes = 1U;
      break;
    case ImmRule::IMM_8S:
      bytes = 1U;
      sign_extend_imm = true;
      break;
    case ImmRule::IMM_16:
      bytes = 2U;
      break;
    case ImmRule::IMM_Z:
      bytes = (out.op_size == 2U) ? 2U : 4U;
      sign_extend_imm = (out.op_size == 8U);
      break;
    case ImmRule::IMM_V:
      bytes = out.op_size;
      break;
    case ImmRule::IMM_MOFFS:
      bytes = out.addr_size;
      break;
    case ImmRule::REL_8:
      bytes = 1U;
      into_disp = true;
      break;
    case ImmRule::REL_Z:
      if (mode == X86ExecMode::LONG_64) {
        bytes = 4U;
      } else {
        bytes = ((mode == X86ExecMode::REAL_16) != out.prefixes.p66) ? 2U : 4U;
      }
      into_disp = true;
      break;
    case ImmRule::PTR_FAR: {
      const uint8_t off_bytes = (out.op_size == 2U) ? 2U : 4U;
      uint64_t off_val = 0ULL;
      uint64_t sel_val = 0ULL;
      X86DecodeStatus st = r.ReadLe(off_bytes, off_val);
      if (st != X86DecodeStatus::OK) {
        return st;
      }
      st = r.ReadLe(2U, sel_val);
      if (st != X86DecodeStatus::OK) {
        return st;
      }
      out.has_imm = true;
      out.imm_size = off_bytes;
      out.imm = off_val;
      out.has_imm2 = true;
      out.imm2 = sel_val;
      return X86DecodeStatus::OK;
    }
  }

  uint64_t val = 0ULL;
  const X86DecodeStatus st = r.ReadLe(bytes, val);
  if (st != X86DecodeStatus::OK) {
    return st;
  }

  if (into_disp) {
    out.disp_size = bytes;
    out.disp = SignExtend(val, bytes);
  } else {
    out.has_imm = true;
    out.imm_size = bytes;
    out.imm = sign_extend_imm ? static_cast<uint64_t>(SignExtend(val, bytes)) : val;
  }
  return X86DecodeStatus::OK;
}

X86DecodedInsn FinishError(X86DecodeStatus status, X86DecodedInsn& out, size_t consumed) noexcept {
  out.status = status;
  out.op = X86OpKind::INVALID;
  out.length = (status == X86DecodeStatus::INVALID_UD) ? static_cast<uint8_t>(consumed) : 0U;
  return out;
}

// -----------------------------------------------------------------------------
// Dedicated x87 Escape Decoder (`D8..DF`, Memory & Register Forms)
// -----------------------------------------------------------------------------

bool DecodeX87Escape(uint8_t esc, uint8_t raw_modrm, uint8_t raw_reg, uint8_t raw_rm,
                     X86DecodedInsn& out) noexcept {
  // Record the architectural 11-bit x87 opcode (`FOP`) for FXSAVE/FNSAVE/FNSTENV.
  out.x87_fop = static_cast<uint16_t>(((static_cast<uint16_t>(esc) - 0xD8U) << 8) | raw_modrm);

  if (out.is_mem) {
    // Memory encodings (`mod != 3`): `raw_reg` selects the operation.
    out.operand_form = X86OperandForm::RM_ONLY;
    out.dst_is_mem = false;
    switch (esc) {
      case 0xD8U: {
        constexpr std::array<X86OpKind, 8> kD8Mem = {
            X86OpKind::X87_FADD, X86OpKind::X87_FMUL,  X86OpKind::X87_FCOM, X86OpKind::X87_FCOMP,
            X86OpKind::X87_FSUB, X86OpKind::X87_FSUBR, X86OpKind::X87_FDIV, X86OpKind::X87_FDIVR,
        };
        out.op = kD8Mem[raw_reg];
        out.op_size = 4U;
        break;
      }
      case 0xD9U:
        switch (raw_reg) {
          case 0U:
            out.op = X86OpKind::X87_FLD;
            out.op_size = 4U;
            break;
          case 2U:
            out.op = X86OpKind::X87_FST;
            out.op_size = 4U;
            out.dst_is_mem = true;
            break;
          case 3U:
            out.op = X86OpKind::X87_FSTP;
            out.op_size = 4U;
            out.dst_is_mem = true;
            break;
          case 4U:
            out.op = X86OpKind::X87_FLDENV;
            out.op_size = 28U;
            break;
          case 5U:
            out.op = X86OpKind::X87_FLDCW;
            out.op_size = 2U;
            break;
          case 6U:
            out.op = X86OpKind::X87_FNSTENV;
            out.op_size = 28U;
            out.dst_is_mem = true;
            break;
          case 7U:
            out.op = X86OpKind::X87_FNSTCW;
            out.op_size = 2U;
            out.dst_is_mem = true;
            break;
          default:
            return false;
        }
        break;
      case 0xDAU: {
        constexpr std::array<X86OpKind, 8> kDaMem = {
            X86OpKind::X87_FIADD,  X86OpKind::X87_FIMUL,  X86OpKind::X87_FICOM,
            X86OpKind::X87_FICOMP, X86OpKind::X87_FISUB,  X86OpKind::X87_FISUBR,
            X86OpKind::X87_FIDIV,  X86OpKind::X87_FIDIVR,
        };
        out.op = kDaMem[raw_reg];
        out.op_size = 4U;
        break;
      }
      case 0xDBU:
        switch (raw_reg) {
          case 0U:
            out.op = X86OpKind::X87_FILD;
            out.op_size = 4U;
            break;
          case 1U:
            out.op = X86OpKind::X87_FISTTP;
            out.op_size = 4U;
            out.dst_is_mem = true;
            break;
          case 2U:
            out.op = X86OpKind::X87_FIST;
            out.op_size = 4U;
            out.dst_is_mem = true;
            break;
          case 3U:
            out.op = X86OpKind::X87_FISTP;
            out.op_size = 4U;
            out.dst_is_mem = true;
            break;
          case 5U:
            out.op = X86OpKind::X87_FLD;
            out.op_size = 10U;
            break;
          case 7U:
            out.op = X86OpKind::X87_FSTP;
            out.op_size = 10U;
            out.dst_is_mem = true;
            break;
          default:
            return false;
        }
        break;
      case 0xDCU: {
        constexpr std::array<X86OpKind, 8> kDcMem = {
            X86OpKind::X87_FADD, X86OpKind::X87_FMUL,  X86OpKind::X87_FCOM, X86OpKind::X87_FCOMP,
            X86OpKind::X87_FSUB, X86OpKind::X87_FSUBR, X86OpKind::X87_FDIV, X86OpKind::X87_FDIVR,
        };
        out.op = kDcMem[raw_reg];
        out.op_size = 8U;
        break;
      }
      case 0xDDU:
        switch (raw_reg) {
          case 0U:
            out.op = X86OpKind::X87_FLD;
            out.op_size = 8U;
            break;
          case 1U:
            out.op = X86OpKind::X87_FISTTP;
            out.op_size = 8U;
            out.dst_is_mem = true;
            break;
          case 2U:
            out.op = X86OpKind::X87_FST;
            out.op_size = 8U;
            out.dst_is_mem = true;
            break;
          case 3U:
            out.op = X86OpKind::X87_FSTP;
            out.op_size = 8U;
            out.dst_is_mem = true;
            break;
          case 4U:
            out.op = X86OpKind::X87_FRSTOR;
            out.op_size = 108U;
            break;
          case 6U:
            out.op = X86OpKind::X87_FNSAVE;
            out.op_size = 108U;
            out.dst_is_mem = true;
            break;
          case 7U:
            out.op = X86OpKind::X87_FNSTSW;
            out.op_size = 2U;
            out.dst_is_mem = true;
            break;
          default:
            return false;
        }
        break;
      case 0xDEU: {
        constexpr std::array<X86OpKind, 8> kDeMem = {
            X86OpKind::X87_FIADD,  X86OpKind::X87_FIMUL,  X86OpKind::X87_FICOM,
            X86OpKind::X87_FICOMP, X86OpKind::X87_FISUB,  X86OpKind::X87_FISUBR,
            X86OpKind::X87_FIDIV,  X86OpKind::X87_FIDIVR,
        };
        out.op = kDeMem[raw_reg];
        out.op_size = 2U;
        break;
      }
      case 0xDFU:
        switch (raw_reg) {
          case 0U:
            out.op = X86OpKind::X87_FILD;
            out.op_size = 2U;
            break;
          case 1U:
            out.op = X86OpKind::X87_FISTTP;
            out.op_size = 2U;
            out.dst_is_mem = true;
            break;
          case 2U:
            out.op = X86OpKind::X87_FIST;
            out.op_size = 2U;
            out.dst_is_mem = true;
            break;
          case 3U:
            out.op = X86OpKind::X87_FISTP;
            out.op_size = 2U;
            out.dst_is_mem = true;
            break;
          case 4U:
            out.op = X86OpKind::X87_FBLD;
            out.op_size = 10U;
            break;
          case 5U:
            out.op = X86OpKind::X87_FILD;
            out.op_size = 8U;
            break;
          case 6U:
            out.op = X86OpKind::X87_FBSTP;
            out.op_size = 10U;
            out.dst_is_mem = true;
            break;
          case 7U:
            out.op = X86OpKind::X87_FISTP;
            out.op_size = 8U;
            out.dst_is_mem = true;
            break;
          default:
            return false;
        }
        break;
      default:
        return false;
    }
    out.src_size = out.op_size;
    return true;
  }

  // Register encodings (`mod == 3`, `raw_modrm >= 0xC0`): x87 ignores REX on ST(i).
  out.reg = 0U;
  out.rm = raw_rm;
  out.dst_is_mem = false;
  out.op_size = 10U;
  out.src_size = 10U;

  switch (esc) {
    case 0xD8U: {
      constexpr std::array<X86OpKind, 8> kD8Reg = {
          X86OpKind::X87_FADD, X86OpKind::X87_FMUL,  X86OpKind::X87_FCOM, X86OpKind::X87_FCOMP,
          X86OpKind::X87_FSUB, X86OpKind::X87_FSUBR, X86OpKind::X87_FDIV, X86OpKind::X87_FDIVR,
      };
      out.op = kD8Reg[raw_reg];
      out.operand_form =
          (raw_reg == 2U || raw_reg == 3U) ? X86OperandForm::RM_ONLY : X86OperandForm::REG_RM;
      return true;
    }
    case 0xD9U:
      if (raw_reg == 0U) {
        out.op = X86OpKind::X87_FLD;
        out.operand_form = X86OperandForm::RM_ONLY;
        return true;
      }
      if (raw_reg == 1U) {
        out.op = X86OpKind::X87_FXCH;
        out.operand_form = X86OperandForm::RM_ONLY;
        return true;
      }
      out.operand_form = X86OperandForm::NONE;
      out.op_size = 0U;
      out.src_size = 0U;
      switch (raw_modrm) {
        case 0xD0U:
          out.op = X86OpKind::X87_FNOP;
          return true;
        case 0xE0U:
          out.op = X86OpKind::X87_FCHS;
          return true;
        case 0xE1U:
          out.op = X86OpKind::X87_FABS;
          return true;
        case 0xE4U:
          out.op = X86OpKind::X87_FTST;
          return true;
        case 0xE5U:
          out.op = X86OpKind::X87_FXAM;
          return true;
        case 0xE8U:
          out.op = X86OpKind::X87_FLD1;
          return true;
        case 0xE9U:
          out.op = X86OpKind::X87_FLDL2T;
          return true;
        case 0xEAU:
          out.op = X86OpKind::X87_FLDL2E;
          return true;
        case 0xEBU:
          out.op = X86OpKind::X87_FLDPI;
          return true;
        case 0xECU:
          out.op = X86OpKind::X87_FLDLG2;
          return true;
        case 0xEDU:
          out.op = X86OpKind::X87_FLDLN2;
          return true;
        case 0xEEU:
          out.op = X86OpKind::X87_FLDZ;
          return true;
        case 0xF0U:
          out.op = X86OpKind::X87_F2XM1;
          return true;
        case 0xF1U:
          out.op = X86OpKind::X87_FYL2X;
          return true;
        case 0xF2U:
          out.op = X86OpKind::X87_FPTAN;
          return true;
        case 0xF3U:
          out.op = X86OpKind::X87_FPATAN;
          return true;
        case 0xF4U:
          out.op = X86OpKind::X87_FXTRACT;
          return true;
        case 0xF5U:
          out.op = X86OpKind::X87_FPREM1;
          return true;
        case 0xF6U:
          out.op = X86OpKind::X87_FDECSTP;
          return true;
        case 0xF7U:
          out.op = X86OpKind::X87_FINCSTP;
          return true;
        case 0xF8U:
          out.op = X86OpKind::X87_FPREM;
          return true;
        case 0xF9U:
          out.op = X86OpKind::X87_FYL2XP1;
          return true;
        case 0xFAU:
          out.op = X86OpKind::X87_FSQRT;
          return true;
        case 0xFBU:
          out.op = X86OpKind::X87_FSINCOS;
          return true;
        case 0xFCU:
          out.op = X86OpKind::X87_FRNDINT;
          return true;
        case 0xFDU:
          out.op = X86OpKind::X87_FSCALE;
          return true;
        case 0xFEU:
          out.op = X86OpKind::X87_FSIN;
          return true;
        case 0xFFU:
          out.op = X86OpKind::X87_FCOS;
          return true;
        default:
          return false;
      }
    case 0xDAU:
      if (raw_reg < 4U) {
        out.op = X86OpKind::X87_FCMOV;
        out.cc = raw_reg;  // 0=B, 1=E, 2=BE, 3=U.
        out.operand_form = X86OperandForm::REG_RM;
        return true;
      }
      if (raw_modrm == 0xE9U) {
        out.op = X86OpKind::X87_FUCOMPP;
        out.operand_form = X86OperandForm::NONE;
        out.op_size = 0U;
        out.src_size = 0U;
        return true;
      }
      return false;
    case 0xDBU:
      if (raw_reg < 4U) {
        out.op = X86OpKind::X87_FCMOV;
        out.cc = static_cast<uint8_t>(4U + raw_reg);  // 4=NB, 5=NE, 6=NBE, 7=NU.
        out.operand_form = X86OperandForm::REG_RM;
        return true;
      }
      if (raw_modrm == 0xE2U) {
        out.op = X86OpKind::X87_FNCLEX;
        out.operand_form = X86OperandForm::NONE;
        out.op_size = 0U;
        out.src_size = 0U;
        return true;
      }
      if (raw_modrm == 0xE3U) {
        out.op = X86OpKind::X87_FNINIT;
        out.operand_form = X86OperandForm::NONE;
        out.op_size = 0U;
        out.src_size = 0U;
        return true;
      }
      if (raw_reg == 5U) {
        out.op = X86OpKind::X87_FUCOMI;
        out.operand_form = X86OperandForm::REG_RM;
        return true;
      }
      if (raw_reg == 6U) {
        out.op = X86OpKind::X87_FCOMI;
        out.operand_form = X86OperandForm::REG_RM;
        return true;
      }
      return false;
    case 0xDCU:
      // Note: Intel swaps SUB/SUBR and DIV/DIVR order on DC/DE vs D8.
      switch (raw_reg) {
        case 0U:
          out.op = X86OpKind::X87_FADD;
          break;
        case 1U:
          out.op = X86OpKind::X87_FMUL;
          break;
        case 4U:
          out.op = X86OpKind::X87_FSUBR;
          break;
        case 5U:
          out.op = X86OpKind::X87_FSUB;
          break;
        case 6U:
          out.op = X86OpKind::X87_FDIVR;
          break;
        case 7U:
          out.op = X86OpKind::X87_FDIV;
          break;
        default:
          return false;
      }
      out.operand_form = X86OperandForm::RM_REG;  // dst = ST(i), src = ST(0).
      return true;
    case 0xDDU:
      switch (raw_reg) {
        case 0U:
          out.op = X86OpKind::X87_FFREE;
          break;
        case 2U:
          out.op = X86OpKind::X87_FST;
          break;
        case 3U:
          out.op = X86OpKind::X87_FSTP;
          break;
        case 4U:
          out.op = X86OpKind::X87_FUCOM;
          break;
        case 5U:
          out.op = X86OpKind::X87_FUCOMP;
          break;
        default:
          return false;
      }
      out.operand_form = X86OperandForm::RM_ONLY;
      return true;
    case 0xDEU:
      if (raw_modrm == 0xD9U) {
        out.op = X86OpKind::X87_FCOMPP;
        out.operand_form = X86OperandForm::NONE;
        out.op_size = 0U;
        out.src_size = 0U;
        return true;
      }
      switch (raw_reg) {
        case 0U:
          out.op = X86OpKind::X87_FADDP;
          break;
        case 1U:
          out.op = X86OpKind::X87_FMULP;
          break;
        case 4U:
          out.op = X86OpKind::X87_FSUBRP;
          break;
        case 5U:
          out.op = X86OpKind::X87_FSUBP;
          break;
        case 6U:
          out.op = X86OpKind::X87_FDIVRP;
          break;
        case 7U:
          out.op = X86OpKind::X87_FDIVP;
          break;
        default:
          return false;
      }
      out.operand_form = X86OperandForm::RM_REG;  // dst = ST(i), src = ST(0), then pop.
      return true;
    case 0xDFU:
      if (raw_reg == 0U) {
        out.op = X86OpKind::X87_FFREEP;
        out.operand_form = X86OperandForm::RM_ONLY;
        return true;
      }
      if (raw_modrm == 0xE0U) {
        out.op = X86OpKind::X87_FNSTSW;
        out.operand_form = X86OperandForm::REG_ONLY;
        out.reg = static_cast<uint8_t>(X86Gpr::RAX);
        out.rm = static_cast<uint8_t>(X86Gpr::RAX);
        out.op_size = 2U;
        out.src_size = 2U;
        return true;
      }
      if (raw_reg == 5U) {
        out.op = X86OpKind::X87_FUCOMIP;
        out.operand_form = X86OperandForm::REG_RM;
        return true;
      }
      if (raw_reg == 6U) {
        out.op = X86OpKind::X87_FCOMIP;
        out.operand_form = X86OperandForm::REG_RM;
        return true;
      }
      return false;
    default:
      return false;
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Top-Level Variable-Length Decoder Entrypoint
// -----------------------------------------------------------------------------

X86DecodedInsn DecodeX86Insn(const uint8_t* bytes, size_t max_len, X86ExecMode mode) noexcept {
  X86DecodedInsn out{};
  ByteReader r{bytes, max_len, 0U};

  // Track the most recent F2/F3 prefix for mandatory-prefix precedence over 66.
  uint8_t last_f2f3 = 0U;
  uint8_t byte = 0U;

  // Phase 1: Legacy prefixes and REX prefix loop.
  for (;;) {
    const X86DecodeStatus st = r.ReadByte(byte);
    if (st != X86DecodeStatus::OK) {
      return FinishError(st, out, r.pos);
    }

    switch (byte) {
      case 0xF0U:
        out.prefixes.lock = true;
        ClearRex(out.prefixes);
        continue;
      case 0xF2U:
        out.prefixes.repne = true;
        last_f2f3 = 0xF2U;
        out.prefixes.last_rep_prefix = 0xF2U;
        ClearRex(out.prefixes);
        continue;
      case 0xF3U:
        out.prefixes.rep = true;
        last_f2f3 = 0xF3U;
        out.prefixes.last_rep_prefix = 0xF3U;
        ClearRex(out.prefixes);
        continue;
      case 0x66U:
        out.prefixes.p66 = true;
        ClearRex(out.prefixes);
        continue;
      case 0x67U:
        out.prefixes.p67 = true;
        ClearRex(out.prefixes);
        continue;
      case 0x26U:
        out.prefixes.seg_override = static_cast<uint8_t>(X86Seg::ES);
        ClearRex(out.prefixes);
        continue;
      case 0x2EU:
        out.prefixes.seg_override = static_cast<uint8_t>(X86Seg::CS);
        ClearRex(out.prefixes);
        continue;
      case 0x36U:
        out.prefixes.seg_override = static_cast<uint8_t>(X86Seg::SS);
        ClearRex(out.prefixes);
        continue;
      case 0x3EU:
        out.prefixes.seg_override = static_cast<uint8_t>(X86Seg::DS);
        ClearRex(out.prefixes);
        continue;
      case 0x64U:
        out.prefixes.seg_override = static_cast<uint8_t>(X86Seg::FS);
        ClearRex(out.prefixes);
        continue;
      case 0x65U:
        out.prefixes.seg_override = static_cast<uint8_t>(X86Seg::GS);
        ClearRex(out.prefixes);
        continue;
      default:
        break;
    }

    if (mode == X86ExecMode::LONG_64 && byte >= 0x40U && byte <= 0x4FU) {
      out.prefixes.has_rex = true;
      out.prefixes.rex = byte;
      out.prefixes.rex_w = (byte & 0x08U) != 0U;
      out.prefixes.rex_r = (byte & 0x04U) != 0U;
      out.prefixes.rex_x = (byte & 0x02U) != 0U;
      out.prefixes.rex_b = (byte & 0x01U) != 0U;
      continue;
    }
    break;
  }

  out.addr_size = ComputeAddrSize(mode, out.prefixes.p67);
  out.mandatory_prefix = (last_f2f3 != 0U) ? last_f2f3 : (out.prefixes.p66 ? 0x66U : 0U);

  // Phase 2: Opcode map selection (1-byte, 0F, 0F 38, 0F 3A).
  const OpcodeTable* table = &kMap1;
  out.map = X86OpcodeMap::ONE_BYTE;
  if (byte == 0x0FU) {
    const X86DecodeStatus st = r.ReadByte(byte);
    if (st != X86DecodeStatus::OK) {
      return FinishError(st, out, r.pos);
    }
    if (byte == 0x38U) {
      out.map = X86OpcodeMap::THREE_BYTE_0F38;
      table = &kMap0F38;
      const X86DecodeStatus st2 = r.ReadByte(byte);
      if (st2 != X86DecodeStatus::OK) {
        return FinishError(st2, out, r.pos);
      }
    } else if (byte == 0x3AU) {
      out.map = X86OpcodeMap::THREE_BYTE_0F3A;
      table = &kMap0F3A;
      const X86DecodeStatus st2 = r.ReadByte(byte);
      if (st2 != X86DecodeStatus::OK) {
        return FinishError(st2, out, r.pos);
      }
    } else {
      out.map = X86OpcodeMap::TWO_BYTE_0F;
      table = &kMap0F;
    }
  }

  out.opcode = byte;
  const OpcodeEntry& entry = (*table)[byte];
  if (entry.kind == EntryKind::INVALID) {
    return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
  }

  // Phase 3: Decode ModR/M/SIB/disp when required by the table entry.
  out.op_size = ComputeOpSize(entry.size, mode, out.prefixes);
  out.src_size = (entry.src_size_fixed != 0U) ? entry.src_size_fixed : out.op_size;

  uint8_t raw_reg = 0U;
  uint8_t raw_rm = 0U;
  uint8_t raw_modrm = 0U;
  if (entry.has_modrm) {
    const bool ignore_mod = (entry.kind == EntryKind::MOV_CR || entry.kind == EntryKind::MOV_DR);
    const X86DecodeStatus st = DecodeModRm(r, mode, out, raw_reg, raw_rm, raw_modrm, ignore_mod);
    if (st != X86DecodeStatus::OK) {
      return FinishError(st, out, r.pos);
    }
  }

  // Phase 4: Resolve direct, mode-dependent, and group-dispatched opcodes.
  ImmRule imm_rule = entry.imm;
  out.op = entry.op;
  out.operand_form = entry.form;
  out.dst_is_mem = entry.dst_is_mem && (!entry.has_modrm || out.is_mem);

  switch (entry.kind) {
    case EntryKind::INVALID:
      return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);

    case EntryKind::DIRECT:
      break;

    case EntryKind::OP_REG:
      out.reg = static_cast<uint8_t>((byte & 0x07U) | (out.prefixes.rex_b ? 8U : 0U));
      break;

    case EntryKind::INVALID_IN_64:
      if (mode == X86ExecMode::LONG_64) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.seg_reg = entry.aux;
      break;

    case EntryKind::MOVSXD_OR_UD:
      if (mode != X86ExecMode::LONG_64) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.src_size = (out.op_size == 2U) ? 2U : 4U;
      break;

    case EntryKind::XCHG_OR_NOP:
      if (byte == 0x90U && !out.prefixes.rex_b) {
        out.op = (last_f2f3 == 0xF3U) ? X86OpKind::PAUSE : X86OpKind::NOP;
        out.operand_form = X86OperandForm::NONE;
      } else {
        out.op = X86OpKind::XCHG;
        out.operand_form = X86OperandForm::TWO_REGS;
        out.reg = static_cast<uint8_t>((byte & 0x07U) | (out.prefixes.rex_b ? 8U : 0U));
        out.rm = 0U;
      }
      break;

    case EntryKind::INC_DEC_OR_REX:
      if (mode == X86ExecMode::LONG_64) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.reg = static_cast<uint8_t>(byte & 0x07U);
      break;

    case EntryKind::CC_OP:
      out.cc = static_cast<uint8_t>(byte & 0x0FU);
      break;

    case EntryKind::SEG_STACK_OP:
      out.seg_reg = entry.aux;
      break;

    case EntryKind::MOV_CR:
    case EntryKind::MOV_DR:
      break;

    case EntryKind::MOV_FROM_SREG:
      if (raw_reg >= 6U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::MOV_FROM_SREG;
      out.operand_form = X86OperandForm::RM_REG;
      out.seg_reg = raw_reg;
      out.op_size = out.is_mem ? 2U : out.op_size;
      out.src_size = 2U;
      out.dst_is_mem = out.is_mem;
      break;

    case EntryKind::MOV_TO_SREG:
      // Reject reserved segment indices and `CS` (index 1).
      if (raw_reg >= 6U || raw_reg == 1U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::MOV_TO_SREG;
      out.operand_form = X86OperandForm::REG_RM;
      out.seg_reg = raw_reg;
      out.op_size = 2U;
      out.src_size = 2U;
      out.dst_is_mem = false;
      break;

    case EntryKind::LEA_OP:
      if (!out.is_mem) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::LEA;
      out.operand_form = X86OperandForm::REG_RM;
      out.dst_is_mem = false;
      break;

    case EntryKind::MOVBE_LOAD:
    case EntryKind::MOVBE_STORE:
      // `F2 [66] 0F 38 F0/F1` is CRC32; `[66] 0F 38 F0/F1` is MOVBE (mem only); `F3` is #UD.
      if (out.prefixes.lock || last_f2f3 == 0xF3U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      if (last_f2f3 == 0xF2U) {
        out.op = X86OpKind::CRC32;
        out.operand_form = X86OperandForm::REG_RM;
        out.dst_is_mem = false;
        out.op_size = out.prefixes.rex_w ? 8U : 4U;
        if (entry.kind == EntryKind::MOVBE_LOAD) {
          out.src_size = 1U;
        } else {
          out.src_size = out.prefixes.rex_w ? 8U : (out.prefixes.p66 ? 2U : 4U);
        }
      } else if (!out.is_mem) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::POPCNT_F3:
      if (last_f2f3 != 0xF3U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::BSF_OR_TZCNT:
      out.op = (last_f2f3 == 0xF3U) ? X86OpKind::TZCNT : X86OpKind::BSF;
      break;

    case EntryKind::BSR_OR_LZCNT:
      out.op = (last_f2f3 == 0xF3U) ? X86OpKind::LZCNT : X86OpKind::BSR;
      break;

    case EntryKind::GRP1: {
      if (entry.aux == 1U && mode == X86ExecMode::LONG_64) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      constexpr std::array<X86OpKind, 8> kGrp1 = {
          X86OpKind::ADD, X86OpKind::OR,  X86OpKind::ADC, X86OpKind::SBB,
          X86OpKind::AND, X86OpKind::SUB, X86OpKind::XOR, X86OpKind::CMP,
      };
      out.op = kGrp1[raw_reg];
      out.operand_form = X86OperandForm::RM_IMM;
      out.dst_is_mem = out.is_mem && (out.op != X86OpKind::CMP);
      break;
    }

    case EntryKind::GRP1A:
      if (raw_reg != 0U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::POP;
      out.operand_form = X86OperandForm::RM_ONLY;
      out.dst_is_mem = out.is_mem;
      break;

    case EntryKind::GRP2: {
      // `/6` is the architectural `SAL`/`SHL` alias.
      constexpr std::array<X86OpKind, 8> kGrp2 = {
          X86OpKind::ROL, X86OpKind::ROR, X86OpKind::RCL, X86OpKind::RCR,
          X86OpKind::SHL, X86OpKind::SHR, X86OpKind::SHL, X86OpKind::SAR,
      };
      out.op = kGrp2[raw_reg];
      out.dst_is_mem = out.is_mem;
      if (entry.aux == 0U) {
        out.operand_form = X86OperandForm::RM_IMM;
      } else if (entry.aux == 1U) {
        out.operand_form = X86OperandForm::RM_IMM;
        out.has_imm = true;
        out.imm_size = 0U;
        out.imm = 1ULL;
      } else {
        out.operand_form = X86OperandForm::RM_CL;
      }
      break;
    }

    case EntryKind::GRP3:
      switch (raw_reg) {
        case 0U:
        case 1U:  // Undocumented architectural alias for `TEST r/m, imm`.
          out.op = X86OpKind::TEST;
          out.operand_form = X86OperandForm::RM_IMM;
          out.dst_is_mem = false;
          break;
        case 2U:
          out.op = X86OpKind::NOT;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.dst_is_mem = out.is_mem;
          imm_rule = ImmRule::NONE;
          break;
        case 3U:
          out.op = X86OpKind::NEG;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.dst_is_mem = out.is_mem;
          imm_rule = ImmRule::NONE;
          break;
        case 4U:
          out.op = X86OpKind::MUL;
          out.operand_form = X86OperandForm::RM_ONLY;
          imm_rule = ImmRule::NONE;
          break;
        case 5U:
          out.op = X86OpKind::IMUL;
          out.operand_form = X86OperandForm::RM_ONLY;
          imm_rule = ImmRule::NONE;
          break;
        case 6U:
          out.op = X86OpKind::DIV;
          out.operand_form = X86OperandForm::RM_ONLY;
          imm_rule = ImmRule::NONE;
          break;
        case 7U:
          out.op = X86OpKind::IDIV;
          out.operand_form = X86OperandForm::RM_ONLY;
          imm_rule = ImmRule::NONE;
          break;
        default:
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::GRP4:
      if (raw_reg == 0U) {
        out.op = X86OpKind::INC;
      } else if (raw_reg == 1U) {
        out.op = X86OpKind::DEC;
      } else {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.operand_form = X86OperandForm::RM_ONLY;
      out.dst_is_mem = out.is_mem;
      break;

    case EntryKind::GRP5:
      switch (raw_reg) {
        case 0U:
          out.op = X86OpKind::INC;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.dst_is_mem = out.is_mem;
          break;
        case 1U:
          out.op = X86OpKind::DEC;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.dst_is_mem = out.is_mem;
          break;
        case 2U:
          out.op = X86OpKind::CALL;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = ComputeOpSize(OpSizeRule::NO_W_64, mode, out.prefixes);
          out.src_size = out.op_size;
          break;
        case 3U:
          if (!out.is_mem) {
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
          }
          out.op = X86OpKind::CALL_FAR;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes);
          out.src_size = out.op_size;
          break;
        case 4U:
          out.op = X86OpKind::JMP;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = ComputeOpSize(OpSizeRule::NO_W_64, mode, out.prefixes);
          out.src_size = out.op_size;
          break;
        case 5U:
          if (!out.is_mem) {
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
          }
          out.op = X86OpKind::JMP_FAR;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes);
          out.src_size = out.op_size;
          break;
        case 6U:
          out.op = X86OpKind::PUSH;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = ComputeOpSize(OpSizeRule::DEFAULT_64_STACK, mode, out.prefixes);
          out.src_size = out.op_size;
          break;
        default:
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::GRP6:
      switch (raw_reg) {
        case 0U:
          out.op = X86OpKind::SLDT;
          out.dst_is_mem = out.is_mem;
          out.op_size = out.is_mem ? 2U : ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes);
          break;
        case 1U:
          out.op = X86OpKind::STR;
          out.dst_is_mem = out.is_mem;
          out.op_size = out.is_mem ? 2U : ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes);
          break;
        case 2U:
          out.op = X86OpKind::LLDT;
          out.op_size = 2U;
          break;
        case 3U:
          out.op = X86OpKind::LTR;
          out.op_size = 2U;
          break;
        case 4U:
          out.op = X86OpKind::VERR;
          out.op_size = 2U;
          break;
        case 5U:
          out.op = X86OpKind::VERW;
          out.op_size = 2U;
          break;
        default:
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.src_size = out.op_size;
      out.operand_form = X86OperandForm::RM_ONLY;
      break;

    case EntryKind::GRP7:
      if (!out.is_mem) {
        switch (raw_modrm) {
          case 0xF8U:
            if (mode != X86ExecMode::LONG_64) {
              return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
            }
            out.op = X86OpKind::SWAPGS;
            out.operand_form = X86OperandForm::NONE;
            break;
          case 0xF9U:
            out.op = X86OpKind::RDTSCP;
            out.operand_form = X86OperandForm::NONE;
            break;
          case 0xCAU:
            out.op = X86OpKind::CLAC;
            out.operand_form = X86OperandForm::NONE;
            break;
          case 0xCBU:
            out.op = X86OpKind::STAC;
            out.operand_form = X86OperandForm::NONE;
            break;
          default:
            if (raw_reg == 4U) {
              // Register `SMSW`: `0F 01 /4` (writes `op_size`-wide low CR0 bits).
              out.op = X86OpKind::SMSW;
              out.operand_form = X86OperandForm::RM_ONLY;
              out.op_size = ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes);
              out.src_size = 2U;
            } else if (raw_reg == 6U) {
              // Register `LMSW`: `0F 01 /6` (e.g. Linux `trampoline_64.S` `lmsw %ax`).
              out.op = X86OpKind::LMSW;
              out.operand_form = X86OperandForm::RM_ONLY;
              out.op_size = 2U;
              out.src_size = 2U;
            } else {
              return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
            }
            break;
        }
      } else {
        // `SGDT`/`SIDT`/`LGDT`/`LIDT`: always 10 bytes in `LONG_64` (even without `REX.W`),
        // 6 bytes with 24-bit base mask when `op_size == 2`, or full 32-bit base when `op_size ==
        // 4`.
        const uint8_t dt_op_size = (mode == X86ExecMode::LONG_64)
                                       ? 8U
                                       : ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes);
        switch (raw_reg) {
          case 0U:
            out.op = X86OpKind::SGDT;
            out.dst_is_mem = true;
            out.op_size = dt_op_size;
            out.src_size = dt_op_size;
            break;
          case 1U:
            out.op = X86OpKind::SIDT;
            out.dst_is_mem = true;
            out.op_size = dt_op_size;
            out.src_size = dt_op_size;
            break;
          case 2U:
            out.op = X86OpKind::LGDT;
            out.op_size = dt_op_size;
            out.src_size = dt_op_size;
            break;
          case 3U:
            out.op = X86OpKind::LIDT;
            out.op_size = dt_op_size;
            out.src_size = dt_op_size;
            break;
          case 4U:
            out.op = X86OpKind::SMSW;
            out.dst_is_mem = true;
            out.op_size = 2U;
            out.src_size = 2U;
            break;
          case 6U:
            out.op = X86OpKind::LMSW;
            out.op_size = 2U;
            out.src_size = 2U;
            break;
          case 7U:
            out.op = X86OpKind::INVLPG;
            break;
          default:
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
        out.operand_form = X86OperandForm::RM_ONLY;
      }
      break;

    case EntryKind::GRP8:
      switch (raw_reg) {
        case 4U:
          out.op = X86OpKind::BT;
          out.dst_is_mem = false;
          break;
        case 5U:
          out.op = X86OpKind::BTS;
          out.dst_is_mem = out.is_mem;
          break;
        case 6U:
          out.op = X86OpKind::BTR;
          out.dst_is_mem = out.is_mem;
          break;
        case 7U:
          out.op = X86OpKind::BTC;
          out.dst_is_mem = out.is_mem;
          break;
        default:
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.operand_form = X86OperandForm::RM_IMM;
      break;

    case EntryKind::GRP9:
      if (raw_reg != 1U || !out.is_mem) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = (out.prefixes.rex_w && mode == X86ExecMode::LONG_64) ? X86OpKind::CMPXCHG16B
                                                                    : X86OpKind::CMPXCHG8B;
      out.op_size = 8U;
      out.src_size = 8U;
      out.dst_is_mem = true;
      out.operand_form = X86OperandForm::RM_ONLY;
      break;

    case EntryKind::GRP11:
      if (raw_reg != 0U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::MOV;
      out.operand_form = X86OperandForm::RM_IMM;
      out.dst_is_mem = out.is_mem;
      break;

    case EntryKind::GRP15:
      if (!out.is_mem) {
        if (last_f2f3 == 0xF3U && !out.prefixes.p66 && mode == X86ExecMode::LONG_64) {
          constexpr std::array<X86OpKind, 4> kFsGsBase = {
              X86OpKind::RDFSBASE,
              X86OpKind::RDGSBASE,
              X86OpKind::WRFSBASE,
              X86OpKind::WRGSBASE,
          };
          if (raw_reg >= 4U) {
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
          }
          out.op = kFsGsBase[raw_reg];
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = out.prefixes.rex_w ? 8U : 4U;
          out.src_size = out.op_size;
        } else if (last_f2f3 == 0U && !out.prefixes.p66) {
          switch (raw_reg) {
            case 5U:
              out.op = X86OpKind::LFENCE;
              break;
            case 6U:
              out.op = X86OpKind::MFENCE;
              break;
            case 7U:
              out.op = X86OpKind::SFENCE;
              break;
            default:
              return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
          }
          out.operand_form = X86OperandForm::NONE;
        } else {
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
      } else {
        if (out.prefixes.lock) {
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
        if (raw_reg < 4U && out.mandatory_prefix == 0U) {
          constexpr std::array<X86OpKind, 4> kFxState = {
              X86OpKind::FXSAVE,
              X86OpKind::FXRSTOR,
              X86OpKind::LDMXCSR,
              X86OpKind::STMXCSR,
          };
          out.op = kFxState[raw_reg];
          out.operand_form = X86OperandForm::RM_ONLY;
          out.dst_is_mem = (raw_reg == 0U || raw_reg == 3U);
          out.op_size = (raw_reg < 2U) ? (out.prefixes.rex_w ? 8U : 4U) : 4U;
          out.src_size = out.op_size;
        } else if (raw_reg == 7U && last_f2f3 == 0U) {
          out.op = out.prefixes.p66 ? X86OpKind::CLFLUSHOPT : X86OpKind::CLFLUSH;
          out.operand_form = X86OperandForm::RM_ONLY;
        } else {
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
      }
      break;

    case EntryKind::NO_LOCK_OP:
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::X87_ESC:
      if (out.prefixes.lock || !DecodeX87Escape(byte, raw_modrm, raw_reg, raw_rm, out)) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::PREFETCH_OP:
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::PREFETCH;
      out.operand_form = X86OperandForm::RM_ONLY;
      out.dst_is_mem = false;
      break;

    case EntryKind::EMMS_OP:
      if (out.prefixes.lock || out.mandatory_prefix != 0U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::EMMS;
      out.operand_form = X86OperandForm::NONE;
      break;

    case EntryKind::MOVNTI_OP:
      if (out.prefixes.lock || out.mandatory_prefix != 0U || !out.is_mem) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = X86OpKind::MOVNTI;
      out.operand_form = X86OperandForm::RM_REG;
      out.dst_is_mem = true;
      out.op_size = out.prefixes.rex_w ? 8U : 4U;
      out.src_size = out.op_size;
      break;

    case EntryKind::GRP12:
    case EntryKind::GRP13:
    case EntryKind::GRP14: {
      if (out.prefixes.lock || out.is_mem ||
          (out.mandatory_prefix != 0U && out.mandatory_prefix != 0x66U)) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      const bool is_xmm = (out.mandatory_prefix == 0x66U);
      X86OpKind shift_op = X86OpKind::INVALID;
      if (entry.kind == EntryKind::GRP12) {
        if (raw_reg == 2U) {
          shift_op = X86OpKind::PSRLW;
        } else if (raw_reg == 4U) {
          shift_op = X86OpKind::PSRAW;
        } else if (raw_reg == 6U) {
          shift_op = X86OpKind::PSLLW;
        }
      } else if (entry.kind == EntryKind::GRP13) {
        if (raw_reg == 2U) {
          shift_op = X86OpKind::PSRLD;
        } else if (raw_reg == 4U) {
          shift_op = X86OpKind::PSRAD;
        } else if (raw_reg == 6U) {
          shift_op = X86OpKind::PSLLD;
        }
      } else {
        if (raw_reg == 2U) {
          shift_op = X86OpKind::PSRLQ;
        } else if (raw_reg == 3U && is_xmm) {
          shift_op = X86OpKind::PSRLDQ;
        } else if (raw_reg == 6U) {
          shift_op = X86OpKind::PSLLQ;
        } else if (raw_reg == 7U && is_xmm) {
          shift_op = X86OpKind::PSLLDQ;
        }
      }
      if (shift_op == X86OpKind::INVALID) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = shift_op;
      out.operand_form = X86OperandForm::RM_IMM;
      out.dst_is_mem = false;
      out.op_size = is_xmm ? 16U : 8U;
      out.src_size = out.op_size;
      break;
    }

    case EntryKind::SIMD_MMX_OR_66: {
      if (out.prefixes.lock || (out.mandatory_prefix != 0U && out.mandatory_prefix != 0x66U)) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      const bool is_xmm = (out.mandatory_prefix == 0x66U);
      out.op_size = is_xmm ? 16U : 8U;
      out.src_size = (!is_xmm && (entry.aux & kSimdMmxSrc4) != 0U) ? 4U : out.op_size;
      out.dst_is_mem = false;
      break;
    }

    case EntryKind::SIMD_66_ONLY: {
      if (out.prefixes.lock || out.mandatory_prefix != 0x66U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      if ((entry.aux & kSimdMemOnly) != 0U && !out.is_mem) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      uint8_t src_sz = 16U;
      if ((entry.aux & kSimdSrc1) != 0U) {
        src_sz = 1U;
      } else if ((entry.aux & kSimdSrc2) != 0U) {
        src_sz = 2U;
      } else if ((entry.aux & kSimdSrc4) != 0U) {
        src_sz = 4U;
      } else if ((entry.aux & kSimdSrc8) != 0U) {
        src_sz = 8U;
      }
      if ((entry.aux & kSimdOpMatchesSrc) != 0U) {
        out.op_size = src_sz;
        out.src_size = 16U;
      } else {
        out.op_size = 16U;
        out.src_size = src_sz;
      }
      out.dst_is_mem = ((entry.aux & kSimdDstIsMem) != 0U) && out.is_mem;
      break;
    }

    case EntryKind::SIMD_QUAD: {
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      const SimdQuadEntry& q = kSimdQuadTable[entry.aux];
      X86OpKind qop = X86OpKind::INVALID;
      uint8_t qsz = 0U;
      uint8_t qsrc = 0U;
      switch (out.mandatory_prefix) {
        case 0x00U:
          qop = q.op_none;
          qsz = q.op_sz_none;
          qsrc = q.src_sz_none;
          break;
        case 0x66U:
          qop = q.op_66;
          qsz = q.op_sz_66;
          qsrc = q.src_sz_66;
          break;
        case 0xF3U:
          qop = q.op_f3;
          qsz = q.op_sz_f3;
          qsrc = q.src_sz_f3;
          break;
        case 0xF2U:
          qop = q.op_f2;
          qsz = q.op_sz_f2;
          qsrc = q.src_sz_f2;
          break;
        default:
          break;
      }
      if (qop == X86OpKind::INVALID) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      if (((q.flags & kSimdQuadRegOnly) != 0U && out.is_mem) ||
          ((q.flags & kSimdQuadMemOnly) != 0U && !out.is_mem)) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = qop;
      out.operand_form = q.form;
      out.op_size = qsz;
      out.src_size = qsrc;
      out.dst_is_mem = ((q.flags & kSimdQuadDstIsMem) != 0U) && out.is_mem;
      break;
    }

    case EntryKind::SIMD_12:
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.operand_form = X86OperandForm::REG_RM;
      out.dst_is_mem = false;
      switch (out.mandatory_prefix) {
        case 0x00U:
          out.op = out.is_mem ? X86OpKind::MOVLPS : X86OpKind::MOVHLPS;
          out.op_size = out.is_mem ? 8U : 16U;
          out.src_size = out.op_size;
          break;
        case 0x66U:
          if (!out.is_mem) {
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
          }
          out.op = X86OpKind::MOVLPD;
          out.op_size = 8U;
          out.src_size = 8U;
          break;
        case 0xF3U:
          out.op = X86OpKind::MOVSLDUP;
          out.op_size = 16U;
          out.src_size = 16U;
          break;
        case 0xF2U:
          out.op = X86OpKind::MOVDDUP;
          out.op_size = 16U;
          out.src_size = 8U;
          break;
        default:
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::SIMD_16:
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.operand_form = X86OperandForm::REG_RM;
      out.dst_is_mem = false;
      switch (out.mandatory_prefix) {
        case 0x00U:
          out.op = out.is_mem ? X86OpKind::MOVHPS : X86OpKind::MOVLHPS;
          out.op_size = out.is_mem ? 8U : 16U;
          out.src_size = out.op_size;
          break;
        case 0x66U:
          if (!out.is_mem) {
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
          }
          out.op = X86OpKind::MOVHPD;
          out.op_size = 8U;
          out.src_size = 8U;
          break;
        case 0xF3U:
          out.op = X86OpKind::MOVSHDUP;
          out.op_size = 16U;
          out.src_size = 16U;
          break;
        default:
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::SIMD_CVT_SI: {
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      const uint8_t gpr_sz = out.prefixes.rex_w ? 8U : 4U;
      out.operand_form = X86OperandForm::REG_RM;
      out.dst_is_mem = false;
      if (byte == 0x2AU) {
        switch (out.mandatory_prefix) {
          case 0x00U:
            out.op = X86OpKind::CVTPI2PS;
            out.op_size = 16U;
            out.src_size = 8U;
            break;
          case 0x66U:
            out.op = X86OpKind::CVTPI2PD;
            out.op_size = 16U;
            out.src_size = 8U;
            break;
          case 0xF3U:
            out.op = X86OpKind::CVTSI2SS;
            out.op_size = 4U;
            out.src_size = gpr_sz;
            break;
          case 0xF2U:
            out.op = X86OpKind::CVTSI2SD;
            out.op_size = 8U;
            out.src_size = gpr_sz;
            break;
          default:
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
      } else {
        const bool trunc = (byte == 0x2CU);
        switch (out.mandatory_prefix) {
          case 0x00U:
            out.op = trunc ? X86OpKind::CVTTPS2PI : X86OpKind::CVTPS2PI;
            out.op_size = 8U;
            out.src_size = 8U;
            break;
          case 0x66U:
            out.op = trunc ? X86OpKind::CVTTPD2PI : X86OpKind::CVTPD2PI;
            out.op_size = 8U;
            out.src_size = 16U;
            break;
          case 0xF3U:
            out.op = trunc ? X86OpKind::CVTTSS2SI : X86OpKind::CVTSS2SI;
            out.op_size = gpr_sz;
            out.src_size = 4U;
            break;
          case 0xF2U:
            out.op = trunc ? X86OpKind::CVTTSD2SI : X86OpKind::CVTSD2SI;
            out.op_size = gpr_sz;
            out.src_size = 8U;
            break;
          default:
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
      }
      break;
    }

    case EntryKind::SIMD_MOVD_LOAD:
      if (out.prefixes.lock || (out.mandatory_prefix != 0U && out.mandatory_prefix != 0x66U)) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = out.prefixes.rex_w ? X86OpKind::MOVQ : X86OpKind::MOVD;
      out.operand_form = X86OperandForm::REG_RM;
      out.op_size = out.prefixes.rex_w ? 8U : 4U;
      out.src_size = out.op_size;
      out.dst_is_mem = false;
      break;

    case EntryKind::SIMD_MOVD_STORE:
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      if (out.mandatory_prefix == 0xF3U) {
        out.op = X86OpKind::MOVQ;
        out.operand_form = X86OperandForm::REG_RM;
        out.op_size = 8U;
        out.src_size = 8U;
        out.dst_is_mem = false;
      } else if (out.mandatory_prefix == 0U || out.mandatory_prefix == 0x66U) {
        out.op = out.prefixes.rex_w ? X86OpKind::MOVQ : X86OpKind::MOVD;
        out.operand_form = X86OperandForm::RM_REG;
        out.op_size = out.prefixes.rex_w ? 8U : 4U;
        out.src_size = out.op_size;
        out.dst_is_mem = out.is_mem;
      } else {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::SIMD_D6:
      if (out.prefixes.lock) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      if (out.mandatory_prefix == 0x66U) {
        out.op = X86OpKind::MOVQ;
        out.operand_form = X86OperandForm::RM_REG;
        out.op_size = 8U;
        out.src_size = 8U;
        out.dst_is_mem = out.is_mem;
      } else if (out.mandatory_prefix == 0xF3U) {
        if (out.is_mem) {
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
        out.op = X86OpKind::MOVQ2DQ;
        out.operand_form = X86OperandForm::REG_RM;
        out.op_size = 16U;
        out.src_size = 8U;
        out.dst_is_mem = false;
      } else if (out.mandatory_prefix == 0xF2U) {
        if (out.is_mem) {
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
        out.op = X86OpKind::MOVDQ2Q;
        out.operand_form = X86OperandForm::REG_RM;
        out.op_size = 8U;
        out.src_size = 16U;
        out.dst_is_mem = false;
      } else {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      break;

    case EntryKind::SIMD_PEXTR_DQ:
      if (out.prefixes.lock || out.mandatory_prefix != 0x66U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = out.prefixes.rex_w ? X86OpKind::PEXTRQ : X86OpKind::PEXTRD;
      out.operand_form = X86OperandForm::RM_REG;
      out.op_size = out.prefixes.rex_w ? 8U : 4U;
      out.src_size = 16U;
      out.dst_is_mem = out.is_mem;
      break;

    case EntryKind::SIMD_PINSR_DQ:
      if (out.prefixes.lock || out.mandatory_prefix != 0x66U) {
        return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
      }
      out.op = out.prefixes.rex_w ? X86OpKind::PINSRQ : X86OpKind::PINSRD;
      out.operand_form = X86OperandForm::REG_RM;
      out.op_size = 16U;
      out.src_size = out.prefixes.rex_w ? 8U : 4U;
      out.dst_is_mem = false;
      break;
  }

  // Phase 5: Read immediate or relative branch offset (if any).
  const X86DecodeStatus imm_st = DecodeImm(r, imm_rule, mode, out);
  if (imm_st != X86DecodeStatus::OK) {
    return FinishError(imm_st, out, r.pos);
  }

  out.status = X86DecodeStatus::OK;
  out.length = static_cast<uint8_t>(r.pos);
  return out;
}

}  // namespace prism
