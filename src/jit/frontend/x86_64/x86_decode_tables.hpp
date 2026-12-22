#pragma once

// =============================================================================
// jit/frontend/x86_64/x86_decode_tables.hpp — Shared x86_64 Decode Table Types
// =============================================================================
//
// Internal header shared exclusively among the x86_64 decoder translation units
// (`x86_decode_tables.cpp`, `x86_decode_x87.cpp`, and `x86_decoder.cpp`):
//   - Compact `constexpr` opcode map entry schema (`OpSizeRule`, `ImmRule`,
//     `EntryKind`, `SimdEntryFlag`, `SimdQuadEntry`, `SimdQuadFlag`,
//     `OpcodeEntry`, `OpcodeTable`).
//   - `ByteReader` enforcing the architectural 15-byte limit before `max_len`.
//   - `constexpr` operand/address width, REX-clearing, and sign-extension helpers.
//   - `extern const` declarations for the `.rodata` compile-time tables
//     (`kMap1`, `kMap0F`, `kMap0F38`, `kMap0F3A`, `kSimdQuadTable`).
//   - Internal declarations for `DecodeModRmSib` and `DecodeX87Escape`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "jit/frontend/x86_64/x86_decoder.hpp"

namespace prism::x86_dec_detail {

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

// -----------------------------------------------------------------------------
// Compile-Time Opcode Maps (Defined `constinit` in `x86_decode_tables.cpp`)
// -----------------------------------------------------------------------------

extern const std::array<SimdQuadEntry, 42> kSimdQuadTable;
extern const OpcodeTable kMap1;
extern const OpcodeTable kMap0F;
extern const OpcodeTable kMap0F38;
extern const OpcodeTable kMap0F3A;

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
// Internal Sub-Decoder Entrypoints
// -----------------------------------------------------------------------------

X86DecodeStatus DecodeModRmSib(ByteReader& r, X86ExecMode mode, X86DecodedInsn& out,
                               uint8_t& raw_reg, uint8_t& raw_rm, uint8_t& raw_modrm,
                               bool ignore_mod) noexcept;

bool DecodeX87Escape(uint8_t esc, uint8_t raw_modrm, uint8_t raw_reg, uint8_t raw_rm,
                     X86DecodedInsn& out) noexcept;

}  // namespace prism::x86_dec_detail
