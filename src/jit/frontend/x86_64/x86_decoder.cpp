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
  MOVBE_LOAD,      // 0F 38 F0 (no F2/F3, mem only).
  MOVBE_STORE,     // 0F 38 F1 (no F2/F3, mem only).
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
  t[0xC6] = Grp(EntryKind::GRP11, OpSizeRule::BYTE, ImmRule::IMM_8U);
  t[0xC7] = Grp(EntryKind::GRP11, OpSizeRule::FULL, ImmRule::IMM_Z);
  t[0xC9] = Direct(X86OpKind::LEAVE, X86OperandForm::NONE, OpSizeRule::DEFAULT_64_STACK);
  t[0xCC] = Direct(X86OpKind::INT3, X86OperandForm::NONE, OpSizeRule::NONE);
  t[0xCD] = Direct(X86OpKind::INT, X86OperandForm::IMM_ONLY, OpSizeRule::NONE, ImmRule::IMM_8U);
  t[0xCF] = Direct(X86OpKind::IRET, X86OperandForm::NONE, OpSizeRule::FULL);

  // D0..D3: Grp2 shift/rotate by 1 (aux=1) or CL (aux=2).
  t[0xD0] = Grp(EntryKind::GRP2, OpSizeRule::BYTE, ImmRule::NONE, 1U);
  t[0xD1] = Grp(EntryKind::GRP2, OpSizeRule::FULL, ImmRule::NONE, 1U);
  t[0xD2] = Grp(EntryKind::GRP2, OpSizeRule::BYTE, ImmRule::NONE, 2U);
  t[0xD3] = Grp(EntryKind::GRP2, OpSizeRule::FULL, ImmRule::NONE, 2U);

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
  t[0x07] = Direct(X86OpKind::SYSRET);
  t[0x0B] = Direct(X86OpKind::UD2);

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

  // MSRs and TSC.
  t[0x30] = Direct(X86OpKind::WRMSR);
  t[0x31] = Direct(X86OpKind::RDTSC);
  t[0x32] = Direct(X86OpKind::RDMSR);

  // 0F 40..4F: CMOVcc.
  for (size_t i = 0; i < 16; ++i) {
    t[0x40 + i] =
        CcEntry(X86OpKind::CMOVCC, X86OperandForm::REG_RM, OpSizeRule::FULL, ImmRule::NONE, true);
  }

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
  t[0xC7] = Grp(EntryKind::GRP9);
  for (size_t i = 0; i < 8; ++i) {
    t[0xC8 + i] = OpReg(X86OpKind::BSWAP, X86OperandForm::REG_ONLY, OpSizeRule::FULL);
  }

  return t;
}

consteval OpcodeTable BuildMap0F38() {
  OpcodeTable t{};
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
  // Reserved for Phase 2 SSE4.1/4.2 3-byte `0F 3A` immediate encodings.
  return OpcodeTable{};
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
        ClearRex(out.prefixes);
        continue;
      case 0xF3U:
        out.prefixes.rep = true;
        last_f2f3 = 0xF3U;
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
      // `F2 0F 38 F0/F1` is CRC32, `F3` is #UD, and register forms are #UD.
      if (last_f2f3 != 0U || !out.is_mem) {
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
        case 4U:
          out.op = X86OpKind::JMP;
          out.operand_form = X86OperandForm::RM_ONLY;
          out.op_size = ComputeOpSize(OpSizeRule::NO_W_64, mode, out.prefixes);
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
            break;
          case 0xF9U:
            out.op = X86OpKind::RDTSCP;
            break;
          case 0xCAU:
            out.op = X86OpKind::CLAC;
            break;
          case 0xCBU:
            out.op = X86OpKind::STAC;
            break;
          default:
            return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
        out.operand_form = X86OperandForm::NONE;
      } else {
        switch (raw_reg) {
          case 0U:
            out.op = X86OpKind::SGDT;
            out.dst_is_mem = true;
            break;
          case 1U:
            out.op = X86OpKind::SIDT;
            out.dst_is_mem = true;
            break;
          case 2U:
            out.op = X86OpKind::LGDT;
            break;
          case 3U:
            out.op = X86OpKind::LIDT;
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
        if (raw_reg == 7U && last_f2f3 == 0U) {
          out.op = out.prefixes.p66 ? X86OpKind::CLFLUSHOPT : X86OpKind::CLFLUSH;
          out.operand_form = X86OperandForm::RM_ONLY;
        } else {
          return FinishError(X86DecodeStatus::INVALID_UD, out, r.pos);
        }
      }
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
