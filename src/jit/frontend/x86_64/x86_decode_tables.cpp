// =============================================================================
// jit/frontend/x86_64/x86_decode_tables.cpp — Compile-Time x86_64 Opcode Maps
// =============================================================================
//
// Defines the four 256-entry opcode maps (`kMap1`, `kMap0F`, `kMap0F38`,
// `kMap0F3A`) and `kSimdQuadTable` once in `.rodata` using `constinit const`
// and `consteval` builders so there is zero runtime initialization overhead.
// =============================================================================

#include "jit/frontend/x86_64/x86_decode_tables.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace prism::x86_dec_detail {
namespace {

// -----------------------------------------------------------------------------
// `constexpr` Table Entry Constructors
// -----------------------------------------------------------------------------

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
// Compile-Time 4-Map Opcode Table Builders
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

}  // namespace

// -----------------------------------------------------------------------------
// `.rodata` Table Definitions (`constinit` Guarantees Zero Dynamic Init)
// -----------------------------------------------------------------------------

constinit const std::array<SimdQuadEntry, 42> kSimdQuadTable = {{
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

constinit const OpcodeTable kMap1 = BuildMap1();
constinit const OpcodeTable kMap0F = BuildMap0F();
constinit const OpcodeTable kMap0F38 = BuildMap0F38();
constinit const OpcodeTable kMap0F3A = BuildMap0F3A();

}  // namespace prism::x86_dec_detail
