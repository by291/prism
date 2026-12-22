// =============================================================================
// jit/frontend/x86_64/x86_decoder.cpp — Table-Driven x86_64 Instruction Decoder
// =============================================================================
//
// Implements `DecodeX86Insn` and `DecodeModRmSib` using the compile-time
// `.rodata` opcode maps (`x86_decode_tables.{hpp,cpp}`) and the dedicated x87
// escape decoder (`x86_decode_x87.cpp`).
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
#include <cstddef>
#include <cstdint>

#include "jit/frontend/x86_64/x86_decode_tables.hpp"

namespace prism {
namespace x86_dec_detail {

// -----------------------------------------------------------------------------
// ModR/M, SIB, and Displacement Decoder
// -----------------------------------------------------------------------------

X86DecodeStatus DecodeModRmSib(ByteReader& r, X86ExecMode mode, X86DecodedInsn& out,
                               uint8_t& raw_reg, uint8_t& raw_rm, uint8_t& raw_modrm,
                               bool ignore_mod) noexcept {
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

}  // namespace x86_dec_detail

namespace {

using namespace x86_dec_detail;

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
    const X86DecodeStatus st = DecodeModRmSib(r, mode, out, raw_reg, raw_rm, raw_modrm, ignore_mod);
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
