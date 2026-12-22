// =============================================================================
// jit/frontend/x86_64/x86_decode_x87.cpp — Dedicated x87 Escape Decoder
// =============================================================================
//
// Decodes x87 FPU escape opcodes (`0xD8..0xDF`) in both memory (`mod != 3`)
// and register (`mod == 3`, `raw_modrm >= 0xC0`) forms, recording the
// architectural 11-bit `x87_fop` value for `FXSAVE`/`FNSAVE`/`FNSTENV`.
// =============================================================================

#include "jit/frontend/x86_64/x86_decode_tables.hpp"

#include <array>
#include <cstdint>

namespace prism::x86_dec_detail {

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

}  // namespace prism::x86_dec_detail
