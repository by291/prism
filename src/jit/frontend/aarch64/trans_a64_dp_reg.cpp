// =============================================================================
// jit/frontend/aarch64/trans_a64_dp_reg.cpp — Data Processing (Register & CRC32)
// =============================================================================
//
// Lowers AArch64 Data Processing (Register) and `FEAT_CRC32` instructions:
//   - Logical (shifted register): `AND`/`BIC`/`ORR`/`ORN`/`EOR`/`EON`/`ANDS`/`BICS`
//   - Add/subtract (shifted & extended register): `ADD`/`ADDS`/`SUB`/`SUBS`
//   - Add/subtract with carry: `ADC`/`ADCS`/`SBC`/`SBCS`
//   - Conditional compare & select: `CCMN`/`CCMP` (reg/imm), `CSEL`/`CSINC`/`CSINV`/`CSNEG`
//   - 2-source & 1-source integer ops: `UDIV`/`SDIV`, `LSLV`/`LSRV`/`ASRV`/`RORV`,
//     `RBIT`/`REV16`/`REV32`/`REV`/`CLZ`/`CLS`
//   - 3-source multiply-accumulate: `MADD`/`MSUB`/`SMADDL`/`SMSUBL`/`UMADDL`/`UMSUBL`,
//     `SMULH`/`UMULH`
//   - `FEAT_CRC32`: `CRC32{B,H,W,X}` and `CRC32C{B,H,W,X}` via C-ABI helper.
// =============================================================================

#include <cstdint>

#include "jit/frontend/aarch64/a64_translator_internal.hpp"

namespace prism {

namespace {

// Applies A64 shifted-register shift (`0=LSL`, `1=LSR`, `2=ASR`, `3=ROR`).
IrTemp EmitShiftReg(IrBuilder& b, IrTemp val, uint8_t shift_type, uint8_t amount, bool is64) {
  if (amount == 0U) {
    return val;
  }
  const IrTemp sh = b.EmitConst(amount);
  IrTemp out = kInvalidTemp;
  switch (shift_type & 3U) {
    case 0U:  // LSL
      out = b.EmitAlu(is64 ? IrOp::SHL : IrOp::SHL_W, val, sh);
      break;
    case 1U:  // LSR
      out = b.EmitAlu(is64 ? IrOp::SHR_U : IrOp::SHR_UW, val, sh);
      break;
    case 2U:  // ASR
      out = b.EmitAlu(is64 ? IrOp::SHR_S : IrOp::SHR_SW, val, sh);
      break;
    default:  // ROR
      out = b.EmitAlu(is64 ? IrOp::ROR : IrOp::ROR_W, val, sh);
      break;
  }
  return is64 ? out : b.EmitAlu(IrOp::ZEXT32, out);
}

// Applies A64 extended-register extension (`option[2:0]`) and left shift `imm3`.
IrTemp EmitExtendReg(IrBuilder& b, IrTemp val, uint8_t option, uint8_t imm3, bool is64) {
  IrTemp ext = val;
  switch (option & 7U) {
    case 0U:  // UXTB
      ext = b.EmitAlu(IrOp::AND, val, b.EmitConst(0xFFULL));
      break;
    case 1U:  // UXTH
      ext = b.EmitAlu(IrOp::ZEXT16, val);
      break;
    case 2U:  // UXTW
      ext = b.EmitAlu(IrOp::ZEXT32, val);
      break;
    case 3U:  // UXTX
      ext = is64 ? val : b.EmitAlu(IrOp::ZEXT32, val);
      break;
    case 4U:  // SXTB
      ext = b.EmitAlu(IrOp::SEXT8, val);
      break;
    case 5U:  // SXTH
      ext = b.EmitAlu(IrOp::SEXT16, val);
      break;
    case 6U:  // SXTW
      ext = b.EmitAlu(IrOp::SEXT32, val);
      break;
    default:  // SXTX
      ext = val;
      break;
  }
  if (imm3 != 0U) {
    ext = b.EmitAlu(IrOp::SHL, ext, b.EmitConst(imm3));
  }
  return is64 ? ext : b.EmitAlu(IrOp::ZEXT32, ext);
}

}  // namespace

A64TransStatus TranslateA64DpReg(A64TransCtx& ctx, const DecodedA64Insn& insn) {
  IrBuilder& b = ctx.builder;
  const uint32_t raw = insn.raw;
  const bool is64 = insn.sf;

  switch (insn.opcode) {
    // -------------------------------------------------------------------------
    // Logical (shifted register)
    // -------------------------------------------------------------------------
    case A64Opcode::AND_SR:
    case A64Opcode::BIC_SR:
    case A64Opcode::ORR_SR:
    case A64Opcode::ORN_SR:
    case A64Opcode::EOR_SR:
    case A64Opcode::EON_SR:
    case A64Opcode::ANDS_SR:
    case A64Opcode::BICS_SR: {
      const uint8_t shift_type = static_cast<uint8_t>((raw >> 22) & 3U);
      const uint8_t imm6 = static_cast<uint8_t>((raw >> 10) & 0x3FU);
      if (!is64 && imm6 >= 32U) {
        return ctx.EmitIllegal();
      }

      const IrTemp lhs = ctx.ReadRegRawOrZero(insn.rn);
      const IrTemp rhs = EmitShiftReg(b, ctx.ReadRegRawOrZero(insn.rm), shift_type, imm6, is64);

      IrTemp res = kInvalidTemp;
      switch (insn.opcode) {
        case A64Opcode::AND_SR:
        case A64Opcode::ANDS_SR:
          res = b.EmitAlu(IrOp::AND, lhs, rhs);
          break;
        case A64Opcode::BIC_SR:
        case A64Opcode::BICS_SR:
          res = b.EmitAlu(IrOp::ANDN, lhs, rhs);
          break;
        case A64Opcode::ORR_SR:
          res = b.EmitAlu(IrOp::OR, lhs, rhs);
          break;
        case A64Opcode::ORN_SR:
          res = b.EmitAlu(IrOp::ORN, lhs, rhs);
          break;
        case A64Opcode::EOR_SR:
          res = b.EmitAlu(IrOp::XOR, lhs, rhs);
          break;
        case A64Opcode::EON_SR:
          res = b.EmitAlu(IrOp::XNOR, lhs, rhs);
          break;
        default:
          break;
      }

      if (insn.opcode == A64Opcode::ANDS_SR || insn.opcode == A64Opcode::BICS_SR) {
        ctx.EmitLogicalNzcv(res, is64);
      }
      ctx.WriteRegOrZero(insn.rd, res, is64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Add / subtract (shifted register)
    // -------------------------------------------------------------------------
    case A64Opcode::ADD_SR:
    case A64Opcode::ADDS_SR:
    case A64Opcode::SUB_SR:
    case A64Opcode::SUBS_SR: {
      const uint8_t shift_type = static_cast<uint8_t>((raw >> 22) & 3U);
      const uint8_t imm6 = static_cast<uint8_t>((raw >> 10) & 0x3FU);
      if (!is64 && imm6 >= 32U) {
        return ctx.EmitIllegal();
      }

      const bool is_sub = (insn.opcode == A64Opcode::SUB_SR || insn.opcode == A64Opcode::SUBS_SR);
      const bool set_flags =
          (insn.opcode == A64Opcode::ADDS_SR || insn.opcode == A64Opcode::SUBS_SR);

      const IrTemp lhs = ctx.ReadRegRawOrZero(insn.rn);
      const IrTemp rhs = EmitShiftReg(b, ctx.ReadRegRawOrZero(insn.rm), shift_type, imm6, is64);

      if (set_flags) {
        const IrOp nzcv_op = is_sub ? (is64 ? IrOp::NZCV_SUB : IrOp::NZCV_SUB_W)
                                    : (is64 ? IrOp::NZCV_ADD : IrOp::NZCV_ADD_W);
        b.EmitWriteCpuU64(a64_slot::kNzcv, b.EmitAlu(nzcv_op, lhs, rhs));
      }

      const IrOp alu_op =
          is_sub ? (is64 ? IrOp::SUB : IrOp::SUB_W) : (is64 ? IrOp::ADD : IrOp::ADD_W);
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(alu_op, lhs, rhs), is64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Add / subtract (extended register — `Rn` and non-flag `Rd` address `SP`)
    // -------------------------------------------------------------------------
    case A64Opcode::ADD_ER:
    case A64Opcode::ADDS_ER:
    case A64Opcode::SUB_ER:
    case A64Opcode::SUBS_ER: {
      const uint8_t option = static_cast<uint8_t>((raw >> 13) & 7U);
      const uint8_t imm3 = static_cast<uint8_t>((raw >> 10) & 7U);
      if (imm3 > 4U) {
        return ctx.EmitIllegal();
      }

      const bool is_sub = (insn.opcode == A64Opcode::SUB_ER || insn.opcode == A64Opcode::SUBS_ER);
      const bool set_flags =
          (insn.opcode == A64Opcode::ADDS_ER || insn.opcode == A64Opcode::SUBS_ER);

      const IrTemp lhs = ctx.ReadRegRawOrSp(insn.rn);
      const IrTemp rhs = EmitExtendReg(b, ctx.ReadRegRawOrZero(insn.rm), option, imm3, is64);

      if (set_flags) {
        const IrOp nzcv_op = is_sub ? (is64 ? IrOp::NZCV_SUB : IrOp::NZCV_SUB_W)
                                    : (is64 ? IrOp::NZCV_ADD : IrOp::NZCV_ADD_W);
        b.EmitWriteCpuU64(a64_slot::kNzcv, b.EmitAlu(nzcv_op, lhs, rhs));
      }

      const IrOp alu_op =
          is_sub ? (is64 ? IrOp::SUB : IrOp::SUB_W) : (is64 ? IrOp::ADD : IrOp::ADD_W);
      const IrTemp res = b.EmitAlu(alu_op, lhs, rhs);

      if (set_flags) {
        ctx.WriteRegOrZero(insn.rd, res, is64);
      } else {
        ctx.WriteRegOrSp(insn.rd, res, is64);
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Add / subtract with carry (`ADC`/`ADCS`/`SBC`/`SBCS`)
    // -------------------------------------------------------------------------
    case A64Opcode::ADC:
    case A64Opcode::ADCS:
    case A64Opcode::SBC:
    case A64Opcode::SBCS: {
      const bool is_sub = (insn.opcode == A64Opcode::SBC || insn.opcode == A64Opcode::SBCS);
      const bool set_flags = (insn.opcode == A64Opcode::ADCS || insn.opcode == A64Opcode::SBCS);

      const IrTemp lhs = ctx.ReadRegOrZero(insn.rn, is64);
      IrTemp rhs = ctx.ReadRegOrZero(insn.rm, is64);
      if (is_sub) {
        rhs = b.EmitAlu(IrOp::XOR, rhs, b.EmitConst(is64 ? ~0ULL : 0xFFFF'FFFFULL));
      }

      const IrTemp c_in = b.EmitAlu(
          IrOp::AND, b.EmitAlu(IrOp::SHR_U, b.EmitReadCpuU64(a64_slot::kNzcv), b.EmitConst(29ULL)),
          b.EmitConst(1ULL));

      const IrOp add_op = is64 ? IrOp::ADD : IrOp::ADD_W;
      const IrTemp sum1 = b.EmitAlu(add_op, lhs, rhs);
      const IrTemp sum2 = b.EmitAlu(add_op, sum1, c_in);

      if (set_flags) {
        // Two-step exact `AddWithCarry` flag synthesis:
        // `N,Z = nzcv2.{N,Z}`, `C = nzcv1.C | nzcv2.C`, `V = nzcv1.V ^ nzcv2.V`.
        const IrOp nzcv_op = is64 ? IrOp::NZCV_ADD : IrOp::NZCV_ADD_W;
        const IrTemp nzcv1 = b.EmitAlu(nzcv_op, lhs, rhs);
        const IrTemp nzcv2 = b.EmitAlu(nzcv_op, sum1, c_in);

        const IrTemp nz = b.EmitAlu(IrOp::AND, nzcv2, b.EmitConst(a64::kPstateN | a64::kPstateZ));
        const IrTemp c_out =
            b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::OR, nzcv1, nzcv2), b.EmitConst(a64::kPstateC));
        const IrTemp v_out =
            b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::XOR, nzcv1, nzcv2), b.EmitConst(a64::kPstateV));
        b.EmitWriteCpuU64(a64_slot::kNzcv,
                          b.EmitAlu(IrOp::OR, nz, b.EmitAlu(IrOp::OR, c_out, v_out)));
      }

      ctx.WriteRegOrZero(insn.rd, sum2, is64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Conditional compare (`CCMN`/`CCMP`, register & immediate)
    // -------------------------------------------------------------------------
    case A64Opcode::CCMN_REG:
    case A64Opcode::CCMP_REG:
    case A64Opcode::CCMN_IMM:
    case A64Opcode::CCMP_IMM: {
      const bool is_sub =
          (insn.opcode == A64Opcode::CCMP_REG || insn.opcode == A64Opcode::CCMP_IMM);
      const bool is_imm =
          (insn.opcode == A64Opcode::CCMN_IMM || insn.opcode == A64Opcode::CCMP_IMM);
      const uint8_t cond = static_cast<uint8_t>((raw >> 12) & 0xFU);
      const uint64_t imm_nzcv = static_cast<uint64_t>(raw & 0xFU) << 28;

      const IrTemp cond_ok = ctx.EmitEvalCond(cond);
      const IrTemp lhs = ctx.ReadRegRawOrZero(insn.rn);
      const IrTemp rhs = is_imm ? b.EmitConst(insn.rm) : ctx.ReadRegRawOrZero(insn.rm);

      const IrOp nzcv_op = is_sub ? (is64 ? IrOp::NZCV_SUB : IrOp::NZCV_SUB_W)
                                  : (is64 ? IrOp::NZCV_ADD : IrOp::NZCV_ADD_W);
      const IrTemp cmp_flags = b.EmitAlu(nzcv_op, lhs, rhs);

      const IrTemp t_part = b.EmitAlu(IrOp::CZERO_EQZ, cmp_flags, cond_ok);
      const IrTemp f_part = b.EmitAlu(IrOp::CZERO_NEZ, b.EmitConst(imm_nzcv), cond_ok);
      b.EmitWriteCpuU64(a64_slot::kNzcv, b.EmitAlu(IrOp::OR, t_part, f_part));
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Conditional select (`CSEL`/`CSINC`/`CSINV`/`CSNEG`)
    // -------------------------------------------------------------------------
    case A64Opcode::CSEL:
    case A64Opcode::CSINC:
    case A64Opcode::CSINV:
    case A64Opcode::CSNEG: {
      const uint8_t cond = static_cast<uint8_t>((raw >> 12) & 0xFU);
      const IrTemp cond_ok = ctx.EmitEvalCond(cond);
      const IrTemp t_val = ctx.ReadRegRawOrZero(insn.rn);
      IrTemp f_val = ctx.ReadRegRawOrZero(insn.rm);

      if (insn.opcode == A64Opcode::CSINC) {
        f_val = b.EmitAlu(is64 ? IrOp::ADD : IrOp::ADD_W, f_val, b.EmitConst(1ULL));
      } else if (insn.opcode == A64Opcode::CSINV) {
        f_val = b.EmitAlu(IrOp::XOR, f_val, b.EmitConst(~0ULL));
      } else if (insn.opcode == A64Opcode::CSNEG) {
        f_val = b.EmitAlu(is64 ? IrOp::SUB : IrOp::SUB_W, b.EmitConst(0ULL), f_val);
      }

      const IrTemp chosen_t = b.EmitAlu(IrOp::CZERO_EQZ, t_val, cond_ok);
      const IrTemp chosen_f = b.EmitAlu(IrOp::CZERO_NEZ, f_val, cond_ok);
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::OR, chosen_t, chosen_f), is64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // 2-source integer ops (`UDIV`/`SDIV`, variable shifts)
    // -------------------------------------------------------------------------
    case A64Opcode::UDIV:
    case A64Opcode::SDIV: {
      const IrTemp lhs = ctx.ReadRegOrZero(insn.rn, is64);
      const IrTemp rhs = ctx.ReadRegOrZero(insn.rm, is64);
      const IrOp div_op = (insn.opcode == A64Opcode::SDIV) ? (is64 ? IrOp::DIV : IrOp::DIV_W)
                                                           : (is64 ? IrOp::DIV_U : IrOp::DIV_UW);
      // IR `DIV*` returns `-1` on divide-by-zero (RV64 rule); AArch64 requires `0`.
      const IrTemp q = b.EmitAlu(div_op, lhs, rhs);
      const IrTemp res = b.EmitAlu(IrOp::CZERO_EQZ, q, rhs);
      ctx.WriteRegOrZero(insn.rd, res, is64);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::LSLV:
    case A64Opcode::LSRV:
    case A64Opcode::ASRV:
    case A64Opcode::RORV: {
      const IrTemp lhs = ctx.ReadRegRawOrZero(insn.rn);
      const IrTemp rhs = ctx.ReadRegRawOrZero(insn.rm);
      IrOp op = IrOp::SHL;
      if (insn.opcode == A64Opcode::LSLV) {
        op = is64 ? IrOp::SHL : IrOp::SHL_W;
      } else if (insn.opcode == A64Opcode::LSRV) {
        op = is64 ? IrOp::SHR_U : IrOp::SHR_UW;
      } else if (insn.opcode == A64Opcode::ASRV) {
        op = is64 ? IrOp::SHR_S : IrOp::SHR_SW;
      } else {
        op = is64 ? IrOp::ROR : IrOp::ROR_W;
      }
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(op, lhs, rhs), is64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // 1-source integer ops (`RBIT`/`REV*`/`CLZ`/`CLS`)
    // -------------------------------------------------------------------------
    case A64Opcode::RBIT:
      ctx.WriteRegOrZero(insn.rd,
                         b.EmitAlu(is64 ? IrOp::RBIT : IrOp::RBIT_W, ctx.ReadRegRawOrZero(insn.rn)),
                         is64);
      return A64TransStatus::CONTINUE;

    case A64Opcode::REV16:
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::REV16, ctx.ReadRegRawOrZero(insn.rn)), is64);
      return A64TransStatus::CONTINUE;

    case A64Opcode::REV32:
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::REV32, ctx.ReadRegRawOrZero(insn.rn)), true);
      return A64TransStatus::CONTINUE;

    case A64Opcode::REV_W:
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::REV32, ctx.ReadRegRawOrZero(insn.rn)), false);
      return A64TransStatus::CONTINUE;

    case A64Opcode::REV_X:
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::REV8, ctx.ReadRegRawOrZero(insn.rn)), true);
      return A64TransStatus::CONTINUE;

    case A64Opcode::CLZ:
      ctx.WriteRegOrZero(
          insn.rd, b.EmitAlu(is64 ? IrOp::CLZ : IrOp::CLZ_W, ctx.ReadRegRawOrZero(insn.rn)), is64);
      return A64TransStatus::CONTINUE;

    case A64Opcode::CLS: {
      // `CLS(x) = CLZ(x ^ (x >>s 1)) - 1` (exact for all values including `0` and `-1`).
      const IrTemp x = ctx.ReadRegOrZero(insn.rn, is64);
      const IrTemp shifted = b.EmitAlu(is64 ? IrOp::SHR_S : IrOp::SHR_SW, x, b.EmitConst(1ULL));
      const IrTemp xored = b.EmitAlu(IrOp::XOR, x, shifted);
      const IrTemp lz = b.EmitAlu(is64 ? IrOp::CLZ : IrOp::CLZ_W, xored);
      const IrTemp res = b.EmitAlu(IrOp::SUB, lz, b.EmitConst(1ULL));
      ctx.WriteRegOrZero(insn.rd, res, is64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // 3-source multiply-accumulate & high multiply
    // -------------------------------------------------------------------------
    case A64Opcode::MADD:
    case A64Opcode::MSUB: {
      const IrTemp rn = ctx.ReadRegRawOrZero(insn.rn);
      const IrTemp rm = ctx.ReadRegRawOrZero(insn.rm);
      const IrTemp ra = ctx.ReadRegRawOrZero(insn.ra);
      const IrTemp prod = b.EmitAlu(is64 ? IrOp::MUL : IrOp::MUL_W, rn, rm);
      const IrOp acc_op = (insn.opcode == A64Opcode::MADD) ? (is64 ? IrOp::ADD : IrOp::ADD_W)
                                                           : (is64 ? IrOp::SUB : IrOp::SUB_W);
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(acc_op, ra, prod), is64);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::SMADDL:
    case A64Opcode::SMSUBL:
    case A64Opcode::UMADDL:
    case A64Opcode::UMSUBL: {
      const bool is_unsigned =
          (insn.opcode == A64Opcode::UMADDL || insn.opcode == A64Opcode::UMSUBL);
      const bool is_sub = (insn.opcode == A64Opcode::SMSUBL || insn.opcode == A64Opcode::UMSUBL);
      const IrTemp rn_raw = ctx.ReadRegOrZero(insn.rn, false);
      const IrTemp rm_raw = ctx.ReadRegOrZero(insn.rm, false);
      const IrTemp rn = is_unsigned ? rn_raw : b.EmitAlu(IrOp::SEXT32, rn_raw);
      const IrTemp rm = is_unsigned ? rm_raw : b.EmitAlu(IrOp::SEXT32, rm_raw);
      const IrTemp ra = ctx.ReadRegOrZero(insn.ra, true);
      const IrTemp prod = b.EmitAlu(IrOp::MUL, rn, rm);
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(is_sub ? IrOp::SUB : IrOp::ADD, ra, prod), true);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::SMULH:
      ctx.WriteRegOrZero(insn.rd,
                         b.EmitAlu(IrOp::MUL_H, ctx.ReadRegOrZero(insn.rn, true),
                                   ctx.ReadRegOrZero(insn.rm, true)),
                         true);
      return A64TransStatus::CONTINUE;

    case A64Opcode::UMULH:
      ctx.WriteRegOrZero(insn.rd,
                         b.EmitAlu(IrOp::MUL_HU, ctx.ReadRegOrZero(insn.rn, true),
                                   ctx.ReadRegOrZero(insn.rm, true)),
                         true);
      return A64TransStatus::CONTINUE;

    // -------------------------------------------------------------------------
    // `FEAT_CRC32` (IEEE 802.3 & Castagnoli)
    // -------------------------------------------------------------------------
    case A64Opcode::CRC32B:
    case A64Opcode::CRC32H:
    case A64Opcode::CRC32W:
    case A64Opcode::CRC32X:
    case A64Opcode::CRC32CB:
    case A64Opcode::CRC32CH:
    case A64Opcode::CRC32CW:
    case A64Opcode::CRC32CX: {
      // Pack `{bytes (bits [3:0]), castagnoli (bit 4)}` to match
      // `HelperA64Crc32` in `src/core/arch/aarch64/a64_runtime_helpers.cpp`.
      const uint8_t sz = static_cast<uint8_t>((raw >> 10) & 3U);
      const bool castagnoli = ((raw >> 12) & 1U) != 0U;
      const uint8_t bytes = static_cast<uint8_t>(1U << sz);
      const uint64_t packed = static_cast<uint64_t>(bytes) | (castagnoli ? (1ULL << 4) : 0ULL);

      const IrTemp args[4] = {
          ctx.ReadRegOrZero(insn.rn, false),
          ctx.ReadRegOrZero(insn.rm, is64),
          b.EmitConst(packed),
          b.EmitConst(0ULL),
      };
      const IrTemp crc = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.crc32), args, 4U,
                                          /*has_ret=*/true, CallHelperEffect::PRESERVES_GPR);
      ctx.WriteRegOrZero(insn.rd, crc, /*is_64=*/false);
      return A64TransStatus::CONTINUE;
    }

    default:
      return ctx.EmitIllegal();
  }
}

}  // namespace prism
