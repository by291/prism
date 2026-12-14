// =============================================================================
// jit/frontend/aarch64/trans_a64_dp_imm.cpp — Data Processing (Immediate)
// =============================================================================
//
// Lowers AArch64 Data Processing (Immediate) instructions into flat SSA IR:
//   - PC-relative addressing: `ADR`, `ADRP`
//   - Add/subtract immediate: `ADD`, `ADDS`, `SUB`, `SUBS` (32/64-bit, `SP` base)
//   - Logical immediate: `AND`, `ORR`, `EOR`, `ANDS` via `DecodeA64BitMasks`
//   - Move wide immediate: `MOVN`, `MOVZ`, `MOVK`
//   - Bitfield: `SBFM`, `BFM`, `UBFM`
//   - Extract: `EXTR`
// =============================================================================

#include <cstdint>

#include "jit/frontend/aarch64/a64_translator_internal.hpp"

namespace prism {

namespace {

constexpr int64_t SignExtend(uint64_t val, unsigned bits) noexcept {
  const unsigned shift = 64U - bits;
  return static_cast<int64_t>(val << shift) >> shift;
}

}  // namespace

A64TransStatus TranslateA64DpImm(A64TransCtx& ctx, const DecodedA64Insn& insn) {
  IrBuilder& b = ctx.builder;
  const uint32_t raw = insn.raw;
  const bool is64 = insn.sf;

  switch (insn.opcode) {
    case A64Opcode::ADR:
    case A64Opcode::ADRP: {
      const uint64_t immlo = (raw >> 29) & 3ULL;
      const uint64_t immhi = (raw >> 5) & 0x7'FFFFULL;
      const int64_t imm21 = SignExtend((immhi << 2) | immlo, 21U);

      uint64_t target = 0ULL;
      if (insn.opcode == A64Opcode::ADR) {
        target = ctx.pc + static_cast<uint64_t>(imm21);
      } else {
        target = (ctx.pc & ~0xFFFULL) + (static_cast<uint64_t>(imm21) << 12);
      }
      ctx.WriteRegOrZero(insn.rd, b.EmitConst(target), /*is_64=*/true);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::ADD_IMM:
    case A64Opcode::ADDS_IMM:
    case A64Opcode::SUB_IMM:
    case A64Opcode::SUBS_IMM: {
      const bool is_sub = (insn.opcode == A64Opcode::SUB_IMM || insn.opcode == A64Opcode::SUBS_IMM);
      const bool set_flags =
          (insn.opcode == A64Opcode::ADDS_IMM || insn.opcode == A64Opcode::SUBS_IMM);
      const bool sh12 = ((raw >> 22) & 1U) != 0U;
      const uint64_t imm = static_cast<uint64_t>((raw >> 10) & 0xFFFU) << (sh12 ? 12U : 0U);

      const IrTemp lhs = ctx.ReadRegRawOrSp(insn.rn);
      const IrTemp rhs = b.EmitConst(imm);

      if (set_flags) {
        const IrOp nzcv_op = is_sub ? (is64 ? IrOp::NZCV_SUB : IrOp::NZCV_SUB_W)
                                    : (is64 ? IrOp::NZCV_ADD : IrOp::NZCV_ADD_W);
        b.EmitWriteNzcv(b.EmitAlu(nzcv_op, lhs, rhs));
      }

      const IrOp alu_op =
          is_sub ? (is64 ? IrOp::SUB : IrOp::SUB_W) : (is64 ? IrOp::ADD : IrOp::ADD_W);
      const IrTemp res = b.EmitAlu(alu_op, lhs, rhs);

      if (set_flags) {
        ctx.WriteRegOrZero(insn.rd, res, is64);
      } else {
        const bool preserves_sp = is64 && (insn.rn == 31U) && ((imm & 0xFULL) == 0ULL);
        ctx.WriteRegOrSp(insn.rd, res, is64, preserves_sp);
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::AND_IMM:
    case A64Opcode::ORR_IMM:
    case A64Opcode::EOR_IMM:
    case A64Opcode::ANDS_IMM: {
      const bool n = ((raw >> 22) & 1U) != 0U;
      const uint8_t immr = static_cast<uint8_t>((raw >> 16) & 0x3FU);
      const uint8_t imms = static_cast<uint8_t>((raw >> 10) & 0x3FU);
      const auto masks = DecodeA64BitMasks(n, imms, immr, /*immediate=*/true, is64);
      if (!masks.has_value()) {
        return ctx.EmitIllegal();
      }

      const IrTemp lhs = ctx.ReadRegRawOrZero(insn.rn);
      const IrTemp rhs = b.EmitConst(masks->wmask);
      IrTemp res = kInvalidTemp;

      if (insn.opcode == A64Opcode::AND_IMM || insn.opcode == A64Opcode::ANDS_IMM) {
        res = b.EmitAlu(IrOp::AND, lhs, rhs);
      } else if (insn.opcode == A64Opcode::ORR_IMM) {
        res = b.EmitAlu(IrOp::OR, lhs, rhs);
      } else {
        res = b.EmitAlu(IrOp::XOR, lhs, rhs);
      }

      if (insn.opcode == A64Opcode::ANDS_IMM) {
        ctx.EmitLogicalNzcv(res, is64);
        ctx.WriteRegOrZero(insn.rd, res, is64);
      } else {
        ctx.WriteRegOrSp(insn.rd, res, is64);
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::MOVN:
    case A64Opcode::MOVZ:
    case A64Opcode::MOVK: {
      const uint8_t hw = static_cast<uint8_t>((raw >> 21) & 3U);
      if (!is64 && hw >= 2U) {
        return ctx.EmitIllegal();
      }
      const unsigned shift = static_cast<unsigned>(hw) * 16U;
      const uint64_t imm16 = static_cast<uint64_t>((raw >> 5) & 0xFFFFU);
      const uint64_t shifted = imm16 << shift;

      if (insn.opcode == A64Opcode::MOVZ) {
        ctx.WriteRegOrZero(insn.rd, b.EmitConst(shifted), is64);
      } else if (insn.opcode == A64Opcode::MOVN) {
        const uint64_t val = is64 ? ~shifted : (~shifted & 0xFFFF'FFFFULL);
        ctx.WriteRegOrZero(insn.rd, b.EmitConst(val), is64);
      } else {
        const IrTemp prev = ctx.ReadRegRawOrZero(insn.rd);
        const uint64_t clear_mask = ~(0xFFFFULL << shift);
        const IrTemp cleared = b.EmitAlu(IrOp::AND, prev, b.EmitConst(clear_mask));
        const IrTemp merged = b.EmitAlu(IrOp::OR, cleared, b.EmitConst(shifted));
        ctx.WriteRegOrZero(insn.rd, merged, is64);
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::SBFM:
    case A64Opcode::BFM:
    case A64Opcode::UBFM: {
      const bool n = ((raw >> 22) & 1U) != 0U;
      const uint8_t immr = static_cast<uint8_t>((raw >> 16) & 0x3FU);
      const uint8_t imms = static_cast<uint8_t>((raw >> 10) & 0x3FU);
      if (n != is64) {
        return ctx.EmitIllegal();
      }
      const auto masks = DecodeA64BitMasks(n, imms, immr, /*immediate=*/false, is64);
      if (!masks.has_value()) {
        return ctx.EmitIllegal();
      }

      const uint8_t max_bit = is64 ? 63U : 31U;

      // Fast paths for the dominant A64 bitfield aliases (`LSR`, `LSL`, `ASR`,
      // `UXTB`, `UXTH`, `SXTB`, `SXTH`, `SXTW`), replacing 5–7 generic
      // rotate-and-mask IR ops with a single native shift or extension op.
      if (insn.opcode == A64Opcode::UBFM) {
        const IrTemp src = ctx.ReadRegRawOrZero(insn.rn);
        if (imms == max_bit) {
          // `LSR Xd/Wd, Xn/Wn, #immr`
          const IrTemp res = (immr == 0U)
                                 ? src
                                 : b.EmitAlu(is64 ? IrOp::SHR_U : IrOp::SHR_UW, src,
                                             b.EmitConst(immr));
          ctx.WriteRegOrZero(insn.rd, res, is64);
          return A64TransStatus::CONTINUE;
        }
        if (imms + 1U == immr) {
          // `LSL Xd/Wd, Xn/Wn, #(width - immr)`
          const uint8_t shamt = static_cast<uint8_t>((max_bit + 1U) - immr);
          const IrTemp res = b.EmitAlu(is64 ? IrOp::SHL : IrOp::SHL_W, src, b.EmitConst(shamt));
          ctx.WriteRegOrZero(insn.rd, res, is64);
          return A64TransStatus::CONTINUE;
        }
        if (immr == 0U && imms == 7U) {
          // `UXTB`
          ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::AND, src, b.EmitConst(0xFFULL)), is64);
          return A64TransStatus::CONTINUE;
        }
        if (immr == 0U && imms == 15U) {
          // `UXTH`
          ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::ZEXT16, src), is64);
          return A64TransStatus::CONTINUE;
        }
      } else if (insn.opcode == A64Opcode::SBFM) {
        const IrTemp src = ctx.ReadRegRawOrZero(insn.rn);
        if (imms == max_bit) {
          // `ASR Xd/Wd, Xn/Wn, #immr`
          const IrTemp res = (immr == 0U)
                                 ? src
                                 : b.EmitAlu(is64 ? IrOp::SHR_S : IrOp::SHR_SW, src,
                                             b.EmitConst(immr));
          ctx.WriteRegOrZero(insn.rd, res, is64);
          return A64TransStatus::CONTINUE;
        }
        if (immr == 0U && imms == 7U) {
          ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::SEXT8, src), is64);
          return A64TransStatus::CONTINUE;
        }
        if (immr == 0U && imms == 15U) {
          ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::SEXT16, src), is64);
          return A64TransStatus::CONTINUE;
        }
        if (immr == 0U && imms == 31U && is64) {
          ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::SEXT32, src), true);
          return A64TransStatus::CONTINUE;
        }
      }

      const uint64_t wmask = masks->wmask;
      const uint64_t tmask = masks->tmask;
      const IrTemp src = ctx.ReadRegOrZero(insn.rn, is64);
      const IrTemp rotated =
          (immr == 0U) ? src : b.EmitAlu(is64 ? IrOp::ROR : IrOp::ROR_W, src, b.EmitConst(immr));
      const IrTemp rot_masked = is64 ? rotated : b.EmitAlu(IrOp::ZEXT32, rotated);

      if (insn.opcode == A64Opcode::UBFM) {
        const IrTemp res = b.EmitAlu(IrOp::AND, rot_masked, b.EmitConst(wmask & tmask));
        ctx.WriteRegOrZero(insn.rd, res, is64);
        return A64TransStatus::CONTINUE;
      }

      if (insn.opcode == A64Opcode::BFM) {
        const IrTemp dst = ctx.ReadRegOrZero(insn.rd, is64);
        const uint64_t insert_mask = wmask & tmask;
        const IrTemp keep = b.EmitAlu(IrOp::AND, dst, b.EmitConst(~insert_mask));
        const IrTemp ins = b.EmitAlu(IrOp::AND, rot_masked, b.EmitConst(insert_mask));
        ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::OR, keep, ins), is64);
        return A64TransStatus::CONTINUE;
      }

      // `SBFM`: replicate `src[imms]` across `~tmask` and keep `rot & (wmask & tmask)`.
      const IrTemp sign_bit =
          b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, src, b.EmitConst(imms)), b.EmitConst(1ULL));
      const IrTemp all_sign = b.EmitAlu(IrOp::SUB, b.EmitConst(0ULL), sign_bit);
      const IrTemp top = b.EmitAlu(IrOp::AND, all_sign, b.EmitConst(~tmask));
      const IrTemp bot = b.EmitAlu(IrOp::AND, rot_masked, b.EmitConst(wmask & tmask));
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::OR, top, bot), is64);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::EXTR: {
      const bool n = ((raw >> 22) & 1U) != 0U;
      const uint8_t imms = static_cast<uint8_t>((raw >> 10) & 0x3FU);
      if (n != is64 || (!is64 && imms >= 32U)) {
        return ctx.EmitIllegal();
      }
      if (insn.rn == insn.rm) {
        const IrTemp raw_rm = ctx.ReadRegRawOrZero(insn.rm);
        const IrTemp r = b.EmitAlu(is64 ? IrOp::ROR : IrOp::ROR_W, raw_rm, b.EmitConst(imms));
        ctx.WriteRegOrZero(insn.rd, r, is64);
        return A64TransStatus::CONTINUE;
      }

      const IrTemp rn_val = ctx.ReadRegOrZero(insn.rn, is64);
      const IrTemp rm_val = ctx.ReadRegOrZero(insn.rm, is64);

      if (imms == 0U) {
        ctx.WriteRegOrZero(insn.rd, rm_val, is64);
        return A64TransStatus::CONTINUE;
      }

      const unsigned width = is64 ? 64U : 32U;
      const IrTemp lo = b.EmitAlu(IrOp::SHR_U, rm_val, b.EmitConst(imms));
      const IrTemp hi = b.EmitAlu(IrOp::SHL, rn_val, b.EmitConst(width - imms));
      ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::OR, lo, hi), is64);
      return A64TransStatus::CONTINUE;
    }

    default:
      return ctx.EmitIllegal();
  }
}

}  // namespace prism
