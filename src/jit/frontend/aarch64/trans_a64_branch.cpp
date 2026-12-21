// =============================================================================
// jit/frontend/aarch64/trans_a64_branch.cpp — AArch64 Branch Translator
// =============================================================================
//
// Lowers all A64 branch instructions into direct/indirect TB exits:
//   - Unconditional immediate: `B`, `BL`
//   - Conditional: `B.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`
//   - Indirect register: `BR`, `BLR`, `RET` (with TBI PC canonicalization when
//     `tbi0_fetch`/`tbi1_fetch` applies, and safe `BLR X30` read-before-write).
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

A64TransStatus TranslateA64Branch(A64TransCtx& ctx, const DecodedA64Insn& insn) {
  IrBuilder& b = ctx.builder;
  const uint32_t raw = insn.raw;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  switch (insn.opcode) {
    case A64Opcode::B:
    case A64Opcode::BL: {
      const int64_t off = SignExtend(raw & 0x03FF'FFFFULL, 26U) << 2;
      const Addr target = ctx.pc + static_cast<uint64_t>(off);
      if (insn.opcode == A64Opcode::BL) {
        ctx.WriteRegOrZero(30U, ctx.EmitPcAddr(4), /*is_64=*/true);
      }
      b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
      return A64TransStatus::END_BLOCK;
    }

    case A64Opcode::B_COND: {
      const int64_t off = SignExtend((raw >> 5) & 0x7'FFFFULL, 19U) << 2;
      const Addr target = ctx.pc + static_cast<uint64_t>(off);
      const uint8_t cond = static_cast<uint8_t>(raw & 0xFU);

      if ((cond & 0xEU) == 0xEU) {
        b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
        return A64TransStatus::END_BLOCK;
      }

      // Direct flag-bit branch fast paths for single-bit (`EQ`/`NE`/`CS`/`CC`/
      // `MI`/`PL`/`VS`/`VC`) and unsigned `HI`/`LS` conditions, avoiding an
      // intermediate `SET_COND` + `XOR 1` + second `CMP`.
      size_t br_fall = 0U;
      const uint8_t cond_pair = cond >> 1;
      const bool invert = (cond & 1U) != 0U;
      if (cond_pair <= 3U) {
        static constexpr uint64_t kFlagMasks[4] = {
            a64::kPstateZ,
            a64::kPstateC,
            a64::kPstateN,
            a64::kPstateV,
        };
        const IrTemp flag = b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(a64_slot::kNzcv),
                                      b.EmitConst(kFlagMasks[cond_pair]));
        const CondCode fall_cc = invert ? CondCode::NE : CondCode::EQ;
        br_fall = b.EmitBranchCond(fall_cc, flag, b.EmitConst(0ULL), 0ULL);
      } else if (cond_pair == 4U) {
        const IrTemp cz = b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(a64_slot::kNzcv),
                                    b.EmitConst(a64::kPstateC | a64::kPstateZ));
        const CondCode fall_cc = invert ? CondCode::EQ : CondCode::NE;
        br_fall = b.EmitBranchCond(fall_cc, cz, b.EmitConst(a64::kPstateC), 0ULL);
      } else {
        const IrTemp taken = ctx.EmitEvalCond(cond);
        br_fall = b.EmitBranchCond(CondCode::EQ, taken, b.EmitConst(0ULL), 0ULL);
      }

      b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
      b.PatchBranchTarget(br_fall, b.NextInstIndex());
      b.EmitExitDirect(/*exit_slot=*/1U, ctx.pc + 4ULL, next_insns);
      return A64TransStatus::END_BLOCK;
    }

    case A64Opcode::CBZ:
    case A64Opcode::CBNZ: {
      const bool is_nz = (insn.opcode == A64Opcode::CBNZ);
      const int64_t off = SignExtend((raw >> 5) & 0x7'FFFFULL, 19U) << 2;
      const Addr target = ctx.pc + static_cast<uint64_t>(off);
      const IrTemp val = ctx.ReadRegOrZero(insn.rd, insn.sf);

      // Branch to fall-through when the branch condition is FALSE.
      const CondCode fall_cc = is_nz ? CondCode::EQ : CondCode::NE;
      const size_t br_fall = b.EmitBranchCond(fall_cc, val, b.EmitConst(0ULL), 0ULL);
      b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
      b.PatchBranchTarget(br_fall, b.NextInstIndex());
      b.EmitExitDirect(/*exit_slot=*/1U, ctx.pc + 4ULL, next_insns);
      return A64TransStatus::END_BLOCK;
    }

    case A64Opcode::TBZ:
    case A64Opcode::TBNZ: {
      const bool is_nz = (insn.opcode == A64Opcode::TBNZ);
      const unsigned bit_pos = (((raw >> 31) & 1U) << 5) | ((raw >> 19) & 0x1FU);
      const int64_t off = SignExtend((raw >> 5) & 0x3FFFULL, 14U) << 2;
      const Addr target = ctx.pc + static_cast<uint64_t>(off);

      const IrTemp val = ctx.ReadRegOrZero(insn.rd, /*is_64=*/true);
      const IrTemp bit = b.EmitAlu(IrOp::AND, val, b.EmitConst(uint64_t{1} << bit_pos));

      const CondCode fall_cc = is_nz ? CondCode::EQ : CondCode::NE;
      const size_t br_fall = b.EmitBranchCond(fall_cc, bit, b.EmitConst(0ULL), 0ULL);
      b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
      b.PatchBranchTarget(br_fall, b.NextInstIndex());
      b.EmitExitDirect(/*exit_slot=*/1U, ctx.pc + 4ULL, next_insns);
      return A64TransStatus::END_BLOCK;
    }

    case A64Opcode::BR:
    case A64Opcode::BLR:
    case A64Opcode::RET: {
      // Read `Rn` before updating `X30` so `BLR X30` jumps to the old `X30`.
      const IrTemp raw_target = ctx.ReadRegOrZero(insn.rn, /*is_64=*/true);
      const IrTemp target = ctx.EmitCanonicalizeBranchTarget(raw_target);
      if (insn.opcode == A64Opcode::BLR) {
        ctx.WriteRegOrZero(30U, ctx.EmitPcAddr(4), /*is_64=*/true);
      }
      b.EmitExitIndirect(target, next_insns);
      return A64TransStatus::END_BLOCK;
    }

    default:
      return ctx.EmitIllegal();
  }
}

}  // namespace prism
