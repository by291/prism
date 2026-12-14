// =============================================================================
// jit/frontend/aarch64/trans_a64_fp_simd.cpp — Scalar FP & 128-bit ASIMD/NEON
// =============================================================================
//
// Lowers ARMv8.0-A scalar floating-point and 128-bit Advanced SIMD (NEON)
// instructions:
//   - Enforces the `CPACR_EL1.FPEN` gate (`A64TbSpecFlags::fp_en`): when
//     disabled, EVERY FP/ASIMD instruction (ALU or load/store) immediately emits
//     a synchronous `EC = FP_ASIMD_ACCESS` (`0x07`) trap.
//   - Lowers FP/SIMD scalar & pair loads/stores (`LDR/STR B/H/S/D/Q`,
//     `LDP/STP S/D/Q`, literal `LDR S/D/Q`) via `HelperA64LoadVec`/`StoreVec`
//     with SP 16-byte alignment checks, strict alignment propagation, and
//     precise pre-mutation writeback semantics.
//   - Dispatches all scalar FP arithmetic/compare/convert ops to
//     `HelperA64FpExec(A64FpGroup)` and all 128-bit ASIMD/NEON vector, scalar,
//     and structure load/store (`LD1..LD4`/`ST1..ST4`) ops to
//     `HelperA64SimdExec(A64SimdGroup)`.
// =============================================================================

#include <cstdint>

#include "core/arch/aarch64/a64_simd_helpers.hpp"
#include "jit/frontend/aarch64/a64_translator_internal.hpp"

namespace prism {

namespace {

constexpr int64_t SignExtend(uint64_t val, unsigned bits) noexcept {
  const unsigned shift = 64U - bits;
  return static_cast<int64_t>(val << shift) >> shift;
}

struct FpLdStKind {
  bool valid = false;
  bool is_load = false;
  uint8_t scale = 0U;  // log2(bytes): 0=B(1), 1=H(2), 2=S(4), 3=D(8), 4=Q(16)
  uint8_t bytes = 0U;
};

constexpr FpLdStKind DecodeFpLdStKind(uint8_t size, uint8_t opc) noexcept {
  if (size == 0U) {
    if (opc == 0U)
      return {true, false, 0U, 1U};   // STR B
    if (opc == 1U)
      return {true, true, 0U, 1U};    // LDR B
    if (opc == 2U)
      return {true, false, 4U, 16U};  // STR Q
    return {true, true, 4U, 16U};     // LDR Q
  }
  if (opc >= 2U) {
    return {};
  }
  return {true, opc == 1U, size, static_cast<uint8_t>(1U << size)};
}

uint64_t PackVecMem(uint8_t rt, uint8_t bytes, uint16_t insns) noexcept {
  return static_cast<uint64_t>(rt & 0x1FU) | (static_cast<uint64_t>(bytes) << 8) |
         (static_cast<uint64_t>(insns) << 16);
}

void EmitVecLoad(A64TransCtx& ctx, IrTemp addr, uint8_t rt, uint8_t bytes) {
  IrBuilder& b = ctx.builder;
  const uint64_t flags = (bytes > 1U && ctx.spec.align_check) ? 2ULL : 0ULL;
  const IrTemp args[4] = {
      addr,
      b.EmitConst(PackVecMem(rt, bytes, ctx.insns_so_far)),
      ctx.EmitPcAddr(0),
      b.EmitConst(flags),
  };
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.load_vec), args, 4U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
}

void EmitVecStore(A64TransCtx& ctx, IrTemp addr, uint8_t rt, uint8_t bytes) {
  IrBuilder& b = ctx.builder;
  const uint64_t flags = (bytes > 1U && ctx.spec.align_check) ? 2ULL : 0ULL;
  const IrTemp args[4] = {
      addr,
      b.EmitConst(PackVecMem(rt, bytes, ctx.insns_so_far)),
      ctx.EmitPcAddr(0),
      b.EmitConst(flags),
  };
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.store_vec), args, 4U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
}

A64TransStatus EmitScalarFpHelper(A64TransCtx& ctx, A64FpGroup group, uint32_t raw) {
  IrBuilder& b = ctx.builder;
  const IrTemp args[4] = {
      b.EmitConst(static_cast<uint64_t>(group)),
      b.EmitConst(raw),
      ctx.EmitPcAddr(0),
      b.EmitConst(ctx.insns_so_far),
  };
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_exec), args, 4U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
  return A64TransStatus::CONTINUE;
}

A64TransStatus EmitSimdHelper(A64TransCtx& ctx, A64SimdGroup group, uint32_t raw) {
  IrBuilder& b = ctx.builder;
  const IrTemp args[4] = {
      b.EmitConst(static_cast<uint64_t>(group)),
      b.EmitConst(raw),
      ctx.EmitPcAddr(0),
      b.EmitConst(ctx.insns_so_far),
  };
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.simd_exec), args, 4U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
  return A64TransStatus::CONTINUE;
}

}  // namespace

A64TransStatus TranslateA64FpSimd(A64TransCtx& ctx, const DecodedA64Insn& insn) {
  // Architectural `CPACR_EL1.FPEN` trap gate (required for OS lazy FP/NEON context switching).
  if (!ctx.spec.fp_en) {
    return ctx.EmitTrap(PackA64Esr(A64Ec::FP_ASIMD_ACCESS, 0x01E0'0000U), 0ULL);
  }

  IrBuilder& b = ctx.builder;
  const uint32_t raw = insn.raw;

  switch (insn.opcode) {
    // -------------------------------------------------------------------------
    // FP / SIMD Loads & Stores (`B`/`H`/`S`/`D`/`Q` scalar, pair, literal)
    // -------------------------------------------------------------------------
    case A64Opcode::LDR_LIT_FP: {
      const uint8_t opc = static_cast<uint8_t>((raw >> 30) & 3U);
      if (opc == 3U) {
        return ctx.EmitIllegal();
      }
      const uint8_t bytes = static_cast<uint8_t>(4U << opc);  // 4, 8, or 16
      const int64_t off = SignExtend((raw >> 5) & 0x7'FFFFULL, 19U) << 2;
      const IrTemp addr = ctx.EmitPcAddr(off);
      EmitVecLoad(ctx, addr, insn.rd, bytes);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::LDST_UIMM_FP: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t opc = static_cast<uint8_t>((raw >> 22) & 3U);
      const FpLdStKind k = DecodeFpLdStKind(size, opc);
      if (!k.valid) {
        return ctx.EmitIllegal();
      }

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      const uint64_t imm = static_cast<uint64_t>((raw >> 10) & 0xFFFU) << k.scale;
      const IrTemp addr = (imm == 0ULL) ? base : b.EmitAlu(IrOp::ADD, base, b.EmitConst(imm));

      if (k.is_load) {
        EmitVecLoad(ctx, addr, insn.rd, k.bytes);
      } else {
        EmitVecStore(ctx, addr, insn.rd, k.bytes);
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::LDST_IMM9_FP: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t opc = static_cast<uint8_t>((raw >> 22) & 3U);
      const uint8_t mode = static_cast<uint8_t>((raw >> 10) & 3U);
      const FpLdStKind k = DecodeFpLdStKind(size, opc);
      if (!k.valid || mode == 2U) {
        return ctx.EmitIllegal();
      }

      const int64_t simm9 = SignExtend((raw >> 12) & 0x1FFULL, 9U);
      const bool post_idx = (mode == 1U);
      const bool pre_idx = (mode == 3U);
      const bool writeback = post_idx || pre_idx;

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      const IrTemp updated =
          (simm9 == 0) ? base
                       : b.EmitAlu(IrOp::ADD, base, b.EmitConst(static_cast<uint64_t>(simm9)));
      const IrTemp addr = post_idx ? base : updated;

      if (k.is_load) {
        EmitVecLoad(ctx, addr, insn.rd, k.bytes);
      } else {
        EmitVecStore(ctx, addr, insn.rd, k.bytes);
      }
      if (writeback) {
        ctx.WriteRegOrSp(insn.rn, updated, /*is_64=*/true,
                         (insn.rn == 31U) && ((simm9 & 0xF) == 0));
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::LDST_ROFF_FP: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t opc = static_cast<uint8_t>((raw >> 22) & 3U);
      const uint8_t option = static_cast<uint8_t>((raw >> 13) & 7U);
      const bool s_bit = ((raw >> 12) & 1U) != 0U;
      const FpLdStKind k = DecodeFpLdStKind(size, opc);
      if (!k.valid || (option != 2U && option != 3U && option != 6U && option != 7U)) {
        return ctx.EmitIllegal();
      }

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      IrTemp idx = ctx.ReadRegOrZero(insn.rm, /*is_64=*/true);
      if (option == 2U) {
        idx = b.EmitAlu(IrOp::ZEXT32, idx);
      } else if (option == 6U) {
        idx = b.EmitAlu(IrOp::SEXT32, idx);
      }
      if (s_bit && k.scale > 0U) {
        idx = b.EmitAlu(IrOp::SHL, idx, b.EmitConst(k.scale));
      }
      const IrTemp addr = b.EmitAlu(IrOp::ADD, base, idx);

      if (k.is_load) {
        EmitVecLoad(ctx, addr, insn.rd, k.bytes);
      } else {
        EmitVecStore(ctx, addr, insn.rd, k.bytes);
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::LDST_PAIR_FP: {
      const uint8_t opc = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t mode = static_cast<uint8_t>((raw >> 23) & 3U);
      const bool is_load = ((raw >> 22) & 1U) != 0U;
      if (opc == 3U) {
        return ctx.EmitIllegal();
      }

      const uint8_t scale = static_cast<uint8_t>(2U + opc);  // 2=S(4B), 3=D(8B), 4=Q(16B)
      const uint8_t bytes = static_cast<uint8_t>(1U << scale);
      const int64_t off = SignExtend((raw >> 15) & 0x7FULL, 7U) << scale;
      const bool post_idx = (mode == 1U);
      const bool pre_idx = (mode == 3U);
      const bool writeback = post_idx || pre_idx;

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      const IrTemp updated =
          (off == 0) ? base : b.EmitAlu(IrOp::ADD, base, b.EmitConst(static_cast<uint64_t>(off)));
      const IrTemp addr1 = post_idx ? base : updated;
      const IrTemp addr2 = b.EmitAlu(IrOp::ADD, addr1, b.EmitConst(bytes));

      if (is_load) {
        EmitVecLoad(ctx, addr1, insn.rd, bytes);
        EmitVecLoad(ctx, addr2, insn.ra, bytes);
      } else {
        EmitVecStore(ctx, addr1, insn.rd, bytes);
        EmitVecStore(ctx, addr2, insn.ra, bytes);
      }
      if (writeback) {
        ctx.WriteRegOrSp(insn.rn, updated, /*is_64=*/true, (insn.rn == 31U) && ((off & 0xF) == 0));
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Scalar Floating-Point Operations (`HelperA64FpExec`)
    // -------------------------------------------------------------------------
    case A64Opcode::FP_DATA_1:
      return EmitScalarFpHelper(ctx, A64FpGroup::DATA_PROC_1, raw);
    case A64Opcode::FP_DATA_2:
      return EmitScalarFpHelper(ctx, A64FpGroup::DATA_PROC_2, raw);
    case A64Opcode::FP_DATA_3:
      return EmitScalarFpHelper(ctx, A64FpGroup::DATA_PROC_3, raw);
    case A64Opcode::FP_CMP:
    case A64Opcode::FP_CCMP:
      return EmitScalarFpHelper(ctx, A64FpGroup::COMPARE, raw);
    case A64Opcode::FP_COND_SEL:
      return EmitScalarFpHelper(ctx, A64FpGroup::COND_SEL, raw);
    case A64Opcode::FP_IMM:
      return EmitScalarFpHelper(ctx, A64FpGroup::IMM, raw);
    case A64Opcode::FP_INT_CVT:
    case A64Opcode::FP_FIXED_CVT:
      return EmitScalarFpHelper(ctx, A64FpGroup::INT_CVT, raw);

    // -------------------------------------------------------------------------
    // 128-Bit Advanced SIMD / NEON Operations (`HelperA64SimdExec`)
    // -------------------------------------------------------------------------
    case A64Opcode::SIMD_COPY:
    case A64Opcode::SIMD_SCALAR_COPY:
      return EmitSimdHelper(ctx, A64SimdGroup::COPY, raw);
    case A64Opcode::SIMD_PERM:
      return EmitSimdHelper(ctx, A64SimdGroup::PERM, raw);
    case A64Opcode::SIMD_EXT:
      return EmitSimdHelper(ctx, A64SimdGroup::EXT, raw);
    case A64Opcode::SIMD_TBL:
      return EmitSimdHelper(ctx, A64SimdGroup::TBL, raw);
    case A64Opcode::SIMD_MOD_IMM:
      return EmitSimdHelper(ctx, A64SimdGroup::MOD_IMM, raw);
    case A64Opcode::SIMD_THREE_SAME:
      return EmitSimdHelper(ctx, A64SimdGroup::THREE_SAME, raw);
    case A64Opcode::SIMD_THREE_DIFF:
      return EmitSimdHelper(ctx, A64SimdGroup::THREE_DIFF, raw);
    case A64Opcode::SIMD_TWO_REG_MISC:
      return EmitSimdHelper(ctx, A64SimdGroup::TWO_REG_MISC, raw);
    case A64Opcode::SIMD_ACROSS_LANES:
      return EmitSimdHelper(ctx, A64SimdGroup::ACROSS_LANES, raw);
    case A64Opcode::SIMD_SHIFT_IMM:
      return EmitSimdHelper(ctx, A64SimdGroup::SHIFT_IMM, raw);
    case A64Opcode::SIMD_INDEXED_ELEM:
      return EmitSimdHelper(ctx, A64SimdGroup::INDEXED_ELEM, raw);

    case A64Opcode::SIMD_SCALAR_THREE_SAME:
    case A64Opcode::SIMD_SCALAR_THREE_DIFF:
    case A64Opcode::SIMD_SCALAR_TWO_REG_MISC:
    case A64Opcode::SIMD_SCALAR_PAIRWISE:
    case A64Opcode::SIMD_SCALAR_SHIFT_IMM:
    case A64Opcode::SIMD_SCALAR_INDEXED_ELEM:
      return EmitSimdHelper(ctx, A64SimdGroup::SCALAR_OPS, raw);

    case A64Opcode::SIMD_LDST_MULTI: {
      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);
      return EmitSimdHelper(ctx, A64SimdGroup::LDST_MULTI, raw);
    }

    case A64Opcode::SIMD_LDST_SINGLE: {
      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);
      return EmitSimdHelper(ctx, A64SimdGroup::LDST_SINGLE, raw);
    }

    default:
      return ctx.EmitIllegal();
  }
}

}  // namespace prism
