// =============================================================================
// jit/frontend/x86_64/trans_x86_simd.cpp — x86_64 SSE..SSE4.2 & MMX Translator
// =============================================================================
//
// Lowers x86_64 MMX, SSE..SSE4.2, FXSAVE/FXRSTOR, LDMXCSR/STMXCSR, MOVNTI,
// PREFETCH, and CRC32C onto Prism's flat SSA IR, delegating x87 escape opcodes
// and `FWAIT` to `x86_fp_detail::TranslateX86X87`.
//
// Key invariants:
//   - Compile-time CR0/CR4 trap gating (Intel SDM Vol. 3A Table 2-2) is driven
//     directly by `ctx.spec` via helpers in `trans_x86_fp_internal.hpp`.
//   - Hot reg-reg XMM moves, 128-bit bitwise ops, and 4/8-byte scalar XMM loads
//     and stores lower purely inline without helper calls.
//   - Every FP/SIMD/MMX/FX* instruction calls `ctx.builder.SetUsesFp(true)` so
//     FP-only TB flushes invalidate affected TBs on `CR0.TS`/`CR0.EM`/`CLTS`.
//   - All `CALL_HELPER` sites use `CallHelperEffect::CLOBBER_ALL`, flush live
//     lazy CC beforehand, and call `ctx.ResetLazyCc()` after `RFLAGS`-writing
//     helpers (`COMI*`, `UCOMI*`, `PTEST`, `PCMP*STR*`).
// =============================================================================

#include "jit/frontend/x86_64/trans_x86_fp_internal.hpp"

#include <cstdint>

namespace prism {
namespace {

using namespace x86_fp_detail;

// -----------------------------------------------------------------------------
// Inline Zero-Helper Fast Paths (Moves & 128-Bit Bitwise Ops)
// -----------------------------------------------------------------------------

void EmitInlineXmmCopy128(X86TransCtx& ctx, uint8_t dst, uint8_t src) {
  const IrTemp lo = ctx.ReadXmmLo(src);
  const IrTemp hi = ctx.ReadXmmHi(src);
  ctx.WriteXmmLo(dst, lo);
  ctx.WriteXmmHi(dst, hi);
}

void EmitInlineXmmBitwise(X86TransCtx& ctx, uint8_t dst, uint8_t src, IrOp op, bool is_andn) {
  const IrTemp dst_lo = ctx.ReadXmmLo(dst);
  const IrTemp dst_hi = ctx.ReadXmmHi(dst);
  const IrTemp src_lo = ctx.ReadXmmLo(src);
  const IrTemp src_hi = ctx.ReadXmmHi(src);
  // `IrOp::ANDN(a, b)` computes `a & ~b`; x86 `PANDN`/`ANDNP*` computes `(~dst) & src`.
  if (is_andn) {
    ctx.WriteXmmLo(dst, ctx.builder.EmitAlu(IrOp::ANDN, src_lo, dst_lo));
    ctx.WriteXmmHi(dst, ctx.builder.EmitAlu(IrOp::ANDN, src_hi, dst_hi));
  } else {
    ctx.WriteXmmLo(dst, ctx.builder.EmitAlu(op, dst_lo, src_lo));
    ctx.WriteXmmHi(dst, ctx.builder.EmitAlu(op, dst_hi, src_hi));
  }
}

void TranslateMovDOrQ(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const bool is_mmx = (insn.mandatory_prefix == 0U);
  if (!CheckSimdGate(ctx, is_mmx)) {
    return;
  }

  // Pure MMX `MOVD` (`0F 6E`/`0F 7E`) and `MOVQ` (`0F 6E`/`7E` REX.W, `0F 6F`/`7F`).
  if (is_mmx) {
    const uint8_t sz = insn.op_size;
    if (insn.is_mem) {
      const X86XmmMemOp mem_op = (sz == 4U) ? X86XmmMemOp::MM32 : X86XmmMemOp::MM64;
      const bool is_store = (insn.operand_form == X86OperandForm::RM_REG);
      EmitXmmMemHelper(ctx, insn, mem_op, insn.reg, is_store, /*align16=*/false);
      return;
    }

    const IrTemp zero_ea = b.EmitConst(0ULL);
    if (insn.opcode == 0x6EU) {
      if (sz == 4U) {
        // Clear upper 32 bits before inserting low dword so `MOVD mm, r32` zero-extends.
        EmitSimdIntHelper(ctx, X86SimdIntOp::PXOR, insn.reg, insn.reg, 0U, true, false, false,
                          false, zero_ea);
        EmitSimdIntHelper(ctx, X86SimdIntOp::PINSRD, insn.reg, insn.rm, 0U, true, false, false,
                          false, zero_ea);
      } else {
        EmitSimdIntHelper(ctx, X86SimdIntOp::PINSRQ, insn.reg, insn.rm, 0U, true, false, false,
                          true, zero_ea);
      }
    } else if (insn.opcode == 0x7EU) {
      const X86SimdIntOp ext_op = (sz == 4U) ? X86SimdIntOp::PEXTRD : X86SimdIntOp::PEXTRQ;
      EmitSimdIntHelper(ctx, ext_op, insn.rm, insn.reg, 0U, true, false, false, sz == 8U, zero_ea);
    } else {
      // `0F 6F` (`REG_RM`) / `0F 7F` (`RM_REG`): identity word shuffle copies 64b & enters MMX.
      const uint8_t dst = (insn.operand_form == X86OperandForm::REG_RM) ? insn.reg : insn.rm;
      const uint8_t src = (insn.operand_form == X86OperandForm::REG_RM) ? insn.rm : insn.reg;
      EmitSimdIntHelper(ctx, X86SimdIntOp::PSHUFW, dst, src, 0xE4U, true, false, false, false,
                        zero_ea);
    }
    return;
  }

  // XMM `MOVQ xmm, xmm/m64` (`F3 0F 7E`) and `MOVQ xmm/m64, xmm` (`66 0F D6`).
  if (insn.opcode == 0xD6U || (insn.opcode == 0x7EU && insn.mandatory_prefix == 0xF3U)) {
    if (insn.is_mem) {
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
      if (insn.operand_form == X86OperandForm::REG_RM) {
        const IrTemp val = ctx.EmitLoadMem(ea, 8U, /*sign_extend=*/false, is_ss);
        ctx.WriteXmmLo(insn.reg, val);
        ctx.WriteXmmHi(insn.reg, b.EmitConst(0ULL));
      } else {
        ctx.EmitStoreMem(ea, ctx.ReadXmmLo(insn.reg), 8U, is_ss);
      }
    } else {
      const uint8_t dst = (insn.operand_form == X86OperandForm::REG_RM) ? insn.reg : insn.rm;
      const uint8_t src = (insn.operand_form == X86OperandForm::REG_RM) ? insn.rm : insn.reg;
      const IrTemp lo = ctx.ReadXmmLo(src);
      ctx.WriteXmmLo(dst, lo);
      ctx.WriteXmmHi(dst, b.EmitConst(0ULL));
    }
    return;
  }

  // XMM <-> GPR/mem `MOVD` / `MOVQ` (`66 [REX.W] 0F 6E` / `66 [REX.W] 0F 7E`).
  const uint8_t sz = insn.op_size;
  if (insn.operand_form == X86OperandForm::REG_RM) {
    IrTemp val = kInvalidTemp;
    if (insn.is_mem) {
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
      val = ctx.EmitLoadMem(ea, sz, /*sign_extend=*/false, is_ss);
    } else {
      val = ctx.ReadGpr(insn.rm, sz, /*has_rex=*/true);
    }
    ctx.WriteXmmLo(insn.reg, val);
    ctx.WriteXmmHi(insn.reg, b.EmitConst(0ULL));
  } else {
    const IrTemp val = ctx.ReadXmmLo(insn.reg);
    if (insn.is_mem) {
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
      ctx.EmitStoreMem(ea, val, sz, is_ss);
    } else {
      ctx.WriteGpr(insn.rm, val, sz, /*has_rex=*/true);
    }
  }
}

void TranslateScalarFpMove(X86TransCtx& ctx, const X86DecodedInsn& insn, bool is_double) {
  if (!CheckSseGate(ctx)) {
    return;
  }
  IrBuilder& b = ctx.builder;
  const uint8_t sz = is_double ? 8U : 4U;

  if (insn.is_mem) {
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    if (insn.operand_form == X86OperandForm::REG_RM) {
      // Scalar memory loads (`MOVSS`/`MOVSD xmm, m32/m64`) strictly zero upper XMM bits.
      const IrTemp val = ctx.EmitLoadMem(ea, sz, /*sign_extend=*/false, is_ss);
      ctx.WriteXmmLo(insn.reg, val);
      ctx.WriteXmmHi(insn.reg, b.EmitConst(0ULL));
    } else {
      ctx.EmitStoreMem(ea, ctx.ReadXmmLo(insn.reg), sz, is_ss);
    }
    return;
  }

  // Scalar reg-reg moves preserve upper XMM lanes (`[127:32]` for `MOVSS`, `[127:64]` for `MOVSD`).
  const uint8_t dst = (insn.operand_form == X86OperandForm::REG_RM) ? insn.reg : insn.rm;
  const uint8_t src = (insn.operand_form == X86OperandForm::REG_RM) ? insn.rm : insn.reg;
  if (is_double) {
    ctx.WriteXmmLo(dst, ctx.ReadXmmLo(src));
  } else {
    const IrTemp dst_lo = ctx.ReadXmmLo(dst);
    const IrTemp src_lo = ctx.ReadXmmLo(src);
    const IrTemp keep = b.EmitAlu(IrOp::AND, dst_lo, b.EmitConst(0xFFFF'FFFF'0000'0000ULL));
    const IrTemp low32 = b.EmitAlu(IrOp::ZEXT32, src_lo);
    ctx.WriteXmmLo(dst, b.EmitAlu(IrOp::OR, keep, low32));
  }
}

void TranslateBitwiseOp(X86TransCtx& ctx, const X86DecodedInsn& insn, X86SimdIntOp simd_op,
                        IrOp ir_op, bool is_andn, bool is_fp_alias) {
  const bool is_mmx = !is_fp_alias && (insn.mandatory_prefix == 0U);
  if (!CheckSimdGate(ctx, is_mmx)) {
    return;
  }
  if (!is_mmx && !insn.is_mem) {
    EmitInlineXmmBitwise(ctx, insn.reg, insn.rm, ir_op, is_andn);
    return;
  }
  EmitSimdIntRegRm(ctx, insn, simd_op, is_mmx);
}

// -----------------------------------------------------------------------------
// Grouped Dispatch Helpers (Shifts, Extracts, `MASKMOV*`, `CRC32`)
// -----------------------------------------------------------------------------

void TranslatePackedShift(X86TransCtx& ctx, const X86DecodedInsn& insn, X86SimdIntOp reg_op,
                          X86SimdIntOp imm_op) {
  const bool is_mmx = (insn.mandatory_prefix == 0U);
  if (!CheckSimdGate(ctx, is_mmx)) {
    return;
  }
  if (insn.operand_form == X86OperandForm::RM_IMM) {
    // Grp12..14 immediate shifts encode the destination register in `insn.rm`.
    EmitSimdIntHelper(ctx, imm_op, insn.rm, 0U, static_cast<uint8_t>(insn.imm), is_mmx,
                      /*is_mem=*/false, /*is_ss=*/false, /*is_64_gpr=*/false,
                      ctx.builder.EmitConst(0ULL));
  } else {
    EmitSimdIntRegRm(ctx, insn, reg_op, is_mmx);
  }
}

void TranslateMaskMov(X86TransCtx& ctx, const X86DecodedInsn& insn, bool is_mmx) {
  if (!CheckSimdGate(ctx, is_mmx)) {
    return;
  }
  IrBuilder& b = ctx.builder;
  const uint8_t seg = insn.prefixes.seg_override;
  const bool is_ss = (seg == static_cast<uint8_t>(X86Seg::SS));
  IrTemp ea = ctx.ReadGpr(static_cast<uint8_t>(X86Gpr::RDI), insn.addr_size, /*has_rex=*/true);
  if (seg == static_cast<uint8_t>(X86Seg::FS)) {
    ea = b.EmitAlu(IrOp::ADD, ea, b.EmitReadCpuU64(x86_slot::kFsBase));
  } else if (seg == static_cast<uint8_t>(X86Seg::GS)) {
    ea = b.EmitAlu(IrOp::ADD, ea, b.EmitReadCpuU64(x86_slot::kGsBase));
  }
  const X86SimdIntOp op = is_mmx ? X86SimdIntOp::MASKMOVQ : X86SimdIntOp::MASKMOVDQU;
  EmitSimdIntHelper(ctx, op, insn.reg, insn.rm, 0U, is_mmx, /*is_mem=*/false, is_ss,
                    /*is_64_gpr=*/false, ea);
}

void TranslateExtract(X86TransCtx& ctx, const X86DecodedInsn& insn, X86SimdIntOp op, bool is_mmx) {
  if (!CheckSimdGate(ctx, is_mmx)) {
    return;
  }
  const uint8_t imm8 = insn.has_imm ? static_cast<uint8_t>(insn.imm) : 0U;
  if (insn.operand_form == X86OperandForm::REG_RM) {
    // Legacy `0F C5` `PEXTRW` (reg-only): `dst` = GPR (`reg`), `src` = MMX/XMM (`rm`).
    EmitSimdIntHelper(ctx, op, insn.reg, insn.rm, imm8, is_mmx, /*is_mem=*/false, /*is_ss=*/false,
                      insn.prefixes.rex_w, ctx.builder.EmitConst(0ULL));
    return;
  }

  // SSE4.1 `66 0F 3A 14..17` (`RM_REG`): `dst` = GPR/mem (`rm`), `src` = XMM (`reg`).
  IrTemp ea = ctx.builder.EmitConst(0ULL);
  bool is_ss = false;
  if (insn.is_mem) {
    ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  }
  EmitSimdIntHelper(ctx, op, insn.rm, insn.reg, imm8, /*is_mmx=*/false, insn.is_mem, is_ss,
                    insn.prefixes.rex_w, ea);
}

void TranslateCrc32(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  // Integer SSE4.2 instruction: unaffected by CR0.TS / CR0.EM / CR4.OSFXSR.
  IrTemp data = kInvalidTemp;
  if (insn.is_mem) {
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    data = ctx.EmitLoadMem(ea, insn.src_size, /*sign_extend=*/false, is_ss);
  } else {
    data = ctx.ReadGpr(insn.rm, insn.src_size, insn.prefixes.has_rex);
  }
  const IrTemp acc = ctx.ReadGpr(insn.reg, 4U, insn.prefixes.has_rex);
  const IrTemp args[4] = {
      acc,
      data,
      ctx.builder.EmitConst(insn.src_size),
      ctx.builder.EmitConst(0ULL),
  };
  const IrTemp res =
      ctx.builder.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.crc32), args, 4U,
                                 /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
  // Intel SDM Vol. 2A: CRC32 always yields a 32-bit result zero-extended to 64 bits.
  ctx.WriteGpr(insn.reg, res, 4U, insn.prefixes.has_rex);
}

}  // namespace

bool TranslateX86FpSimd(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return true;
  }

  switch (insn.op) {
    // -------------------------------------------------------------------------
    // Integer Cache Hints, Non-Temporal GPR Store & SSE4.2 CRC32C (no FP gate)
    // -------------------------------------------------------------------------
    case X86OpKind::PREFETCH:
      // Architectural hint: silently ignored even if the EA is unmapped.
      return true;

    case X86OpKind::MOVNTI: {
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
      const IrTemp val = ctx.ReadGpr(insn.reg, insn.op_size, insn.prefixes.has_rex);
      ctx.EmitStoreMem(ea, val, insn.op_size, is_ss);
      return true;
    }

    case X86OpKind::CRC32:
      TranslateCrc32(ctx, insn);
      return true;

    // -------------------------------------------------------------------------
    // FPU / SSE State Save/Restore, MXCSR, and `EMMS`
    // -------------------------------------------------------------------------
    case X86OpKind::EMMS:
      if (CheckMmxGate(ctx)) {
        EmitX87Helper(ctx, insn, X86X87Op::EMMS, 0U, 0U, /*check_pending_mf=*/false);
      }
      return true;

    case X86OpKind::FXSAVE:
      if (CheckFxStateGate(ctx)) {
        EmitFxStateHelper(ctx, insn, X86FxStateOp::FXSAVE, insn.prefixes.rex_w);
      }
      return true;

    case X86OpKind::FXRSTOR:
      if (CheckFxStateGate(ctx)) {
        EmitFxStateHelper(ctx, insn, X86FxStateOp::FXRSTOR, insn.prefixes.rex_w);
      }
      return true;

    case X86OpKind::LDMXCSR:
      if (CheckSseGate(ctx)) {
        EmitFxStateHelper(ctx, insn, X86FxStateOp::LDMXCSR, /*is_64=*/false);
      }
      return true;

    case X86OpKind::STMXCSR:
      if (CheckSseGate(ctx)) {
        EmitFxStateHelper(ctx, insn, X86FxStateOp::STMXCSR, /*is_64=*/false);
      }
      return true;

    // -------------------------------------------------------------------------
    // XMM / MMX Moves (Inline Hot Paths + Helper Memory Transfers)
    // -------------------------------------------------------------------------
    case X86OpKind::MOVAPS:
    case X86OpKind::MOVAPD:
    case X86OpKind::MOVDQA:
    case X86OpKind::MOVUPS:
    case X86OpKind::MOVUPD:
    case X86OpKind::MOVDQU: {
      if (!CheckSseGate(ctx)) {
        return true;
      }
      const bool is_store = (insn.operand_form == X86OperandForm::RM_REG);
      if (!insn.is_mem) {
        EmitInlineXmmCopy128(ctx, is_store ? insn.rm : insn.reg, is_store ? insn.reg : insn.rm);
      } else {
        const bool align16 = (insn.op == X86OpKind::MOVAPS || insn.op == X86OpKind::MOVAPD ||
                              insn.op == X86OpKind::MOVDQA);
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::FULL128, insn.reg, is_store, align16);
      }
      return true;
    }

    case X86OpKind::MOVSS:
      TranslateScalarFpMove(ctx, insn, /*is_double=*/false);
      return true;

    case X86OpKind::MOVSD:
      TranslateScalarFpMove(ctx, insn, /*is_double=*/true);
      return true;

    case X86OpKind::MOVD:
    case X86OpKind::MOVQ:
      TranslateMovDOrQ(ctx, insn);
      return true;

    case X86OpKind::LDDQU:
      if (CheckSseGate(ctx)) {
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::FULL128, insn.reg, /*is_store=*/false,
                         /*align16=*/false);
      }
      return true;

    case X86OpKind::MOVNTDQA:
      if (CheckSseGate(ctx)) {
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::FULL128, insn.reg, /*is_store=*/false,
                         /*align16=*/true);
      }
      return true;

    case X86OpKind::MOVNTPS:
    case X86OpKind::MOVNTPD:
    case X86OpKind::MOVNTDQ:
      if (CheckSseGate(ctx)) {
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::FULL128, insn.reg, /*is_store=*/true,
                         /*align16=*/true);
      }
      return true;

    case X86OpKind::MOVNTQ:
      if (CheckMmxGate(ctx)) {
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::MM64, insn.reg, /*is_store=*/true,
                         /*align16=*/false);
      }
      return true;

    case X86OpKind::MOVLPS:
    case X86OpKind::MOVLPD:
      if (CheckSseGate(ctx)) {
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::LO64_PRESERVE_HI, insn.reg,
                         insn.operand_form == X86OperandForm::RM_REG, /*align16=*/false);
      }
      return true;

    case X86OpKind::MOVHPS:
    case X86OpKind::MOVHPD:
      if (CheckSseGate(ctx)) {
        EmitXmmMemHelper(ctx, insn, X86XmmMemOp::HI64_PRESERVE_LO, insn.reg,
                         insn.operand_form == X86OperandForm::RM_REG, /*align16=*/false);
      }
      return true;

    case X86OpKind::MOVDDUP:
      if (CheckSseGate(ctx)) {
        if (insn.is_mem) {
          EmitXmmMemHelper(ctx, insn, X86XmmMemOp::MOVDDUP_64, insn.reg, /*is_store=*/false,
                           /*align16=*/false);
        } else {
          const IrTemp lo = ctx.ReadXmmLo(insn.rm);
          ctx.WriteXmmLo(insn.reg, lo);
          ctx.WriteXmmHi(insn.reg, lo);
        }
      }
      return true;

    case X86OpKind::MOVSLDUP:
      if (CheckSseGate(ctx)) {
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MOVSLDUP, insn.reg, insn.rm);
      }
      return true;

    case X86OpKind::MOVSHDUP:
      if (CheckSseGate(ctx)) {
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MOVSHDUP, insn.reg, insn.rm);
      }
      return true;

    case X86OpKind::MOVHLPS:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::MOVHLPS, /*is_mmx=*/false);
      }
      return true;

    case X86OpKind::MOVLHPS:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::MOVLHPS, /*is_mmx=*/false);
      }
      return true;

    case X86OpKind::MOVQ2DQ:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::MOVQ2DQ, /*is_mmx=*/false);
      }
      return true;

    case X86OpKind::MOVDQ2Q:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::MOVDQ2Q, /*is_mmx=*/false);
      }
      return true;

    case X86OpKind::MASKMOVQ:
      TranslateMaskMov(ctx, insn, /*is_mmx=*/true);
      return true;

    case X86OpKind::MASKMOVDQU:
      TranslateMaskMov(ctx, insn, /*is_mmx=*/false);
      return true;

    // -------------------------------------------------------------------------
    // Bitwise Logical Ops (Inline 2x64b for XMM Reg-Reg)
    // -------------------------------------------------------------------------
    case X86OpKind::PAND:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::PAND, IrOp::AND, false, false);
      return true;
    case X86OpKind::PANDN:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::PANDN, IrOp::ANDN, true, false);
      return true;
    case X86OpKind::POR:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::POR, IrOp::OR, false, false);
      return true;
    case X86OpKind::PXOR:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::PXOR, IrOp::XOR, false, false);
      return true;
    case X86OpKind::ANDPS:
    case X86OpKind::ANDPD:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::PAND, IrOp::AND, false, true);
      return true;
    case X86OpKind::ANDNPS:
    case X86OpKind::ANDNPD:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::PANDN, IrOp::ANDN, true, true);
      return true;
    case X86OpKind::ORPS:
    case X86OpKind::ORPD:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::POR, IrOp::OR, false, true);
      return true;
    case X86OpKind::XORPS:
    case X86OpKind::XORPD:
      TranslateBitwiseOp(ctx, insn, X86SimdIntOp::PXOR, IrOp::XOR, false, true);
      return true;

    // -------------------------------------------------------------------------
    // SSE / SSE2 / SSE3 / SSE4.1 Floating-Point Ops
    // -------------------------------------------------------------------------
    case X86OpKind::ADDSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ADD_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::ADDSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ADD_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::ADDPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ADD_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::ADDPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ADD_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::SUBSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SUB_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::SUBSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SUB_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::SUBPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SUB_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::SUBPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SUB_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::MULSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MUL_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::MULSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MUL_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::MULPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MUL_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::MULPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MUL_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::DIVSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::DIV_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::DIVSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::DIV_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::DIVPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::DIV_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::DIVPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::DIV_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::MINSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MIN_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::MINSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MIN_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::MINPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MIN_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::MINPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MIN_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::MAXSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MAX_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::MAXSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MAX_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::MAXPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MAX_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::MAXPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::MAX_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::SQRTSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SQRT_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::SQRTSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SQRT_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::SQRTPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SQRT_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::SQRTPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::SQRT_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::RCPSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::RCP_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::RCPPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::RCP_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::RSQRTSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::RSQRT_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::RSQRTPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::RSQRT_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::ADDSUBPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ADDSUB_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::ADDSUBPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ADDSUB_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::HADDPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::HADD_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::HADDPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::HADD_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::HSUBPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::HSUB_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::HSUBPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::HSUB_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::ROUNDSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ROUND_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::ROUNDSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ROUND_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::ROUNDPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ROUND_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::ROUNDPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::ROUND_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::DPPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::DP_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::DPPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::DP_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CMPSS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CMP_SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CMPSD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CMP_SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CMPPS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CMP_PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CMPPD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CMP_PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::COMISS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::COMISS, insn.reg, insn.rm, /*writes_rflags=*/true);
      return true;
    case X86OpKind::COMISD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::COMISD, insn.reg, insn.rm, /*writes_rflags=*/true);
      return true;
    case X86OpKind::UCOMISS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::UCOMISS, insn.reg, insn.rm, /*writes_rflags=*/true);
      return true;
    case X86OpKind::UCOMISD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::UCOMISD, insn.reg, insn.rm, /*writes_rflags=*/true);
      return true;

    // -------------------------------------------------------------------------
    // SSE / SSE2 / Hybrid MMX Conversions
    // -------------------------------------------------------------------------
    case X86OpKind::CVTSS2SD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTSS2SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTSD2SS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTSD2SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPS2PD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPS2PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPD2PS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPD2PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTSI2SS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTSI2SS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTSI2SD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTSI2SD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTSS2SI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTSS2SI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTSD2SI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTSD2SI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTTSS2SI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTTSS2SI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTTSD2SI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTTSD2SI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTDQ2PS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTDQ2PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPS2DQ:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPS2DQ, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTTPS2DQ:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTTPS2DQ, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTDQ2PD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTDQ2PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPD2DQ:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPD2DQ, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTTPD2DQ:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTTPD2DQ, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPI2PS:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPI2PS, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPS2PI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPS2PI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTTPS2PI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTTPS2PI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPI2PD:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPI2PD, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTPD2PI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTPD2PI, insn.reg, insn.rm);
      return true;
    case X86OpKind::CVTTPD2PI:
      if (CheckSseGate(ctx))
        EmitSseFpHelper(ctx, insn, X86SseFpOp::CVTTPD2PI, insn.reg, insn.rm);
      return true;

    // -------------------------------------------------------------------------
    // FP Shuffles, Unpacks & Masks
    // -------------------------------------------------------------------------
    case X86OpKind::UNPCKLPS:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::UNPCKLPS, false);
      return true;
    case X86OpKind::UNPCKLPD:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::UNPCKLPD, false);
      return true;
    case X86OpKind::UNPCKHPS:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::UNPCKHPS, false);
      return true;
    case X86OpKind::UNPCKHPD:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::UNPCKHPD, false);
      return true;
    case X86OpKind::SHUFPS:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::SHUFPS, false);
      return true;
    case X86OpKind::SHUFPD:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::SHUFPD, false);
      return true;
    case X86OpKind::MOVMSKPS:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::MOVMSKPS, false);
      return true;
    case X86OpKind::MOVMSKPD:
      if (CheckSseGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::MOVMSKPD, false);
      return true;
    case X86OpKind::PMOVMSKB: {
      const bool is_mmx = (insn.mandatory_prefix == 0U);
      if (CheckSimdGate(ctx, is_mmx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PMOVMSKB, is_mmx);
      }
      return true;
    }

    // -------------------------------------------------------------------------
    // MMX & SSE2 / SSSE3 / SSE4.1 / SSE4.2 Packed Integer Ops
    // -------------------------------------------------------------------------
#define PRISM_X86_SIMD_DUAL(OP)                              \
  case X86OpKind::OP: {                                      \
    const bool is_mmx = (insn.mandatory_prefix == 0U);       \
    if (CheckSimdGate(ctx, is_mmx)) {                        \
      EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::OP, is_mmx); \
    }                                                        \
    return true;                                             \
  }
#define PRISM_X86_SIMD_SSE(OP)                              \
  case X86OpKind::OP:                                       \
    if (CheckSseGate(ctx)) {                                \
      EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::OP, false); \
    }                                                       \
    return true;

      PRISM_X86_SIMD_DUAL(PUNPCKLBW)
      PRISM_X86_SIMD_DUAL(PUNPCKLWD)
      PRISM_X86_SIMD_DUAL(PUNPCKLDQ)
      PRISM_X86_SIMD_SSE(PUNPCKLQDQ)
      PRISM_X86_SIMD_DUAL(PUNPCKHBW)
      PRISM_X86_SIMD_DUAL(PUNPCKHWD)
      PRISM_X86_SIMD_DUAL(PUNPCKHDQ)
      PRISM_X86_SIMD_SSE(PUNPCKHQDQ)
      PRISM_X86_SIMD_DUAL(PACKSSWB)
      PRISM_X86_SIMD_DUAL(PACKUSWB)
      PRISM_X86_SIMD_DUAL(PACKSSDW)
      PRISM_X86_SIMD_SSE(PACKUSDW)

    case X86OpKind::PSHUFW:
      if (CheckMmxGate(ctx))
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PSHUFW, true);
      return true;
      PRISM_X86_SIMD_SSE(PSHUFD)
      PRISM_X86_SIMD_SSE(PSHUFHW)
      PRISM_X86_SIMD_SSE(PSHUFLW)
      PRISM_X86_SIMD_DUAL(PSHUFB)
      PRISM_X86_SIMD_DUAL(PALIGNR)

      PRISM_X86_SIMD_DUAL(PADDB)
      PRISM_X86_SIMD_DUAL(PADDW)
      PRISM_X86_SIMD_DUAL(PADDD)
      PRISM_X86_SIMD_DUAL(PADDQ)
      PRISM_X86_SIMD_DUAL(PADDSB)
      PRISM_X86_SIMD_DUAL(PADDSW)
      PRISM_X86_SIMD_DUAL(PADDUSB)
      PRISM_X86_SIMD_DUAL(PADDUSW)
      PRISM_X86_SIMD_DUAL(PSUBB)
      PRISM_X86_SIMD_DUAL(PSUBW)
      PRISM_X86_SIMD_DUAL(PSUBD)
      PRISM_X86_SIMD_DUAL(PSUBQ)
      PRISM_X86_SIMD_DUAL(PSUBSB)
      PRISM_X86_SIMD_DUAL(PSUBSW)
      PRISM_X86_SIMD_DUAL(PSUBUSB)
      PRISM_X86_SIMD_DUAL(PSUBUSW)

      PRISM_X86_SIMD_DUAL(PMULLW)
      PRISM_X86_SIMD_DUAL(PMULHW)
      PRISM_X86_SIMD_DUAL(PMULHUW)
      PRISM_X86_SIMD_DUAL(PMULUDQ)
      PRISM_X86_SIMD_SSE(PMULDQ)
      PRISM_X86_SIMD_SSE(PMULLD)
      PRISM_X86_SIMD_DUAL(PMADDWD)
      PRISM_X86_SIMD_DUAL(PMADDUBSW)
      PRISM_X86_SIMD_DUAL(PMULHRSW)
      PRISM_X86_SIMD_DUAL(PAVGB)
      PRISM_X86_SIMD_DUAL(PAVGW)
      PRISM_X86_SIMD_DUAL(PSADBW)
      PRISM_X86_SIMD_SSE(MPSADBW)
      PRISM_X86_SIMD_SSE(PHMINPOSUW)

      PRISM_X86_SIMD_DUAL(PMINUB)
      PRISM_X86_SIMD_DUAL(PMINSW)
      PRISM_X86_SIMD_SSE(PMINSB)
      PRISM_X86_SIMD_SSE(PMINSD)
      PRISM_X86_SIMD_SSE(PMINUW)
      PRISM_X86_SIMD_SSE(PMINUD)
      PRISM_X86_SIMD_DUAL(PMAXUB)
      PRISM_X86_SIMD_DUAL(PMAXSW)
      PRISM_X86_SIMD_SSE(PMAXSB)
      PRISM_X86_SIMD_SSE(PMAXSD)
      PRISM_X86_SIMD_SSE(PMAXUW)
      PRISM_X86_SIMD_SSE(PMAXUD)

      PRISM_X86_SIMD_DUAL(PCMPGTB)
      PRISM_X86_SIMD_DUAL(PCMPGTW)
      PRISM_X86_SIMD_DUAL(PCMPGTD)
      PRISM_X86_SIMD_SSE(PCMPGTQ)
      PRISM_X86_SIMD_DUAL(PCMPEQB)
      PRISM_X86_SIMD_DUAL(PCMPEQW)
      PRISM_X86_SIMD_DUAL(PCMPEQD)
      PRISM_X86_SIMD_SSE(PCMPEQQ)

      PRISM_X86_SIMD_DUAL(PHADDW)
      PRISM_X86_SIMD_DUAL(PHADDD)
      PRISM_X86_SIMD_DUAL(PHADDSW)
      PRISM_X86_SIMD_DUAL(PHSUBW)
      PRISM_X86_SIMD_DUAL(PHSUBD)
      PRISM_X86_SIMD_DUAL(PHSUBSW)
      PRISM_X86_SIMD_DUAL(PSIGNB)
      PRISM_X86_SIMD_DUAL(PSIGNW)
      PRISM_X86_SIMD_DUAL(PSIGND)
      PRISM_X86_SIMD_DUAL(PABSB)
      PRISM_X86_SIMD_DUAL(PABSW)
      PRISM_X86_SIMD_DUAL(PABSD)

      PRISM_X86_SIMD_SSE(PBLENDVB)
      PRISM_X86_SIMD_SSE(BLENDVPS)
      PRISM_X86_SIMD_SSE(BLENDVPD)
      PRISM_X86_SIMD_SSE(BLENDPS)
      PRISM_X86_SIMD_SSE(BLENDPD)
      PRISM_X86_SIMD_SSE(PBLENDW)

      PRISM_X86_SIMD_SSE(PMOVSXBW)
      PRISM_X86_SIMD_SSE(PMOVSXBD)
      PRISM_X86_SIMD_SSE(PMOVSXBQ)
      PRISM_X86_SIMD_SSE(PMOVSXWD)
      PRISM_X86_SIMD_SSE(PMOVSXWQ)
      PRISM_X86_SIMD_SSE(PMOVSXDQ)
      PRISM_X86_SIMD_SSE(PMOVZXBW)
      PRISM_X86_SIMD_SSE(PMOVZXBD)
      PRISM_X86_SIMD_SSE(PMOVZXBQ)
      PRISM_X86_SIMD_SSE(PMOVZXWD)
      PRISM_X86_SIMD_SSE(PMOVZXWQ)
      PRISM_X86_SIMD_SSE(PMOVZXDQ)

      PRISM_X86_SIMD_SSE(PINSRB)
      PRISM_X86_SIMD_DUAL(PINSRW)
      PRISM_X86_SIMD_SSE(PINSRD)
      PRISM_X86_SIMD_SSE(PINSRQ)
      PRISM_X86_SIMD_SSE(INSERTPS)

#undef PRISM_X86_SIMD_SSE
#undef PRISM_X86_SIMD_DUAL

    case X86OpKind::PSRLW:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSRLW, X86SimdIntOp::PSRLW_IMM);
      return true;
    case X86OpKind::PSRLD:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSRLD, X86SimdIntOp::PSRLD_IMM);
      return true;
    case X86OpKind::PSRLQ:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSRLQ, X86SimdIntOp::PSRLQ_IMM);
      return true;
    case X86OpKind::PSRAW:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSRAW, X86SimdIntOp::PSRAW_IMM);
      return true;
    case X86OpKind::PSRAD:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSRAD, X86SimdIntOp::PSRAD_IMM);
      return true;
    case X86OpKind::PSLLW:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSLLW, X86SimdIntOp::PSLLW_IMM);
      return true;
    case X86OpKind::PSLLD:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSLLD, X86SimdIntOp::PSLLD_IMM);
      return true;
    case X86OpKind::PSLLQ:
      TranslatePackedShift(ctx, insn, X86SimdIntOp::PSLLQ, X86SimdIntOp::PSLLQ_IMM);
      return true;
    case X86OpKind::PSRLDQ:
      if (CheckSseGate(ctx)) {
        EmitSimdIntHelper(ctx, X86SimdIntOp::PSRLDQ, insn.rm, 0U, static_cast<uint8_t>(insn.imm),
                          false, false, false, false, ctx.builder.EmitConst(0ULL));
      }
      return true;
    case X86OpKind::PSLLDQ:
      if (CheckSseGate(ctx)) {
        EmitSimdIntHelper(ctx, X86SimdIntOp::PSLLDQ, insn.rm, 0U, static_cast<uint8_t>(insn.imm),
                          false, false, false, false, ctx.builder.EmitConst(0ULL));
      }
      return true;

    case X86OpKind::PEXTRB:
      TranslateExtract(ctx, insn, X86SimdIntOp::PEXTRB, /*is_mmx=*/false);
      return true;
    case X86OpKind::PEXTRW:
      TranslateExtract(ctx, insn, X86SimdIntOp::PEXTRW,
                       insn.operand_form == X86OperandForm::REG_RM && insn.mandatory_prefix == 0U);
      return true;
    case X86OpKind::PEXTRD:
      TranslateExtract(ctx, insn, X86SimdIntOp::PEXTRD, /*is_mmx=*/false);
      return true;
    case X86OpKind::PEXTRQ:
      TranslateExtract(ctx, insn, X86SimdIntOp::PEXTRQ, /*is_mmx=*/false);
      return true;
    case X86OpKind::EXTRACTPS:
      TranslateExtract(ctx, insn, X86SimdIntOp::EXTRACTPS, /*is_mmx=*/false);
      return true;

    case X86OpKind::PTEST:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PTEST, false, /*writes_rflags=*/true);
      }
      return true;

    case X86OpKind::PCMPESTRM:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PCMPESTRM, false, /*writes_rflags=*/true);
      }
      return true;
    case X86OpKind::PCMPESTRI:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PCMPESTRI, false, /*writes_rflags=*/true);
      }
      return true;
    case X86OpKind::PCMPISTRM:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PCMPISTRM, false, /*writes_rflags=*/true);
      }
      return true;
    case X86OpKind::PCMPISTRI:
      if (CheckSseGate(ctx)) {
        EmitSimdIntRegRm(ctx, insn, X86SimdIntOp::PCMPISTRI, false, /*writes_rflags=*/true);
      }
      return true;

    default:
      return TranslateX86X87(ctx, insn);
  }
}

}  // namespace prism
