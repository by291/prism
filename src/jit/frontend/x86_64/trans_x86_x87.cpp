// =============================================================================
// jit/frontend/x86_64/trans_x86_x87.cpp — x86_64 x87 FPU Instruction Translator
// =============================================================================
//
// Lowers 80-bit x87 floating-point instructions (`FLD`/`FST`/`FSTP`/`FILD`/
// `FIST*`/`FBLD`/`FBSTP`/`FXCH`, arithmetic, comparisons, transcendentals,
// constants, environment save/restore, control/status word ops, and `FWAIT`)
// onto Prism's flat SSA IR via `x87_exec` runtime helpers.
//
// Key invariants:
//   - `X87_*` gates on `fp_em || fp_ts` (`#NM`); `FWAIT` gates on
//     `fp_mp && fp_ts` (`#NM`) before deferred `#MF` check.
//   - All `CALL_HELPER` sites use `CallHelperEffect::CLOBBER_ALL`, flush live
//     lazy CC beforehand (including for `FCMOVcc` reading `RFLAGS`), and call
//     `ctx.ResetLazyCc()` after `FCOMI*`/`FUCOMI*`.
// =============================================================================

#include "jit/frontend/x86_64/trans_x86_fp_internal.hpp"

#include <cstdint>

namespace prism::x86_fp_detail {
namespace {

void EmitX87Arith(X86TransCtx& ctx, const X86DecodedInsn& insn, X87ArithOp aop, bool pop) {
  if (!CheckX87Gate(ctx)) {
    return;
  }
  if (insn.is_mem) {
    EmitX87Helper(ctx, insn, X86X87Op::ARITH_MEM, static_cast<uint8_t>(aop), insn.op_size,
                  /*check_pending_mf=*/true);
  } else if (insn.operand_form == X86OperandForm::REG_RM) {
    EmitX87Helper(ctx, insn, X86X87Op::ARITH_REG, static_cast<uint8_t>(aop),
                  PackX87RegArithSub(/*dst_st=*/0U, insn.rm, pop), /*check_pending_mf=*/true);
  } else {
    EmitX87Helper(ctx, insn, X86X87Op::ARITH_REG, static_cast<uint8_t>(aop),
                  PackX87RegArithSub(/*dst_st=*/insn.rm, /*src_st=*/0U, pop),
                  /*check_pending_mf=*/true);
  }
}

void EmitX87ArithInt(X86TransCtx& ctx, const X86DecodedInsn& insn, X87ArithOp aop) {
  if (!CheckX87Gate(ctx)) {
    return;
  }
  EmitX87Helper(ctx, insn, X86X87Op::ARITH_INT, static_cast<uint8_t>(aop), insn.op_size,
                /*check_pending_mf=*/true);
}

}  // namespace

bool TranslateX86X87(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  switch (insn.op) {
    case X86OpKind::FWAIT:
      if (CheckFwaitGate(ctx)) {
        EmitX87Helper(ctx, insn, X86X87Op::FWAIT, 0U, 0U, /*check_pending_mf=*/true);
      }
      return true;

    // -------------------------------------------------------------------------
    // Loads, Stores & Stack Exchange
    // -------------------------------------------------------------------------
    case X86OpKind::X87_FLD:
      if (CheckX87Gate(ctx)) {
        if (insn.is_mem) {
          EmitX87Helper(ctx, insn, X86X87Op::FLD_MEM, 0U, insn.op_size, true);
        } else {
          EmitX87Helper(ctx, insn, X86X87Op::FLD_REG, insn.rm, 0U, true);
        }
      }
      return true;
    case X86OpKind::X87_FST:
      if (CheckX87Gate(ctx)) {
        if (insn.is_mem) {
          EmitX87Helper(ctx, insn, X86X87Op::FST_MEM, 0U, insn.op_size, true);
        } else {
          EmitX87Helper(ctx, insn, X86X87Op::FST_REG, insn.rm, 0U, true);
        }
      }
      return true;
    case X86OpKind::X87_FSTP:
      if (CheckX87Gate(ctx)) {
        if (insn.is_mem) {
          EmitX87Helper(ctx, insn, X86X87Op::FSTP_MEM, 0U, insn.op_size, true);
        } else {
          EmitX87Helper(ctx, insn, X86X87Op::FSTP_REG, insn.rm, 0U, true);
        }
      }
      return true;
    case X86OpKind::X87_FILD:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FILD_MEM, 0U, insn.op_size, true);
      return true;
    case X86OpKind::X87_FIST:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FIST_MEM, 0U, insn.op_size, true);
      return true;
    case X86OpKind::X87_FISTP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FISTP_MEM, 0U, insn.op_size, true);
      return true;
    case X86OpKind::X87_FISTTP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FISTTP_MEM, 0U, insn.op_size, true);
      return true;
    case X86OpKind::X87_FBLD:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FBLD_MEM, 0U, 10U, true);
      return true;
    case X86OpKind::X87_FBSTP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FBSTP_MEM, 0U, 10U, true);
      return true;
    case X86OpKind::X87_FXCH:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FXCH, insn.rm, 0U, true);
      return true;

    // -------------------------------------------------------------------------
    // Floating-Point & Integer Arithmetic
    // -------------------------------------------------------------------------
    case X86OpKind::X87_FADD:
      EmitX87Arith(ctx, insn, X87ArithOp::ADD, false);
      return true;
    case X86OpKind::X87_FMUL:
      EmitX87Arith(ctx, insn, X87ArithOp::MUL, false);
      return true;
    case X86OpKind::X87_FSUB:
      EmitX87Arith(ctx, insn, X87ArithOp::SUB, false);
      return true;
    case X86OpKind::X87_FSUBR:
      EmitX87Arith(ctx, insn, X87ArithOp::SUBR, false);
      return true;
    case X86OpKind::X87_FDIV:
      EmitX87Arith(ctx, insn, X87ArithOp::DIV, false);
      return true;
    case X86OpKind::X87_FDIVR:
      EmitX87Arith(ctx, insn, X87ArithOp::DIVR, false);
      return true;
    case X86OpKind::X87_FADDP:
      EmitX87Arith(ctx, insn, X87ArithOp::ADD, true);
      return true;
    case X86OpKind::X87_FMULP:
      EmitX87Arith(ctx, insn, X87ArithOp::MUL, true);
      return true;
    case X86OpKind::X87_FSUBP:
      EmitX87Arith(ctx, insn, X87ArithOp::SUB, true);
      return true;
    case X86OpKind::X87_FSUBRP:
      EmitX87Arith(ctx, insn, X87ArithOp::SUBR, true);
      return true;
    case X86OpKind::X87_FDIVP:
      EmitX87Arith(ctx, insn, X87ArithOp::DIV, true);
      return true;
    case X86OpKind::X87_FDIVRP:
      EmitX87Arith(ctx, insn, X87ArithOp::DIVR, true);
      return true;
    case X86OpKind::X87_FIADD:
      EmitX87ArithInt(ctx, insn, X87ArithOp::ADD);
      return true;
    case X86OpKind::X87_FIMUL:
      EmitX87ArithInt(ctx, insn, X87ArithOp::MUL);
      return true;
    case X86OpKind::X87_FISUB:
      EmitX87ArithInt(ctx, insn, X87ArithOp::SUB);
      return true;
    case X86OpKind::X87_FISUBR:
      EmitX87ArithInt(ctx, insn, X87ArithOp::SUBR);
      return true;
    case X86OpKind::X87_FIDIV:
      EmitX87ArithInt(ctx, insn, X87ArithOp::DIV);
      return true;
    case X86OpKind::X87_FIDIVR:
      EmitX87ArithInt(ctx, insn, X87ArithOp::DIVR);
      return true;

    // -------------------------------------------------------------------------
    // Comparisons, Test, Examine & Conditional Move
    // -------------------------------------------------------------------------
    case X86OpKind::X87_FCOM:
    case X86OpKind::X87_FCOMP:
      if (CheckX87Gate(ctx)) {
        const uint8_t pops = (insn.op == X86OpKind::X87_FCOMP) ? 1U : 0U;
        if (insn.is_mem) {
          EmitX87Helper(ctx, insn, X86X87Op::FCOM_MEM, pops, insn.op_size, true);
        } else {
          EmitX87Helper(ctx, insn, X86X87Op::FCOM_REG, insn.rm, pops, true);
        }
      }
      return true;
    case X86OpKind::X87_FCOMPP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FCOM_REG, 1U, 2U, true);
      return true;
    case X86OpKind::X87_FUCOM:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FUCOM_REG, insn.rm, 0U, true);
      return true;
    case X86OpKind::X87_FUCOMP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FUCOM_REG, insn.rm, 1U, true);
      return true;
    case X86OpKind::X87_FUCOMPP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FUCOM_REG, 1U, 2U, true);
      return true;
    case X86OpKind::X87_FICOM:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FICOM_MEM, 0U, insn.op_size, true);
      return true;
    case X86OpKind::X87_FICOMP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FICOM_MEM, 1U, insn.op_size, true);
      return true;
    case X86OpKind::X87_FCOMI:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FCOMI_REG, insn.rm, 0U, true, /*writes_rflags=*/true);
      return true;
    case X86OpKind::X87_FCOMIP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FCOMI_REG, insn.rm, 1U, true, /*writes_rflags=*/true);
      return true;
    case X86OpKind::X87_FUCOMI:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FUCOMI_REG, insn.rm, 0U, true, /*writes_rflags=*/true);
      return true;
    case X86OpKind::X87_FUCOMIP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FUCOMI_REG, insn.rm, 1U, true, /*writes_rflags=*/true);
      return true;
    case X86OpKind::X87_FTST:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FTST, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FXAM:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FXAM, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FCMOV:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FCMOV, insn.rm, insn.cc, true);
      return true;

    // -------------------------------------------------------------------------
    // Unary Math & Transcendentals
    // -------------------------------------------------------------------------
    case X86OpKind::X87_FSQRT:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FSQRT, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FCHS:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FCHS, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FABS:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FABS, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FRNDINT:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FRNDINT, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FPREM:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FPREM, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FPREM1:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FPREM1, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FSCALE:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FSCALE, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FXTRACT:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FXTRACT, 0U, 0U, true);
      return true;

    case X86OpKind::X87_FSIN:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FSIN, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FCOS:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FCOS, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FSINCOS:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FSINCOS, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FPTAN:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FPTAN, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FPATAN:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FPATAN, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FYL2X:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FYL2X, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FYL2XP1:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FYL2XP1, 0U, 0U, true);
      return true;
    case X86OpKind::X87_F2XM1:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::F2XM1, 0U, 0U, true);
      return true;

    // -------------------------------------------------------------------------
    // Constants, Control / Status Words & Environment Save/Restore
    // -------------------------------------------------------------------------
    case X86OpKind::X87_FLD1:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::ONE), 0U,
                      true);
      return true;
    case X86OpKind::X87_FLDL2T:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::L2T), 0U,
                      true);
      return true;
    case X86OpKind::X87_FLDL2E:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::L2E), 0U,
                      true);
      return true;
    case X86OpKind::X87_FLDPI:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::PI), 0U, true);
      return true;
    case X86OpKind::X87_FLDLG2:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::LG2), 0U,
                      true);
      return true;
    case X86OpKind::X87_FLDLN2:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::LN2), 0U,
                      true);
      return true;
    case X86OpKind::X87_FLDZ:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLD_CONST, static_cast<uint8_t>(X87Const::ZERO), 0U,
                      true);
      return true;

    case X86OpKind::X87_FNINIT:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FNINIT, 0U, 0U, /*check_pending_mf=*/false);
      return true;
    case X86OpKind::X87_FLDCW:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLDCW, 0U, 2U, true);
      return true;
    case X86OpKind::X87_FNSTCW:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FNSTCW, 0U, 2U, /*check_pending_mf=*/false);
      return true;
    case X86OpKind::X87_FNSTSW:
      if (CheckX87Gate(ctx)) {
        if (insn.is_mem) {
          EmitX87Helper(ctx, insn, X86X87Op::FNSTSW_MEM, 0U, 2U, /*check_pending_mf=*/false);
        } else {
          EmitX87Helper(ctx, insn, X86X87Op::FNSTSW_AX, 0U, 0U, /*check_pending_mf=*/false);
        }
      }
      return true;
    case X86OpKind::X87_FNCLEX:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FNCLEX, 0U, 0U, /*check_pending_mf=*/false);
      return true;
    case X86OpKind::X87_FFREE:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FFREE, insn.rm, 0U, true);
      return true;
    case X86OpKind::X87_FFREEP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FFREE, insn.rm, 1U, true);
      return true;
    case X86OpKind::X87_FNOP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FWAIT, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FDECSTP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FDECSTP, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FINCSTP:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FINCSTP, 0U, 0U, true);
      return true;
    case X86OpKind::X87_FNSAVE:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FNSAVE, 0U, 108U, /*check_pending_mf=*/false);
      return true;
    case X86OpKind::X87_FRSTOR:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FRSTOR, 0U, 108U, true);
      return true;
    case X86OpKind::X87_FNSTENV:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FNSTENV, 0U, 28U, /*check_pending_mf=*/false);
      return true;
    case X86OpKind::X87_FLDENV:
      if (CheckX87Gate(ctx))
        EmitX87Helper(ctx, insn, X86X87Op::FLDENV, 0U, 28U, true);
      return true;

    default:
      return false;
  }
}

}  // namespace prism::x86_fp_detail
