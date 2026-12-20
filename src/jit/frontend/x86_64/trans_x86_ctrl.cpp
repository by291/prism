// =============================================================================
// jit/frontend/x86_64/trans_x86_ctrl.cpp — x86_64 Control Flow, Flags & Strings
// =============================================================================
//
// Lowers Long Mode control-transfer, conditional select/set, flag-manipulation,
// and string (`MOVS`/`STOS`/`LODS`/`CMPS`/`SCAS`) instructions onto Prism's
// flat SSA IR without introducing any new `IrOp`.
//
// Key invariants:
//   - Conditional branches (`Jcc`), `CMOVcc`, and `SETcc` invoke
//     `X86TransCtx::TryFuseCond()` so preceding `CMP`/`TEST`/`ADD`/`SUB`/`AND`/
//     `OR`/`XOR` instructions lower directly to inline `BRANCH_COND` / `SET_COND`
//     with zero `CALL_HELPER` calls on the common path.
//   - `FlushLazyCc()` runs before every `BRANCH_COND` and TB exit so both
//     taken (`slot 0`) and fallthrough (`slot 1`) edges observe up-to-date
//     architectural `kCc*` state.
//   - `CALL`, `RET`, `LEAVE`, `PUSHF`, and `POPF` commit `RSP` only after
//     stack memory accesses and canonical target checks succeed, keeping
//     `#SS(0)` / `#PF` / `#GP(0)` traps strictly precise.
//   - 32-bit `CMOVcc` always zero-extends bits `[63:32]` of the destination GPR
//     even when the condition is false (handled via `ReadGpr`/`WriteGpr` width
//     `4`), and memory-source `CMOVcc` always reads memory unconditionally.
//   - `REP`-prefixed string ops inspect `HelperX86RepString`'s return value:
//     when non-zero (mid-loop yield on `stop_requested` with `RCX > 0`), the
//     block exits via `slot 1` at `ctx.pc` with `0` extra `insns_so_far` so
//     `instret` is never double-counted.
// =============================================================================

#include "jit/frontend/x86_64/x86_translator_internal.hpp"

#include <cstdint>

namespace prism {
namespace {

constexpr uint8_t kRcx = static_cast<uint8_t>(X86Gpr::RCX);
constexpr uint8_t kRsp = static_cast<uint8_t>(X86Gpr::RSP);
constexpr uint8_t kRbp = static_cast<uint8_t>(X86Gpr::RBP);

// Masks `SF`, `ZF`, `AF`, `PF`, and `CF` transferred by `LAHF`/`SAHF`.
constexpr uint64_t kSahfMask =
    kX86RflagsSf | kX86RflagsZf | kX86RflagsAf | kX86RflagsPf | kX86RflagsCf;

constexpr CondCode InvertCond(CondCode cc) noexcept {
  switch (cc) {
    case CondCode::EQ:
      return CondCode::NE;
    case CondCode::NE:
      return CondCode::EQ;
    case CondCode::LT:
      return CondCode::GE;
    case CondCode::GE:
      return CondCode::LT;
    case CondCode::LT_U:
      return CondCode::GE_U;
    case CondCode::GE_U:
      return CondCode::LT_U;
  }
  return CondCode::NE;
}

IrTemp ReadRm(X86TransCtx& ctx, const X86DecodedInsn& insn, uint8_t size, IrTemp& ea_out,
              bool& is_ss_out) {
  if (insn.is_mem) {
    ea_out = ctx.ComputeEa(insn, ctx.next_rip, is_ss_out);
    return ctx.EmitLoadMem(ea_out, size, /*sign_extend=*/false, is_ss_out);
  }
  ea_out = kInvalidTemp;
  is_ss_out = false;
  return ctx.ReadGpr(insn.rm, size, insn.prefixes.has_rex);
}

// Computes a wrapped linear target for non-64 relative branches (`cs_base + ((next_ip + disp) &
// mask)`).
IrTemp EmitNon64RelTarget(const X86TransCtx& ctx, IrTemp cs_base, int64_t disp, uint8_t op_size) {
  IrBuilder& b = ctx.builder;
  const IrTemp next_off = b.EmitAlu(IrOp::SUB, b.EmitConst(ctx.next_rip), cs_base);
  const IrTemp raw_target =
      b.EmitAlu(IrOp::ADD, next_off, b.EmitConst(static_cast<uint64_t>(disp)));
  return b.EmitAlu(IrOp::ADD, cs_base, ctx.MaskToWidth(raw_target, op_size));
}

// Emits a taken/fallthrough exit pair for a direct conditional branch.
// `slot 0` carries the taken target (or `#GP(0)` if non-canonical in `LONG_64`),
// and `slot 1` carries the fallthrough `next_rip`. In non-64 modes, the taken
// target wraps cleanly modulo 16/32 bits relative to `CS.base`.
void EmitCondBranchExits(X86TransCtx& ctx, size_t br_fall, int64_t disp, uint8_t op_size) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  if (ctx.spec.mode == X86ExecMode::LONG_64) {
    const Addr target = ctx.next_rip + static_cast<uint64_t>(disp);
    if (!IsCanonicalX86Addr(target)) {
      ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
      ctx.block_ended = false;
    } else {
      b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
    }
  } else {
    const IrTemp cs_base = ctx.EmitReadSegBase(X86Seg::CS);
    const IrTemp target = EmitNon64RelTarget(ctx, cs_base, disp, op_size);
    b.EmitExitIndirect(target, next_insns);
  }
  b.PatchBranchTarget(br_fall, b.NextInstIndex());
  b.EmitExitDirect(/*exit_slot=*/1U, ctx.next_rip, next_insns);
  ctx.block_ended = true;
}

void TranslateJmp(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  if (insn.operand_form == X86OperandForm::REL_BRANCH) {
    if (ctx.spec.mode == X86ExecMode::LONG_64) {
      const Addr target = ctx.next_rip + static_cast<uint64_t>(insn.disp);
      if (!IsCanonicalX86Addr(target)) {
        ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
        return;
      }
      ctx.FlushLazyCc();
      b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
    } else {
      ctx.FlushLazyCc();
      const IrTemp cs_base = ctx.EmitReadSegBase(X86Seg::CS);
      const IrTemp target = EmitNon64RelTarget(ctx, cs_base, insn.disp, insn.op_size);
      b.EmitExitIndirect(target, next_insns);
    }
    ctx.block_ended = true;
    return;
  }

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  IrTemp target = ReadRm(ctx, insn, insn.op_size, ea, is_ss);
  if (ctx.spec.mode == X86ExecMode::LONG_64) {
    ctx.EmitCanonicalCheck(target, X86Exception::GP);
    ctx.FlushLazyCc();
  } else {
    ctx.FlushLazyCc();
    target = b.EmitAlu(IrOp::ADD, ctx.EmitReadSegBase(X86Seg::CS),
                       ctx.MaskToWidth(target, insn.op_size));
  }
  b.EmitExitIndirect(target, next_insns);
  ctx.block_ended = true;
}

void TranslateFarJmpCall(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  const bool is_call = (insn.op == X86OpKind::CALL_FAR);

  IrTemp new_off = kInvalidTemp;
  IrTemp new_sel = kInvalidTemp;
  if (insn.operand_form == X86OperandForm::FAR_PTR) {
    new_off = b.EmitConst(insn.imm);
    new_sel = b.EmitConst(insn.imm2 & 0xFFFFULL);
  } else {
    if (!insn.is_mem) {
      ctx.EmitUd();
      return;
    }
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    new_off = ctx.EmitLoadMem(ea, insn.op_size, /*sign_extend=*/false, is_ss);
    const IrTemp sel_ea = b.EmitAlu(IrOp::ADD, ea, b.EmitConst(insn.op_size));
    new_sel = ctx.EmitLoadMem(sel_ea, 2U, /*sign_extend=*/false, is_ss);
  }

  ctx.FlushLazyCc();
  const IrTemp meta = b.EmitConst(PackX86FarBranchMeta(is_call, insn.op_size, ctx.insns_so_far));
  const IrTemp sel_and_meta =
      b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::AND, new_sel, b.EmitConst(0xFFFFULL)), meta);
  const IrTemp args[4] = {
      new_off,
      sel_and_meta,
      ctx.EmitPcAddr(0),
      ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc)),
  };
  const IrTemp target = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.far_jmp_call), args,
                                         4U, /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();
  b.EmitExitIndirect(target, next_insns);
  ctx.block_ended = true;
}

void TranslateJcc(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;

  X86FusedCond fused{};
  size_t br_fall = 0U;
  if (ctx.TryFuseCond(insn.cc, fused)) {
    // Commit pending lazy-CC slots before branching so both exits preserve flags,
    // while branching directly on live SSA temps with zero `CALL_HELPER`.
    ctx.FlushLazyCc();
    br_fall = b.EmitBranchCond(InvertCond(fused.cond), fused.lhs, fused.rhs, 0ULL);
  } else {
    const IrTemp taken = ctx.EmitEvalCond(insn.cc);
    br_fall = b.EmitBranchCond(CondCode::EQ, taken, b.EmitConst(0ULL), 0ULL);
  }
  EmitCondBranchExits(ctx, br_fall, insn.disp, insn.op_size);
}

void TranslateJrcxz(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const IrTemp count = ctx.ReadGpr(kRcx, insn.addr_size, /*has_rex=*/true);
  ctx.FlushLazyCc();
  const size_t br_fall = b.EmitBranchCond(CondCode::NE, count, b.EmitConst(0ULL), 0ULL);
  EmitCondBranchExits(ctx, br_fall, insn.disp, insn.op_size);
}

void TranslateLoop(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;

  // Sample `ZF` before modifying `RCX` (note `LOOP*` does not affect flags).
  IrTemp zf_match = kInvalidTemp;
  if (insn.op == X86OpKind::LOOPE) {
    zf_match = ctx.EmitEvalCond(4U);  // E / Z (`ZF == 1`)
  } else if (insn.op == X86OpKind::LOOPNE) {
    zf_match = ctx.EmitEvalCond(5U);  // NE / NZ (`ZF == 0`)
  }

  const IrTemp old_count = ctx.ReadGpr(kRcx, insn.addr_size, /*has_rex=*/true);
  const IrTemp new_count =
      ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, old_count, b.EmitConst(1ULL)), insn.addr_size);
  ctx.WriteGpr(kRcx, new_count, insn.addr_size, /*has_rex=*/true);

  ctx.FlushLazyCc();
  size_t br_fall = 0U;
  if (zf_match == kInvalidTemp) {
    br_fall = b.EmitBranchCond(CondCode::EQ, new_count, b.EmitConst(0ULL), 0ULL);
  } else {
    const IrTemp nz = b.EmitSetCond(CondCode::NE, new_count, b.EmitConst(0ULL));
    const IrTemp taken = b.EmitAlu(IrOp::AND, nz, zf_match);
    br_fall = b.EmitBranchCond(CondCode::EQ, taken, b.EmitConst(0ULL), 0ULL);
  }
  EmitCondBranchExits(ctx, br_fall, insn.disp, insn.op_size);
}

void TranslateCall(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  const uint8_t stack_sz = ctx.StackWidth();
  const uint8_t ret_sz = insn.op_size;
  const bool is_long64 = (ctx.spec.mode == X86ExecMode::LONG_64);

  Addr direct_target = 0ULL;
  IrTemp indirect_target = kInvalidTemp;
  IrTemp cs_base = kInvalidTemp;
  if (insn.operand_form == X86OperandForm::REL_BRANCH) {
    if (is_long64) {
      direct_target = ctx.next_rip + static_cast<uint64_t>(insn.disp);
      if (!IsCanonicalX86Addr(direct_target)) {
        ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
        return;
      }
    } else {
      ctx.FlushLazyCc();
      cs_base = ctx.EmitReadSegBase(X86Seg::CS);
      indirect_target = EmitNon64RelTarget(ctx, cs_base, insn.disp, ret_sz);
    }
  } else {
    IrTemp ea = kInvalidTemp;
    bool is_ss = false;
    indirect_target = ReadRm(ctx, insn, ret_sz, ea, is_ss);
    if (is_long64) {
      ctx.EmitCanonicalCheck(indirect_target, X86Exception::GP);
    } else {
      ctx.FlushLazyCc();
      cs_base = ctx.EmitReadSegBase(X86Seg::CS);
      indirect_target = b.EmitAlu(IrOp::ADD, cs_base, ctx.MaskToWidth(indirect_target, ret_sz));
    }
  }

  // Push `next_ip`/`next_rip` before committing `SP/ESP/RSP` so stack faults remain precise.
  const IrTemp old_sp = ctx.ReadGpr(kRsp, stack_sz);
  const IrTemp new_sp =
      ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, old_sp, b.EmitConst(ret_sz)), stack_sz);
  const IrTemp ret_ip =
      is_long64 ? ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc))
                : ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, b.EmitConst(ctx.next_rip), cs_base), ret_sz);
  ctx.EmitStoreMem(ctx.EmitStackLinear(new_sp), ret_ip, ret_sz, /*is_ss_seg=*/true);
  ctx.WriteGpr(kRsp, new_sp, stack_sz);

  ctx.FlushLazyCc();
  if (is_long64 && insn.operand_form == X86OperandForm::REL_BRANCH) {
    b.EmitExitDirect(/*exit_slot=*/0U, direct_target, next_insns);
  } else {
    b.EmitExitIndirect(indirect_target, next_insns);
  }
  ctx.block_ended = true;
}

void TranslateRet(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  const uint8_t stack_sz = ctx.StackWidth();
  const uint8_t ret_sz = insn.op_size;

  const IrTemp old_sp = ctx.ReadGpr(kRsp, stack_sz);
  IrTemp target = ctx.EmitLoadMem(ctx.EmitStackLinear(old_sp), ret_sz, /*sign_extend=*/false,
                                  /*is_ss_seg=*/true);
  // Validate canonical target BEFORE committing `RSP` so `#GP(0)` leaves `RSP` intact.
  if (ctx.spec.mode == X86ExecMode::LONG_64) {
    ctx.EmitCanonicalCheck(target, X86Exception::GP);
  } else {
    target = b.EmitAlu(IrOp::ADD, ctx.EmitReadSegBase(X86Seg::CS), ctx.MaskToWidth(target, ret_sz));
  }

  const uint64_t pop_bytes = ret_sz + (insn.has_imm ? (insn.imm & 0xFFFFULL) : 0ULL);
  const IrTemp new_sp =
      ctx.MaskToWidth(b.EmitAlu(IrOp::ADD, old_sp, b.EmitConst(pop_bytes)), stack_sz);
  ctx.WriteGpr(kRsp, new_sp, stack_sz);

  ctx.FlushLazyCc();
  b.EmitExitIndirect(target, next_insns);
  ctx.block_ended = true;
}

void TranslateLeave(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint8_t stack_sz = ctx.StackWidth();
  const uint8_t sz = insn.op_size;
  const IrTemp frame_ptr = ctx.ReadGpr(kRbp, stack_sz);
  // Load saved frame pointer before committing `SP/ESP/RSP` or `BP/EBP/RBP` for precise traps.
  const IrTemp saved_bp = ctx.EmitLoadMem(ctx.EmitStackLinear(frame_ptr), sz, /*sign_extend=*/false,
                                          /*is_ss_seg=*/true);
  const IrTemp new_sp = ctx.MaskToWidth(b.EmitAlu(IrOp::ADD, frame_ptr, b.EmitConst(sz)), stack_sz);
  ctx.WriteGpr(kRsp, new_sp, stack_sz);
  ctx.WriteGpr(kRbp, saved_bp, sz, /*has_rex=*/true);
}

void TranslateCmovcc(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  // Intel SDM Vol. 2A: memory-source `CMOVcc` always reads memory even when false.
  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp src = ReadRm(ctx, insn, sz, ea, is_ss);
  const IrTemp cond = ctx.EmitEvalCond(insn.cc);
  const IrTemp old_dst = ctx.ReadGpr(insn.reg, sz, rex);
  const IrTemp selected = ctx.SelectNonZero(cond, src, old_dst);
  // `WriteGpr` with `sz == 4` zero-extends bits `[63:32]` even when `cond == 0`.
  ctx.WriteGpr(insn.reg, selected, sz, rex);
}

void TranslateSetcc(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const IrTemp cond = ctx.EmitEvalCond(insn.cc);
  if (insn.is_mem) {
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    ctx.EmitStoreMem(ea, cond, 1U, is_ss);
  } else {
    ctx.WriteGpr(insn.rm, cond, 1U, insn.prefixes.has_rex);
  }
}

void TranslatePushf(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint8_t stack_sz = ctx.StackWidth();
  const uint8_t sz = insn.op_size;
  const IrTemp rflags = ctx.EmitMaterializeRflags();
  const IrTemp image = b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~(kX86RflagsRf | kX86RflagsVm)));
  const IrTemp old_sp = ctx.ReadGpr(kRsp, stack_sz);
  const IrTemp new_sp = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, old_sp, b.EmitConst(sz)), stack_sz);
  ctx.EmitStoreMem(ctx.EmitStackLinear(new_sp), image, sz, /*is_ss_seg=*/true);
  ctx.WriteGpr(kRsp, new_sp, stack_sz);
}

void TranslatePopf(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint8_t stack_sz = ctx.StackWidth();
  const uint8_t sz = insn.op_size;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  const IrTemp old_sp = ctx.ReadGpr(kRsp, stack_sz);
  const IrTemp popped =
      ctx.EmitLoadMem(ctx.EmitStackLinear(old_sp), sz, /*sign_extend=*/false, /*is_ss_seg=*/true);
  const IrTemp new_sp = ctx.MaskToWidth(b.EmitAlu(IrOp::ADD, old_sp, b.EmitConst(sz)), stack_sz);
  ctx.WriteGpr(kRsp, new_sp, stack_sz);

  // Delegate to `HelperX86Popf` for exact `CPL`/`IOPL` gating, `SMAP` `AC`
  // SoftTLB bank sync, and `IF` 0->1 budget yield, then end the TB so JIT
  // backends reload pinned `tlb_ptr` and evaluate newly deliverable IRQs.
  ctx.FlushLazyCc();
  const IrTemp args[2] = {popped, b.EmitConst(sz)};
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.popf), args, 2U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();
  b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
  ctx.block_ended = true;
}

void TranslateStringOp(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  X86StringOp str_op = X86StringOp::MOVS;
  bool uses_zf = false;
  switch (insn.op) {
    case X86OpKind::MOVS:
      str_op = X86StringOp::MOVS;
      break;
    case X86OpKind::STOS:
      str_op = X86StringOp::STOS;
      break;
    case X86OpKind::LODS:
      str_op = X86StringOp::LODS;
      break;
    case X86OpKind::CMPS:
      str_op = X86StringOp::CMPS;
      uses_zf = true;
      break;
    case X86OpKind::SCAS:
      str_op = X86StringOp::SCAS;
      uses_zf = true;
      break;
    default:
      ctx.EmitUd();
      return;
  }

  X86RepPrefix rep = X86RepPrefix::NONE;
  if (insn.prefixes.rep) {
    rep = uses_zf ? X86RepPrefix::REPE : X86RepPrefix::REP;
  } else if (insn.prefixes.repne && uses_zf) {
    rep = X86RepPrefix::REPNE;
  }

  ctx.FlushLazyCc();
  const uint64_t packed = PackX86RepStringArg(str_op, insn.op_size, rep, insn.addr_size,
                                              ctx.insns_so_far, insn.prefixes.seg_override);
  const IrTemp args[2] = {b.EmitConst(packed), ctx.EmitPcAddr(0)};
  const IrTemp yielded = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.rep_string), args, 2U,
                                          /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();

  if (rep != X86RepPrefix::NONE) {
    const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
    // `HelperX86RepString` returns `1` only when yielded mid-loop with `RCX > 0`,
    // having already set `cpu->pc = pc`, `cpu->instret += insns`, and `exec_budget = 0`.
    const size_t br_done = b.EmitBranchCond(CondCode::EQ, yielded, b.EmitConst(0ULL), 0ULL);
    b.EmitExitDirect(/*exit_slot=*/1U, ctx.pc, /*insns_executed=*/0U);
    b.PatchBranchTarget(br_done, b.NextInstIndex());
    b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
    ctx.block_ended = true;
  }
}

}  // namespace

bool TranslateX86Ctrl(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;

  auto reject_lock = [&]() -> bool {
    if (insn.prefixes.lock) {
      ctx.EmitUd();
      return true;
    }
    return false;
  };

  switch (insn.op) {
    case X86OpKind::JMP:
      if (!reject_lock()) {
        TranslateJmp(ctx, insn);
      }
      return true;

    case X86OpKind::JMP_FAR:
    case X86OpKind::CALL_FAR:
      if (!reject_lock()) {
        TranslateFarJmpCall(ctx, insn);
      }
      return true;

    case X86OpKind::JCC:
      if (!reject_lock()) {
        TranslateJcc(ctx, insn);
      }
      return true;

    case X86OpKind::JRCXZ:
      if (!reject_lock()) {
        TranslateJrcxz(ctx, insn);
      }
      return true;

    case X86OpKind::LOOP:
    case X86OpKind::LOOPE:
    case X86OpKind::LOOPNE:
      if (!reject_lock()) {
        TranslateLoop(ctx, insn);
      }
      return true;

    case X86OpKind::CALL:
      if (!reject_lock()) {
        TranslateCall(ctx, insn);
      }
      return true;

    case X86OpKind::RET:
      if (!reject_lock()) {
        TranslateRet(ctx, insn);
      }
      return true;

    case X86OpKind::LEAVE:
      if (!reject_lock()) {
        TranslateLeave(ctx, insn);
      }
      return true;

    case X86OpKind::CMOVCC:
      if (!reject_lock()) {
        TranslateCmovcc(ctx, insn);
      }
      return true;

    case X86OpKind::SETCC:
      if (!reject_lock()) {
        TranslateSetcc(ctx, insn);
      }
      return true;

    case X86OpKind::CLC:
      if (!reject_lock() && (ctx.live_flags_after & X86FlagMask::kCf) != 0U) {
        constexpr uint8_t kOtherArith =
            static_cast<uint8_t>(X86FlagMask::kAllArith & ~X86FlagMask::kCf);
        if ((ctx.live_flags_after & kOtherArith) == 0U) {
          constexpr uint64_t kSysMask = kX86RflagsValidMask & ~kX86RflagsArithMask;
          const IrTemp cur = b.EmitReadCpuU64(x86_slot::kRflags);
          const IrTemp rflags =
              b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::AND, cur, b.EmitConst(kSysMask)),
                        b.EmitConst(kX86RflagsReserved1));
          b.EmitWriteCpuU64(x86_slot::kRflags, rflags);
          b.EmitWriteCpuU64(x86_slot::kCcOp, b.EmitConst(0ULL));
          ctx.InvalidateLazyCc();
        } else {
          const IrTemp rflags = ctx.EmitMaterializeRflags();
          b.EmitWriteCpuU64(x86_slot::kRflags,
                            b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~kX86RflagsCf)));
        }
      }
      return true;

    case X86OpKind::STC:
      if (!reject_lock() && (ctx.live_flags_after & X86FlagMask::kCf) != 0U) {
        constexpr uint8_t kOtherArith =
            static_cast<uint8_t>(X86FlagMask::kAllArith & ~X86FlagMask::kCf);
        if ((ctx.live_flags_after & kOtherArith) == 0U) {
          constexpr uint64_t kSysMask = kX86RflagsValidMask & ~kX86RflagsArithMask;
          const IrTemp cur = b.EmitReadCpuU64(x86_slot::kRflags);
          const IrTemp rflags =
              b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::AND, cur, b.EmitConst(kSysMask)),
                        b.EmitConst(kX86RflagsReserved1 | kX86RflagsCf));
          b.EmitWriteCpuU64(x86_slot::kRflags, rflags);
          b.EmitWriteCpuU64(x86_slot::kCcOp, b.EmitConst(0ULL));
          ctx.InvalidateLazyCc();
        } else {
          const IrTemp rflags = ctx.EmitMaterializeRflags();
          b.EmitWriteCpuU64(x86_slot::kRflags,
                            b.EmitAlu(IrOp::OR, rflags, b.EmitConst(kX86RflagsCf)));
        }
      }
      return true;

    case X86OpKind::CMC:
      if (!reject_lock() && (ctx.live_flags_after & X86FlagMask::kCf) != 0U) {
        const IrTemp rflags = ctx.EmitMaterializeRflags();
        b.EmitWriteCpuU64(x86_slot::kRflags,
                          b.EmitAlu(IrOp::XOR, rflags, b.EmitConst(kX86RflagsCf)));
      }
      return true;

    case X86OpKind::CLD:
      if (!reject_lock()) {
        // `DF` (bit 10) is disjoint from `kX86RflagsArithMask`, so lazy CC stays live.
        const IrTemp rflags = b.EmitReadCpuU64(x86_slot::kRflags);
        b.EmitWriteCpuU64(x86_slot::kRflags,
                          b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~kX86RflagsDf)));
      }
      return true;

    case X86OpKind::STD:
      if (!reject_lock()) {
        const IrTemp rflags = b.EmitReadCpuU64(x86_slot::kRflags);
        b.EmitWriteCpuU64(x86_slot::kRflags,
                          b.EmitAlu(IrOp::OR, rflags, b.EmitConst(kX86RflagsDf)));
      }
      return true;

    case X86OpKind::LAHF:
      if (!reject_lock()) {
        const IrTemp rflags = ctx.EmitMaterializeRflags();
        const IrTemp ah = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::AND, rflags, b.EmitConst(kSahfMask)),
                                    b.EmitConst(kX86RflagsReserved1));
        ctx.WriteGpr(4U, ah, 1U, /*has_rex=*/false);
      }
      return true;

    case X86OpKind::SAHF:
      if (!reject_lock()) {
        constexpr uint8_t kSahfArithMask =
            static_cast<uint8_t>(X86FlagMask::kSf | X86FlagMask::kZf | X86FlagMask::kAf |
                                 X86FlagMask::kPf | X86FlagMask::kCf);
        if ((ctx.live_flags_after & kSahfArithMask) != 0U) {
          const IrTemp ah = ctx.ReadGpr(4U, 1U, /*has_rex=*/false);
          const IrTemp rflags = ctx.EmitMaterializeRflags();
          const IrTemp kept = b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~kSahfMask));
          const IrTemp loaded = b.EmitAlu(IrOp::AND, ah, b.EmitConst(kSahfMask));
          b.EmitWriteCpuU64(x86_slot::kRflags,
                            b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, kept, loaded),
                                      b.EmitConst(kX86RflagsReserved1)));
        }
      }
      return true;

    case X86OpKind::PUSHF:
      if (!reject_lock()) {
        TranslatePushf(ctx, insn);
      }
      return true;

    case X86OpKind::POPF:
      if (!reject_lock()) {
        TranslatePopf(ctx, insn);
      }
      return true;

    case X86OpKind::MOVS:
    case X86OpKind::STOS:
    case X86OpKind::LODS:
    case X86OpKind::CMPS:
    case X86OpKind::SCAS:
      if (!reject_lock()) {
        TranslateStringOp(ctx, insn);
      }
      return true;

    default:
      return false;
  }
}

}  // namespace prism
