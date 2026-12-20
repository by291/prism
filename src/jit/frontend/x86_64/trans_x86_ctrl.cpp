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

// Architectural RFLAGS bits writable by `POPF`/`POPFQ` at CPL 0 (`RF`/`VM` cleared).
constexpr uint64_t kPopfValidMask = kX86RflagsArithMask | kX86RflagsReserved1 | kX86RflagsTf |
                                    kX86RflagsIf | kX86RflagsDf | kX86RflagsIoplMask |
                                    kX86RflagsNt | kX86RflagsAc | kX86RflagsId;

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

// Emits a taken/fallthrough exit pair for a direct conditional branch.
// `slot 0` carries the taken target (or `#GP(0)` if non-canonical in `LONG_64`),
// and `slot 1` carries the fallthrough `next_rip`.
void EmitCondBranchExits(X86TransCtx& ctx, size_t br_fall, Addr target) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  if (ctx.spec.mode == X86ExecMode::LONG_64 && !IsCanonicalX86Addr(target)) {
    ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
    ctx.block_ended = false;
  } else {
    b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
  }
  b.PatchBranchTarget(br_fall, b.NextInstIndex());
  b.EmitExitDirect(/*exit_slot=*/1U, ctx.next_rip, next_insns);
  ctx.block_ended = true;
}

void TranslateJmp(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  if (insn.operand_form == X86OperandForm::REL_BRANCH) {
    const Addr target = ctx.next_rip + static_cast<uint64_t>(insn.disp);
    if (ctx.spec.mode == X86ExecMode::LONG_64 && !IsCanonicalX86Addr(target)) {
      ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
      return;
    }
    ctx.FlushLazyCc();
    b.EmitExitDirect(/*exit_slot=*/0U, target, next_insns);
    ctx.block_ended = true;
    return;
  }

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp target = ReadRm(ctx, insn, insn.op_size, ea, is_ss);
  ctx.EmitCanonicalCheck(target, X86Exception::GP);
  ctx.FlushLazyCc();
  b.EmitExitIndirect(target, next_insns);
  ctx.block_ended = true;
}

void TranslateJcc(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const Addr target = ctx.next_rip + static_cast<uint64_t>(insn.disp);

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
  EmitCondBranchExits(ctx, br_fall, target);
}

void TranslateJrcxz(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const Addr target = ctx.next_rip + static_cast<uint64_t>(insn.disp);
  const IrTemp count = ctx.ReadGpr(kRcx, insn.addr_size, /*has_rex=*/true);
  ctx.FlushLazyCc();
  const size_t br_fall = b.EmitBranchCond(CondCode::NE, count, b.EmitConst(0ULL), 0ULL);
  EmitCondBranchExits(ctx, br_fall, target);
}

void TranslateLoop(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const Addr target = ctx.next_rip + static_cast<uint64_t>(insn.disp);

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
  EmitCondBranchExits(ctx, br_fall, target);
}

void TranslateCall(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  Addr direct_target = 0ULL;
  IrTemp indirect_target = kInvalidTemp;
  if (insn.operand_form == X86OperandForm::REL_BRANCH) {
    direct_target = ctx.next_rip + static_cast<uint64_t>(insn.disp);
    if (ctx.spec.mode == X86ExecMode::LONG_64 && !IsCanonicalX86Addr(direct_target)) {
      ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
      return;
    }
  } else {
    IrTemp ea = kInvalidTemp;
    bool is_ss = false;
    indirect_target = ReadRm(ctx, insn, insn.op_size, ea, is_ss);
    ctx.EmitCanonicalCheck(indirect_target, X86Exception::GP);
  }

  // Push `next_rip` before committing `RSP` so stack faults remain precise.
  const IrTemp old_rsp = ctx.ReadGpr(kRsp, 8U);
  const IrTemp new_rsp = b.EmitAlu(IrOp::SUB, old_rsp, b.EmitConst(8ULL));
  const IrTemp ret_rip = ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc));
  ctx.EmitStoreMem(new_rsp, ret_rip, 8U, /*is_ss_seg=*/true);
  ctx.WriteGpr(kRsp, new_rsp, 8U);

  ctx.FlushLazyCc();
  if (insn.operand_form == X86OperandForm::REL_BRANCH) {
    b.EmitExitDirect(/*exit_slot=*/0U, direct_target, next_insns);
  } else {
    b.EmitExitIndirect(indirect_target, next_insns);
  }
  ctx.block_ended = true;
}

void TranslateRet(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  const IrTemp old_rsp = ctx.ReadGpr(kRsp, 8U);
  const IrTemp target = ctx.EmitLoadMem(old_rsp, 8U, /*sign_extend=*/false, /*is_ss_seg=*/true);
  // Validate canonical target BEFORE committing `RSP` so `#GP(0)` leaves `RSP` intact.
  ctx.EmitCanonicalCheck(target, X86Exception::GP);

  const uint64_t pop_bytes = 8ULL + (insn.has_imm ? (insn.imm & 0xFFFFULL) : 0ULL);
  ctx.WriteGpr(kRsp, b.EmitAlu(IrOp::ADD, old_rsp, b.EmitConst(pop_bytes)), 8U);

  ctx.FlushLazyCc();
  b.EmitExitIndirect(target, next_insns);
  ctx.block_ended = true;
}

void TranslateLeave(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint8_t sz = insn.op_size;
  const IrTemp frame_ptr = ctx.ReadGpr(kRbp, 8U);
  // Load saved frame pointer before committing `RSP`/`RBP` for precise traps.
  const IrTemp saved_bp = ctx.EmitLoadMem(frame_ptr, sz, /*sign_extend=*/false, /*is_ss_seg=*/true);
  ctx.WriteGpr(kRsp, b.EmitAlu(IrOp::ADD, frame_ptr, b.EmitConst(sz)), 8U);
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
  const uint8_t sz = insn.op_size;
  const IrTemp rflags = ctx.EmitMaterializeRflags();
  const IrTemp image = b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~(kX86RflagsRf | kX86RflagsVm)));
  const IrTemp old_rsp = ctx.ReadGpr(kRsp, 8U);
  const IrTemp new_rsp = b.EmitAlu(IrOp::SUB, old_rsp, b.EmitConst(sz));
  ctx.EmitStoreMem(new_rsp, image, sz, /*is_ss_seg=*/true);
  ctx.WriteGpr(kRsp, new_rsp, 8U);
}

void TranslatePopf(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint8_t sz = insn.op_size;
  const IrTemp old_rsp = ctx.ReadGpr(kRsp, 8U);
  const IrTemp popped = ctx.EmitLoadMem(old_rsp, sz, /*sign_extend=*/false, /*is_ss_seg=*/true);
  ctx.WriteGpr(kRsp, b.EmitAlu(IrOp::ADD, old_rsp, b.EmitConst(sz)), 8U);

  if (ctx.spec.cpl == 0U) {
    const IrTemp cur = ctx.EmitMaterializeRflags();
    const uint64_t writable = (sz == 2U) ? (kPopfValidMask & 0xFFFFULL) : kPopfValidMask;
    const IrTemp kept = b.EmitAlu(IrOp::AND, cur, b.EmitConst(~writable));
    const IrTemp taken = b.EmitAlu(IrOp::AND, popped, b.EmitConst(writable));
    IrTemp next = b.EmitAlu(IrOp::OR, kept, taken);
    if (sz != 2U) {
      next = b.EmitAlu(IrOp::AND, next, b.EmitConst(~(kX86RflagsRf | kX86RflagsVm)));
    }
    next = b.EmitAlu(IrOp::OR, next, b.EmitConst(kX86RflagsReserved1));
    b.EmitWriteCpuU64(x86_slot::kRflags, next);
    return;
  }

  // Non-zero CPL delegates to `HelperX86Popf` for exact `CPL`/`IOPL` gating.
  ctx.FlushLazyCc();
  const IrTemp args[2] = {popped, b.EmitConst(sz)};
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.popf), args, 2U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();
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
  const uint64_t packed =
      PackX86RepStringArg(str_op, insn.op_size, rep, insn.addr_size, ctx.insns_so_far);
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
      if (!reject_lock()) {
        const IrTemp rflags = ctx.EmitMaterializeRflags();
        b.EmitWriteCpuU64(x86_slot::kRflags,
                          b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~kX86RflagsCf)));
      }
      return true;

    case X86OpKind::STC:
      if (!reject_lock()) {
        const IrTemp rflags = ctx.EmitMaterializeRflags();
        b.EmitWriteCpuU64(x86_slot::kRflags,
                          b.EmitAlu(IrOp::OR, rflags, b.EmitConst(kX86RflagsCf)));
      }
      return true;

    case X86OpKind::CMC:
      if (!reject_lock()) {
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
        const IrTemp ah = ctx.ReadGpr(4U, 1U, /*has_rex=*/false);
        const IrTemp rflags = ctx.EmitMaterializeRflags();
        const IrTemp kept = b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~kSahfMask));
        const IrTemp loaded = b.EmitAlu(IrOp::AND, ah, b.EmitConst(kSahfMask));
        b.EmitWriteCpuU64(x86_slot::kRflags, b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, kept, loaded),
                                                       b.EmitConst(kX86RflagsReserved1)));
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
