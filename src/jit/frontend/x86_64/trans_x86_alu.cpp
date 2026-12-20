// =============================================================================
// jit/frontend/x86_64/trans_x86_alu.cpp — x86_64 Integer ALU, Shifts & Atomics
// =============================================================================
//
// Lowers Long Mode data-movement, integer ALU, shift/rotate, mul/div, bit-op,
// stack (`PUSH`/`POP`), and `LOCK` atomic instructions onto Prism's existing
// flat SSA IR without introducing any new `IrOp`.
//
// Key invariants:
//   - Partial-register writes go exclusively through `X86TransCtx::WriteGpr`
//     (32-bit zero-extension, 8/16-bit upper-bit preservation, `AH..BH` bit
//     `[15:8]` handling when `!has_rex`).
//   - `INC`/`DEC` forward prior `CF` via `live_cc_src2` for `X86CcOp::INC*/DEC*`.
//   - Zero-count shifts, rotates, and `SHLD`/`SHRD` leave ALL flags untouched
//     using branchless `CZERO_EQZ`/`CZERO_NEZ` selects (no merge-label SSA risk).
//   - Every `CALL_HELPER` that reads or mutates `CpuState::arch_u64` slots uses
//     `CallHelperEffect::CLOBBER_ALL`, preceded by `FlushLazyCc()` and followed
//     by `InvalidateLazyCc()` whenever the helper updates flags.
// =============================================================================

#include "jit/frontend/x86_64/x86_translator_internal.hpp"

#include <cstdint>

namespace prism {
namespace {

constexpr uint64_t WidthMaskU64(uint8_t size) noexcept {
  switch (size) {
    case 1U:
      return 0xFFULL;
    case 2U:
      return 0xFFFFULL;
    case 4U:
      return 0xFFFF'FFFFULL;
    default:
      return ~uint64_t{0};
  }
}

constexpr uint64_t SizeLog2(uint8_t size) noexcept {
  switch (size) {
    case 1U:
      return 0ULL;
    case 2U:
      return 1ULL;
    case 4U:
      return 2ULL;
    default:
      return 3ULL;
  }
}

// Reads the `r/m` operand (register or memory). If `insn.is_mem`, caches the
// computed effective address and `SS`-segment flag into `ea_out`/`is_ss_out`.
IrTemp ReadRm(X86TransCtx& ctx, const X86DecodedInsn& insn, uint8_t size, bool sign_extend,
              IrTemp& ea_out, bool& is_ss_out) {
  if (insn.is_mem) {
    ea_out = ctx.ComputeEa(insn, ctx.next_rip, is_ss_out);
    return ctx.EmitLoadMem(ea_out, size, sign_extend, is_ss_out);
  }
  ea_out = kInvalidTemp;
  is_ss_out = false;
  const IrTemp v = ctx.ReadGpr(insn.rm, size, insn.prefixes.has_rex);
  return sign_extend ? ctx.SextFromWidth(v, size) : v;
}

// Writes `val` back to `r/m` reusing `ea` computed by `ReadRm` for memory ops.
void WriteRm(X86TransCtx& ctx, const X86DecodedInsn& insn, uint8_t size, IrTemp val, IrTemp ea,
             bool is_ss) {
  if (insn.is_mem) {
    ctx.EmitStoreMem(ea, val, size, is_ss);
  } else {
    ctx.WriteGpr(insn.rm, val, size, insn.prefixes.has_rex);
  }
}

// Emits a `HelperX86AtomicRmw` call with `CLOBBER_ALL`, returning `old_val`.
IrTemp EmitAtomicRmw(X86TransCtx& ctx, IrTemp ea, uint8_t size, X86AtomicOp atomic_op,
                     bool is_ss_seg, IrTemp operand) {
  ctx.FlushLazyCc();
  const IrTemp args[4] = {
      ea,
      ctx.builder.EmitConst(PackX86AtomicArg(size, atomic_op, is_ss_seg, ctx.insns_so_far)),
      operand,
      ctx.EmitPcAddr(0),
  };
  const IrTemp old_val =
      ctx.builder.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.atomic_rmw), args, 4U,
                                 /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();
  return old_val;
}

// Updates a subset of `RFLAGS` bits while preserving all other architectural
// and system flags. Uses `ctx.live_flags_after` to elide dead flag updates
// entirely and to skip `helpers.compute_rflags` when no arithmetic flag outside
// `arith_def_mask` is live.
void UpdateRflagsBits(X86TransCtx& ctx, uint64_t clear_mask, IrTemp set_bits,
                      uint8_t arith_def_mask) {
  if ((ctx.live_flags_after & arith_def_mask) == 0U) {
    return;
  }

  IrBuilder& b = ctx.builder;
  const uint8_t preserved_mask = static_cast<uint8_t>(X86FlagMask::kAllArith & ~arith_def_mask);
  if ((ctx.live_flags_after & preserved_mask) == 0U) {
    constexpr uint64_t kSysMask = kX86RflagsValidMask & ~kX86RflagsArithMask;
    const IrTemp cur_rflags = b.EmitReadCpuU64(x86_slot::kRflags);
    const IrTemp sys_bits = b.EmitAlu(IrOp::AND, cur_rflags, b.EmitConst(kSysMask));
    const IrTemp updated = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, sys_bits, set_bits),
                                     b.EmitConst(kX86RflagsReserved1));
    b.EmitWriteCpuU64(x86_slot::kRflags, updated);
    b.EmitWriteCpuU64(x86_slot::kCcOp, b.EmitConst(0ULL));
    ctx.InvalidateLazyCc();
    return;
  }

  const IrTemp rflags = ctx.EmitMaterializeRflags();
  const IrTemp cleared = b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~clear_mask));
  const IrTemp updated = b.EmitAlu(IrOp::OR, cleared, set_bits);
  b.EmitWriteCpuU64(x86_slot::kRflags, updated);
}

// Sets `CF` and `OF` identically to `overflow_bit` (`0` or `1`).
void UpdateMulCfOf(X86TransCtx& ctx, IrTemp overflow_bit) {
  constexpr uint8_t kMulFlagMask = static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kOf);
  if ((ctx.live_flags_after & kMulFlagMask) == 0U) {
    return;
  }
  const IrTemp cf = ctx.builder.EmitAlu(IrOp::AND, overflow_bit, ctx.builder.EmitConst(1ULL));
  const IrTemp of = ctx.builder.EmitAlu(IrOp::SHL, cf, ctx.builder.EmitConst(11ULL));
  UpdateRflagsBits(ctx, kX86RflagsCf | kX86RflagsOf, ctx.builder.EmitAlu(IrOp::OR, cf, of),
                   kMulFlagMask);
}

// Computes even-parity `PF` bit (`kX86RflagsPf` or `0`) for `val & 0xFF`.
IrTemp ComputeParityBit(IrBuilder& b, IrTemp val) {
  const IrTemp lo8 = b.EmitAlu(IrOp::AND, val, b.EmitConst(0xFFULL));
  const IrTemp pop = b.EmitAlu(IrOp::CPOP_W, lo8);
  const IrTemp odd = b.EmitAlu(IrOp::AND, pop, b.EmitConst(1ULL));
  const IrTemp even = b.EmitAlu(IrOp::XOR, odd, b.EmitConst(1ULL));
  return b.EmitAlu(IrOp::SHL, even, b.EmitConst(2ULL));
}

struct SmallAdcSbbResult {
  IrTemp res = kInvalidTemp;
  IrTemp rflags = kInvalidTemp;
};

// Computes result and full materialized `CF|PF|AF|ZF|SF|OF` flags for 8/16-bit
// `ADC`/`SBB` (since `X86CcOp` carries lazy tags for 32/64-bit `ADC`/`SBB` only).
// Returns the post-instruction `RFLAGS` temp without writing `x86_slot::kRflags`
// so callers commit flags strictly after any potentially faulting `GUEST_STORE`.
SmallAdcSbbResult EmitSmallAdcSbb(X86TransCtx& ctx, uint8_t size, bool is_sub, IrTemp lhs,
                                  IrTemp rhs) {
  IrBuilder& b = ctx.builder;
  const uint64_t bits = static_cast<uint64_t>(size) * 8ULL;
  const uint64_t mask = WidthMaskU64(size);
  const IrTemp mat_rflags = ctx.EmitMaterializeRflags();
  const IrTemp cin = b.EmitAlu(IrOp::AND, mat_rflags, b.EmitConst(1ULL));
  const IrTemp a = ctx.MaskToWidth(lhs, size);
  const IrTemp brhs = ctx.MaskToWidth(rhs, size);

  IrTemp raw_res = kInvalidTemp;
  IrTemp res = kInvalidTemp;
  IrTemp cf = kInvalidTemp;
  IrTemp of = kInvalidTemp;
  if (is_sub) {
    raw_res = b.EmitAlu(IrOp::SUB, b.EmitAlu(IrOp::SUB, a, brhs), cin);
    res = ctx.MaskToWidth(raw_res, size);
    const IrTemp rhs_plus_cin = b.EmitAlu(IrOp::ADD, brhs, cin);
    cf = b.EmitSetCond(CondCode::LT_U, a, rhs_plus_cin);
    const IrTemp of_raw =
        b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::XOR, a, brhs), b.EmitAlu(IrOp::XOR, a, res));
    of = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, of_raw, b.EmitConst(bits - 1ULL)),
                   b.EmitConst(1ULL));
  } else {
    raw_res = b.EmitAlu(IrOp::ADD, b.EmitAlu(IrOp::ADD, a, brhs), cin);
    res = ctx.MaskToWidth(raw_res, size);
    cf = b.EmitSetCond(CondCode::LT_U, b.EmitConst(mask), raw_res);
    const IrTemp not_xor = b.EmitAlu(IrOp::XOR, b.EmitAlu(IrOp::XOR, a, brhs), b.EmitConst(mask));
    const IrTemp of_raw = b.EmitAlu(IrOp::AND, not_xor, b.EmitAlu(IrOp::XOR, a, res));
    of = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, of_raw, b.EmitConst(bits - 1ULL)),
                   b.EmitConst(1ULL));
  }

  const IrTemp af_raw = b.EmitAlu(IrOp::XOR, b.EmitAlu(IrOp::XOR, a, brhs), res);
  const IrTemp af = b.EmitAlu(IrOp::AND, af_raw, b.EmitConst(kX86RflagsAf));
  const IrTemp zf =
      b.EmitAlu(IrOp::SHL, b.EmitSetCond(CondCode::EQ, res, b.EmitConst(0ULL)), b.EmitConst(6ULL));
  const IrTemp sf =
      b.EmitAlu(IrOp::SHL,
                b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 1ULL)),
                          b.EmitConst(1ULL)),
                b.EmitConst(7ULL));
  const IrTemp pf = ComputeParityBit(b, res);
  const IrTemp of_bit = b.EmitAlu(IrOp::SHL, of, b.EmitConst(11ULL));

  const IrTemp flags = b.EmitAlu(
      IrOp::OR, b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, cf, pf), b.EmitAlu(IrOp::OR, af, zf)),
      b.EmitAlu(IrOp::OR, sf, of_bit));
  const IrTemp sys_bits = b.EmitAlu(IrOp::AND, mat_rflags, b.EmitConst(~kX86RflagsArithMask));
  return SmallAdcSbbResult{res, b.EmitAlu(IrOp::OR, sys_bits, flags)};
}

// -----------------------------------------------------------------------------
// Data Movement & Extension Handlers
// -----------------------------------------------------------------------------

void TranslateMov(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }

  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  switch (insn.operand_form) {
    case X86OperandForm::RM_REG: {
      const IrTemp src = ctx.ReadGpr(insn.reg, sz, rex);
      if (insn.is_mem) {
        bool is_ss = false;
        const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        ctx.EmitStoreMem(ea, src, sz, is_ss);
      } else {
        ctx.WriteGpr(insn.rm, src, sz, rex);
      }
      break;
    }
    case X86OperandForm::REG_RM: {
      IrTemp ea = kInvalidTemp;
      bool is_ss = false;
      const IrTemp src = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
      ctx.WriteGpr(insn.reg, src, sz, rex);
      break;
    }
    case X86OperandForm::RM_IMM: {
      const IrTemp imm = ctx.builder.EmitConst(insn.imm);
      if (insn.is_mem) {
        bool is_ss = false;
        const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        ctx.EmitStoreMem(ea, imm, sz, is_ss);
      } else {
        ctx.WriteGpr(insn.rm, imm, sz, rex);
      }
      break;
    }
    case X86OperandForm::REG_IMM:
      ctx.WriteGpr(insn.reg, ctx.builder.EmitConst(insn.imm), sz, rex);
      break;
    case X86OperandForm::MOFFS_TO_ACC: {
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeMoffsEa(insn, is_ss);
      const IrTemp val = ctx.EmitLoadMem(ea, sz, /*sign_extend=*/false, is_ss);
      ctx.WriteGpr(static_cast<uint8_t>(X86Gpr::RAX), val, sz, rex);
      break;
    }
    case X86OperandForm::ACC_TO_MOFFS: {
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeMoffsEa(insn, is_ss);
      const IrTemp val = ctx.ReadGpr(static_cast<uint8_t>(X86Gpr::RAX), sz, rex);
      ctx.EmitStoreMem(ea, val, sz, is_ss);
      break;
    }
    default:
      ctx.EmitUd();
      break;
  }
}

void TranslateXchg(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  if (insn.operand_form == X86OperandForm::TWO_REGS) {
    if (insn.prefixes.lock) {
      ctx.EmitUd();
      return;
    }
    const IrTemp a = ctx.ReadGpr(insn.reg, sz, rex);
    const IrTemp b = ctx.ReadGpr(insn.rm, sz, rex);
    ctx.WriteGpr(insn.reg, b, sz, rex);
    ctx.WriteGpr(insn.rm, a, sz, rex);
    return;
  }

  if (!insn.is_mem) {
    if (insn.prefixes.lock) {
      ctx.EmitUd();
      return;
    }
    const IrTemp a = ctx.ReadGpr(insn.rm, sz, rex);
    const IrTemp b = ctx.ReadGpr(insn.reg, sz, rex);
    ctx.WriteGpr(insn.rm, b, sz, rex);
    ctx.WriteGpr(insn.reg, a, sz, rex);
    return;
  }

  // `XCHG mem, reg` is always implicitly atomic (Intel SDM Vol. 2B).
  bool is_ss = false;
  const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  const IrTemp src = ctx.ReadGpr(insn.reg, sz, rex);
  const IrTemp old_val = EmitAtomicRmw(ctx, ea, sz, X86AtomicOp::XCHG, is_ss, src);
  ctx.WriteGpr(insn.reg, old_val, sz, rex);
}

void TranslatePush(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;

  // Read source BEFORE decrementing `RSP` so `PUSH RSP` and `PUSH [RSP+disp]`
  // capture the pre-push value per Intel SDM Vol. 2B.
  IrTemp val = kInvalidTemp;
  if (insn.operand_form == X86OperandForm::REG_ONLY) {
    val = ctx.ReadGpr(insn.reg, sz, rex);
  } else if (insn.operand_form == X86OperandForm::IMM_ONLY) {
    val = ctx.builder.EmitConst(insn.imm);
  } else {
    IrTemp ea = kInvalidTemp;
    bool is_ss = false;
    val = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
  }

  const uint8_t stack_sz = ctx.StackWidth();
  const IrTemp old_sp = ctx.ReadGpr(static_cast<uint8_t>(X86Gpr::RSP), stack_sz);
  const IrTemp new_sp =
      ctx.MaskToWidth(ctx.builder.EmitAlu(IrOp::SUB, old_sp, ctx.builder.EmitConst(sz)), stack_sz);
  // Store before updating `SP/ESP/RSP` so a faulting push leaves it unchanged.
  ctx.EmitStoreMem(ctx.EmitStackLinear(new_sp), val, sz, /*is_ss_seg=*/true);
  ctx.WriteGpr(static_cast<uint8_t>(X86Gpr::RSP), new_sp, stack_sz);
}

void TranslatePop(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  const uint8_t stack_sz = ctx.StackWidth();
  const IrTemp old_sp = ctx.ReadGpr(static_cast<uint8_t>(X86Gpr::RSP), stack_sz);
  const IrTemp val =
      ctx.EmitLoadMem(ctx.EmitStackLinear(old_sp), sz, /*sign_extend=*/false, /*is_ss_seg=*/true);
  const IrTemp new_sp =
      ctx.MaskToWidth(ctx.builder.EmitAlu(IrOp::ADD, old_sp, ctx.builder.EmitConst(sz)), stack_sz);

  if (insn.operand_form == X86OperandForm::REG_ONLY) {
    ctx.WriteGpr(static_cast<uint8_t>(X86Gpr::RSP), new_sp, stack_sz);
    ctx.WriteGpr(insn.reg, val, sz, rex);
  } else if (insn.is_mem) {
    // Evaluate `POP [RSP+disp]` using the post-increment `SP/ESP/RSP`, yet commit
    // it strictly after the store so a destination fault stays trap-precise.
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss, /*apply_seg_base=*/true, new_sp);
    ctx.EmitStoreMem(ea, val, sz, is_ss);
    ctx.WriteGpr(static_cast<uint8_t>(X86Gpr::RSP), new_sp, stack_sz);
  } else {
    ctx.WriteGpr(static_cast<uint8_t>(X86Gpr::RSP), new_sp, stack_sz);
    ctx.WriteGpr(insn.rm, val, sz, rex);
  }
}

// -----------------------------------------------------------------------------
// Integer ALU & LOCK ALU Handler
// -----------------------------------------------------------------------------

bool TryToAtomicOp(X86OpKind op, X86AtomicOp& out) noexcept {
  switch (op) {
    case X86OpKind::ADD:
      out = X86AtomicOp::ADD;
      return true;
    case X86OpKind::OR:
      out = X86AtomicOp::OR;
      return true;
    case X86OpKind::ADC:
      out = X86AtomicOp::ADC;
      return true;
    case X86OpKind::SBB:
      out = X86AtomicOp::SBB;
      return true;
    case X86OpKind::AND:
      out = X86AtomicOp::AND;
      return true;
    case X86OpKind::SUB:
      out = X86AtomicOp::SUB;
      return true;
    case X86OpKind::XOR:
      out = X86AtomicOp::XOR;
      return true;
    case X86OpKind::INC:
      out = X86AtomicOp::INC;
      return true;
    case X86OpKind::DEC:
      out = X86AtomicOp::DEC;
      return true;
    case X86OpKind::NEG:
      out = X86AtomicOp::NEG;
      return true;
    case X86OpKind::NOT:
      out = X86AtomicOp::NOT;
      return true;
    default:
      return false;
  }
}

void TranslateAlu(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  IrBuilder& b = ctx.builder;

  if (insn.prefixes.lock) {
    X86AtomicOp atomic_op{};
    if (!insn.dst_is_mem || !TryToAtomicOp(insn.op, atomic_op)) {
      ctx.EmitUd();
      return;
    }
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    IrTemp operand = b.EmitConst(0ULL);
    if (insn.operand_form == X86OperandForm::RM_REG) {
      operand = ctx.ReadGpr(insn.reg, sz, rex);
    } else if (insn.operand_form == X86OperandForm::RM_IMM) {
      operand = b.EmitConst(insn.imm);
    }
    (void)EmitAtomicRmw(ctx, ea, sz, atomic_op, is_ss, operand);
    return;
  }

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  IrTemp lhs = kInvalidTemp;
  IrTemp rhs = kInvalidTemp;
  bool write_to_reg = false;

  switch (insn.operand_form) {
    case X86OperandForm::RM_REG:
      lhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
      rhs = ctx.ReadGpr(insn.reg, sz, rex);
      break;
    case X86OperandForm::REG_RM:
      lhs = ctx.ReadGpr(insn.reg, sz, rex);
      rhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
      write_to_reg = true;
      break;
    case X86OperandForm::RM_IMM:
      lhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
      rhs = b.EmitConst(insn.imm);
      break;
    case X86OperandForm::REG_IMM:
      lhs = ctx.ReadGpr(insn.reg, sz, rex);
      rhs = b.EmitConst(insn.imm);
      write_to_reg = true;
      break;
    case X86OperandForm::RM_ONLY:
      lhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
      break;
    case X86OperandForm::REG_ONLY:
      lhs = ctx.ReadGpr(insn.reg, sz, rex);
      write_to_reg = true;
      break;
    default:
      ctx.EmitUd();
      return;
  }

  auto write_dst = [&](IrTemp val) {
    if (write_to_reg) {
      ctx.WriteGpr(insn.reg, val, sz, rex);
    } else {
      WriteRm(ctx, insn, sz, val, ea, is_ss);
    }
  };

  switch (insn.op) {
    case X86OpKind::ADD: {
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::ADD, lhs, rhs), sz);
      write_dst(res);
      if (ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::ADD8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::SUB: {
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, lhs, rhs), sz);
      write_dst(res);
      if (ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::SUB8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::CMP: {
      if (ctx.live_flags_after != 0U) {
        const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, lhs, rhs), sz);
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::SUB8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::AND: {
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::AND, lhs, rhs), sz);
      write_dst(res);
      if (ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::LOGIC8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::OR: {
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::OR, lhs, rhs), sz);
      write_dst(res);
      if (ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::LOGIC8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::XOR: {
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::XOR, lhs, rhs), sz);
      write_dst(res);
      if (ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::LOGIC8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::TEST: {
      if (ctx.live_flags_after != 0U) {
        const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::AND, lhs, rhs), sz);
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::LOGIC8, sz), res, lhs, rhs);
      }
      break;
    }
    case X86OpKind::NOT: {
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::XOR, lhs, b.EmitConst(~uint64_t{0})), sz);
      write_dst(res);
      break;
    }
    case X86OpKind::NEG: {
      const IrTemp zero = b.EmitConst(0ULL);
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, zero, lhs), sz);
      write_dst(res);
      if (ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::SUB8, sz), res, zero, lhs);
      }
      break;
    }
    case X86OpKind::INC: {
      constexpr uint8_t kIncDefMask =
          static_cast<uint8_t>(X86FlagMask::kAllArith & ~X86FlagMask::kCf);
      const bool need_def = (ctx.live_flags_after & kIncDefMask) != 0U;
      const bool need_cf = (ctx.live_flags_after & X86FlagMask::kCf) != 0U;
      const IrTemp cf = (need_def && need_cf) ? ctx.EmitReadCf() : b.EmitConst(0ULL);
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::ADD, lhs, b.EmitConst(1ULL)), sz);
      write_dst(res);
      if (need_def) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::INC8, sz), res, lhs, cf);
      }
      break;
    }
    case X86OpKind::DEC: {
      constexpr uint8_t kDecDefMask =
          static_cast<uint8_t>(X86FlagMask::kAllArith & ~X86FlagMask::kCf);
      const bool need_def = (ctx.live_flags_after & kDecDefMask) != 0U;
      const bool need_cf = (ctx.live_flags_after & X86FlagMask::kCf) != 0U;
      const IrTemp cf = (need_def && need_cf) ? ctx.EmitReadCf() : b.EmitConst(0ULL);
      const IrTemp res = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, lhs, b.EmitConst(1ULL)), sz);
      write_dst(res);
      if (need_def) {
        ctx.SetLazyCc(SelectX86CcOp(X86CcOp::DEC8, sz), res, lhs, cf);
      }
      break;
    }
    case X86OpKind::ADC:
    case X86OpKind::SBB: {
      const bool is_sub = (insn.op == X86OpKind::SBB);
      if (sz == 4U || sz == 8U || ctx.live_flags_after == 0U) {
        const IrTemp cf = ctx.EmitReadCf();
        const IrOp alu_op = is_sub ? IrOp::SUB : IrOp::ADD;
        const IrTemp res = ctx.MaskToWidth(b.EmitAlu(alu_op, b.EmitAlu(alu_op, lhs, rhs), cf), sz);
        write_dst(res);
        if (ctx.live_flags_after != 0U) {
          const X86CcOp cc_op = is_sub ? ((sz == 4U) ? X86CcOp::SBB32 : X86CcOp::SBB64)
                                       : ((sz == 4U) ? X86CcOp::ADC32 : X86CcOp::ADC64);
          ctx.SetLazyCc(cc_op, res, lhs, cf);
        }
      } else {
        const SmallAdcSbbResult out = EmitSmallAdcSbb(ctx, sz, is_sub, lhs, rhs);
        write_dst(out.res);
        b.EmitWriteCpuU64(x86_slot::kRflags, out.rflags);
        ctx.InvalidateLazyCc();
      }
      break;
    }
    default:
      ctx.EmitUd();
      break;
  }
}

// -----------------------------------------------------------------------------
// Shifts, Rotates & Double-Precision Shifts
// -----------------------------------------------------------------------------

void TranslateShiftOrRotate(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }

  const uint8_t sz = insn.op_size;
  const uint64_t bits = static_cast<uint64_t>(sz) * 8ULL;
  const uint64_t mask = WidthMaskU64(sz);
  const uint64_t count_mask = (sz == 8U) ? 63ULL : 31ULL;
  IrBuilder& b = ctx.builder;

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp lhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);

  const bool is_imm_count = (insn.operand_form == X86OperandForm::RM_IMM);
  const uint64_t imm_cnt = insn.imm & count_mask;
  const IrTemp raw_cnt = is_imm_count ? b.EmitConst(insn.imm)
                                      : ctx.ReadGpr(static_cast<uint8_t>(X86Gpr::RCX), 1U, false);
  const IrTemp cnt = b.EmitAlu(IrOp::AND, raw_cnt, b.EmitConst(count_mask));

  if (insn.op == X86OpKind::SHL || insn.op == X86OpKind::SHR || insn.op == X86OpKind::SAR) {
    IrTemp res = kInvalidTemp;
    X86CcOp base8 = X86CcOp::SHL8;
    if (insn.op == X86OpKind::SHL) {
      res = ctx.MaskToWidth(b.EmitAlu(IrOp::SHL, lhs, cnt), sz);
      base8 = X86CcOp::SHL8;
    } else if (insn.op == X86OpKind::SHR) {
      res = ctx.MaskToWidth(b.EmitAlu(IrOp::SHR_U, lhs, cnt), sz);
      base8 = X86CcOp::SHR8;
    } else {
      const IrTemp sext_lhs = ctx.SextFromWidth(lhs, sz);
      res = ctx.MaskToWidth(b.EmitAlu(IrOp::SHR_S, sext_lhs, cnt), sz);
      base8 = X86CcOp::SAR8;
    }

    WriteRm(ctx, insn, sz, res, ea, is_ss);

    if (is_imm_count) {
      if (imm_cnt != 0ULL && ctx.live_flags_after != 0U) {
        ctx.SetLazyCc(SelectX86CcOp(base8, sz), res, lhs, b.EmitConst(imm_cnt));
      }
      return;
    }

    if (ctx.live_flags_after == 0U) {
      return;
    }

    // Variable `CL` shift: preserve ALL flags untouched when masked count == 0
    // via branchless `CZERO_EQZ`/`CZERO_NEZ` selects (no merge-label SSA risk).
    ctx.FlushLazyCc();
    const IrTemp old_op = b.EmitReadCpuU64(x86_slot::kCcOp);
    const IrTemp old_dst = b.EmitReadCpuU64(x86_slot::kCcDst);
    const IrTemp old_src = b.EmitReadCpuU64(x86_slot::kCcSrc);
    const IrTemp old_src2 = b.EmitReadCpuU64(x86_slot::kCcSrc2);
    const IrTemp new_op = b.EmitConst(static_cast<uint64_t>(SelectX86CcOp(base8, sz)));
    b.EmitWriteCpuU64(x86_slot::kCcOp, ctx.SelectNonZero(cnt, new_op, old_op));
    b.EmitWriteCpuU64(x86_slot::kCcDst, ctx.SelectNonZero(cnt, res, old_dst));
    b.EmitWriteCpuU64(x86_slot::kCcSrc, ctx.SelectNonZero(cnt, lhs, old_src));
    b.EmitWriteCpuU64(x86_slot::kCcSrc2, ctx.SelectNonZero(cnt, cnt, old_src2));
    ctx.InvalidateLazyCc();
    return;
  }

  if (insn.op == X86OpKind::ROL || insn.op == X86OpKind::ROR) {
    const bool is_left = (insn.op == X86OpKind::ROL);
    const IrTemp rot = b.EmitAlu(IrOp::AND, cnt, b.EmitConst(bits - 1ULL));
    IrTemp res = kInvalidTemp;
    if (sz == 8U) {
      res = b.EmitAlu(is_left ? IrOp::ROL : IrOp::ROR, lhs, rot);
    } else if (sz == 4U) {
      res = b.EmitAlu(IrOp::ZEXT32, b.EmitAlu(is_left ? IrOp::ROL_W : IrOp::ROR_W, lhs, rot));
    } else {
      const IrTemp inv_rot = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SUB, b.EmitConst(bits), rot),
                                       b.EmitConst(bits - 1ULL));
      const IrTemp p1 = is_left ? b.EmitAlu(IrOp::SHL, lhs, rot) : b.EmitAlu(IrOp::SHR_U, lhs, rot);
      const IrTemp p2 =
          is_left ? b.EmitAlu(IrOp::SHR_U, lhs, inv_rot) : b.EmitAlu(IrOp::SHL, lhs, inv_rot);
      res = ctx.MaskToWidth(b.EmitAlu(IrOp::OR, p1, p2), sz);
    }
    WriteRm(ctx, insn, sz, res, ea, is_ss);

    const uint8_t rot_def = (!is_imm_count || imm_cnt == 1ULL)
                                ? static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kOf)
                                : X86FlagMask::kCf;
    if ((is_imm_count && imm_cnt == 0ULL) || (ctx.live_flags_after & rot_def) == 0U) {
      return;
    }

    const IrTemp mat_rflags = ctx.EmitMaterializeRflags();
    const IrTemp new_cf =
        is_left ? b.EmitAlu(IrOp::AND, res, b.EmitConst(1ULL))
                : b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 1ULL)),
                            b.EmitConst(1ULL));
    const IrTemp msb = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 1ULL)),
                                 b.EmitConst(1ULL));
    const IrTemp new_of =
        is_left
            ? b.EmitAlu(IrOp::XOR, msb, new_cf)
            : b.EmitAlu(IrOp::XOR, msb,
                        b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 2ULL)),
                                  b.EmitConst(1ULL)));
    const IrTemp is_cnt1 = b.EmitSetCond(CondCode::EQ, cnt, b.EmitConst(1ULL));
    const IrTemp cf_mask = b.EmitAlu(IrOp::CZERO_EQZ, b.EmitConst(kX86RflagsCf), cnt);
    const IrTemp of_mask = b.EmitAlu(IrOp::CZERO_EQZ, b.EmitConst(kX86RflagsOf), is_cnt1);
    const IrTemp cf_bit = b.EmitAlu(IrOp::CZERO_EQZ, new_cf, cnt);
    const IrTemp of_bit =
        b.EmitAlu(IrOp::CZERO_EQZ, b.EmitAlu(IrOp::SHL, new_of, b.EmitConst(11ULL)), is_cnt1);
    const IrTemp keep_mask =
        b.EmitAlu(IrOp::XOR, b.EmitAlu(IrOp::OR, cf_mask, of_mask), b.EmitConst(~uint64_t{0}));
    const IrTemp updated = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::AND, mat_rflags, keep_mask),
                                     b.EmitAlu(IrOp::OR, cf_bit, of_bit));
    b.EmitWriteCpuU64(x86_slot::kRflags, updated);
    return;
  }

  // `RCL` / `RCR`: rotate `(bits + 1)`-bit value `(CF : lhs)`.
  const bool is_left = (insn.op == X86OpKind::RCL);
  const uint8_t rot_def = (!is_imm_count || imm_cnt == 1ULL)
                              ? static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kOf)
                              : X86FlagMask::kCf;
  const bool need_flags =
      !(is_imm_count && imm_cnt == 0ULL) && ((ctx.live_flags_after & rot_def) != 0U);
  const IrTemp mat_rflags = need_flags ? ctx.EmitMaterializeRflags() : kInvalidTemp;
  const IrTemp cf_in =
      need_flags ? b.EmitAlu(IrOp::AND, mat_rflags, b.EmitConst(1ULL)) : ctx.EmitReadCf();
  const IrTemp eff_cnt = (sz == 8U) ? cnt : b.EmitAlu(IrOp::REM_U, cnt, b.EmitConst(bits + 1ULL));

  IrTemp res_nz = kInvalidTemp;
  IrTemp cf_nz = kInvalidTemp;
  if (sz == 8U) {
    // `eff_cnt` is in `0..63`; splitting the `65 - eff_cnt` shift into two steps
    // avoids IR shift-by-64 masking when `eff_cnt == 1`.
    const IrTemp inv = b.EmitAlu(IrOp::SUB, b.EmitConst(64ULL), eff_cnt);
    if (is_left) {
      const IrTemp lo = b.EmitAlu(IrOp::SHL, lhs, eff_cnt);
      const IrTemp mid =
          b.EmitAlu(IrOp::SHL, cf_in, b.EmitAlu(IrOp::SUB, eff_cnt, b.EmitConst(1ULL)));
      const IrTemp hi = b.EmitAlu(IrOp::SHR_U, b.EmitAlu(IrOp::SHR_U, lhs, b.EmitConst(1ULL)), inv);
      res_nz = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, lo, mid), hi);
      cf_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, lhs, inv), b.EmitConst(1ULL));
    } else {
      const IrTemp lo = b.EmitAlu(IrOp::SHR_U, lhs, eff_cnt);
      const IrTemp mid = b.EmitAlu(IrOp::SHL, cf_in, inv);
      const IrTemp hi = b.EmitAlu(IrOp::SHL, b.EmitAlu(IrOp::SHL, lhs, b.EmitConst(1ULL)), inv);
      res_nz = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, lo, mid), hi);
      cf_nz = b.EmitAlu(
          IrOp::AND, b.EmitAlu(IrOp::SHR_U, lhs, b.EmitAlu(IrOp::SUB, eff_cnt, b.EmitConst(1ULL))),
          b.EmitConst(1ULL));
    }
  } else {
    const IrTemp inv_p1 = b.EmitAlu(IrOp::SUB, b.EmitConst(bits + 1ULL), eff_cnt);
    const IrTemp inv = b.EmitAlu(IrOp::SUB, b.EmitConst(bits), eff_cnt);
    const IrTemp cnt_m1 = b.EmitAlu(IrOp::SUB, eff_cnt, b.EmitConst(1ULL));
    if (is_left) {
      const IrTemp lo = b.EmitAlu(IrOp::SHL, lhs, eff_cnt);
      const IrTemp mid = b.EmitAlu(IrOp::SHL, cf_in, cnt_m1);
      const IrTemp hi = b.EmitAlu(IrOp::SHR_U, lhs, inv_p1);
      res_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, lo, mid), hi),
                         b.EmitConst(mask));
      cf_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, lhs, inv), b.EmitConst(1ULL));
    } else {
      const IrTemp lo = b.EmitAlu(IrOp::SHR_U, lhs, eff_cnt);
      const IrTemp mid = b.EmitAlu(IrOp::SHL, cf_in, inv);
      const IrTemp hi = b.EmitAlu(IrOp::SHL, lhs, inv_p1);
      res_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, lo, mid), hi),
                         b.EmitConst(mask));
      cf_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, lhs, cnt_m1), b.EmitConst(1ULL));
    }
  }

  const IrTemp res = ctx.SelectNonZero(eff_cnt, res_nz, lhs);
  const IrTemp cf_out = ctx.SelectNonZero(eff_cnt, cf_nz, cf_in);
  WriteRm(ctx, insn, sz, res, ea, is_ss);

  if (!need_flags) {
    return;
  }

  const IrTemp res_msb = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 1ULL)),
                                   b.EmitConst(1ULL));
  const IrTemp lhs_msb = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, lhs, b.EmitConst(bits - 1ULL)),
                                   b.EmitConst(1ULL));
  const IrTemp new_of =
      is_left ? b.EmitAlu(IrOp::XOR, res_msb, cf_out) : b.EmitAlu(IrOp::XOR, lhs_msb, cf_in);
  const IrTemp is_cnt1 = b.EmitSetCond(CondCode::EQ, cnt, b.EmitConst(1ULL));
  const IrTemp cf_mask = b.EmitAlu(IrOp::CZERO_EQZ, b.EmitConst(kX86RflagsCf), cnt);
  const IrTemp of_mask = b.EmitAlu(IrOp::CZERO_EQZ, b.EmitConst(kX86RflagsOf), is_cnt1);
  const IrTemp cf_bit = b.EmitAlu(IrOp::CZERO_EQZ, cf_out, cnt);
  const IrTemp of_bit =
      b.EmitAlu(IrOp::CZERO_EQZ, b.EmitAlu(IrOp::SHL, new_of, b.EmitConst(11ULL)), is_cnt1);
  const IrTemp keep_mask =
      b.EmitAlu(IrOp::XOR, b.EmitAlu(IrOp::OR, cf_mask, of_mask), b.EmitConst(~uint64_t{0}));
  b.EmitWriteCpuU64(x86_slot::kRflags,
                    b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::AND, mat_rflags, keep_mask),
                              b.EmitAlu(IrOp::OR, cf_bit, of_bit)));
}

void TranslateDoubleShift(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }

  const bool is_left = (insn.op == X86OpKind::SHLD);
  const uint8_t sz = insn.op_size;
  const uint64_t bits = static_cast<uint64_t>(sz) * 8ULL;
  const uint64_t count_mask = (sz == 8U) ? 63ULL : 31ULL;
  IrBuilder& b = ctx.builder;

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp dst = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
  const IrTemp src = ctx.ReadGpr(insn.reg, sz, insn.prefixes.has_rex);
  const bool is_imm_count = (insn.operand_form == X86OperandForm::RM_REG_IMM);
  const uint64_t imm_cnt = insn.imm & count_mask;
  const IrTemp raw_cnt = is_imm_count ? b.EmitConst(insn.imm)
                                      : ctx.ReadGpr(static_cast<uint8_t>(X86Gpr::RCX), 1U, false);
  const IrTemp cnt = b.EmitAlu(IrOp::AND, raw_cnt, b.EmitConst(count_mask));

  IrTemp res_nz = kInvalidTemp;
  IrTemp cf_nz = kInvalidTemp;
  if (sz == 2U) {
    // 16-bit concatenation fits cleanly in 64 bits for all masked counts `0..31`.
    if (is_left) {
      const IrTemp cat = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::SHL, dst, b.EmitConst(16ULL)), src);
      const IrTemp shifted = b.EmitAlu(IrOp::SHL, cat, cnt);
      res_nz = ctx.MaskToWidth(b.EmitAlu(IrOp::SHR_U, shifted, b.EmitConst(16ULL)), 2U);
      cf_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, shifted, b.EmitConst(32ULL)),
                        b.EmitConst(1ULL));
    } else {
      const IrTemp cat = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::SHL, src, b.EmitConst(16ULL)), dst);
      res_nz = ctx.MaskToWidth(b.EmitAlu(IrOp::SHR_U, cat, cnt), 2U);
      cf_nz = b.EmitAlu(IrOp::AND,
                        b.EmitAlu(IrOp::SHR_U, cat, b.EmitAlu(IrOp::SUB, cnt, b.EmitConst(1ULL))),
                        b.EmitConst(1ULL));
    }
  } else {
    const IrTemp inv = b.EmitAlu(IrOp::SUB, b.EmitConst(bits), cnt);
    if (is_left) {
      const IrTemp lo = b.EmitAlu(IrOp::SHL, dst, cnt);
      const IrTemp hi = b.EmitAlu(IrOp::SHR_U, src, inv);
      res_nz = ctx.MaskToWidth(b.EmitAlu(IrOp::OR, lo, hi), sz);
      cf_nz = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, dst, inv), b.EmitConst(1ULL));
    } else {
      const IrTemp lo = b.EmitAlu(IrOp::SHR_U, dst, cnt);
      const IrTemp hi = b.EmitAlu(IrOp::SHL, src, inv);
      res_nz = ctx.MaskToWidth(b.EmitAlu(IrOp::OR, lo, hi), sz);
      cf_nz = b.EmitAlu(IrOp::AND,
                        b.EmitAlu(IrOp::SHR_U, dst, b.EmitAlu(IrOp::SUB, cnt, b.EmitConst(1ULL))),
                        b.EmitConst(1ULL));
    }
  }

  const IrTemp res = ctx.SelectNonZero(cnt, res_nz, dst);
  WriteRm(ctx, insn, sz, res, ea, is_ss);

  if ((is_imm_count && imm_cnt == 0ULL) || ctx.live_flags_after == 0U) {
    return;
  }

  const IrTemp mat_rflags = ctx.EmitMaterializeRflags();
  const IrTemp res_msb = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 1ULL)),
                                   b.EmitConst(1ULL));
  const IrTemp dst_msb = b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, dst, b.EmitConst(bits - 1ULL)),
                                   b.EmitConst(1ULL));
  const IrTemp prev_msb = b.EmitAlu(
      IrOp::AND, b.EmitAlu(IrOp::SHR_U, res, b.EmitConst(bits - 2ULL)), b.EmitConst(1ULL));
  const IrTemp of_val =
      is_left ? b.EmitAlu(IrOp::XOR, res_msb, dst_msb) : b.EmitAlu(IrOp::XOR, res_msb, prev_msb);
  const IrTemp is_cnt1 = b.EmitSetCond(CondCode::EQ, cnt, b.EmitConst(1ULL));
  const IrTemp zf =
      b.EmitAlu(IrOp::SHL, b.EmitSetCond(CondCode::EQ, res, b.EmitConst(0ULL)), b.EmitConst(6ULL));
  const IrTemp sf = b.EmitAlu(IrOp::SHL, res_msb, b.EmitConst(7ULL));
  const IrTemp pf = ComputeParityBit(b, res);
  const IrTemp of =
      b.EmitAlu(IrOp::CZERO_EQZ, b.EmitAlu(IrOp::SHL, of_val, b.EmitConst(11ULL)), is_cnt1);
  const IrTemp new_arith = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, cf_nz, pf),
                                     b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::OR, zf, sf), of));
  const IrTemp cleared = b.EmitAlu(IrOp::AND, mat_rflags, b.EmitConst(~kX86RflagsArithMask));
  const IrTemp updated = b.EmitAlu(IrOp::OR, cleared, new_arith);
  b.EmitWriteCpuU64(x86_slot::kRflags, ctx.SelectNonZero(cnt, updated, mat_rflags));
}

// -----------------------------------------------------------------------------
// Multiply / Divide Handlers
// -----------------------------------------------------------------------------

void TranslateMul(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }

  const bool is_signed = (insn.op == X86OpKind::IMUL);
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  IrBuilder& b = ctx.builder;

  if (insn.operand_form == X86OperandForm::REG_RM ||
      insn.operand_form == X86OperandForm::REG_RM_IMM) {
    IrTemp ea = kInvalidTemp;
    bool is_ss = false;
    IrTemp lhs = kInvalidTemp;
    IrTemp rhs = kInvalidTemp;
    if (insn.operand_form == X86OperandForm::REG_RM) {
      lhs = ctx.ReadGpr(insn.reg, sz, rex);
      rhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
    } else {
      lhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
      rhs = ctx.MaskToWidth(b.EmitConst(insn.imm), sz);
    }

    IrTemp lo = kInvalidTemp;
    IrTemp overflow = kInvalidTemp;
    if (sz == 8U) {
      lo = b.EmitAlu(IrOp::MUL, lhs, rhs);
      const IrTemp hi = b.EmitAlu(IrOp::MUL_H, lhs, rhs);
      const IrTemp sign_ext = b.EmitAlu(IrOp::SHR_S, lo, b.EmitConst(63ULL));
      overflow = b.EmitSetCond(CondCode::NE, hi, sign_ext);
    } else {
      const IrTemp prod =
          b.EmitAlu(IrOp::MUL, ctx.SextFromWidth(lhs, sz), ctx.SextFromWidth(rhs, sz));
      lo = ctx.MaskToWidth(prod, sz);
      overflow = b.EmitSetCond(CondCode::NE, ctx.SextFromWidth(prod, sz), prod);
    }
    ctx.WriteGpr(insn.reg, lo, sz, rex);
    UpdateMulCfOf(ctx, overflow);
    return;
  }

  // One-operand `MUL` / `IMUL r/m`.
  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp rhs = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
  const uint8_t rax = static_cast<uint8_t>(X86Gpr::RAX);
  const uint8_t rdx = static_cast<uint8_t>(X86Gpr::RDX);

  if (sz == 8U) {
    const IrTemp lhs = ctx.ReadGpr(rax, 8U, false);
    const IrTemp lo = b.EmitAlu(IrOp::MUL, lhs, rhs);
    const IrTemp hi = b.EmitAlu(is_signed ? IrOp::MUL_H : IrOp::MUL_HU, lhs, rhs);
    ctx.WriteGpr(rax, lo, 8U, false);
    ctx.WriteGpr(rdx, hi, 8U, false);
    const IrTemp overflow =
        is_signed ? b.EmitSetCond(CondCode::NE, hi, b.EmitAlu(IrOp::SHR_S, lo, b.EmitConst(63ULL)))
                  : b.EmitSetCond(CondCode::NE, hi, b.EmitConst(0ULL));
    UpdateMulCfOf(ctx, overflow);
    return;
  }

  const IrTemp lhs = ctx.ReadGpr(rax, sz, false);
  const IrTemp prod =
      is_signed ? b.EmitAlu(IrOp::MUL, ctx.SextFromWidth(lhs, sz), ctx.SextFromWidth(rhs, sz))
                : b.EmitAlu(IrOp::MUL, lhs, rhs);

  if (sz == 1U) {
    ctx.WriteGpr(rax, b.EmitAlu(IrOp::ZEXT16, prod), 2U, false);
    const IrTemp overflow =
        is_signed ? b.EmitSetCond(CondCode::NE, b.EmitAlu(IrOp::SEXT8, prod), prod)
                  : b.EmitSetCond(
                        CondCode::NE,
                        b.EmitAlu(IrOp::SHR_U, b.EmitAlu(IrOp::ZEXT16, prod), b.EmitConst(8ULL)),
                        b.EmitConst(0ULL));
    UpdateMulCfOf(ctx, overflow);
    return;
  }

  const uint64_t bits = static_cast<uint64_t>(sz) * 8ULL;
  const IrTemp lo = ctx.MaskToWidth(prod, sz);
  const IrTemp hi = ctx.MaskToWidth(b.EmitAlu(IrOp::SHR_U, prod, b.EmitConst(bits)), sz);
  ctx.WriteGpr(rax, lo, sz, false);
  ctx.WriteGpr(rdx, hi, sz, false);
  const IrTemp overflow = is_signed ? b.EmitSetCond(CondCode::NE, ctx.SextFromWidth(prod, sz), prod)
                                    : b.EmitSetCond(CondCode::NE, hi, b.EmitConst(0ULL));
  UpdateMulCfOf(ctx, overflow);
}

void TranslateDiv(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }
  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp divisor = ReadRm(ctx, insn, insn.op_size, /*sign_extend=*/false, ea, is_ss);
  ctx.FlushLazyCc();
  const IrTemp args[4] = {
      divisor,
      ctx.builder.EmitConst(insn.op_size),
      ctx.EmitPcAddr(0),
      ctx.builder.EmitConst(ctx.insns_so_far),
  };
  void* fn = reinterpret_cast<void*>((insn.op == X86OpKind::IDIV) ? ctx.helpers.div_s64
                                                                  : ctx.helpers.div_u64);
  ctx.builder.EmitCallHelper(fn, args, 4U, /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();
}

// -----------------------------------------------------------------------------
// Bit Manipulation & Atomic Handlers
// -----------------------------------------------------------------------------

void TranslateBitTest(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const uint64_t bits = static_cast<uint64_t>(sz) * 8ULL;
  const uint64_t bit_mask = bits - 1ULL;
  const bool rex = insn.prefixes.has_rex;
  IrBuilder& b = ctx.builder;

  const bool writes_dst = (insn.op != X86OpKind::BT);
  if (insn.prefixes.lock && (!writes_dst || !insn.is_mem)) {
    ctx.EmitUd();
    return;
  }

  const bool is_imm = (insn.operand_form == X86OperandForm::RM_IMM);
  const IrTemp raw_idx = is_imm ? b.EmitConst(insn.imm) : ctx.ReadGpr(insn.reg, sz, rex);
  const IrTemp bit_pos = b.EmitAlu(IrOp::AND, raw_idx, b.EmitConst(bit_mask));

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  if (insn.is_mem) {
    ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    if (!is_imm) {
      // Intel SDM Vol. 2A: register bit offset on memory operand is signed and
      // indexes into adjacent `sz`-byte words.
      const IrTemp sext_idx = ctx.SextFromWidth(raw_idx, sz);
      const uint64_t shift_bits = SizeLog2(sz) + 3ULL;
      const IrTemp word_off = b.EmitAlu(IrOp::SHR_S, sext_idx, b.EmitConst(shift_bits));
      const IrTemp byte_off = b.EmitAlu(IrOp::SHL, word_off, b.EmitConst(SizeLog2(sz)));
      ea = b.EmitAlu(IrOp::ADD, ea, byte_off);
    }
  }

  if (insn.prefixes.lock) {
    X86AtomicOp aop = X86AtomicOp::BTS;
    if (insn.op == X86OpKind::BTR) {
      aop = X86AtomicOp::BTR;
    } else if (insn.op == X86OpKind::BTC) {
      aop = X86AtomicOp::BTC;
    }
    (void)EmitAtomicRmw(ctx, ea, sz, aop, is_ss, bit_pos);
    return;
  }

  const IrTemp val = insn.is_mem ? ctx.EmitLoadMem(ea, sz, /*sign_extend=*/false, is_ss)
                                 : ctx.ReadGpr(insn.rm, sz, rex);
  const IrTemp old_cf =
      b.EmitAlu(IrOp::AND, b.EmitAlu(IrOp::SHR_U, val, bit_pos), b.EmitConst(1ULL));
  if (writes_dst) {
    const IrTemp bit_flag = b.EmitAlu(IrOp::SHL, b.EmitConst(1ULL), bit_pos);
    IrTemp new_val = val;
    if (insn.op == X86OpKind::BTS) {
      new_val = b.EmitAlu(IrOp::OR, val, bit_flag);
    } else if (insn.op == X86OpKind::BTR) {
      new_val = b.EmitAlu(IrOp::ANDN, val, bit_flag);
    } else {
      new_val = b.EmitAlu(IrOp::XOR, val, bit_flag);
    }
    WriteRm(ctx, insn, sz, ctx.MaskToWidth(new_val, sz), ea, is_ss);
  }
  UpdateRflagsBits(ctx, kX86RflagsCf, old_cf, X86FlagMask::kCf);
}

void TranslateBitScanOrCount(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  IrBuilder& b = ctx.builder;

  IrTemp ea = kInvalidTemp;
  bool is_ss = false;
  const IrTemp src = ReadRm(ctx, insn, sz, /*sign_extend=*/false, ea, is_ss);
  const IrTemp is_zero = b.EmitSetCond(CondCode::EQ, src, b.EmitConst(0ULL));

  switch (insn.op) {
    case X86OpKind::BSF:
    case X86OpKind::BSR: {
      IrTemp idx = kInvalidTemp;
      if (insn.op == X86OpKind::BSF) {
        idx = b.EmitAlu((sz == 8U) ? IrOp::CTZ : IrOp::CTZ_W, src);
      } else {
        const IrTemp clz = b.EmitAlu((sz == 8U) ? IrOp::CLZ : IrOp::CLZ_W, src);
        idx = b.EmitAlu(IrOp::SUB, b.EmitConst((sz == 8U) ? 63ULL : 31ULL), clz);
      }
      const IrTemp old_dst = ctx.ReadGpr(insn.reg, sz, rex);
      ctx.WriteGpr(insn.reg, ctx.SelectNonZero(src, idx, old_dst), sz, rex);
      UpdateRflagsBits(ctx, kX86RflagsZf, b.EmitAlu(IrOp::SHL, is_zero, b.EmitConst(6ULL)),
                       X86FlagMask::kZf);
      break;
    }
    case X86OpKind::POPCNT: {
      const IrTemp cnt = b.EmitAlu((sz == 8U) ? IrOp::CPOP : IrOp::CPOP_W, src);
      ctx.WriteGpr(insn.reg, cnt, sz, rex);
      UpdateRflagsBits(ctx, kX86RflagsArithMask, b.EmitAlu(IrOp::SHL, is_zero, b.EmitConst(6ULL)),
                       X86FlagMask::kAllArith);
      break;
    }
    case X86OpKind::TZCNT: {
      IrTemp cnt = b.EmitAlu((sz == 8U) ? IrOp::CTZ : IrOp::CTZ_W, src);
      if (sz == 2U) {
        cnt = ctx.SelectNonZero(src, cnt, b.EmitConst(16ULL));
      }
      ctx.WriteGpr(insn.reg, cnt, sz, rex);
      const IrTemp zf = b.EmitAlu(IrOp::SHL, b.EmitSetCond(CondCode::EQ, cnt, b.EmitConst(0ULL)),
                                  b.EmitConst(6ULL));
      UpdateRflagsBits(ctx, kX86RflagsArithMask, b.EmitAlu(IrOp::OR, zf, is_zero),
                       X86FlagMask::kAllArith);
      break;
    }
    case X86OpKind::LZCNT: {
      IrTemp cnt = b.EmitAlu((sz == 8U) ? IrOp::CLZ : IrOp::CLZ_W, src);
      if (sz == 2U) {
        cnt = b.EmitAlu(IrOp::SUB, cnt, b.EmitConst(16ULL));
      }
      ctx.WriteGpr(insn.reg, cnt, sz, rex);
      const IrTemp zf = b.EmitAlu(IrOp::SHL, b.EmitSetCond(CondCode::EQ, cnt, b.EmitConst(0ULL)),
                                  b.EmitConst(6ULL));
      UpdateRflagsBits(ctx, kX86RflagsArithMask, b.EmitAlu(IrOp::OR, zf, is_zero),
                       X86FlagMask::kAllArith);
      break;
    }
    default:
      ctx.EmitUd();
      break;
  }
}

void TranslateXadd(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  if (insn.is_mem) {
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    const IrTemp src = ctx.ReadGpr(insn.reg, sz, rex);
    const IrTemp old_val = EmitAtomicRmw(ctx, ea, sz, X86AtomicOp::XADD, is_ss, src);
    ctx.WriteGpr(insn.reg, old_val, sz, rex);
    return;
  }

  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }
  const IrTemp a = ctx.ReadGpr(insn.rm, sz, rex);
  const IrTemp b = ctx.ReadGpr(insn.reg, sz, rex);
  const IrTemp sum = ctx.MaskToWidth(ctx.builder.EmitAlu(IrOp::ADD, a, b), sz);
  // Write `src` before `dst` so `XADD r, r` stores `sum` per Intel SDM Vol. 2B.
  ctx.WriteGpr(insn.reg, a, sz, rex);
  ctx.WriteGpr(insn.rm, sum, sz, rex);
  if (ctx.live_flags_after != 0U) {
    ctx.SetLazyCc(SelectX86CcOp(X86CcOp::ADD8, sz), sum, a, b);
  }
}

void TranslateCmpxchg(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  const uint8_t rax = static_cast<uint8_t>(X86Gpr::RAX);
  IrBuilder& b = ctx.builder;

  if (insn.is_mem) {
    bool is_ss = false;
    const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
    const IrTemp desired = ctx.ReadGpr(insn.reg, sz, rex);
    ctx.FlushLazyCc();
    const IrTemp args[4] = {
        ea,
        b.EmitConst(PackX86CmpxchgArg(sz, is_ss, ctx.insns_so_far)),
        desired,
        ctx.EmitPcAddr(0),
    };
    (void)b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.cmpxchg), args, 4U,
                           /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
    ctx.InvalidateLazyCc();
    return;
  }

  if (insn.prefixes.lock) {
    ctx.EmitUd();
    return;
  }
  const IrTemp expected = ctx.ReadGpr(rax, sz, rex);
  const IrTemp dst_val = ctx.ReadGpr(insn.rm, sz, rex);
  const IrTemp src_val = ctx.ReadGpr(insn.reg, sz, rex);
  const IrTemp eq = b.EmitSetCond(CondCode::EQ, expected, dst_val);
  const IrTemp new_acc = ctx.SelectNonZero(eq, expected, dst_val);
  const IrTemp new_dst = ctx.SelectNonZero(eq, src_val, dst_val);
  // Write accumulator before `rm` so `CMPXCHG RAX, src` keeps `src` on match.
  ctx.WriteGpr(rax, new_acc, sz, rex);
  ctx.WriteGpr(insn.rm, new_dst, sz, rex);
  if (ctx.live_flags_after != 0U) {
    const IrTemp diff = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, expected, dst_val), sz);
    ctx.SetLazyCc(SelectX86CcOp(X86CcOp::SUB8, sz), diff, expected, dst_val);
  }
}

void TranslateCmpxchg8bOr16b(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  bool is_ss = false;
  const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  const bool is_8b = (insn.op == X86OpKind::CMPXCHG8B);

  ctx.FlushLazyCc();
  const IrTemp args[3] = {
      ea,
      b.EmitConst(PackX86Cmpxchg16bArg(is_ss, ctx.insns_so_far, is_8b)),
      ctx.EmitPcAddr(0),
  };
  (void)b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.cmpxchg16b), args, 3U,
                         /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
  ctx.InvalidateLazyCc();
}

}  // namespace

bool TranslateX86Alu(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  const uint8_t sz = insn.op_size;
  const bool rex = insn.prefixes.has_rex;
  IrBuilder& b = ctx.builder;

  switch (insn.op) {
    case X86OpKind::MOV:
      TranslateMov(ctx, insn);
      return true;

    case X86OpKind::MOVZX:
    case X86OpKind::MOVSX:
    case X86OpKind::MOVSXD: {
      if (insn.prefixes.lock) {
        ctx.EmitUd();
        return true;
      }
      const bool sign_ext = (insn.op != X86OpKind::MOVZX);
      IrTemp ea = kInvalidTemp;
      bool is_ss = false;
      const IrTemp src = ReadRm(ctx, insn, insn.src_size, sign_ext, ea, is_ss);
      ctx.WriteGpr(insn.reg, src, sz, rex);
      return true;
    }

    case X86OpKind::LEA: {
      if (insn.prefixes.lock) {
        ctx.EmitUd();
        return true;
      }
      bool is_ss = false;
      // Intel SDM: `LEA` ignores segment overrides and never touches memory.
      const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss, /*apply_seg_base=*/false);
      ctx.WriteGpr(insn.reg, ea, sz, rex);
      return true;
    }

    case X86OpKind::XCHG:
      TranslateXchg(ctx, insn);
      return true;

    case X86OpKind::BSWAP: {
      if (insn.prefixes.lock) {
        ctx.EmitUd();
        return true;
      }
      if (sz == 8U) {
        ctx.WriteGpr(insn.reg, b.EmitAlu(IrOp::REV8, ctx.ReadGpr(insn.reg, 8U, rex)), 8U, rex);
      } else if (sz == 4U) {
        ctx.WriteGpr(insn.reg, b.EmitAlu(IrOp::REV32, ctx.ReadGpr(insn.reg, 4U, rex)), 4U, rex);
      } else {
        ctx.WriteGpr(insn.reg, b.EmitConst(0ULL), sz, rex);
      }
      return true;
    }

    case X86OpKind::MOVBE: {
      if (insn.prefixes.lock || !insn.is_mem) {
        ctx.EmitUd();
        return true;
      }
      const IrOp rev_op = (sz == 8U) ? IrOp::REV8 : ((sz == 4U) ? IrOp::REV32 : IrOp::REV16);
      bool is_ss = false;
      const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
      if (insn.operand_form == X86OperandForm::REG_RM) {
        const IrTemp raw = ctx.EmitLoadMem(ea, sz, /*sign_extend=*/false, is_ss);
        ctx.WriteGpr(insn.reg, b.EmitAlu(rev_op, raw), sz, rex);
      } else {
        const IrTemp raw = ctx.ReadGpr(insn.reg, sz, rex);
        ctx.EmitStoreMem(ea, b.EmitAlu(rev_op, raw), sz, is_ss);
      }
      return true;
    }

    case X86OpKind::CBW_CWDE_CDQE: {
      if (insn.prefixes.lock) {
        ctx.EmitUd();
        return true;
      }
      const uint8_t rax = static_cast<uint8_t>(X86Gpr::RAX);
      const uint8_t src_sz = static_cast<uint8_t>(sz / 2U);
      const IrTemp val = ctx.SextFromWidth(ctx.ReadGpr(rax, src_sz, false), src_sz);
      ctx.WriteGpr(rax, val, sz, false);
      return true;
    }

    case X86OpKind::CWD_CDQ_CQO: {
      if (insn.prefixes.lock) {
        ctx.EmitUd();
        return true;
      }
      const uint8_t rax = static_cast<uint8_t>(X86Gpr::RAX);
      const uint8_t rdx = static_cast<uint8_t>(X86Gpr::RDX);
      const IrTemp sext = ctx.SextFromWidth(ctx.ReadGpr(rax, sz, false), sz);
      ctx.WriteGpr(rdx, b.EmitAlu(IrOp::SHR_S, sext, b.EmitConst(63ULL)), sz, false);
      return true;
    }

    case X86OpKind::PUSH:
      TranslatePush(ctx, insn);
      return true;

    case X86OpKind::POP:
      TranslatePop(ctx, insn);
      return true;

    case X86OpKind::ADD:
    case X86OpKind::OR:
    case X86OpKind::ADC:
    case X86OpKind::SBB:
    case X86OpKind::AND:
    case X86OpKind::SUB:
    case X86OpKind::XOR:
    case X86OpKind::CMP:
    case X86OpKind::TEST:
    case X86OpKind::INC:
    case X86OpKind::DEC:
    case X86OpKind::NOT:
    case X86OpKind::NEG:
      TranslateAlu(ctx, insn);
      return true;

    case X86OpKind::SHL:
    case X86OpKind::SHR:
    case X86OpKind::SAR:
    case X86OpKind::ROL:
    case X86OpKind::ROR:
    case X86OpKind::RCL:
    case X86OpKind::RCR:
      TranslateShiftOrRotate(ctx, insn);
      return true;

    case X86OpKind::SHLD:
    case X86OpKind::SHRD:
      TranslateDoubleShift(ctx, insn);
      return true;

    case X86OpKind::MUL:
    case X86OpKind::IMUL:
      TranslateMul(ctx, insn);
      return true;

    case X86OpKind::DIV:
    case X86OpKind::IDIV:
      TranslateDiv(ctx, insn);
      return true;

    case X86OpKind::BT:
    case X86OpKind::BTS:
    case X86OpKind::BTR:
    case X86OpKind::BTC:
      TranslateBitTest(ctx, insn);
      return true;

    case X86OpKind::BSF:
    case X86OpKind::BSR:
    case X86OpKind::POPCNT:
    case X86OpKind::TZCNT:
    case X86OpKind::LZCNT:
      TranslateBitScanOrCount(ctx, insn);
      return true;

    case X86OpKind::XADD:
      TranslateXadd(ctx, insn);
      return true;

    case X86OpKind::CMPXCHG:
      TranslateCmpxchg(ctx, insn);
      return true;

    case X86OpKind::CMPXCHG8B:
    case X86OpKind::CMPXCHG16B:
      TranslateCmpxchg8bOr16b(ctx, insn);
      return true;

    default:
      return false;
  }
}

}  // namespace prism
