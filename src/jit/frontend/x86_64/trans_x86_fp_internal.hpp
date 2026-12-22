#pragma once

// =============================================================================
// jit/frontend/x86_64/trans_x86_fp_internal.hpp — Shared FP/SIMD/x87 Helpers
// =============================================================================
//
// Internal header shared exclusively between `trans_x86_x87.cpp` and
// `trans_x86_simd.cpp`:
//   - Compile-time CR0/CR4 FP & SIMD trap gate checks (Intel SDM Vol. 3A
//     Table 2-2) driven directly by `ctx.spec`.
//   - Structured `CALL_HELPER` emission utilities (all `CLOBBER_ALL`, flushing
//     live lazy CC beforehand and resetting lazy CC after `RFLAGS`-writing ops).
//   - Internal declaration for `TranslateX86X87`.
// =============================================================================

#include <cstdint>

#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_simd_helpers.hpp"
#include "jit/frontend/x86_64/x86_translator_internal.hpp"

namespace prism::x86_fp_detail {

// -----------------------------------------------------------------------------
// Compile-Time CR0 / CR4 FP & SIMD Trap Gates (Intel SDM Vol. 3A Table 2-2)
// -----------------------------------------------------------------------------

inline void EmitNm(X86TransCtx& ctx) {
  ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::NM), false, 0U));
}

inline bool CheckX87Gate(X86TransCtx& ctx) {
  ctx.builder.SetUsesFp(true);
  if (ctx.spec.fp_em || ctx.spec.fp_ts) {
    EmitNm(ctx);
    return false;
  }
  return true;
}

inline bool CheckFwaitGate(X86TransCtx& ctx) {
  ctx.builder.SetUsesFp(true);
  if (ctx.spec.fp_mp && ctx.spec.fp_ts) {
    EmitNm(ctx);
    return false;
  }
  return true;
}

inline bool CheckMmxGate(X86TransCtx& ctx) {
  ctx.builder.SetUsesFp(true);
  if (ctx.spec.fp_em) {
    ctx.EmitUd();
    return false;
  }
  if (ctx.spec.fp_ts) {
    EmitNm(ctx);
    return false;
  }
  return true;
}

inline bool CheckSseGate(X86TransCtx& ctx) {
  ctx.builder.SetUsesFp(true);
  if (!ctx.spec.sse_en) {
    ctx.EmitUd();
    return false;
  }
  if (ctx.spec.fp_ts) {
    EmitNm(ctx);
    return false;
  }
  return true;
}

inline bool CheckFxStateGate(X86TransCtx& ctx) {
  ctx.builder.SetUsesFp(true);
  if (!ctx.spec.osfxsr) {
    ctx.EmitUd();
    return false;
  }
  if (ctx.spec.fp_ts) {
    EmitNm(ctx);
    return false;
  }
  return true;
}

inline bool CheckSimdGate(X86TransCtx& ctx, bool is_mmx) {
  return is_mmx ? CheckMmxGate(ctx) : CheckSseGate(ctx);
}

// -----------------------------------------------------------------------------
// Structured `CALL_HELPER` Emission Utilities (all `CLOBBER_ALL`)
// -----------------------------------------------------------------------------

inline void EmitXmmMemHelper(X86TransCtx& ctx, const X86DecodedInsn& insn, X86XmmMemOp op,
                             uint8_t reg, bool is_store, bool align16) {
  bool is_ss = false;
  const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  ctx.FlushLazyCc();
  const IrTemp args[4] = {
      ea,
      ctx.builder.EmitConst(PackX86XmmMemArg(op, reg, align16, is_ss, ctx.insns_so_far)),
      ctx.EmitPcAddr(0),
      ctx.builder.EmitConst(0ULL),
  };
  void* fn = reinterpret_cast<void*>(is_store ? ctx.helpers.store_xmm : ctx.helpers.load_xmm);
  ctx.builder.EmitCallHelper(fn, args, 4U, /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
}

inline void EmitSseFpHelper(X86TransCtx& ctx, const X86DecodedInsn& insn, X86SseFpOp op,
                            uint8_t dst, uint8_t src, bool writes_rflags = false) {
  IrTemp ea = ctx.builder.EmitConst(0ULL);
  bool is_ss = false;
  if (insn.is_mem) {
    ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  }
  ctx.FlushLazyCc();
  const uint8_t imm8 = insn.has_imm ? static_cast<uint8_t>(insn.imm) : 0U;
  const IrTemp args[4] = {
      ctx.builder.EmitConst(
          PackX86SseFpArg(op, dst, src, imm8, insn.is_mem, is_ss, insn.prefixes.rex_w)),
      ea,
      ctx.EmitPcAddr(0),
      ctx.builder.EmitConst(ctx.insns_so_far),
  };
  ctx.builder.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sse_fp_exec), args, 4U,
                             /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
  if (writes_rflags) {
    ctx.ResetLazyCc();
  }
}

inline void EmitSimdIntHelper(X86TransCtx& ctx, X86SimdIntOp op, uint8_t dst, uint8_t src,
                              uint8_t imm8, bool is_mmx, bool is_mem, bool is_ss, bool is_64_gpr,
                              IrTemp ea, bool writes_rflags = false) {
  ctx.FlushLazyCc();
  const IrTemp args[4] = {
      ctx.builder.EmitConst(
          PackX86SimdIntArg(op, dst, src, imm8, is_mmx, is_mem, is_ss, is_64_gpr)),
      ea,
      ctx.EmitPcAddr(0),
      ctx.builder.EmitConst(ctx.insns_so_far),
  };
  ctx.builder.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.simd_int_exec), args, 4U,
                             /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
  if (writes_rflags) {
    ctx.ResetLazyCc();
  }
}

inline void EmitSimdIntRegRm(X86TransCtx& ctx, const X86DecodedInsn& insn, X86SimdIntOp op,
                             bool is_mmx, bool writes_rflags = false) {
  IrTemp ea = ctx.builder.EmitConst(0ULL);
  bool is_ss = false;
  if (insn.is_mem) {
    ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  }
  const uint8_t imm8 = insn.has_imm ? static_cast<uint8_t>(insn.imm) : 0U;
  EmitSimdIntHelper(ctx, op, insn.reg, insn.rm, imm8, is_mmx, insn.is_mem, is_ss,
                    insn.prefixes.rex_w, ea, writes_rflags);
}

inline void EmitX87Helper(X86TransCtx& ctx, const X86DecodedInsn& insn, X86X87Op op,
                          uint8_t subop_or_reg, uint8_t mem_size, bool check_pending_mf,
                          bool writes_rflags = false) {
  IrTemp ea = ctx.builder.EmitConst(0ULL);
  bool is_ss = false;
  if (insn.is_mem) {
    ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  }
  ctx.FlushLazyCc();
  const IrTemp args[4] = {
      ctx.builder.EmitConst(
          PackX86X87Arg(op, subop_or_reg, mem_size, is_ss, check_pending_mf, insn.x87_fop)),
      ea,
      ctx.EmitPcAddr(0),
      ctx.builder.EmitConst(ctx.insns_so_far),
  };
  ctx.builder.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.x87_exec), args, 4U,
                             /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
  if (writes_rflags) {
    ctx.ResetLazyCc();
  }
}

inline void EmitFxStateHelper(X86TransCtx& ctx, const X86DecodedInsn& insn, X86FxStateOp op,
                              bool is_64) {
  bool is_ss = false;
  const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
  ctx.FlushLazyCc();
  const IrTemp args[4] = {
      ctx.builder.EmitConst(PackX86FxStateArg(op, is_64, is_ss)),
      ea,
      ctx.EmitPcAddr(0),
      ctx.builder.EmitConst(ctx.insns_so_far),
  };
  ctx.builder.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fxsave_fxrstor), args, 4U,
                             /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
}

// Translates all x87 escape instructions (`X87_*`) and `FWAIT`.
bool TranslateX86X87(X86TransCtx& ctx, const X86DecodedInsn& insn);

}  // namespace prism::x86_fp_detail
