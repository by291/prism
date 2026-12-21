#pragma once

// =============================================================================
// jit/frontend/aarch64/a64_translator_internal.hpp — Shared A64 Translator State
// =============================================================================
//
// Internal context and IR-lowering helpers shared across the modular A64
// translation units (`trans_a64_dp_imm.cpp`, `trans_a64_dp_reg.cpp`,
// `trans_a64_branch.cpp`, `trans_a64_ldst.cpp`, `trans_a64_sys.cpp`, and
// `trans_a64_fp_simd.cpp`).
// =============================================================================

#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/types.hpp"
#include "jit/frontend/aarch64/a64_decoder.hpp"
#include "jit/ir/ir_builder.hpp"

namespace prism {

enum class A64TransStatus : uint8_t {
  CONTINUE = 0,   // Continue translating subsequent instructions in this TB
  END_BLOCK = 1,  // Cleanly terminated the TB (branch, barrier, sysreg, trap)
};

// Mutable per-TB lowering context passed to each `TranslateA64*` module.
struct A64TransCtx {
  IrBuilder& builder;
  const A64HelperTable& helpers;
  A64TbSpecFlags spec{};
  Addr pc = 0ULL;
  uint16_t insns_so_far = 0U;
  // Proven `(SP & 0xF) == 0` within the current straight-line TB segment.
  // Eliminates redundant `BRANCH_COND` SP-alignment barriers across back-to-back
  // stack accesses (`LDP`/`STP`/`LDR`/`STR [SP, #imm]`).
  bool sp_known_aligned = false;

  // Reads `Xn`/`Wn` where register 31 denotes `XZR`/`WZR` (`0`).
  IrTemp ReadRegOrZero(uint8_t reg, bool is_64) const {
    if (reg == 31U) {
      return builder.EmitConst(0ULL);
    }
    const IrTemp raw = builder.EmitReadGpr(reg);
    return is_64 ? raw : builder.EmitAlu(IrOp::ZEXT32, raw);
  }

  // Reads raw 64-bit `Xn` (or `0` for `XZR`) without a 32-bit zero-extension
  // mask, for 32-bit `*_W` ops and stores whose semantics ignore bits `[63:32]`.
  IrTemp ReadRegRawOrZero(uint8_t reg) const {
    return (reg == 31U) ? builder.EmitConst(0ULL) : builder.EmitReadGpr(reg);
  }

  // Reads `Xn`/`Wn` where register 31 denotes `SP`/`WSP` (`gpr[31]`).
  IrTemp ReadRegOrSp(uint8_t reg, bool is_64) const {
    const IrTemp raw = builder.EmitReadGpr(reg);
    return is_64 ? raw : builder.EmitAlu(IrOp::ZEXT32, raw);
  }

  // Reads raw 64-bit `Xn`/`SP` without a 32-bit zero-extension mask.
  IrTemp ReadRegRawOrSp(uint8_t reg) const { return builder.EmitReadGpr(reg); }

  // Writes `Xd`/`Wd` where register 31 denotes `XZR`/`WZR` (discarded).
  // 32-bit writes (`!is_64`) always zero-extend bits `[63:32]` per A64 rules.
  void WriteRegOrZero(uint8_t reg, IrTemp val, bool is_64) const {
    if (reg == 31U) {
      return;
    }
    const IrTemp out = is_64 ? val : builder.EmitAlu(IrOp::ZEXT32, val);
    builder.EmitWriteGpr(reg, out);
  }

  // Writes `Xd`/`Wd` where register 31 denotes `SP`/`WSP` (`gpr[31]`).
  // Any write to `SP` clears `sp_known_aligned` unless the caller proves
  // 16-byte alignment is preserved (e.g. `ADD/SUB SP, SP, #(16 * k)`).
  void WriteRegOrSp(uint8_t reg, IrTemp val, bool is_64, bool preserves_sp_align = false) {
    if (reg == 31U && !preserves_sp_align) {
      sp_known_aligned = false;
    }
    const IrTemp out = is_64 ? val : builder.EmitAlu(IrOp::ZEXT32, val);
    builder.EmitWriteGpr(reg, out);
  }

  // Computes NZCV for logical flag-setting ops (`ANDS`/`BICS`):
  // `N = sign(res)`, `Z = (res == 0)`, `C = 0`, `V = 0`.
  void EmitLogicalNzcv(IrTemp res, bool is_64) const {
    const IrTemp masked = is_64 ? res : builder.EmitAlu(IrOp::ZEXT32, res);
    const IrTemp zero = builder.EmitConst(0ULL);
    const IrTemp is_zero = builder.EmitSetCond(CondCode::EQ, masked, zero);
    const IrTemp z_bit = builder.EmitAlu(IrOp::SHL, is_zero, builder.EmitConst(30ULL));

    const IrTemp sign_bit = is_64 ? builder.EmitAlu(IrOp::SHR_U, masked, builder.EmitConst(63ULL))
                                  : builder.EmitAlu(IrOp::SHR_U, masked, builder.EmitConst(31ULL));
    const IrTemp n_bit = builder.EmitAlu(IrOp::SHL, sign_bit, builder.EmitConst(31ULL));
    builder.EmitWriteCpuU64(a64_slot::kNzcv, builder.EmitAlu(IrOp::OR, n_bit, z_bit));
  }

  // Evaluates an AArch64 4-bit condition code against `A64Nzcv(cpu)`, returning
  // a boolean temp strictly in `{0, 1}`.
  IrTemp EmitEvalCond(uint8_t cond_raw) const {
    const uint8_t cond = cond_raw & 0xFU;
    if ((cond & 0xEU) == 0xEU) {
      return builder.EmitConst(1ULL);  // AL / NV
    }

    const IrTemp nzcv = builder.EmitReadCpuU64(a64_slot::kNzcv);
    const IrTemp zero = builder.EmitConst(0ULL);
    IrTemp base = kInvalidTemp;

    switch (cond >> 1) {
      case 0U: {  // EQ / NE: Z == 1
        const IrTemp z = builder.EmitAlu(IrOp::AND, nzcv, builder.EmitConst(a64::kPstateZ));
        base = builder.EmitSetCond(CondCode::NE, z, zero);
        break;
      }
      case 1U: {  // CS / CC: C == 1
        const IrTemp c = builder.EmitAlu(IrOp::AND, nzcv, builder.EmitConst(a64::kPstateC));
        base = builder.EmitSetCond(CondCode::NE, c, zero);
        break;
      }
      case 2U: {  // MI / PL: N == 1
        const IrTemp n = builder.EmitAlu(IrOp::AND, nzcv, builder.EmitConst(a64::kPstateN));
        base = builder.EmitSetCond(CondCode::NE, n, zero);
        break;
      }
      case 3U: {  // VS / VC: V == 1
        const IrTemp v = builder.EmitAlu(IrOp::AND, nzcv, builder.EmitConst(a64::kPstateV));
        base = builder.EmitSetCond(CondCode::NE, v, zero);
        break;
      }
      case 4U: {  // HI / LS: C == 1 && Z == 0  <=>  (nzcv & (C|Z)) == C
        const IrTemp cz =
            builder.EmitAlu(IrOp::AND, nzcv, builder.EmitConst(a64::kPstateC | a64::kPstateZ));
        base = builder.EmitSetCond(CondCode::EQ, cz, builder.EmitConst(a64::kPstateC));
        break;
      }
      case 5U: {  // GE / LT: N == V
        const IrTemp n = builder.EmitAlu(IrOp::SHR_U, nzcv, builder.EmitConst(31ULL));
        const IrTemp v =
            builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::SHR_U, nzcv, builder.EmitConst(28ULL)),
                            builder.EmitConst(1ULL));
        base = builder.EmitSetCond(CondCode::EQ, n, v);
        break;
      }
      case 6U: {  // GT / LE: Z == 0 && N == V
        const IrTemp n = builder.EmitAlu(IrOp::SHR_U, nzcv, builder.EmitConst(31ULL));
        const IrTemp v =
            builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::SHR_U, nzcv, builder.EmitConst(28ULL)),
                            builder.EmitConst(1ULL));
        const IrTemp n_eq_v = builder.EmitSetCond(CondCode::EQ, n, v);
        const IrTemp z = builder.EmitAlu(IrOp::AND, nzcv, builder.EmitConst(a64::kPstateZ));
        const IrTemp z_eq_0 = builder.EmitSetCond(CondCode::EQ, z, zero);
        base = builder.EmitAlu(IrOp::AND, n_eq_v, z_eq_0);
        break;
      }
      default:
        base = builder.EmitConst(1ULL);
        break;
    }

    if ((cond & 1U) != 0U) {
      return builder.EmitAlu(IrOp::XOR, base, builder.EmitConst(1ULL));
    }
    return base;
  }

  // Emits a temporary holding `pc + offset`. In PC-relative (`spec.pcrel`)
  // blocks, anchors on `cpu.pc_page_base` (`READ_PC_PAGE_BASE`) so compiled
  // user-space TBs share across ASLR virtual addresses in `PhysTbIndex`.
  IrTemp EmitPcAddr(int64_t offset = 0) const {
    if (!spec.pcrel) {
      return builder.EmitConst(pc + static_cast<uint64_t>(offset));
    }
    const IrTemp base = builder.EmitReadPcPageBase();
    const int64_t delta = static_cast<int64_t>(pc & kPageMask) + offset;
    if (delta == 0) {
      return base;
    }
    return builder.EmitAlu(IrOp::ADD, base, builder.EmitConst(static_cast<uint64_t>(delta)));
  }

  // Emits `(pc & ~0xFFF) + (imm21 << 12)` for `ADRP`.
  IrTemp EmitAdrpAddr(int64_t imm21) const {
    const uint64_t page_delta = static_cast<uint64_t>(imm21) << 12;
    if (!spec.pcrel) {
      return builder.EmitConst((pc & ~kPageMask) + page_delta);
    }
    const IrTemp base = builder.EmitReadPcPageBase();
    if (page_delta == 0ULL) {
      return base;
    }
    return builder.EmitAlu(IrOp::ADD, base, builder.EmitConst(page_delta));
  }

  // Emits a synchronous trap via `HelperA64Trap` + `EXIT_TRAP` and ends the TB.
  A64TransStatus EmitTrap(uint32_t esr, uint64_t far = 0ULL) const {
    const IrTemp args[4] = {
        builder.EmitConst(esr),
        builder.EmitConst(far),
        builder.EmitConst(insns_so_far),
        EmitPcAddr(0),
    };
    builder.EmitCallHelper(reinterpret_cast<void*>(helpers.trap), args, 4U, /*has_ret=*/false,
                           CallHelperEffect::CLOBBER_ALL);
    builder.EmitExitTrap(insns_so_far);
    return A64TransStatus::END_BLOCK;
  }

  // Emits an `EC = UNKNOWN` (`0x00`) illegal-instruction trap and ends the TB.
  A64TransStatus EmitIllegal() const { return EmitTrap(PackA64Esr(A64Ec::UNKNOWN, 0U), 0ULL); }

  // Emits an unchainable indirect exit to `pc + 4` so direct TB chaining cannot
  // bypass serializing/context-changing ops (`MSR`, `TLBI`, `ISB`, `WFI`, `HVC`).
  A64TransStatus EmitSerializedExit() const {
    builder.EmitExitIndirect(EmitPcAddr(4), static_cast<uint16_t>(insns_so_far + 1U));
    return A64TransStatus::END_BLOCK;
  }

  // Emits an inline SP 16-byte alignment check (`SP & 0xF != 0 -> EC = SP_ALIGN`)
  // whenever `spec.sp_align_check` is enabled, `rn == 31`, and `SP` has not
  // already been verified 16-byte aligned in this TB segment.
  void EmitSpAlignCheckIfNeeded(uint8_t rn, IrTemp base_val) {
    if (!spec.sp_align_check || rn != 31U || sp_known_aligned) {
      return;
    }
    const IrTemp low4 = builder.EmitAlu(IrOp::AND, base_val, builder.EmitConst(0xFULL));
    const size_t ok_br = builder.EmitBranchCond(CondCode::EQ, low4, builder.EmitConst(0ULL), 0ULL);
    const IrTemp args[4] = {
        builder.EmitConst(PackA64Esr(A64Ec::SP_ALIGN, 0U)),
        builder.EmitConst(0ULL),
        builder.EmitConst(insns_so_far),
        EmitPcAddr(0),
    };
    builder.EmitCallHelper(reinterpret_cast<void*>(helpers.trap), args, 4U, /*has_ret=*/false,
                           CallHelperEffect::CLOBBER_ALL);
    builder.EmitExitTrap(insns_so_far);
    builder.PatchBranchTarget(ok_br, builder.NextInstIndex());
    sp_known_aligned = true;
  }

  // Canonicalizes an indirect branch target PC when `tbi0_fetch`/`tbi1_fetch`
  // is active (`TBI == 1 && TBID == 0` for the target's bit-55 half).
  IrTemp EmitCanonicalizeBranchTarget(IrTemp target) const {
    if (!spec.tbi0_fetch && !spec.tbi1_fetch) {
      return target;
    }
    // Sign-extend bit 55 into `[63:56]` for whichever half has TBI enabled.
    const IrTemp bit55 =
        builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::SHR_U, target, builder.EmitConst(55ULL)),
                        builder.EmitConst(1ULL));
    const IrTemp masked_lo56 =
        builder.EmitAlu(IrOp::AND, target, builder.EmitConst(0x00FF'FFFF'FFFF'FFFFULL));
    const IrTemp upper_ones =
        builder.EmitAlu(IrOp::OR, target, builder.EmitConst(0xFF00'0000'0000'0000ULL));

    if (spec.tbi0_fetch && spec.tbi1_fetch) {
      // bit55 == 0 -> masked_lo56; bit55 == 1 -> upper_ones.
      const IrTemp lo_part = builder.EmitAlu(IrOp::CZERO_NEZ, masked_lo56, bit55);
      const IrTemp hi_part = builder.EmitAlu(IrOp::CZERO_EQZ, upper_ones, bit55);
      return builder.EmitAlu(IrOp::OR, lo_part, hi_part);
    }
    if (spec.tbi0_fetch) {
      // Strip top byte only when bit55 == 0.
      const IrTemp lo_part = builder.EmitAlu(IrOp::CZERO_NEZ, masked_lo56, bit55);
      const IrTemp hi_part = builder.EmitAlu(IrOp::CZERO_EQZ, target, bit55);
      return builder.EmitAlu(IrOp::OR, lo_part, hi_part);
    }
    // `tbi1_fetch` only: force top byte to 0xFF when bit55 == 1.
    const IrTemp lo_part = builder.EmitAlu(IrOp::CZERO_NEZ, target, bit55);
    const IrTemp hi_part = builder.EmitAlu(IrOp::CZERO_EQZ, upper_ones, bit55);
    return builder.EmitAlu(IrOp::OR, lo_part, hi_part);
  }
};

// Modular per-group A64 translation entry points.
A64TransStatus TranslateA64DpImm(A64TransCtx& ctx, const DecodedA64Insn& insn);
A64TransStatus TranslateA64DpReg(A64TransCtx& ctx, const DecodedA64Insn& insn);
A64TransStatus TranslateA64Branch(A64TransCtx& ctx, const DecodedA64Insn& insn);
A64TransStatus TranslateA64LdSt(A64TransCtx& ctx, const DecodedA64Insn& insn);
A64TransStatus TranslateA64Sys(A64TransCtx& ctx, const DecodedA64Insn& insn);
A64TransStatus TranslateA64FpSimd(A64TransCtx& ctx, const DecodedA64Insn& insn);

}  // namespace prism
