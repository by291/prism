// =============================================================================
// jit/backend/arm64/arm64_lower_alu.cpp — ARM64 ALU, Shift & Bitmanip Lowering
// =============================================================================
//
// Lowers arithmetic, immediate add/sub/compare, shift/rotate, high-half
// multiply, exact RISC-V signed/unsigned `DIV`/`REM`, width extensions, `Zbb`/
// `Zbc` (`CLMUL*` via `pmull` or scalar fallback), `NZCV_*`, and `Zicond`
// (`CZERO_*`) instructions into Apple Silicon AArch64 machine code.
// =============================================================================

#include "jit/backend/arm64/arm64_emitter.hpp"

#include <cstddef>
#include <cstdint>

namespace prism::arm64_detail {
namespace {

// Emits a 32-bit immediate `add`/`sub` (prior to `sxtw`) using 32-bit modular
// negation so negative RV64 `addiw` immediates fold into `sub w..., #mag`.
void EmitAddSubImm32(EmitCtx& ctx, const asmjit::a64::GpW& d, const asmjit::a64::GpW& a1,
                     bool is_sub, uint64_t val) {
  const uint32_t imm32 = static_cast<uint32_t>(val);
  if (imm32 == 0U) {
    if (d.id() != a1.id()) {
      ctx.Check(ctx.a.mov(d, a1), "mov addsubw_imm0");
    }
    return;
  }

  bool use_sub = is_sub;
  uint32_t mag = imm32;
  if (!IsArm64AddSubImm(imm32)) {
    use_sub = !is_sub;
    mag = static_cast<uint32_t>(0U - imm32);
  }

  if (mag <= 0xFFFU) {
    if (use_sub) {
      ctx.Check(ctx.a.sub(d, a1, mag), "sub imm32");
    } else {
      ctx.Check(ctx.a.add(d, a1, mag), "add imm32");
    }
  } else {
    if (use_sub) {
      ctx.Check(ctx.a.sub(d, a1, mag >> 12, asmjit::arm::lsl(12)), "sub imm32 lsl12");
    } else {
      ctx.Check(ctx.a.add(d, a1, mag >> 12, asmjit::arm::lsl(12)), "add imm32 lsl12");
    }
  }
}

void EmitSignedDivRem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
  asmjit::a64::Assembler& a = ctx.a;
  const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
  const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
  const asmjit::a64::GpX d = ctx.NonAliasingDst(inst.dst, a1, a2);

  const asmjit::Label not_zero = a.newLabel();
  const asmjit::Label compute = a.newLabel();
  const asmjit::Label done = a.newLabel();

  if (is_w) {
    // Guard `b32 == 0`: `DIV_W -> -1`, `REM_W -> sext32(a32)`.
    ctx.Check(a.cbnz(a2.w(), not_zero), "cbnz w_div");
    if (is_rem) {
      ctx.Check(a.sxtw(d, a1.w()), "sxtw remw_zero");
    } else {
      ctx.Check(a.movn(d, 0), "movn divw_zero");
    }
    ctx.Check(a.b(done), "b done");

    ctx.Check(a.bind(not_zero), "bind not_zero");
    // Guard `a32 == INT32_MIN && b32 == -1`: `DIV_W -> sext32(INT32_MIN)`, `REM_W -> 0`.
    ctx.Check(a.movz(d.w(), 0x8000, 16), "movz INT32_MIN");
    ctx.Check(a.cmp(a1.w(), d.w()), "cmp INT32_MIN");
    ctx.Check(a.b_ne(compute), "b.ne compute");
    ctx.Check(a.cmn(a2.w(), 1), "cmn -1");
    ctx.Check(a.b_ne(compute), "b.ne compute");
    if (is_rem) {
      ctx.Check(a.movz(d, 0), "movz remw_ovf");
    } else {
      ctx.Check(a.sxtw(d, d.w()), "sxtw divw_ovf");
    }
    ctx.Check(a.b(done), "b done");

    ctx.Check(a.bind(compute), "bind compute");
    ctx.Check(a.sdiv(d.w(), a1.w(), a2.w()), "sdiv w");
    if (is_rem) {
      ctx.Check(a.msub(d.w(), d.w(), a2.w(), a1.w()), "msub w");
    }
    ctx.Check(a.sxtw(d, d.w()), "sxtw w_result");
    ctx.Check(a.bind(done), "bind done");
  } else {
    // Guard `b64 == 0`: `DIV -> -1`, `REM -> a`.
    ctx.Check(a.cbnz(a2, not_zero), "cbnz div64");
    if (is_rem) {
      if (d.id() != a1.id()) {
        ctx.Check(a.mov(d, a1), "mov rem_zero");
      }
    } else {
      ctx.Check(a.movn(d, 0), "movn div_zero");
    }
    ctx.Check(a.b(done), "b done");

    ctx.Check(a.bind(not_zero), "bind not_zero");
    // Guard `a64 == INT64_MIN && b64 == -1`: `DIV -> INT64_MIN`, `REM -> 0`.
    ctx.Check(a.movz(d, 0x8000, 48), "movz INT64_MIN");
    ctx.Check(a.cmp(a1, d), "cmp INT64_MIN");
    ctx.Check(a.b_ne(compute), "b.ne compute");
    ctx.Check(a.cmn(a2, 1), "cmn -1");
    if (is_rem) {
      ctx.Check(a.b_ne(compute), "b.ne compute");
      ctx.Check(a.movz(d, 0), "movz rem_ovf");
      ctx.Check(a.b(done), "b done");
    } else {
      ctx.Check(a.b_eq(done), "b.eq div_ovf");
    }

    ctx.Check(a.bind(compute), "bind compute");
    ctx.Check(a.sdiv(d, a1, a2), "sdiv 64");
    if (is_rem) {
      ctx.Check(a.msub(d, d, a2, a1), "msub 64");
    }
    ctx.Check(a.bind(done), "bind done");
  }

  ctx.CommitDst(inst.dst, d);
}

void EmitUnsignedDivRem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
  asmjit::a64::Assembler& a = ctx.a;
  const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
  const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
  const asmjit::a64::GpX d = ctx.NonAliasingDst(inst.dst, a1, a2);

  const asmjit::Label not_zero = a.newLabel();
  const asmjit::Label done = a.newLabel();

  if (is_w) {
    ctx.Check(a.cbnz(a2.w(), not_zero), "cbnz udivw");
    if (is_rem) {
      ctx.Check(a.sxtw(d, a1.w()), "sxtw remuw_zero");
    } else {
      ctx.Check(a.movn(d, 0), "movn divuw_zero");
    }
    ctx.Check(a.b(done), "b done");

    ctx.Check(a.bind(not_zero), "bind not_zero");
    ctx.Check(a.udiv(d.w(), a1.w(), a2.w()), "udiv w");
    if (is_rem) {
      ctx.Check(a.msub(d.w(), d.w(), a2.w(), a1.w()), "msub uw");
    }
    ctx.Check(a.sxtw(d, d.w()), "sxtw uw_result");
    ctx.Check(a.bind(done), "bind done");
  } else {
    ctx.Check(a.cbnz(a2, not_zero), "cbnz udiv64");
    if (is_rem) {
      if (d.id() != a1.id()) {
        ctx.Check(a.mov(d, a1), "mov remu_zero");
      }
    } else {
      ctx.Check(a.movn(d, 0), "movn divu_zero");
    }
    ctx.Check(a.b(done), "b done");

    ctx.Check(a.bind(not_zero), "bind not_zero");
    ctx.Check(a.udiv(d, a1, a2), "udiv 64");
    if (is_rem) {
      ctx.Check(a.msub(d, d, a2, a1), "msub u64");
    }
    ctx.Check(a.bind(done), "bind done");
  }

  ctx.CommitDst(inst.dst, d);
}

// Emits `CLMUL` / `CLMUL_H` / `CLMUL_R` using ARMv8 `pmull` (4–6 instructions)
// when supported by the host CPU, or a counterless 3-register inline shift-xor
// loop (`d`, `x16`, `x17`) on baseline ARMv8-A hosts without crypto extensions.
void EmitArm64Clmul(EmitCtx& ctx, const IrInst& inst) {
  asmjit::a64::Assembler& a = ctx.a;
  const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
  const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
  const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);

  if (ctx.has_pmull) {
    ctx.Check(a.fmov(asmjit::a64::d0, a1), "fmov clmul a1");
    ctx.Check(a.fmov(asmjit::a64::d1, a2), "fmov clmul a2");
    ctx.Check(a.pmull(asmjit::a64::v0.q(), asmjit::a64::v0.d(), asmjit::a64::v1.d()),
              "pmull clmul");

    if (inst.op == IrOp::CLMUL) {
      ctx.Check(a.umov(d, asmjit::a64::v0.d(0)), "umov clmul lo");
    } else if (inst.op == IrOp::CLMUL_H) {
      ctx.Check(a.umov(d, asmjit::a64::v0.d(1)), "umov clmul hi");
    } else {
      // `clmulr(a, b)` equals bits `[126:63]` of the 128-bit product `hi:lo`.
      ctx.Check(a.umov(asmjit::a64::x16, asmjit::a64::v0.d(0)), "umov clmulr lo");
      ctx.Check(a.umov(asmjit::a64::x17, asmjit::a64::v0.d(1)), "umov clmulr hi");
      ctx.Check(a.extr(d, asmjit::a64::x17, asmjit::a64::x16, 63), "extr clmulr");
    }
    ctx.CommitDst(inst.dst, d);
    return;
  }

  // Scalar fallback: move operands into scratch `x16`/`x17` (`d` is marked
  // `early_clobber_dst` so it never aliases `a1`/`a2` or `x16`/`x17`).
  if (a1.id() != asmjit::a64::x16.id()) {
    ctx.Check(a.mov(asmjit::a64::x16, a1), "mov clmul scalar a1");
  }
  if (a2.id() != asmjit::a64::x17.id()) {
    ctx.Check(a.mov(asmjit::a64::x17, a2), "mov clmul scalar a2");
  }

  const asmjit::Label loop = a.newLabel();
  const asmjit::Label skip = a.newLabel();
  const asmjit::Label done = a.newLabel();

  ctx.Check(a.movz(d, 0), "movz clmul acc");
  ctx.Check(a.cbz(asmjit::a64::x17, done), "cbz clmul b==0");

  if (inst.op == IrOp::CLMUL) {
    ctx.Check(a.bind(loop), "bind clmul loop");
    ctx.Check(a.tbz(asmjit::a64::x17, 0, skip), "tbz clmul bit0");
    ctx.Check(a.eor(d, d, asmjit::a64::x16), "eor clmul");
    ctx.Check(a.bind(skip), "bind clmul skip");
    ctx.Check(a.lsl(asmjit::a64::x16, asmjit::a64::x16, 1), "lsl clmul a");
    ctx.Check(a.lsr(asmjit::a64::x17, asmjit::a64::x17, 1), "lsr clmul b");
    ctx.Check(a.cbnz(asmjit::a64::x17, loop), "cbnz clmul loop");
  } else {
    // Iterate MSB-to-LSB of `b`: `CLMUL_R` starts with `a >> 0`, whereas
    // `CLMUL_H` pre-shifts `a >> 1` so bit 63 contributes `a >> 1` and bit 0
    // contributes `0`.
    if (inst.op == IrOp::CLMUL_H) {
      ctx.Check(a.lsr(asmjit::a64::x16, asmjit::a64::x16, 1), "lsr clmulh pre");
    }
    ctx.Check(a.bind(loop), "bind clmulhr loop");
    ctx.Check(a.tbz(asmjit::a64::x17, 63, skip), "tbz clmulhr bit63");
    ctx.Check(a.eor(d, d, asmjit::a64::x16), "eor clmulhr");
    ctx.Check(a.bind(skip), "bind clmulhr skip");
    ctx.Check(a.lsr(asmjit::a64::x16, asmjit::a64::x16, 1), "lsr clmulhr a");
    ctx.Check(a.lsl(asmjit::a64::x17, asmjit::a64::x17, 1), "lsl clmulhr b");
    ctx.Check(a.cbnz(asmjit::a64::x17, loop), "cbnz clmulhr loop");
  }

  ctx.Check(a.bind(done), "bind clmul done");
  ctx.CommitDst(inst.dst, d);
}

}  // namespace

// Emits `cmp reg, #val` (when `val` is encodable, including `0`) or
// `cmn reg, #-val` (for negative encodable values `-4095..-1` or shifted).
void EmitCmpImm64(EmitCtx& ctx, const asmjit::a64::GpX& reg, uint64_t val) {
  if (IsArm64AddSubImm(val)) {
    if (val <= 0xFFFULL) {
      ctx.Check(ctx.a.cmp(reg, val), "cmp imm64");
    } else {
      // `cmp reg, #imm, lsl #12` is architectural alias for `subs xzr, reg, #imm, lsl #12`.
      ctx.Check(ctx.a.subs(asmjit::a64::xzr, reg, val >> 12, asmjit::arm::lsl(12)),
                "cmp imm64 lsl12");
    }
    return;
  }

  // `val != 0` is guaranteed because `0` passes `IsArm64AddSubImm(0)` above,
  // so `cmn reg, #neg` sets identical N/Z/C/V flags to `cmp reg, #val`.
  const uint64_t neg = 0ULL - val;
  if (neg <= 0xFFFULL) {
    ctx.Check(ctx.a.cmn(reg, neg), "cmn imm64");
  } else {
    // `cmn reg, #imm, lsl #12` is architectural alias for `adds xzr, reg, #imm, lsl #12`.
    ctx.Check(ctx.a.adds(asmjit::a64::xzr, reg, neg >> 12, asmjit::arm::lsl(12)),
              "cmn imm64 lsl12");
  }
}

void EmitAddSubImm64(EmitCtx& ctx, const asmjit::a64::GpX& d, const asmjit::a64::GpX& a1,
                     bool is_sub, uint64_t val) {
  if (val == 0ULL) {
    if (d.id() != a1.id()) {
      ctx.Check(ctx.a.mov(d, a1), "mov addsub_imm0");
    }
    return;
  }

  bool use_sub = is_sub;
  uint64_t mag = val;
  if (!IsArm64AddSubImm(val)) {
    use_sub = !is_sub;
    mag = 0ULL - val;
  }

  if (mag <= 0xFFFULL) {
    if (use_sub) {
      ctx.Check(ctx.a.sub(d, a1, mag), "sub imm64");
    } else {
      ctx.Check(ctx.a.add(d, a1, mag), "add imm64");
    }
  } else {
    if (use_sub) {
      ctx.Check(ctx.a.sub(d, a1, mag >> 12, asmjit::arm::lsl(12)), "sub imm64 lsl12");
    } else {
      ctx.Check(ctx.a.add(d, a1, mag >> 12, asmjit::arm::lsl(12)), "add imm64 lsl12");
    }
  }
}

// Lowers 64-bit and 32-bit `W`-variant integer ALU, shifted-add fusion,
// immediate/variable shifts & rotates, high-half multiplies, and exact RISC-V
// signed/unsigned `DIV`/`REM` ops.
void EmitAluAndShiftInst(EmitCtx& ctx, size_t idx, const IrInst& inst, FoldSlot fold) {
  asmjit::a64::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::ADD:
    case IrOp::SUB:
    case IrOp::MUL:
    case IrOp::MUL_H:
    case IrOp::MUL_HU:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
    case IrOp::ROL:
    case IrOp::ROR: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);

      // Fused shifted-add (`Zba` `sh{1,2,3}add[.uw]` and scaled RV64I indexing).
      if (inst.op == IrOp::ADD && ctx.folding.shifted_add[idx].shift != 0U) {
        const ShiftedAddFusion& f = ctx.folding.shifted_add[idx];
        const asmjit::a64::GpX base_reg = ctx.ReadTemp(f.base, asmjit::a64::x16);
        const asmjit::a64::GpX scaled_reg = ctx.ReadTemp(f.scaled, asmjit::a64::x17);
        ctx.Check(a.add(d, base_reg, scaled_reg, asmjit::arm::lsl(f.shift)), "add shifted");
        ctx.CommitDst(inst.dst, d);
        return;
      }

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const uint64_t imm_val = ctx.folding.const_val[imm_temp];
        const asmjit::a64::GpX a1 = ctx.ReadTemp(var_temp, asmjit::a64::x16);

        switch (inst.op) {
          case IrOp::ADD:
            EmitAddSubImm64(ctx, d, a1, /*is_sub=*/false, imm_val);
            break;
          case IrOp::SUB:
            EmitAddSubImm64(ctx, d, a1, /*is_sub=*/true, imm_val);
            break;
          case IrOp::AND:
            ctx.Check(a.and_(d, a1, imm_val), "and imm");
            break;
          case IrOp::OR:
            ctx.Check(a.orr(d, a1, imm_val), "orr imm");
            break;
          case IrOp::XOR:
            ctx.Check(a.eor(d, a1, imm_val), "eor imm");
            break;
          case IrOp::SHL:
          case IrOp::SHR_U:
          case IrOp::SHR_S:
          case IrOp::ROL:
          case IrOp::ROR: {
            const uint32_t shamt = static_cast<uint32_t>(imm_val & 63ULL);
            const uint32_t ror_amt = (inst.op == IrOp::ROL) ? ((64U - shamt) & 63U) : shamt;
            if (shamt == 0U) {
              if (d.id() != a1.id()) {
                ctx.Check(a.mov(d, a1), "mov shift0");
              }
            } else if (inst.op == IrOp::SHL) {
              ctx.Check(a.lsl(d, a1, shamt), "lsl imm");
            } else if (inst.op == IrOp::SHR_U) {
              ctx.Check(a.lsr(d, a1, shamt), "lsr imm");
            } else if (inst.op == IrOp::SHR_S) {
              ctx.Check(a.asr(d, a1, shamt), "asr imm");
            } else {
              ctx.Check(a.ror(d, a1, ror_amt), "ror imm");
            }
            break;
          }
          default:
            break;
        }
        ctx.CommitDst(inst.dst, d);
        return;
      }

      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      switch (inst.op) {
        case IrOp::ADD:
          ctx.Check(a.add(d, a1, a2), "add");
          break;
        case IrOp::SUB:
          ctx.Check(a.sub(d, a1, a2), "sub");
          break;
        case IrOp::MUL:
          ctx.Check(a.mul(d, a1, a2), "mul");
          break;
        case IrOp::MUL_H:
          ctx.Check(a.smulh(d, a1, a2), "smulh");
          break;
        case IrOp::MUL_HU:
          ctx.Check(a.umulh(d, a1, a2), "umulh");
          break;
        case IrOp::AND:
          ctx.Check(a.and_(d, a1, a2), "and");
          break;
        case IrOp::OR:
          ctx.Check(a.orr(d, a1, a2), "orr");
          break;
        case IrOp::XOR:
          ctx.Check(a.eor(d, a1, a2), "eor");
          break;
        case IrOp::SHL:
          ctx.Check(a.lsl(d, a1, a2), "lsl");
          break;
        case IrOp::SHR_U:
          ctx.Check(a.lsr(d, a1, a2), "lsr");
          break;
        case IrOp::SHR_S:
          ctx.Check(a.asr(d, a1, a2), "asr");
          break;
        case IrOp::ROR:
          ctx.Check(a.ror(d, a1, a2), "ror");
          break;
        case IrOp::ROL:
          // `rotl64(a, b) == rotr64(a, (-b) & 63)`. `x17` never aliases `a1`.
          ctx.Check(a.neg(asmjit::a64::x17, a2), "neg rol");
          ctx.Check(a.ror(d, a1, asmjit::a64::x17), "ror rol");
          break;
        default:
          break;
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::MUL_HSU: {
      // `high64(int64(a) * uint64(b)) == umulh(a, b) - ((int64(a) < 0) ? b : 0)`.
      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
      ctx.Check(a.umulh(asmjit::a64::x28, a1, a2), "umulh mulhsu");
      ctx.Check(a.asr(asmjit::a64::x16, a1, 63), "asr sign_mask");
      ctx.Check(a.and_(asmjit::a64::x16, asmjit::a64::x16, a2), "and sign_corr");
      ctx.Check(a.sub(d, asmjit::a64::x28, asmjit::a64::x16), "sub mulhsu");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::DIV:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
      return;
    case IrOp::REM:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
      return;
    case IrOp::DIV_W:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
      return;
    case IrOp::REM_W:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
      return;
    case IrOp::DIV_U:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
      return;
    case IrOp::REM_U:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
      return;
    case IrOp::DIV_UW:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
      return;
    case IrOp::REM_UW:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
      return;

    case IrOp::ADD_W:
    case IrOp::SUB_W:
    case IrOp::MUL_W:
    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
    case IrOp::ROL_W:
    case IrOp::ROR_W: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
      const bool zext_only = ctx.folding.zext32_w_op[idx] != 0U;

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const uint64_t imm_val = ctx.folding.const_val[imm_temp];
        const asmjit::a64::GpX a1 = ctx.ReadTemp(var_temp, asmjit::a64::x16);

        switch (inst.op) {
          case IrOp::ADD_W:
            EmitAddSubImm32(ctx, d.w(), a1.w(), /*is_sub=*/false, imm_val);
            if (!zext_only) {
              ctx.Check(a.sxtw(d, d.w()), "sxtw");
            }
            break;
          case IrOp::SUB_W:
            EmitAddSubImm32(ctx, d.w(), a1.w(), /*is_sub=*/true, imm_val);
            if (!zext_only) {
              ctx.Check(a.sxtw(d, d.w()), "sxtw");
            }
            break;
          case IrOp::SHL_W:
          case IrOp::SHR_UW:
          case IrOp::SHR_SW:
          case IrOp::ROL_W:
          case IrOp::ROR_W: {
            const uint32_t shamt = static_cast<uint32_t>(imm_val & 31ULL);
            const uint32_t ror_amt = (inst.op == IrOp::ROL_W) ? ((32U - shamt) & 31U) : shamt;
            if (shamt == 0U) {
              if (zext_only) {
                ctx.Check(a.mov(d.w(), a1.w()), "zext32 shiftw0");
              } else {
                ctx.Check(a.sxtw(d, a1.w()), "sxtw shiftw0");
              }
            } else {
              if (inst.op == IrOp::SHL_W) {
                ctx.Check(a.lsl(d.w(), a1.w(), shamt), "lslw imm");
              } else if (inst.op == IrOp::SHR_UW) {
                ctx.Check(a.lsr(d.w(), a1.w(), shamt), "lsrw imm");
              } else if (inst.op == IrOp::SHR_SW) {
                ctx.Check(a.asr(d.w(), a1.w(), shamt), "asrw imm");
              } else {
                ctx.Check(a.ror(d.w(), a1.w(), ror_amt), "rorw imm");
              }
              if (!zext_only) {
                ctx.Check(a.sxtw(d, d.w()), "sxtw");
              }
            }
            break;
          }
          default:
            break;
        }
        ctx.CommitDst(inst.dst, d);
        return;
      }

      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      switch (inst.op) {
        case IrOp::ADD_W:
          ctx.Check(a.add(d.w(), a1.w(), a2.w()), "addw");
          break;
        case IrOp::SUB_W:
          ctx.Check(a.sub(d.w(), a1.w(), a2.w()), "subw");
          break;
        case IrOp::MUL_W:
          ctx.Check(a.mul(d.w(), a1.w(), a2.w()), "mulw");
          break;
        case IrOp::SHL_W:
          ctx.Check(a.lsl(d.w(), a1.w(), a2.w()), "lslw");
          break;
        case IrOp::SHR_UW:
          ctx.Check(a.lsr(d.w(), a1.w(), a2.w()), "lsrw");
          break;
        case IrOp::SHR_SW:
          ctx.Check(a.asr(d.w(), a1.w(), a2.w()), "asrw");
          break;
        case IrOp::ROR_W:
          ctx.Check(a.ror(d.w(), a1.w(), a2.w()), "rorw");
          break;
        case IrOp::ROL_W:
          ctx.Check(a.neg(asmjit::a64::w17, a2.w()), "neg rolw");
          ctx.Check(a.ror(d.w(), a1.w(), asmjit::a64::w17), "ror rolw");
          break;
        default:
          break;
      }
      if (!zext_only) {
        ctx.Check(a.sxtw(d, d.w()), "sxtw");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    default:
      return;
  }
}

// Lowers sign/zero width extensions (`SEXT*`/`ZEXT*`), RV64 `Zbb`/`Zbc`
// bit-manipulation ops (`ANDN`/`ORN`/`XNOR`, `MIN*`/`MAX*`, `CLZ*`/`CTZ*`,
// `CPOP*`, `REV8`, `ORC_B`, `CLMUL*`), and `Zicond` conditional-zero ops.
void EmitBitmanipAndExtInst(EmitCtx& ctx, size_t idx, const IrInst& inst, FoldSlot fold) {
  asmjit::a64::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::SEXT8: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.sxtb(d, s.w()), "sxtb");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::SEXT16: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.sxth(d, s.w()), "sxth");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ZEXT16: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.uxth(d.w(), s.w()), "uxth");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::SEXT32: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.sxtw(d, s.w()), "sxtw");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ZEXT32: {
      if (ctx.folding.elided_zext32[idx] != 0U) {
        // Producer 32-bit `*_W` op already zero-extended bits `[63:32]` in
        // hardware; treat as a pure `MOV` (0 instructions when registers match).
        const TempLocation& dst_loc = ctx.regalloc.locations[inst.dst];
        const TempLocation& src_loc = ctx.regalloc.locations[inst.src1];
        if (!dst_loc.is_spilled && !src_loc.is_spilled) {
          if (dst_loc.reg != src_loc.reg) {
            ctx.Check(a.mov(asmjit::a64::x(dst_loc.reg), asmjit::a64::x(src_loc.reg)),
                      "mov elided zext32");
          }
        } else if (!dst_loc.is_spilled && src_loc.is_spilled) {
          ctx.LoadSpill(asmjit::a64::x(dst_loc.reg), src_loc.spill_offset);
        } else if (dst_loc.is_spilled && !src_loc.is_spilled) {
          ctx.StoreSpill(asmjit::a64::x(src_loc.reg), dst_loc.spill_offset);
        } else {
          ctx.LoadSpill(asmjit::a64::x16, src_loc.spill_offset);
          ctx.StoreSpill(asmjit::a64::x16, dst_loc.spill_offset);
        }
        return;
      }
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.mov(d.w(), s.w()), "zext32");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ANDN:
    case IrOp::ORN:
    case IrOp::XNOR: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      if (inst.op == IrOp::ANDN) {
        ctx.Check(a.bic(d, a1, a2), "bic");
      } else if (inst.op == IrOp::ORN) {
        ctx.Check(a.orn(d, a1, a2), "orn");
      } else {
        ctx.Check(a.eon(d, a1, a2), "eon");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::MIN:
    case IrOp::MIN_U:
    case IrOp::MAX:
    case IrOp::MAX_U: {
      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
      asmjit::arm::CondCode cc = asmjit::arm::CondCode::kLT;
      if (inst.op == IrOp::MIN_U) {
        cc = asmjit::arm::CondCode::kLO;
      } else if (inst.op == IrOp::MAX) {
        cc = asmjit::arm::CondCode::kGT;
      } else if (inst.op == IrOp::MAX_U) {
        cc = asmjit::arm::CondCode::kHI;
      }
      ctx.Check(a.cmp(a1, a2), "cmp minmax");
      ctx.Check(a.csel(d, a1, a2, cc), "csel minmax");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CLZ: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.clz(d, s), "clz");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CLZ_W: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.clz(d.w(), s.w()), "clzw");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CTZ: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rbit(d, s), "rbit ctz");
      ctx.Check(a.clz(d, d), "clz ctz");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CTZ_W: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rbit(d.w(), s.w()), "rbit ctzw");
      ctx.Check(a.clz(d.w(), d.w()), "clz ctzw");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CPOP:
    case IrOp::CPOP_W: {
      // Baseline ARMv8-A NEON `cnt` + `addv` computes 64-bit or zero-extended
      // 32-bit population count in 4 instructions using caller-saved `v0`.
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      if (inst.op == IrOp::CPOP) {
        ctx.Check(a.fmov(asmjit::a64::d0, s), "fmov cpop");
      } else {
        ctx.Check(a.fmov(asmjit::a64::s0, s.w()), "fmov cpopw");
      }
      ctx.Check(a.cnt(asmjit::a64::v0.b8(), asmjit::a64::v0.b8()), "cnt cpop");
      ctx.Check(a.addv(asmjit::a64::b0, asmjit::a64::v0.b8()), "addv cpop");
      ctx.Check(a.umov(d.w(), asmjit::a64::v0.b(0)), "umov cpop");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::REV8: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rev(d, s), "rev8");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::REV16: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rev16(d, s), "rev16");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::REV32: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rev32(d, s), "rev32");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::RBIT: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rbit(d, s), "rbit");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::RBIT_W: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.rbit(d.w(), s.w()), "rbitw");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::NZCV_ADD:
    case IrOp::NZCV_SUB:
    case IrOp::NZCV_ADD_W:
    case IrOp::NZCV_SUB_W: {
      // Native 2-instruction ARM64 lowering: set host NZCV with `adds`/`subs`
      // discarding the result into `xzr`/`wzr`, then read NZCV `[31:28]`.
      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      if (fold == FoldSlot::SRC2) {
        const uint64_t imm_val = ctx.folding.const_val[inst.src2];
        switch (inst.op) {
          case IrOp::NZCV_ADD:
            ctx.Check(a.adds(asmjit::a64::xzr, a1, imm_val), "adds nzcv imm");
            break;
          case IrOp::NZCV_SUB:
            ctx.Check(a.subs(asmjit::a64::xzr, a1, imm_val), "subs nzcv imm");
            break;
          case IrOp::NZCV_ADD_W:
            ctx.Check(a.adds(asmjit::a64::wzr, a1.w(), static_cast<uint32_t>(imm_val)),
                      "addsw nzcv imm");
            break;
          case IrOp::NZCV_SUB_W:
            ctx.Check(a.subs(asmjit::a64::wzr, a1.w(), static_cast<uint32_t>(imm_val)),
                      "subsw nzcv imm");
            break;
          default:
            break;
        }
      } else {
        const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
        switch (inst.op) {
          case IrOp::NZCV_ADD:
            ctx.Check(a.adds(asmjit::a64::xzr, a1, a2), "adds nzcv");
            break;
          case IrOp::NZCV_SUB:
            ctx.Check(a.subs(asmjit::a64::xzr, a1, a2), "subs nzcv");
            break;
          case IrOp::NZCV_ADD_W:
            ctx.Check(a.adds(asmjit::a64::wzr, a1.w(), a2.w()), "addsw nzcv");
            break;
          case IrOp::NZCV_SUB_W:
            ctx.Check(a.subs(asmjit::a64::wzr, a1.w(), a2.w()), "subsw nzcv");
            break;
          default:
            break;
        }
      }
      ctx.Check(a.mrs(d, asmjit::a64::Predicate::SysReg::kNZCV), "mrs nzcv");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ORC_B: {
      // Baseline ARMv8-A NEON `cmtst v0.8b, v0.8b, v0.8b` tests `(b & b) != 0`
      // per byte, producing exact `0xFF` / `0x00` lanes in 3 instructions.
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.fmov(asmjit::a64::d0, s), "fmov orcb");
      ctx.Check(a.cmtst(asmjit::a64::v0.b8(), asmjit::a64::v0.b8(), asmjit::a64::v0.b8()),
                "cmtst orcb");
      ctx.Check(a.fmov(d, asmjit::a64::d0), "fmov orcb out");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CLMUL:
    case IrOp::CLMUL_H:
    case IrOp::CLMUL_R:
      EmitArm64Clmul(ctx, inst);
      return;

    case IrOp::CZERO_EQZ:
    case IrOp::CZERO_NEZ: {
      // Branchless 2-instruction ARM64 lowering: `cmp a2, #0; csel d, xzr, a1, eq/ne`.
      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.cmp(a2, 0), "cmp czero");
      const asmjit::arm::CondCode cc =
          (inst.op == IrOp::CZERO_EQZ) ? asmjit::arm::CondCode::kEQ : asmjit::arm::CondCode::kNE;
      ctx.Check(a.csel(d, asmjit::a64::xzr, a1, cc), "csel czero");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    default:
      return;
  }
}

}  // namespace prism::arm64_detail
