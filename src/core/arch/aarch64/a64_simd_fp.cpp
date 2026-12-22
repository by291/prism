// =============================================================================
// core/arch/aarch64/a64_simd_fp.cpp — AArch64 Scalar & Vector FP Execution Helpers
// =============================================================================
//
// Implements ARMv8.0-A scalar floating-point (`A64FpGroup`) execution, vector
// floating-point sub-dispatch helpers invoked from `a64_simd_int.cpp`, and the
// `HelperA64FpExec` C-ABI entry point.
// =============================================================================

#include "core/arch/aarch64/a64_simd_helpers.hpp"
#include "core/arch/aarch64/a64_simd_internal.hpp"

#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_fp_helpers.hpp"

namespace prism {
namespace a64_simd_detail {

// -----------------------------------------------------------------------------
// Scalar FP execution (`A64FpGroup`)
// -----------------------------------------------------------------------------

void ExecA64FpGroup(CpuState* cpu, A64FpGroup group, uint32_t insn, uint64_t pc,
                    uint64_t insns) noexcept {
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t ftype = static_cast<uint8_t>((insn >> 22) & 3U);  // 0=f32, 1=f64, 3=f16

  switch (group) {
    case A64FpGroup::DATA_PROC_1: {
      const uint8_t opc = static_cast<uint8_t>((insn >> 15) & 0x3FU);
      if (ftype == 0U) {
        const uint32_t a = static_cast<uint32_t>(cpu->vreg_lo[rn]);
        switch (opc) {
          case 0x00U:  // FMOV S
            WriteScalarF32(cpu, rd, a);
            break;
          case 0x01U:  // FABS S
            WriteScalarF32(cpu, rd, a & 0x7FFF'FFFFU);
            break;
          case 0x02U:  // FNEG S
            WriteScalarF32(cpu, rd, a ^ 0x8000'0000U);
            break;
          case 0x03U:  // FSQRT S
            WriteScalarF32(cpu, rd, A64F32Sqrt(a, st));
            break;
          case 0x05U:  // FCVT D, S
            WriteScalarF64(cpu, rd, A64F32ToF64(a, st));
            break;
          case 0x07U:  // FCVT H, S
            WriteScalarF16(cpu, rd, A64F32ToF16(a, st));
            break;
          case 0x08U:  // FRINTN S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, A64FpRoundMode::TIE_EVEN, false, st));
            break;
          case 0x09U:  // FRINTP S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, A64FpRoundMode::POS_INF, false, st));
            break;
          case 0x0AU:  // FRINTM S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, A64FpRoundMode::NEG_INF, false, st));
            break;
          case 0x0BU:  // FRINTZ S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, A64FpRoundMode::ZERO, false, st));
            break;
          case 0x0CU:  // FRINTA S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, A64FpRoundMode::TIE_AWAY, false, st));
            break;
          case 0x0EU:  // FRINTX S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, st.RoundMode(), true, st));
            break;
          case 0x0FU:  // FRINTI S
            WriteScalarF32(cpu, rd, A64F32RoundToInt(a, st.RoundMode(), false, st));
            break;
          default:
            TrapUnknownFpSimd(cpu, pc, insns);
            return;
        }
      } else if (ftype == 1U) {
        const uint64_t a = cpu->vreg_lo[rn];
        switch (opc) {
          case 0x00U:  // FMOV D
            WriteScalarF64(cpu, rd, a);
            break;
          case 0x01U:  // FABS D
            WriteScalarF64(cpu, rd, a & 0x7FFF'FFFF'FFFF'FFFFULL);
            break;
          case 0x02U:  // FNEG D
            WriteScalarF64(cpu, rd, a ^ 0x8000'0000'0000'0000ULL);
            break;
          case 0x03U:  // FSQRT D
            WriteScalarF64(cpu, rd, A64F64Sqrt(a, st));
            break;
          case 0x04U:  // FCVT S, D
            WriteScalarF32(cpu, rd, A64F64ToF32(a, st));
            break;
          case 0x07U:  // FCVT H, D
            WriteScalarF16(cpu, rd, A64F64ToF16(a, st));
            break;
          case 0x08U:  // FRINTN D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, A64FpRoundMode::TIE_EVEN, false, st));
            break;
          case 0x09U:  // FRINTP D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, A64FpRoundMode::POS_INF, false, st));
            break;
          case 0x0AU:  // FRINTM D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, A64FpRoundMode::NEG_INF, false, st));
            break;
          case 0x0BU:  // FRINTZ D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, A64FpRoundMode::ZERO, false, st));
            break;
          case 0x0CU:  // FRINTA D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, A64FpRoundMode::TIE_AWAY, false, st));
            break;
          case 0x0EU:  // FRINTX D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, st.RoundMode(), true, st));
            break;
          case 0x0FU:  // FRINTI D
            WriteScalarF64(cpu, rd, A64F64RoundToInt(a, st.RoundMode(), false, st));
            break;
          default:
            TrapUnknownFpSimd(cpu, pc, insns);
            return;
        }
      } else if (ftype == 3U) {
        const uint16_t a = static_cast<uint16_t>(cpu->vreg_lo[rn]);
        if (opc == 0x04U) {
          WriteScalarF32(cpu, rd, A64F16ToF32(a, st));
        } else if (opc == 0x05U) {
          WriteScalarF64(cpu, rd, A64F16ToF64(a, st));
        } else {
          TrapUnknownFpSimd(cpu, pc, insns);
          return;
        }
      } else {
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
      }
      break;
    }

    case A64FpGroup::DATA_PROC_2: {
      const uint8_t opc = static_cast<uint8_t>((insn >> 12) & 0xFU);
      if (ftype == 0U) {
        const uint32_t a = static_cast<uint32_t>(cpu->vreg_lo[rn]);
        const uint32_t b = static_cast<uint32_t>(cpu->vreg_lo[rm]);
        uint32_t res = 0U;
        switch (opc) {
          case 0U:
            res = A64F32Mul(a, b, st);
            break;
          case 1U:
            res = A64F32Div(a, b, st);
            break;
          case 2U:
            res = A64F32Add(a, b, st);
            break;
          case 3U:
            res = A64F32Sub(a, b, st);
            break;
          case 4U:
            res = A64F32Max(a, b, st);
            break;
          case 5U:
            res = A64F32Min(a, b, st);
            break;
          case 6U:
            res = A64F32MaxNm(a, b, st);
            break;
          case 7U:
            res = A64F32MinNm(a, b, st);
            break;
          case 8U:  // FNMUL
            res = A64F32Mul(a, b, st) ^ 0x8000'0000U;
            break;
          default:
            TrapUnknownFpSimd(cpu, pc, insns);
            return;
        }
        WriteScalarF32(cpu, rd, res);
      } else if (ftype == 1U) {
        const uint64_t a = cpu->vreg_lo[rn];
        const uint64_t b = cpu->vreg_lo[rm];
        uint64_t res = 0ULL;
        switch (opc) {
          case 0U:
            res = A64F64Mul(a, b, st);
            break;
          case 1U:
            res = A64F64Div(a, b, st);
            break;
          case 2U:
            res = A64F64Add(a, b, st);
            break;
          case 3U:
            res = A64F64Sub(a, b, st);
            break;
          case 4U:
            res = A64F64Max(a, b, st);
            break;
          case 5U:
            res = A64F64Min(a, b, st);
            break;
          case 6U:
            res = A64F64MaxNm(a, b, st);
            break;
          case 7U:
            res = A64F64MinNm(a, b, st);
            break;
          case 8U:
            res = A64F64Mul(a, b, st) ^ 0x8000'0000'0000'0000ULL;
            break;
          default:
            TrapUnknownFpSimd(cpu, pc, insns);
            return;
        }
        WriteScalarF64(cpu, rd, res);
      } else {
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
      }
      break;
    }

    case A64FpGroup::DATA_PROC_3: {
      const uint8_t ra = static_cast<uint8_t>((insn >> 10) & 0x1FU);
      const bool o1 = ((insn >> 21) & 1U) != 0U;
      const bool o0 = ((insn >> 15) & 1U) != 0U;
      if (ftype == 0U) {
        uint32_t a = static_cast<uint32_t>(cpu->vreg_lo[rn]);
        const uint32_t b = static_cast<uint32_t>(cpu->vreg_lo[rm]);
        uint32_t c = static_cast<uint32_t>(cpu->vreg_lo[ra]);
        if (o1) {
          c ^= 0x8000'0000U;
        }
        if (o1 != o0) {
          a ^= 0x8000'0000U;
        }
        WriteScalarF32(cpu, rd, A64F32Fma(a, b, c, st));
      } else if (ftype == 1U) {
        uint64_t a = cpu->vreg_lo[rn];
        const uint64_t b = cpu->vreg_lo[rm];
        uint64_t c = cpu->vreg_lo[ra];
        if (o1) {
          c ^= 0x8000'0000'0000'0000ULL;
        }
        if (o1 != o0) {
          a ^= 0x8000'0000'0000'0000ULL;
        }
        WriteScalarF64(cpu, rd, A64F64Fma(a, b, c, st));
      } else {
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
      }
      break;
    }

    case A64FpGroup::COMPARE: {
      // Distinguishes `FCMP/FCMPE` (`bits [13:10] == 0b1000`) from `FCCMP/FCCMPE` (`bits [11:10] ==
      // 0b01`).
      const bool is_cond = ((insn >> 10) & 3U) == 1U;
      if (is_cond) {
        const auto cond = static_cast<A64Cond>((insn >> 12) & 0xFU);
        const bool sig = ((insn >> 4) & 1U) != 0U;
        const uint64_t nzcv_imm = static_cast<uint64_t>(insn & 0xFU) << 28;
        if (EvalA64Cond(cond, A64Nzcv(*cpu))) {
          A64Nzcv(*cpu) = (ftype == 0U)
                              ? A64F32CompareNzcv(static_cast<uint32_t>(cpu->vreg_lo[rn]),
                                                  static_cast<uint32_t>(cpu->vreg_lo[rm]), sig, st)
                              : A64F64CompareNzcv(cpu->vreg_lo[rn], cpu->vreg_lo[rm], sig, st);
        } else {
          A64Nzcv(*cpu) = nzcv_imm;
        }
      } else {
        const uint8_t op2 = static_cast<uint8_t>(insn & 0x1FU);
        const bool zero_rhs = (op2 & 0x8U) != 0U;
        const bool sig = (op2 & 0x10U) != 0U;
        if (ftype == 0U) {
          const uint32_t rhs = zero_rhs ? 0U : static_cast<uint32_t>(cpu->vreg_lo[rm]);
          A64Nzcv(*cpu) = A64F32CompareNzcv(static_cast<uint32_t>(cpu->vreg_lo[rn]), rhs, sig, st);
        } else {
          const uint64_t rhs = zero_rhs ? 0ULL : cpu->vreg_lo[rm];
          A64Nzcv(*cpu) = A64F64CompareNzcv(cpu->vreg_lo[rn], rhs, sig, st);
        }
      }
      break;
    }

    case A64FpGroup::COND_SEL: {
      const auto cond = static_cast<A64Cond>((insn >> 12) & 0xFU);
      const uint8_t src = EvalA64Cond(cond, A64Nzcv(*cpu)) ? rn : rm;
      if (ftype == 0U) {
        WriteScalarF32(cpu, rd, static_cast<uint32_t>(cpu->vreg_lo[src]));
      } else {
        WriteScalarF64(cpu, rd, cpu->vreg_lo[src]);
      }
      break;
    }

    case A64FpGroup::IMM: {
      const uint8_t imm8 = static_cast<uint8_t>((insn >> 13) & 0xFFU);
      if (ftype == 0U) {
        WriteScalarF32(cpu, rd, VfpExpandImm32(imm8));
      } else {
        WriteScalarF64(cpu, rd, VfpExpandImm64(imm8));
      }
      break;
    }

    case A64FpGroup::INT_CVT: {
      const bool sf = ((insn >> 31) & 1U) != 0U;
      const bool is_fixed = ((insn >> 21) & 1U) == 0U;
      const uint8_t rmode = static_cast<uint8_t>((insn >> 19) & 3U);
      const uint8_t opcode = static_cast<uint8_t>((insn >> 16) & 7U);
      const uint8_t scale = static_cast<uint8_t>((insn >> 10) & 0x3FU);
      const uint8_t fbits = is_fixed ? static_cast<uint8_t>(64U - scale) : 0U;

      // `FMOV` between GPR and FP/Vreg (`!is_fixed && opcode in {6, 7}`).
      if (!is_fixed && (opcode == 6U || opcode == 7U)) {
        if (opcode == 6U) {
          // FP -> GPR (`FMOV Wd/Xd, Sn/Dn` or `FMOV Xd, Vn.D[1]` when `ftype == 2 && rmode == 1`).
          uint64_t val = 0ULL;
          if (ftype == 2U && rmode == 1U) {
            val = cpu->vreg_hi[rn];
          } else if (sf) {
            val = cpu->vreg_lo[rn];
          } else {
            val = static_cast<uint32_t>(cpu->vreg_lo[rn]);
          }
          if (rd < 31U) {
            cpu->gpr[rd] = val;
          }
        } else {
          // GPR -> FP (`FMOV Sd/Dd, Wn/Xn` or `FMOV Vd.D[1], Xn`).
          const uint64_t val = (rn < 31U) ? cpu->gpr[rn] : 0ULL;
          if (ftype == 2U && rmode == 1U) {
            cpu->vreg_hi[rd] = val;
          } else if (ftype == 0U) {
            WriteScalarF32(cpu, rd, static_cast<uint32_t>(val));
          } else {
            WriteScalarF64(cpu, rd, val);
          }
        }
        break;
      }

      if (opcode == 2U || opcode == 3U) {
        // `SCVTF` (`opcode == 2`) / `UCVTF` (`opcode == 3`): GPR -> FP.
        const bool is_signed = (opcode == 2U);
        const uint64_t val = (rn < 31U) ? cpu->gpr[rn] : 0ULL;
        if (ftype == 0U) {
          WriteScalarF32(cpu, rd, A64IntToF32(val, is_signed, sf, fbits, st));
        } else {
          WriteScalarF64(cpu, rd, A64IntToF64(val, is_signed, sf, fbits, st));
        }
        break;
      }

      if (opcode == 0U || opcode == 1U || opcode == 4U || opcode == 5U) {
        // `FCVT{N,P,M,Z,A}{S,U}`: FP -> GPR.
        const bool is_signed = (opcode == 0U || opcode == 4U);
        const A64FpRoundMode rm_mode =
            (opcode >= 4U) ? A64FpRoundMode::TIE_AWAY : static_cast<A64FpRoundMode>(rmode);
        const uint64_t res = (ftype == 0U)
                                 ? A64F32ToInt(static_cast<uint32_t>(cpu->vreg_lo[rn]), is_signed,
                                               sf, fbits, rm_mode, st)
                                 : A64F64ToInt(cpu->vreg_lo[rn], is_signed, sf, fbits, rm_mode, st);
        if (rd < 31U) {
          cpu->gpr[rd] = res;
        }
        break;
      }

      TrapUnknownFpSimd(cpu, pc, insns);
      return;
    }
  }

  SetA64Fpsr(*cpu, st.fpsr);
}

// -----------------------------------------------------------------------------
// Vector / Scalar ASIMD Floating-Point Sub-Dispatch
// -----------------------------------------------------------------------------

void ExecSimdThreeSameFp(CpuState* cpu, const VReg& vn, const VReg& vm, const VReg& vd, uint8_t rd,
                         bool is_scalar, bool q, bool u, unsigned size, uint8_t opcode) noexcept {
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  VReg out{};
  const bool is_f64 = (size & 1U) != 0U;
  const bool sz_hi = (size & 2U) != 0U;
  const unsigned esize = is_f64 ? 8U : 4U;
  const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);

  auto apply_fp = [&](uint64_t a, uint64_t b, uint64_t acc) -> uint64_t {
    const uint32_t a32 = static_cast<uint32_t>(a);
    const uint32_t b32 = static_cast<uint32_t>(b);
    const uint32_t c32 = static_cast<uint32_t>(acc);
    if (!u && !sz_hi && opcode == 0x1AU) {
      return is_f64 ? A64F64Add(a, b, st) : A64F32Add(a32, b32, st);
    }
    if (!u && sz_hi && opcode == 0x1AU) {
      return is_f64 ? A64F64Sub(a, b, st) : A64F32Sub(a32, b32, st);
    }
    if (u && !sz_hi && opcode == 0x1BU) {
      return is_f64 ? A64F64Mul(a, b, st) : A64F32Mul(a32, b32, st);
    }
    if (!u && !sz_hi && opcode == 0x1BU) {
      return is_f64 ? A64F64Mulx(a, b, st) : A64F32Mulx(a32, b32, st);
    }
    if (u && !sz_hi && opcode == 0x1FU) {
      return is_f64 ? A64F64Div(a, b, st) : A64F32Div(a32, b32, st);
    }
    if (!u && !sz_hi && opcode == 0x19U) {  // FMLA
      return is_f64 ? A64F64Fma(a, b, acc, st) : A64F32Fma(a32, b32, c32, st);
    }
    if (!u && sz_hi && opcode == 0x19U) {  // FMLS
      return is_f64 ? A64F64Fma(a ^ 0x8000'0000'0000'0000ULL, b, acc, st)
                    : A64F32Fma(a32 ^ 0x8000'0000U, b32, c32, st);
    }
    if (!u && !sz_hi && opcode == 0x1EU) {
      return is_f64 ? A64F64Max(a, b, st) : A64F32Max(a32, b32, st);
    }
    if (!u && sz_hi && opcode == 0x1EU) {
      return is_f64 ? A64F64Min(a, b, st) : A64F32Min(a32, b32, st);
    }
    if (!u && !sz_hi && opcode == 0x18U) {
      return is_f64 ? A64F64MaxNm(a, b, st) : A64F32MaxNm(a32, b32, st);
    }
    if (!u && sz_hi && opcode == 0x18U) {
      return is_f64 ? A64F64MinNm(a, b, st) : A64F32MinNm(a32, b32, st);
    }
    if (!u && !sz_hi && opcode == 0x1FU) {
      return is_f64 ? A64F64Recps(a, b, st) : A64F32Recps(a32, b32, st);
    }
    if (!u && sz_hi && opcode == 0x1FU) {
      return is_f64 ? A64F64Rsqrts(a, b, st) : A64F32Rsqrts(a32, b32, st);
    }
    if (u && sz_hi && opcode == 0x1AU) {  // FABD
      const uint64_t diff = is_f64 ? A64F64Sub(a, b, st) : A64F32Sub(a32, b32, st);
      return is_f64 ? (diff & 0x7FFF'FFFF'FFFF'FFFFULL) : (diff & 0x7FFF'FFFFU);
    }
    if (opcode == 0x1CU) {  // FCMEQ / FCMGE / FCMGT
      const uint64_t nzcv =
          is_f64 ? A64F64CompareNzcv(a, b, u, st) : A64F32CompareNzcv(a32, b32, u, st);
      bool match = false;
      if (!u && !sz_hi) {
        match = EvalA64Cond(A64Cond::EQ, nzcv);
      } else if (u && !sz_hi) {
        match = EvalA64Cond(A64Cond::GE, nzcv);
      } else if (u && sz_hi) {
        match = EvalA64Cond(A64Cond::GT, nzcv);
      }
      return match ? LaneMask(esize) : 0ULL;
    }
    if (opcode == 0x1DU && u) {  // FACGE / FACGT
      const uint64_t aa = is_f64 ? (a & 0x7FFF'FFFF'FFFF'FFFFULL) : (a32 & 0x7FFF'FFFFU);
      const uint64_t bb = is_f64 ? (b & 0x7FFF'FFFF'FFFF'FFFFULL) : (b32 & 0x7FFF'FFFFU);
      const uint64_t nzcv = is_f64 ? A64F64CompareNzcv(aa, bb, true, st)
                                   : A64F32CompareNzcv(static_cast<uint32_t>(aa),
                                                       static_cast<uint32_t>(bb), true, st);
      const bool match = sz_hi ? EvalA64Cond(A64Cond::GT, nzcv) : EvalA64Cond(A64Cond::GE, nzcv);
      return match ? LaneMask(esize) : 0ULL;
    }
    return 0ULL;
  };

  // Pairwise FP (`FADDP`, `FMAXP`, `FMINP`, `FMAXNMP`, `FMINNMP`).
  const bool is_pairwise =
      !is_scalar && u && ((!sz_hi && opcode == 0x1AU) || (opcode == 0x1EU) || (opcode == 0x18U));
  if (is_pairwise) {
    for (unsigned i = 0; i < lanes; ++i) {
      const VReg& src = (i < lanes / 2U) ? vn : vm;
      const unsigned p = (i < lanes / 2U) ? (i * 2U) : ((i - lanes / 2U) * 2U);
      const uint64_t a = src.GetU(esize, p);
      const uint64_t b = src.GetU(esize, p + 1U);
      uint64_t r = 0ULL;
      if (opcode == 0x1AU) {
        r = is_f64 ? A64F64Add(a, b, st)
                   : A64F32Add(static_cast<uint32_t>(a), static_cast<uint32_t>(b), st);
      } else if (opcode == 0x1EU) {
        r = sz_hi ? (is_f64 ? A64F64Min(a, b, st)
                            : A64F32Min(static_cast<uint32_t>(a), static_cast<uint32_t>(b), st))
                  : (is_f64 ? A64F64Max(a, b, st)
                            : A64F32Max(static_cast<uint32_t>(a), static_cast<uint32_t>(b), st));
      } else {
        r = sz_hi ? (is_f64 ? A64F64MinNm(a, b, st)
                            : A64F32MinNm(static_cast<uint32_t>(a), static_cast<uint32_t>(b), st))
                  : (is_f64 ? A64F64MaxNm(a, b, st)
                            : A64F32MaxNm(static_cast<uint32_t>(a), static_cast<uint32_t>(b), st));
      }
      out.SetU(esize, i, r);
    }
  } else {
    for (unsigned i = 0; i < lanes; ++i) {
      out.SetU(esize, i, apply_fp(vn.GetU(esize, i), vm.GetU(esize, i), vd.GetU(esize, i)));
    }
  }
  out.Store(cpu, rd);
  SetA64Fpsr(*cpu, st.fpsr);
}

void ExecSimdTwoRegMiscFp(CpuState* cpu, const VReg& vn, uint8_t rd, bool is_scalar, bool q, bool u,
                          unsigned size, uint8_t opcode, uint64_t pc, uint64_t insns) noexcept {
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  VReg out{};
  const bool is_f64 = (size & 1U) != 0U;
  const bool sz_hi = (size & 2U) != 0U;
  const unsigned esize = is_f64 ? 8U : 4U;
  const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);

  for (unsigned i = 0; i < lanes; ++i) {
    const uint64_t a = vn.GetU(esize, i);
    const uint32_t a32 = static_cast<uint32_t>(a);
    uint64_t r = 0ULL;
    switch (opcode) {
      case 0x0FU:  // FABS (`!u && sz_hi`) / FNEG (`u && sz_hi`)
        if (sz_hi) {
          r = u ? (is_f64 ? (a ^ 0x8000'0000'0000'0000ULL) : (a32 ^ 0x8000'0000U))
                : (is_f64 ? (a & 0x7FFF'FFFF'FFFF'FFFFULL) : (a32 & 0x7FFF'FFFFU));
        }
        break;
      case 0x1FU:  // FSQRT (`u && sz_hi`)
        r = is_f64 ? A64F64Sqrt(a, st) : A64F32Sqrt(a32, st);
        break;
      case 0x18U:  // FRINTN / FRINTM / FRINTA / FRINTZ
      case 0x19U:  // FRINTP / FRINTI / FRINTX
      {
        A64FpRoundMode rm = A64FpRoundMode::TIE_EVEN;
        bool exact = false;
        if (opcode == 0x18U) {
          if (!u && !sz_hi) {
            rm = A64FpRoundMode::TIE_EVEN;
          } else if (!u && sz_hi) {
            rm = A64FpRoundMode::NEG_INF;
          } else if (u && !sz_hi) {
            rm = A64FpRoundMode::TIE_AWAY;
          } else {
            rm = A64FpRoundMode::ZERO;
          }
        } else {
          if (!u && !sz_hi) {
            rm = A64FpRoundMode::POS_INF;
          } else if (u && !sz_hi) {
            rm = st.RoundMode();
            exact = true;
          } else {
            rm = st.RoundMode();
          }
        }
        r = is_f64 ? A64F64RoundToInt(a, rm, exact, st) : A64F32RoundToInt(a32, rm, exact, st);
        break;
      }
      case 0x0CU:  // FCMGT #0 (`!u && sz_hi`) / FCMGE #0 (`u && sz_hi`)
      case 0x0DU:  // FCMEQ #0 (`!u && sz_hi`) / FCMLE #0 (`u && sz_hi`)
      case 0x0EU:  // FCMLT #0 (`!u && sz_hi`)
      {
        const uint64_t nzcv = is_f64 ? A64F64CompareNzcv(a, 0ULL, opcode != 0x0DU || u, st)
                                     : A64F32CompareNzcv(a32, 0U, opcode != 0x0DU || u, st);
        bool match = false;
        if (opcode == 0x0CU) {
          match = u ? EvalA64Cond(A64Cond::GE, nzcv) : EvalA64Cond(A64Cond::GT, nzcv);
        } else if (opcode == 0x0DU) {
          match = u ? EvalA64Cond(A64Cond::LE, nzcv) : EvalA64Cond(A64Cond::EQ, nzcv);
        } else {
          match = EvalA64Cond(A64Cond::LT, nzcv);
        }
        r = match ? LaneMask(esize) : 0ULL;
        break;
      }
      case 0x1DU:  // SCVTF (`!u && !sz_hi`), UCVTF (`u && !sz_hi`), FRECPE (`!u && sz_hi`), FRSQRTE
                   // (`u && sz_hi`)
        if (!sz_hi) {
          r = is_f64 ? A64IntToF64(a, !u, true, 0U, st) : A64IntToF32(a32, !u, false, 0U, st);
        } else {
          r = u ? (is_f64 ? A64F64Rsqrte(a, st) : A64F32Rsqrte(a32, st))
                : (is_f64 ? A64F64Recpe(a, st) : A64F32Recpe(a32, st));
        }
        break;
      case 0x1AU:  // FCVTNS/NU (`!sz_hi`), FCVTMS/MU (`sz_hi`)
      case 0x1BU:  // FCVTPS/PU (`!sz_hi`), FCVTZS/ZU (`sz_hi`)
      case 0x1CU:  // FCVTAS/AU (`!sz_hi`)
      {
        A64FpRoundMode rm = A64FpRoundMode::TIE_EVEN;
        if (opcode == 0x1AU) {
          rm = sz_hi ? A64FpRoundMode::NEG_INF : A64FpRoundMode::TIE_EVEN;
        } else if (opcode == 0x1BU) {
          rm = sz_hi ? A64FpRoundMode::ZERO : A64FpRoundMode::POS_INF;
        } else {
          rm = A64FpRoundMode::TIE_AWAY;
        }
        r = is_f64 ? A64F64ToInt(a, !u, true, 0U, rm, st) : A64F32ToInt(a32, !u, false, 0U, rm, st);
        break;
      }
      default:
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
    }
    out.SetU(esize, i, r);
  }
  out.Store(cpu, rd);
  SetA64Fpsr(*cpu, st.fpsr);
}

void ExecSimdAcrossLanesFp(CpuState* cpu, const VReg& vn, uint8_t rd, uint8_t opcode) noexcept {
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  const bool is_min = (opcode >= 0x1CU);
  const bool is_nm = (opcode == 0x0CU || opcode == 0x1CU);
  uint32_t acc = static_cast<uint32_t>(vn.GetU(4U, 0U));
  for (unsigned i = 1U; i < 4U; ++i) {
    const uint32_t lane = static_cast<uint32_t>(vn.GetU(4U, i));
    if (is_nm) {
      acc = is_min ? A64F32MinNm(acc, lane, st) : A64F32MaxNm(acc, lane, st);
    } else {
      acc = is_min ? A64F32Min(acc, lane, st) : A64F32Max(acc, lane, st);
    }
  }
  WriteScalarF32(cpu, rd, acc);
  SetA64Fpsr(*cpu, st.fpsr);
}

void ExecSimdShiftImmFp(CpuState* cpu, const VReg& vn, uint8_t rd, unsigned esize, unsigned lanes,
                        bool u, uint8_t opcode, uint8_t fbits) noexcept {
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  VReg out{};
  for (unsigned i = 0; i < lanes; ++i) {
    const uint64_t ua = vn.GetU(esize, i);
    uint64_t r = 0ULL;
    if (opcode == 0x1CU) {
      r = (esize == 8U) ? A64IntToF64(ua, !u, true, fbits, st)
                        : A64IntToF32(static_cast<uint32_t>(ua), !u, false, fbits, st);
    } else {
      r = (esize == 8U)
              ? A64F64ToInt(ua, !u, true, fbits, A64FpRoundMode::ZERO, st)
              : A64F32ToInt(static_cast<uint32_t>(ua), !u, false, fbits, A64FpRoundMode::ZERO, st);
    }
    out.SetU(esize, i, r);
  }
  out.Store(cpu, rd);
  SetA64Fpsr(*cpu, st.fpsr);
}

void ExecSimdIndexedElemFp(CpuState* cpu, const VReg& vn, const VReg& vm, const VReg& vd,
                           uint8_t rd, bool is_scalar, bool q, bool u, unsigned esize, unsigned idx,
                           uint8_t opcode) noexcept {
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  VReg out{};
  const bool is_f64 = (esize == 8U);
  const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);
  const uint64_t elem = vm.GetU(esize, idx);
  for (unsigned i = 0; i < lanes; ++i) {
    const uint64_t a = vn.GetU(esize, i);
    const uint64_t acc = vd.GetU(esize, i);
    uint64_t r = 0ULL;
    if (opcode == 0x1U) {  // FMLA
      r = is_f64 ? A64F64Fma(a, elem, acc, st)
                 : A64F32Fma(static_cast<uint32_t>(a), static_cast<uint32_t>(elem),
                             static_cast<uint32_t>(acc), st);
    } else if (opcode == 0x5U) {  // FMLS
      r = is_f64 ? A64F64Fma(a ^ 0x8000'0000'0000'0000ULL, elem, acc, st)
                 : A64F32Fma(static_cast<uint32_t>(a) ^ 0x8000'0000U, static_cast<uint32_t>(elem),
                             static_cast<uint32_t>(acc), st);
    } else {  // FMUL (`!u`) / FMULX (`u`)
      r = u ? (is_f64 ? A64F64Mulx(a, elem, st)
                      : A64F32Mulx(static_cast<uint32_t>(a), static_cast<uint32_t>(elem), st))
            : (is_f64 ? A64F64Mul(a, elem, st)
                      : A64F32Mul(static_cast<uint32_t>(a), static_cast<uint32_t>(elem), st));
    }
    out.SetU(esize, i, r);
  }
  out.Store(cpu, rd);
  SetA64Fpsr(*cpu, st.fpsr);
}

}  // namespace a64_simd_detail

uint64_t HelperA64FpExec(CpuState* cpu, uint64_t group, uint64_t insn, uint64_t pc,
                         uint64_t insns) noexcept {
  a64_simd_detail::ExecA64FpGroup(cpu, static_cast<A64FpGroup>(group), static_cast<uint32_t>(insn),
                                  pc, insns);
  return 0ULL;
}

}  // namespace prism
