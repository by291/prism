// =============================================================================
// core/arch/aarch64/a64_simd_helpers.cpp — AArch64 Scalar FP & ASIMD/NEON Helpers
// =============================================================================

#include "core/arch/aarch64/a64_simd_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_fp_helpers.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_trap.hpp"

namespace prism {
namespace {

// 128-bit little-endian vector register view (`lo` = `vreg_lo[r]`, `hi` = `vreg_hi[r]`).
struct VReg {
  std::array<uint8_t, 16> b{};

  static VReg Load(const CpuState* cpu, uint8_t reg) noexcept {
    VReg v{};
    std::memcpy(v.b.data(), &cpu->vreg_lo[reg], 8U);
    std::memcpy(v.b.data() + 8U, &cpu->vreg_hi[reg], 8U);
    return v;
  }

  void Store(CpuState* cpu, uint8_t reg) const noexcept {
    std::memcpy(&cpu->vreg_lo[reg], b.data(), 8U);
    std::memcpy(&cpu->vreg_hi[reg], b.data() + 8U, 8U);
  }

  void ClearHi64() noexcept { std::memset(b.data() + 8U, 0, 8U); }

  uint64_t GetU(unsigned esize, unsigned lane) const noexcept {
    const size_t off = static_cast<size_t>(lane) * esize;
    uint64_t val = 0ULL;
    std::memcpy(&val, b.data() + off, esize);
    return val;
  }

  int64_t GetS(unsigned esize, unsigned lane) const noexcept {
    const uint64_t u = GetU(esize, lane);
    switch (esize) {
      case 1U:
        return static_cast<int8_t>(u);
      case 2U:
        return static_cast<int16_t>(u);
      case 4U:
        return static_cast<int32_t>(u);
      default:
        return static_cast<int64_t>(u);
    }
  }

  void SetU(unsigned esize, unsigned lane, uint64_t val) noexcept {
    const size_t off = static_cast<size_t>(lane) * esize;
    std::memcpy(b.data() + off, &val, esize);
  }
};

constexpr uint64_t LaneMask(unsigned esize) noexcept {
  return (esize == 8U) ? ~uint64_t{0} : ((uint64_t{1} << (esize * 8U)) - 1ULL);
}

int64_t SatSigned(int64_t val, unsigned esize, bool& sat) noexcept {
  const int64_t max_v = (esize == 8U) ? INT64_MAX : ((int64_t{1} << (esize * 8U - 1U)) - 1);
  const int64_t min_v = (esize == 8U) ? INT64_MIN : -(int64_t{1} << (esize * 8U - 1U));
  if (val > max_v) {
    sat = true;
    return max_v;
  }
  if (val < min_v) {
    sat = true;
    return min_v;
  }
  return val;
}

uint64_t SatUnsigned(uint64_t val, unsigned esize, bool& sat) noexcept {
  const uint64_t max_v = LaneMask(esize);
  if (val > max_v) {
    sat = true;
    return max_v;
  }
  return val;
}

int64_t SatAddSigned(int64_t a, int64_t b, unsigned esize, bool& sat) noexcept {
  if (esize < 8U) {
    return SatSigned(a + b, esize, sat);
  }
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  const uint64_t sum = ua + ub;
  if ((((~(ua ^ ub)) & (ua ^ sum)) >> 63) != 0ULL) {
    sat = true;
    return (a < 0) ? INT64_MIN : INT64_MAX;
  }
  return static_cast<int64_t>(sum);
}

int64_t SatSubSigned(int64_t a, int64_t b, unsigned esize, bool& sat) noexcept {
  if (esize < 8U) {
    return SatSigned(a - b, esize, sat);
  }
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  const uint64_t diff = ua - ub;
  if ((((ua ^ ub) & (ua ^ diff)) >> 63) != 0ULL) {
    sat = true;
    return (a < 0) ? INT64_MIN : INT64_MAX;
  }
  return static_cast<int64_t>(diff);
}

uint64_t SatAddUnsigned(uint64_t a, uint64_t b, unsigned esize, bool& sat) noexcept {
  if (esize < 8U) {
    return SatUnsigned(a + b, esize, sat);
  }
  const uint64_t sum = a + b;
  if (sum < a) {
    sat = true;
    return UINT64_MAX;
  }
  return sum;
}

uint64_t SatSubUnsigned(uint64_t a, uint64_t b, unsigned /*esize*/, bool& sat) noexcept {
  if (a < b) {
    sat = true;
    return 0ULL;
  }
  return a - b;
}

// Expands ARMv8 8-bit `VFPExpandImm` encoding (`a:b:c:d:e:f:g:h`) into `f32`/`f64`.
uint32_t VfpExpandImm32(uint8_t imm8) noexcept {
  const uint32_t sign = static_cast<uint32_t>(imm8 >> 7) << 31;
  const uint32_t b = (imm8 >> 6) & 1U;
  const uint32_t exp = ((b ^ 1U) << 7) | (b ? 0x7CU : 0x00U) | ((imm8 >> 4) & 3U);
  const uint32_t frac = static_cast<uint32_t>(imm8 & 0xFU) << 19;
  return sign | (exp << 23) | frac;
}

uint64_t VfpExpandImm64(uint8_t imm8) noexcept {
  const uint64_t sign = static_cast<uint64_t>(imm8 >> 7) << 63;
  const uint64_t b = (imm8 >> 6) & 1U;
  const uint64_t exp = ((b ^ 1U) << 10) | (b ? 0x3FCULL : 0ULL) | ((imm8 >> 4) & 3U);
  const uint64_t frac = static_cast<uint64_t>(imm8 & 0xFU) << 48;
  return sign | (exp << 52) | frac;
}

// Decodes ARMv8 AdvSIMD modified immediate (`AdvSIMDExpandImm(op, cmode, abcdefgh)`).
uint64_t ExpandSimdModImm(uint8_t op, uint8_t cmode, uint8_t imm8) noexcept {
  const uint64_t i8 = imm8;
  switch (cmode >> 1) {
    case 0U:    // 32-bit `imm8`
      return (i8 << 32) | i8;
    case 1U:    // 32-bit `imm8 << 8`
      return ((i8 << 8) << 32) | (i8 << 8);
    case 2U:    // 32-bit `imm8 << 16`
      return ((i8 << 16) << 32) | (i8 << 16);
    case 3U:    // 32-bit `imm8 << 24`
      return ((i8 << 24) << 32) | (i8 << 24);
    case 4U:    // 16-bit `imm8`
      return (i8 << 48) | (i8 << 32) | (i8 << 16) | i8;
    case 5U:    // 16-bit `imm8 << 8`
      return ((i8 << 8) << 48) | ((i8 << 8) << 32) | ((i8 << 8) << 16) | (i8 << 8);
    case 6U: {  // 32-bit `MSL` (`(imm8 << 8) | 0xFF` or `(imm8 << 16) | 0xFFFF`)
      const uint64_t v = ((cmode & 1U) == 0U) ? ((i8 << 8) | 0xFFULL) : ((i8 << 16) | 0xFFFFULL);
      return (v << 32) | v;
    }
    case 7U: {
      if ((cmode & 1U) == 0U && op == 0U) {
        // 8-bit `MOVI`
        return i8 * 0x0101'0101'0101'0101ULL;
      }
      if ((cmode & 1U) == 0U && op == 1U) {
        // 64-bit byte-mask `MOVI`
        uint64_t out = 0ULL;
        for (unsigned bit = 0; bit < 8U; ++bit) {
          if (((imm8 >> bit) & 1U) != 0U) {
            out |= (0xFFULL << (bit * 8U));
          }
        }
        return out;
      }
      if ((cmode & 1U) == 1U && op == 0U) {
        // 32-bit `FMOV` imm
        const uint64_t f32 = VfpExpandImm32(imm8);
        return (f32 << 32) | f32;
      }
      // 64-bit `FMOV` imm (`cmode == 0xF && op == 1`).
      return VfpExpandImm64(imm8);
    }
    default:
      return 0ULL;
  }
}

void WriteScalarF32(CpuState* cpu, uint8_t rd, uint32_t val) noexcept {
  cpu->vreg_lo[rd] = static_cast<uint64_t>(val);
  cpu->vreg_hi[rd] = 0ULL;
}

void WriteScalarF64(CpuState* cpu, uint8_t rd, uint64_t val) noexcept {
  cpu->vreg_lo[rd] = val;
  cpu->vreg_hi[rd] = 0ULL;
}

void WriteScalarF16(CpuState* cpu, uint8_t rd, uint16_t val) noexcept {
  cpu->vreg_lo[rd] = static_cast<uint64_t>(val);
  cpu->vreg_hi[rd] = 0ULL;
}

void TrapUnknownFpSimd(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

// -----------------------------------------------------------------------------
// Scalar FP execution (`A64FpGroup`)
// -----------------------------------------------------------------------------

void ExecScalarFp(CpuState* cpu, A64FpGroup group, uint32_t insn, uint64_t pc,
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
// 128-bit ASIMD / NEON execution (`A64SimdGroup`)
// -----------------------------------------------------------------------------

void ExecSimdCopy(CpuState* cpu, uint32_t insn, uint64_t pc, uint64_t insns) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const bool op = ((insn >> 29) & 1U) != 0U;
  const uint8_t imm5 = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t imm4 = static_cast<uint8_t>((insn >> 11) & 0xFU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);

  if (imm5 == 0U) {
    TrapUnknownFpSimd(cpu, pc, insns);
    return;
  }
  const unsigned tz = static_cast<unsigned>(std::countr_zero(imm5));
  if (tz > 3U) {
    TrapUnknownFpSimd(cpu, pc, insns);
    return;
  }
  const unsigned esize = 1U << tz;
  const unsigned dst_idx = imm5 >> (tz + 1U);
  const unsigned lanes = (q ? 16U : 8U) / esize;

  if (op) {
    // `INS Vd.T[dst_idx], Vn.T[src_idx]`
    const unsigned src_idx = imm4 >> tz;
    const VReg vn = VReg::Load(cpu, rn);
    VReg vd = VReg::Load(cpu, rd);
    vd.SetU(esize, dst_idx, vn.GetU(esize, src_idx));
    vd.Store(cpu, rd);
    return;
  }

  switch (imm4) {
    case 0U: {  // `DUP Vd.T, Vn.T[dst_idx]` (vector) or `DUP Vd, Vn.T[dst_idx]` (scalar when bit
                // 28==1)
      const VReg vn = VReg::Load(cpu, rn);
      const uint64_t elem = vn.GetU(esize, dst_idx);
      VReg vd{};
      if (((insn >> 28) & 1U) != 0U) {
        // Scalar DUP (`01011110000...`).
        vd.SetU(esize, 0U, elem);
      } else {
        for (unsigned i = 0; i < lanes; ++i) {
          vd.SetU(esize, i, elem);
        }
      }
      vd.Store(cpu, rd);
      return;
    }
    case 1U: {  // `DUP Vd.T, Rn`
      const uint64_t elem = (rn < 31U) ? cpu->gpr[rn] : 0ULL;
      VReg vd{};
      for (unsigned i = 0; i < lanes; ++i) {
        vd.SetU(esize, i, elem);
      }
      vd.Store(cpu, rd);
      return;
    }
    case 3U: {  // `INS Vd.T[dst_idx], Rn`
      const uint64_t elem = (rn < 31U) ? cpu->gpr[rn] : 0ULL;
      VReg vd = VReg::Load(cpu, rd);
      vd.SetU(esize, dst_idx, elem);
      vd.Store(cpu, rd);
      return;
    }
    case 5U: {  // `SMOV Rd, Vn.T[dst_idx]`
      const VReg vn = VReg::Load(cpu, rn);
      int64_t s = vn.GetS(esize, dst_idx);
      const uint64_t out = q ? static_cast<uint64_t>(s) : static_cast<uint32_t>(s);
      if (rd < 31U) {
        cpu->gpr[rd] = out;
      }
      return;
    }
    case 7U: {  // `UMOV Rd, Vn.T[dst_idx]`
      const VReg vn = VReg::Load(cpu, rn);
      const uint64_t out = vn.GetU(esize, dst_idx);
      if (rd < 31U) {
        cpu->gpr[rd] = out;
      }
      return;
    }
    default:
      TrapUnknownFpSimd(cpu, pc, insns);
      return;
  }
}

void ExecSimdPerm(CpuState* cpu, uint32_t insn, uint64_t pc, uint64_t insns) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const unsigned size = (insn >> 22) & 3U;
  const unsigned esize = 1U << size;
  const unsigned opcode = (insn >> 12) & 7U;
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);
  const unsigned lanes = (q ? 16U : 8U) / esize;

  const VReg vn = VReg::Load(cpu, rn);
  const VReg vm = VReg::Load(cpu, rm);
  VReg vd{};

  auto get_concat = [&](unsigned idx) -> uint64_t {
    return (idx < lanes) ? vn.GetU(esize, idx) : vm.GetU(esize, idx - lanes);
  };

  switch (opcode) {
    case 1U:  // UZP1
    case 5U:  // UZP2
    {
      const unsigned part = (opcode == 5U) ? 1U : 0U;
      for (unsigned i = 0; i < lanes; ++i) {
        vd.SetU(esize, i, get_concat(2U * i + part));
      }
      break;
    }
    case 2U:  // TRN1
    case 6U:  // TRN2
    {
      const unsigned part = (opcode == 6U) ? 1U : 0U;
      for (unsigned i = 0; i < lanes; i += 2U) {
        vd.SetU(esize, i, vn.GetU(esize, i + part));
        vd.SetU(esize, i + 1U, vm.GetU(esize, i + part));
      }
      break;
    }
    case 3U:  // ZIP1
    case 7U:  // ZIP2
    {
      const unsigned base = (opcode == 7U) ? (lanes / 2U) : 0U;
      for (unsigned i = 0; i < lanes / 2U; ++i) {
        vd.SetU(esize, 2U * i, vn.GetU(esize, base + i));
        vd.SetU(esize, 2U * i + 1U, vm.GetU(esize, base + i));
      }
      break;
    }
    default:
      TrapUnknownFpSimd(cpu, pc, insns);
      return;
  }

  vd.Store(cpu, rd);
}

void ExecSimdExt(CpuState* cpu, uint32_t insn) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const unsigned bytes = q ? 16U : 8U;
  const unsigned pos = (insn >> 11) & (q ? 0xFU : 0x7U);
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);

  const VReg vn = VReg::Load(cpu, rn);
  const VReg vm = VReg::Load(cpu, rm);
  VReg vd{};
  for (unsigned i = 0; i < bytes; ++i) {
    const unsigned src_i = i + pos;
    vd.b[i] = (src_i < bytes) ? vn.b[src_i] : vm.b[src_i - bytes];
  }
  vd.Store(cpu, rd);
}

void ExecSimdTbl(CpuState* cpu, uint32_t insn) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const unsigned bytes = q ? 16U : 8U;
  const unsigned nregs = ((insn >> 13) & 3U) + 1U;
  const bool is_tbx = ((insn >> 12) & 1U) != 0U;
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);

  std::array<uint8_t, 64> table{};
  for (unsigned r = 0; r < nregs; ++r) {
    const VReg vr = VReg::Load(cpu, static_cast<uint8_t>((rn + r) & 31U));
    std::memcpy(table.data() + (r * 16U), vr.b.data(), 16U);
  }
  const VReg vm = VReg::Load(cpu, rm);
  VReg vd = is_tbx ? VReg::Load(cpu, rd) : VReg{};
  if (!q) {
    vd.ClearHi64();
  }

  for (unsigned i = 0; i < bytes; ++i) {
    const unsigned idx = vm.b[i];
    if (idx < nregs * 16U) {
      vd.b[i] = table[idx];
    } else if (!is_tbx) {
      vd.b[i] = 0U;
    }
  }
  vd.Store(cpu, rd);
}

void ExecSimdModImm(CpuState* cpu, uint32_t insn) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const uint8_t op = static_cast<uint8_t>((insn >> 29) & 1U);
  const uint8_t cmode = static_cast<uint8_t>((insn >> 12) & 0xFU);
  const uint8_t imm8 = static_cast<uint8_t>((((insn >> 16) & 7U) << 5) | ((insn >> 5) & 0x1FU));
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);

  const uint64_t imm64 = ExpandSimdModImm(op, cmode, imm8);
  const bool is_orr = ((cmode & 1U) == 1U) && ((cmode < 8U) || (cmode == 9U) || (cmode == 11U));
  const bool is_mvni_or_bic = (op == 1U) && (cmode < 14U);

  uint64_t lo = cpu->vreg_lo[rd];
  uint64_t hi = cpu->vreg_hi[rd];
  if (is_orr) {
    if (is_mvni_or_bic) {
      lo &= ~imm64;
      hi &= ~imm64;
    } else {
      lo |= imm64;
      hi |= imm64;
    }
  } else {
    const uint64_t val = is_mvni_or_bic ? ~imm64 : imm64;
    lo = val;
    hi = val;
  }

  cpu->vreg_lo[rd] = lo;
  cpu->vreg_hi[rd] = q ? hi : 0ULL;
}

void ExecSimdThreeSame(CpuState* cpu, uint32_t insn, bool is_scalar, uint64_t pc,
                       uint64_t insns) noexcept {
  const bool q = is_scalar ? false : (((insn >> 30) & 1U) != 0U);
  const bool u = ((insn >> 29) & 1U) != 0U;
  const unsigned size = (insn >> 22) & 3U;
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t opcode = static_cast<uint8_t>((insn >> 11) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);

  const VReg vn = VReg::Load(cpu, rn);
  const VReg vm = VReg::Load(cpu, rm);
  VReg vd = VReg::Load(cpu, rd);
  VReg out{};
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
  bool sat = false;

  // Bitwise 128-bit ops (`opcode == 0x03`, vector only).
  if (!is_scalar && opcode == 0x03U) {
    const unsigned bytes = q ? 16U : 8U;
    for (unsigned i = 0; i < bytes; ++i) {
      const uint8_t a = vn.b[i];
      const uint8_t b = vm.b[i];
      const uint8_t d = vd.b[i];
      if (!u) {
        switch (size) {
          case 0U:
            out.b[i] = a & b;
            break;  // AND
          case 1U:
            out.b[i] = a & static_cast<uint8_t>(~b);
            break;  // BIC
          case 2U:
            out.b[i] = a | b;
            break;  // ORR
          default:
            out.b[i] = a | static_cast<uint8_t>(~b);
            break;  // ORN
        }
      } else {
        switch (size) {
          case 0U:
            out.b[i] = a ^ b;
            break;  // EOR
          case 1U:
            out.b[i] = (a & d) | (b & static_cast<uint8_t>(~d));
            break;  // BSL
          case 2U:
            out.b[i] = (a & b) | (d & static_cast<uint8_t>(~b));
            break;  // BIT
          default:
            out.b[i] = (d & b) | (a & static_cast<uint8_t>(~b));
            break;  // BIF
        }
      }
    }
    out.Store(cpu, rd);
    return;
  }

  // Floating-point 3-same ops (`opcode >= 0x18`, `size` bit 0 selects f32/f64).
  if (opcode >= 0x18U) {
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
          r = sz_hi
                  ? (is_f64 ? A64F64MinNm(a, b, st)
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
    return;
  }

  // Integer 3-same ops.
  const unsigned esize = 1U << size;
  const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);
  for (unsigned i = 0; i < lanes; ++i) {
    const uint64_t ua = vn.GetU(esize, i);
    const uint64_t ub = vm.GetU(esize, i);
    const int64_t sa = vn.GetS(esize, i);
    const int64_t sb = vm.GetS(esize, i);
    const uint64_t ud = vd.GetU(esize, i);
    uint64_t r = 0ULL;

    switch (opcode) {
      case 0x01U:  // SQADD / UQADD
        r = u ? SatAddUnsigned(ua, ub, esize, sat)
              : static_cast<uint64_t>(SatAddSigned(sa, sb, esize, sat));
        break;
      case 0x05U:  // SQSUB / UQSUB
        r = u ? SatSubUnsigned(ua, ub, esize, sat)
              : static_cast<uint64_t>(SatSubSigned(sa, sb, esize, sat));
        break;
      case 0x06U:  // CMGT / CMHI
        r = (u ? (ua > ub) : (sa > sb)) ? LaneMask(esize) : 0ULL;
        break;
      case 0x07U:  // CMGE / CMHS
        r = (u ? (ua >= ub) : (sa >= sb)) ? LaneMask(esize) : 0ULL;
        break;
      case 0x08U: {  // SSHL / USHL
        const int8_t sh = static_cast<int8_t>(ub & 0xFFU);
        const int bits = static_cast<int>(esize * 8U);
        if (sh >= bits) {
          r = 0ULL;
        } else if (sh >= 0) {
          r = ua << static_cast<unsigned>(sh);
        } else if (-sh >= bits) {
          r = (!u && sa < 0) ? LaneMask(esize) : 0ULL;
        } else {
          r = u ? (ua >> static_cast<unsigned>(-sh))
                : static_cast<uint64_t>(sa >> static_cast<unsigned>(-sh));
        }
        break;
      }
      case 0x0CU:  // SMAX / UMAX
        r = u ? std::max(ua, ub) : static_cast<uint64_t>(std::max(sa, sb));
        break;
      case 0x0DU:  // SMIN / UMIN
        r = u ? std::min(ua, ub) : static_cast<uint64_t>(std::min(sa, sb));
        break;
      case 0x0EU:  // SABD / UABD
        r = u ? ((ua >= ub) ? (ua - ub) : (ub - ua))
              : static_cast<uint64_t>((sa >= sb) ? (sa - sb) : (sb - sa));
        break;
      case 0x0FU:  // SABA / UABA
        r = ud + (u ? ((ua >= ub) ? (ua - ub) : (ub - ua))
                    : static_cast<uint64_t>((sa >= sb) ? (sa - sb) : (sb - sa)));
        break;
      case 0x10U:  // ADD / SUB
        r = u ? (ua - ub) : (ua + ub);
        break;
      case 0x11U:  // CMTST / CMEQ
        r = (u ? (ua == ub) : ((ua & ub) != 0ULL)) ? LaneMask(esize) : 0ULL;
        break;
      case 0x12U:  // MLA / MLS
        r = u ? (ud - (ua * ub)) : (ud + (ua * ub));
        break;
      case 0x13U:  // MUL / PMUL
        if (!u) {
          r = ua * ub;
        } else {
          // 8-bit polynomial multiply (`PMUL`).
          uint8_t p = 0U;
          for (unsigned b = 0; b < 8U; ++b) {
            if (((ub >> b) & 1ULL) != 0ULL) {
              p ^= static_cast<uint8_t>(ua << b);
            }
          }
          r = p;
        }
        break;
      case 0x14U:  // SMAXP / UMAXP
      case 0x15U:  // SMINP / UMINP
      case 0x17U:  // ADDP
      {
        const VReg& src = (i < lanes / 2U) ? vn : vm;
        const unsigned p = (i < lanes / 2U) ? (i * 2U) : ((i - lanes / 2U) * 2U);
        const uint64_t p0 = src.GetU(esize, p);
        const uint64_t p1 = src.GetU(esize, p + 1U);
        const int64_t s0 = src.GetS(esize, p);
        const int64_t s1 = src.GetS(esize, p + 1U);
        if (opcode == 0x17U) {
          r = p0 + p1;
        } else if (opcode == 0x14U) {
          r = u ? std::max(p0, p1) : static_cast<uint64_t>(std::max(s0, s1));
        } else {
          r = u ? std::min(p0, p1) : static_cast<uint64_t>(std::min(s0, s1));
        }
        break;
      }
      default:
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
    }

    out.SetU(esize, i, r);
  }

  out.Store(cpu, rd);
  if (sat) {
    SetA64Fpsr(*cpu, A64Fpsr(*cpu) | a64::kFpsrQc);
  }
}

void ExecSimdTwoRegMisc(CpuState* cpu, uint32_t insn, bool is_scalar, uint64_t pc,
                        uint64_t insns) noexcept {
  const bool q = is_scalar ? false : (((insn >> 30) & 1U) != 0U);
  const bool u = ((insn >> 29) & 1U) != 0U;
  const unsigned size = (insn >> 22) & 3U;
  const uint8_t opcode = static_cast<uint8_t>((insn >> 12) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);

  const VReg vn = VReg::Load(cpu, rn);
  VReg out{};
  A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};

  // Byte/lane reverse (`REV64`, `REV32`, `REV16`) and `CNT`/`NOT`/`RBIT`.
  if (!is_scalar && opcode <= 0x05U) {
    const unsigned bytes = q ? 16U : 8U;
    const unsigned esize = 1U << size;
    const unsigned lanes = bytes / esize;
    if (!u && opcode == 0x00U) {  // REV64
      const unsigned elems_per_64 = 8U / esize;
      for (unsigned blk = 0; blk < bytes / 8U; ++blk) {
        for (unsigned j = 0; j < elems_per_64; ++j) {
          out.SetU(esize, blk * elems_per_64 + j,
                   vn.GetU(esize, blk * elems_per_64 + (elems_per_64 - 1U - j)));
        }
      }
      out.Store(cpu, rd);
      return;
    }
    if (u && opcode == 0x00U) {  // REV32
      const unsigned elems_per_32 = 4U / esize;
      for (unsigned blk = 0; blk < bytes / 4U; ++blk) {
        for (unsigned j = 0; j < elems_per_32; ++j) {
          out.SetU(esize, blk * elems_per_32 + j,
                   vn.GetU(esize, blk * elems_per_32 + (elems_per_32 - 1U - j)));
        }
      }
      out.Store(cpu, rd);
      return;
    }
    if (!u && opcode == 0x01U) {  // REV16
      for (unsigned i = 0; i < bytes; i += 2U) {
        out.b[i] = vn.b[i + 1U];
        out.b[i + 1U] = vn.b[i];
      }
      out.Store(cpu, rd);
      return;
    }
    if (!u && opcode == 0x05U) {  // CNT
      for (unsigned i = 0; i < bytes; ++i) {
        out.b[i] = static_cast<uint8_t>(std::popcount(vn.b[i]));
      }
      out.Store(cpu, rd);
      return;
    }
    if (u && opcode == 0x05U && size == 0U) {  // NOT
      for (unsigned i = 0; i < bytes; ++i) {
        out.b[i] = static_cast<uint8_t>(~vn.b[i]);
      }
      out.Store(cpu, rd);
      return;
    }
    if (u && opcode == 0x05U && size == 1U) {  // RBIT (per byte)
      for (unsigned i = 0; i < bytes; ++i) {
        uint8_t x = vn.b[i];
        x = static_cast<uint8_t>(((x & 0x55U) << 1) | ((x >> 1) & 0x55U));
        x = static_cast<uint8_t>(((x & 0x33U) << 2) | ((x >> 2) & 0x33U));
        out.b[i] = static_cast<uint8_t>((x << 4) | (x >> 4));
      }
      out.Store(cpu, rd);
      return;
    }
    if (opcode == 0x04U) {  // CLZ (`u=1`) / CLS (`u=0`)
      for (unsigned i = 0; i < lanes; ++i) {
        const uint64_t x = vn.GetU(esize, i);
        const unsigned bits = esize * 8U;
        if (u) {
          out.SetU(esize, i, (x == 0ULL) ? bits : (std::countl_zero(x) - (64U - bits)));
        } else {
          const uint64_t shifted = x << (64U - bits);
          const uint64_t flipped = (static_cast<int64_t>(shifted) < 0) ? ~shifted : shifted;
          const unsigned clz = static_cast<unsigned>(std::countl_zero(flipped));
          out.SetU(esize, i, std::min(clz, bits) - 1U);
        }
      }
      out.Store(cpu, rd);
      return;
    }
    if (opcode == 0x02U || opcode == 0x06U) {  // SADDLP/UADDLP (`0x02`), SADALP/UADALP (`0x06`)
      VReg acc = (opcode == 0x06U) ? VReg::Load(cpu, rd) : VReg{};
      const unsigned dst_esize = esize * 2U;
      const unsigned dst_lanes = lanes / 2U;
      for (unsigned i = 0; i < dst_lanes; ++i) {
        const uint64_t sum =
            u ? (vn.GetU(esize, 2U * i) + vn.GetU(esize, 2U * i + 1U))
              : static_cast<uint64_t>(vn.GetS(esize, 2U * i) + vn.GetS(esize, 2U * i + 1U));
        out.SetU(dst_esize, i, (opcode == 0x06U) ? (acc.GetU(dst_esize, i) + sum) : sum);
      }
      out.Store(cpu, rd);
      return;
    }
  }

  // `XTN` / `XTN2` (`!u && opcode == 0x12`)
  if (!is_scalar && !u && opcode == 0x12U) {
    const unsigned dst_esize = 1U << size;
    const unsigned src_esize = dst_esize * 2U;
    const unsigned count = 8U / dst_esize;
    VReg vd = q ? VReg::Load(cpu, rd) : VReg{};
    for (unsigned i = 0; i < count; ++i) {
      vd.SetU(dst_esize, q ? (count + i) : i, vn.GetU(src_esize, i));
    }
    vd.Store(cpu, rd);
    return;
  }

  // Zero-compare (`CMGT #0`, `CMGE #0`, `CMEQ #0`, `CMLE #0`, `CMLT #0`) & `ABS`/`NEG`.
  if (opcode == 0x08U || opcode == 0x09U || opcode == 0x0AU || opcode == 0x0BU) {
    const unsigned esize = 1U << size;
    const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);
    for (unsigned i = 0; i < lanes; ++i) {
      const int64_t s = vn.GetS(esize, i);
      uint64_t r = 0ULL;
      if (opcode == 0x08U) {
        r = (u ? (s >= 0) : (s > 0)) ? LaneMask(esize) : 0ULL;
      } else if (opcode == 0x09U) {
        r = (u ? (s <= 0) : (s == 0)) ? LaneMask(esize) : 0ULL;
      } else if (opcode == 0x0AU && !u) {
        r = (s < 0) ? LaneMask(esize) : 0ULL;
      } else if (opcode == 0x0BU) {
        r = u ? static_cast<uint64_t>(-s) : static_cast<uint64_t>((s < 0) ? -s : s);
      }
      out.SetU(esize, i, r);
    }
    out.Store(cpu, rd);
    return;
  }

  // FP 2-reg misc (`FABS`, `FNEG`, `FSQRT`, `FRINT*`, `FCMEQ/GE/GT/LE/LT #0`, `SCVTF/UCVTF`,
  // `FCVT*`, `FRECPE`, `FRSQRTE`).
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

void ExecSimdAcrossLanes(CpuState* cpu, uint32_t insn, uint64_t pc, uint64_t insns) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const bool u = ((insn >> 29) & 1U) != 0U;
  const unsigned size = (insn >> 22) & 3U;
  const uint8_t opcode = static_cast<uint8_t>((insn >> 12) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);
  const VReg vn = VReg::Load(cpu, rn);
  VReg out{};

  if (opcode == 0x1BU) {  // ADDV
    const unsigned esize = 1U << size;
    const unsigned lanes = (q ? 16U : 8U) / esize;
    uint64_t sum = 0ULL;
    for (unsigned i = 0; i < lanes; ++i) {
      sum += vn.GetU(esize, i);
    }
    out.SetU(esize, 0U, sum);
    out.Store(cpu, rd);
    return;
  }
  if (opcode == 0x03U) {  // SADDLV / UADDLV
    const unsigned esize = 1U << size;
    const unsigned lanes = (q ? 16U : 8U) / esize;
    int64_t ssum = 0;
    uint64_t usum = 0ULL;
    for (unsigned i = 0; i < lanes; ++i) {
      ssum += vn.GetS(esize, i);
      usum += vn.GetU(esize, i);
    }
    out.SetU(esize * 2U, 0U, u ? usum : static_cast<uint64_t>(ssum));
    out.Store(cpu, rd);
    return;
  }
  if (opcode == 0x0AU || opcode == 0x1AU) {  // SMAXV/UMAXV (`0x0A`), SMINV/UMINV (`0x1A`)
    const unsigned esize = 1U << size;
    const unsigned lanes = (q ? 16U : 8U) / esize;
    const bool is_min = (opcode == 0x1AU);
    uint64_t best_u = vn.GetU(esize, 0U);
    int64_t best_s = vn.GetS(esize, 0U);
    for (unsigned i = 1U; i < lanes; ++i) {
      if (u) {
        best_u = is_min ? std::min(best_u, vn.GetU(esize, i)) : std::max(best_u, vn.GetU(esize, i));
      } else {
        best_s = is_min ? std::min(best_s, vn.GetS(esize, i)) : std::max(best_s, vn.GetS(esize, i));
      }
    }
    out.SetU(esize, 0U, u ? best_u : static_cast<uint64_t>(best_s));
    out.Store(cpu, rd);
    return;
  }

  // FMAXV / FMINV / FMAXNMV / FMINNMV (`f32` lanes).
  if (opcode == 0x0CU || opcode == 0x0FU || opcode == 0x1CU || opcode == 0x1FU) {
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
    return;
  }

  TrapUnknownFpSimd(cpu, pc, insns);
}

void ExecSimdShiftImm(CpuState* cpu, uint32_t insn, bool is_scalar, uint64_t pc,
                      uint64_t insns) noexcept {
  const bool q = is_scalar ? false : (((insn >> 30) & 1U) != 0U);
  const bool u = ((insn >> 29) & 1U) != 0U;
  const uint8_t immh = static_cast<uint8_t>((insn >> 19) & 0xFU);
  const uint8_t immb = static_cast<uint8_t>((insn >> 16) & 0x7U);
  const uint8_t opcode = static_cast<uint8_t>((insn >> 11) & 0x1FU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);
  if (immh == 0U) {
    TrapUnknownFpSimd(cpu, pc, insns);
    return;
  }

  const unsigned msb = 7U - static_cast<unsigned>(std::countl_zero(immh));
  const unsigned esize = 1U << msb;  // 1, 2, 4, or 8 bytes.
  const unsigned immhb = (static_cast<unsigned>(immh) << 3) | immb;
  const unsigned shift_l = immhb - (esize * 8U);
  const unsigned shift_r = (esize * 16U) - immhb;
  const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);

  const VReg vn = VReg::Load(cpu, rn);
  VReg vd = VReg::Load(cpu, rd);
  VReg out{};

  // Widening shift left (`SSHLL` / `USHLL`, `opcode == 0x14`).
  if (!is_scalar && opcode == 0x14U && esize <= 4U) {
    const unsigned dst_esize = esize * 2U;
    const unsigned count = 8U / esize;
    const unsigned base = q ? count : 0U;
    for (unsigned i = 0; i < count; ++i) {
      const uint64_t v =
          u ? vn.GetU(esize, base + i) : static_cast<uint64_t>(vn.GetS(esize, base + i));
      out.SetU(dst_esize, i, v << shift_l);
    }
    out.Store(cpu, rd);
    return;
  }

  // Narrowing shift right (`SHRN` / `RSHRN`, `opcode == 0x10`).
  if (!is_scalar && opcode == 0x10U && esize <= 4U) {
    const unsigned src_esize = esize * 2U;
    const unsigned count = 8U / esize;
    VReg dst = q ? vd : VReg{};
    const uint64_t round_add = u ? (uint64_t{1} << (shift_r - 1U)) : 0ULL;
    for (unsigned i = 0; i < count; ++i) {
      const uint64_t v = (vn.GetU(src_esize, i) + round_add) >> shift_r;
      dst.SetU(esize, q ? (count + i) : i, v);
    }
    dst.Store(cpu, rd);
    return;
  }

  for (unsigned i = 0; i < lanes; ++i) {
    const uint64_t ua = vn.GetU(esize, i);
    const int64_t sa = vn.GetS(esize, i);
    uint64_t r = 0ULL;
    switch (opcode) {
      case 0x00U:  // SSHR / USHR
        r = u ? ((shift_r >= esize * 8U) ? 0ULL : (ua >> shift_r))
              : static_cast<uint64_t>((shift_r >= esize * 8U) ? (sa < 0 ? -1 : 0)
                                                              : (sa >> shift_r));
        break;
      case 0x02U:  // SSRA / USRA
        r = vd.GetU(esize, i) +
            (u ? ((shift_r >= esize * 8U) ? 0ULL : (ua >> shift_r))
               : static_cast<uint64_t>((shift_r >= esize * 8U) ? (sa < 0 ? -1 : 0)
                                                               : (sa >> shift_r)));
        break;
      case 0x04U: {  // SRSHR / URSHR
        const uint64_t shifted =
            u ? ((shift_r >= esize * 8U) ? 0ULL : (ua >> shift_r))
              : static_cast<uint64_t>((shift_r >= esize * 8U) ? (sa < 0 ? -1 : 0)
                                                              : (sa >> shift_r));
        const bool round_bit = (shift_r <= esize * 8U) && (((ua >> (shift_r - 1U)) & 1ULL) != 0ULL);
        r = shifted + (round_bit ? 1ULL : 0ULL);
        break;
      }
      case 0x08U:  // SRI (`u == 1`)
      {
        const uint64_t mask = (shift_r >= esize * 8U) ? 0ULL : (LaneMask(esize) >> shift_r);
        const uint64_t shifted = (shift_r >= esize * 8U) ? 0ULL : (ua >> shift_r);
        r = (vd.GetU(esize, i) & ~mask) | (shifted & mask);
        break;
      }
      case 0x0AU:  // SHL (`!u`) / SLI (`u`)
        if (u) {
          const uint64_t mask = (LaneMask(esize) << shift_l) & LaneMask(esize);
          r = (vd.GetU(esize, i) & ~mask) | ((ua << shift_l) & mask);
        } else {
          r = ua << shift_l;
        }
        break;
      case 0x1CU:  // SCVTF / UCVTF fixed-point
      case 0x1FU:  // FCVTZS / FCVTZU fixed-point
      {
        A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
        const uint8_t fbits = static_cast<uint8_t>(shift_r);
        if (opcode == 0x1CU) {
          r = (esize == 8U) ? A64IntToF64(ua, !u, true, fbits, st)
                            : A64IntToF32(static_cast<uint32_t>(ua), !u, false, fbits, st);
        } else {
          r = (esize == 8U) ? A64F64ToInt(ua, !u, true, fbits, A64FpRoundMode::ZERO, st)
                            : A64F32ToInt(static_cast<uint32_t>(ua), !u, false, fbits,
                                          A64FpRoundMode::ZERO, st);
        }
        SetA64Fpsr(*cpu, st.fpsr);
        break;
      }
      default:
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
    }
    out.SetU(esize, i, r);
  }
  out.Store(cpu, rd);
}

void ExecSimdThreeDiff(CpuState* cpu, uint32_t insn, uint64_t pc, uint64_t insns) noexcept {
  const bool q = ((insn >> 30) & 1U) != 0U;
  const bool u = ((insn >> 29) & 1U) != 0U;
  const unsigned size = (insn >> 22) & 3U;
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t opcode = static_cast<uint8_t>((insn >> 12) & 0xFU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);
  if (size > 2U) {
    TrapUnknownFpSimd(cpu, pc, insns);
    return;
  }

  const unsigned esize = 1U << size;
  const unsigned dst_esize = esize * 2U;
  const unsigned count = 8U / esize;
  const unsigned base = q ? count : 0U;
  const VReg vn = VReg::Load(cpu, rn);
  const VReg vm = VReg::Load(cpu, rm);
  const VReg vd = VReg::Load(cpu, rd);
  VReg out{};

  for (unsigned i = 0; i < count; ++i) {
    const uint64_t ua = vn.GetU(esize, base + i);
    const uint64_t ub = vm.GetU(esize, base + i);
    const int64_t sa = vn.GetS(esize, base + i);
    const int64_t sb = vm.GetS(esize, base + i);
    const uint64_t wa = vn.GetU(dst_esize, i);
    const uint64_t acc = vd.GetU(dst_esize, i);
    uint64_t r = 0ULL;

    switch (opcode) {
      case 0x0U:  // SADDL / UADDL
        r = u ? (ua + ub) : static_cast<uint64_t>(sa + sb);
        break;
      case 0x1U:  // SADDW / UADDW
        r = wa + (u ? ub : static_cast<uint64_t>(sb));
        break;
      case 0x2U:  // SSUBL / USUBL
        r = u ? (ua - ub) : static_cast<uint64_t>(sa - sb);
        break;
      case 0x3U:  // SSUBW / USUBW
        r = wa - (u ? ub : static_cast<uint64_t>(sb));
        break;
      case 0x8U:  // SMLAL / UMLAL
        r = acc + (u ? (ua * ub) : static_cast<uint64_t>(sa * sb));
        break;
      case 0xAU:  // SMLSL / UMLSL
        r = acc - (u ? (ua * ub) : static_cast<uint64_t>(sa * sb));
        break;
      case 0xCU:  // SMULL / UMULL
        r = u ? (ua * ub) : static_cast<uint64_t>(sa * sb);
        break;
      default:
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
    }
    out.SetU(dst_esize, i, r);
  }
  out.Store(cpu, rd);
}

void ExecSimdIndexedElem(CpuState* cpu, uint32_t insn, bool is_scalar, uint64_t pc,
                         uint64_t insns) noexcept {
  const bool q = is_scalar ? false : (((insn >> 30) & 1U) != 0U);
  const bool u = ((insn >> 29) & 1U) != 0U;
  const unsigned size = (insn >> 22) & 3U;
  const uint8_t opcode = static_cast<uint8_t>((insn >> 12) & 0xFU);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rd = static_cast<uint8_t>(insn & 0x1FU);
  const bool h = ((insn >> 11) & 1U) != 0U;
  const bool l = ((insn >> 21) & 1U) != 0U;
  const bool m = ((insn >> 20) & 1U) != 0U;

  const bool is_fp = (opcode == 0x1U || opcode == 0x5U || opcode == 0x9U);
  const unsigned esize = is_fp ? (((size & 1U) != 0U) ? 8U : 4U) : (1U << size);
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & ((esize == 2U) ? 0xFU : 0x1FU));
  unsigned idx = 0U;
  if (esize == 2U) {
    idx = (static_cast<unsigned>(h) << 2) | (static_cast<unsigned>(l) << 1) |
          static_cast<unsigned>(m);
  } else if (esize == 4U) {
    idx = (static_cast<unsigned>(h) << 1) | static_cast<unsigned>(l);
  } else {
    idx = static_cast<unsigned>(h);
  }

  const VReg vn = VReg::Load(cpu, rn);
  const VReg vm = VReg::Load(cpu, rm);
  const VReg vd = VReg::Load(cpu, rd);
  VReg out{};

  if (is_fp) {
    A64FpState st{A64Fpcr(*cpu), A64Fpsr(*cpu)};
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
    return;
  }

  // Integer MUL / MLA / MLS by element (`opcode == 0x8, 0x0, 0x4`).
  const unsigned lanes = is_scalar ? 1U : ((q ? 16U : 8U) / esize);
  const uint64_t elem = vm.GetU(esize, idx);
  for (unsigned i = 0; i < lanes; ++i) {
    const uint64_t a = vn.GetU(esize, i);
    const uint64_t acc = vd.GetU(esize, i);
    if (opcode == 0x8U) {
      out.SetU(esize, i, a * elem);
    } else if (opcode == 0x0U) {
      out.SetU(esize, i, acc + (a * elem));
    } else if (opcode == 0x4U) {
      out.SetU(esize, i, acc - (a * elem));
    } else {
      TrapUnknownFpSimd(cpu, pc, insns);
      return;
    }
  }
  out.Store(cpu, rd);
}

void ExecSimdLdStMulti(CpuState* cpu, uint32_t insn, uint64_t pc, uint64_t insns) noexcept {
  auto* env = static_cast<A64RuntimeEnv*>(cpu->machine_ptr);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return;
  }

  const bool q = ((insn >> 30) & 1U) != 0U;
  const bool is_load = ((insn >> 22) & 1U) != 0U;
  const bool post_idx = ((insn >> 23) & 1U) != 0U;
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t opcode = static_cast<uint8_t>((insn >> 12) & 0xFU);
  const unsigned size = (insn >> 10) & 3U;
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rt = static_cast<uint8_t>(insn & 0x1FU);

  unsigned rpt = 1U;
  unsigned selem = 1U;
  switch (opcode) {
    case 0x0U:
      selem = 4U;
      break;  // LD4/ST4
    case 0x2U:
      rpt = 4U;
      break;  // LD1/ST1 (4 regs)
    case 0x4U:
      selem = 3U;
      break;  // LD3/ST3
    case 0x6U:
      rpt = 3U;
      break;  // LD1/ST1 (3 regs)
    case 0x7U:
      rpt = 1U;
      break;  // LD1/ST1 (1 reg)
    case 0x8U:
      selem = 2U;
      break;  // LD2/ST2
    case 0xAU:
      rpt = 2U;
      break;  // LD1/ST1 (2 regs)
    default:
      TrapUnknownFpSimd(cpu, pc, insns);
      return;
  }

  const unsigned esize = 1U << size;
  const unsigned reg_bytes = q ? 16U : 8U;
  const unsigned elems = reg_bytes / esize;
  const unsigned total_bytes = rpt * selem * reg_bytes;
  const Addr base_addr = cpu->gpr[rn];

  std::array<uint8_t, 64> buf{};
  if (is_load) {
    if (!env->mmu->LoadBytes(*cpu, *env->sysregs, base_addr, buf.data(), total_bytes, false,
                             &env->gdb_watch_info)) {
      cpu->pc = pc;
      cpu->instret += insns;
      cpu->exec_budget = 0;
      return;
    }
    size_t off = 0U;
    for (unsigned r = 0; r < rpt; ++r) {
      std::array<VReg, 4> regs{};
      for (unsigned e = 0; e < elems; ++e) {
        for (unsigned s = 0; s < selem; ++s) {
          std::memcpy(regs[s].b.data() + e * esize, buf.data() + off, esize);
          off += esize;
        }
      }
      for (unsigned s = 0; s < selem; ++s) {
        regs[s].Store(cpu, static_cast<uint8_t>((rt + r + s) & 31U));
      }
    }
  } else {
    size_t off = 0U;
    for (unsigned r = 0; r < rpt; ++r) {
      std::array<VReg, 4> regs{};
      for (unsigned s = 0; s < selem; ++s) {
        regs[s] = VReg::Load(cpu, static_cast<uint8_t>((rt + r + s) & 31U));
      }
      for (unsigned e = 0; e < elems; ++e) {
        for (unsigned s = 0; s < selem; ++s) {
          std::memcpy(buf.data() + off, regs[s].b.data() + e * esize, esize);
          off += esize;
        }
      }
    }
    if (!env->mmu->StoreBytes(*cpu, *env->sysregs, base_addr, buf.data(), total_bytes, false,
                              &env->gdb_watch_info)) {
      cpu->pc = pc;
      cpu->instret += insns;
      cpu->exec_budget = 0;
      return;
    }
  }

  if (post_idx) {
    const uint64_t inc = (rm == 31U) ? total_bytes : cpu->gpr[rm];
    cpu->gpr[rn] = base_addr + inc;
  }
}

void ExecSimdLdStSingle(CpuState* cpu, uint32_t insn, uint64_t pc, uint64_t insns) noexcept {
  auto* env = static_cast<A64RuntimeEnv*>(cpu->machine_ptr);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return;
  }

  const bool q = ((insn >> 30) & 1U) != 0U;
  const bool post_idx = ((insn >> 23) & 1U) != 0U;
  const bool is_load = ((insn >> 22) & 1U) != 0U;
  const bool r_bit = ((insn >> 21) & 1U) != 0U;
  const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  const uint8_t opcode = static_cast<uint8_t>((insn >> 13) & 7U);
  const bool s_bit = ((insn >> 12) & 1U) != 0U;
  const unsigned size = (insn >> 10) & 3U;
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  const uint8_t rt = static_cast<uint8_t>(insn & 0x1FU);

  const unsigned selem = (((opcode & 1U) << 1) | static_cast<unsigned>(r_bit)) + 1U;
  const bool replicate = is_load && ((opcode >> 1) == 3U);

  unsigned scale = 0U;
  unsigned index = 0U;
  if (replicate) {
    scale = size;
  } else {
    switch (opcode >> 1) {
      case 0U:
        scale = 0U;
        index = (static_cast<unsigned>(q) << 3) | (static_cast<unsigned>(s_bit) << 2) | size;
        break;
      case 1U:
        scale = 1U;
        index = (static_cast<unsigned>(q) << 2) | (static_cast<unsigned>(s_bit) << 1) | (size >> 1);
        break;
      case 2U:
        if ((size & 1U) == 0U) {
          scale = 2U;
          index = (static_cast<unsigned>(q) << 1) | static_cast<unsigned>(s_bit);
        } else {
          scale = 3U;
          index = static_cast<unsigned>(q);
        }
        break;
      default:
        TrapUnknownFpSimd(cpu, pc, insns);
        return;
    }
  }

  const unsigned esize = 1U << scale;
  const unsigned total_bytes = selem * esize;
  const Addr base_addr = cpu->gpr[rn];
  std::array<uint8_t, 32> buf{};

  if (is_load) {
    if (!env->mmu->LoadBytes(*cpu, *env->sysregs, base_addr, buf.data(), total_bytes, false,
                             &env->gdb_watch_info)) {
      cpu->pc = pc;
      cpu->instret += insns;
      cpu->exec_budget = 0;
      return;
    }
    for (unsigned s = 0; s < selem; ++s) {
      const uint8_t reg = static_cast<uint8_t>((rt + s) & 31U);
      uint64_t elem = 0ULL;
      std::memcpy(&elem, buf.data() + s * esize, esize);
      if (replicate) {
        VReg v{};
        const unsigned lanes = (q ? 16U : 8U) / esize;
        for (unsigned l = 0; l < lanes; ++l) {
          v.SetU(esize, l, elem);
        }
        v.Store(cpu, reg);
      } else {
        VReg v = VReg::Load(cpu, reg);
        v.SetU(esize, index, elem);
        v.Store(cpu, reg);
      }
    }
  } else {
    for (unsigned s = 0; s < selem; ++s) {
      const VReg v = VReg::Load(cpu, static_cast<uint8_t>((rt + s) & 31U));
      std::memcpy(buf.data() + s * esize, v.b.data() + index * esize, esize);
    }
    if (!env->mmu->StoreBytes(*cpu, *env->sysregs, base_addr, buf.data(), total_bytes, false,
                              &env->gdb_watch_info)) {
      cpu->pc = pc;
      cpu->instret += insns;
      cpu->exec_budget = 0;
      return;
    }
  }

  if (post_idx) {
    const uint64_t inc = (rm == 31U) ? total_bytes : cpu->gpr[rm];
    cpu->gpr[rn] = base_addr + inc;
  }
}

}  // namespace

uint64_t HelperA64FpExec(CpuState* cpu, uint64_t group, uint64_t insn, uint64_t pc,
                         uint64_t insns) noexcept {
  ExecScalarFp(cpu, static_cast<A64FpGroup>(group), static_cast<uint32_t>(insn), pc, insns);
  return 0ULL;
}

uint64_t HelperA64SimdExec(CpuState* cpu, uint64_t group, uint64_t raw_insn, uint64_t pc,
                           uint64_t insns) noexcept {
  const uint32_t insn = static_cast<uint32_t>(raw_insn);
  switch (static_cast<A64SimdGroup>(group)) {
    case A64SimdGroup::COPY:
      ExecSimdCopy(cpu, insn, pc, insns);
      break;
    case A64SimdGroup::PERM:
      ExecSimdPerm(cpu, insn, pc, insns);
      break;
    case A64SimdGroup::EXT:
      ExecSimdExt(cpu, insn);
      break;
    case A64SimdGroup::TBL:
      ExecSimdTbl(cpu, insn);
      break;
    case A64SimdGroup::MOD_IMM:
      ExecSimdModImm(cpu, insn);
      break;
    case A64SimdGroup::THREE_SAME:
      ExecSimdThreeSame(cpu, insn, /*is_scalar=*/false, pc, insns);
      break;
    case A64SimdGroup::THREE_DIFF:
      ExecSimdThreeDiff(cpu, insn, pc, insns);
      break;
    case A64SimdGroup::TWO_REG_MISC:
      ExecSimdTwoRegMisc(cpu, insn, /*is_scalar=*/false, pc, insns);
      break;
    case A64SimdGroup::ACROSS_LANES:
      ExecSimdAcrossLanes(cpu, insn, pc, insns);
      break;
    case A64SimdGroup::SHIFT_IMM:
      ExecSimdShiftImm(cpu, insn, /*is_scalar=*/false, pc, insns);
      break;
    case A64SimdGroup::INDEXED_ELEM:
      ExecSimdIndexedElem(cpu, insn, /*is_scalar=*/false, pc, insns);
      break;
    case A64SimdGroup::SCALAR_OPS: {
      // Dispatch scalar AdvSIMD encodings strictly by their architectural fixed
      // bit signatures: `bits[28:24] == 0x1F` (`shift_imm` / `indexed_elem`) vs
      // `0x1E` (`three_same` / `two_reg_misc`). Checking `bits[28:24]` first
      // prevents `simd_scalar_shift_imm` with `immh<2> == 1` (bit 21) from
      // colliding with `simd_scalar_three_same`.
      const uint32_t op_hi = (insn >> 24) & 0x1FU;
      if (op_hi == 0x1FU) {
        if (((insn >> 10) & 1U) != 0U) {
          ExecSimdShiftImm(cpu, insn, /*is_scalar=*/true, pc, insns);
        } else {
          ExecSimdIndexedElem(cpu, insn, /*is_scalar=*/true, pc, insns);
        }
      } else if (op_hi == 0x1EU) {
        if (((insn >> 10) & 1U) != 0U) {
          ExecSimdThreeSame(cpu, insn, /*is_scalar=*/true, pc, insns);
        } else if (((insn >> 10) & 3U) == 2U && ((insn >> 17) & 0x1FU) == 0x10U) {
          ExecSimdTwoRegMisc(cpu, insn, /*is_scalar=*/true, pc, insns);
        } else {
          TrapUnknownFpSimd(cpu, pc, insns);
        }
      } else {
        TrapUnknownFpSimd(cpu, pc, insns);
      }
      break;
    }
    case A64SimdGroup::LDST_MULTI:
      ExecSimdLdStMulti(cpu, insn, pc, insns);
      break;
    case A64SimdGroup::LDST_SINGLE:
      ExecSimdLdStSingle(cpu, insn, pc, insns);
      break;
  }
  return 0ULL;
}

}  // namespace prism
