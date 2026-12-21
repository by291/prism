#pragma once

// =============================================================================
// core/arch/aarch64/a64_simd_helpers.hpp — AArch64 Scalar FP & ASIMD/NEON Helpers
// =============================================================================
//
// C-ABI execution helpers for ARMv8.0-A scalar floating-point (`F32`/`F64`/
// `F16` convert) and 128-bit Advanced SIMD (NEON) instructions:
//   - All vector registers live in `CpuState::fpr[r]` (low 64 bits) and
//     `CpuState::vreg_hi[r]` (high 64 bits).
//   - Scalar writes strictly zero bits `[127:size]` per ARMv8-A rules.
//   - Structure load/store helpers (`LD1..LD4`/`ST1..ST4`) execute through
//     `A64Mmu::LoadBytes`/`StoreBytes` with precise pre-mutation abort semantics.
// =============================================================================

#include <cstdint>

#include "core/cpu/cpu_state.hpp"

namespace prism {

// Coarse dispatch groups for `HelperA64FpExec` and `HelperA64SimdExec`.
enum class A64FpGroup : uint32_t {
  DATA_PROC_1 = 0,  // FMOV, FABS, FNEG, FSQRT, FCVT, FRINT*
  DATA_PROC_2 = 1,  // FMUL, FDIV, FADD, FSUB, FMAX, FMIN, FMAXNM, FMINNM, FNMUL
  DATA_PROC_3 = 2,  // FMADD, FMSUB, FNMADD, FNMSUB
  COMPARE = 3,      // FCMP, FCMPE, FCCMP, FCCMPE (writes `A64Nzcv(cpu)`!)
  COND_SEL = 4,     // FCSEL
  IMM = 5,          // FMOV (immediate)
  INT_CVT = 6,      // FMOV (gen), SCVTF, UCVTF, FCVT{N,P,M,Z,A}{S,U} (int & fixed)
};

enum class A64SimdGroup : uint32_t {
  COPY = 0,          // DUP (elem/gen), INS (elem/gen), UMOV, SMOV
  PERM = 1,          // ZIP1/2, UZP1/2, TRN1/2
  EXT = 2,           // EXT
  TBL = 3,           // TBL, TBX
  MOD_IMM = 4,       // MOVI, MVNI, ORR/BIC imm, FMOV imm (vector)
  THREE_SAME = 5,    // Vector 3-same integer & FP ops (ADD, SUB, AND, BSL, FADD, FMLA, ...)
  THREE_DIFF = 6,    // Widening/narrowing 3-different (ADDL, SUBL, SMULL, UMULL, SMLAL, ...)
  TWO_REG_MISC = 7,  // CNT, REV16/32/64, NOT, RBIT, CLZ, CLS, ABS, NEG, FCVT*, FRINT*, ...
  ACROSS_LANES = 8,  // ADDV, SMAXV, UMAXV, SMINV, UMINV, SADDLV, UADDLV, FMAXV, FMINV, ...
  SHIFT_IMM = 9,     // SHL, SSHR, USHR, SRSHR, URSHR, SSRA, USRA, SHRN, SSHLL, USHLL, SLI, SRI, ...
  INDEXED_ELEM = 10,  // MUL, MLA, MLS, SMULL, UMULL, SMLAL, UMLAL, FMUL, FMLA, FMLS (by elem)
  SCALAR_OPS = 11,    // Scalar 3-same, 2-reg misc, pairwise, shift-imm, indexed elem
  LDST_MULTI = 12,    // LD1..LD4 / ST1..ST4 (multiple structures)
  LDST_SINGLE = 13,   // LD1..LD4 / ST1..ST4 (single structure) & LD1R..LD4R
};

// C-ABI entry point for scalar FP instructions (`A64FpGroup`).
uint64_t HelperA64FpExec(CpuState* cpu, uint64_t group, uint64_t insn, uint64_t pc,
                         uint64_t insns) noexcept;

// C-ABI entry point for 128-bit ASIMD/NEON instructions (`A64SimdGroup`).
uint64_t HelperA64SimdExec(CpuState* cpu, uint64_t group, uint64_t insn, uint64_t pc,
                           uint64_t insns) noexcept;

}  // namespace prism
