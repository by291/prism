#pragma once

// =============================================================================
// core/arch/x86_64/x86_fp_helpers.hpp — x86_64 SSE FP, 80-bit x87 & CRC32 Core
// =============================================================================
//
// Deterministic x86_64 floating-point, x87 extended-precision, and SSE4.2
// CRC32C primitives layered over `core/cpu/softfp.hpp` and
// `core/cpu/softfp_f80.hpp`:
//   - `X86SseFpState` & scalar/lane SSE/SSE2/SSE4.1 FP operations (`f32`/`f64`)
//     implementing Intel SDM Vol. 1 `MXCSR.{DAZ,FTZ,DE,RC,IM..PM}` semantics,
//     negative QNaN Indefinite, operand-2 tie/NaN `MIN`/`MAX`, 12-bit+ flag-free
//     `RCP`/`RSQRT`, `ROUND*` imm8 overrides, `CMP*` predicates `0..7`,
//     `COMI*`/`UCOMI*` RFLAGS output, signed-int-indefinite conversions, and
//     guarded host HardFloat fast paths when `RM == RN && !FTZ && !DAZ &&
//     all_masked && PE == 1`.
//   - Complete 80-bit `x87` architectural core operating on `X86FpuState`:
//     stack push/pop with `#IS`, `FCW.PC`-aware arithmetic, `FSQRT`/`FCHS`/
//     `FABS`/`FRNDINT`/`FPREM`/`FPREM1`/`FSCALE`/`FXTRACT`, compares (`FCOM*`/
//     `FUCOM*`/`FCOMI*`/`FTST`/`FXAM`), `FCMOVcc`, exact 80-bit constants,
//     `FXCH`/`FFREE`/`FDECSTP`/`FINCSTP`, `FNINIT`/`FLDCW`/`FNCLEX`, 28-byte
//     `FNSTENV`/`FLDENV`, 108-byte `FNSAVE`/`FRSTOR`, and transcendentals
//     (`FSIN`/`FCOS`/`FSINCOS`/`FPTAN`/`FPATAN`/`FYL2X`/`FYL2XP1`/`F2XM1`).
//   - `X86Crc32`: SSE4.2 Castagnoli CRC32C (`0x82F6'3B78U`) for 1/2/4/8 bytes.
// =============================================================================

#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/softfp_f80.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// SSE / SSE2 / SSE4.1 Floating-Point Adapter (`MXCSR` + `#XM` Reporting)
// -----------------------------------------------------------------------------

// Per-instruction SSE FP execution context holding live `MXCSR` and the newly
// raised sticky exception flags `[5:0]` so callers can trap `#XM` before
// committing destinations or updating `MXCSR`.
struct X86SseFpState {
  uint32_t mxcsr = static_cast<uint32_t>(kX86DefaultMxcsr);
  uint32_t new_exc = 0U;  // Newly raised `MXCSR[5:0]` bits from current op(s).

  constexpr bool Daz() const noexcept { return (mxcsr & kX86MxcsrDaz) != 0U; }
  constexpr bool Ftz() const noexcept { return (mxcsr & kX86MxcsrFtz) != 0U; }
  constexpr uint32_t RcBits() const noexcept {
    return (mxcsr & kX86MxcsrRcMask) >> kX86MxcsrRcShift;
  }
  constexpr uint32_t ExcMaskBits() const noexcept { return (mxcsr >> 7) & kX86MxcsrExcMask; }
  constexpr bool HasUnmaskedException() const noexcept { return (new_exc & ~ExcMaskBits()) != 0U; }
  constexpr void CommitFlagsToMxcsr() noexcept { mxcsr |= (new_exc & kX86MxcsrExcMask); }
  constexpr void ClearNewExc() noexcept { new_exc = 0U; }
};

// Single-precision (`f32`) SSE / SSE4.1 operations.
uint32_t X86F32Add(uint32_t a, uint32_t b, X86SseFpState& st) noexcept;
uint32_t X86F32Sub(uint32_t a, uint32_t b, X86SseFpState& st) noexcept;
uint32_t X86F32Mul(uint32_t a, uint32_t b, X86SseFpState& st) noexcept;
uint32_t X86F32Div(uint32_t a, uint32_t b, X86SseFpState& st) noexcept;
uint32_t X86F32Sqrt(uint32_t a, X86SseFpState& st) noexcept;
uint32_t X86F32Min(uint32_t a, uint32_t b, X86SseFpState& st) noexcept;
uint32_t X86F32Max(uint32_t a, uint32_t b, X86SseFpState& st) noexcept;
uint32_t X86F32Rcp(uint32_t a, X86SseFpState& st) noexcept;
uint32_t X86F32Rsqrt(uint32_t a, X86SseFpState& st) noexcept;
uint32_t X86F32Round(uint32_t a, uint8_t imm8, X86SseFpState& st) noexcept;
uint32_t X86F32CmpMask(uint32_t a, uint32_t b, uint8_t pred, X86SseFpState& st) noexcept;
uint64_t X86F32ComiRflags(uint32_t a, uint32_t b, bool signaling, X86SseFpState& st) noexcept;

// Double-precision (`f64`) SSE2 / SSE4.1 operations.
uint64_t X86F64Add(uint64_t a, uint64_t b, X86SseFpState& st) noexcept;
uint64_t X86F64Sub(uint64_t a, uint64_t b, X86SseFpState& st) noexcept;
uint64_t X86F64Mul(uint64_t a, uint64_t b, X86SseFpState& st) noexcept;
uint64_t X86F64Div(uint64_t a, uint64_t b, X86SseFpState& st) noexcept;
uint64_t X86F64Sqrt(uint64_t a, X86SseFpState& st) noexcept;
uint64_t X86F64Min(uint64_t a, uint64_t b, X86SseFpState& st) noexcept;
uint64_t X86F64Max(uint64_t a, uint64_t b, X86SseFpState& st) noexcept;
uint64_t X86F64Round(uint64_t a, uint8_t imm8, X86SseFpState& st) noexcept;
uint64_t X86F64CmpMask(uint64_t a, uint64_t b, uint8_t pred, X86SseFpState& st) noexcept;
uint64_t X86F64ComiRflags(uint64_t a, uint64_t b, bool signaling, X86SseFpState& st) noexcept;

// Precision and signed integer conversions (`CVT*`).
// For `is_64bit == false`, `X86F32ToInt`/`X86F64ToInt` return zero-extended
// 32-bit signed integers (`0x8000'0000ULL` indefinite on invalid/overflow).
uint64_t X86F32ToF64(uint32_t a, X86SseFpState& st) noexcept;
uint32_t X86F64ToF32(uint64_t a, X86SseFpState& st) noexcept;
uint32_t X86IntToF32(uint64_t val, bool is_64bit, X86SseFpState& st) noexcept;
uint64_t X86IntToF64(uint64_t val, bool is_64bit, X86SseFpState& st) noexcept;
uint64_t X86F32ToInt(uint32_t a, bool is_64bit, bool truncate, X86SseFpState& st) noexcept;
uint64_t X86F64ToInt(uint64_t a, bool is_64bit, bool truncate, X86SseFpState& st) noexcept;

// -----------------------------------------------------------------------------
// 80-Bit `x87` Architectural Core (`X86FpuState`)
// -----------------------------------------------------------------------------

enum class X87ExecResult : uint8_t {
  OK = 0,
  FAULT_MF = 1,  // Pending unmasked x87 exception (`fpu.HasPendingUnmaskedException()`).
};

enum class X87ArithOp : uint8_t {
  ADD = 0,
  SUB = 1,   // `dst - src`
  SUBR = 2,  // `src - dst`
  MUL = 3,
  DIV = 4,   // `dst / src`
  DIVR = 5,  // `src / dst`
};

enum class X87Const : uint8_t {
  ONE = 0,   // FLD1:   +1.0
  L2T = 1,   // FLDL2T: log2(10)
  L2E = 2,   // FLDL2E: log2(e)
  PI = 3,    // FLDPI:  pi
  LG2 = 4,   // FLDLG2: log10(2)
  LN2 = 5,   // FLDLN2: ln(2)
  ZERO = 6,  // FLDZ:   +0.0
};

// Stack push/pop with `#IS` (`IE|SF|C1` on overflow; `IE|SF`, clear `C1` on underflow).
X87ExecResult X87Push(X86FpuState& fpu, softfp::Float80 val) noexcept;
X87ExecResult X87Pop(X86FpuState& fpu) noexcept;

// Arithmetic honoring `FCW.RC` and `FCW.PC` (`24`/`53`/`64` bits).
X87ExecResult X87ArithMem(X86FpuState& fpu, X87ArithOp op, softfp::Float80 mem_val) noexcept;
X87ExecResult X87ArithReg(X86FpuState& fpu, X87ArithOp op, uint8_t dst_st, uint8_t src_st,
                          bool pop) noexcept;
X87ExecResult X87Sqrt(X86FpuState& fpu) noexcept;
X87ExecResult X87Chs(X86FpuState& fpu) noexcept;
X87ExecResult X87Abs(X86FpuState& fpu) noexcept;
X87ExecResult X87RndInt(X86FpuState& fpu) noexcept;
X87ExecResult X87Prem(X86FpuState& fpu, bool ieee_nearest) noexcept;
X87ExecResult X87Scale(X86FpuState& fpu) noexcept;
X87ExecResult X87Extract(X86FpuState& fpu) noexcept;

// Compares, classification, and conditional moves.
X87ExecResult X87Compare(X86FpuState& fpu, softfp::Float80 b, bool unordered,
                         uint8_t pop_count) noexcept;
X87ExecResult X87CompareReg(X86FpuState& fpu, uint8_t st_i, bool unordered,
                            uint8_t pop_count) noexcept;
uint64_t X87CompareRflags(X86FpuState& fpu, uint8_t st_i, bool unordered, bool pop,
                          X87ExecResult* result_out = nullptr) noexcept;
X87ExecResult X87Fxam(X86FpuState& fpu) noexcept;
X87ExecResult X87Cmov(X86FpuState& fpu, uint8_t st_i, bool cond_true) noexcept;

// Constants and register-stack manipulation.
X87ExecResult X87LoadConst(X86FpuState& fpu, X87Const id) noexcept;
X87ExecResult X87Fxch(X86FpuState& fpu, uint8_t st_i) noexcept;
X87ExecResult X87Ffree(X86FpuState& fpu, uint8_t st_i, bool pop) noexcept;
X87ExecResult X87Fdecstp(X86FpuState& fpu) noexcept;
X87ExecResult X87Fincstp(X86FpuState& fpu) noexcept;

// Control and 32-bit protected-mode environment serialization (`28B`/`108B`).
X87ExecResult X87Fninit(X86FpuState& fpu) noexcept;
X87ExecResult X87Fldcw(X86FpuState& fpu, uint16_t cw) noexcept;
X87ExecResult X87Fnclex(X86FpuState& fpu) noexcept;
void X87SaveEnv28(const X86FpuState& fpu, uint8_t out[28]) noexcept;
void X87LoadEnv28(X86FpuState& fpu, const uint8_t in[28]) noexcept;
void X87Save108(X86FpuState& fpu, uint8_t out[108]) noexcept;
void X87Load108(X86FpuState& fpu, const uint8_t in[108]) noexcept;

// Transcendentals (`|ST(0)| >= 2^63` sets `FSW.C2 = 1` without mutating stack
// for `FSIN`/`FCOS`/`FSINCOS`/`FPTAN`).
X87ExecResult X87Sin(X86FpuState& fpu) noexcept;
X87ExecResult X87Cos(X86FpuState& fpu) noexcept;
X87ExecResult X87SinCos(X86FpuState& fpu) noexcept;
X87ExecResult X87Ptan(X86FpuState& fpu) noexcept;
X87ExecResult X87Patan(X86FpuState& fpu) noexcept;
X87ExecResult X87Yl2x(X86FpuState& fpu) noexcept;
X87ExecResult X87Yl2xp1(X86FpuState& fpu) noexcept;
X87ExecResult X87F2xm1(X86FpuState& fpu) noexcept;

// -----------------------------------------------------------------------------
// SSE4.2 Castagnoli `CRC32`
// -----------------------------------------------------------------------------

uint32_t X86Crc32(uint32_t acc, uint64_t data, uint8_t bytes) noexcept;

}  // namespace prism
