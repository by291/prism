// =============================================================================
// tests/unit/test_fp_helpers.cpp — Pure-C++20 SoftFP & RV64F/D Helper Tests
// =============================================================================
//
// Directly exercises all 5 RV64F/D C-ABI runtime helpers (`HelperFpArith`,
// `HelperFpFma`, `HelperFpCmp`, `HelperFpCvt`, `HelperFpMarkDirty`) against
// IEEE 754-2008 and RISC-V Unprivileged Spec §§11–12 corner cases:
//   - Single-precision NaN-boxing on writes and NaN-box checking on reads
//   - All 5 rounding modes (`RNE`, `RTZ`, `RDN`, `RUP`, `RMM`) + dynamic `frm`
//   - `FMIN`/`FMAX` signed-zero ordering and quiet/signaling NaN handling
//   - Fused multiply-add (`FMADD`/`FMSUB`/`FNMSUB`/`FNMADD`) single rounding
//   - `FEQ`/`FLT`/`FLE` flag rules and 10-bit `FCLASS` classification
//   - All 18 `FCVT` variants, overflow/NaN saturation, and RV64 `Sext32` on `.WU`
//   - Sticky `fflags` accumulation and `mstatus.FS` dirtying transitions
// =============================================================================

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>

#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/arch/riscv/rv_defs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/softfp.hpp"
#include "core/cpu/softfp_f80.hpp"

namespace {

using prism::CpuState;
using prism::CsrBank;
using prism::FpArithOp;
using prism::FpCmpOp;
using prism::FpCvtOp;
using prism::FpFmaOp;
using prism::IsaConfig;
using prism::PackFpArg;
using prism::PrivMode;
using prism::RuntimeEnv;

constexpr uint64_t kBoxPrefix = 0xFFFF'FFFF'0000'0000ULL;
constexpr uint64_t kCanonNanF32 = kBoxPrefix | 0x7FC0'0000ULL;
constexpr uint64_t kCanonNanF64 = 0x7FF8'0000'0000'0000ULL;

constexpr uint32_t kFlagNx = 0x01U;
constexpr uint32_t kFlagDz = 0x08U;
constexpr uint32_t kFlagNv = 0x10U;

constexpr uint8_t kRmRne = 0U;
constexpr uint8_t kRmRtz = 1U;
constexpr uint8_t kRmRdn = 2U;
constexpr uint8_t kRmRup = 3U;
constexpr uint8_t kRmRmm = 4U;
constexpr uint8_t kRmDyn = 7U;

uint64_t BoxF32(float v) {
  return kBoxPrefix | static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
}

uint64_t BitsF64(double v) {
  return std::bit_cast<uint64_t>(v);
}

TEST(FpHelpersTest, SinglePrecisionArithmeticAndNanBoxing) {
  CpuState cpu{};

  // Basic NaN-boxed `FADD.S` (`1.5f + 2.25f = 3.75f`).
  const uint64_t sum =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), false, kRmRne),
                           BoxF32(1.5f), BoxF32(2.25f), 0ULL);
  EXPECT_EQ(sum, BoxF32(3.75f));
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);

  // Unboxed single-precision operand (upper 32 bits != 0xFFFFFFFF) canonicalizes to qNaN.
  const uint64_t unboxed_one = static_cast<uint64_t>(std::bit_cast<uint32_t>(1.0f));
  const uint64_t bad =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), false, kRmRne),
                           unboxed_one, BoxF32(2.0f), 0ULL);
  EXPECT_EQ(bad, kCanonNanF32);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);

  // `1.0f / 0.0f` produces `+Inf` and sets `DZ` (`0x08`).
  const uint64_t inf =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                           BoxF32(1.0f), BoxF32(0.0f), 0ULL);
  EXPECT_EQ(inf, kBoxPrefix | 0x7F80'0000ULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagDz);

  // `sqrt(-1.0f)` produces canonical qNaN and stickily ORs `NV` (`0x10`) with prior `DZ`.
  const uint64_t sq =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                           BoxF32(-1.0f), 0ULL, 0ULL);
  EXPECT_EQ(sq, kCanonNanF32);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagDz | kFlagNv);
}

TEST(FpHelpersTest, RoundingModesIncludingRmmAndDynamicFrm) {
  CpuState cpu{};

  // Compare `RNE` vs `RMM` on `2.5` and `-2.5` via `FCVT.W.D` (`RNE` ties to even `2`/`-2`,
  // `RMM` ties away from zero `3`/`-3`).
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRne),
                               BitsF64(2.5), 0ULL, 0ULL),
            2ULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRmm),
                               BitsF64(2.5), 0ULL, 0ULL),
            3ULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRne),
                               BitsF64(-2.5), 0ULL, 0ULL),
            static_cast<uint64_t>(int64_t{-2}));
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRmm),
                               BitsF64(-2.5), 0ULL, 0ULL),
            static_cast<uint64_t>(int64_t{-3}));

  // Verify `RTZ`, `RDN`, `RUP` on `-1.25`.
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRtz),
                               BitsF64(-1.25), 0ULL, 0ULL),
            static_cast<uint64_t>(int64_t{-1}));
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRdn),
                               BitsF64(-1.25), 0ULL, 0ULL),
            static_cast<uint64_t>(int64_t{-2}));
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRup),
                               BitsF64(-1.25), 0ULL, 0ULL),
            static_cast<uint64_t>(int64_t{-1}));

  // Dynamic rounding mode (`rm == 7`) reads `prism::RvFcsr(cpu)[7:5]`.
  prism::SetRvFcsr(cpu, static_cast<uint32_t>(kRmRmm) << 5);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmDyn),
                               BitsF64(2.5), 0ULL, 0ULL),
            3ULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);
}

TEST(FpHelpersTest, FminFmaxSignedZeroAndNanSemantics) {
  CpuState cpu{};
  const uint64_t pos0 = BitsF64(0.0);
  const uint64_t neg0 = BitsF64(-0.0);
  const uint64_t qnan = 0x7FF8'0000'0000'0001ULL;  // Non-canonical quiet NaN
  const uint64_t snan = 0x7FF0'0000'0000'0001ULL;  // Signaling NaN

  // `-0.0` is strictly ordered below `+0.0` for `FMIN`/`FMAX`.
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                 pos0, neg0, 0ULL),
            neg0);
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                 neg0, pos0, 0ULL),
            neg0);
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                 pos0, neg0, 0ULL),
            pos0);
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                 neg0, pos0, 0ULL),
            pos0);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);

  // One qNaN + one number returns the number with no `NV`; two qNaNs return canonical qNaN.
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                 qnan, BitsF64(3.0), 0ULL),
            BitsF64(3.0));
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                 qnan, qnan, 0ULL),
            kCanonNanF64);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);

  // Any sNaN raises `NV` while still returning the non-NaN operand (or canonical qNaN if both).
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                 snan, BitsF64(3.0), 0ULL),
            BitsF64(3.0));
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);
}

TEST(FpHelpersTest, FmaFourVariantsSingleAndDouble) {
  CpuState cpu{};

  // Single-rounding FMA precision check: `(1.0 + 2^-52) * (1.0 - 2^-52) - 1.0 == -2^-104`.
  const uint64_t a = BitsF64(1.0 + 0x1p-52);
  const uint64_t b = BitsF64(1.0 - 0x1p-52);
  const uint64_t c = BitsF64(1.0);
  const uint64_t fmsub = prism::HelperFpFma(
      &cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MSUB), true, kRmRne), a, b, c);
  EXPECT_EQ(fmsub, BitsF64(-0x1p-104));

  // Verify all 4 FMA signs on simple exact inputs (`2 * 3 +/- 5`).
  const uint64_t f2 = BoxF32(2.0f);
  const uint64_t f3 = BoxF32(3.0f);
  const uint64_t f5 = BoxF32(5.0f);
  EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), false, kRmRne),
                               f2, f3, f5),
            BoxF32(11.0f));
  EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MSUB), false, kRmRne),
                               f2, f3, f5),
            BoxF32(1.0f));
  EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::NMSUB), false, kRmRne),
                               f2, f3, f5),
            BoxF32(-1.0f));
  EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::NMADD), false, kRmRne),
                               f2, f3, f5),
            BoxF32(-11.0f));
}

TEST(FpHelpersTest, ComparisonsAndFclassAllTenCategories) {
  CpuState cpu{};
  const uint64_t qnan = kCanonNanF64;
  const uint64_t snan = 0x7FF0'0000'0000'0001ULL;

  // `FEQ.D` is quiet on qNaN (`0`, no `NV`) and signaling on sNaN (`0`, sets `NV`).
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0), qnan,
                               BitsF64(1.0), 0ULL),
            0ULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0), snan,
                               BitsF64(1.0), 0ULL),
            0ULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);

  // `FLT.D` and `FLE.D` signal `NV` even on quiet NaNs.
  prism::SetRvFcsr(cpu, 0);
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::LT), true, 0), qnan,
                               BitsF64(1.0), 0ULL),
            0ULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);

  // `FCLASS.D` across all 10 IEEE categories (bits 0..9).
  prism::SetRvFcsr(cpu, 0);
  const uint64_t f64_samples[10] = {
      0xFFF0'0000'0000'0000ULL,  // bit 0: -Inf
      BitsF64(-2.0),             // bit 1: -normal
      0x8000'0000'0000'0001ULL,  // bit 2: -subnormal
      BitsF64(-0.0),             // bit 3: -0.0
      BitsF64(0.0),              // bit 4: +0.0
      0x0000'0000'0000'0001ULL,  // bit 5: +subnormal
      BitsF64(2.0),              // bit 6: +normal
      0x7FF0'0000'0000'0000ULL,  // bit 7: +Inf
      0x7FF0'0000'0000'0001ULL,  // bit 8: sNaN
      0x7FF8'0000'0000'0000ULL,  // bit 9: qNaN
  };
  for (unsigned bit = 0; bit < 10U; ++bit) {
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::CLASS), true, 0),
                                 f64_samples[bit], 0ULL, 0ULL),
              uint64_t{1} << bit);
  }

  // Unboxed `.S` value in `FCLASS.S` must classify as canonical qNaN (`1 << 9 = 0x200`).
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::CLASS), false, 0),
                               0x0000'0000'3F80'0000ULL, 0ULL, 0ULL),
            uint64_t{1} << 9);
  EXPECT_EQ(prism::RvFcsr(cpu), 0U);
}

TEST(FpHelpersTest, ConversionsSaturationAndRv64SignExtension) {
  CpuState cpu{};

  // `FCVT.WU.D` must sign-extend bit 31 into bits [63:32] per RV64 spec §11.7.
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                               BitsF64(2147483648.0), 0ULL, 0ULL),
            0xFFFF'FFFF'8000'0000ULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                               kCanonNanF64, 0ULL, 0ULL),
            0xFFFF'FFFF'FFFF'FFFFULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);

  // Negative overflow into unsigned saturates to `0` and raises `NV`; `FCVT.WU.S`
  // also sign-extends bit 31 into `[63:32]` for `>= 2^31` and NaN saturation.
  prism::SetRvFcsr(cpu, 0);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                               BoxF32(-5.0f), 0ULL, 0ULL),
            0ULL);
  EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                               BoxF32(2147483648.0f), 0ULL, 0ULL),
            0xFFFF'FFFF'8000'0000ULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                               kCanonNanF32, 0ULL, 0ULL),
            0xFFFF'FFFF'FFFF'FFFFULL);

  // Signed 32-bit/64-bit NaN and `-Inf` saturation.
  prism::SetRvFcsr(cpu, 0);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_S), false, kRmRne),
                               kCanonNanF32, 0ULL, 0ULL),
            0x0000'0000'7FFF'FFFFULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_S), false, kRmRne),
                               kBoxPrefix | 0xFF80'0000ULL, 0ULL, 0ULL),
            0xFFFF'FFFF'8000'0000ULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::L_D), true, kRmRne),
                               kCanonNanF64, 0ULL, 0ULL),
            0x7FFF'FFFF'FFFF'FFFFULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::LU_D), true, kRmRne),
                               kCanonNanF64, 0ULL, 0ULL),
            0xFFFF'FFFF'FFFF'FFFFULL);

  // `FCVT.S.D` NaN-boxes output; `FCVT.D.S` checks NaN-boxing on input.
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::S_D), true, kRmRne),
                               BitsF64(1.5), 0ULL, 0ULL),
            BoxF32(1.5f));
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::D_S), true, kRmRne),
                               0x0000'0000'3F80'0000ULL, 0ULL, 0ULL),
            kCanonNanF64);
}

TEST(FpHelpersTest, FsDirtyTrackingAndMarkDirtyHelper) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  bool context_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, context_changed));

  uint32_t vaddr_flushes = 0;
  RuntimeEnv env{};
  env.csrs = &csrs;
  env.on_flush_vaddr_cache = [&]() { ++vaddr_flushes; };
  cpu.machine_ptr = &env;

  // Quiet `FEQ.D` with ordered numbers raises no flags -> `FS` stays `Clean`.
  cpu.exec_budget = 50;
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0),
                               BitsF64(1.0), BitsF64(1.0), 0ULL),
            1ULL);
  EXPECT_EQ(csrs.FsState(), 1U);
  EXPECT_EQ(vaddr_flushes, 0U);
  EXPECT_EQ(cpu.exec_budget, 50);

  // Signaling `FEQ.D` with sNaN raises `NV` -> transitions `FS -> Dirty`, flushes vaddr cache.
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0),
                               0x7FF0'0000'0000'0001ULL, BitsF64(1.0), 0ULL),
            0ULL);
  EXPECT_EQ(csrs.FsState(), 2U);
  EXPECT_EQ(vaddr_flushes, 1U);
  EXPECT_EQ(cpu.exec_budget, 0);

  // Reset to `Clean` and verify `HelperFpMarkDirty` transitions `Clean -> Dirty` once.
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, context_changed));
  cpu.exec_budget = 50;
  (void)prism::HelperFpMarkDirty(&cpu, 0ULL, 0ULL, 0ULL, 0ULL);
  EXPECT_EQ(csrs.FsState(), 2U);
  EXPECT_EQ(vaddr_flushes, 2U);
  EXPECT_EQ(cpu.exec_budget, 0);
}

TEST(FpHelpersTest, HardFloatFastPathMatchesSoftFloatAndFallsBackOnEdges) {
  // Compare every fast-path-eligible op (`fcsr` already has `NX == 1` and `rm == RNE`)
  // against the exact SoftFloat-3 path (`fcsr == 0` -> `NX == 0` forces SoftFloat),
  // and verify edge cases (overflow, underflow, min_normal, div0, neg sqrt, NaN, ±0)
  // still set exact architectural flags (`OF`, `UF`, `DZ`, `NV`).
  auto check_arith_f64 = [](FpArithOp op, uint64_t a, uint64_t b, uint32_t expected_extra_flags) {
    CpuState cpu_sf{};
    prism::SetRvFcsr(cpu_sf, 0U);  // `NX == 0` -> guaranteed SoftFloat-3 reference path.
    const uint64_t ref = prism::HelperFpArith(
        &cpu_sf, PackFpArg(static_cast<uint8_t>(op), true, kRmRne), a, b, 0ULL);

    CpuState cpu_hf{};
    prism::SetRvFcsr(cpu_hf, kFlagNx);  // `NX == 1` + `RNE` -> eligible for HardFloat fast path.
    const uint64_t got = prism::HelperFpArith(
        &cpu_hf, PackFpArg(static_cast<uint8_t>(op), true, kRmRne), a, b, 0ULL);

    EXPECT_EQ(got, ref);
    EXPECT_EQ(prism::RvFcsr(cpu_hf) & 0x1FU, (prism::RvFcsr(cpu_sf) & 0x1FU) | kFlagNx);
    EXPECT_EQ(prism::RvFcsr(cpu_hf) & expected_extra_flags, expected_extra_flags);
  };

  // Normal finite fast-path hits.
  check_arith_f64(FpArithOp::ADD, BitsF64(1.25), BitsF64(-0.75), 0U);
  check_arith_f64(FpArithOp::SUB, BitsF64(3.5), BitsF64(3.5), 0U);  // exact +0.0
  check_arith_f64(FpArithOp::MUL, BitsF64(1.3333333333333333), BitsF64(2.718281828459045), 0U);
  check_arith_f64(FpArithOp::DIV, BitsF64(1.0), BitsF64(3.0), 0U);
  check_arith_f64(FpArithOp::SQRT, BitsF64(2.0), 0ULL, 0U);

  // Overflow (`OF = 0x04`), underflow (`UF = 0x02`), div-by-zero (`DZ = 0x08`), invalid (`NV`).
  constexpr uint32_t kFlagUf = 0x02U;
  constexpr uint32_t kFlagOf = 0x04U;
  check_arith_f64(FpArithOp::ADD, 0x7FEF'FFFF'FFFF'FFFFULL, 0x7FEF'FFFF'FFFF'FFFFULL, kFlagOf);
  check_arith_f64(FpArithOp::MUL, 0x7FEF'FFFF'FFFF'FFFFULL, BitsF64(2.0), kFlagOf);
  check_arith_f64(FpArithOp::MUL, 0x0010'0000'0000'0001ULL, BitsF64(0.5), kFlagUf);
  check_arith_f64(FpArithOp::DIV, BitsF64(1.0), BitsF64(0.0), kFlagDz);
  check_arith_f64(FpArithOp::SQRT, BitsF64(-2.0), 0ULL, kFlagNv);

  // Fused multiply-add fast path vs SoftFloat-3 (including single-rounding precision check).
  for (const FpFmaOp fma_op : {FpFmaOp::MADD, FpFmaOp::MSUB, FpFmaOp::NMSUB, FpFmaOp::NMADD}) {
    const uint64_t a = BitsF64(1.0 + 0x1p-52);
    const uint64_t b = BitsF64(1.0 - 0x1p-52);
    const uint64_t c = BitsF64(1.0);

    CpuState cpu_sf{};
    const uint64_t ref =
        prism::HelperFpFma(&cpu_sf, PackFpArg(static_cast<uint8_t>(fma_op), true, kRmRne), a, b, c);
    CpuState cpu_hf{};
    prism::SetRvFcsr(cpu_hf, kFlagNx);
    const uint64_t got =
        prism::HelperFpFma(&cpu_hf, PackFpArg(static_cast<uint8_t>(fma_op), true, kRmRne), a, b, c);

    EXPECT_EQ(got, ref);
    EXPECT_EQ(prism::RvFcsr(cpu_hf) & 0x1FU, (prism::RvFcsr(cpu_sf) & 0x1FU) | kFlagNx);
  }

  // Single-precision fast path parity (`FADD.S`, `FMUL.S`, `FDIV.S`, `FSQRT.S`, `FMADD.S`).
  {
    CpuState cpu_sf{};
    CpuState cpu_hf{};
    prism::SetRvFcsr(cpu_hf, kFlagNx);
    EXPECT_EQ(prism::HelperFpArith(&cpu_hf,
                                   PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                                   BoxF32(1.0f), BoxF32(3.0f), 0ULL),
              prism::HelperFpArith(&cpu_sf,
                                   PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                                   BoxF32(1.0f), BoxF32(3.0f), 0ULL));
    EXPECT_EQ(prism::HelperFpArith(&cpu_hf,
                                   PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                                   BoxF32(3.0f), 0ULL, 0ULL),
              prism::HelperFpArith(&cpu_sf,
                                   PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                                   BoxF32(3.0f), 0ULL, 0ULL));
    EXPECT_EQ(
        prism::HelperFpFma(&cpu_hf, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), false, kRmRne),
                           BoxF32(1.5f), BoxF32(2.25f), BoxF32(-0.125f)),
        prism::HelperFpFma(&cpu_sf, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), false, kRmRne),
                           BoxF32(1.5f), BoxF32(2.25f), BoxF32(-0.125f)));
  }

  // Non-NaN comparisons fast path (`-0.0 == +0.0`, `-Inf < +Inf`) must raise zero flags.
  CpuState cpu_cmp{};
  EXPECT_EQ(prism::HelperFpCmp(&cpu_cmp, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0),
                               BitsF64(-0.0), BitsF64(0.0), 0ULL),
            1ULL);
  EXPECT_EQ(prism::HelperFpCmp(&cpu_cmp, PackFpArg(static_cast<uint8_t>(FpCmpOp::LT), true, 0),
                               0xFFF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL, 0ULL),
            1ULL);
  EXPECT_EQ(prism::RvFcsr(cpu_cmp), 0U);

  // HardFloat fast path must still mark `mstatus.FS` Clean -> Dirty and flush vaddr cache.
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu_fs{};
  prism::SetRvFcsr(cpu_fs, kFlagNx);
  cpu_fs.exec_budget = 64;
  bool context_changed = false;
  ASSERT_TRUE(
      csrs.Write(prism::csr::kMstatus, cpu_fs, prism::csr::kMstatusFsClean, context_changed));

  uint32_t vaddr_flushes = 0;
  RuntimeEnv env{};
  env.csrs = &csrs;
  env.on_flush_vaddr_cache = [&]() { ++vaddr_flushes; };
  cpu_fs.machine_ptr = &env;

  EXPECT_EQ(
      prism::HelperFpArith(&cpu_fs, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), true, kRmRne),
                           BitsF64(1.5), BitsF64(2.25), 0ULL),
      BitsF64(3.75));
  EXPECT_EQ(csrs.FsState(), 2U);
  EXPECT_EQ(vaddr_flushes, 1U);
  EXPECT_EQ(cpu_fs.exec_budget, 0);
}

TEST(FpHelpersTest, AfterRoundingVsBeforeRoundingTininess) {
  constexpr uint32_t kFlagUf = 0x02U;

  // 1. `f64 -> f32` IEEE 754-2008 §7.5 boundary witnesses around `min_normal_f32 = 2^-126`:
  //   - `x_not_tiny = (2^24 - 0.5) * 2^-150`: unbounded 24-bit RNE rounds up to `2^-126`
  //     (not tiny after rounding -> `NX` only on RISC-V, `UF | NX` on ARMv8).
  //   - `x_tiny = (2^24 - 0.75) * 2^-150` (`0x380F'FFFF'E800'0000`): unbounded 24-bit RNE rounds
  //     DOWN below `2^-126` (tiny!), while subnormal 23-bit RNE (`+0.625` ULP) rounds UP to
  //     `2^-126` (`UF | NX` on both RISC-V and ARMv8).
  constexpr uint64_t kF64NotTinyAfterRound = 0x380F'FFFF'F000'0000ULL;
  constexpr uint64_t kF64TinyAfterRound = 0x380F'FFFF'E800'0000ULL;
  constexpr uint32_t kMinNormalF32 = 0x0080'0000U;

  {
    CpuState cpu{};
    const uint64_t r1 =
        prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::S_D), true, kRmRne),
                           kF64NotTinyAfterRound, 0ULL, 0ULL);
    EXPECT_EQ(r1, kBoxPrefix | kMinNormalF32);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);

    prism::SetRvFcsr(cpu, 0U);
    const uint64_t r2 =
        prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::S_D), true, kRmRne),
                           kF64TinyAfterRound, 0ULL, 0ULL);
    EXPECT_EQ(r2, kBoxPrefix | kMinNormalF32);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagUf | kFlagNx);
  }

  {
    // Confirm the shared core differentiates `BEFORE_ROUNDING` vs `AFTER_ROUNDING`.
    prism::softfp::Policy before_policy{};
    before_policy.tininess = prism::softfp::TininessMode::BEFORE_ROUNDING;
    uint32_t flags = 0U;
    EXPECT_EQ(prism::softfp::F64ToF32(kF64NotTinyAfterRound, before_policy, flags), kMinNormalF32);
    EXPECT_EQ(flags, prism::softfp::flag::kUnderflow | prism::softfp::flag::kInexact);
  }

  // 2. `f64` `FMADD.D` boundary witnesses around `min_normal_f64 = 2^-1022`:
  //   - `max_subnormal_f64 + 0.75 * 2^-1074 = (2^53 - 0.5) * 2^-1075` -> `min_normal`, `NX` only.
  //   - `max_subnormal_f64 + 0.625 * 2^-1074 = (2^53 - 0.75) * 2^-1075` -> `min_normal`, `UF | NX`.
  constexpr uint64_t kMinSubnormalF64 = 0x0000'0000'0000'0001ULL;
  constexpr uint64_t kMaxSubnormalF64 = 0x000F'FFFF'FFFF'FFFFULL;
  constexpr uint64_t kMinNormalF64 = 0x0010'0000'0000'0000ULL;

  {
    CpuState cpu{};
    const uint64_t r_not_tiny =
        prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), true, kRmRne),
                           kMinSubnormalF64, BitsF64(0.75), kMaxSubnormalF64);
    EXPECT_EQ(r_not_tiny, kMinNormalF64);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);

    prism::SetRvFcsr(cpu, 0U);
    const uint64_t r_tiny =
        prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), true, kRmRne),
                           kMinSubnormalF64, BitsF64(0.625), kMaxSubnormalF64);
    EXPECT_EQ(r_tiny, kMinNormalF64);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagUf | kFlagNx);
  }

  // 3. Normal-input `FMUL.D` rounding up to `min_normal` while still tiny `AFTER_ROUNDING`:
  //    `a = 2^-511 * (1 + 5*2^-29)`, `b = 2^-511 * (1 - 5*2^-29)` -> exact product
  //    `2^-1022 * (1 - 1.5625 * 2^-54)` rounds up to `min_normal` in `f64`, yet rounds below
  //    `min_normal` in unbounded 53-bit RNE. Even when `fcsr` already has `NX=1` (hardfloat
  //    fast-path eligible), the `IsStrictlyAboveMinNormal` guard must fall back and raise `UF`.
  {
    constexpr uint64_t kNormalA = 0x2000'0000'0280'0000ULL;
    constexpr uint64_t kNormalB = 0x1FFF'FFFF'FB00'0000ULL;

    CpuState cpu_hf{};
    prism::SetRvFcsr(cpu_hf, kFlagNx);
    const uint64_t r_hf =
        prism::HelperFpArith(&cpu_hf, PackFpArg(static_cast<uint8_t>(FpArithOp::MUL), true, kRmRne),
                             kNormalA, kNormalB, 0ULL);
    EXPECT_EQ(r_hf, kMinNormalF64);
    EXPECT_EQ(prism::RvFcsr(cpu_hf) & 0x1FU, kFlagUf | kFlagNx);
  }
}

TEST(FpHelpersTest, FmaEdgeCasesAndCancellation) {
  // Per RISC-V Spec §11.6, `0 * Inf + qNaN` must raise `NV` and produce canonical qNaN.
  {
    CpuState cpu{};
    const uint64_t res =
        prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), true, kRmRne),
                           BitsF64(0.0), 0x7FF0'0000'0000'0000ULL, kCanonNanF64);
    EXPECT_EQ(res, kCanonNanF64);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);
  }

  // Exact cancellation `3.0 * 5.0 - 15.0` yields `+0.0` in `RNE` and `-0.0` in `RDN`.
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MSUB), true, kRmRne),
                                 BitsF64(3.0), BitsF64(5.0), BitsF64(15.0)),
              BitsF64(0.0));
    EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MSUB), true, kRmRdn),
                                 BitsF64(3.0), BitsF64(5.0), BitsF64(15.0)),
              BitsF64(-0.0));
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);
  }

  // `0.0 * 2.0 + (-0.0)` yields `+0.0` under `RNE` and `-0.0` under `RDN`.
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), true, kRmRne),
                                 BitsF64(0.0), BitsF64(2.0), BitsF64(-0.0)),
              BitsF64(0.0));
    EXPECT_EQ(prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), true, kRmRdn),
                                 BitsF64(0.0), BitsF64(2.0), BitsF64(-0.0)),
              BitsF64(-0.0));
  }
}

TEST(FpHelpersTest, FcvtBoundaryValuesAndUnsignedNegativeRounding) {
  // Negative fraction rounding to `0` into unsigned is in-range -> `NX` only (NOT `NV`).
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                                 BitsF64(-0.4), 0ULL, 0ULL),
              0ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);

    prism::SetRvFcsr(cpu, 0U);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::LU_D), true, kRmRtz),
                                 BitsF64(-0.99), 0ULL, 0ULL),
              0ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);
  }

  // Negative fraction rounding to `-1` into unsigned is out-of-range -> `NV` only (NOT `NX`).
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                                 BitsF64(-0.6), 0ULL, 0ULL),
              0ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);
  }

  // `-2^31 - 0.5`: `RNE` ties-to-even to `INT32_MIN` (`NX`), `RMM` ties-away to overflow (`NV`).
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRne),
                                 BitsF64(-2147483648.5), 0ULL, 0ULL),
              0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);

    prism::SetRvFcsr(cpu, 0U);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRmm),
                                 BitsF64(-2147483648.5), 0ULL, 0ULL),
              0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);
  }

  // Exact 64-bit integer boundaries (`-2^63`, `+2^63`, `2^64 - 1024`) and int->float rounding.
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::L_D), true, kRmRne),
                                 BitsF64(-0x1p63), 0ULL, 0ULL),
              0x8000'0000'0000'0000ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);

    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::L_D), true, kRmRne),
                                 BitsF64(0x1p63), 0ULL, 0ULL),
              0x7FFF'FFFF'FFFF'FFFFULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNv);

    prism::SetRvFcsr(cpu, 0U);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::LU_D), true, kRmRne),
                                 BitsF64(18446744073709549568.0), 0ULL, 0ULL),
              18446744073709549568ULL);
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, 0U);

    // `UINT64_MAX -> f64` rounds to `2^64` under `RNE` and `2^64 - 2048` under `RTZ`.
    prism::SetRvFcsr(cpu, 0U);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::D_LU), true, kRmRne),
                                 UINT64_MAX, 0ULL, 0ULL),
              BitsF64(0x1p64));
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);

    prism::SetRvFcsr(cpu, 0U);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::D_LU), true, kRmRtz),
                                 UINT64_MAX, 0ULL, 0ULL),
              BitsF64(18446744073709549568.0));
    EXPECT_EQ(prism::RvFcsr(cpu) & 0x1FU, kFlagNx);
  }
}

TEST(FpHelpersTest, SoftFpMatchesHostHardwareFpuAcrossCorpus) {
  // Differential verification of `prism::softfp` (`RNE`, `AFTER_ROUNDING`,
  // `default_nan = true`) against host IEEE 754-2008 hardware operations across
  // normal, subnormal, zero, infinite, and extreme exponent bit patterns.
  constexpr uint32_t kF32Corpus[] = {
      0x0000'0000U,  // +0.0
      0x8000'0000U,  // -0.0
      0x0000'0001U,  // +min subnormal
      0x8000'0001U,  // -min subnormal
      0x007F'FFFFU,  // +max subnormal
      0x0080'0000U,  // +min normal
      0x3F80'0000U,  // 1.0
      0xBF80'0000U,  // -1.0
      0x3F80'0001U,  // 1.0 + 1 ULP
      0x3F7F'FFFFU,  // 1.0 - 0.5 ULP
      0x4049'0FDBU,  // pi
      0xC2F6'E979U,  // -123.456
      0x7F7F'FFFFU,  // +max finite
      0xFF7F'FFFFU,  // -max finite
      0x7F80'0000U,  // +Inf
      0xFF80'0000U,  // -Inf
  };

  constexpr uint64_t kF64Corpus[] = {
      0x0000'0000'0000'0000ULL,  // +0.0
      0x8000'0000'0000'0000ULL,  // -0.0
      0x0000'0000'0000'0001ULL,  // +min subnormal
      0x8000'0000'0000'0001ULL,  // -min subnormal
      0x000F'FFFF'FFFF'FFFFULL,  // +max subnormal
      0x0010'0000'0000'0000ULL,  // +min normal
      0x3FF0'0000'0000'0000ULL,  // 1.0
      0xBFF0'0000'0000'0000ULL,  // -1.0
      0x3FF0'0000'0000'0001ULL,  // 1.0 + 1 ULP
      0x3FEF'FFFF'FFFF'FFFFULL,  // 1.0 - 0.5 ULP
      0x4009'21FB'5444'2D18ULL,  // pi
      0xC05E'DD2F'1A9F'BE77ULL,  // -123.456
      0x7FEF'FFFF'FFFF'FFFFULL,  // +max finite
      0xFFEF'FFFF'FFFF'FFFFULL,  // -max finite
      0x7FF0'0000'0000'0000ULL,  // +Inf
      0xFFF0'0000'0000'0000ULL,  // -Inf
  };

  prism::softfp::Policy policy{};
  policy.round_mode = prism::softfp::RoundMode::TIE_EVEN;
  policy.tininess = prism::softfp::TininessMode::AFTER_ROUNDING;
  policy.default_nan = true;

  auto expect_f32_eq = [](uint32_t got, float host_val) {
    if (std::isnan(host_val)) {
      EXPECT_EQ(got, 0x7FC0'0000U);
    } else {
      EXPECT_EQ(got, std::bit_cast<uint32_t>(host_val));
    }
  };
  auto expect_f64_eq = [](uint64_t got, double host_val) {
    if (std::isnan(host_val)) {
      EXPECT_EQ(got, 0x7FF8'0000'0000'0000ULL);
    } else {
      EXPECT_EQ(got, std::bit_cast<uint64_t>(host_val));
    }
  };

  for (const uint32_t a : kF32Corpus) {
    const float fa = std::bit_cast<float>(a);
    uint32_t flags = 0U;
    expect_f32_eq(prism::softfp::F32Sqrt(a, policy, flags), std::sqrt(fa));
    expect_f64_eq(prism::softfp::F32ToF64(a, policy, flags), static_cast<double>(fa));

    for (const uint32_t b : kF32Corpus) {
      const float fb = std::bit_cast<float>(b);
      flags = 0U;
      expect_f32_eq(prism::softfp::F32Add(a, b, policy, flags), fa + fb);
      expect_f32_eq(prism::softfp::F32Sub(a, b, policy, flags), fa - fb);
      expect_f32_eq(prism::softfp::F32Mul(a, b, policy, flags), fa * fb);
      expect_f32_eq(prism::softfp::F32Div(a, b, policy, flags), fa / fb);
      expect_f32_eq(prism::softfp::F32Fma(a, b, 0x3F80'0001U, policy, flags),
                    std::fma(fa, fb, std::bit_cast<float>(0x3F80'0001U)));
    }
  }

  for (const uint64_t a : kF64Corpus) {
    const double da = std::bit_cast<double>(a);
    uint32_t flags = 0U;
    expect_f64_eq(prism::softfp::F64Sqrt(a, policy, flags), std::sqrt(da));
    expect_f32_eq(prism::softfp::F64ToF32(a, policy, flags), static_cast<float>(da));

    for (const uint64_t b : kF64Corpus) {
      const double db = std::bit_cast<double>(b);
      flags = 0U;
      expect_f64_eq(prism::softfp::F64Add(a, b, policy, flags), da + db);
      expect_f64_eq(prism::softfp::F64Sub(a, b, policy, flags), da - db);
      expect_f64_eq(prism::softfp::F64Mul(a, b, policy, flags), da * db);
      expect_f64_eq(prism::softfp::F64Div(a, b, policy, flags), da / db);
      expect_f64_eq(prism::softfp::F64Fma(a, b, 0x3FF0'0000'0000'0001ULL, policy, flags),
                    std::fma(da, db, std::bit_cast<double>(0x3FF0'0000'0000'0001ULL)));
    }
  }

  // Randomized 1,000-case differential stress on O(1) `F{32,64}Div` and `F{32,64}Sqrt`
  // covering arbitrary mantissas, subnormals, exact squares, and near-halfway ties.
  uint64_t rng = 0x9E37'79B9'7F4A'7C15ULL;
  auto next_u64 = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  for (int i = 0; i < 1000; ++i) {
    const uint64_t r1 = next_u64();
    const uint64_t r2 = next_u64();
    const uint32_t fa_bits = static_cast<uint32_t>(r1);
    const uint32_t fb_bits = static_cast<uint32_t>(r2);
    const uint32_t fa_pos = fa_bits & 0x7FFF'FFFFU;
    const uint64_t da_pos = r1 & 0x7FFF'FFFF'FFFF'FFFFULL;

    uint32_t flags = 0U;
    if (!prism::softfp::IsNan(fa_bits) && !prism::softfp::IsNan(fb_bits)) {
      expect_f32_eq(prism::softfp::F32Div(fa_bits, fb_bits, policy, flags),
                    std::bit_cast<float>(fa_bits) / std::bit_cast<float>(fb_bits));
    }
    if (!prism::softfp::IsNan(fa_pos)) {
      expect_f32_eq(prism::softfp::F32Sqrt(fa_pos, policy, flags),
                    std::sqrt(std::bit_cast<float>(fa_pos)));
    }
    if (!prism::softfp::IsNan(r1) && !prism::softfp::IsNan(r2)) {
      expect_f64_eq(prism::softfp::F64Div(r1, r2, policy, flags),
                    std::bit_cast<double>(r1) / std::bit_cast<double>(r2));
    }
    if (!prism::softfp::IsNan(da_pos)) {
      expect_f64_eq(prism::softfp::F64Sqrt(da_pos, policy, flags),
                    std::sqrt(std::bit_cast<double>(da_pos)));
    }
  }
}

TEST(FpHelpersTest, X86SoftFpPolicyDazFtzDeNanAndIntIndefinite) {
  namespace sf = prism::softfp;
  constexpr uint32_t kF32MinSub = 0x0000'0001U;
  constexpr uint32_t kF32NegMinSub = 0x8000'0001U;
  constexpr uint32_t kF32NegQnanIndef = 0xFFC0'0000U;
  constexpr uint64_t kF64NegQnanIndef = 0xFFF8'0000'0000'0000ULL;
  constexpr uint32_t kF32QnanA = 0x7FC0'0123U;
  constexpr uint32_t kF32SnanB = 0x7F80'0456U;
  constexpr uint32_t kF32QnanC = 0x7FC0'0789U;

  // Baseline x86 SSE policy (`DAZ=0, FTZ=0`).
  sf::Policy x86{};
  x86.round_mode = sf::RoundMode::TIE_EVEN;
  x86.tininess = sf::TininessMode::AFTER_ROUNDING;
  x86.nan_to_int = sf::NanToIntPolicy::RETURN_INDEFINITE_MIN;
  x86.flag_unflushed_input_denormal = true;
  x86.x86_nan_policy = true;

  // 1. Canonical negative QNaN Indefinite on non-NaN invalid ops (`0/0`, `Inf-Inf`, `0*Inf`,
  //    `sqrt(-x)`).
  uint32_t flags = 0U;
  EXPECT_EQ(sf::F32Div(0U, 0U, x86, flags), kF32NegQnanIndef);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::F64Sub(0x7FF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL, x86, flags),
            kF64NegQnanIndef);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::F32Mul(0U, 0x7F80'0000U, x86, flags), kF32NegQnanIndef);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::F64Sqrt(BitsF64(-1.0), x86, flags), kF64NegQnanIndef);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // 2. Dst-first NaN propagation: `qNaN_a` wins over `sNaN_b` while still raising `kInvalid`.
  flags = 0U;
  EXPECT_EQ(sf::ProcessNan2(kF32QnanA, kF32SnanB, x86, flags), kF32QnanA);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::ProcessNan3(kF32QnanA, kF32SnanB, kF32QnanC, x86, flags), kF32QnanA);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::ProcessNan2(kF32SnanB, kF32QnanA, x86, flags), kF32SnanB | 0x0040'0000U);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // 3. `DAZ=0`: consuming subnormal input preserves it and raises `MXCSR.DE` (`kInputDenormal`).
  flags = 0U;
  EXPECT_EQ(sf::F32Add(kF32MinSub, 0U, x86, flags), kF32MinSub);
  EXPECT_EQ(flags, sf::flag::kInputDenormal);

  flags = 0U;
  EXPECT_EQ(sf::F32Sqrt(kF32NegMinSub, x86, flags), kF32NegQnanIndef);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::F32ToF64(kF32MinSub, x86, flags), BitsF64(0x1p-149));
  EXPECT_EQ(flags, sf::flag::kInputDenormal);

  flags = 0U;
  EXPECT_EQ(sf::F32ToInt(kF32MinSub, /*is_signed=*/true, /*is_64bit=*/false, 0U,
                         sf::RoundMode::POS_INF, x86, flags),
            1ULL);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kInexact);

  // 4. `DAZ=1`: flushes subnormals to signed zero silently (NO `DE`).
  sf::Policy x86_daz = x86;
  x86_daz.flush_inputs_to_zero = true;
  x86_daz.flag_flushed_input_denormal = false;
  x86_daz.flag_unflushed_input_denormal = false;

  flags = 0U;
  EXPECT_EQ(sf::F32Add(kF32MinSub, 0U, x86_daz, flags), 0U);
  EXPECT_EQ(flags, 0U);

  flags = 0U;
  EXPECT_EQ(sf::F32Div(kF32MinSub, 0U, x86_daz, flags), kF32NegQnanIndef);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  flags = 0U;
  EXPECT_EQ(sf::F32Sqrt(kF32NegMinSub, x86_daz, flags), 0x8000'0000U);
  EXPECT_EQ(flags, 0U);

  // 5. `FTZ=1` (`UM=1`): tiny after-rounding results flush to signed zero with `UE | PE`;
  //    non-tiny after-rounding boundary rounds up to `min_normal` with `PE` only.
  sf::Policy x86_ftz = x86;
  x86_ftz.flush_to_zero = true;
  constexpr uint64_t kF64NotTinyAfterRound = 0x380F'FFFF'F000'0000ULL;
  constexpr uint64_t kF64TinyAfterRound = 0x380F'FFFF'E800'0000ULL;

  flags = 0U;
  EXPECT_EQ(sf::F64ToF32(kF64NotTinyAfterRound, x86_ftz, flags), 0x0080'0000U);
  EXPECT_EQ(flags, sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F64ToF32(kF64TinyAfterRound, x86_ftz, flags), 0U);
  EXPECT_EQ(flags, sf::flag::kUnderflow | sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F32Mul(kF32NegMinSub, std::bit_cast<uint32_t>(1.0f), x86_ftz, flags), 0x8000'0000U);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kUnderflow | sf::flag::kInexact);

  // Zero-operand fast paths in `Add`/`Sub`/`Fma` must also flush subnormal results under x86 `FTZ`.
  flags = 0U;
  EXPECT_EQ(sf::F32Add(0U, kF32MinSub, x86_ftz, flags), 0U);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kUnderflow | sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F32Sub(0U, kF32MinSub, x86_ftz, flags), 0x8000'0000U);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kUnderflow | sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F32Sub(kF32NegMinSub, 0U, x86_ftz, flags), 0x8000'0000U);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kUnderflow | sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F32Fma(0U, std::bit_cast<uint32_t>(1.0f), kF32NegMinSub, x86_ftz, flags),
            0x8000'0000U);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kUnderflow | sf::flag::kInexact);

  // ARMv8 `FTZ` (`x86_nan_policy == false`) keeps raising `kUnderflow` only.
  sf::Policy arm_ftz{};
  arm_ftz.flush_to_zero = true;
  arm_ftz.flush_inputs_to_zero = true;
  arm_ftz.flag_flushed_input_denormal = true;
  flags = 0U;
  EXPECT_EQ(sf::F64ToF32(kF64NotTinyAfterRound, arm_ftz, flags), 0U);
  EXPECT_EQ(flags, sf::flag::kUnderflow);

  // 6. `RETURN_INDEFINITE_MIN`: `INT32_MIN`/`INT64_MIN` + `kInvalid` on NaN, ±Inf, and overflow.
  constexpr uint64_t kI32Min = 0x0000'0000'8000'0000ULL;
  constexpr uint64_t kI64Min = 0x8000'0000'0000'0000ULL;

  for (const uint64_t bad : {kF64NegQnanIndef, 0x7FF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL,
                             BitsF64(2147483647.5), BitsF64(-2147483649.0)}) {
    flags = 0U;
    EXPECT_EQ(sf::F64ToInt(bad, true, false, 0U, sf::RoundMode::TIE_EVEN, x86, flags), kI32Min);
    EXPECT_EQ(flags, sf::flag::kInvalid);
  }
  for (const uint64_t bad : {kF64NegQnanIndef, 0x7FF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL,
                             BitsF64(0x1p63), BitsF64(-0x1p63 - 4096.0)}) {
    flags = 0U;
    EXPECT_EQ(sf::F64ToInt(bad, true, true, 0U, sf::RoundMode::TIE_EVEN, x86, flags), kI64Min);
    EXPECT_EQ(flags, sf::flag::kInvalid);
  }
  // Exact in-range tie to `INT32_MIN` raises `kInexact` only (NOT `kInvalid`).
  flags = 0U;
  EXPECT_EQ(
      sf::F64ToInt(BitsF64(-2147483648.5), true, false, 0U, sf::RoundMode::TIE_EVEN, x86, flags),
      kI32Min);
  EXPECT_EQ(flags, sf::flag::kInexact);
}

TEST(FpHelpersTest, Float80PrecisionExponentRangeAndClassification) {
  namespace sf = prism::softfp;
  using sf::F80Precision;
  using sf::Float80;
  using sf::RoundMode;

  // Classification across zero, subnormal, pseudo-denormal, normal, Inf, NaN, and unsupported.
  const Float80 pseudo_denorm{sf::kF80IntBit, 0x0000U};
  const Float80 unnormal{0x4000'0000'0000'0000ULL, 0x3FFFU};
  const Float80 pseudo_inf{0x0000'0000'0000'0000ULL, 0x7FFFU};
  const Float80 pseudo_nan{0x4000'0000'0000'0001ULL, 0x7FFFU};
  const Float80 subnorm{0x0000'0000'0000'0001ULL, 0x0000U};
  const Float80 snan{sf::kF80IntBit | 0x2ULL, 0x7FFFU};
  const Float80 qnan{sf::kF80IntBit | sf::kF80QuietBit | 0x1ULL, 0x7FFFU};

  EXPECT_TRUE(sf::F80IsZero(sf::kF80PosZero));
  EXPECT_TRUE(sf::F80IsZero(sf::kF80NegZero));
  EXPECT_TRUE(sf::F80IsSubnormal(subnorm));
  EXPECT_TRUE(sf::F80IsPseudoDenormal(pseudo_denorm));
  EXPECT_FALSE(sf::F80IsUnsupported(pseudo_denorm));
  EXPECT_TRUE(sf::F80IsUnsupported(unnormal));
  EXPECT_TRUE(sf::F80IsUnsupported(pseudo_inf));
  EXPECT_TRUE(sf::F80IsUnsupported(pseudo_nan));
  EXPECT_TRUE(sf::F80IsInf(sf::kF80PosInf));
  EXPECT_TRUE(sf::F80IsNan(qnan));
  EXPECT_FALSE(sf::F80IsSnan(qnan));
  EXPECT_TRUE(sf::F80IsSnan(snan));

  // Pseudo-denormal acts as `exp = 1` (`min_normal`) and raises `kInputDenormal`.
  uint32_t flags = 0U;
  EXPECT_EQ(
      sf::F80Add(pseudo_denorm, sf::kF80PosZero, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
      (Float80{sf::kF80IntBit, 0x0001U}));
  EXPECT_EQ(flags, sf::flag::kInputDenormal);

  // Unsupported encodings raise `kInvalid` and return 80-bit negative QNaN Indefinite.
  for (const Float80 bad : {unnormal, pseudo_inf, pseudo_nan}) {
    flags = 0U;
    EXPECT_EQ(sf::F80Add(bad, sf::kF80PosOne, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
              sf::kF80Indefinite);
    EXPECT_EQ(flags, sf::flag::kInvalid);
  }

  // Intel x87 Table 4-7 NaN propagation: larger significand payload (`mant[61:0]`) wins.
  flags = 0U;
  EXPECT_EQ(sf::F80Add(qnan, snan, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
            (Float80{snan.mant | sf::kF80QuietBit, snan.sign_exp}));
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // True 64-bit significand precision beyond `f64` (53 bits).
  const Float80 two_m63{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias - 63)};
  const Float80 one_plus_2m63 =
      sf::F80Add(sf::kF80PosOne, two_m63, RoundMode::TIE_EVEN, F80Precision::PC_64, flags);
  EXPECT_EQ(one_plus_2m63, (Float80{sf::kF80IntBit | 1ULL, sf::kF80ExpBias}));

  // `1.0 - 2^-64` is exact in 80-bit; `1.0 - 2^-65` rounds to `1.0` under `RNE`
  // and `0xFFFF...` at `exp = -1` under `ZERO`.
  const Float80 two_m64{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias - 64)};
  flags = 0U;
  EXPECT_EQ(sf::F80Sub(sf::kF80PosOne, two_m64, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
            (Float80{0xFFFF'FFFF'FFFF'FFFFULL, static_cast<uint16_t>(sf::kF80ExpBias - 1)}));
  EXPECT_EQ(flags, 0U);

  const Float80 two_m65{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias - 65)};
  flags = 0U;
  EXPECT_EQ(sf::F80Sub(sf::kF80PosOne, two_m65, RoundMode::ZERO, F80Precision::PC_64, flags),
            (Float80{0xFFFF'FFFF'FFFF'FFFFULL, static_cast<uint16_t>(sf::kF80ExpBias - 1)}));
  EXPECT_EQ(flags, sf::flag::kInexact);

  // Exact 64-bit `1/3` and `sqrt(2)`.
  const Float80 three = sf::Int64ToF80(3);
  flags = 0U;
  EXPECT_EQ(sf::F80Div(sf::kF80PosOne, three, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
            (Float80{0xAAAA'AAAA'AAAA'AAABULL, static_cast<uint16_t>(sf::kF80ExpBias - 2)}));
  EXPECT_EQ(flags, sf::flag::kInexact);

  const Float80 two = sf::Int64ToF80(2);
  flags = 0U;
  EXPECT_EQ(sf::F80Sqrt(two, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
            (Float80{0xB504'F333'F9DE'6484ULL, sf::kF80ExpBias}));
  EXPECT_EQ(flags, sf::flag::kInexact);

  // `FCW.PC` rounds significand to 24 or 53 bits while keeping full 15-bit exponent range.
  flags = 0U;
  EXPECT_EQ(sf::F80Add(sf::kF80PosOne, two_m63, RoundMode::TIE_EVEN, F80Precision::PC_24, flags),
            sf::kF80PosOne);
  EXPECT_EQ(flags, sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F80Add(sf::kF80PosOne, two_m63, RoundMode::POS_INF, F80Precision::PC_24, flags),
            (Float80{0x8000'0100'0000'0000ULL, sf::kF80ExpBias}));
  EXPECT_EQ(flags, sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F80Add(sf::kF80PosOne, two_m63, RoundMode::POS_INF, F80Precision::PC_53, flags),
            (Float80{0x8000'0000'0000'0800ULL, sf::kF80ExpBias}));
  EXPECT_EQ(flags, sf::flag::kInexact);

  const Float80 p2_10000{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias + 10000)};
  const Float80 p2_5000{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias + 5000)};
  flags = 0U;
  EXPECT_EQ(sf::F80Mul(p2_10000, p2_5000, RoundMode::TIE_EVEN, F80Precision::PC_24, flags),
            (Float80{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias + 15000)}));
  EXPECT_EQ(flags, 0U);

  // Overflow under `PC_24` / `PC_53` (`ZERO`) returns the precision-masked max finite value.
  const Float80 max_pc64{0xFFFF'FFFF'FFFF'FFFFULL, static_cast<uint16_t>(sf::kF80ExpMax - 1)};
  flags = 0U;
  EXPECT_EQ(sf::F80Add(max_pc64, max_pc64, RoundMode::ZERO, F80Precision::PC_24, flags),
            (Float80{0xFFFF'FF00'0000'0000ULL, static_cast<uint16_t>(sf::kF80ExpMax - 1)}));
  EXPECT_EQ(flags, sf::flag::kOverflow | sf::flag::kInexact);

  flags = 0U;
  EXPECT_EQ(sf::F80Add(max_pc64, max_pc64, RoundMode::ZERO, F80Precision::PC_53, flags),
            (Float80{0xFFFF'FFFF'FFFF'F800ULL, static_cast<uint16_t>(sf::kF80ExpMax - 1)}));
  EXPECT_EQ(flags, sf::flag::kOverflow | sf::flag::kInexact);

  // After-rounding tininess at `min_normal_f80 = 2^-16382`:
  //   - `2^-8191*(1 + 2^-33) * 2^-8191*(1 - 2^-33) = 2^-16382*(1 - 2^-66)` rounds up
  //     to `min_normal` even in unbounded 64-bit RNE -> `kInexact` only (not tiny!).
  //   - `min_norm * (1 - 2^-64) = (2^64 - 1) * 2^-16446` is exact in unbounded 64-bit
  //     precision (below `min_normal` -> tiny!) -> rounds to `min_normal` with `UF | NX`.
  const Float80 one_minus_2m64{0xFFFF'FFFF'FFFF'FFFFULL,
                               static_cast<uint16_t>(sf::kF80ExpBias - 1)};
  const Float80 min_norm{sf::kF80IntBit, 0x0001U};
  const Float80 nf_a{sf::kF80IntBit | (uint64_t{1} << 30),
                     static_cast<uint16_t>(sf::kF80ExpBias - 8191)};
  const Float80 nf_b{0xFFFF'FFFF'8000'0000ULL, static_cast<uint16_t>(sf::kF80ExpBias - 8192)};
  flags = 0U;
  EXPECT_EQ(sf::F80Mul(nf_a, nf_b, RoundMode::TIE_EVEN, F80Precision::PC_64, flags), min_norm);
  EXPECT_EQ(flags, sf::flag::kInexact);
  flags = 0U;
  EXPECT_EQ(sf::F80Mul(min_norm, one_minus_2m64, RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
            min_norm);
  EXPECT_EQ(flags, sf::flag::kUnderflow | sf::flag::kInexact);
  flags = 0U;
  const Float80 half_sub{0x0000'0000'0000'0001ULL, 0x0000U};
  EXPECT_EQ(
      sf::F80Mul(half_sub, Float80{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias - 1)},
                 RoundMode::TIE_EVEN, F80Precision::PC_64, flags),
      sf::kF80PosZero);
  EXPECT_EQ(flags, sf::flag::kInputDenormal | sf::flag::kUnderflow | sf::flag::kInexact);
}

TEST(FpHelpersTest, Float80CompareRemScaleExtractAndConversions) {
  namespace sf = prism::softfp;
  using sf::F80CmpResult;
  using sf::Float80;
  using sf::RoundMode;

  uint32_t flags = 0U;
  const Float80 one = sf::kF80PosOne;
  const Float80 one_half = sf::F32ToF80(std::bit_cast<uint32_t>(1.5f), flags);
  const Float80 two_half = sf::F32ToF80(std::bit_cast<uint32_t>(2.5f), flags);
  const Float80 three_half = sf::F32ToF80(std::bit_cast<uint32_t>(3.5f), flags);
  const Float80 zero_75 = sf::F32ToF80(std::bit_cast<uint32_t>(0.75f), flags);
  const Float80 half = sf::F32ToF80(std::bit_cast<uint32_t>(0.5f), flags);
  const Float80 qnan{sf::kF80IntBit | sf::kF80QuietBit | 1ULL, 0x7FFFU};

  // `F80Compare`.
  flags = 0U;
  EXPECT_EQ(sf::F80Compare(sf::kF80PosZero, sf::kF80NegZero, false, flags), F80CmpResult::EQ);
  EXPECT_EQ(sf::F80Compare(one, two_half, false, flags), F80CmpResult::LT);
  EXPECT_EQ(sf::F80Compare(two_half, one, false, flags), F80CmpResult::GT);
  EXPECT_EQ(sf::F80Compare(qnan, one, false, flags), F80CmpResult::UNORDERED);
  EXPECT_EQ(flags, 0U);
  EXPECT_EQ(sf::F80Compare(qnan, one, true, flags), F80CmpResult::UNORDERED);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // `F80RoundToInt`.
  flags = 0U;
  EXPECT_EQ(sf::F80RoundToInt(two_half, RoundMode::TIE_EVEN, flags), sf::Int64ToF80(2));
  EXPECT_EQ(sf::F80RoundToInt(two_half, RoundMode::TIE_AWAY, flags), sf::Int64ToF80(3));
  EXPECT_EQ(sf::F80RoundToInt(three_half, RoundMode::TIE_EVEN, flags), sf::Int64ToF80(4));
  EXPECT_EQ(sf::F80RoundToInt(sf::F80Negate(zero_75), RoundMode::NEG_INF, flags),
            sf::Int64ToF80(-1));
  EXPECT_EQ(sf::F80RoundToInt(sf::F80Negate(half), RoundMode::ZERO, flags), sf::kF80NegZero);
  EXPECT_EQ(flags, sf::flag::kInexact);

  // `FPREM` (truncating) vs `FPREM1` (IEEE nearest-even).
  flags = 0U;
  const sf::F80RemResult prem_25 = sf::F80Rem(two_half, one, /*ieee_nearest=*/false, flags);
  EXPECT_FALSE(prem_25.incomplete);
  EXPECT_EQ(prem_25.rem, half);
  EXPECT_EQ(prem_25.low_quotient, 2U);

  const sf::F80RemResult prem1_25 = sf::F80Rem(two_half, one, /*ieee_nearest=*/true, flags);
  EXPECT_FALSE(prem1_25.incomplete);
  EXPECT_EQ(prem1_25.rem, half);
  EXPECT_EQ(prem1_25.low_quotient, 2U);

  const sf::F80RemResult prem1_35 = sf::F80Rem(three_half, one, /*ieee_nearest=*/true, flags);
  EXPECT_FALSE(prem1_35.incomplete);
  EXPECT_EQ(prem1_35.rem, sf::F80Negate(half));
  EXPECT_EQ(prem1_35.low_quotient, 4U);

  const sf::F80RemResult prem1_075 = sf::F80Rem(zero_75, one, /*ieee_nearest=*/true, flags);
  EXPECT_FALSE(prem1_075.incomplete);
  EXPECT_EQ(prem1_075.rem, sf::F32ToF80(std::bit_cast<uint32_t>(-0.25f), flags));
  EXPECT_EQ(prem1_075.low_quotient, 1U);

  // Incomplete multi-step reduction: `2^10000 mod 1.5 == 1.0`.
  Float80 acc{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias + 10000)};
  int steps = 0;
  bool incomplete = false;
  do {
    const sf::F80RemResult r = sf::F80Rem(acc, one_half, /*ieee_nearest=*/false, flags);
    acc = r.rem;
    incomplete = r.incomplete;
    ++steps;
    ASSERT_LT(steps, 200);
  } while (incomplete);
  EXPECT_GT(steps, 1);
  EXPECT_EQ(acc, one);
  EXPECT_EQ(flags, 0U);

  // `F80Scale`.
  flags = 0U;
  EXPECT_EQ(sf::F80Scale(one_half, sf::Int64ToF80(10), RoundMode::TIE_EVEN, flags),
            sf::Int64ToF80(1536));
  EXPECT_EQ(sf::F80Scale(one, sf::kF80PosInf, RoundMode::TIE_EVEN, flags), sf::kF80PosInf);
  EXPECT_EQ(sf::F80Scale(one, sf::kF80NegInf, RoundMode::TIE_EVEN, flags), sf::kF80PosZero);
  EXPECT_EQ(sf::F80Scale(sf::kF80PosZero, sf::kF80PosInf, RoundMode::TIE_EVEN, flags),
            sf::kF80Indefinite);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // `F80Extract`.
  flags = 0U;
  const sf::F80ExtractResult ex = sf::F80Extract(sf::Int64ToF80(-6), flags);
  EXPECT_EQ(ex.exp_val, sf::Int64ToF80(2));
  EXPECT_EQ(ex.sig_val, sf::F80Negate(one_half));
  EXPECT_EQ(flags, 0U);

  const sf::F80ExtractResult ex_zero = sf::F80Extract(sf::kF80NegZero, flags);
  EXPECT_EQ(ex_zero.exp_val, sf::kF80NegInf);
  EXPECT_EQ(ex_zero.sig_val, sf::kF80NegZero);
  EXPECT_EQ(flags, sf::flag::kDivideByZero);

  // `F80ToF32` / `F80ToF64` including `AFTER_ROUNDING` tininess boundary.
  flags = 0U;
  const Float80 not_tiny_f80 = sf::F64ToF80(0x380F'FFFF'F000'0000ULL, flags);
  EXPECT_EQ(sf::F80ToF32(not_tiny_f80, RoundMode::TIE_EVEN, flags), 0x0080'0000U);
  EXPECT_EQ(flags, sf::flag::kInexact);
  flags = 0U;
  EXPECT_EQ(sf::F80ToF64(sf::kF80Indefinite, RoundMode::TIE_EVEN, flags), 0xFFF8'0000'0000'0000ULL);
  EXPECT_EQ(flags, 0U);

  // `F80ToF32` / `F80ToF64` on sNaN and unsupported encodings.
  const Float80 f80_snan{sf::kF80IntBit | (uint64_t{0x123} << 40), 0x7FFFU};
  const Float80 f80_unnormal{0x4000'0000'0000'0000ULL, 0x3FFFU};
  flags = 0U;
  EXPECT_EQ(sf::F80ToF32(f80_snan, RoundMode::TIE_EVEN, flags), 0x7FC0'0123U);
  EXPECT_EQ(flags, sf::flag::kInvalid);
  flags = 0U;
  EXPECT_EQ(sf::F80ToF64(f80_snan, RoundMode::TIE_EVEN, flags),
            0x7FF8'0000'0000'0000ULL | (uint64_t{0x123} << 29));
  EXPECT_EQ(flags, sf::flag::kInvalid);
  flags = 0U;
  EXPECT_EQ(sf::F80ToF32(f80_unnormal, RoundMode::TIE_EVEN, flags), 0xFFC0'0000U);
  EXPECT_EQ(flags, sf::flag::kInvalid);
  flags = 0U;
  EXPECT_EQ(sf::F80ToF64(f80_unnormal, RoundMode::TIE_EVEN, flags), 0xFFF8'0000'0000'0000ULL);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // Integer conversions & indefinite on invalid/overflow.
  flags = 0U;
  EXPECT_EQ(sf::F80ToInt64(sf::Int64ToF80(INT64_MIN), RoundMode::TIE_EVEN, flags), INT64_MIN);
  EXPECT_EQ(flags, 0U);
  EXPECT_EQ(sf::F80ToInt64(sf::Int64ToF80(INT64_MAX), RoundMode::TIE_EVEN, flags), INT64_MAX);
  EXPECT_EQ(flags, 0U);
  EXPECT_EQ(sf::F80ToInt16(sf::Int64ToF80(40000), RoundMode::TIE_EVEN, flags), INT16_MIN);
  EXPECT_EQ(flags, sf::flag::kInvalid);
  flags = 0U;
  EXPECT_EQ(sf::F80ToInt32(sf::kF80PosInf, RoundMode::TIE_EVEN, flags), INT32_MIN);
  EXPECT_EQ(flags, sf::flag::kInvalid);
  flags = 0U;
  EXPECT_EQ(sf::F80ToInt64(Float80{sf::kF80IntBit, static_cast<uint16_t>(sf::kF80ExpBias + 63)},
                           RoundMode::TIE_EVEN, flags),
            INT64_MIN);
  EXPECT_EQ(flags, sf::flag::kInvalid);

  // Packed 80-bit BCD round-trip & overflow indefinite.
  uint8_t bcd[10]{};
  flags = 0U;
  sf::F80ToBcd(sf::Int64ToF80(999'999'999'999'999'999LL), RoundMode::TIE_EVEN, bcd, flags);
  EXPECT_EQ(flags, 0U);
  for (int i = 0; i < 9; ++i) {
    EXPECT_EQ(bcd[i], 0x99U);
  }
  EXPECT_EQ(bcd[9], 0x00U);
  EXPECT_EQ(sf::BcdToF80(bcd), sf::Int64ToF80(999'999'999'999'999'999LL));

  uint8_t neg_zero_bcd[10]{};
  sf::F80ToBcd(sf::kF80NegZero, RoundMode::TIE_EVEN, neg_zero_bcd, flags);
  EXPECT_EQ(neg_zero_bcd[9], 0x80U);
  EXPECT_EQ(sf::BcdToF80(neg_zero_bcd), sf::kF80NegZero);

  uint8_t indef_bcd[10]{};
  flags = 0U;
  sf::F80ToBcd(sf::Int64ToF80(1'000'000'000'000'000'000LL), RoundMode::TIE_EVEN, indef_bcd, flags);
  EXPECT_EQ(flags, sf::flag::kInvalid);
  EXPECT_EQ(indef_bcd[7], 0xC0U);
  EXPECT_EQ(indef_bcd[8], 0xFFU);
  EXPECT_EQ(indef_bcd[9], 0xFFU);

  // 10-byte little-endian serialization round-trip.
  uint8_t raw[10]{};
  const Float80 sample{0xC90F'DAA2'2168'C235ULL, 0x4000U};  // ~pi
  sf::StoreFloat80(sample, raw);
  EXPECT_EQ(raw[0], 0x35U);
  EXPECT_EQ(raw[8], 0x00U);
  EXPECT_EQ(raw[9], 0x40U);
  EXPECT_EQ(sf::LoadFloat80(raw), sample);
}

}  // namespace
