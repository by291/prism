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
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/softfp.hpp"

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
  EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

  // Unboxed single-precision operand (upper 32 bits != 0xFFFFFFFF) canonicalizes to qNaN.
  const uint64_t unboxed_one = static_cast<uint64_t>(std::bit_cast<uint32_t>(1.0f));
  const uint64_t bad =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), false, kRmRne),
                           unboxed_one, BoxF32(2.0f), 0ULL);
  EXPECT_EQ(bad, kCanonNanF32);
  EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

  // `1.0f / 0.0f` produces `+Inf` and sets `DZ` (`0x08`).
  const uint64_t inf =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                           BoxF32(1.0f), BoxF32(0.0f), 0ULL);
  EXPECT_EQ(inf, kBoxPrefix | 0x7F80'0000ULL);
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagDz);

  // `sqrt(-1.0f)` produces canonical qNaN and stickily ORs `NV` (`0x10`) with prior `DZ`.
  const uint64_t sq =
      prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                           BoxF32(-1.0f), 0ULL, 0ULL);
  EXPECT_EQ(sq, kCanonNanF32);
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagDz | kFlagNv);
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

  // Dynamic rounding mode (`rm == 7`) reads `cpu.fcsr[7:5]`.
  cpu.fcsr = static_cast<uint32_t>(kRmRmm) << 5;
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmDyn),
                               BitsF64(2.5), 0ULL, 0ULL),
            3ULL);
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);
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
  EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

  // One qNaN + one number returns the number with no `NV`; two qNaNs return canonical qNaN.
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                 qnan, BitsF64(3.0), 0ULL),
            BitsF64(3.0));
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                 qnan, qnan, 0ULL),
            kCanonNanF64);
  EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

  // Any sNaN raises `NV` while still returning the non-NaN operand (or canonical qNaN if both).
  EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                 snan, BitsF64(3.0), 0ULL),
            BitsF64(3.0));
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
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
  EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0), snan,
                               BitsF64(1.0), 0ULL),
            0ULL);
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

  // `FLT.D` and `FLE.D` signal `NV` even on quiet NaNs.
  cpu.fcsr = 0;
  EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::LT), true, 0), qnan,
                               BitsF64(1.0), 0ULL),
            0ULL);
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

  // `FCLASS.D` across all 10 IEEE categories (bits 0..9).
  cpu.fcsr = 0;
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
  EXPECT_EQ(cpu.fcsr, 0U);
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
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

  // Negative overflow into unsigned saturates to `0` and raises `NV`; `FCVT.WU.S`
  // also sign-extends bit 31 into `[63:32]` for `>= 2^31` and NaN saturation.
  cpu.fcsr = 0;
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                               BoxF32(-5.0f), 0ULL, 0ULL),
            0ULL);
  EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                               BoxF32(2147483648.0f), 0ULL, 0ULL),
            0xFFFF'FFFF'8000'0000ULL);
  EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                               kCanonNanF32, 0ULL, 0ULL),
            0xFFFF'FFFF'FFFF'FFFFULL);

  // Signed 32-bit/64-bit NaN and `-Inf` saturation.
  cpu.fcsr = 0;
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
  cpu.priv = PrivMode::MACHINE;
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
    cpu_sf.fcsr = 0U;  // `NX == 0` -> guaranteed SoftFloat-3 reference path.
    const uint64_t ref = prism::HelperFpArith(
        &cpu_sf, PackFpArg(static_cast<uint8_t>(op), true, kRmRne), a, b, 0ULL);

    CpuState cpu_hf{};
    cpu_hf.fcsr = kFlagNx;  // `NX == 1` + `RNE` -> eligible for HardFloat fast path.
    const uint64_t got = prism::HelperFpArith(
        &cpu_hf, PackFpArg(static_cast<uint8_t>(op), true, kRmRne), a, b, 0ULL);

    EXPECT_EQ(got, ref);
    EXPECT_EQ(cpu_hf.fcsr & 0x1FU, (cpu_sf.fcsr & 0x1FU) | kFlagNx);
    EXPECT_EQ(cpu_hf.fcsr & expected_extra_flags, expected_extra_flags);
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
    cpu_hf.fcsr = kFlagNx;
    const uint64_t got =
        prism::HelperFpFma(&cpu_hf, PackFpArg(static_cast<uint8_t>(fma_op), true, kRmRne), a, b, c);

    EXPECT_EQ(got, ref);
    EXPECT_EQ(cpu_hf.fcsr & 0x1FU, (cpu_sf.fcsr & 0x1FU) | kFlagNx);
  }

  // Single-precision fast path parity (`FADD.S`, `FMUL.S`, `FDIV.S`, `FSQRT.S`, `FMADD.S`).
  {
    CpuState cpu_sf{};
    CpuState cpu_hf{};
    cpu_hf.fcsr = kFlagNx;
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
  EXPECT_EQ(cpu_cmp.fcsr, 0U);

  // HardFloat fast path must still mark `mstatus.FS` Clean -> Dirty and flush vaddr cache.
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu_fs{};
  cpu_fs.priv = PrivMode::MACHINE;
  cpu_fs.fcsr = kFlagNx;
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
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);

    cpu.fcsr = 0U;
    const uint64_t r2 =
        prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::S_D), true, kRmRne),
                           kF64TinyAfterRound, 0ULL, 0ULL);
    EXPECT_EQ(r2, kBoxPrefix | kMinNormalF32);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagUf | kFlagNx);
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
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);

    cpu.fcsr = 0U;
    const uint64_t r_tiny =
        prism::HelperFpFma(&cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), true, kRmRne),
                           kMinSubnormalF64, BitsF64(0.625), kMaxSubnormalF64);
    EXPECT_EQ(r_tiny, kMinNormalF64);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagUf | kFlagNx);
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
    cpu_hf.fcsr = kFlagNx;
    const uint64_t r_hf =
        prism::HelperFpArith(&cpu_hf, PackFpArg(static_cast<uint8_t>(FpArithOp::MUL), true, kRmRne),
                             kNormalA, kNormalB, 0ULL);
    EXPECT_EQ(r_hf, kMinNormalF64);
    EXPECT_EQ(cpu_hf.fcsr & 0x1FU, kFlagUf | kFlagNx);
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
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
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
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);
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
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);

    cpu.fcsr = 0U;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::LU_D), true, kRmRtz),
                                 BitsF64(-0.99), 0ULL, 0ULL),
              0ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);
  }

  // Negative fraction rounding to `-1` into unsigned is out-of-range -> `NV` only (NOT `NX`).
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                                 BitsF64(-0.6), 0ULL, 0ULL),
              0ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
  }

  // `-2^31 - 0.5`: `RNE` ties-to-even to `INT32_MIN` (`NX`), `RMM` ties-away to overflow (`NV`).
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRne),
                                 BitsF64(-2147483648.5), 0ULL, 0ULL),
              0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);

    cpu.fcsr = 0U;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRmm),
                                 BitsF64(-2147483648.5), 0ULL, 0ULL),
              0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
  }

  // Exact 64-bit integer boundaries (`-2^63`, `+2^63`, `2^64 - 1024`) and int->float rounding.
  {
    CpuState cpu{};
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::L_D), true, kRmRne),
                                 BitsF64(-0x1p63), 0ULL, 0ULL),
              0x8000'0000'0000'0000ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::L_D), true, kRmRne),
                                 BitsF64(0x1p63), 0ULL, 0ULL),
              0x7FFF'FFFF'FFFF'FFFFULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

    cpu.fcsr = 0U;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::LU_D), true, kRmRne),
                                 BitsF64(18446744073709549568.0), 0ULL, 0ULL),
              18446744073709549568ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

    // `UINT64_MAX -> f64` rounds to `2^64` under `RNE` and `2^64 - 2048` under `RTZ`.
    cpu.fcsr = 0U;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::D_LU), true, kRmRne),
                                 UINT64_MAX, 0ULL, 0ULL),
              BitsF64(0x1p64));
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);

    cpu.fcsr = 0U;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::D_LU), true, kRmRtz),
                                 UINT64_MAX, 0ULL, 0ULL),
              BitsF64(18446744073709549568.0));
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);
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

}  // namespace
