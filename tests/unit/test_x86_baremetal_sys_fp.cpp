// =============================================================================
// tests/unit/test_x86_baremetal_sys_fp.cpp — x86_64 Bare-Metal FP/SIMD & Debug Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "jit/backend/tb_types.hpp"
#include "x86_baremetal_test_helpers.hpp"

namespace {

using namespace prism::test_x86_baremetal;

// -----------------------------------------------------------------------------
// Test 5: 80-Bit `x87` `long double` + 512-Byte `FXSAVE64` / `FXRSTOR64`
// -----------------------------------------------------------------------------

struct X87FxsaveResult {
  bool halted = false;
  bool reset_hygiene_ok = false;
  int64_t ext_i64 = 0;
  prism::softfp::Float80 sqrt2_f80{};
  double sin_half = 0.0;
  double cos_half = 0.0;
  int64_t fyl2x_i64 = 0;
  int64_t fprem1_i64 = 0;
  uint16_t fxsave_fcw = 0U;
  uint16_t fxsave_fsw = 0U;
  uint8_t fxsave_ftw_abridged = 0U;
  uint32_t fxsave_mxcsr = 0U;
  prism::softfp::Float80 fxsave_st0{};
  prism::softfp::Float80 fxsave_st1{};
  std::array<std::array<uint64_t, 2>, 4> fxsave_xmm{};
  uint16_t fsw_pre = 0U;
  uint16_t fcw_after = 0U;
  uint16_t fsw_after = 0U;
  uint32_t mxcsr_after = 0U;
  prism::softfp::Float80 st0_restored{};
  prism::softfp::Float80 st1_restored{};
  prism::softfp::Float80 final_sum{};
  std::array<std::array<uint64_t, 2>, 4> xmm_after{};
  prism::CpuState cpu{};
};

X87FxsaveResult RunX87LongDoubleAndFxsave64(bool use_jit) {
  constexpr Addr kCodePc = 0x1000ULL;
  constexpr Addr kDataBase = 0x4000ULL;

  // Input offsets relative to `kDataBase` (all 16-byte buffers aligned).
  constexpr int32_t kOffAF80 = 0x000;          // 1.0 + 2^-60 (vanishes in IEEE f64)
  constexpr int32_t kOffBF80 = 0x010;          // 2^60
  constexpr int32_t kOffTwoF64 = 0x020;        // 2.0
  constexpr int32_t kOffHalfF64 = 0x028;       // 0.5
  constexpr int32_t kOffThreeF64 = 0x030;      // 3.0
  constexpr int32_t kOffFiveF64 = 0x038;       // 5.0
  constexpr int32_t kOffEightF64 = 0x040;      // 8.0
  constexpr int32_t kOffSavedMxcsr = 0x050;    // 0x3F80 (RC=RDN, all masked)
  constexpr int32_t kOffClobberMxcsr = 0x054;  // 0x5F80 (RC=RUP, all masked)
  constexpr int32_t kOffSavedFcw = 0x058;      // 0x077F (PC=64b, RC=RDN, all masked)
  constexpr int32_t kOffXmmInit = 0x060;       // 4 * 16 bytes
  constexpr int32_t kOffOddF80 = 0x0A0;        // 1 + 3*2^-63 (breaks RDN vs RNE tie with sqrt(2))
  constexpr int32_t kOffFxsaveBuf = 0x100;     // 512 bytes, 16-byte aligned

  // Output offsets relative to `kDataBase`.
  constexpr int32_t kOffOutExtI64 = 0x300;
  constexpr int32_t kOffOutSqrt2F80 = 0x310;
  constexpr int32_t kOffOutSinF64 = 0x320;
  constexpr int32_t kOffOutCosF64 = 0x328;
  constexpr int32_t kOffOutFyl2xI64 = 0x330;
  constexpr int32_t kOffOutFprem1I64 = 0x338;
  constexpr int32_t kOffOutFcwAfter = 0x340;
  constexpr int32_t kOffOutFswAfter = 0x342;
  constexpr int32_t kOffOutMxcsrAfter = 0x344;
  constexpr int32_t kOffOutSt0Restored = 0x350;
  constexpr int32_t kOffOutSt1Restored = 0x360;
  constexpr int32_t kOffOutFinalSum = 0x370;
  constexpr int32_t kOffOutXmmAfter = 0x380;
  constexpr int32_t kOffOutFswPre = 0x3C0;

  constexpr prism::softfp::Float80 kValA{0x8000'0000'0000'0008ULL, 0x3FFFU};  // 1 + 2^-60
  constexpr prism::softfp::Float80 kValB{0x8000'0000'0000'0000ULL, 0x403BU};  // 2^60
  constexpr prism::softfp::Float80 kValOdd{0x8000'0000'0000'0003ULL, 0x3FFFU};
  constexpr uint32_t kSavedMxcsr = 0x3F80U;
  constexpr uint32_t kClobberMxcsr = 0x5F80U;
  constexpr uint16_t kSavedFcw = 0x077FU;
  constexpr std::array<std::array<uint64_t, 2>, 4> kXmmInit = {{
      {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL},
      {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL},
      {0xAAAA'BBBB'CCCC'DDDDULL, 0xDEAD'BEEF'CAFE'BABEULL},
      {0x3FF0'0000'0000'0000ULL, 0x4008'0000'0000'0000ULL},
  }};

  AddressSpace bus(kDramBase, kDramSize);
  WriteF80Phys(bus, kDataBase + kOffAF80, kValA);
  WriteF80Phys(bus, kDataBase + kOffBF80, kValB);
  WriteF80Phys(bus, kDataBase + kOffOddF80, kValOdd);
  WriteF64Phys(bus, kDataBase + kOffTwoF64, 2.0);
  WriteF64Phys(bus, kDataBase + kOffHalfF64, 0.5);
  WriteF64Phys(bus, kDataBase + kOffThreeF64, 3.0);
  WriteF64Phys(bus, kDataBase + kOffFiveF64, 5.0);
  WriteF64Phys(bus, kDataBase + kOffEightF64, 8.0);
  WriteBytesPhys(bus, kDataBase + kOffSavedMxcsr, &kSavedMxcsr, sizeof(kSavedMxcsr));
  WriteBytesPhys(bus, kDataBase + kOffClobberMxcsr, &kClobberMxcsr, sizeof(kClobberMxcsr));
  WriteBytesPhys(bus, kDataBase + kOffSavedFcw, &kSavedFcw, sizeof(kSavedFcw));
  for (size_t i = 0U; i < 4U; ++i) {
    WriteU64Phys(bus, kDataBase + kOffXmmInit + i * 16U, kXmmInit[i][0]);
    WriteU64Phys(bus, kDataBase + kOffXmmInit + i * 16U + 8U, kXmmInit[i][1]);
  }

  X86Asm a;
  a.MovRegImm64(X86Gpr::RBX, kDataBase);

  // 1. Extended 80-bit arithmetic beyond IEEE f64 53-bit significand precision:
  //    ((1 + 2^-60) * 2^60) + 2.0 = 2^60 + 3 = 0x1000'0000'0000'0003.
  a.Fninit();
  a.FldMem80(X86Gpr::RBX, kOffAF80);
  a.FldMem80(X86Gpr::RBX, kOffBF80);
  a.Fmulp(1U);
  a.FaddMem64(X86Gpr::RBX, kOffTwoF64);
  a.FistpMem64(X86Gpr::RBX, kOffOutExtI64);

  // 2. `FSQRT`, `FSIN`, `FCOS`, `FYL2X`, and `FPREM1`.
  a.FldMem64(X86Gpr::RBX, kOffTwoF64);
  a.Fsqrt();
  a.FstpMem80(X86Gpr::RBX, kOffOutSqrt2F80);

  a.FldMem64(X86Gpr::RBX, kOffHalfF64);
  a.Fsin();
  a.FstpMem64(X86Gpr::RBX, kOffOutSinF64);

  a.FldMem64(X86Gpr::RBX, kOffHalfF64);
  a.Fcos();
  a.FstpMem64(X86Gpr::RBX, kOffOutCosF64);

  // `FYL2X`: ST(1) * log2(ST(0)) = 3.0 * log2(8.0) = 9.0 (pops ST(0)).
  a.FldMem64(X86Gpr::RBX, kOffThreeF64);
  a.FldMem64(X86Gpr::RBX, kOffEightF64);
  a.Fyl2x();
  a.FistpMem64(X86Gpr::RBX, kOffOutFyl2xI64);

  // `FPREM1`: IEEE nearest-even remainder of 5.0 / 3.0 = -1.0 (not +2.0).
  a.FldMem64(X86Gpr::RBX, kOffThreeF64);
  a.FldMem64(X86Gpr::RBX, kOffFiveF64);
  a.Fprem1();
  a.FistpMem64(X86Gpr::RBX, kOffOutFprem1I64);
  a.FstpSt(0U);

  // 3. Populate distinctive x87 (`TOP = 6`, `FCW = 0x077F`), `MXCSR = 0x3F80`,
  //    and `XMM0..XMM3`, then snapshot with 512-byte `FXSAVE64`.
  a.Fninit();
  a.Fldcw(X86Gpr::RBX, kOffSavedFcw);
  a.FldMem80(X86Gpr::RBX, kOffAF80);         // ST(1) = 1 + 2^-60 (TOP = 7)
  a.FldMem80(X86Gpr::RBX, kOffOutSqrt2F80);  // ST(0) = sqrt(2)   (TOP = 6)
  a.Ldmxcsr(X86Gpr::RBX, kOffSavedMxcsr);
  for (uint8_t i = 0U; i < 4U; ++i) {
    a.MovdqaLoad(i, X86Gpr::RBX, kOffXmmInit + static_cast<int32_t>(i) * 16);
  }
  a.FnstswMem(X86Gpr::RBX, kOffOutFswPre);
  a.Fxsave(X86Gpr::RBX, kOffFxsaveBuf, /*is_64=*/true);

  // 4. Clobber `XMM0..XMM3`, x87 control/status/tags, physical `R7`/`R6`
  //    slots (`FNINIT` alone leaves `st_phys[0..7]` untouched), and `MXCSR`.
  for (uint8_t i = 0U; i < 4U; ++i) {
    a.Pxor(i, i);
  }
  a.Fninit();
  a.Fldz();  // Overwrites physical R7 (`ST(1)` in saved image).
  a.Fldz();  // Overwrites physical R6 (`ST(0)` in saved image).
  a.Ldmxcsr(X86Gpr::RBX, kOffClobberMxcsr);

  // 5. Restore full 512-byte state with `FXRSTOR64` and verify live state +
  //    a tie-breaking 80-bit `FADD` where `FCW.RC = RDN` differs from `TIE_EVEN`.
  a.Fxrstor(X86Gpr::RBX, kOffFxsaveBuf, /*is_64=*/true);
  a.Fnstcw(X86Gpr::RBX, kOffOutFcwAfter);
  a.FnstswMem(X86Gpr::RBX, kOffOutFswAfter);
  a.Stmxcsr(X86Gpr::RBX, kOffOutMxcsrAfter);
  for (uint8_t i = 0U; i < 4U; ++i) {
    a.MovdqaStore(X86Gpr::RBX, kOffOutXmmAfter + static_cast<int32_t>(i) * 16, i);
  }
  a.FldMem80(X86Gpr::RBX, kOffOddF80);  // ST(0) = 1 + 3*2^-63, ST(1) = sqrt(2), ST(2) = kValA
  a.FaddSt0(1U);  // Exact halfway tie -> RDN yields ...3243, TIE_EVEN yields ...3244.
  a.FstpMem80(X86Gpr::RBX, kOffOutFinalSum);
  a.FstpMem80(X86Gpr::RBX, kOffOutSt0Restored);
  a.FstpMem80(X86Gpr::RBX, kOffOutSt1Restored);
  a.Hlt();

  WriteBytesPhys(bus, kCodePc, a.Bytes());

  X86TestHarness h(bus, /*io=*/nullptr, use_jit);
  // Dirty FP/SIMD state prior to `ResetToBoot` to verify full reset hygiene.
  h.ctx.cpu.vreg_lo[0] = 0xDEAD'BEEF'1234'5678ULL;
  h.ctx.cpu.vreg_hi[0] = 0xCAFE'BABE'8765'4321ULL;
  prism::X86Mxcsr(h.ctx.cpu) = 0x5FBFULL;
  h.x86->SysRegs().Fpu().fcw = 0x0C00U;
  h.x86->SysRegs().Fpu().fsw = 0x38FFU;
  h.x86->SysRegs().Fpu().ftw_abridged = 0xFFU;

  CpuBootParams boot{};
  boot.entry_pc = kCodePc;
  h.Boot(boot);

  X87FxsaveResult out{};
  out.reset_hygiene_ok = (prism::X86Mxcsr(h.ctx.cpu) == prism::kX86DefaultMxcsr) &&
                         (h.x86->SysRegs().Fpu().fcw == prism::kX86DefaultFcw) &&
                         (h.x86->SysRegs().Fpu().fsw == 0U) &&
                         (h.x86->SysRegs().Fpu().ftw_abridged == 0U);
  for (size_t i = 0U; i < 16U; ++i) {
    if (h.ctx.cpu.vreg_lo[i] != 0ULL || h.ctx.cpu.vreg_hi[i] != 0ULL) {
      out.reset_hygiene_ok = false;
    }
  }

  h.RunUntilHlt();
  out.halted = h.x86->IsWfiRequested();
  out.cpu = h.ctx.cpu;
  out.ext_i64 = static_cast<int64_t>(ReadU64Phys(bus, kDataBase + kOffOutExtI64));
  out.sqrt2_f80 = ReadF80Phys(bus, kDataBase + kOffOutSqrt2F80);
  out.sin_half = ReadF64Phys(bus, kDataBase + kOffOutSinF64);
  out.cos_half = ReadF64Phys(bus, kDataBase + kOffOutCosF64);
  out.fyl2x_i64 = static_cast<int64_t>(ReadU64Phys(bus, kDataBase + kOffOutFyl2xI64));
  out.fprem1_i64 = static_cast<int64_t>(ReadU64Phys(bus, kDataBase + kOffOutFprem1I64));

  const Addr fx = kDataBase + kOffFxsaveBuf;
  out.fxsave_fcw = ReadU16Phys(bus, fx + 0U);
  out.fxsave_fsw = ReadU16Phys(bus, fx + 2U);
  out.fxsave_ftw_abridged = ReadU8Phys(bus, fx + 4U);
  out.fxsave_mxcsr = ReadU32Phys(bus, fx + 24U);
  out.fxsave_st0 = ReadF80Phys(bus, fx + 32U);
  out.fxsave_st1 = ReadF80Phys(bus, fx + 48U);
  for (size_t i = 0U; i < 4U; ++i) {
    out.fxsave_xmm[i][0] = ReadU64Phys(bus, fx + 160U + i * 16U);
    out.fxsave_xmm[i][1] = ReadU64Phys(bus, fx + 168U + i * 16U);
    out.xmm_after[i][0] = ReadU64Phys(bus, kDataBase + kOffOutXmmAfter + i * 16U);
    out.xmm_after[i][1] = ReadU64Phys(bus, kDataBase + kOffOutXmmAfter + i * 16U + 8U);
  }

  out.fsw_pre = ReadU16Phys(bus, kDataBase + kOffOutFswPre);
  out.fcw_after = ReadU16Phys(bus, kDataBase + kOffOutFcwAfter);
  out.fsw_after = ReadU16Phys(bus, kDataBase + kOffOutFswAfter);
  out.mxcsr_after = ReadU32Phys(bus, kDataBase + kOffOutMxcsrAfter);
  out.st0_restored = ReadF80Phys(bus, kDataBase + kOffOutSt0Restored);
  out.st1_restored = ReadF80Phys(bus, kDataBase + kOffOutSt1Restored);
  out.final_sum = ReadF80Phys(bus, kDataBase + kOffOutFinalSum);
  return out;
}

TEST(X86BareMetalTest, X87LongDoubleAndFxsave64ContextSwitch) {
  constexpr prism::softfp::Float80 kValA{0x8000'0000'0000'0008ULL, 0x3FFFU};
  constexpr std::array<std::array<uint64_t, 2>, 4> kXmmInit = {{
      {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL},
      {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL},
      {0xAAAA'BBBB'CCCC'DDDDULL, 0xDEAD'BEEF'CAFE'BABEULL},
      {0x3FF0'0000'0000'0000ULL, 0x4008'0000'0000'0000ULL},
  }};
  // Independent 80-bit literals:
  //   sqrt(2) = 0xB504F333F9DE6484 * 2^-63
  //   (1 + 3*2^-63) + sqrt(2) = 0x1.3504F333F9DE6487 * 2^0 (exact halfway tie)
  //     -> RDN (FCW=0x077F) = 0x9A827999FCEF3243 * 2^-62
  //     -> TIE_EVEN         = 0x9A827999FCEF3244 * 2^-62
  constexpr prism::softfp::Float80 kRefSqrt2{0xB504'F333'F9DE'6484ULL, 0x3FFFU};
  constexpr prism::softfp::Float80 kRefSumRdn{0x9A82'7999'FCEF'3243ULL, 0x4000U};
  constexpr prism::softfp::Float80 kRefSumRne{0x9A82'7999'FCEF'3244ULL, 0x4000U};

  const X87FxsaveResult ir = RunX87LongDoubleAndFxsave64(/*use_jit=*/false);
  const X87FxsaveResult jit = RunX87LongDoubleAndFxsave64(/*use_jit=*/true);

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);
  EXPECT_TRUE(ir.reset_hygiene_ok);
  EXPECT_TRUE(jit.reset_hygiene_ok);

  // Extended precision and transcendental assertions.
  EXPECT_EQ(ir.ext_i64, int64_t{0x1000'0000'0000'0003LL});
  EXPECT_EQ(ir.sqrt2_f80, kRefSqrt2);
  EXPECT_NE(ir.sqrt2_f80.mant & 0x7FFULL, 0ULL);  // Preserves bits below f64 53-bit significand.
  EXPECT_NEAR(ir.sin_half, std::sin(0.5), 1e-15);
  EXPECT_NEAR(ir.cos_half, std::cos(0.5), 1e-15);
  EXPECT_EQ(ir.fyl2x_i64, 9);
  EXPECT_EQ(ir.fprem1_i64, -1);

  // `FXSAVE64` image and post-`FXRSTOR64` live restoration assertions.
  EXPECT_EQ(ir.fxsave_fcw, 0x077FU);
  EXPECT_EQ(ir.fxsave_fsw, ir.fsw_pre);
  EXPECT_EQ((ir.fxsave_fsw >> prism::kX86FswTopShift) & 7U, 6U);
  EXPECT_EQ(ir.fxsave_ftw_abridged, 0xC0U);  // Physical R6 and R7 occupied.
  EXPECT_EQ(ir.fxsave_mxcsr, 0x3F80U);
  EXPECT_EQ(ir.fxsave_st0, kRefSqrt2);
  EXPECT_EQ(ir.fxsave_st1, kValA);
  EXPECT_EQ(ir.fcw_after, 0x077FU);
  EXPECT_EQ(ir.fsw_after, ir.fsw_pre);
  EXPECT_EQ(ir.mxcsr_after, 0x3F80U);
  EXPECT_EQ(ir.st0_restored, kRefSqrt2);
  EXPECT_EQ(ir.st1_restored, kValA);
  EXPECT_EQ(ir.final_sum, kRefSumRdn);
  EXPECT_NE(ir.final_sum, kRefSumRne);
  for (size_t i = 0U; i < 4U; ++i) {
    EXPECT_EQ(ir.fxsave_xmm[i], kXmmInit[i]) << "FXSAVE XMM mismatch at " << i;
    EXPECT_EQ(ir.xmm_after[i], kXmmInit[i]) << "FXRSTOR XMM mismatch at " << i;
  }

  // Bit-exact `ir-interp` vs `jit` parity.
  EXPECT_EQ(jit.ext_i64, ir.ext_i64);
  EXPECT_EQ(jit.sqrt2_f80, ir.sqrt2_f80);
  EXPECT_EQ(std::bit_cast<uint64_t>(jit.sin_half), std::bit_cast<uint64_t>(ir.sin_half));
  EXPECT_EQ(std::bit_cast<uint64_t>(jit.cos_half), std::bit_cast<uint64_t>(ir.cos_half));
  EXPECT_EQ(jit.fyl2x_i64, ir.fyl2x_i64);
  EXPECT_EQ(jit.fprem1_i64, ir.fprem1_i64);
  EXPECT_EQ(jit.fcw_after, ir.fcw_after);
  EXPECT_EQ(jit.fsw_after, ir.fsw_after);
  EXPECT_EQ(jit.mxcsr_after, ir.mxcsr_after);
  EXPECT_EQ(jit.st0_restored, ir.st0_restored);
  EXPECT_EQ(jit.st1_restored, ir.st1_restored);
  EXPECT_EQ(jit.final_sum, ir.final_sum);
  EXPECT_EQ(jit.xmm_after, ir.xmm_after);
  EXPECT_EQ(prism::X86Mxcsr(jit.cpu), prism::X86Mxcsr(ir.cpu));
}

// -----------------------------------------------------------------------------
// Test 6: OS Lazy FPU Context Switch (`CR0.TS = 1` -> `#NM` -> `CLTS` + `FXRSTOR64`)
// -----------------------------------------------------------------------------

struct LazyFpuResult {
  bool halted = false;
  bool triple_faulted = false;
  uint8_t final_cpl = 0xFFU;
  uint64_t final_cr0 = 0ULL;
  uint64_t expected_fault_rip = 0ULL;
  uint64_t tbs_compiled = 0ULL;
  std::array<uint64_t, 2> out_addps{};
  std::array<uint64_t, 2> out_addsd{};
  prism::CpuState cpu{};
};

LazyFpuResult RunLazyFpuContextSwitch(bool use_jit) {
  constexpr uint64_t kPteP = uint64_t{1} << 0;
  constexpr uint64_t kPteRw = uint64_t{1} << 1;
  constexpr uint64_t kPteU = uint64_t{1} << 2;

  constexpr Addr kKernelEntry = 0x1000ULL;
  constexpr Addr kNmHandler = 0x2000ULL;
  constexpr Addr kDoneHandler = 0x3000ULL;
  constexpr Addr kUserEntry = 0x4000ULL;
  constexpr Addr kKernelStackTop = 0x5FF0ULL;
  constexpr Addr kTablesPage = 0x6000ULL;
  constexpr Addr kGdtBase = kTablesPage + 0x000ULL;
  constexpr Addr kIdtBase = kTablesPage + 0x100ULL;
  constexpr Addr kIdtrDesc = kTablesPage + 0xA00ULL;
  constexpr Addr kTssBase = kTablesPage + 0xB00ULL;
  constexpr Addr kUserData = 0x7000ULL;
  constexpr Addr kUserStackTop = 0x7FF0ULL;

  constexpr Addr kPml4 = 0x8000ULL;
  constexpr Addr kPdpt = 0x9000ULL;
  constexpr Addr kPd = 0xA000ULL;
  constexpr Addr kPt = 0xB000ULL;
  constexpr Addr kFxsaveArea = 0xC000ULL;     // Ring 0 only, 16-byte aligned.
  constexpr Addr kKernelXmmInit = 0xC200ULL;  // 4 * 16 bytes, Ring 0 only.

  const std::array<float, 4> kXmm0Init = {1.5f, 2.25f, 3.5f, -4.0f};
  const std::array<float, 4> kXmm1Init = {0.5f, 1.75f, 2.5f, 10.0f};
  const std::array<double, 2> kXmm2Init = {10.25, 20.5};
  const std::array<double, 2> kXmm3Init = {0.75, -0.5};

  AddressSpace bus(kDramBase, kDramSize);
  WriteBytesPhys(bus, kKernelXmmInit + 0U, kXmm0Init.data(), sizeof(kXmm0Init));
  WriteBytesPhys(bus, kKernelXmmInit + 16U, kXmm1Init.data(), sizeof(kXmm1Init));
  WriteBytesPhys(bus, kKernelXmmInit + 32U, kXmm2Init.data(), sizeof(kXmm2Init));
  WriteBytesPhys(bus, kKernelXmmInit + 48U, kXmm3Init.data(), sizeof(kXmm3Init));

  // Identity-mapped 4-level page tables covering pages `0x1..0xC`.
  WriteU64Phys(bus, kPml4, kPdpt | kPteP | kPteRw | kPteU);
  WriteU64Phys(bus, kPdpt, kPd | kPteP | kPteRw | kPteU);
  WriteU64Phys(bus, kPd, kPt | kPteP | kPteRw | kPteU);
  for (Addr p = 0x1ULL; p <= 0xCULL; ++p) {
    uint64_t flags = kPteP | kPteRw;
    if (p == 0x4ULL || p == 0x7ULL) {
      flags |= kPteU;  // Ring 3 code (`0x4000`) and data/stack (`0x7000`).
    }
    WriteU64Phys(bus, kPt + p * 8U, (p << 12) | flags);
  }

  // GDT with Ring 0 code/data, Ring 3 data/code, and 64-bit TSS descriptor.
  WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9BU, 0xA0U));
  WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x93U, 0xC0U));
  WriteU64Phys(bus, kGdtBase + 0x18ULL, MakeSegDesc64(0xF3U, 0xC0U));
  WriteU64Phys(bus, kGdtBase + 0x20ULL, MakeSegDesc64(0xFBU, 0xA0U));
  const uint64_t tss_lo = 0x67ULL | ((kTssBase & 0xFFFFULL) << 16) |
                          (((kTssBase >> 16) & 0xFFULL) << 32) | (uint64_t{0x89} << 40) |
                          (((kTssBase >> 24) & 0xFFULL) << 56);
  const uint64_t tss_hi = (kTssBase >> 32) & 0xFFFF'FFFFULL;
  WriteU64Phys(bus, kGdtBase + 0x28ULL, tss_lo);
  WriteU64Phys(bus, kGdtBase + 0x30ULL, tss_hi);
  WriteU64Phys(bus, kTssBase + 4U, kKernelStackTop);  // TSS64.RSP0.

  // IDT64: `#NM` (vector 7, DPL=0 gate `0x8E`) and `INT 0x80` (DPL=3 gate `0xEE`).
  WriteIdtGate64(bus, kIdtBase, static_cast<uint8_t>(prism::X86Exception::NM), kNmHandler, 0x08U,
                 0x8EU);
  WriteIdtGate64(bus, kIdtBase, 0x80U, kDoneHandler, 0x08U, 0xEEU);
  const uint16_t idtr_limit = 0x08FFU;
  WriteBytesPhys(bus, kIdtrDesc, &idtr_limit, sizeof(idtr_limit));
  WriteBytesPhys(bus, kIdtrDesc + 2U, &kIdtBase, sizeof(kIdtBase));

  // Kernel entry (`0x1000`): save initial XMM context via `FXSAVE64`, clobber
  // live `XMM0..XMM3`, set `CR0.TS = 1`, and enter Ring 3 via `IRETQ`.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RSP, kKernelStackTop);
    a.MovRegImm64(X86Gpr::RAX, kIdtrDesc);
    EmitLidtRax(a);
    a.MovRegImm32(X86Gpr::RAX, 0x28U);
    EmitLtrAx(a);

    a.MovRegImm64(X86Gpr::RSI, kKernelXmmInit);
    for (uint8_t i = 0U; i < 4U; ++i) {
      a.MovdqaLoad(i, X86Gpr::RSI, static_cast<int32_t>(i) * 16);
    }
    a.MovRegImm64(X86Gpr::RDI, kFxsaveArea);
    a.Fxsave(X86Gpr::RDI, 0, /*is_64=*/true);
    for (uint8_t i = 0U; i < 4U; ++i) {
      a.Pxor(i, i);
    }

    // Set `CR0.TS = 1` before transferring control to Ring 3.
    a.MovFromCr(X86Gpr::RAX, 0U);
    a.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(prism::kX86Cr0Ts));
    a.MovToCr(0U, X86Gpr::RAX);

    a.Xor(4U, X86Gpr::R12, X86Gpr::R12);  // #NM trap counter.
    a.Xor(4U, X86Gpr::R13, X86Gpr::R13);  // Saved faulting RIP.
    a.Xor(4U, X86Gpr::R14, X86Gpr::R14);  // Saved CR0 observed inside #NM handler.

    a.PushImm(0x1B);
    a.MovRegImm64(X86Gpr::RAX, kUserStackTop);
    a.Push(X86Gpr::RAX);
    a.PushImm(0x202);
    a.PushImm(0x23);
    a.MovRegImm64(X86Gpr::RAX, kUserEntry);
    a.Push(X86Gpr::RAX);
    a.Iretq();
    WriteBytesPhys(bus, kKernelEntry, a.Bytes());
  }

  // Ring 0 `#NM` handler (`0x2000`): records faulting RIP (`[RSP]`, no error
  // code on `#NM`), increments `R12`, captures `CR0` with `TS = 1`, runs `CLTS`
  // (flushing the stale `fp_ts = 1` TB from `LocalVaddrCache`), restores the
  // saved context via `FXRSTOR64`, and resumes Ring 3 with `IRETQ`.
  {
    X86Asm a;
    a.LoadMem(8U, X86Gpr::R13, X86Gpr::RSP, 0);
    a.Inc(8U, X86Gpr::R12);
    a.CmpImm(8U, X86Gpr::R12, 4);
    const size_t jne_disp = a.Size() + 2U;
    a.JccRel32(5U /*JNE*/, 0);
    a.Hlt();

    const size_t ok_off = a.Size();
    a.Push(X86Gpr::RAX);
    a.Push(X86Gpr::RDI);
    a.MovFromCr(X86Gpr::RAX, 0U);
    a.MovRegReg(8U, X86Gpr::R14, X86Gpr::RAX);
    a.Clts();
    a.MovRegImm64(X86Gpr::RDI, kFxsaveArea);
    a.Fxrstor(X86Gpr::RDI, 0, /*is_64=*/true);
    a.Pop(X86Gpr::RDI);
    a.Pop(X86Gpr::RAX);
    a.Iretq();

    std::vector<uint8_t> code = a.Bytes();
    WriteRel32(code, jne_disp, ok_off);
    WriteBytesPhys(bus, kNmHandler, code);
  }

  // Ring 0 completion gate (`INT 0x80` -> `0x3000`).
  {
    X86Asm a;
    a.Hlt();
    WriteBytesPhys(bus, kDoneHandler, a.Bytes());
  }

  // Ring 3 user task (`0x4000`): split with `JMP +0` so `ADDPS XMM0, XMM1`
  // begins its own TB in `LocalVaddrCache` with `fp_ts = true` and `uses_fp = true`.
  Addr expected_fault_rip = 0ULL;
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RBX, kUserData);
    a.JmpRel8(0);
    expected_fault_rip = kUserEntry + a.Size();
    a.Addps(0U, 1U);
    a.Addsd(2U, 3U);
    a.MovdqaStore(X86Gpr::RBX, 0, 0U);
    a.MovdqaStore(X86Gpr::RBX, 16, 2U);
    a.Int(0x80U);
    WriteBytesPhys(bus, kUserEntry, a.Bytes());
  }

  X86TestHarness h(bus, /*io=*/nullptr, use_jit);
  CpuBootParams boot{};
  boot.entry_pc = kKernelEntry;
  boot.arch_boot_args[1] = kPml4;
  boot.arch_boot_args[2] = kGdtBase;
  h.Boot(boot);
  h.RunUntilHlt();

  LazyFpuResult out{};
  out.halted = h.x86->IsWfiRequested();
  out.triple_faulted = h.x86->IsTripleFaulted();
  out.final_cpl = h.x86->SysRegs().Cpl();
  out.final_cr0 = h.x86->SysRegs().Cr0();
  out.expected_fault_rip = expected_fault_rip;
  out.tbs_compiled = h.ctx.stats.tbs_compiled;
  out.out_addps = {ReadU64Phys(bus, kUserData + 0U), ReadU64Phys(bus, kUserData + 8U)};
  out.out_addsd = {ReadU64Phys(bus, kUserData + 16U), ReadU64Phys(bus, kUserData + 24U)};
  out.cpu = h.ctx.cpu;
  return out;
}

TEST(X86BareMetalTest, OsLazyFpuContextSwitchViaNmAndClts) {
  const LazyFpuResult ir = RunLazyFpuContextSwitch(/*use_jit=*/false);
  const LazyFpuResult jit = RunLazyFpuContextSwitch(/*use_jit=*/true);

  const std::array<float, 4> expected_ps = {2.0f, 4.0f, 6.0f, 6.0f};
  const std::array<double, 2> expected_sd = {11.0, 20.5};
  std::array<uint64_t, 2> exp_ps_u64{};
  std::array<uint64_t, 2> exp_sd_u64{};
  std::memcpy(exp_ps_u64.data(), expected_ps.data(), sizeof(exp_ps_u64));
  std::memcpy(exp_sd_u64.data(), expected_sd.data(), sizeof(exp_sd_u64));

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);
  EXPECT_FALSE(ir.triple_faulted);
  EXPECT_FALSE(jit.triple_faulted);
  EXPECT_EQ(ir.final_cpl, 0U);
  EXPECT_EQ(jit.final_cpl, 0U);
  EXPECT_GT(jit.tbs_compiled, 0ULL);

  // `#NM` fired exactly once at `ADDPS`, observed `CR0.TS = 1`, and `CLTS` cleared it.
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 1ULL);
  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 1ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], ir.expected_fault_rip);
  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], jit.expected_fault_rip);
  EXPECT_NE(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R14)] & prism::kX86Cr0Ts, 0ULL);
  EXPECT_NE(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R14)] & prism::kX86Cr0Ts, 0ULL);
  EXPECT_EQ(ir.final_cr0 & prism::kX86Cr0Ts, 0ULL);
  EXPECT_EQ(jit.final_cr0 & prism::kX86Cr0Ts, 0ULL);

  EXPECT_EQ(ir.out_addps, exp_ps_u64);
  EXPECT_EQ(ir.out_addsd, exp_sd_u64);
  EXPECT_EQ(jit.out_addps, exp_ps_u64);
  EXPECT_EQ(jit.out_addsd, exp_sd_u64);

  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.cpu.gpr[r], ir.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
  for (size_t i = 0U; i < 4U; ++i) {
    EXPECT_EQ(jit.cpu.vreg_lo[i], ir.cpu.vreg_lo[i]) << "XMM lo mismatch at " << i;
    EXPECT_EQ(jit.cpu.vreg_hi[i], ir.cpu.vreg_hi[i]) << "XMM hi mismatch at " << i;
  }
}

// -----------------------------------------------------------------------------
// Test 7: `MMX`/`EMMS`/`x87` Aliasing + SSE4.2 `PCMPISTRI` & Castagnoli `CRC32`
// -----------------------------------------------------------------------------

struct MmxSse42Result {
  bool halted = false;
  uint64_t mm_paddd = 0ULL;
  uint64_t mm_pmullw = 0ULL;
  uint16_t fxsave_fsw = 0U;
  uint8_t fxsave_ftw_abridged = 0U;
  prism::softfp::Float80 alias_st0{};
  prism::softfp::Float80 alias_st1{};
  prism::softfp::Float80 alias_st2{};
  uint64_t x87_sum_after_emms = 0ULL;
  uint16_t fsw_after_x87 = 0U;
  prism::CpuState cpu{};
};

MmxSse42Result RunMmxAliasingAndSse42Kernel(bool use_jit) {
  constexpr Addr kCodePc = 0x1000ULL;
  constexpr Addr kDataBase = 0x4000ULL;

  constexpr int32_t kOffMmIn0 = 0x000;
  constexpr int32_t kOffMmIn1 = 0x008;
  constexpr int32_t kOffMmMulA = 0x010;
  constexpr int32_t kOffMmMulB = 0x018;
  constexpr int32_t kOffStr = 0x040;     // 64B zero-padded (>32B string).
  constexpr int32_t kOffNeedle = 0x080;  // 16B zero-padded needle.
  constexpr int32_t kOffCrcBuf = 0x090;  // 15 bytes = 8 + 4 + 2 + 1.
  constexpr int32_t kOffOutPaddd = 0x200;
  constexpr int32_t kOffOutPmullw = 0x208;
  constexpr int32_t kOffOutX87Sum = 0x210;
  constexpr int32_t kOffOutFsw = 0x218;
  constexpr int32_t kOffOutFxsave = 0x300;  // 512 bytes, 16-byte aligned.

  constexpr uint64_t kMmIn0 = 0x0003'0004'0001'0002ULL;
  constexpr uint64_t kMmIn1 = 0x0000'0020'0000'0010ULL;
  constexpr std::array<int16_t, 4> kMulA = {-3, 100, 200, -10};
  constexpr std::array<int16_t, 4> kMulB = {7, -4, 5, -6};
  constexpr char kTestStr[] = "prism-rv x86_64 SSE4.2 PCMPISTRI strlen/strchr kernel!";
  constexpr char kNeedle[] = "/";
  constexpr std::array<uint8_t, 15> kCrcBytes = {
      '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F',
  };

  AddressSpace bus(kDramBase, kDramSize);
  WriteU64Phys(bus, kDataBase + kOffMmIn0, kMmIn0);
  WriteU64Phys(bus, kDataBase + kOffMmIn1, kMmIn1);
  WriteBytesPhys(bus, kDataBase + kOffMmMulA, kMulA.data(), sizeof(kMulA));
  WriteBytesPhys(bus, kDataBase + kOffMmMulB, kMulB.data(), sizeof(kMulB));
  WriteBytesPhys(bus, kDataBase + kOffStr, kTestStr, std::strlen(kTestStr));
  WriteBytesPhys(bus, kDataBase + kOffNeedle, kNeedle, 1U);
  WriteBytesPhys(bus, kDataBase + kOffCrcBuf, kCrcBytes.data(), kCrcBytes.size());

  X86Asm a;
  a.MovRegImm64(X86Gpr::RBX, kDataBase);

  // 1. MMX packed arithmetic (`PADDD` / `PMULLW`) + `FXSAVE64` snapshot of
  //    physically aliased `ST(0..2)` (`mant == MM0..2`, `sign_exp == 0xFFFF`).
  a.MovqMmLoad(0U, X86Gpr::RBX, kOffMmIn0);
  a.MovqMmLoad(1U, X86Gpr::RBX, kOffMmMulA);
  a.MovqMmLoad(2U, X86Gpr::RBX, kOffMmIn1);
  a.PadddMm(0U, 2U);
  a.MovqMmLoad(3U, X86Gpr::RBX, kOffMmMulB);
  a.Simd0F(0U, 0xD5U, 1U, 3U);  // `PMULLW MM1, MM3`
  a.MovqMmStore(X86Gpr::RBX, kOffOutPaddd, 0U);
  a.MovqMmStore(X86Gpr::RBX, kOffOutPmullw, 1U);
  a.Fxsave(X86Gpr::RBX, kOffOutFxsave, /*is_64=*/true);

  // 2. `EMMS` clears all 8 abridged tag bits so a full 8-deep x87 calculation
  //    succeeds without `#IS` stack overflow.
  a.Emms();
  for (int i = 0; i < 8; ++i) {
    a.Fld1();
  }
  for (int i = 0; i < 7; ++i) {
    a.Faddp(1U);
  }
  a.FistpMem64(X86Gpr::RBX, kOffOutX87Sum);
  a.FnstswMem(X86Gpr::RBX, kOffOutFsw);

  // 3. SSE4.2 `PCMPISTRI` `strlen` (`imm8 = 0x08`: ubyte, equal-each, positive, LS index).
  a.Pxor(0U, 0U);
  a.LeaMem(X86Gpr::RSI, X86Gpr::RBX, kOffStr - 16);
  a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(int64_t{-16}));
  const size_t strlen_loop = a.Size();
  a.AddImm(8U, X86Gpr::RSI, 16);
  a.AddImm(8U, X86Gpr::RAX, 16);
  a.Simd0F3AMem(0x66U, 0x63U, 0U, X86Gpr::RSI, 0, 0x08U);
  const int8_t strlen_rel =
      static_cast<int8_t>(static_cast<int64_t>(strlen_loop) - static_cast<int64_t>(a.Size() + 2U));
  a.JccRel8(5U /*JNE*/, strlen_rel);
  a.Add(8U, X86Gpr::RAX, X86Gpr::RCX);
  a.MovRegReg(8U, X86Gpr::R12, X86Gpr::RAX);  // R12 = strlen

  // 4. SSE4.2 `PCMPISTRI` `strchr` (`imm8 = 0x00`: ubyte, equal-any, positive, LS index).
  a.MovdquLoad(0U, X86Gpr::RBX, kOffNeedle);
  a.LeaMem(X86Gpr::RSI, X86Gpr::RBX, kOffStr - 16);
  a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(int64_t{-16}));
  const size_t strchr_loop = a.Size();
  a.AddImm(8U, X86Gpr::RSI, 16);
  a.AddImm(8U, X86Gpr::RAX, 16);
  a.Simd0F3AMem(0x66U, 0x63U, 0U, X86Gpr::RSI, 0, 0x00U);
  const int8_t strchr_rel =
      static_cast<int8_t>(static_cast<int64_t>(strchr_loop) - static_cast<int64_t>(a.Size() + 2U));
  a.JccRel8(7U /*JA: CF==0 && ZF==0*/, strchr_rel);
  const size_t jc_off = a.Size();
  a.JccRel8(2U /*JC: match found*/, 0);
  a.MovRegImm64(X86Gpr::R13, ~uint64_t{0});
  const size_t jmp_done_off = a.Size();
  a.JmpRel8(0);
  const size_t found_off = a.Size();
  a.Add(8U, X86Gpr::RAX, X86Gpr::RCX);
  a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RAX);  // R13 = strchr index
  const size_t crc_off = a.Size();

  // 5. Multi-width SSE4.2 Castagnoli `CRC32` over 15 bytes (`8 + 4 + 2 + 1`).
  a.MovRegImm32(X86Gpr::R14, 0xFFFF'FFFFU);
  a.Crc32Mem(8U, 8U, X86Gpr::R14, X86Gpr::RBX, kOffCrcBuf + 0);
  a.Crc32Mem(4U, 4U, X86Gpr::R14, X86Gpr::RBX, kOffCrcBuf + 8);
  a.Crc32Mem(4U, 2U, X86Gpr::R14, X86Gpr::RBX, kOffCrcBuf + 12);
  a.Crc32Mem(4U, 1U, X86Gpr::R14, X86Gpr::RBX, kOffCrcBuf + 14);
  a.Not(4U, X86Gpr::R14);
  a.Hlt();

  std::vector<uint8_t> code = a.Bytes();
  code[jc_off + 1U] = static_cast<uint8_t>(static_cast<int8_t>(found_off - (jc_off + 2U)));
  code[jmp_done_off + 1U] =
      static_cast<uint8_t>(static_cast<int8_t>(crc_off - (jmp_done_off + 2U)));
  WriteBytesPhys(bus, kCodePc, code);

  X86TestHarness h(bus, /*io=*/nullptr, use_jit);
  CpuBootParams boot{};
  boot.entry_pc = kCodePc;
  h.Boot(boot);
  h.RunUntilHlt();

  MmxSse42Result out{};
  out.halted = h.x86->IsWfiRequested();
  out.mm_paddd = ReadU64Phys(bus, kDataBase + kOffOutPaddd);
  out.mm_pmullw = ReadU64Phys(bus, kDataBase + kOffOutPmullw);
  out.fxsave_fsw = ReadU16Phys(bus, kDataBase + kOffOutFxsave + 2U);
  out.fxsave_ftw_abridged = ReadU8Phys(bus, kDataBase + kOffOutFxsave + 4U);
  out.alias_st0 = ReadF80Phys(bus, kDataBase + kOffOutFxsave + 32U);
  out.alias_st1 = ReadF80Phys(bus, kDataBase + kOffOutFxsave + 48U);
  out.alias_st2 = ReadF80Phys(bus, kDataBase + kOffOutFxsave + 64U);
  out.x87_sum_after_emms = ReadU64Phys(bus, kDataBase + kOffOutX87Sum);
  out.fsw_after_x87 = ReadU16Phys(bus, kDataBase + kOffOutFsw);
  out.cpu = h.ctx.cpu;
  return out;
}

TEST(X86BareMetalTest, MmxAliasingEmmsAndSse42StrAndCrc32Kernel) {
  constexpr uint64_t kExpectedPaddd = 0x0003'0024'0001'0012ULL;
  constexpr uint64_t kMmIn1 = 0x0000'0020'0000'0010ULL;
  constexpr std::array<int16_t, 4> kExpectedPmullwWords = {-21, -400, 1000, 60};
  uint64_t expected_pmullw = 0ULL;
  std::memcpy(&expected_pmullw, kExpectedPmullwWords.data(), sizeof(expected_pmullw));

  constexpr char kTestStr[] = "prism-rv x86_64 SSE4.2 PCMPISTRI strlen/strchr kernel!";
  const uint64_t expected_strlen = std::strlen(kTestStr);
  const uint64_t expected_strchr = static_cast<uint64_t>(std::strchr(kTestStr, '/') - kTestStr);
  constexpr std::array<uint8_t, 15> kCrcBytes = {
      '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F',
  };
  const uint64_t expected_crc = ~ReferenceCrc32c(0xFFFF'FFFFU, kCrcBytes);

  ASSERT_GT(expected_strlen, 32ULL);
  ASSERT_GT(expected_strchr, 32ULL);

  const MmxSse42Result ir = RunMmxAliasingAndSse42Kernel(/*use_jit=*/false);
  const MmxSse42Result jit = RunMmxAliasingAndSse42Kernel(/*use_jit=*/true);

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);

  // MMX arithmetic and physical `ST(0..2)` aliasing with `sign_exp == 0xFFFF`.
  EXPECT_EQ(ir.mm_paddd, kExpectedPaddd);
  EXPECT_EQ(ir.mm_pmullw, expected_pmullw);
  EXPECT_EQ((ir.fxsave_fsw >> prism::kX86FswTopShift) & 7U, 0U);
  EXPECT_EQ(ir.fxsave_ftw_abridged, 0xFFU);
  EXPECT_EQ(ir.alias_st0.mant, kExpectedPaddd);
  EXPECT_EQ(ir.alias_st0.sign_exp, 0xFFFFU);
  EXPECT_EQ(ir.alias_st1.mant, expected_pmullw);
  EXPECT_EQ(ir.alias_st1.sign_exp, 0xFFFFU);
  EXPECT_EQ(ir.alias_st2.mant, kMmIn1);
  EXPECT_EQ(ir.alias_st2.sign_exp, 0xFFFFU);

  // Clean switch back to 80-bit x87 after `EMMS` (zero `#IS` stack fault).
  EXPECT_EQ(ir.x87_sum_after_emms, 8ULL);
  EXPECT_EQ(ir.fsw_after_x87 & (prism::kX86FswIe | prism::kX86FswSf), 0U);

  // SSE4.2 `PCMPISTRI` string ops and Castagnoli `CRC32`.
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], expected_strlen);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], expected_strchr);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R14)], expected_crc);

  // Bit-exact `ir-interp` vs `jit` parity.
  EXPECT_EQ(jit.mm_paddd, ir.mm_paddd);
  EXPECT_EQ(jit.mm_pmullw, ir.mm_pmullw);
  EXPECT_EQ(jit.fxsave_fsw, ir.fxsave_fsw);
  EXPECT_EQ(jit.fxsave_ftw_abridged, ir.fxsave_ftw_abridged);
  EXPECT_EQ(jit.alias_st0, ir.alias_st0);
  EXPECT_EQ(jit.alias_st1, ir.alias_st1);
  EXPECT_EQ(jit.alias_st2, ir.alias_st2);
  EXPECT_EQ(jit.x87_sum_after_emms, ir.x87_sum_after_emms);
  EXPECT_EQ(jit.fsw_after_x87, ir.fsw_after_x87);
  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.cpu.gpr[r], ir.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
}

TEST(X86BareMetalTest, GuestDebugSingleStepPopfIretqSyscallSysretAndHlt) {
  constexpr Addr kGdtBase = 0x0000'1000ULL;
  constexpr Addr kIdtBase = 0x0000'2000ULL;
  constexpr Addr kTssBase = 0x0000'3000ULL;
  constexpr Addr kPml4 = 0x0000'4000ULL;
  constexpr Addr kPdpt = 0x0000'5000ULL;
  constexpr Addr kPd = 0x0000'6000ULL;
  constexpr Addr kPt = 0x0000'7000ULL;
  constexpr Addr kKernelStack = 0x0000'B000ULL;
  constexpr Addr kUserStack = 0x0000'C000ULL;
  constexpr Addr kCodePage = 0x0001'0000ULL;
  constexpr Addr kDbHandler = 0x0001'1000ULL;
  constexpr Addr kSyscallHandler = 0x0001'1800ULL;
  constexpr Addr kUserCode = 0x0001'2000ULL;
  constexpr Addr kLogCountAddr = 0x0001'3000ULL;
  constexpr Addr kLogEntriesAddr = 0x0001'3020ULL;  // 32B/entry: rip, rflags, dr6, extra
  constexpr Addr kSyscallFlagAddr = 0x0001'3F00ULL;
  constexpr Addr kSyscallR11Addr = 0x0001'3F08ULL;

  // Build reusable `#DB` handler logging `(saved_rip, saved_rflags, dr6, r10)`
  // and optionally clearing `TF` in the saved frame when `r15 != 0` (used to
  // break out after `HLT` with `TF=1`).
  X86Asm db_isr;
  db_isr.Push(X86Gpr::RAX).Push(X86Gpr::RBX).Push(X86Gpr::RDX);
  db_isr.MovRegImm64(X86Gpr::RBX, kLogCountAddr);
  db_isr.LoadMem(8U, X86Gpr::RDX, X86Gpr::RBX, 0);
  db_isr.AddImm(8U, X86Gpr::RDX, 1);
  db_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
  db_isr.SubImm(8U, X86Gpr::RDX, 1);
  db_isr.ShlImm(8U, X86Gpr::RDX, 5U);  // idx * 32
  db_isr.MovRegImm64(X86Gpr::RBX, kLogEntriesAddr);
  db_isr.Add(8U, X86Gpr::RBX, X86Gpr::RDX);
  // [RBX+0] = saved_rip ([RSP+24]), [RBX+8] = saved_rflags ([RSP+40]).
  db_isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 24);
  db_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
  db_isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 40);
  db_isr.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
  db_isr.MovFromDr(X86Gpr::RAX, 6U);
  db_isr.StoreMem(8U, X86Gpr::RBX, 16, X86Gpr::RAX);
  db_isr.StoreMem(8U, X86Gpr::RBX, 24, X86Gpr::R10);
  // Clear DR6 = 0 so each entry captures fresh status bits.
  db_isr.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
  db_isr.MovToDr(6U, X86Gpr::RAX);
  // If R15 != 0, clear TF in saved RFLAGS so `HLT` wakeup can finish cleanly.
  db_isr.CmpImm(8U, X86Gpr::R15, 0);
  const size_t skip_clear_jcc = db_isr.Size();
  db_isr.JccRel8(4U, 0);  // JE skip
  db_isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 40);
  db_isr.AndImm(8U, X86Gpr::RAX, ~static_cast<int32_t>(prism::kX86RflagsTf));
  db_isr.StoreMem(8U, X86Gpr::RSP, 40, X86Gpr::RAX);
  db_isr.Xor(8U, X86Gpr::R15, X86Gpr::R15);
  const size_t after_clear = db_isr.Size();
  db_isr.Pop(X86Gpr::RDX).Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();
  auto db_bytes = db_isr.Bytes();
  db_bytes[skip_clear_jcc + 1U] = static_cast<uint8_t>(after_clear - (skip_clear_jcc + 2U));

  // Build `SYSCALL` handler at `kSyscallHandler`: records `R11` and current
  // `RFLAGS` (via `PUSHF; POP`) to prove `SFMASK` cleared `TF` and no `#DB`
  // fired at `LSTAR`, then returns to Ring 3 via `SYSRETQ` (restoring `TF=1`).
  X86Asm sys_isr;
  sys_isr.MovRegImm64(X86Gpr::RDX, kSyscallR11Addr);
  sys_isr.StoreMem(8U, X86Gpr::RDX, 0, X86Gpr::R11);
  sys_isr.Pushf().Pop(X86Gpr::RAX);
  sys_isr.MovRegImm64(X86Gpr::RDX, kSyscallFlagAddr);
  sys_isr.StoreMem(8U, X86Gpr::RDX, 0, X86Gpr::RAX);
  sys_isr.MovRegImm32(X86Gpr::R10, 0x55U);
  sys_isr.Sysretq();

  // Build Ring 3 user code at `kUserCode`:
  //   1. `NOP` (fires `#DB` #4 after `IRETQ` with `TF=1`!)
  //   2. `SYSCALL` (with `SFMASK` clearing `TF`: must NOT fire `#DB` at `LSTAR`!)
  //   3. `ADD R10, 1` (fires `#DB` #5 after `SYSRETQ` restores `TF=1`!)
  //   4. `INT 0x80` -> returns control to kernel `after_user`!
  X86Asm u;
  const Addr u_nop_after = kUserCode + 1ULL;
  u.Nop();
  u.Syscall();
  u.AddImm(8U, X86Gpr::R10, 1);
  const Addr u_after_add = kUserCode + u.Size();
  u.Int(0x80U);

  // Build Ring 0 test program at `kCodePage`:
  //   Part 1: `POPF` (`TF: 0 -> 1`) followed by `MOV R10, 1` (fires `#DB` #0
  //           at `after_mov1`), then `POPF` (`TF: 1 -> 0`) (fires `#DB` #1 at
  //           `after_popf_clear` with pushed `TF=0`!).
  //   Part 2: Enter Ring 3 via `IRETQ` with `TF=1` (`#DB` must NOT fire after
  //           `IRETQ`, fires after `u_nop` -> `#DB` #2, `SYSCALL` suppressed,
  //           `SYSRETQ` restores `TF=1` -> `#DB` #3 after `ADD R10, 1`, `INT 0x80`
  //           enters `int80_handler`).
  //   Part 3 (`int80_handler`): Set `R15 = 1`, set `TF = 1` via `POPF`, execute
  //           `HLT`! `#DB` #4 must clear `hlt_requested` and wake immediately
  //           (clearing `TF` via `R15`), then execute final `HLT` cleanly!
  X86Asm k;
  k.MovRegImm64(X86Gpr::RSP, kKernelStack);
  k.Xor(8U, X86Gpr::R15, X86Gpr::R15);
  k.Xor(8U, X86Gpr::R10, X86Gpr::R10);
  // Part 1: `POPF` (0 -> 1).
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
  k.Popf();
  k.MovRegImm32(X86Gpr::R10, 1U);
  const Addr after_mov1 = kCodePage + k.Size();
  // `POPF` (1 -> 0): must fire `#DB` right after `POPF` with pushed `TF=0`.
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags));
  k.Popf();
  const Addr after_popf_clear = kCodePage + k.Size();

  // Part 2: Push Ring 3 `IRETQ` frame (`SS=0x23, RSP=kUserStack, RFLAGS=TF|2, CS=0x2B,
  // RIP=kUserCode`).
  k.PushImm(0x23);
  k.MovRegImm64(X86Gpr::RAX, kUserStack);
  k.Push(X86Gpr::RAX);
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
  k.PushImm(0x2B);
  k.MovRegImm64(X86Gpr::RAX, kUserCode);
  k.Push(X86Gpr::RAX);
  k.Iretq();

  const Addr kInt80Handler = kCodePage + 0x200ULL;
  X86Asm int80;
  // Part 3: `HLT` with `TF=1` must wake into `#DB` rather than sleeping.
  int80.MovRegImm32(X86Gpr::R15, 1U);
  int80.MovRegImm32(X86Gpr::R10, 0x99U);
  int80.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
  int80.Popf();
  int80.Hlt();
  const Addr after_tf_hlt = kInt80Handler + int80.Size();
  int80.MovRegImm32(X86Gpr::R8, 0xC0DEU);
  int80.Hlt();

  for (bool use_jit : {false, true}) {
    SCOPED_TRACE(use_jit ? "jit" : "ir-interp");
    AddressSpace bus(kDramBase, kDramSize);

    // 4-level identity page tables covering `[0, 2 MiB)` with `U=1, W=1, P=1`.
    constexpr uint64_t kUwp = 0x07ULL;
    WriteU64Phys(bus, kPml4, kPdpt | kUwp);
    WriteU64Phys(bus, kPdpt, kPd | kUwp);
    WriteU64Phys(bus, kPd, kPt | kUwp);
    for (size_t i = 0U; i < 64U; ++i) {
      WriteU64Phys(bus, kPt + i * 8U, (static_cast<uint64_t>(i) << 12) | kUwp);
    }

    // GDT: 0x08 KCODE64, 0x10 KDATA, 0x18 unused, 0x20 UDATA (DPL3), 0x28 UCODE64 (DPL3), 0x30
    // TSS64.
    WriteU64Phys(bus, kGdtBase + 0x00ULL, 0ULL);
    WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9AU, 0xA0U));
    WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x92U, 0xC0U));
    WriteU64Phys(bus, kGdtBase + 0x18ULL, 0ULL);
    WriteU64Phys(bus, kGdtBase + 0x20ULL, MakeSegDesc64(0xF2U, 0xC0U));
    WriteU64Phys(bus, kGdtBase + 0x28ULL, MakeSegDesc64(0xFAU, 0xA0U));
    WriteU64Phys(bus, kTssBase + 4U, kKernelStack);                       // TSS64.RSP0

    WriteIdtGate64(bus, kIdtBase, 1U, kDbHandler, 0x0008U, 0x8EU);        // `#DB`
    WriteIdtGate64(bus, kIdtBase, 0x80U, kInt80Handler, 0x0008U, 0xEEU);  // `INT 0x80` (DPL3)

    WriteBytesPhys(bus, kCodePage, k.Bytes());
    WriteBytesPhys(bus, kInt80Handler, int80.Bytes());
    WriteBytesPhys(bus, kDbHandler, db_bytes);
    WriteBytesPhys(bus, kSyscallHandler, sys_isr.Bytes());
    WriteBytesPhys(bus, kUserCode, u.Bytes());

    X86TestHarness h(bus, /*io=*/nullptr, use_jit);
    CpuBootParams boot{};
    boot.entry_pc = kCodePage;
    boot.arch_boot_args[1] = kPml4;
    boot.arch_boot_args[2] = kGdtBase;
    h.Boot(boot);
    h.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
    h.x86->SysRegs().SetTr(prism::X86SegDesc{
        0x30U, kTssBase, 0x67U, prism::x86_seg_flag::kP | prism::x86_seg_flag::kTypeTss64Busy});
    uint32_t chg = 0U;
    ASSERT_TRUE(h.x86->SysRegs().WriteMsr(
        prism::kX86MsrEfer, h.x86->SysRegs().Efer() | prism::kX86EferSce, h.ctx.cpu, chg));
    // STAR: SYSCALL CS=0x08/SS=0x10; SYSRET64 CS=0x18+16|3=0x2B, SS=0x18+8|3=0x23.
    ASSERT_TRUE(h.x86->SysRegs().WriteMsr(
        prism::kX86MsrStar, (uint64_t{0x0018U} << 48) | (uint64_t{0x0008U} << 32), h.ctx.cpu, chg));
    ASSERT_TRUE(h.x86->SysRegs().WriteMsr(prism::kX86MsrLstar, kSyscallHandler, h.ctx.cpu, chg));
    ASSERT_TRUE(
        h.x86->SysRegs().WriteMsr(prism::kX86MsrSfmask, prism::kX86RflagsTf, h.ctx.cpu, chg));

    h.RunUntilHlt(/*max_slices=*/64, /*slice_budget=*/1000U);

    EXPECT_TRUE(h.x86->IsWfiRequested());
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R8)], 0xC0DEULL);

    // Verify SYSCALL saved TF=1 in R11 and SFMASK cleared TF in kernel RFLAGS.
    EXPECT_NE(ReadU64Phys(bus, kSyscallR11Addr) & prism::kX86RflagsTf, 0ULL);
    EXPECT_EQ(ReadU64Phys(bus, kSyscallFlagAddr) & prism::kX86RflagsTf, 0ULL);

    // Expect exactly 5 `#DB` traps:
    //   [0] after `MOV R10, 1` (POPF 0->1 did not fire immediately)
    //   [1] after `PUSH; POPF`? Wait: `PUSHImm` executes with TF=1 (fires #DB!),
    //       then `POPF` (1->0) executes with TF=1 (fires #DB with pushed TF=0)!
    //   Let's check exact recorded entries:
    //   [0] after `MOV R10, 1` (RIP = after_mov1, TF=1, BS=1)
    //   [1] after `PUSHImm` before `POPF` (TF=1, BS=1)
    //   [2] after `POPF` (1->0) (RIP = after_popf_clear, pushed TF=0, BS=1)
    //   [3] after Ring 3 `NOP` (RIP = u_nop_after, TF=1, BS=1) — NO `#DB` at LSTAR!
    //   [4] after Ring 3 `ADD R10, 1` (RIP = u_after_add, R10=0x56, TF=1, BS=1)
    //   [5] after `HLT` with TF=1 (RIP = after_tf_hlt, R10=0x99, BS=1)
    const uint64_t count = ReadU64Phys(bus, kLogCountAddr);
    ASSERT_EQ(count, 6ULL);

    auto entry_rip = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 0U); };
    auto entry_rflags = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 8U); };
    auto entry_dr6 = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 16U); };
    auto entry_extra = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 24U); };

    // #0: POPF (0->1) fired after `MOV R10, 1`, not after POPF.
    EXPECT_EQ(entry_rip(0U), after_mov1);
    EXPECT_NE(entry_rflags(0U) & prism::kX86RflagsTf, 0ULL);
    EXPECT_EQ(entry_rflags(0U) & prism::kX86RflagsRf, 0ULL);
    EXPECT_EQ(entry_dr6(0U) & 0xE00FULL, prism::kX86Dr6Bs);
    EXPECT_EQ(entry_extra(0U), 1ULL);

    // #2: POPF (1->0) fired immediately after POPF with pushed TF == 0.
    EXPECT_EQ(entry_rip(2U), after_popf_clear);
    EXPECT_EQ(entry_rflags(2U) & prism::kX86RflagsTf, 0ULL);
    EXPECT_EQ(entry_dr6(2U) & 0xE00FULL, prism::kX86Dr6Bs);

    // #3: IRETQ (0->1) fired after Ring 3 `NOP` (not immediately after IRETQ).
    EXPECT_EQ(entry_rip(3U), u_nop_after);
    EXPECT_NE(entry_rflags(3U) & prism::kX86RflagsTf, 0ULL);
    EXPECT_EQ(entry_dr6(3U) & 0xE00FULL, prism::kX86Dr6Bs);

    // #4: SYSCALL suppressed `#DB` at LSTAR; SYSRETQ restored TF=1 -> fired after `ADD R10, 1`.
    EXPECT_EQ(entry_rip(4U), u_after_add);
    EXPECT_EQ(entry_extra(4U), 0x56ULL);
    EXPECT_EQ(entry_dr6(4U) & 0xE00FULL, prism::kX86Dr6Bs);

    // #5: HLT with TF=1 woke immediately into `#DB` at `after_tf_hlt`.
    EXPECT_EQ(entry_rip(5U), after_tf_hlt);
    EXPECT_EQ(entry_extra(5U), 0x99ULL);
    EXPECT_EQ(entry_dr6(5U) & 0xE00FULL, prism::kX86Dr6Bs);
  }
}

TEST(X86BareMetalTest, GuestDebugExecBreakpointRfDataWatchpointsAndPfPriority) {
  constexpr Addr kGdtBase = 0x0000'1000ULL;
  constexpr Addr kIdtBase = 0x0000'2000ULL;
  constexpr Addr kPml4 = 0x0000'4000ULL;
  constexpr Addr kPdpt = 0x0000'5000ULL;
  constexpr Addr kPd = 0x0000'6000ULL;
  constexpr Addr kPt = 0x0000'7000ULL;
  constexpr Addr kStackTop = 0x0000'B000ULL;
  constexpr Addr kCodePage = 0x0001'0000ULL;
  constexpr Addr kDbHandler = 0x0001'1000ULL;
  constexpr Addr kPfHandler = 0x0001'1800ULL;
  constexpr Addr kDataPage = 0x0001'2000ULL;
  constexpr Addr kWatchWrite4 = kDataPage + 0x100ULL;
  constexpr Addr kWatchRw8 = kDataPage + 0x200ULL;
  constexpr Addr kUnmappedVa = 0x0002'0000ULL;      // PTE not present -> `#PF`!
  constexpr Addr kLogCountAddr = 0x0001'3000ULL;
  constexpr Addr kLogEntriesAddr = 0x0001'3020ULL;  // 32B/entry: rip, rflags, dr6, extra
  constexpr Addr kPfCountAddr = 0x0001'3F00ULL;
  constexpr Addr kPfCr2Addr = 0x0001'3F08ULL;

  // `#DB` handler: records `(saved_rip, saved_rflags, dr6, [kWatchWrite4])`, clears DR6, IRETQ.
  X86Asm db_isr;
  db_isr.Push(X86Gpr::RAX).Push(X86Gpr::RBX).Push(X86Gpr::RDX);
  db_isr.MovRegImm64(X86Gpr::RBX, kLogCountAddr);
  db_isr.LoadMem(8U, X86Gpr::RDX, X86Gpr::RBX, 0);
  db_isr.AddImm(8U, X86Gpr::RDX, 1);
  db_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
  db_isr.SubImm(8U, X86Gpr::RDX, 1);
  db_isr.ShlImm(8U, X86Gpr::RDX, 5U);
  db_isr.MovRegImm64(X86Gpr::RBX, kLogEntriesAddr);
  db_isr.Add(8U, X86Gpr::RBX, X86Gpr::RDX);
  db_isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 24);
  db_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
  db_isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 40);
  db_isr.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
  db_isr.MovFromDr(X86Gpr::RAX, 6U);
  db_isr.StoreMem(8U, X86Gpr::RBX, 16, X86Gpr::RAX);
  db_isr.MovRegImm64(X86Gpr::RDX, kWatchWrite4);
  db_isr.LoadMem(4U, X86Gpr::RAX, X86Gpr::RDX, 0);
  db_isr.StoreMem(8U, X86Gpr::RBX, 24, X86Gpr::RAX);
  db_isr.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
  db_isr.MovToDr(6U, X86Gpr::RAX);
  db_isr.Pop(X86Gpr::RDX).Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();

  // `#PF` handler: increments `kPfCountAddr`, records `CR2` into `kPfCr2Addr + (idx*8)`,
  // and redirects `saved_rip` to `R14` (resume target) so test continues cleanly.
  X86Asm pf_isr;
  pf_isr.AddImm(8U, X86Gpr::RSP, 8);  // Pop error code.
  pf_isr.Push(X86Gpr::RAX).Push(X86Gpr::RBX).Push(X86Gpr::RDX);
  pf_isr.MovRegImm64(X86Gpr::RBX, kPfCountAddr);
  pf_isr.LoadMem(8U, X86Gpr::RDX, X86Gpr::RBX, 0);
  pf_isr.AddImm(8U, X86Gpr::RDX, 1);
  pf_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
  pf_isr.SubImm(8U, X86Gpr::RDX, 1);
  pf_isr.ShlImm(8U, X86Gpr::RDX, 3U);
  pf_isr.MovRegImm64(X86Gpr::RBX, kPfCr2Addr);
  pf_isr.Add(8U, X86Gpr::RBX, X86Gpr::RDX);
  pf_isr.MovFromCr(X86Gpr::RAX, 2U);
  pf_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
  pf_isr.StoreMem(8U, X86Gpr::RSP, 24, X86Gpr::R14);  // Overwrite saved RIP with resume target.
  pf_isr.Pop(X86Gpr::RDX).Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();

  // Main code at `kCodePage` (also runs data watchpoints from a second code page
  // `kDataTestCode` with NO exec BP on that page so multi-instruction JIT TBs
  // exercise deferred post-access replay!):
  constexpr Addr kDataTestCode = 0x0001'4000ULL;
  X86Asm k;
  k.MovRegImm64(X86Gpr::RSP, kStackTop);
  k.MovRegImm32(X86Gpr::RCX, 2U);
  k.Xor(8U, X86Gpr::R12, X86Gpr::R12);
  // Loop executed twice: `exec_bp_pc` hits DR0 on iteration 1 (`RF=1` resumes
  // without re-triggering, `DEC RCX` clears `RF=0`), then hits DR0 AGAIN on
  // iteration 2 proving `RF` was cleared!
  const Addr exec_bp_pc = kCodePage + k.Size();
  k.AddImm(8U, X86Gpr::R12, 1);
  k.SubImm(8U, X86Gpr::RCX, 1);
  const int8_t loop_rel = static_cast<int8_t>(static_cast<int64_t>(exec_bp_pc) -
                                              static_cast<int64_t>(kCodePage + k.Size() + 2U));
  k.JccRel8(5U, loop_rel);  // JNE exec_bp_pc
  // Jump to `kDataTestCode` (separate page with NO exec BP!) to test multi-insn
  // JIT TB data watchpoints + `#PF` priority.
  k.MovRegImm64(X86Gpr::RAX, kDataTestCode);
  k.JmpReg(X86Gpr::RAX);

  X86Asm d;
  // Disable DR0 exec BP and arm:
  //   DR1 = kWatchWrite4 (4B write-only: R/W=01, LEN=11 -> 0b1101 = 0xD)
  //   DR2 = kWatchRw8    (8B R/W:        R/W=11, LEN=10 -> 0b1011 = 0xB)
  //   DR3 = kUnmappedVa  (8B write-only: R/W=01, LEN=10 -> 0b1001 = 0x9)
  d.MovRegImm64(X86Gpr::RAX, kWatchWrite4);
  d.MovToDr(1U, X86Gpr::RAX);
  d.MovRegImm64(X86Gpr::RAX, kWatchRw8);
  d.MovToDr(2U, X86Gpr::RAX);
  d.MovRegImm64(X86Gpr::RAX, kUnmappedVa);
  d.MovToDr(3U, X86Gpr::RAX);
  const uint64_t data_dr7 = (uint64_t{1} << 2) | (uint64_t{1} << 4) | (uint64_t{1} << 6) |
                            (uint64_t{0xDULL} << 20) | (uint64_t{0xBULL} << 24) |
                            (uint64_t{0x9ULL} << 28);
  d.MovRegImm64(X86Gpr::RAX, data_dr7);
  d.MovToDr(7U, X86Gpr::RAX);

  // Multi-instruction TB:
  //   1. Read `[kWatchWrite4]` (write-only -> must NOT fire `#DB`!)
  //   2. Write `0xCAFEBABE` to `[kWatchWrite4]` -> post-access `#DB` at `after_w4`!
  //   3. Read `[kWatchRw8]` -> post-access `#DB` at `after_r8`!
  d.MovRegImm64(X86Gpr::RBX, kWatchWrite4);
  d.LoadMem(4U, X86Gpr::R8, X86Gpr::RBX, 0);
  d.MovRegImm32(X86Gpr::RAX, 0xCAFE'BABEU);
  d.StoreMem(4U, X86Gpr::RBX, 0, X86Gpr::RAX);
  const Addr after_w4 = kDataTestCode + d.Size();
  d.MovRegImm64(X86Gpr::RBX, kWatchRw8);
  d.LoadMem(8U, X86Gpr::R9, X86Gpr::RBX, 0);
  const Addr after_r8 = kDataTestCode + d.Size();

  // `#PF` priority over Guest DR3 data watchpoint: write to `kUnmappedVa`.
  const size_t patch_r14_pf1 = d.Size() + 2U;
  d.MovRegImm64(X86Gpr::R14, 0ULL);
  d.MovRegImm64(X86Gpr::RBX, kUnmappedVa);
  d.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);  // Must raise `#PF`, NOT `#DB`!
  const Addr resume_after_data_pf = kDataTestCode + d.Size();

  // `#PF` priority over Guest DR0 exec breakpoint: arm DR0 = `kUnmappedVa` (exec)
  // and jump to `kUnmappedVa` -> must raise `#PF`, NOT `#DB`!
  d.MovRegImm64(X86Gpr::RAX, kUnmappedVa);
  d.MovToDr(0U, X86Gpr::RAX);
  d.MovRegImm64(X86Gpr::RAX, 0x1ULL);  // L0=1, R/W=00 (exec)
  d.MovToDr(7U, X86Gpr::RAX);
  const size_t patch_r14_pf2 = d.Size() + 2U;
  d.MovRegImm64(X86Gpr::R14, 0ULL);
  d.MovRegImm64(X86Gpr::RAX, kUnmappedVa);
  d.JmpReg(X86Gpr::RAX);  // Must raise `#PF`, NOT `#DB`!
  const Addr resume_after_exec_pf = kDataTestCode + d.Size();
  d.Hlt();

  auto d_bytes = d.Bytes();
  std::memcpy(d_bytes.data() + patch_r14_pf1, &resume_after_data_pf, 8U);
  std::memcpy(d_bytes.data() + patch_r14_pf2, &resume_after_exec_pf, 8U);

  for (bool use_jit : {false, true}) {
    SCOPED_TRACE(use_jit ? "jit" : "ir-interp");
    AddressSpace bus(kDramBase, kDramSize);

    // Map pages `0..0x1F` (`0x00000..0x1FFFF`), leaving `kUnmappedVa` (`0x20000`) unmapped.
    constexpr uint64_t kPteRw = 0x03ULL;
    WriteU64Phys(bus, kPml4, kPdpt | kPteRw);
    WriteU64Phys(bus, kPdpt, kPd | kPteRw);
    WriteU64Phys(bus, kPd, kPt | kPteRw);
    for (size_t i = 0U; i < 32U; ++i) {
      WriteU64Phys(bus, kPt + i * 8U, (static_cast<uint64_t>(i) << 12) | kPteRw);
    }

    WriteU64Phys(bus, kGdtBase + 0x00ULL, 0ULL);
    WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9AU, 0xA0U));
    WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x92U, 0xC0U));
    WriteIdtGate64(bus, kIdtBase, 1U, kDbHandler, 0x0008U, 0x8EU);
    WriteIdtGate64(bus, kIdtBase, 14U, kPfHandler, 0x0008U, 0x8EU);

    WriteBytesPhys(bus, kCodePage, k.Bytes());
    WriteBytesPhys(bus, kDataTestCode, d_bytes);
    WriteBytesPhys(bus, kDbHandler, db_isr.Bytes());
    WriteBytesPhys(bus, kPfHandler, pf_isr.Bytes());
    WriteU64Phys(bus, kWatchWrite4, 0x1122'3344ULL);
    WriteU64Phys(bus, kWatchRw8, 0x0123'4567'89AB'CDEFULL);

    X86TestHarness h(bus, /*io=*/nullptr, use_jit);
    CpuBootParams boot{};
    boot.entry_pc = kCodePage;
    boot.arch_boot_args[1] = kPml4;
    boot.arch_boot_args[2] = kGdtBase;
    h.Boot(boot);
    h.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
    // Arm DR0 = exec_bp_pc (L0=1, R/W=00).
    ASSERT_TRUE(h.x86->SysRegs().WriteDr(0U, exec_bp_pc));
    ASSERT_TRUE(h.x86->SysRegs().WriteDr(7U, 0x1ULL));

    h.RunUntilHlt(/*max_slices=*/64, /*slice_budget=*/1000U);

    EXPECT_TRUE(h.x86->IsWfiRequested());
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 2ULL);
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R8)], 0x1122'3344ULL);
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x0123'4567'89AB'CDEFULL);

    // Exactly 4 `#DB` events: 2 exec BPs + 1 data write WP + 1 data read WP.
    ASSERT_EQ(ReadU64Phys(bus, kLogCountAddr), 4ULL);
    auto entry_rip = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 0U); };
    auto entry_rflags = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 8U); };
    auto entry_dr6 = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 16U); };
    auto entry_val = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 24U); };

    // #0 & #1: Fault-class DR0 exec BP fired TWICE (proving RF=1 pushed on frame,
    // IRETQ resumed without re-triggering, and subsequent insn cleared RF=0).
    for (size_t i = 0U; i < 2U; ++i) {
      EXPECT_EQ(entry_rip(i), exec_bp_pc);
      EXPECT_NE(entry_rflags(i) & prism::kX86RflagsRf, 0ULL);
      EXPECT_EQ(entry_dr6(i) & 0xE00FULL, prism::kX86Dr6B0);
    }

    // #2: Post-access DR1 write-only 4B watchpoint: RIP = after_w4, RF=0, store committed!
    EXPECT_EQ(entry_rip(2U), after_w4);
    EXPECT_EQ(entry_rflags(2U) & prism::kX86RflagsRf, 0ULL);
    EXPECT_EQ(entry_dr6(2U) & 0xE00FULL, prism::kX86Dr6B1);
    EXPECT_EQ(entry_val(2U), 0xCAFE'BABEULL);

    // #3: Post-access DR2 R/W 8B watchpoint: RIP = after_r8, RF=0, DR6.B2=1.
    EXPECT_EQ(entry_rip(3U), after_r8);
    EXPECT_EQ(entry_rflags(3U) & prism::kX86RflagsRf, 0ULL);
    EXPECT_EQ(entry_dr6(3U) & 0xE00FULL, prism::kX86Dr6B2);

    // Both unmapped accesses (data WP & exec BP) raised `#PF` with CR2 = kUnmappedVa!
    ASSERT_EQ(ReadU64Phys(bus, kPfCountAddr), 2ULL);
    EXPECT_EQ(ReadU64Phys(bus, kPfCr2Addr + 0U), kUnmappedVa);
    EXPECT_EQ(ReadU64Phys(bus, kPfCr2Addr + 8U), kUnmappedVa);
  }

  // Verify 1-byte (`LEN=00`) and 2-byte (`LEN=01`) data watchpoints in both engines.
  {
    constexpr Addr kSmallCode = 0x0001'5000ULL;
    constexpr Addr kWatch1B = kDataPage + 0x301ULL;
    constexpr Addr kWatch2B = kDataPage + 0x312ULL;
    X86Asm s;
    s.MovRegImm64(X86Gpr::RSP, kStackTop);
    s.MovRegImm64(X86Gpr::RAX, kWatch1B);
    s.MovToDr(0U, X86Gpr::RAX);
    s.MovRegImm64(X86Gpr::RAX, kWatch2B);
    s.MovToDr(1U, X86Gpr::RAX);
    // DR0: L0=1, 1B write-only (R/W=01, LEN=00 -> 0x1);
    // DR1: L1=1, 2B R/W        (R/W=11, LEN=01 -> 0x7).
    s.MovRegImm64(X86Gpr::RAX, (uint64_t{1} << 0) | (uint64_t{1} << 2) | (uint64_t{1} << 16) |
                                   (uint64_t{7} << 20));
    s.MovToDr(7U, X86Gpr::RAX);
    s.MovRegImm64(X86Gpr::RBX, kWatch1B);
    s.MovRegImm32(X86Gpr::RAX, 0x5AU);
    s.StoreMem(1U, X86Gpr::RBX, 0, X86Gpr::RAX);
    const Addr after_1b = kSmallCode + s.Size();
    s.MovRegImm64(X86Gpr::RBX, kWatch2B);
    s.LoadMem(2U, X86Gpr::R10, X86Gpr::RBX, 0);
    const Addr after_2b = kSmallCode + s.Size();
    s.Hlt();

    for (bool use_jit : {false, true}) {
      SCOPED_TRACE(use_jit ? "jit-1b2b" : "ir-interp-1b2b");
      AddressSpace bus(kDramBase, kDramSize);
      WriteU64Phys(bus, kGdtBase + 0x00ULL, 0ULL);
      WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9AU, 0xA0U));
      WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x92U, 0xC0U));
      WriteIdtGate64(bus, kIdtBase, 1U, kDbHandler, 0x0008U, 0x8EU);
      WriteBytesPhys(bus, kSmallCode, s.Bytes());
      WriteBytesPhys(bus, kDbHandler, db_isr.Bytes());
      WriteU64Phys(bus, kWatch2B, 0xABCDULL);

      X86TestHarness h(bus, /*io=*/nullptr, use_jit);
      CpuBootParams boot{};
      boot.entry_pc = kSmallCode;
      boot.arch_boot_args[2] = kGdtBase;
      h.Boot(boot);
      h.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
      h.RunUntilHlt(/*max_slices=*/32, /*slice_budget=*/1000U);

      EXPECT_TRUE(h.x86->IsWfiRequested());
      ASSERT_EQ(ReadU64Phys(bus, kLogCountAddr), 2ULL);
      EXPECT_EQ(ReadU64Phys(bus, kLogEntriesAddr + 0U), after_1b);
      EXPECT_EQ(ReadU64Phys(bus, kLogEntriesAddr + 16U) & 0xE00FULL, prism::kX86Dr6B0);
      EXPECT_EQ(ReadU8Phys(bus, kWatch1B), 0x5AU);
      EXPECT_EQ(ReadU64Phys(bus, kLogEntriesAddr + 32U + 0U), after_2b);
      EXPECT_EQ(ReadU64Phys(bus, kLogEntriesAddr + 32U + 16U) & 0xE00FULL, prism::kX86Dr6B1);
      EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R10)] & 0xFFFFULL, 0xABCDULL);
    }
  }
}

TEST(X86BareMetalTest, GuestDebugMovSsShadowRepIterationAndIoWatchpoint) {
  constexpr Addr kGdtBase = 0x0000'1000ULL;
  constexpr Addr kIdtBase = 0x0000'2000ULL;
  constexpr Addr kStackTop = 0x0000'B000ULL;
  constexpr Addr kCodePage = 0x0001'0000ULL;
  constexpr Addr kDbHandler = 0x0001'1000ULL;
  constexpr Addr kStosBuf = 0x0001'2000ULL;
  constexpr Addr kMovsSrc = 0x0001'2100ULL;
  constexpr Addr kMovsDst = 0x0001'2200ULL;
  constexpr Addr kLogCountAddr = 0x0001'3000ULL;
  constexpr Addr kLogEntriesAddr = 0x0001'3020ULL;  // 32B/entry: rip, dr6, rcx, rdi

  // `#DB` handler: logs `(saved_rip, dr6, rcx, rdi)` and clears DR6.
  X86Asm db_isr;
  db_isr.Push(X86Gpr::RAX).Push(X86Gpr::RBX).Push(X86Gpr::RDX);
  db_isr.MovRegImm64(X86Gpr::RBX, kLogCountAddr);
  db_isr.LoadMem(8U, X86Gpr::RDX, X86Gpr::RBX, 0);
  db_isr.AddImm(8U, X86Gpr::RDX, 1);
  db_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
  db_isr.SubImm(8U, X86Gpr::RDX, 1);
  db_isr.ShlImm(8U, X86Gpr::RDX, 5U);
  db_isr.MovRegImm64(X86Gpr::RBX, kLogEntriesAddr);
  db_isr.Add(8U, X86Gpr::RBX, X86Gpr::RDX);
  db_isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 24);
  db_isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
  db_isr.MovFromDr(X86Gpr::RAX, 6U);
  db_isr.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
  db_isr.StoreMem(8U, X86Gpr::RBX, 16, X86Gpr::RCX);
  db_isr.StoreMem(8U, X86Gpr::RBX, 24, X86Gpr::RDI);
  db_isr.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
  db_isr.MovToDr(6U, X86Gpr::RAX);
  db_isr.Pop(X86Gpr::RDX).Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();

  // Part A: `MOV SS` 1-instruction debug shadow (with BOTH `TF=1` and `DR0` exec
  // BP on the immediately following instruction):
  //   - `MOV SS, ax` must NOT fire `#DB` at its retirement boundary.
  //   - Next insn `MOV R9, 0x7777` must NOT fire `DR0` exec BP.
  //   - `#DB` fires with `DR6.BS` (not `B0`) right after `MOV R9, 0x7777`!
  // Part B: `REP STOSB` (`RCX = 4`) with `TF = 1`: fires `#DB` after EACH single
  //   iteration (3x at `rep_stos_pc` with RCX=3,2,1; 1x at `after_stos` with RCX=0).
  // Part C: Mid-`REP MOVSB` `DR0` data write watchpoint on `kMovsDst + 2` (`TF = 0`,
  //   multi-instruction TB!): fires once at `rep_movs_pc` with RCX=2, RDI=kMovsDst+3,
  //   then finishes remaining 2 bytes cleanly on `IRETQ`.
  // Part D: `CR4.DE = 1` I/O port watchpoint (`DR0 = 0x3F8`, `R/W = 10`, `LEN = 00`)
  //   inside a multi-instruction TB: `OUT DX, AL` writes `'X'` EXACTLY ONCE and
  //   fires post-access `#DB` at `after_io` with `DR6.B0 = 1`.
  X86Asm k;
  k.MovRegImm64(X86Gpr::RSP, kStackTop);
  k.MovRegImm32(X86Gpr::RAX, 0x10U);  // Flat writable data selector.
  // Arm DR0 on `shadowed_insn_pc` (patched below).
  const size_t patch_dr0_shadow = k.Size() + 2U;
  k.MovRegImm64(X86Gpr::RBX, 0ULL);
  k.MovToDr(0U, X86Gpr::RBX);
  k.MovRegImm32(X86Gpr::RBX, 0x1U);  // L0=1, R/W=00 (exec)
  k.MovToDr(7U, X86Gpr::RBX);
  // Enable TF=1 via POPF; next insn is `MOV SS, ax`.
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
  k.Popf();
  k.MovToSreg(prism::X86Seg::SS, X86Gpr::RAX);
  const Addr shadowed_insn_pc = kCodePage + k.Size();
  k.MovRegImm32(X86Gpr::R9, 0x7777U);
  const Addr after_shadowed = kCodePage + k.Size();
  // Clear DR7 so no exec BP interferes, and clear TF to set up REP STOSB.
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags));  // fires `#DB` #1 (TF=1)
  k.Popf();                                                   // fires `#DB` #2 (TF=1->0)
  k.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
  k.MovToDr(7U, X86Gpr::RAX);

  // Part B: `REP STOSB` with `RCX = 4`, `AL = 0xAA`, `TF = 1`.
  k.MovRegImm64(X86Gpr::RDI, kStosBuf);
  k.MovRegImm32(X86Gpr::RCX, 4U);
  k.MovRegImm32(X86Gpr::RAX, 0xAAU);
  k.Cld();
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
  k.Popf();
  const Addr rep_stos_pc = kCodePage + k.Size();
  k.Rep().Stos(1U);  // Fires `#DB` 4 times: #3, #4, #5 at rep_stos_pc; #6 at after_stos.
  const Addr after_stos = kCodePage + k.Size();
  k.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags));  // fires `#DB` #7
  k.Popf();                                                   // fires `#DB` #8

  // Part C: Mid-`REP MOVSB` DR0 1B write-only watchpoint on `kMovsDst + 2` with `TF = 0`.
  k.MovRegImm64(X86Gpr::RAX, kMovsDst + 2ULL);
  k.MovToDr(0U, X86Gpr::RAX);
  k.MovRegImm64(X86Gpr::RAX, (uint64_t{1} << 0) | (uint64_t{1} << 16));  // L0=1, R/W=01, LEN=00
  k.MovToDr(7U, X86Gpr::RAX);
  k.MovRegImm64(X86Gpr::RSI, kMovsSrc);
  k.MovRegImm64(X86Gpr::RDI, kMovsDst);
  k.MovRegImm32(X86Gpr::RCX, 5U);
  const Addr rep_movs_pc = kCodePage + k.Size();
  k.Rep().Movs(1U);  // Fires `#DB` #9 at rep_movs_pc with RCX=2, RDI=kMovsDst+3!

  // Part D: `CR4.DE = 1` I/O watchpoint on `0x3F8` (`R/W = 10`, `LEN = 00`) in multi-insn TB.
  k.MovFromCr(X86Gpr::RAX, 4U);
  k.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(prism::kX86Cr4De));
  k.MovToCr(4U, X86Gpr::RAX);
  k.MovRegImm64(X86Gpr::RAX, 0x03F8ULL);
  k.MovToDr(0U, X86Gpr::RAX);
  k.MovRegImm64(X86Gpr::RAX, (uint64_t{1} << 0) | (uint64_t{2} << 16));  // L0=1, R/W=10, LEN=00
  k.MovToDr(7U, X86Gpr::RAX);
  k.MovRegImm32(X86Gpr::RDX, 0x03F8U);
  k.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>('X'));
  k.OutDx(1U);  // Fires `#DB` #10 post-access at `after_io`, writing 'X' ONCE!
  const Addr after_io = kCodePage + k.Size();
  k.Hlt();

  auto k_bytes = k.Bytes();
  std::memcpy(k_bytes.data() + patch_dr0_shadow, &shadowed_insn_pc, 8U);

  for (bool use_jit : {false, true}) {
    SCOPED_TRACE(use_jit ? "jit" : "ir-interp");
    AddressSpace bus(kDramBase, kDramSize);
    IoPortSpace io_ports;
    StubSerialPort serial;
    ASSERT_TRUE(io_ports.RegisterPortRange(0x3F8U, 8U, &serial).IsOk());

    WriteU64Phys(bus, kGdtBase + 0x00ULL, 0ULL);
    WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9AU, 0xA0U));
    WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x92U, 0xC0U));
    WriteIdtGate64(bus, kIdtBase, 1U, kDbHandler, 0x0008U, 0x8EU);

    WriteBytesPhys(bus, kCodePage, k_bytes);
    WriteBytesPhys(bus, kDbHandler, db_isr.Bytes());
    const std::array<uint8_t, 5> src_data = {'H', 'E', 'L', 'L', 'O'};
    WriteBytesPhys(bus, kMovsSrc, src_data.data(), src_data.size());

    X86TestHarness h(bus, &io_ports, use_jit);
    CpuBootParams boot{};
    boot.entry_pc = kCodePage;
    boot.arch_boot_args[2] = kGdtBase;
    h.Boot(boot);
    h.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});

    h.RunUntilHlt(/*max_slices=*/64, /*slice_budget=*/1000U);

    EXPECT_TRUE(h.x86->IsWfiRequested());
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x7777ULL);

    ASSERT_EQ(ReadU64Phys(bus, kLogCountAddr), 11ULL);
    auto entry_rip = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 0U); };
    auto entry_dr6 = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 8U); };
    auto entry_rcx = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 16U); };
    auto entry_rdi = [&](size_t i) { return ReadU64Phys(bus, kLogEntriesAddr + i * 32U + 24U); };

    // Part A (#0): MOV SS suppressed `#DB` at its own boundary AND suppressed DR0
    // exec BP on `MOV R9, 0x7777`; fired BS right after `MOV R9, 0x7777`.
    EXPECT_EQ(entry_rip(0U), after_shadowed);
    EXPECT_EQ(entry_dr6(0U) & 0xE00FULL, prism::kX86Dr6Bs);

    // Part B (#3..#6): REP STOSB with TF=1 fired after each of the 4 iterations.
    EXPECT_EQ(entry_rip(3U), rep_stos_pc);
    EXPECT_EQ(entry_rcx(3U), 3ULL);
    EXPECT_EQ(entry_rdi(3U), kStosBuf + 1ULL);
    EXPECT_EQ(entry_dr6(3U) & 0xE00FULL, prism::kX86Dr6Bs);

    EXPECT_EQ(entry_rip(4U), rep_stos_pc);
    EXPECT_EQ(entry_rcx(4U), 2ULL);
    EXPECT_EQ(entry_rdi(4U), kStosBuf + 2ULL);

    EXPECT_EQ(entry_rip(5U), rep_stos_pc);
    EXPECT_EQ(entry_rcx(5U), 1ULL);
    EXPECT_EQ(entry_rdi(5U), kStosBuf + 3ULL);

    EXPECT_EQ(entry_rip(6U), after_stos);
    EXPECT_EQ(entry_rcx(6U), 0ULL);
    EXPECT_EQ(entry_rdi(6U), kStosBuf + 4ULL);
    for (size_t i = 0U; i < 4U; ++i) {
      EXPECT_EQ(ReadU8Phys(bus, kStosBuf + i), 0xAAU);
    }

    // Part C (#9): Mid-REP MOVSB DR0 write watchpoint at byte 2 (`kMovsDst + 2`).
    EXPECT_EQ(entry_rip(9U), rep_movs_pc);
    EXPECT_EQ(entry_rcx(9U), 2ULL);
    EXPECT_EQ(entry_rdi(9U), kMovsDst + 3ULL);
    EXPECT_EQ(entry_dr6(9U) & 0xE00FULL, prism::kX86Dr6B0);
    std::array<uint8_t, 5> dst_data{};
    ReadBytesPhys(bus, kMovsDst, dst_data.data(), dst_data.size());
    EXPECT_EQ(dst_data, src_data);

    // Part D (#10): CR4.DE=1 I/O port watchpoint fired post-access with ZERO double I/O.
    EXPECT_EQ(entry_rip(10U), after_io);
    EXPECT_EQ(entry_dr6(10U) & 0xE00FULL, prism::kX86Dr6B0);
    EXPECT_EQ(serial.Output(), "X");
  }

  // Part E: `POP SS` (`0x17`) 1-instruction debug shadow in 32-bit compatibility
  // mode (`EFER.LMA == 1, CS.L == 0, CS.D == 1`) with BOTH `TF = 1` and `DR0`
  // exec BP on the immediately following `MOV EAX, 0x33333333`.
  {
    constexpr Addr kCompatCode = 0x0001'6000ULL;
    constexpr Addr kCompatStack = 0x0000'A000ULL;
    // `pop ss` (0x17); `mov eax, 0x33333333` (B8 33 33 33 33); `hlt` (F4)
    const std::vector<uint8_t> compat_code = {0x17U, 0xB8U, 0x33U, 0x33U, 0x33U, 0x33U, 0xF4U};
    const Addr compat_shadowed_pc = kCompatCode + 1ULL;
    const Addr compat_after_shadowed = kCompatCode + 6ULL;

    // 64-bit `#DB` handler: log `(saved_rip, dr6, eax)` and clear TF in saved RFLAGS
    // so `HLT` halts cleanly after returning.
    X86Asm compat_db;
    compat_db.Push(X86Gpr::RAX).Push(X86Gpr::RBX);
    compat_db.MovRegImm64(X86Gpr::RBX, kLogCountAddr);
    compat_db.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);
    compat_db.AddImm(8U, X86Gpr::RAX, 1);
    compat_db.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
    compat_db.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 16);  // saved RIP
    compat_db.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
    compat_db.MovFromDr(X86Gpr::RAX, 6U);
    compat_db.StoreMem(8U, X86Gpr::RBX, 16, X86Gpr::RAX);
    compat_db.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 32);  // saved RFLAGS
    compat_db.AndImm(8U, X86Gpr::RAX, ~static_cast<int32_t>(prism::kX86RflagsTf));
    compat_db.StoreMem(8U, X86Gpr::RSP, 32, X86Gpr::RAX);
    compat_db.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
    compat_db.MovToDr(6U, X86Gpr::RAX);
    compat_db.Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();

    for (bool use_jit : {false, true}) {
      SCOPED_TRACE(use_jit ? "jit-pop-ss" : "ir-interp-pop-ss");
      AddressSpace bus(kDramBase, kDramSize);
      WriteU64Phys(bus, kGdtBase + 0x00ULL, 0ULL);
      WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9AU, 0xA0U));  // 64-bit KCODE
      WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x92U, 0xC0U));  // flat 32-bit DATA
      WriteU64Phys(bus, kGdtBase + 0x18ULL, MakeSegDesc64(0x9AU, 0xC0U));  // 32-bit compat CODE
      WriteIdtGate64(bus, kIdtBase, 1U, kDbHandler, 0x0008U, 0x8EU);
      WriteBytesPhys(bus, kCompatCode, compat_code);
      WriteBytesPhys(bus, kDbHandler, compat_db.Bytes());
      // Push `0x10` onto the 32-bit stack for `POP SS`.
      WriteU64Phys(bus, kCompatStack, 0x10ULL);

      X86TestHarness h(bus, /*io=*/nullptr, use_jit);
      CpuBootParams boot{};
      boot.entry_pc = kCompatCode;
      boot.arch_boot_args[2] = kGdtBase;
      h.Boot(boot);
      h.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
      h.x86->SysRegs().SetSeg(
          prism::X86Seg::CS,
          prism::X86SegDesc{0x18U, 0ULL, 0xFFFF'FFFFU,
                            prism::x86_seg_flag::kP | prism::x86_seg_flag::kS |
                                prism::x86_seg_flag::kG | prism::x86_seg_flag::kDb |
                                prism::x86_seg_flag::kTypeCodeReadExec});
      h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kCompatStack;
      prism::X86Rflags(h.ctx.cpu) = prism::kX86DefaultRflags | prism::kX86RflagsTf;
      ASSERT_TRUE(h.x86->SysRegs().WriteDr(0U, compat_shadowed_pc));
      ASSERT_TRUE(h.x86->SysRegs().WriteDr(7U, 0x1ULL));  // L0=1, exec BP on shadowed insn.

      h.RunUntilHlt(/*max_slices=*/32, /*slice_budget=*/1000U);

      EXPECT_TRUE(h.x86->IsWfiRequested());
      EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RAX)], 0x3333'3333ULL);
      EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], kCompatStack + 4ULL);
      // Exactly 1 `#DB` fired: AFTER `MOV EAX, 0x33333333` with `DR6.BS` (NOT `B0`,
      // and NOT on the `POP SS` boundary!).
      EXPECT_EQ(ReadU64Phys(bus, kLogCountAddr), 1ULL);
      EXPECT_EQ(ReadU64Phys(bus, kLogCountAddr + 8U), compat_after_shadowed);
      EXPECT_EQ(ReadU64Phys(bus, kLogCountAddr + 16U) & 0xE00FULL, prism::kX86Dr6Bs);
    }
  }
}

}  // namespace
