// =============================================================================
// tests/unit/test_x86_trans_fp_simd.cpp — x86_64 FP/SIMD/MMX/x87 Translator Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "x86_frontend_test_helpers.hpp"

namespace {

using namespace prism::test;

uint32_t CountCallHelpers(const prism::IrBlock& blk) {
  uint32_t count = 0U;
  for (const auto& inst : blk.insts) {
    if (inst.op == prism::IrOp::CALL_HELPER) {
      ++count;
    }
  }
  return count;
}

double BitsToF64(uint64_t bits) {
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}

uint64_t F64ToBits(double d) {
  uint64_t bits = 0ULL;
  std::memcpy(&bits, &d, sizeof(bits));
  return bits;
}

float BitsToF32(uint32_t bits) {
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint32_t F32ToBits(float f) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  return bits;
}

void EnableSseAndX87(X86FrontendHarness& h) {
  ASSERT_TRUE(h.sysregs
                  .WriteCr0((h.sysregs.Cr0() | prism::kX86Cr0Ne | prism::kX86Cr0Mp) &
                            ~(prism::kX86Cr0Em | prism::kX86Cr0Ts))
                  .ok);
  ASSERT_TRUE(
      h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Osfxsr | prism::kX86Cr4Osxmmexcpt).ok);
}

TEST(X86TranslatorFpSimdTest, InlineXmmFastPathsBitwiseMovntiAndPrefetch) {
  // 1. Zero-helper reg-reg 128-bit moves, bitwise ops (incl. PANDN order), and MOVDDUP.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.cpu.vreg_lo[1] = 0x1122'3344'5566'7788ULL;
    h.cpu.vreg_hi[1] = 0x99AA'BBCC'DDEE'FF00ULL;
    h.cpu.vreg_lo[2] = 0x0F0F'0F0F'0F0F'0F0FULL;
    h.cpu.vreg_hi[2] = 0xF0F0'F0F0'F0F0'F0F0ULL;
    h.cpu.vreg_lo[3] = 0x00FF'00FF'00FF'00FFULL;
    h.cpu.vreg_hi[3] = 0x00FF'00FF'00FF'00FFULL;

    X86Asm a;
    a.Movaps(4U, 1U)
        .Movdqa(5U, 4U)
        .Simd0F(0x66U, 0x28U, 6U, 5U)  // MOVAPD xmm6, xmm5
        .Simd0F(0U, 0x10U, 7U, 6U)     // MOVUPS xmm7, xmm6
        .Simd0F(0x66U, 0x10U, 8U, 7U)  // MOVUPD xmm8, xmm7
        .Simd0F(0xF3U, 0x6FU, 9U, 8U)  // MOVDQU xmm9, xmm8
        .Movdqa(10U, 2U)
        .Pandn(10U, 3U)                // (~xmm2) & xmm3 = 0x00F0.. / 0x000F..
        .Pxor(9U, 9U)
        .Por(9U, 2U)
        .Pand(9U, 3U)
        .Simd0F(0xF2U, 0x12U, 11U, 1U);  // MOVDDUP xmm11, xmm1
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 12U);
    EXPECT_TRUE(blk.uses_fp);
    EXPECT_EQ(CountCallHelpers(blk), 0U);
    EXPECT_EQ(h.cpu.vreg_lo[4], 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.cpu.vreg_hi[4], 0x99AA'BBCC'DDEE'FF00ULL);
    EXPECT_EQ(h.cpu.vreg_lo[8], 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.cpu.vreg_hi[8], 0x99AA'BBCC'DDEE'FF00ULL);
    EXPECT_EQ(h.cpu.vreg_lo[10], 0x00F0'00F0'00F0'00F0ULL);
    EXPECT_EQ(h.cpu.vreg_hi[10], 0x000F'000F'000F'000FULL);
    EXPECT_EQ(h.cpu.vreg_lo[9], 0x000F'000F'000F'000FULL);
    EXPECT_EQ(h.cpu.vreg_hi[9], 0x00F0'00F0'00F0'00F0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[11], 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.cpu.vreg_hi[11], 0x1122'3344'5566'7788ULL);
  }

  // 2. Inline MOVSS/MOVSD reg-reg (preserve upper lanes) vs mem loads (zero upper lanes),
  //    plus MOVD/MOVQ GPR <-> XMM and XMM <-> XMM (`F3 0F 7E` and `66 0F D6`).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.WriteU64(kX86DataBase, 0xAAAA'BBBB'1234'5678ULL);
    h.WriteU64(kX86DataBase + 8ULL, 0x0102'0304'0506'0708ULL);
    h.cpu.vreg_lo[0] = 0xDEAD'BEEF'0000'0000ULL;
    h.cpu.vreg_hi[0] = 0xCAFE'BABE'1111'2222ULL;
    h.cpu.vreg_lo[1] = 0x1111'2222'3333'4444ULL;
    h.cpu.vreg_hi[1] = 0x5555'6666'7777'8888ULL;
    h.cpu.vreg_lo[2] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.cpu.vreg_hi[2] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.cpu.vreg_lo[3] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.cpu.vreg_hi[3] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.SetGpr(X86Gpr::RSI, kX86DataBase);
    h.SetGpr(X86Gpr::RAX, 0xAABB'CCDD'1122'3344ULL);

    X86Asm a;
    a.Movss(0U, 1U)                                    // xmm0[31:0] = 0x33334444, upper preserved.
        .Movsd(1U, 0U)                                 // xmm1[63:0] = xmm0[63:0], hi preserved.
        .Simd0FMem(0xF3U, 0x10U, 2U, X86Gpr::RSI, 0)   // MOVSS xmm2, [rsi] -> zeroes [127:32].
        .Simd0FMem(0xF2U, 0x10U, 3U, X86Gpr::RSI, 8)   // MOVSD xmm3, [rsi+8] -> zeroes [127:64].
        .Simd0FMem(0xF3U, 0x11U, 2U, X86Gpr::RSI, 16)  // MOVSS [rsi+16], xmm2.
        .Simd0FMem(0xF2U, 0x11U, 3U, X86Gpr::RSI, 24)  // MOVSD [rsi+24], xmm3.
        .MovdXmmFromGpr(4U, X86Gpr::RAX, false)
        .MovdXmmFromGpr(5U, X86Gpr::RAX, true)
        .MovqXmmLoad(6U, 5U)
        .Simd0F(0x66U, 0xD6U, 7U, 5U)  // MOVQ xmm5, xmm7 (66 0F D6 RM_REG -> dst=rm=5, src=reg=7).
        .MovdGprFromXmm(X86Gpr::RBX, 4U, false)
        .MovdGprFromXmm(X86Gpr::RCX, 6U, true);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.cpu.vreg_lo[7] = 0x0F1E'2D3C'4B5A'6978ULL;
    h.cpu.vreg_hi[7] = 0xAAAA'AAAA'AAAA'AAAAULL;
    h.SetGpr(X86Gpr::RBX, 0xFFFF'FFFF'FFFF'FFFFULL);

    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 12U);
    EXPECT_EQ(CountCallHelpers(blk), 0U);
    EXPECT_EQ(h.cpu.vreg_lo[0], 0xDEAD'BEEF'3333'4444ULL);
    EXPECT_EQ(h.cpu.vreg_hi[0], 0xCAFE'BABE'1111'2222ULL);
    EXPECT_EQ(h.cpu.vreg_lo[1], 0xDEAD'BEEF'3333'4444ULL);
    EXPECT_EQ(h.cpu.vreg_hi[1], 0x5555'6666'7777'8888ULL);
    EXPECT_EQ(h.cpu.vreg_lo[2], 0x0000'0000'1234'5678ULL);
    EXPECT_EQ(h.cpu.vreg_hi[2], 0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[3], 0x0102'0304'0506'0708ULL);
    EXPECT_EQ(h.cpu.vreg_hi[3], 0ULL);
    EXPECT_EQ(h.ReadU32(kX86DataBase + 16ULL), 0x1234'5678U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 24ULL), 0x0102'0304'0506'0708ULL);
    EXPECT_EQ(h.cpu.vreg_lo[4], 0x0000'0000'1122'3344ULL);
    EXPECT_EQ(h.cpu.vreg_hi[4], 0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[5], 0x0F1E'2D3C'4B5A'6978ULL);
    EXPECT_EQ(h.cpu.vreg_hi[5], 0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[6], 0xAABB'CCDD'1122'3344ULL);
    EXPECT_EQ(h.cpu.vreg_hi[6], 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x0000'0000'1122'3344ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0xAABB'CCDD'1122'3344ULL);
  }

  // 3. MOVNTI (32/64-bit) and PREFETCH on an unmapped address (architectural NOP).
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.SetGpr(X86Gpr::RSI, 0x0000'0000'DEAD'0000ULL);  // Unmapped.
    h.SetGpr(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
    X86Asm a;
    a.Prefetch(0U, X86Gpr::RSI, 0)
        .Movnti(4U, X86Gpr::RDI, 0, X86Gpr::RAX)
        .Movnti(8U, X86Gpr::RDI, 8, X86Gpr::RAX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.ReadU32(kX86DataBase), 0x5566'7788U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 8ULL), 0x1122'3344'5566'7788ULL);
  }
}

TEST(X86TranslatorFpSimdTest, Cr0Cr4TrapGatingAndClts) {
  auto expect_vec = [](X86FrontendHarness& h, const std::vector<uint8_t>& code,
                       prism::X86Exception expected) {
    h.WriteBytes(kX86CodeBase, code);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code), static_cast<uint8_t>(expected));
  };

  // 1. CR0.TS = 1: SSE, MMX, x87, FXSAVE, and FWAIT (with MP=1) all raise #NM.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Ts).ok);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    expect_vec(h, X86Asm().Addps(0U, 1U).Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().PadddMm(0U, 1U).Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().Fld1().Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().Fwait().Bytes(), prism::X86Exception::NM);

    // Clearing CR0.MP lets FWAIT succeed even when CR0.TS = 1.
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() & ~prism::kX86Cr0Mp).ok);
    h.WriteBytes(kX86CodeBase, X86Asm().Fwait().Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);

    // Integer CRC32, MOVNTI, and PREFETCH ignore CR0.TS / CR0.EM / CR4.OSFXSR.
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Em | prism::kX86Cr0Ts).ok);
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osfxsr).ok);
    h.WriteBytes(kX86CodeBase, X86Asm()
                                   .Crc32Reg(4U, 4U, X86Gpr::RAX, X86Gpr::RBX)
                                   .Movnti(4U, X86Gpr::RDI, 0, X86Gpr::RBX)
                                   .Prefetch(1U, X86Gpr::RDI, 0)
                                   .Bytes());
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.SetGpr(X86Gpr::RBX, 0x1234'5678ULL);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.ReadU32(kX86DataBase), 0x1234'5678U);
  }

  // 2. CR0.EM = 1 && CR4.OSFXSR = 1: SSE/MMX/LDMXCSR -> #UD, x87 -> #NM, FXSAVE succeeds!
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Em).ok);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    expect_vec(h, X86Asm().Addps(0U, 1U).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().PadddMm(0U, 1U).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Ldmxcsr(X86Gpr::RDI, 0).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Fld1().Bytes(), prism::X86Exception::NM);

    h.WriteBytes(kX86CodeBase, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);

    // CR0.EM = 1 && CR4.OSFXSR = 0 must raise #UD on FXSAVE/FXRSTOR.
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osfxsr).ok);
    expect_vec(h, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Fxrstor(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::UD);
  }

  // 3. CR0.EM = 0 && CR4.OSFXSR = 0: SSE/FXSAVE/LDMXCSR -> #UD, MMX succeeds!
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osfxsr).ok);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    expect_vec(h, X86Asm().Addps(0U, 1U).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Ldmxcsr(X86Gpr::RDI, 0).Bytes(), prism::X86Exception::UD);

    h.sysregs.Fpu().WriteMmx(0U, 1ULL);
    h.sysregs.Fpu().WriteMmx(1U, 2ULL);
    h.WriteBytes(kX86CodeBase, X86Asm().PadddMm(0U, 1U).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.sysregs.Fpu().ReadMmx(0U), 3ULL);
  }

  // 4. CLTS clears CR0.TS at CPL 0 and exits TB; raises #GP(0) at CPL 3.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Ts).ok);
    h.cpu.exec_budget = 100;
    h.WriteBytes(kX86CodeBase, X86Asm().Clts().Nop().Bytes());
    const prism::IrBlock blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(blk.guest_insn_count, 1U);
    EXPECT_EQ(h.sysregs.Cr0() & prism::kX86Cr0Ts, 0ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // Set U/S bit on all page-table levels so instruction fetch at CPL 3 succeeds.
    constexpr prism::Addr kPml4 = 0x30000ULL;
    constexpr prism::Addr kPdpt = 0x31000ULL;
    constexpr prism::Addr kPd = 0x32000ULL;
    constexpr uint64_t kPteU = 1ULL << 2;
    h.WriteU64(kPml4, h.ReadU64(kPml4) | kPteU);
    h.WriteU64(kPdpt, h.ReadU64(kPdpt) | kPteU);
    h.WriteU64(kPd, h.ReadU64(kPd) | kPteU);
    h.mmu.FlushPagedTlb();
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    expect_vec(h, X86Asm().Clts().Bytes(), prism::X86Exception::GP);
  }
}

TEST(X86TranslatorFpSimdTest, LazyCcResetPtestPcmpistriAlignmentAndFaults) {
  // 1. COMISD + Jcc must reset stale lazy CC from a preceding integer CMP.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RAX, 100ULL);
    h.SetGpr(X86Gpr::RBX, 1ULL);        // Integer CMP sets CF=0, ZF=0.
    h.cpu.vreg_lo[0] = F64ToBits(1.5);
    h.cpu.vreg_lo[1] = F64ToBits(3.5);  // COMISD sets CF=1 (below).
    h.SetGpr(X86Gpr::RCX, 0ULL);

    X86Asm a;
    a.Cmp(8U, X86Gpr::RAX, X86Gpr::RBX).Comisd(0U, 1U);
    const size_t jcc_pos = a.Bytes().size();
    a.JccRel8(2U, 0);
    const size_t after_jcc = a.Bytes().size();
    a.MovRegImm32(X86Gpr::RCX, 99U);
    const size_t jmp_pos = a.Bytes().size();
    a.JmpRel8(0);
    const size_t target_taken = a.Bytes().size();
    a.MovRegImm32(X86Gpr::RCX, 42U);
    const size_t end_pos = a.Bytes().size();
    std::vector<uint8_t> code = a.Bytes();
    code[jcc_pos + 1U] = static_cast<uint8_t>(target_taken - after_jcc);
    code[jmp_pos + 1U] = static_cast<uint8_t>(end_pos - (jmp_pos + 2U));

    h.WriteBytes(kX86CodeBase, code);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + target_taken);
    h.RunAt(h.cpu.pc, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 42ULL);
  }

  // 2. PTEST + JZ / JC after integer CMP (verifies ResetLazyCc on PTEST).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RAX, 1ULL);
    h.SetGpr(X86Gpr::RBX, 1ULL);  // CMP sets ZF=1, CF=0.
    h.cpu.vreg_lo[0] = 0x0FULL;
    h.cpu.vreg_hi[0] = 0ULL;
    h.cpu.vreg_lo[1] = 0x03ULL;  // (src & dst) != 0 -> ZF=0; (src & ~dst) == 0 -> CF=1.
    h.cpu.vreg_hi[1] = 0ULL;
    X86Asm a;
    a.Cmp(8U, X86Gpr::RAX, X86Gpr::RBX).Ptest(0U, 1U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
  }

  // 3. PCMPISTRI (equal-each / null-terminated strlen) + Jcc after integer CMP.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    const char s1[16] = "hello";
    const char s2[16] = "hello!";
    std::memcpy(&h.cpu.vreg_lo[0], s1, 8U);
    std::memcpy(&h.cpu.vreg_hi[0], s1 + 8, 8U);
    std::memcpy(&h.cpu.vreg_lo[1], s2, 8U);
    std::memcpy(&h.cpu.vreg_hi[1], s2 + 8, 8U);
    h.SetGpr(X86Gpr::RAX, 5ULL);
    h.SetGpr(X86Gpr::RBX, 5ULL);
    X86Asm a;
    a.Cmp(8U, X86Gpr::RAX, X86Gpr::RBX)
        .Pcmpistri(0U, 1U, 0x18U);  // Equal-each + negative polarity -> first diff at index 5.
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 5ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
  }

  // 4. 16-byte alignment #GP(0) on MOVAPS m128, ADDPS m128, and FXSAVE64.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RDI, kX86DataBase + 8ULL);  // Misaligned.

    const std::vector<std::vector<uint8_t>> kAlignCases = {
        X86Asm().MovapsLoad(0U, X86Gpr::RDI, 0).Bytes(),
        X86Asm().Simd0FMem(0U, 0x58U, 0U, X86Gpr::RDI, 0).Bytes(),
        X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(),
    };
    for (const auto& code : kAlignCases) {
      h.WriteBytes(kX86CodeBase, code);
      h.RunAt(kX86CodeBase, 1U);
      EXPECT_TRUE(h.cpu.trap_pending);
      EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
                static_cast<uint8_t>(prism::X86Exception::GP));
      EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
      EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    }
  }

  // 5. Unmasked #XM (CR4.OSXMMEXCPT=1) vs #UD (CR4.OSXMMEXCPT=0) on DIVSS by zero.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    prism::X86Mxcsr(h.cpu) = prism::kX86DefaultMxcsr & ~prism::kX86MxcsrZm;
    h.cpu.vreg_lo[0] = F32ToBits(1.0f);
    h.cpu.vreg_lo[1] = F32ToBits(0.0f);
    h.WriteBytes(kX86CodeBase, X86Asm().Divss(0U, 1U).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::XM));
    EXPECT_EQ(BitsToF32(static_cast<uint32_t>(h.cpu.vreg_lo[0])), 1.0f);

    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osxmmexcpt).ok);
    prism::X86Mxcsr(h.cpu) = prism::kX86DefaultMxcsr & ~prism::kX86MxcsrZm;
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));
  }

  // 6. Deferred #MF: unmasked x87 1.0 / 0.0 sets ES; FNSTSW AX succeeds; FWAIT raises #MF.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.sysregs.Fpu().fcw = static_cast<uint16_t>(prism::kX86DefaultFcw & ~(1U << 2));  // Unmask ZM.
    X86Asm a;
    a.Fldz()
        .Fld1()
        .X87Reg(0xD8U, 0xF1U)  // FDIV ST(0), ST(1) -> 1.0/0.0 sets ZE+ES (no fault yet).
        .FnstswAx();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 4U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_NE(h.Gpr(X86Gpr::RAX) & prism::kX86FswZe, 0ULL);
    EXPECT_NE(h.Gpr(X86Gpr::RAX) & prism::kX86FswEs, 0ULL);

    h.WriteBytes(kX86CodeBase, X86Asm().Fwait().Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::MF));
  }
}

TEST(X86TranslatorFpSimdTest, MovbeCrc32MmxEmmsAndX87Sequences) {
  // 1. MOVBE load & store (16-bit preserves upper 48b, 32-bit zero-extends, 64-bit full).
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::RAX, 0xAAAA'BBBB'CCCC'0000ULL);
    h.SetGpr(X86Gpr::RBX, 0xDEAD'BEEF'0000'0000ULL);
    h.SetGpr(X86Gpr::RCX, 0ULL);
    X86Asm a;
    a.MovbeLoad(2U, X86Gpr::RAX, X86Gpr::RDI, 0)
        .MovbeLoad(4U, X86Gpr::RBX, X86Gpr::RDI, 0)
        .MovbeLoad(8U, X86Gpr::RCX, X86Gpr::RDI, 0)
        .MovbeStore(2U, X86Gpr::RDI, 16, X86Gpr::RAX)
        .MovbeStore(4U, X86Gpr::RDI, 24, X86Gpr::RBX)
        .MovbeStore(8U, X86Gpr::RDI, 32, X86Gpr::RCX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 6U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xAAAA'BBBB'CCCC'8877ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x0000'0000'8877'6655ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x8877'6655'4433'2211ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 16ULL) & 0xFFFFULL, 0x7788ULL);
    EXPECT_EQ(h.ReadU32(kX86DataBase + 24ULL), 0x5566'7788U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 32ULL), 0x1122'3344'5566'7788ULL);
  }

  // 2. CRC32 (8/16/32/64-bit reg & mem) with 32-bit zero-extension even on REX.W.
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0x0102'0304'0506'0708ULL);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.SetGpr(X86Gpr::RBX, 0x0102'0304'0506'0708ULL);
    X86Asm a;
    a.Crc32Reg(4U, 1U, X86Gpr::RAX, X86Gpr::RBX)
        .Crc32Reg(4U, 2U, X86Gpr::RAX, X86Gpr::RBX)
        .Crc32Reg(4U, 4U, X86Gpr::RAX, X86Gpr::RBX)
        .Crc32Reg(8U, 8U, X86Gpr::RAX, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 4U);

    uint32_t expected = 0xFFFF'FFFFU;
    expected = prism::X86Crc32(expected, 0x08ULL, 1U);
    expected = prism::X86Crc32(expected, 0x0708ULL, 2U);
    expected = prism::X86Crc32(expected, 0x0506'0708ULL, 4U);
    expected = prism::X86Crc32(expected, 0x0102'0304'0506'0708ULL, 8U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), static_cast<uint64_t>(expected));

    h.SetGpr(X86Gpr::RCX, 0xDEAD'BEEF'FFFF'FFFFULL);
    h.WriteBytes(kX86CodeBase, X86Asm().Crc32Mem(8U, 8U, X86Gpr::RCX, X86Gpr::RDI, 0).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX),
              static_cast<uint64_t>(prism::X86Crc32(0xFFFF'FFFFU, 0x0102'0304'0506'0708ULL, 8U)));
  }

  // 3. MMX (`MOVD`/`MOVQ` reg-reg, `PADDD`, `PSHUFW`, `PEXTRW` both forms, `MASKMOVQ`, `EMMS`).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RAX, 0xDEAD'BEEF'0001'0002ULL);
    h.SetGpr(X86Gpr::RBX, 0x0000'0004'0000'0003ULL);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0xAAAA'BBBB'CCCC'DDDDULL);

    X86Asm a;
    a.Simd0F(0U, 0x6EU, 0U, static_cast<uint8_t>(X86Gpr::RAX), false)    // MOVD mm0, eax
        .MovqMmFromGpr(1U, X86Gpr::RBX)                                  // MOVQ mm1, rbx
        .PadddMm(0U, 1U)                                                 // mm0 = 0x0000000400010005
        .Simd0F(0U, 0x7EU, 0U, static_cast<uint8_t>(X86Gpr::RCX), true)  // MOVQ rcx, mm0
        .Simd0F(0U, 0xC5U, static_cast<uint8_t>(X86Gpr::RDX), 0U, false)  // PEXTRW edx, mm0, imm8
        .EmitByte(0x01U)
        .Simd0F(0U, 0x6EU, 2U, static_cast<uint8_t>(X86Gpr::R8), true)    // MOVQ mm2, r8 (mask)
        .Simd0F(0U, 0xF7U, 0U, 2U, false)                                 // MASKMOVQ mm0, mm2
        .Emms();
    h.SetGpr(X86Gpr::R8, 0x8000'0000'0000'8080ULL);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 8U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'0004'0001'0005ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0001ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x00AA'BBBB'CCCC'0005ULL);
    EXPECT_EQ(h.sysregs.Fpu().ftw_abridged, 0x00U);

    // SSE4.1 `66 0F 3A 15` PEXTRW (RM_REG: mem16 destination).
    h.cpu.vreg_lo[0] = 0x1122'3344'5566'7788ULL;
    h.WriteBytes(kX86CodeBase, X86Asm().Simd0F3AMem(0x66U, 0x15U, 0U, X86Gpr::RDI, 16, 2U).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 16ULL) & 0xFFFFULL, 0x3344ULL);

    // Pure MMX reg-reg `MOVQ mm3, mm1`, `MOVD r9d, mm3`, `PSHUFW mm4, mm3, 0x1B`, and
    // XMM byte shifts `PSLLDQ` / `PSRLDQ`.
    h.sysregs.Fpu().WriteMmx(1U, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::R9, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.cpu.vreg_lo[2] = 0x0807'0605'0403'0201ULL;
    h.cpu.vreg_hi[2] = 0x100F'0E0D'0C0B'0A09ULL;
    a.Clear();
    a.Simd0F(0U, 0x6FU, 3U, 1U, false)                                   // MOVQ mm3, mm1
        .Simd0F(0U, 0x7EU, 3U, static_cast<uint8_t>(X86Gpr::R9), false)  // MOVD r9d, mm3
        .Simd0F(0U, 0x70U, 4U, 3U, false)                                // PSHUFW mm4, mm3, 0x1B
        .EmitByte(0x1BU)
        .Pslldq(2U, 2U)
        .Psrldq(2U, 1U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 5U);
    EXPECT_EQ(h.sysregs.Fpu().ReadMmx(3U), 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::R9), 0x0000'0000'5566'7788ULL);
    EXPECT_EQ(h.sysregs.Fpu().ReadMmx(4U), 0x7788'5566'3344'1122ULL);
    EXPECT_EQ(h.cpu.vreg_lo[2], 0x0706'0504'0302'0100ULL);
    EXPECT_EQ(h.cpu.vreg_hi[2], 0x000E'0D0C'0B0A'0908ULL);
  }

  // 4. x87 sequences (`FLD`/`FMUL`/`FCOMI`+`FCMOV`/`FNSTSW AX`/`FPREM1`/`FSIN`).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase + 0ULL, F64ToBits(2.5));
    h.WriteU64(kX86DataBase + 8ULL, F64ToBits(4.0));
    h.WriteU64(kX86DataBase + 16ULL, F64ToBits(7.0));
    h.WriteU64(kX86DataBase + 24ULL, F64ToBits(3.0));

    // 2.5 * 4.0 = 10.0; CMP sets CF=1, then FCOMI ST(1) sets CF=0, so FCMOVNB picks ST(1) = 7.0.
    h.SetGpr(X86Gpr::RAX, 1ULL);
    h.SetGpr(X86Gpr::RBX, 2ULL);
    X86Asm a;
    a.FldMem64(X86Gpr::RDI, 16)     // ST(0) = 7.0
        .FldMem64(X86Gpr::RDI, 0)   // ST(0) = 2.5, ST(1) = 7.0
        .FmulMem64(X86Gpr::RDI, 8)  // ST(0) = 10.0, ST(1) = 7.0
        .Cmp(8U, X86Gpr::RAX, X86Gpr::RBX)
        .Fcomi(1U)                  // 10.0 > 7.0 -> CF=0, ZF=0, PF=0
        .Fcmov(4U, 1U)              // FCMOVNB ST(0), ST(1) -> ST(0) = 7.0
        .FstpMem64(X86Gpr::RDI, 32)
        .FnstswAx();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 8U);
    EXPECT_EQ(BitsToF64(h.ReadU64(kX86DataBase + 32ULL)), 7.0);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX) & 0xFFFFULL, h.sysregs.Fpu().fsw);

    // FPREM1: 7.0 rem 3.0 = 1.0 (nearest even quotient = 2); FSIN(0.0) = 0.0.
    a.Clear();
    a.FldMem64(X86Gpr::RDI, 24)
        .FldMem64(X86Gpr::RDI, 16)
        .Fprem1()
        .FstpMem64(X86Gpr::RDI, 40)
        .Fldz()
        .Fsin()
        .FstpMem64(X86Gpr::RDI, 48);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 7U);
    EXPECT_EQ(BitsToF64(h.ReadU64(kX86DataBase + 40ULL)), 1.0);
    EXPECT_EQ(BitsToF64(h.ReadU64(kX86DataBase + 48ULL)), 0.0);
  }
}

}  // namespace
