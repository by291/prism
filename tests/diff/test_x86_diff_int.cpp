// =============================================================================
// tests/diff/test_x86_diff_int.cpp — x86_64 Integer & Control-Flow Diff Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "x86_diff_test_helpers.hpp"

namespace {

using namespace prism::test_x86_diff;

// =============================================================================
// Group 1: Full 8/16/32/64-bit Integer ALU, Partial Regs, REX Byte Regs
// =============================================================================

TEST(X86IrVsJitDiffTest, IntegerAluPartialRegsAndHighByteRexParity) {
  // 1a. Full 8/16/32/64-bit ALU, sign/zero extensions, LEA, and XCHG.
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Add(sz, X86Gpr::RAX, X86Gpr::RBX);
      EmitSnapshotFlags(a, fslot++);
      a.Sub(sz, X86Gpr::RCX, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.And(sz, X86Gpr::RSI, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);
      a.Or(sz, X86Gpr::R8, X86Gpr::R9);
      EmitSnapshotFlags(a, fslot++);
      a.Xor(sz, X86Gpr::R10, X86Gpr::R11);
      EmitSnapshotFlags(a, fslot++);
      a.Cmp(sz, X86Gpr::RAX, X86Gpr::RCX);
      EmitSnapshotFlags(a, fslot++);
      a.Test(sz, X86Gpr::R8, X86Gpr::R10);
      EmitSnapshotFlags(a, fslot++);
      a.Neg(sz, X86Gpr::R12);
      EmitSnapshotFlags(a, fslot++);
      a.Not(sz, X86Gpr::R13);
    }

    // Sign/zero extension family + CBW/CWDE/CDQE/CWD/CDQ/CQO.
    a.MovSx(2U, 1U, X86Gpr::RAX, X86Gpr::RBX);
    a.MovSx(4U, 1U, X86Gpr::RCX, X86Gpr::RBX);
    a.MovSx(8U, 1U, X86Gpr::RDX, X86Gpr::RBX);
    a.MovSx(4U, 2U, X86Gpr::RSI, X86Gpr::R8);
    a.MovSx(8U, 2U, X86Gpr::RDI, X86Gpr::R8);
    a.MovZx(2U, 1U, X86Gpr::R9, X86Gpr::RBX);
    a.MovZx(4U, 1U, X86Gpr::R10, X86Gpr::RBX);
    a.MovZx(8U, 1U, X86Gpr::R11, X86Gpr::RBX);
    a.MovZx(4U, 2U, X86Gpr::R12, X86Gpr::R8);
    a.MovZx(8U, 2U, X86Gpr::R13, X86Gpr::R8);
    a.MovSxd(X86Gpr::R8, X86Gpr::RCX);

    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
    EmitCbwFamily(a, 2U);
    a.StoreMem(8U, X86Gpr::R15, 0x200, X86Gpr::RAX);
    EmitCbwFamily(a, 4U);
    a.StoreMem(8U, X86Gpr::R15, 0x208, X86Gpr::RAX);
    EmitCbwFamily(a, 8U);
    a.StoreMem(8U, X86Gpr::R15, 0x210, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'8001'8002ULL);
    a.MovRegImm64(X86Gpr::RDX, kSentinel);
    EmitCwdFamily(a, 2U);
    a.StoreMem(8U, X86Gpr::R15, 0x218, X86Gpr::RDX);
    EmitCwdFamily(a, 4U);
    a.StoreMem(8U, X86Gpr::R15, 0x220, X86Gpr::RDX);
    a.MovRegImm64(X86Gpr::RAX, 0xFFFF'FFFF'8000'0000ULL);
    EmitCwdFamily(a, 8U);
    a.StoreMem(8U, X86Gpr::R15, 0x228, X86Gpr::RDX);

    // LEA (base+disp, SIB, RIP-relative) and XCHG (reg-reg, acc, mem).
    a.LeaMem(X86Gpr::R9, X86Gpr::R15, 0x123);
    a.LeaRipRel(X86Gpr::R10, 0x40);
    EmitXchgRegReg(a, 1U, X86Gpr::RAX, X86Gpr::RBX);
    EmitXchgRegReg(a, 2U, X86Gpr::RCX, X86Gpr::RDX);
    EmitXchgAcc(a, 4U, X86Gpr::R8);
    EmitXchgAcc(a, 8U, X86Gpr::R9);
    a.StoreMem(8U, X86Gpr::R15, 0x240, X86Gpr::R11);
    EmitXchgMemReg(a, 8U, X86Gpr::R15, 0x240, X86Gpr::R12);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x0123'4567'89AB'CD80ULL);
          e.SetGpr(X86Gpr::RBX, 0xFFFF'FFFF'0000'0081ULL);
          e.SetGpr(X86Gpr::RCX, 0x5555'6666'7777'0010ULL);
          e.SetGpr(X86Gpr::RDX, 0x0000'0000'0000'0025ULL);
          e.SetGpr(X86Gpr::RSI, 0xAAAA'BBBB'CCCC'D555ULL);
          e.SetGpr(X86Gpr::RDI, 0x0F0F'0F0F'F0F0'F0FFULL);
          e.SetGpr(X86Gpr::R8, 0x1234'5678'9ABC'80FEULL);
          e.SetGpr(X86Gpr::R9, 0x0000'0000'FFFF'0001ULL);
          e.SetGpr(X86Gpr::R10, 0x1111'2222'3333'4444ULL);
          e.SetGpr(X86Gpr::R11, 0x8888'7777'6666'5555ULL);
          e.SetGpr(X86Gpr::R12, 0x0000'0000'8000'8080ULL);
          e.SetGpr(X86Gpr::R13, kSentinel);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 0x1122'3344'5566'FF88ULL);  // CBW preserves hi 48
          EXPECT_EQ(e.ReadU64(kDataBase + 0x208), 0x0000'0000'FFFF'FF88ULL);  // CWDE zeroes hi 32
          EXPECT_EQ(e.ReadU64(kDataBase + 0x210), 0xFFFF'FFFF'FFFF'FF88ULL);  // CDQE sign-extends
          EXPECT_EQ(e.ReadU64(kDataBase + 0x218), 0xDEAD'BEEF'CAFE'FFFFULL);  // CWD preserves hi 48
          EXPECT_EQ(e.ReadU64(kDataBase + 0x220), 0x0000'0000'FFFF'FFFFULL);  // CDQ zeroes hi 32
          EXPECT_EQ(e.ReadU64(kDataBase + 0x228), 0xFFFF'FFFF'FFFF'FFFFULL);  // CQO all 1s
        });
  }

  // 1b. Partial-register preservation vs 32-bit zero-extension &
  //     REX `SIL/DIL/BPL/SPL` vs non-REX `AH/CH/DH/BH`.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Non-REX high-byte accesses (`AH/CH/DH/BH` — NO REX byte!).
    a.EmitByte(0xB4U).EmitByte(0x33U);  // MOV AH, 0x33
    a.EmitByte(0xB5U).EmitByte(0x44U);  // MOV CH, 0x44
    a.EmitByte(0xB6U).EmitByte(0x55U);  // MOV DH, 0x55
    a.EmitByte(0xB7U).EmitByte(0x66U);  // MOV BH, 0x66
    a.EmitByte(0x00U).EmitByte(0xE5U);  // ADD CH, AH (0x44 + 0x33 = 0x77)
    a.EmitByte(0x28U).EmitByte(0xF7U);  // SUB BH, DH (0x66 - 0x55 = 0x11)
    a.EmitByte(0x30U).EmitByte(0xC6U);  // XOR DH, AL (0x55 ^ 0xBE = 0xEB)
    // MOVZX ESI, AH (0F B6 F4, NO REX) -> zero-extends into RSI (hi 32 = 0).
    a.EmitByte(0x0FU).EmitByte(0xB6U).EmitByte(0xF4U);
    // Save R8 = ESI before touching SIL below.
    a.MovRegReg(8U, X86Gpr::R8, X86Gpr::RSI);

    // REX-prefixed low-byte accesses (`SIL/DIL/BPL/SPL`, NOT `DH/BH/CH/AH`).
    EmitMovR8Imm(a, X86Gpr::RSI, 0x5AU, /*force_rex=*/true);  // MOV SIL, 0x5A
    EmitMovR8Imm(a, X86Gpr::RDI, 0xA5U, /*force_rex=*/true);  // MOV DIL, 0xA5
    EmitMovR8Imm(a, X86Gpr::RBP, 0x12U, /*force_rex=*/true);  // MOV BPL, 0x12
    a.Add(1U, X86Gpr::RBP, X86Gpr::RSI);                      // ADD BPL, SIL (0x6C)
    // Store SPL via REX.B only (`41 88 27`: `has_rex = true`, `reg = 4` -> SPL).
    a.Rex(false, false, false, true).EmitByte(0x88U).EmitByte(0x27U);  // MOV [R15], SPL
    // MOVZX R12, DIL (4C 0F B6 E7).
    a.MovZx(8U, 1U, X86Gpr::R12, X86Gpr::RDI);

    // 8/16-bit preserve upper bits; 32-bit zeroes upper 32 bits.
    a.AddImm(1U, X86Gpr::R10, 0x10);   // 8-bit add keeps [63:8]
    a.AddImm(2U, X86Gpr::R11, 0x200);  // 16-bit add keeps [63:16]
    a.AddImm(4U, X86Gpr::R13, 0x1);    // 32-bit add zeroes [63:32]
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, kSentinel);
          e.SetGpr(X86Gpr::RBX, kSentinel);
          e.SetGpr(X86Gpr::RCX, kSentinel);
          e.SetGpr(X86Gpr::RDX, kSentinel);
          e.SetGpr(X86Gpr::RSI, 0x1111'2222'3333'4400ULL);
          e.SetGpr(X86Gpr::RDI, 0x5555'6666'7777'8800ULL);
          e.SetGpr(X86Gpr::RBP, 0x9999'AAAA'BBBB'CC00ULL);
          e.SetGpr(X86Gpr::RSP, kStackTop | 0x5CU);  // SPL = 0x5C
          e.SetGpr(X86Gpr::R10, kSentinel);
          e.SetGpr(X86Gpr::R11, kSentinel);
          e.SetGpr(X86Gpr::R13, kSentinel);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0xDEAD'BEEF'CAFE'33BEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RCX), 0xDEAD'BEEF'CAFE'77BEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RDX), 0xDEAD'BEEF'CAFE'EBBEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RBX), 0xDEAD'BEEF'CAFE'11BEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x0000'0000'0000'0033ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RSI), 0x0000'0000'0000'005AULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RDI), 0x5555'6666'7777'88A5ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RBP), 0x9999'AAAA'BBBB'CC6CULL);
          EXPECT_EQ(e.ReadU8(kDataBase), 0x5CU);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0xA5ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 0xDEAD'BEEF'CAFE'BACEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 0xDEAD'BEEF'CAFE'BCBEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 0x0000'0000'CAFE'BABFULL);
        });
  }
}

// =============================================================================
// Group 2: Shifts/Rotates, INC/DEC CF, ADC/SBB (reg/mem), MUL/IMUL/DIV/IDIV
// =============================================================================

TEST(X86IrVsJitDiffTest, ShiftsRotatesIncDecAdcSbbMulDivParity) {
  // 2a. Shifts & rotates (count 0/masked-0, count 1, multi-bit) + SHLD/SHRD.
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Masked count 0 (CL=64 for 64-bit, CL=32 for 32-bit) must preserve dst & ALL flags.
    a.Stc();
    a.MovRegImm32(X86Gpr::RCX, 64U);
    for (uint8_t ext :
         {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}, uint8_t{4}, uint8_t{5}, uint8_t{7}}) {
      EmitRotateOrShiftCl(a, 8U, ext, X86Gpr::RAX);
      EmitSnapshotFlags(a, fslot++);
    }
    EmitShldShrdCl(a, false, 8U, X86Gpr::RAX, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdCl(a, true, 8U, X86Gpr::RAX, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);

    // 32-bit masked count 0 (CL=32).
    a.Clc();
    a.MovRegImm32(X86Gpr::RCX, 32U);
    a.ShlCl(4U, X86Gpr::R8);
    EmitSnapshotFlags(a, fslot++);
    a.ShrCl(4U, X86Gpr::R8);
    EmitSnapshotFlags(a, fslot++);
    a.SarCl(4U, X86Gpr::R8);
    EmitSnapshotFlags(a, fslot++);

    // Count 1 and multi-bit counts across ROL/ROR/RCL/RCR/SHL/SHR/SAR/SHLD/SHRD.
    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Stc();
      EmitRotateOrShiftImm(a, sz, 0U /*ROL*/, X86Gpr::R9, 1U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 1U /*ROR*/, X86Gpr::R9, 1U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 2U /*RCL*/, X86Gpr::R10, 1U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 3U /*RCR*/, X86Gpr::R10, 3U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 4U /*SHL*/, X86Gpr::R11, 5U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 5U /*SHR*/, X86Gpr::R12, 3U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 7U /*SAR*/, X86Gpr::R13, 3U);
      EmitSnapshotFlags(a, fslot++);
    }
    a.Clc();
    EmitRotateOrShiftImm(a, 8U, 2U /*RCL*/, X86Gpr::RSI, 13U);
    EmitSnapshotFlags(a, fslot++);
    a.Stc();
    EmitRotateOrShiftImm(a, 8U, 3U /*RCR*/, X86Gpr::RDI, 63U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, false, 2U, X86Gpr::RSI, X86Gpr::RDX, 5U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, false, 4U, X86Gpr::RSI, X86Gpr::RDX, 13U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, false, 8U, X86Gpr::RSI, X86Gpr::RDX, 31U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, true, 8U, X86Gpr::RDI, X86Gpr::RDX, 17U);
    EmitSnapshotFlags(a, fslot++);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x8001'0203'0405'0607ULL);
          e.SetGpr(X86Gpr::RBX, 0xFEDC'BA98'7654'3210ULL);
          e.SetGpr(X86Gpr::RDX, 0x1357'9BDF'2468'ACE0ULL);
          e.SetGpr(X86Gpr::RSI, 0x8123'4567'89AB'CDEFULL);
          e.SetGpr(X86Gpr::RDI, 0x0F0E'0D0C'0B0A'0908ULL);
          e.SetGpr(X86Gpr::R8, 0xDEAD'BEEF'8000'0001ULL);
          e.SetGpr(X86Gpr::R9, 0xA55A'C33C'8081'4021ULL);
          e.SetGpr(X86Gpr::R10, 0x8000'0000'0000'0001ULL);
          e.SetGpr(X86Gpr::R11, 0x0123'4567'89AB'CDEFULL);
          e.SetGpr(X86Gpr::R12, 0xF0F0'F0F0'F0F0'F0F5ULL);
          e.SetGpr(X86Gpr::R13, 0x8080'8080'8080'8080ULL);
        },
        [](const X86DiffEnv& e) {
          // Masked count-0 64-bit ops left RAX and CF=1 untouched.
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0x8001'0203'0405'0607ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 0) & prism::kX86RflagsCf, 0ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 8 * 8) & prism::kX86RflagsCf, 0ULL);
          // 32-bit shift with masked count 0 preserves flags and low 32 bits,
          // and zero-extends bits [63:32] per Intel SDM Vol. 1 §3.4.1.1.
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x0000'0000'8000'0001ULL);
        });
  }

  // 2b. `INC`/`DEC` preserving `CF` (both 0 and 1), `ADC`/`SBB` (8/16/32/64 reg & mem).
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Clc();
      a.Inc(sz, X86Gpr::RAX);
      EmitSnapshotFlags(a, fslot++);
      a.Dec(sz, X86Gpr::RAX);
      EmitSnapshotFlags(a, fslot++);

      a.Stc();
      a.Inc(sz, X86Gpr::RBX);
      EmitSnapshotFlags(a, fslot++);
      a.Dec(sz, X86Gpr::RBX);
      EmitSnapshotFlags(a, fslot++);
    }

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Clc();
      a.Adc(sz, X86Gpr::RCX, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.Stc();
      a.Adc(sz, X86Gpr::RCX, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.Clc();
      a.Sbb(sz, X86Gpr::RSI, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);
      a.Stc();
      a.Sbb(sz, X86Gpr::RSI, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);

      // Memory destination ADC/SBB.
      a.Stc();
      EmitAluMemReg(a, 0x10U /*ADC*/, sz, X86Gpr::R15, 0x200, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.Stc();
      EmitAluMemReg(a, 0x18U /*SBB*/, sz, X86Gpr::R15, 0x208, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);
    }
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
          e.SetGpr(X86Gpr::RBX, 0x0000'0000'0000'0000ULL);
          e.SetGpr(X86Gpr::RCX, 0xFFFF'FFFF'FFFF'FFFFULL);
          e.SetGpr(X86Gpr::RDX, 0x0000'0000'0000'0001ULL);
          e.SetGpr(X86Gpr::RSI, 0x0000'0000'0000'0000ULL);
          e.SetGpr(X86Gpr::RDI, 0x0000'0000'0000'0001ULL);
          e.WriteU64(kDataBase + 0x200, 0x0102'0304'0506'07FFULL);
          e.WriteU64(kDataBase + 0x208, 0x0000'0000'0000'0000ULL);
        },
        [](const X86DiffEnv& e) {
          // Slot 0/1 had CF=0; slot 2/3 had CF=1 — verify INC/DEC preserved CF.
          EXPECT_EQ(e.ReadU64(kDataBase + 0 * 8) & prism::kX86RflagsCf, 0ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 1 * 8) & prism::kX86RflagsCf, 0ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 2 * 8) & prism::kX86RflagsCf, 0ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 3 * 8) & prism::kX86RflagsCf, 0ULL);
        });
  }

  // 2c. `MUL`/`IMUL`/`DIV`/`IDIV` across 8/16/32/64-bit.
  {
    X86Asm a;
    int32_t out_slot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    auto record_ax_dx = [&]() {
      a.StoreMem(8U, X86Gpr::R15, out_slot++ * 8, X86Gpr::RAX);
      a.StoreMem(8U, X86Gpr::R15, out_slot++ * 8, X86Gpr::RDX);
      EmitSnapshotFlags(a, out_slot++);
    };

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'0000'00F5ULL);
      a.MovRegImm64(X86Gpr::RDX, 0xAAAA'BBBB'CCCC'DDDDULL);
      a.MovRegImm64(X86Gpr::RBX, 0x0000'0000'0000'000BULL);
      a.Mul(sz, X86Gpr::RBX);
      record_ax_dx();

      a.MovRegImm64(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFF5ULL);  // -11
      a.MovRegImm64(X86Gpr::RDX, 0x1234'5678'9ABC'DEF0ULL);
      a.MovRegImm64(X86Gpr::RBX, 0x0000'0000'0000'0007ULL);
      a.Imul(sz, X86Gpr::RBX);
      record_ax_dx();
    }

    // 2-op and 3-op IMUL.
    a.ImulRegReg(4U, X86Gpr::R8, X86Gpr::R9);
    a.ImulRegReg(8U, X86Gpr::R10, X86Gpr::R11);
    EmitImulRegRegImm8(a, 2U, X86Gpr::R12, X86Gpr::R9, -7);
    EmitImulRegRegImm8(a, 8U, X86Gpr::R13, X86Gpr::R11, 13);

    // Unsigned DIV (8/16/32/64-bit).
    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'5566'0064ULL);  // AX=100
    a.MovRegImm32(X86Gpr::RBX, 9U);
    a.Div(1U, X86Gpr::RBX);                                // AL=11, AH=1
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, 10000ULL);
    a.MovRegImm32(X86Gpr::RDX, 0U);
    a.MovRegImm32(X86Gpr::RBX, 300U);
    a.Div(2U, X86Gpr::RBX);  // AX=33, DX=100
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, 0xFFFF'FFFF'0000'03E8ULL);
    a.MovRegImm64(X86Gpr::RDX, 1ULL);
    a.MovRegImm32(X86Gpr::RBX, 0x0001'0000U);
    a.Div(4U, X86Gpr::RBX);
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, 0x1234'5678'9ABC'DEF0ULL);
    a.MovRegImm64(X86Gpr::RDX, 2ULL);
    a.MovRegImm64(X86Gpr::RBX, 0x0000'0001'0000'0003ULL);
    a.Div(8U, X86Gpr::RBX);
    record_ax_dx();

    // Signed IDIV (8/16/32/64-bit) with negative dividends.
    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-100));
    a.MovRegImm32(X86Gpr::RBX, 9U);
    a.Idiv(1U, X86Gpr::RBX);  // AL=-11 (0xF5), AH=-1 (0xFF)
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-10000));
    EmitCwdFamily(a, 2U);
    a.MovRegImm32(X86Gpr::RBX, 300U);
    a.Idiv(2U, X86Gpr::RBX);  // AX=-33, DX=-100
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-100000));
    EmitCwdFamily(a, 4U);
    a.MovRegImm32(X86Gpr::RBX, 7U);
    a.Idiv(4U, X86Gpr::RBX);
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-1000000000003LL));
    EmitCwdFamily(a, 8U);
    a.MovRegImm64(X86Gpr::RBX, 17ULL);
    a.Idiv(8U, X86Gpr::RBX);
    record_ax_dx();

    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::R8, 0xFFFF'FFFF'FFFF'FFFBULL);
          e.SetGpr(X86Gpr::R9, 0x0000'0000'0000'0009ULL);
          e.SetGpr(X86Gpr::R10, 0x1234'5678'9ABC'DEF0ULL);
          e.SetGpr(X86Gpr::R11, 0x0000'0000'0000'0003ULL);
          e.SetGpr(X86Gpr::R12, kSentinel);
        },
        [](const X86DiffEnv& e) {
          // 4x MUL + 4x IMUL precede DIV (index 8*3) and IDIV (index 12*3).
          // 8-bit DIV 100 / 9 -> AL=11 (0x0B), AH=1 (0x01)
          const uint64_t div8_ax = e.ReadU64(kDataBase + (8 * 3) * 8);
          EXPECT_EQ(div8_ax & 0xFFFFULL, 0x010BULL);
          // 8-bit IDIV -100 / 9 -> AL=-11 (0xF5), AH=-1 (0xFF)
          const uint64_t idiv8_ax = e.ReadU64(kDataBase + (12 * 3) * 8);
          EXPECT_EQ(idiv8_ax & 0xFFFFULL, 0xFFF5ULL);
          // 2-op 32-bit IMUL zero-extended upper 32 bits.
          EXPECT_EQ(e.Gpr(X86Gpr::R8), static_cast<uint32_t>(-45));
        });
  }
}

// =============================================================================
// Group 3: Bitmanip & LOCK Atomics
// =============================================================================

TEST(X86IrVsJitDiffTest, BitmanipAndLockAtomicsParity) {
  // 3a. BT/BTS/BTR/BTC (reg & mem with positive + negative bit offsets),
  //     BSF/BSR, POPCNT, TZCNT, LZCNT, and BSWAP.
  {
    X86Asm a;
    int32_t fslot = 0;
    // Keep flag snapshots (`[R15..]` at `0x8300..0x8367`) strictly disjoint from
    // the memory `BT*` region (`[RBP-12..RBP+15]` = `0x80F4..0x810F`).
    a.MovRegImm64(X86Gpr::R15, kDataBase + 0x300);
    a.MovRegImm64(X86Gpr::RBP, kDataBase + 0x100);

    // Register form BT/BTS/BTR/BTC.
    a.MovRegImm32(X86Gpr::RCX, 5U);
    EmitBitOpReg(a, 0xA3U /*BT*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpReg(a, 0xABU /*BTS*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpReg(a, 0xB3U /*BTR*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpReg(a, 0xBBU /*BTC*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    // Memory form BT/BTS/BTR/BTC with positive (+73) and negative (-1, -67) offsets.
    a.MovRegImm64(X86Gpr::RCX, 73ULL);
    EmitBitOpMem(a, 0xABU /*BTS*/, 8U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpMem(a, 0xA3U /*BT*/, 8U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RCX, static_cast<uint64_t>(-1));
    EmitBitOpMem(a, 0xABU /*BTS*/, 8U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RCX, static_cast<uint64_t>(-67));
    EmitBitOpMem(a, 0xBBU /*BTC*/, 4U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpMem(a, 0xB3U /*BTR*/, 4U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    // BSF / BSR (nonzero & zero).
    EmitBsfBsr(a, false, 8U, X86Gpr::R8, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);
    EmitBsfBsr(a, true, 8U, X86Gpr::R9, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::R10, 0x5555ULL);
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);
    EmitBsfBsr(a, false, 8U, X86Gpr::R10, X86Gpr::RDX);  // ZF=1, R10 preserved
    EmitSnapshotFlags(a, fslot++);

    // POPCNT, TZCNT, LZCNT (16/32/64-bit, nonzero and zero).
    EmitF3BitCount(a, 0xB8U /*POPCNT*/, 8U, X86Gpr::R11, X86Gpr::RBX);
    EmitF3BitCount(a, 0xBCU /*TZCNT*/, 4U, X86Gpr::R12, X86Gpr::RBX);
    EmitF3BitCount(a, 0xBDU /*LZCNT*/, 8U, X86Gpr::R13, X86Gpr::RBX);
    EmitF3BitCount(a, 0xBCU /*TZCNT*/, 8U, X86Gpr::RSI, X86Gpr::RDX);  // 64
    EmitF3BitCount(a, 0xBDU /*LZCNT*/, 2U, X86Gpr::RDI, X86Gpr::RDX);  // 16 (keeps hi 48)
    EmitSnapshotFlags(a, fslot++);

    // BSWAP 32-bit (zero-ext) and 64-bit.
    EmitBswap(a, 4U, X86Gpr::R14);
    a.StoreMem(8U, X86Gpr::RBP, 0x100, X86Gpr::R14);  // kDataBase + 0x200
    EmitBswap(a, 8U, X86Gpr::RBX);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x0000'0000'0000'0001ULL);
          e.SetGpr(X86Gpr::RBX, 0x0010'2030'4050'0080ULL);
          e.SetGpr(X86Gpr::RDI, kSentinel);
          e.SetGpr(X86Gpr::R14, 0xDEAD'BEEF'1234'5678ULL);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0x21ULL);  // bit 5 toggled on by BTC
          // Negative offset -1 set bit 7 of byte [kDataBase + 0xFF].
          EXPECT_EQ(e.ReadU8(kDataBase + 0xFF), 0x80U);
          // Positive offset +73 set byte +9 bit 1 (`0x02`).
          EXPECT_EQ(e.ReadU8(kDataBase + 0x109), 0x02U);
          // Verify CF transitions on the clean zero-initialized BT* buffer.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x300 + 4 * 8) & prism::kX86RflagsCf, 0ULL);  // BTS +73
          EXPECT_NE(e.ReadU64(kDataBase + 0x300 + 5 * 8) & prism::kX86RflagsCf, 0ULL);  // BT +73
          EXPECT_EQ(e.ReadU64(kDataBase + 0x300 + 6 * 8) & prism::kX86RflagsCf, 0ULL);  // BTS -1
          EXPECT_EQ(e.ReadU64(kDataBase + 0x300 + 7 * 8) & prism::kX86RflagsCf, 0ULL);  // BTC -67
          EXPECT_NE(e.ReadU64(kDataBase + 0x300 + 8 * 8) & prism::kX86RflagsCf, 0ULL);  // BTR -67
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 7ULL);                                           // BSF
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 52ULL);                                          // BSR
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 0x5555ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 7ULL);                                          // TZCNT32
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 11ULL);                                         // LZCNT64
          EXPECT_EQ(e.Gpr(X86Gpr::RSI), 64ULL);  // TZCNT64(0)
          EXPECT_EQ(e.Gpr(X86Gpr::RDI), 0xDEAD'BEEF'CAFE'0010ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 0x0000'0000'7856'3412ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RBX), 0x8000'5040'3020'1000ULL);
        });
  }

  // 3b. `LOCK XADD`, `LOCK ADD/AND/OR/XOR`, `LOCK CMPXCHG` (hit/miss),
  //     `LOCK CMPXCHG8B` (hit/miss), `LOCK CMPXCHG16B` (hit/miss, 16B aligned).
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);  // flag log at kDataBase + 0x000
    a.MovRegImm64(X86Gpr::R14, kDataBase + 0x200);

    // LOCK XADD / ADD / AND / OR / XOR.
    a.MovRegImm64(X86Gpr::R8, 0x10ULL);
    a.Lock().Xadd(8U, X86Gpr::R14, 0x00, X86Gpr::R8);  // mem: 100 -> 110, R8 = 100
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::R9, 0x25ULL);
    a.Lock();
    EmitAluMemReg(a, 0x00U /*ADD*/, 8U, X86Gpr::R14, 0x08, X86Gpr::R9);
    a.MovRegImm64(X86Gpr::R9, 0x0FFFULL);
    a.Lock();
    EmitAluMemReg(a, 0x20U /*AND*/, 4U, X86Gpr::R14, 0x10, X86Gpr::R9);
    a.MovRegImm64(X86Gpr::R9, 0x00F0ULL);
    a.Lock();
    EmitAluMemReg(a, 0x08U /*OR*/, 2U, X86Gpr::R14, 0x18, X86Gpr::R9);
    a.MovRegImm64(X86Gpr::R9, 0x55ULL);
    a.Lock();
    EmitAluMemReg(a, 0x30U /*XOR*/, 1U, X86Gpr::R14, 0x20, X86Gpr::R9);

    // LOCK CMPXCHG hit & miss (8-byte).
    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344ULL);
    a.MovRegImm64(X86Gpr::RBX, 0xAAAA'BBBBULL);
    a.Lock().Cmpxchg(8U, X86Gpr::R14, 0x30, X86Gpr::RBX);  // HIT
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RAX, 0x9999ULL);
    a.MovRegImm64(X86Gpr::RBX, 0xCCCC'DDDDULL);
    a.Lock().Cmpxchg(8U, X86Gpr::R14, 0x30, X86Gpr::RBX);  // MISS -> RAX = 0xAAAA'BBBB
    EmitSnapshotFlags(a, fslot++);
    a.StoreMem(8U, X86Gpr::R14, 0x38, X86Gpr::RAX);

    // LOCK CMPXCHG8B hit & miss (at kDataBase + 0x240).
    a.MovRegImm64(X86Gpr::RAX, 0xDEAD'BEEF'2222'1111ULL);
    a.MovRegImm64(X86Gpr::RDX, 0xDEAD'BEEF'4444'3333ULL);
    a.MovRegImm32(X86Gpr::RBX, 0x6666'5555U);
    a.MovRegImm32(X86Gpr::RCX, 0x8888'7777U);
    EmitCmpxchg8b16b(a, /*is_16b=*/false, X86Gpr::R14, 0x40);  // HIT
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm32(X86Gpr::RAX, 0x1U);
    a.MovRegImm32(X86Gpr::RDX, 0x2U);
    EmitCmpxchg8b16b(a, /*is_16b=*/false, X86Gpr::R14, 0x40);  // MISS
    EmitSnapshotFlags(a, fslot++);
    a.StoreMem(8U, X86Gpr::R14, 0x48, X86Gpr::RAX);
    a.StoreMem(8U, X86Gpr::R14, 0x50, X86Gpr::RDX);

    // LOCK CMPXCHG16B hit & miss (16-byte aligned at kDataBase + 0x280).
    a.MovRegImm64(X86Gpr::RAX, 0x0102'0304'0506'0708ULL);
    a.MovRegImm64(X86Gpr::RDX, 0x1112'1314'1516'1718ULL);
    a.MovRegImm64(X86Gpr::RBX, 0xA1A2'A3A4'A5A6'A7A8ULL);
    a.MovRegImm64(X86Gpr::RCX, 0xB1B2'B3B4'B5B6'B7B8ULL);
    EmitCmpxchg8b16b(a, /*is_16b=*/true, X86Gpr::R14, 0x80);  // HIT
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RAX, 0x1ULL);
    a.MovRegImm64(X86Gpr::RDX, 0x2ULL);
    EmitCmpxchg8b16b(a, /*is_16b=*/true, X86Gpr::R14, 0x80);  // MISS
    EmitSnapshotFlags(a, fslot++);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteU64(kDataBase + 0x200, 0x100ULL);
          e.WriteU64(kDataBase + 0x208, 0x100ULL);
          e.WriteU64(kDataBase + 0x210, 0xFFFF'1234ULL);
          e.WriteU64(kDataBase + 0x218, 0x0003ULL);
          e.WriteU64(kDataBase + 0x220, 0xAAULL);
          e.WriteU64(kDataBase + 0x230, 0x1122'3344ULL);
          e.WriteU64(kDataBase + 0x240, 0x4444'3333'2222'1111ULL);
          e.WriteU64(kDataBase + 0x280, 0x0102'0304'0506'0708ULL);
          e.WriteU64(kDataBase + 0x288, 0x1112'1314'1516'1718ULL);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x100ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 0x110ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x208), 0x125ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x210), 0x0234ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x218), 0x00F3ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x220), 0xFFULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x230), 0xAAAA'BBBBULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x238), 0xAAAA'BBBBULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x240), 0x8888'7777'6666'5555ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x248), 0x0000'0000'6666'5555ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x250), 0x0000'0000'8888'7777ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x280), 0xA1A2'A3A4'A5A6'A7A8ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x288), 0xB1B2'B3B4'B5B6'B7B8ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0xA1A2'A3A4'A5A6'A7A8ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RDX), 0xB1B2'B3B4'B5B6'B7B8ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 5 * 8) & prism::kX86RflagsZf, 0ULL);  // 16B hit
          EXPECT_EQ(e.ReadU64(kDataBase + 6 * 8) & prism::kX86RflagsZf, 0ULL);  // 16B miss
        });
  }
}

// =============================================================================
// Group 4: Fused/Unfused Jcc/CMOVcc/SETcc (all 16 CCs), CALL/RET/LEAVE,
//          LOOP/LOOPE/LOOPNE/JRCXZ, REP String Ops (DF=0/1 & RCX=0)
// =============================================================================

TEST(X86IrVsJitDiffTest, ControlFlowAll16CondsLoopsAndRepStringsParity) {
  // 4a. All 16 condition codes across fused Jcc, unfused Jcc, CMOVcc, and SETcc
  //     over multiple diverse RFLAGS vectors covering O/C/Z/S/P/L/G combinations.
  {
    const std::array<uint64_t, 5> flag_vecs = {
        prism::kX86RflagsReserved1,
        prism::kX86RflagsReserved1 | prism::kX86RflagsCf | prism::kX86RflagsZf,
        prism::kX86RflagsReserved1 | prism::kX86RflagsSf | prism::kX86RflagsPf,
        prism::kX86RflagsReserved1 | prism::kX86RflagsOf | prism::kX86RflagsSf,
        prism::kX86RflagsReserved1 | prism::kX86RflagsOf | prism::kX86RflagsCf |
            prism::kX86RflagsPf,
    };

    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.MovRegImm32(X86Gpr::R11, 1U);  // CMOV true sentinel

    std::vector<std::pair<size_t, uint8_t>> rel8_patches;

    // Part I: unfused Jcc + CMOVcc + SETcc for every flag vector and all 16 CCs.
    for (size_t vi = 0U; vi < flag_vecs.size(); ++vi) {
      a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
      EmitPopfq(a);
      a.Xor(8U, X86Gpr::R8, X86Gpr::R8);  // Jcc taken bitmask
      for (uint8_t cc = 0U; cc < 16U; ++cc) {
        a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
        EmitPopfq(a);
        a.Nop();  // Break fusion between flag producer and Jcc.
        a.JccRel8(cc, 2);
        const size_t jmp_off = a.Size();
        a.JmpRel8(0);
        const size_t set_bit_start = a.Size();
        a.OrImm(8U, X86Gpr::R8, int32_t{1} << cc);
        const int8_t skip_len = static_cast<int8_t>(a.Size() - set_bit_start);
        a.EmitByte(0x90U);  // harmless landing pad avoided by patching below
        // Defer patching JmpRel8 displacement to skip exact length of `OR` + `NOP`.
        rel8_patches.emplace_back(jmp_off + 1U, static_cast<uint8_t>(skip_len + 1));

        // Re-materialize exact flags right before CMOVcc and SETcc (neither modifies flags).
        a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
        EmitPopfq(a);
        a.Xor(8U, X86Gpr::R10, X86Gpr::R10);
        a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
        EmitPopfq(a);
        a.Cmovcc(8U, cc, X86Gpr::R10, X86Gpr::R11);
        a.Setcc(cc, X86Gpr::RBX);
        a.StoreMem(1U, X86Gpr::R15, static_cast<int32_t>(vi * 32U + cc), X86Gpr::RBX);
        a.StoreMem(1U, X86Gpr::R15, static_cast<int32_t>(0x100 + vi * 32U + cc), X86Gpr::R10);
      }
      a.StoreMem(8U, X86Gpr::R15, static_cast<int32_t>(0x200 + vi * 8U), X86Gpr::R8);
    }

    // Part II: fused `CMP reg, reg; Jcc` across ALL 16 CCs with several signed/unsigned pairs.
    const std::array<std::pair<int32_t, int32_t>, 4> pairs = {{
        {5, 5},
        {-3, 7},
        {7, -3},
        {0x7FFF'FFFF, -1},
    }};
    for (size_t pi = 0U; pi < pairs.size(); ++pi) {
      a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(pairs[pi].first));
      a.MovRegImm32(X86Gpr::RDX, static_cast<uint32_t>(pairs[pi].second));
      a.Xor(8U, X86Gpr::R13, X86Gpr::R13);
      for (uint8_t cc = 0U; cc < 16U; ++cc) {
        a.Cmp(4U, X86Gpr::RAX, X86Gpr::RDX);
        a.JccRel8(cc, 2);
        const size_t jmp_off = a.Size();
        a.JmpRel8(0);
        const size_t set_bit_start = a.Size();
        a.OrImm(4U, X86Gpr::R13, int32_t{1} << cc);
        const int8_t skip_len = static_cast<int8_t>(a.Size() - set_bit_start);
        rel8_patches.emplace_back(jmp_off + 1U, static_cast<uint8_t>(skip_len));
      }
      a.StoreMem(8U, X86Gpr::R15, static_cast<int32_t>(0x300 + pi * 8U), X86Gpr::R13);
    }
    a.Hlt();

    std::vector<uint8_t> code = a.Bytes();
    for (const auto& [off, disp] : rel8_patches) {
      code[off] = disp;
    }

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, code);
          e.Boot(kCodeBase);
        },
        [&](const X86DiffEnv& e) {
          // Verify unfused Jcc, SETcc, and CMOVcc agree on all 5 flag vectors x 16 CCs.
          for (size_t vi = 0U; vi < flag_vecs.size(); ++vi) {
            const uint64_t jcc_mask = e.ReadU64(kDataBase + 0x200 + vi * 8U);
            for (uint8_t cc = 0U; cc < 16U; ++cc) {
              const uint8_t set_val = e.ReadU8(kDataBase + vi * 32U + cc);
              const uint8_t cmov_val = e.ReadU8(kDataBase + 0x100 + vi * 32U + cc);
              const uint8_t jcc_val = ((jcc_mask >> cc) & 1ULL) != 0ULL ? 1U : 0U;
              EXPECT_EQ(set_val, jcc_val) << "vi=" << vi << " cc=" << int{cc};
              EXPECT_EQ(cmov_val, jcc_val) << "vi=" << vi << " cc=" << int{cc};
            }
          }
          // Pair (5, 5) has ZF=1, CF=0, SF=0, OF=0, PF=1 (0^0 -> 0 has even parity).
          const uint64_t eq_mask = e.ReadU64(kDataBase + 0x300);
          EXPECT_NE(eq_mask & (1ULL << CC_E), 0ULL);
          EXPECT_EQ(eq_mask & (1ULL << CC_NE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_BE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_AE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_GE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_LE), 0ULL);
          // Signed overflow pair (INT_MAX, -1): diff wraps negative -> OF=1, SF=1, L=0 (G=1)!
          const uint64_t ovf_mask = e.ReadU64(kDataBase + 0x318);
          EXPECT_NE(ovf_mask & (1ULL << CC_O), 0ULL);
          EXPECT_NE(ovf_mask & (1ULL << CC_S), 0ULL);
          EXPECT_NE(ovf_mask & (1ULL << CC_G), 0ULL);
          EXPECT_EQ(ovf_mask & (1ULL << CC_L), 0ULL);
        });
  }

  // 4b. `CALL rel32`, `CALL reg`, `RET`, `RET imm16`, `LEAVE`, `LOOP`/`LOOPE`/`LOOPNE`/`JRCXZ`.
  {
    X86Asm a;
    // Main: call helper1 (rel32), then push 2 stack args and call helper2 (reg) using RET 16.
    const size_t call1_disp = a.Size() + 1U;
    a.CallRel32(0);
    a.PushImm(0x11);
    a.PushImm(0x22);
    const size_t lea_h2 = a.Size();
    a.MovRegImm64(X86Gpr::RBX, 0ULL);  // patched to kCodeBase + helper2
    a.CallReg(X86Gpr::RBX);

    // JRCXZ taken (RCX=0) and not-taken (RCX=2).
    a.Xor(8U, X86Gpr::R8, X86Gpr::R8);
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);
    a.EmitByte(0xE3U).EmitI8(4);  // JRCXZ +4
    a.AddImm(8U, X86Gpr::R8, 1);
    a.AddImm(8U, X86Gpr::R8, 10);

    a.MovRegImm32(X86Gpr::RCX, 2U);
    a.EmitByte(0xE3U).EmitI8(4);  // JRCXZ +4 (not taken)
    a.AddImm(8U, X86Gpr::R8, 100);

    // LOOP sum 1..5 -> R9 = 15.
    a.Xor(8U, X86Gpr::R9, X86Gpr::R9);
    a.MovRegImm32(X86Gpr::RCX, 5U);
    const size_t loop_top = a.Size();
    a.Add(8U, X86Gpr::R9, X86Gpr::RCX);
    const int8_t loop_rel =
        static_cast<int8_t>(static_cast<int64_t>(loop_top) - static_cast<int64_t>(a.Size() + 2U));
    a.EmitByte(0xE2U).EmitI8(loop_rel);

    // LOOPE exits early when ZF=0.
    a.MovRegImm32(X86Gpr::RCX, 5U);
    const size_t loope_top = a.Size();
    a.CmpImm(8U, X86Gpr::RCX, 3);  // ZF=1 when RCX==3, else ZF=0 -> exits after first iter!
    const int8_t loope_rel =
        static_cast<int8_t>(static_cast<int64_t>(loope_top) - static_cast<int64_t>(a.Size() + 2U));
    a.EmitByte(0xE1U).EmitI8(loope_rel);
    a.MovRegReg(8U, X86Gpr::R10, X86Gpr::RCX);  // RCX=4

    // LOOPNE exits when ZF=1 at RCX==3.
    a.MovRegImm32(X86Gpr::RCX, 5U);
    const size_t loopne_top = a.Size();
    a.CmpImm(8U, X86Gpr::RCX, 3);
    const int8_t loopne_rel =
        static_cast<int8_t>(static_cast<int64_t>(loopne_top) - static_cast<int64_t>(a.Size() + 2U));
    a.EmitByte(0xE0U).EmitI8(loopne_rel);
    a.MovRegReg(8U, X86Gpr::R11, X86Gpr::RCX);  // RCX=2
    a.Hlt();

    // helper1: standard frame + LEAVE + RET.
    const size_t helper1 = a.Size();
    a.Push(X86Gpr::RBP);
    a.MovRegReg(8U, X86Gpr::RBP, X86Gpr::RSP);
    a.SubImm(8U, X86Gpr::RSP, 0x20);
    a.MovRegImm32(X86Gpr::RAX, 0x42U);
    a.StoreMem(8U, X86Gpr::RBP, -8, X86Gpr::RAX);
    a.LoadMem(8U, X86Gpr::R12, X86Gpr::RBP, -8);
    a.Leave();
    a.Ret();

    // helper2: pops 16 bytes of caller args via `RET 16`.
    const size_t helper2 = a.Size();
    a.LoadMem(8U, X86Gpr::R13, X86Gpr::RSP, 8);
    a.LoadMem(8U, X86Gpr::R14, X86Gpr::RSP, 16);
    a.RetImm16(16U);

    std::vector<uint8_t> code = a.Bytes();
    WriteRel32(code, call1_disp, helper1);
    const uint64_t helper2_va = kCodeBase + helper2;
    std::memcpy(code.data() + lea_h2 + 2U, &helper2_va, 8U);

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, code);
          e.Boot(kCodeBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::RSP), kStackTop);
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 110ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 15ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 4ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 2ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0x42ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 0x22ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R14), 0x11ULL);
        });
  }

  // 4c. `REP MOVSB`/`MOVSQ`/`STOSQ`, `REPE CMPSB`, `REPNE SCASB` with DF=0, DF=1, RCX=0.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase + 0x500);

    // DF = 0 forward: MOVSB, MOVSQ, STOSQ.
    a.Cld();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x100);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x200);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Rep().Movs(1U);

    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x100);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x240);
    a.MovRegImm32(X86Gpr::RCX, 2U);
    a.Rep().Movs(8U);

    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x280);
    a.MovRegImm64(X86Gpr::RAX, 0xCAFE'BABE'1234'5678ULL);
    a.MovRegImm32(X86Gpr::RCX, 3U);
    a.Rep().Stos(8U);

    // DF = 1 backward: MOVSB, MOVSQ, STOSQ.
    a.Std();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x10A);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x30A);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Rep().Movs(1U);

    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x108);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x348);
    a.MovRegImm32(X86Gpr::RCX, 2U);
    a.Rep().Movs(8U);

    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x390);
    a.MovRegImm64(X86Gpr::RAX, 0x0123'4567'89AB'CDEFULL);
    a.MovRegImm32(X86Gpr::RCX, 3U);
    a.Rep().Stos(8U);

    // REPE CMPSB (DF=0 differing at offset 4) and REPNE SCASB (DF=1 finding 0x33).
    a.Cld();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x100);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x180);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Rep().Cmps(1U);
    a.StoreMem(8U, X86Gpr::R15, 0x00, X86Gpr::RCX);
    EmitPushfq(a);
    a.Pop(X86Gpr::R8);

    a.Std();
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x10A);
    a.MovRegImm32(X86Gpr::RAX, 0x33U);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Repne().Scas(1U);
    a.StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RCX);
    EmitPushfq(a);
    a.Pop(X86Gpr::R9);

    // RCX = 0 no-op must leave RSI, RDI, memory, and flags untouched.
    a.Cld();
    a.Stc();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x400);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x410);
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);
    a.Rep().Stos(8U);
    a.Rep().Cmps(1U);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          const std::vector<uint8_t> src = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                                            0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xF0, 0x0F};
          std::vector<uint8_t> alt = src;
          alt[4] = 0xEE;
          e.WriteBytes(kDataBase + 0x100, src);
          e.WriteBytes(kDataBase + 0x180, alt);
          e.WriteU64(kDataBase + 0x410, 0x1234'5678'9ABC'DEF0ULL);
        },
        [](const X86DiffEnv& e) {
          // REPE CMPSB stopped after byte index 4 -> RCX = 11 - 5 = 6.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x500), 6ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R8) & prism::kX86RflagsZf, 0ULL);
          // REPNE SCASB backward from index 10 found 0x33 at index 2 -> 9 bytes scanned, RCX = 2.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x508), 2ULL);
          EXPECT_NE(e.Gpr(X86Gpr::R9) & prism::kX86RflagsZf, 0ULL);
          // RCX = 0 STOSQ did not overwrite [0x8410].
          EXPECT_EQ(e.ReadU64(kDataBase + 0x410), 0x1234'5678'9ABC'DEF0ULL);
        });
  }
}

}  // namespace
