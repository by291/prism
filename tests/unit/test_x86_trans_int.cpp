// =============================================================================
// tests/unit/test_x86_trans_int.cpp — x86_64 ALU & Flag Liveness Translator Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "jit/backend/code_cache.hpp"
#include "jit/backend/jit_backend.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/backend/jit_trampoline.hpp"
#include "jit/frontend/x86_64/x86_flag_liveness.hpp"
#include "jit/frontend/x86_64/x86_translator_internal.hpp"
#include "jit/ir/ir_builder.hpp"
#include "jit/ir/ir_optimizer.hpp"
#include "x86_frontend_test_helpers.hpp"

namespace {

using namespace prism::test;

TEST(X86TranslatorAluTest, PartialRegsLazyCcDceShiftsMulDivBitOpsAndLockAtomics) {
  // 1. Partial-register rules & REX 8-bit SPL/BPL/SIL/DIL vs legacy AH/CH/DH/BH.
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.SetGpr(X86Gpr::RBX, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::RSI, 0xAAAA'BBBB'CCCC'DD00ULL);
    h.WriteBytes(kX86CodeBase, {
                                   0xB8, 0x78, 0x56, 0x34, 0x12,  // MOV EAX, 0x12345678
                                   0x66, 0xB8, 0xEF, 0xBE,        // MOV AX, 0xBEEF
                                   0xB0, 0x42,                    // MOV AL, 0x42
                                   0xB4, 0xAB,                    // MOV AH, 0xAB
                                   0x88, 0xE7,                    // MOV BH, AH (no REX)
                                   0x40, 0xB6, 0x99,              // REX MOV SIL, 0x99
                                   0x48, 0x0F, 0xB6, 0xCE,        // MOVZX RCX, SIL
                                   0x0F, 0xBE, 0xD7,              // MOVSX EDX, BH (0xAB -> -85)
                                   0x4D, 0x63, 0xC2,              // MOVSXD R8, R10D
                                   0x49, 0x0F, 0xC8,              // BSWAP R8
                               });
    h.SetGpr(X86Gpr::R10, 0x0000'0000'8000'0001ULL);
    h.RunAt(kX86CodeBase, 10U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x0000'0000'1234'AB42ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x1122'3344'5566'AB88ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 0xAAAA'BBBB'CCCC'DD99ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'0000'0000'0099ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0000'0000'FFFF'FFABULL);
    EXPECT_EQ(h.Gpr(X86Gpr::R8), 0x0100'0080'FFFF'FFFFULL);
  }

  // 2. Back-to-back ALU ops (`ADD -> SUB -> XOR`): dead intermediate lazy-CC writes eliminated.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Add(8, X86Gpr::RAX, X86Gpr::RBX);
    a.Sub(8, X86Gpr::RAX, X86Gpr::RCX);
    a.Xor(8, X86Gpr::RAX, X86Gpr::RDX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 10ULL);
    h.SetGpr(X86Gpr::RBX, 20ULL);
    h.SetGpr(X86Gpr::RCX, 5ULL);
    h.SetGpr(X86Gpr::RDX, 25ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsCf, 0ULL);

    uint32_t cc_op_writes = 0U;
    uint32_t cc_dst_writes = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::WRITE_CPU_U64) {
        if (inst.subop == prism::x86_slot::kCcOp) {
          ++cc_op_writes;
        } else if (inst.subop == prism::x86_slot::kCcDst) {
          ++cc_dst_writes;
        }
      }
    }
    EXPECT_EQ(cc_op_writes, 1U);
    EXPECT_EQ(cc_dst_writes, 1U);
  }

  // 3. `INC`/`DEC` preserve prior `CF`; zero-count `SHL RAX, CL` (`CL = 0` & `CL = 64`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Inc(8, X86Gpr::RAX);
    a.Dec(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetRflags(prism::kX86RflagsCf);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.SetGpr(X86Gpr::RBX, 0x8000'0000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x7FFF'FFFF'FFFF'FFFFULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsOf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsAf, 0ULL);

    // CL = 0 and CL = 64 must leave RFLAGS completely untouched.
    for (uint64_t cl : {0ULL, 64ULL}) {
      X86FrontendHarness hs;
      X86Asm sa;
      sa.ShlCl(8, X86Gpr::RAX);
      hs.WriteBytes(kX86CodeBase, sa.Bytes());
      const uint64_t sentinel_flags =
          prism::kX86RflagsCf | prism::kX86RflagsPf | prism::kX86RflagsAf | prism::kX86RflagsZf |
          prism::kX86RflagsSf | prism::kX86RflagsOf | prism::kX86RflagsReserved1;
      hs.SetRflags(sentinel_flags);
      hs.SetGpr(X86Gpr::RAX, 0x1234'5678'9ABC'DEF0ULL);
      hs.SetGpr(X86Gpr::RCX, cl);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x1234'5678'9ABC'DEF0ULL);
      EXPECT_EQ(hs.Rflags(), sentinel_flags);
    }

    // 32-bit `SHL EAX, CL` with CL = 32 zeroes upper 32 bits but preserves RFLAGS.
    {
      X86FrontendHarness hs;
      X86Asm sa;
      sa.ShlCl(4, X86Gpr::RAX);
      hs.WriteBytes(kX86CodeBase, sa.Bytes());
      const uint64_t flags = prism::kX86RflagsCf | prism::kX86RflagsSf | prism::kX86RflagsReserved1;
      hs.SetRflags(flags);
      hs.SetGpr(X86Gpr::RAX, 0xDEAD'BEEF'1234'5678ULL);
      hs.SetGpr(X86Gpr::RCX, 32ULL);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x0000'0000'1234'5678ULL);
      EXPECT_EQ(hs.Rflags(), flags);
    }

    // `RCL`/`RCR` 64-bit (`cnt = 1`, `cnt = 2`, `cnt = 63`) and `SHLD`/`SHRD`.
    {
      X86FrontendHarness hs;
      hs.WriteBytes(kX86CodeBase, {
                                      0x48,
                                      0xD1,
                                      0xD0,  // RCL RAX, 1
                                      0x48,
                                      0xD1,
                                      0xDB,  // RCR RBX, 1
                                      0x48,
                                      0x0F,
                                      0xA4,
                                      0xCE,
                                      0x04,  // SHLD RSI, RCX, 4
                                      0x48,
                                      0x0F,
                                      0xAC,
                                      0xD7,
                                      0x04,  // SHRD RDI, RDX, 4
                                  });
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RAX, 0x8000'0000'0000'0001ULL);
      hs.SetGpr(X86Gpr::RBX, 0x0000'0000'0000'0002ULL);
      hs.SetGpr(X86Gpr::RSI, 0x1234'5678'9ABC'DEF0ULL);
      hs.SetGpr(X86Gpr::RCX, 0xA000'0000'0000'0000ULL);
      hs.SetGpr(X86Gpr::RDI, 0x1234'5678'9ABC'DEF5ULL);
      hs.SetGpr(X86Gpr::RDX, 0x0000'0000'0000'000BULL);
      hs.RunAt(kX86CodeBase, 4U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x0000'0000'0000'0003ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RBX), 0x8000'0000'0000'0001ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RSI), 0x2345'6789'ABCD'EF0AULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RDI), 0xB123'4567'89AB'CDEFULL);
      EXPECT_EQ(hs.Rflags() & prism::kX86RflagsCf, 0ULL);

      // `RCL RAX, 2` (sets CF=0 from bit 62) then `RCR RBX, 63` (= 65-bit RCL 2 with CF=0).
      hs.WriteBytes(kX86CodeBase, {
                                      0x48,
                                      0xC1,
                                      0xD0,
                                      0x02,  // RCL RAX, 2
                                      0x48,
                                      0xC1,
                                      0xDB,
                                      0x3F,  // RCR RBX, 63
                                  });
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RAX, 0x8000'0000'0000'0001ULL);
      hs.SetGpr(X86Gpr::RBX, 0x4000'0000'0000'0001ULL);
      hs.RunAt(kX86CodeBase, 2U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x0000'0000'0000'0007ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RBX), 0x0000'0000'0000'0004ULL);
      EXPECT_NE(hs.Rflags() & prism::kX86RflagsCf, 0ULL);

      // `RCR RBX, 63` standalone with `CF = 1` rotates old `CF` into bit 1.
      hs.WriteBytes(kX86CodeBase, {0x48, 0xC1, 0xDB, 0x3F});  // RCR RBX, 63
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RBX, 0xC000'0000'0000'0001ULL);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RBX), 0x0000'0000'0000'0007ULL);
      EXPECT_NE(hs.Rflags() & prism::kX86RflagsCf, 0ULL);

      // `SHLD` with `CL = 0` preserves destination and all flags.
      hs.WriteBytes(kX86CodeBase, {0x48, 0x0F, 0xA5, 0xCE});  // SHLD RSI, RCX, CL
      const uint64_t keep_flags = prism::kX86RflagsCf | prism::kX86RflagsOf | prism::kX86RflagsZf |
                                  prism::kX86RflagsReserved1;
      hs.SetRflags(keep_flags);
      hs.SetGpr(X86Gpr::RSI, 0x5555'6666'7777'8888ULL);
      hs.SetGpr(X86Gpr::RCX, 0ULL);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RSI), 0x5555'6666'7777'8888ULL);
      EXPECT_EQ(hs.Rflags(), keep_flags);
    }

    // 8-bit `ADC` and `SBB` carry/borrow propagation.
    {
      X86FrontendHarness hs;
      X86Asm sa;
      sa.Adc(1, X86Gpr::RAX, X86Gpr::RBX);
      sa.Sbb(1, X86Gpr::RCX, X86Gpr::RDX);
      hs.WriteBytes(kX86CodeBase, sa.Bytes());
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RAX, 0x1100ULL | 0xFFULL);
      hs.SetGpr(X86Gpr::RBX, 0x0000ULL);
      hs.SetGpr(X86Gpr::RCX, 0x2200ULL | 0x00ULL);
      hs.SetGpr(X86Gpr::RDX, 0x0000ULL);
      hs.RunAt(kX86CodeBase, 2U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x1100ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RCX), 0x22FFULL);
      EXPECT_NE(hs.Rflags() & prism::kX86RflagsCf, 0ULL);
    }
  }

  // 4. `MUL`/`IMUL` (64x64->128) and `DIV`/`IDIV` + divide-by-zero `#DE`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Mul(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x1'0000'0000ULL);
    h.SetGpr(X86Gpr::RBX, 0x1'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 1ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsOf, 0ULL);

    // Signed IMUL 64x64->128: (-2) * (-3) = 6 (hi = 0, no overflow).
    X86Asm b;
    b.Imul(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, b.Bytes());
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-2LL));
    h.SetGpr(X86Gpr::RBX, static_cast<uint64_t>(-3LL));
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 6ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0ULL);
    EXPECT_EQ(h.Rflags() & (prism::kX86RflagsCf | prism::kX86RflagsOf), 0ULL);

    // Signed IDIV with `CQO` and divide-by-zero `#DE`.
    X86Asm c;
    c.EmitByte(0x48).EmitByte(0x99);  // CQO
    c.Idiv(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, c.Bytes());
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-17LL));
    h.SetGpr(X86Gpr::RBX, 5ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(static_cast<int64_t>(h.Gpr(X86Gpr::RAX)), -3);
    EXPECT_EQ(static_cast<int64_t>(h.Gpr(X86Gpr::RDX)), -2);

    h.SetGpr(X86Gpr::RBX, 0ULL);
    h.cpu.instret = 0ULL;
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::DE));
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);
  }

  // 5. Bit ops: `BSF`, `BSR`, `BT`, `BTS`, `BTR`, `BTC`, `POPCNT`, `TZCNT`, `LZCNT`.
  {
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, {
                                   0x48, 0x0F, 0xBC, 0xC3,        // BSF RAX, RBX
                                   0x48, 0x0F, 0xBD, 0xCB,        // BSR RCX, RBX
                                   0xF3, 0x48, 0x0F, 0xB8, 0xD3,  // POPCNT RDX, RBX
                                   0xF3, 0x48, 0x0F, 0xBC, 0xF3,  // TZCNT RSI, RBX
                                   0xF3, 0x48, 0x0F, 0xBD, 0xFB,  // LZCNT RDI, RBX
                                   0x48, 0x0F, 0xBA, 0xEB, 0x04,  // BTS RBX, 4
                                   0x48, 0x0F, 0xBA, 0xF3, 0x08,  // BTR RBX, 8
                                   0x48, 0x0F, 0xBA, 0xFB, 0x0C,  // BTC RBX, 12
                                   0x48, 0x0F, 0xBA, 0xE3, 0x04,  // BT  RBX, 4 (now 1 -> CF=1)
                               });
    h.SetGpr(X86Gpr::RBX, 0x0108ULL);                             // bits 3 and 8 set
    h.RunAt(kX86CodeBase, 9U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 3ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 8ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 2ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 3ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), 55ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x1018ULL);  // bit 3 kept, 4 set, 8 cleared, 12 toggled
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);

    // BSF with zero input preserves destination and sets ZF = 1.
    h.WriteBytes(kX86CodeBase, {0x48, 0x0F, 0xBC, 0xC3});  // BSF RAX, RBX
    h.SetGpr(X86Gpr::RAX, 0xDEAD'BEEFULL);
    h.SetGpr(X86Gpr::RBX, 0ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xDEAD'BEEFULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
  }

  // 6. `PUSH` / `POP` (including `PUSH RSP` and `POP RSP`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Push(X86Gpr::RAX);
    a.Push(X86Gpr::RSP);
    a.Pop(X86Gpr::RBX);
    a.Pop(X86Gpr::RSP);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, kX86StackTop - 0x40ULL);
    h.RunAt(kX86CodeBase, 4U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), kX86StackTop - 8ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 0x40ULL);
    EXPECT_EQ(h.ReadU64(kX86StackTop - 8ULL), kX86StackTop - 0x40ULL);
  }

  // 7. `LOCK XADD`, `LOCK CMPXCHG`, `LOCK CMPXCHG16B`, `LOCK ADD`, and invalid `LOCK`.
  {
    X86FrontendHarness h;
    h.WriteU64(kX86DataBase, 100ULL);
    X86Asm a;
    a.Lock().Xadd(8, X86Gpr::RDI, 0, X86Gpr::RSI);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.SetGpr(X86Gpr::RSI, 23ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 100ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 123ULL);

    // LOCK CMPXCHG match then mismatch.
    a.Clear();
    a.Lock().Cmpxchg(8, X86Gpr::RDI, 0, X86Gpr::RSI);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 123ULL);
    h.SetGpr(X86Gpr::RSI, 456ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 456ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 999ULL);
    h.SetGpr(X86Gpr::RSI, 789ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 456ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 456ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // LOCK CMPXCHG16B [RDI] (16-byte aligned) match and unaligned #GP(0).
    h.WriteU64(kX86DataBase, 0x1111ULL);
    h.WriteU64(kX86DataBase + 8ULL, 0x2222ULL);
    h.WriteBytes(kX86CodeBase, {0xF0, 0x48, 0x0F, 0xC7, 0x0F});  // LOCK CMPXCHG16B [RDI]
    h.SetGpr(X86Gpr::RAX, 0x1111ULL);
    h.SetGpr(X86Gpr::RDX, 0x2222ULL);
    h.SetGpr(X86Gpr::RBX, 0x3333ULL);
    h.SetGpr(X86Gpr::RCX, 0x4444ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x3333ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 8ULL), 0x4444ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RDI, kX86DataBase + 8ULL);  // Unaligned 16B -> #GP(0)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    // LOCK CMPXCHG8B [RDI] match and mismatch.
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0x2222'2222'1111'1111ULL);
    h.WriteBytes(kX86CodeBase, {0xF0, 0x0F, 0xC7, 0x0F});  // LOCK CMPXCHG8B [RDI]
    h.SetRflags(prism::kX86RflagsCf | prism::kX86RflagsSf);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'0000'1111'1111ULL);
    h.SetGpr(X86Gpr::RDX, 0xFFFF'0000'2222'2222ULL);
    h.SetGpr(X86Gpr::RBX, 0x3333'3333ULL);
    h.SetGpr(X86Gpr::RCX, 0x4444'4444ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x4444'4444'3333'3333ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xFFFF'0000'1111'1111ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0xFFFF'0000'2222'2222ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsSf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x0ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x4444'4444'3333'3333ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x0000'0000'3333'3333ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0000'0000'4444'4444ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // LOCK CMPXCHG8B on a present read-only page must raise #PF(P|W) with RAX/RDX/RFLAGS intact.
    ASSERT_TRUE(h.bus.WritePhys(0x32000ULL + 8ULL, 8U, (1ULL << 0) | (1ULL << 5) | (1ULL << 7)));
    h.mmu.FlushPagedTlb();
    const uint64_t ro_va = 0x20'0000ULL + kX86DataBase;
    const uint64_t pre_flags =
        prism::kX86RflagsCf | prism::kX86RflagsSf | prism::kX86RflagsReserved1;
    h.SetRflags(pre_flags);
    h.SetGpr(X86Gpr::RDI, ro_va);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'0000'1111'1111ULL);
    h.SetGpr(X86Gpr::RDX, 0xFFFF'0000'2222'2222ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::PF));
    EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0x3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xFFFF'0000'1111'1111ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0xFFFF'0000'2222'2222ULL);
    EXPECT_EQ(h.Rflags(), pre_flags);

    // 8/16-bit ADC/SBB targeting a present read-only page must leave RFLAGS untouched on #PF(P|W).
    h.WriteU64(kX86DataBase, 0x00FFULL);
    h.SetGpr(X86Gpr::RDI, ro_va);
    h.SetGpr(X86Gpr::RAX, 0x0001ULL);
    const uint64_t adc_pre_flags = prism::kX86RflagsCf | prism::kX86RflagsOf | prism::kX86RflagsSf |
                                   prism::kX86RflagsReserved1;
    h.SetRflags(adc_pre_flags);
    h.WriteBytes(kX86CodeBase, {0x10, 0x07});  // ADC byte ptr [RDI], AL (0xFF + 1 + CF -> CF/ZF)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::PF));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0x3U);
    EXPECT_EQ(h.Rflags(), adc_pre_flags);

    h.WriteBytes(kX86CodeBase, {0x66, 0x19, 0x07});  // SBB word ptr [RDI], AX
    h.SetRflags(adc_pre_flags);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::PF));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0x3U);
    EXPECT_EQ(h.Rflags(), adc_pre_flags);

    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    // LOCK ADD, LOCK INC (preserves CF), and LOCK BTS on memory.
    h.WriteU64(kX86DataBase, 10ULL);
    h.WriteBytes(kX86CodeBase, {0xF0, 0x48, 0x01, 0x37,                // LOCK ADD [RDI], RSI
                                0xF0, 0x48, 0xFF, 0x07,                // LOCK INC [RDI]
                                0xF0, 0x48, 0x0F, 0xBA, 0x2F, 0x05});  // LOCK BTS [RDI], 5
    h.SetGpr(X86Gpr::RSI, 5ULL);
    h.SetRflags(prism::kX86RflagsCf);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 48ULL);          // 10 + 5 + 1 = 16, | (1 << 5) = 48
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsCf, 0ULL);  // bit 5 was previously 0

    // LOCK on register-only ADD must raise #UD.
    a.Clear();
    a.Lock().Add(8, X86Gpr::RAX, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));
  }
}

TEST(X86TranslatorAluTest, LazyCcFusionMatchesArchitecturalEvalCond) {
  auto check_op = [](prism::X86CcOp cc_op, uint64_t a, uint64_t b, uint64_t res,
                     std::initializer_list<uint8_t> ccs) {
    prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();
    for (uint8_t cc : ccs) {
      prism::IrBuilder builder(kX86CodeBase);
      builder.SetGpr0IsZero(false);
      prism::X86TransCtx ctx{builder,      helpers,           prism::X86TbSpecFlags{},
                             kX86CodeBase, kX86CodeBase + 1U, 0U};
      const prism::IrTemp ta = builder.EmitConst(a);
      const prism::IrTemp tb = builder.EmitConst(b);
      const prism::IrTemp td = builder.EmitConst(res);
      ctx.SetLazyCc(cc_op, td, ta, tb);

      prism::X86FusedCond fused{};
      ASSERT_TRUE(ctx.TryFuseCond(cc, fused))
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc);
      const prism::IrTemp bit = builder.EmitSetCond(fused.cond, fused.lhs, fused.rhs);
      builder.EmitWriteGpr(0U, bit);
      builder.EmitExitDirect(0U, kX86CodeBase + 1U, 1U);

      prism::IrBlock blk = builder.TakeBlock();
      EXPECT_TRUE(prism::VerifyIr(blk));

      prism::CpuState cpu{};
      prism::RunIrBlock(blk, cpu, {});

      prism::CpuState oracle{};
      prism::X86CcOpSlot(oracle) = static_cast<uint64_t>(cc_op);
      prism::X86CcDst(oracle) = res;
      prism::X86CcSrc(oracle) = a;
      prism::X86CcSrc2(oracle) = b;
      prism::X86Rflags(oracle) = prism::kX86DefaultRflags;
      EXPECT_EQ(cpu.gpr[0], prism::EvaluateX86Cond(cc, oracle) ? 1ULL : 0ULL)
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc) << " a=" << a
          << " b=" << b;
    }
  };

  const std::array<uint64_t, 4> vals = {0ULL, 1ULL, 0x7FFF'FFFF'FFFF'FFFFULL,
                                        0xFFFF'FFFF'FFFF'FFFFULL};
  for (uint64_t a : vals) {
    for (uint64_t b : vals) {
      check_op(prism::X86CcOp::SUB64, a, b, a - b, {2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15});
      check_op(prism::X86CcOp::LOGIC64, a, b, a & b, {0, 1, 2, 3, 4, 5, 8, 9});
      check_op(prism::X86CcOp::ADD64, a, b, a + b, {4, 5, 8, 9});
    }
  }
}

TEST(X86TranslatorAluTest, PageBoundaryStraddleAndSsStackCanonicalFault) {
  // 1. Stop before a page-crossing instruction unless `spec.straddle == true`.
  {
    X86FrontendHarness h;
    // Place `NOP` at 0x1FFD, then `MOV EAX, 0x12345678` (5 bytes: 0x1FFE..0x2002), then `NOP`.
    h.WriteBytes(0x1FFDULL, {0x90, 0xB8, 0x78, 0x56, 0x34, 0x12, 0x90});
    const prism::IrBlock blk = h.RunAt(0x1FFDULL);
    EXPECT_EQ(blk.guest_insn_count, 1U);
    EXPECT_EQ(h.cpu.pc, 0x1FFEULL);

    prism::X86TbSpecFlags straddle =
        h.sysregs.CaptureSpecFlags(h.cpu, /*is_straddle=*/true, /*allow_pcrel=*/false, 0U);
    const prism::IrBlock sblk = h.RunAt(0x1FFEULL, 0U, &straddle);
    EXPECT_EQ(sblk.guest_insn_count, 1U);
    EXPECT_EQ(h.cpu.pc, 0x2003ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x1234'5678ULL);
  }

  // 2. Non-canonical `RSP` on `PUSH` and `[RBP - 4]` raises `#SS(0)` (vector 12, err = 0),
  //    while non-canonical `[RAX]` raises `#GP(0)` (vector 13, err = 0).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Push(X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    // `RSP - 8` lands on `0x0000'8000'0000'0000` (non-canonical).
    h.SetGpr(X86Gpr::RSP, 0x0000'8000'0000'0008ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::SS));
    EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), 0x0000'8000'0000'0008ULL);

    // Canonical hole crossing on `PUSH` (`RSP - 8 = 0x0000'7FFF'FFFF'FFFC`).
    h.SetGpr(X86Gpr::RSP, 0x0000'8000'0000'0004ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::SS));

    // Canonical hole crossing on `[RBP - 4]` (starts at 0x0000'7FFF'FFFF'FFFC, 8-byte load).
    a.Clear();
    a.LoadMem(8, X86Gpr::RAX, X86Gpr::RBP, -4);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RBP, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::SS));

    // Non-SS `[RAX]` raises `#GP(0)`.
    a.Clear();
    a.LoadMem(8, X86Gpr::RCX, X86Gpr::RAX, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
  }

  // 3. `FS:` / `GS:` segment bases + `0x67` 32-bit address-size truncation + `LEA` ignores seg.
  {
    X86FrontendHarness h;
    h.WriteU64(kX86DataBase + 0x20ULL, 0xCAFE'BABE'DEAD'BEEFULL);
    prism::X86FsBase(h.cpu) = kX86DataBase;
    // 64 67 48 8B 00  -> MOV RAX, FS:[EAX] (EAX wraps upper 32 bits before adding FS_BASE)
    h.WriteBytes(kX86CodeBase, {0x64, 0x67, 0x48, 0x8B, 0x00});
    h.SetGpr(X86Gpr::RAX, 0xFFFF'0000'0000'0020ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xCAFE'BABE'DEAD'BEEFULL);

    // `LEA RBX, FS:[RCX + 0x10]` must ignore `FS_BASE`.
    h.WriteBytes(kX86CodeBase, {0x64, 0x48, 0x8D, 0x59, 0x10});
    h.SetGpr(X86Gpr::RCX, 0x200ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x210ULL);
  }

  // 4. `POP [RSP + 8]` evaluates destination using post-increment `RSP`.
  {
    X86FrontendHarness h;
    h.WriteU64(kX86StackTop, 0xABCD'1234'5678'9EF0ULL);
    h.WriteBytes(kX86CodeBase, {0x8F, 0x44, 0x24, 0x08});  // POP qword ptr [RSP + 8]
    h.SetGpr(X86Gpr::RSP, kX86StackTop);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop + 8ULL);
    EXPECT_EQ(h.ReadU64(kX86StackTop + 16ULL), 0xABCD'1234'5678'9EF0ULL);
  }
}

TEST(X86TranslatorAluTest, SsSlowPathMemFlagsMinimalLazyCcFlushAndPureFlagHelpers) {
  auto run_jit_block = [](X86FrontendHarness& h, const prism::IrBlock& raw_blk) {
    prism::IrBlock opt = raw_blk;
    prism::OptimizeIr(opt);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;

    auto tramp_res = prism::GetSharedHostTrampoline();
    ASSERT_TRUE(tramp_res.IsOk()) << tramp_res.GetStatus().Message();
    const prism::JitTrampoline& tramp = *tramp_res.Value();

    auto cache_res = prism::CodeCache::Create(64U * 1024U);
    ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
    prism::CodeCache cache = std::move(cache_res).Value();

    auto backend_res = prism::CreateHostJitBackend(tramp, h.helpers.SlowPathHelpers());
    ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
    auto tb_res = backend_res.Value()->Compile(opt, cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

    h.cpu.exec_budget = 64;
    h.cpu.slice_start_budget = 64;
    h.cpu.trap_pending = false;
    h.cpu.debug_exit_pending = false;
    h.cpu.pending_trap = {};
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    ASSERT_TRUE(tramp.Enter(h.cpu, tb_res.Value().entry).IsOk());
  };

  // 1. Stack loads/stores emit zero inline canonical-check branches/traps and tag
  //    `IrInst::imm` with `kX86MemFlagSsSeg` (while non-SS accesses tag `0`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Push(X86Gpr::RAX);
    a.Pop(X86Gpr::RBX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RSP, 8);
    a.StoreMem(8U, X86Gpr::RBP, -8, X86Gpr::RBX);
    a.LoadMem(8U, X86Gpr::R8, X86Gpr::RDX, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RBP, kX86StackTop);
    h.SetGpr(X86Gpr::RDX, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 5U);

    uint32_t ss_mem_ops = 0U;
    uint32_t ds_mem_ops = 0U;
    for (const auto& inst : blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::BRANCH_COND);
      EXPECT_NE(inst.op, prism::IrOp::EXIT_TRAP);
      if (inst.op == prism::IrOp::GUEST_LOAD || inst.op == prism::IrOp::GUEST_STORE) {
        if (inst.imm == prism::kX86MemFlagSsSeg) {
          ++ss_mem_ops;
        } else {
          EXPECT_EQ(inst.imm, 0ULL);
          ++ds_mem_ops;
        }
      }
    }
    EXPECT_EQ(ss_mem_ops, 4U);
    EXPECT_EQ(ds_mem_ops, 1U);
  }

  // 2. `#SS(0)` on non-canonical and canonical-hole-straddling stack loads/stores
  //    in BOTH `ir-interp` and native host `jit`, while non-SS raises `#GP(0)`.
  struct FaultCase {
    std::vector<uint8_t> code;
    uint64_t rsp;
    uint64_t rdx;
    prism::X86Exception expected_vec;
  };
  auto make_mov_load_rsp = []() {
    X86Asm a;
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 0);
    return a.Bytes();
  };
  auto make_mov_store_rsp = []() {
    X86Asm a;
    a.StoreMem(8U, X86Gpr::RSP, 0, X86Gpr::RAX);
    return a.Bytes();
  };
  auto make_push_rax = []() {
    X86Asm a;
    a.Push(X86Gpr::RAX);
    return a.Bytes();
  };
  auto make_mov_load_rdx = []() {
    X86Asm a;
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RDX, 0);
    return a.Bytes();
  };

  const std::vector<FaultCase> cases = {
      {make_mov_load_rsp(), 0x0000'8000'0000'0000ULL, 0ULL, prism::X86Exception::SS},
      {make_mov_store_rsp(), 0x0000'8000'0000'0000ULL, 0ULL, prism::X86Exception::SS},
      {make_push_rax(), 0x0000'8000'0000'0008ULL, 0ULL, prism::X86Exception::SS},
      {make_mov_load_rsp(), 0x0000'7FFF'FFFF'FFFCULL, 0ULL, prism::X86Exception::SS},
      {make_mov_store_rsp(), 0x0000'7FFF'FFFF'FFFCULL, 0ULL, prism::X86Exception::SS},
      {make_mov_load_rdx(), kX86StackTop, 0x0000'8000'0000'0000ULL, prism::X86Exception::GP},
  };
  for (size_t idx = 0U; idx < cases.size(); ++idx) {
    const FaultCase& fc = cases[idx];
    // `ir-interp`:
    {
      X86FrontendHarness h;
      h.WriteBytes(kX86CodeBase, fc.code);
      h.SetGpr(X86Gpr::RSP, fc.rsp);
      h.SetGpr(X86Gpr::RDX, fc.rdx);
      h.RunAt(kX86CodeBase, 1U);
      ASSERT_TRUE(h.cpu.trap_pending) << "ir-interp case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
                static_cast<uint8_t>(fc.expected_vec))
          << "ir-interp case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    }
    // Native host `jit`:
    {
      X86FrontendHarness h;
      h.WriteBytes(kX86CodeBase, fc.code);
      h.SetGpr(X86Gpr::RSP, fc.rsp);
      h.SetGpr(X86Gpr::RDX, fc.rdx);
      const prism::IrBlock blk =
          h.translator.TranslateBlock(h.cpu, h.sysregs, h.mmu, kX86CodeBase, nullptr, 1U, false);
      run_jit_block(h, blk);
      ASSERT_TRUE(h.cpu.trap_pending) << "jit case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
                static_cast<uint8_t>(fc.expected_vec))
          << "jit case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    }
  }

  // 3. `FlushLazyCc` minimal slot emission:
  //    LOGIC -> 2 (`kCcOp`, `kCcDst`), ADD/SUB -> 3 (`kCcOp`, `kCcDst`, `kCcSrc`),
  //    INC/DEC -> 3 (`kCcOp`, `kCcDst`, `kCcSrc2`), SHL/SHR/SAR -> all 4 slots.
  auto collect_cc_slots = [](const prism::IrBlock& blk) {
    std::array<uint32_t, 4> counts{};
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::WRITE_CPU_U64 && inst.subop < 4U) {
        ++counts[inst.subop];
      }
    }
    return counts;
  };

  // LOGIC (`XOR`): 2 stores (`kCcOp`, `kCcDst`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Xor(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(collect_cc_slots(blk), (std::array<uint32_t, 4>{1U, 1U, 0U, 0U}));
  }

  // ADD & SUB: 3 stores (`kCcOp`, `kCcDst`, `kCcSrc`).
  for (bool is_sub : {false, true}) {
    X86FrontendHarness h;
    X86Asm a;
    if (is_sub) {
      a.Sub(8U, X86Gpr::RAX, X86Gpr::RBX);
    } else {
      a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    }
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(collect_cc_slots(blk), (std::array<uint32_t, 4>{1U, 1U, 1U, 0U}));
  }

  // INC & DEC: 3 stores (`kCcOp`, `kCcDst`, `kCcSrc2`; `kCcSrc` skipped).
  for (bool is_dec : {false, true}) {
    X86FrontendHarness h;
    X86Asm a;
    if (is_dec) {
      a.Dec(8U, X86Gpr::RAX);
    } else {
      a.Inc(8U, X86Gpr::RAX);
    }
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(collect_cc_slots(blk), (std::array<uint32_t, 4>{1U, 1U, 0U, 1U}));
  }

  // SHL / SHR / SAR: all 4 stores (`kCcOp`, `kCcDst`, `kCcSrc`, `kCcSrc2`) + exact flags
  // across memory barrier and `PRESERVES_GPR` flag helper calls (`SETcc` + `PUSHFQ`).
  {
    struct ShiftCase {
      std::vector<uint8_t> op_bytes;
      uint64_t init_rax;
      uint64_t expected_rax;
      bool expect_cf;
      bool expect_of;
    };
    const std::vector<ShiftCase> shifts = {
        // SHL RAX, 1 (`0x8000...0001 -> 0x0000...0002`, CF=1, OF=1 because MSB changed 1->0)
        {{0x48, 0xD1, 0xE0}, 0x8000'0000'0000'0001ULL, 0x0000'0000'0000'0002ULL, true, true},
        // SHR RAX, 1 (`0x8000...0001 -> 0x4000...0000`, CF=1, OF=1 because original MSB=1)
        {{0x48, 0xD1, 0xE8}, 0x8000'0000'0000'0001ULL, 0x4000'0000'0000'0000ULL, true, true},
        // SAR RAX, 4 (`0x8000...0008 -> 0xF800...0000`, bit 3 = 1 -> CF=1, OF=0)
        {{0x48, 0xC1, 0xF8, 0x04}, 0x8000'0000'0000'0008ULL, 0xF800'0000'0000'0000ULL, true, false},
    };
    for (const ShiftCase& sc : shifts) {
      X86FrontendHarness h;
      X86Asm a;
      for (uint8_t b : sc.op_bytes) {
        a.EmitByte(b);
      }
      a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);  // Memory barrier flushes lazy CC!
      a.Setcc(0x2U, X86Gpr::RBX);                  // SETB BL (calls `eval_cond` PRESERVES_GPR)
      a.EmitByte(0x9CU);                           // PUSHFQ (calls `compute_rflags` PRESERVES_GPR)
      a.Pop(X86Gpr::RDX);
      h.WriteBytes(kX86CodeBase, a.Bytes());
      h.WriteU64(0x18000ULL, 0x1122'3344'5566'7788ULL);
      h.SetGpr(X86Gpr::RAX, sc.init_rax);
      h.SetGpr(X86Gpr::RBX, 0ULL);
      h.SetGpr(X86Gpr::RDI, 0x18000ULL);

      // Poison `kCcSrc` and `kCcSrc2` beforehand to prove all 4 slots are written.
      prism::X86CcSrc(h.cpu) = 0xDEAD'BEEFULL;
      prism::X86CcSrc2(h.cpu) = 0xDEAD'BEEFULL;

      const prism::IrBlock blk = h.RunAt(kX86CodeBase, 5U);
      // 4 stores from shift flush (`kCcOp` also gets a 0-store from `PUSHFQ` materialization).
      const auto counts = collect_cc_slots(blk);
      EXPECT_GE(counts[prism::x86_slot::kCcOp], 1U);
      EXPECT_EQ(counts[prism::x86_slot::kCcDst], 1U);
      EXPECT_EQ(counts[prism::x86_slot::kCcSrc], 1U);
      EXPECT_EQ(counts[prism::x86_slot::kCcSrc2], 1U);
      EXPECT_EQ(h.Gpr(X86Gpr::RAX), sc.expected_rax);
      EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x1122'3344'5566'7788ULL);
      EXPECT_EQ(h.Gpr(X86Gpr::RBX), sc.expect_cf ? 1ULL : 0ULL);
      EXPECT_EQ((h.Gpr(X86Gpr::RDX) & prism::kX86RflagsCf) != 0ULL, sc.expect_cf);
      EXPECT_EQ((h.Gpr(X86Gpr::RDX) & prism::kX86RflagsOf) != 0ULL, sc.expect_of);

      // Also execute the same block on host JIT after `OptimizeIr` to verify `PRESERVES_GPR`.
      X86FrontendHarness hj;
      hj.WriteBytes(kX86CodeBase, a.Bytes());
      hj.WriteU64(0x18000ULL, 0x1122'3344'5566'7788ULL);
      hj.SetGpr(X86Gpr::RAX, sc.init_rax);
      hj.SetGpr(X86Gpr::RBX, 0ULL);
      hj.SetGpr(X86Gpr::RDI, 0x18000ULL);
      prism::X86CcSrc(hj.cpu) = 0xDEAD'BEEFULL;
      prism::X86CcSrc2(hj.cpu) = 0xDEAD'BEEFULL;
      const prism::IrBlock jit_blk = hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu,
                                                                  kX86CodeBase, nullptr, 5U, false);
      run_jit_block(hj, jit_blk);
      EXPECT_FALSE(hj.cpu.trap_pending);
      EXPECT_EQ(hj.Gpr(X86Gpr::RAX), h.Gpr(X86Gpr::RAX));
      EXPECT_EQ(hj.Gpr(X86Gpr::RBX), h.Gpr(X86Gpr::RBX));
      EXPECT_EQ(hj.Gpr(X86Gpr::RCX), h.Gpr(X86Gpr::RCX));
      EXPECT_EQ(hj.Gpr(X86Gpr::RDX), h.Gpr(X86Gpr::RDX));
    }
  }
}

TEST(X86FlagLivenessTest, ClassifyAndBackwardDataflowInvariants) {
  using namespace prism::X86FlagMask;

  // 1. Condition-code flag masks for all 16 x86 condition codes.
  EXPECT_EQ(prism::X86CondFlagMask(0U), kOf);
  EXPECT_EQ(prism::X86CondFlagMask(1U), kOf);
  EXPECT_EQ(prism::X86CondFlagMask(2U), kCf);
  EXPECT_EQ(prism::X86CondFlagMask(3U), kCf);
  EXPECT_EQ(prism::X86CondFlagMask(4U), kZf);
  EXPECT_EQ(prism::X86CondFlagMask(5U), kZf);
  EXPECT_EQ(prism::X86CondFlagMask(6U), static_cast<uint8_t>(kCf | kZf));
  EXPECT_EQ(prism::X86CondFlagMask(7U), static_cast<uint8_t>(kCf | kZf));
  EXPECT_EQ(prism::X86CondFlagMask(8U), kSf);
  EXPECT_EQ(prism::X86CondFlagMask(9U), kSf);
  EXPECT_EQ(prism::X86CondFlagMask(10U), kPf);
  EXPECT_EQ(prism::X86CondFlagMask(11U), kPf);
  EXPECT_EQ(prism::X86CondFlagMask(12U), static_cast<uint8_t>(kSf | kOf));
  EXPECT_EQ(prism::X86CondFlagMask(13U), static_cast<uint8_t>(kSf | kOf));
  EXPECT_EQ(prism::X86CondFlagMask(14U), static_cast<uint8_t>(kZf | kSf | kOf));
  EXPECT_EQ(prism::X86CondFlagMask(15U), static_cast<uint8_t>(kZf | kSf | kOf));

  // 2. Non-barrier reg-reg / non-faulting classifications.
  {
    const auto lea = Decode({0x48, 0x8D, 0x40, 0x10});  // lea rax, [rax+0x10]
    ASSERT_TRUE(lea.is_mem);
    const auto eff = prism::ClassifyX86InsnFlags(lea);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, 0U);
  }
  {
    const auto mb_nop = Decode({0x0F, 0x1F, 0x00});  // nop dword ptr [rax]
    const auto eff = prism::ClassifyX86InsnFlags(mb_nop);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, 0U);
  }
  {
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, kAllArith);
  }
  {
    X86Asm a;
    a.Adc(8U, X86Gpr::RAX, X86Gpr::RBX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, kCf);
    EXPECT_EQ(eff.def_mask, kAllArith);
  }
  {
    X86Asm a;
    a.Inc(8U, X86Gpr::RAX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, static_cast<uint8_t>(kAllArith & ~kCf));
  }
  {
    X86Asm a;
    a.ImulRegReg(8U, X86Gpr::RAX, X86Gpr::RBX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, static_cast<uint8_t>(kCf | kOf));
  }
  {
    const auto bsf = Decode({0x48, 0x0F, 0xBC, 0xC3});  // bsf rax, rbx
    const auto eff = prism::ClassifyX86InsnFlags(bsf);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, kZf);
  }
  {
    const auto bt = Decode({0x48, 0x0F, 0xA3, 0xD8});  // bt rax, rbx
    const auto eff = prism::ClassifyX86InsnFlags(bt);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, kCf);
  }
  {
    X86Asm a;
    a.ShlImm(8U, X86Gpr::RAX, 1U);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes())).def_mask, kAllArith);
    a.Clear();
    a.ShlImm(8U, X86Gpr::RAX, 0U);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes())).def_mask, 0U);
    a.Clear();
    a.ShlCl(8U, X86Gpr::RAX);
    const auto cl_eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(cl_eff.is_barrier);
    EXPECT_EQ(cl_eff.def_mask, 0U);
  }
  {
    const auto rol1 = Decode({0x48, 0xD1, 0xC0});        // rol rax, 1
    const auto rol3 = Decode({0x48, 0xC1, 0xC0, 0x03});  // rol rax, 3
    const auto rol0 = Decode({0x48, 0xC1, 0xC0, 0x00});  // rol rax, 0
    const auto rol_cl = Decode({0x48, 0xD3, 0xC0});      // rol rax, cl
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol1).def_mask, static_cast<uint8_t>(kCf | kOf));
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol3).def_mask, kCf);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol0).def_mask, 0U);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol_cl).def_mask, 0U);
  }

  // 3. Strict trap-exact barrier classification for memory, stack, moffs, LOCK,
  //    DIV, control flow, system, and FP/SIMD instructions.
  const std::vector<std::vector<uint8_t>> barrier_insns = {
      {0x48, 0x01, 0x18},                                            // add [rax], rbx
      {0x48, 0x8B, 0x03},                                            // mov rax, [rbx]
      {0x48, 0xA1, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},  // mov rax, moffs64
      {0x48, 0xA3, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},  // mov moffs64, rax
      {0xF0, 0x48, 0x01, 0x18},                                      // lock add [rax], rbx
      {0x50},                                                        // push rax
      {0x58},                                                        // pop rax
      {0xC9},                                                        // leave
      {0x9C},                                                        // pushfq
      {0x9D},                                                        // popfq
      {0x48, 0xF7, 0xF3},                                            // div rbx
      {0x48, 0xF7, 0xFB},                                            // idiv rbx
      {0x74, 0x05},                                                  // je +5
      {0xEB, 0x05},                                                  // jmp +5
      {0xC3},                                                        // ret
      {0xA4},                                                        // movsb
      {0xAA},                                                        // stosb
      {0x0F, 0x05},                                                  // syscall
      {0x0F, 0x0B},                                                  // ud2
      {0x0F, 0x94, 0x00},                                            // sete byte ptr [rax]
      {0x48, 0x0F, 0x44, 0x03},                                      // cmove rax, [rbx]
      {0x0F, 0xAE, 0x00},                                            // fxsave [rax]
      {0x66, 0x0F, 0xEF, 0xC0},  // pxor xmm0, xmm0 (can #NM/#UD)
  };
  for (size_t i = 0U; i < barrier_insns.size(); ++i) {
    const auto d = DecodeVec(barrier_insns[i]);
    EXPECT_TRUE(prism::ClassifyX86InsnFlags(d).is_barrier) << "barrier case " << i;
  }

  // 4. Multi-instruction backward liveness sweep.
  {
    std::vector<X86DecodedInsn> block;
    // I0: add rax, rbx    (def = 0x3F) -> live_after = kCf (only CF needed by I2 via I1)
    // I1: inc rcx         (def = 0x3E) -> live_after = kCf | kZf (CF for I2, ZF for I3? No, I2
    // kills) Let's trace: I0: add rax, rbx    -> live_after = 0x00 (I1 kills 0x3E, I2 uses kZf
    // only, I3 kills 0x3F) I1: inc rcx         -> live_after = kZf I2: sete dl         ->
    // live_after = 0x00 I3: add r8, r9      -> live_after = kAllArith (barrier I4) I4: mov r10,
    // [rsi]  -> live_after = kAllArith (block end)
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.Inc(8U, X86Gpr::RCX);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.Setcc(4U, X86Gpr::RDX);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.Add(8U, X86Gpr::R8, X86Gpr::R9);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.LoadMem(8U, X86Gpr::R10, X86Gpr::RSI, 0);
    block.push_back(DecodeVec(a.Bytes()));

    std::vector<uint8_t> live_after;
    prism::ComputeX86BlockFlagLiveness(block, live_after);
    ASSERT_EQ(live_after.size(), 5U);
    EXPECT_EQ(live_after[0], 0U);
    EXPECT_EQ(live_after[1], kZf);
    EXPECT_EQ(live_after[2], 0U);
    EXPECT_EQ(live_after[3], kAllArith);
    EXPECT_EQ(live_after[4], kAllArith);
  }
}

TEST(X86FlagLivenessTest, DeadFlagIrElisionFastIncDecClShiftAndPrecisePageFaultRflags) {
  auto run_jit_block = [](X86FrontendHarness& h, const prism::IrBlock& raw_blk) {
    prism::IrBlock opt = raw_blk;
    prism::OptimizeIr(opt);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;

    auto tramp_res = prism::GetSharedHostTrampoline();
    ASSERT_TRUE(tramp_res.IsOk()) << tramp_res.GetStatus().Message();
    const prism::JitTrampoline& tramp = *tramp_res.Value();

    auto cache_res = prism::CodeCache::Create(64U * 1024U);
    ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
    prism::CodeCache cache = std::move(cache_res).Value();

    auto backend_res = prism::CreateHostJitBackend(tramp, h.helpers.SlowPathHelpers());
    ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
    auto tb_res = backend_res.Value()->Compile(opt, cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

    h.cpu.exec_budget = 64;
    h.cpu.slice_start_budget = 64;
    h.cpu.trap_pending = false;
    h.cpu.debug_exit_pending = false;
    h.cpu.pending_trap = {};
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    ASSERT_TRUE(tramp.Enter(h.cpu, tb_res.Value().entry).IsOk());
  };

  // 1. Dead-flag IR elision: `add + imul + popcnt + bsf + ror + inc + xor` emits
  //    ZERO `CALL_HELPER` (`compute_rflags`/`eval_cond`) and ONLY the final
  //    `xor`'s 2 `WRITE_CPU_U64(kCcOp/kCcDst)` stores at TB exit.
  {
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.ImulRegReg(8U, X86Gpr::RCX, X86Gpr::RDX);
    // popcnt r8, r9 (`F3 4D 0F B8 C1`)
    a.EmitByte(0xF3U).EmitByte(0x4DU).EmitByte(0x0FU).EmitByte(0xB8U).EmitByte(0xC1U);
    // bsf r10, r11 (`4D 0F BC D3`)
    a.EmitByte(0x4DU).EmitByte(0x0FU).EmitByte(0xBCU).EmitByte(0xD3U);
    // ror r12, 3 (`49 C1 CC 03`)
    a.EmitByte(0x49U).EmitByte(0xC1U).EmitByte(0xCCU).EmitByte(0x03U);
    a.Inc(8U, X86Gpr::R13);
    a.Xor(8U, X86Gpr::R14, X86Gpr::R14);

    auto init_state = [&](X86FrontendHarness& h) {
      h.WriteBytes(kX86CodeBase, a.Bytes());
      h.SetGpr(X86Gpr::RAX, 10ULL);
      h.SetGpr(X86Gpr::RBX, 25ULL);
      h.SetGpr(X86Gpr::RCX, 7ULL);
      h.SetGpr(X86Gpr::RDX, 6ULL);
      h.SetGpr(X86Gpr::R9, 0x0F0F'0000'0000'0003ULL);   // popcnt = 10
      h.SetGpr(X86Gpr::R11, 0x0000'0000'0000'0040ULL);  // bsf = 6
      h.SetGpr(X86Gpr::R12, 0x0000'0000'0000'0028ULL);  // ror 3 = 5
      h.SetGpr(X86Gpr::R13, 99ULL);
      h.SetGpr(X86Gpr::R14, 0xDEAD'BEEFULL);
    };

    X86FrontendHarness hi;
    init_state(hi);
    const prism::IrBlock blk = hi.RunAt(kX86CodeBase, 7U);

    uint32_t helper_calls = 0U;
    uint32_t cc_writes = 0U;
    uint32_t rflags_writes = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        ++helper_calls;
      } else if (inst.op == prism::IrOp::WRITE_CPU_U64) {
        if (inst.subop < 4U) {
          ++cc_writes;
        } else if (inst.subop == prism::x86_slot::kRflags) {
          ++rflags_writes;
        }
      }
    }
    EXPECT_EQ(helper_calls, 0U);
    EXPECT_EQ(rflags_writes, 0U);
    EXPECT_EQ(cc_writes, 2U);  // Final `xor r14, r14` (`kCcOp`, `kCcDst`) only.

    EXPECT_EQ(hi.Gpr(X86Gpr::RAX), 35ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::RCX), 42ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R8), 10ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R10), 6ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R12), 5ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R13), 100ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R14), 0ULL);
    EXPECT_NE(prism::MaterializeRflags(hi.cpu) & prism::kX86RflagsZf, 0ULL);

    X86FrontendHarness hj;
    init_state(hj);
    const prism::IrBlock jblk =
        hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu, kX86CodeBase, nullptr, 7U, false);
    run_jit_block(hj, jblk);
    EXPECT_EQ(hj.Gpr(X86Gpr::RAX), hi.Gpr(X86Gpr::RAX));
    EXPECT_EQ(hj.Gpr(X86Gpr::RCX), hi.Gpr(X86Gpr::RCX));
    EXPECT_EQ(hj.Gpr(X86Gpr::R8), hi.Gpr(X86Gpr::R8));
    EXPECT_EQ(hj.Gpr(X86Gpr::R10), hi.Gpr(X86Gpr::R10));
    EXPECT_EQ(hj.Gpr(X86Gpr::R12), hi.Gpr(X86Gpr::R12));
    EXPECT_EQ(hj.Gpr(X86Gpr::R13), hi.Gpr(X86Gpr::R13));
    EXPECT_EQ(hj.Gpr(X86Gpr::R14), hi.Gpr(X86Gpr::R14));
    EXPECT_EQ(prism::MaterializeRflags(hj.cpu), prism::MaterializeRflags(hi.cpu));
  }

  // 2. Fast `INC` without `EmitReadCf()` when `CF` is dead, and preserved `CF`
  //    through `INC` when `ADC` consumes `CF` afterwards.
  {
    X86Asm a;
    a.Inc(8U, X86Gpr::RAX);
    a.Setcc(4U, X86Gpr::RBX);  // SETZ BL (uses ZF only, CF is dead!)
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);

    for (uint64_t init_rax : {~uint64_t{0}, 0ULL}) {
      X86FrontendHarness h;
      h.WriteBytes(kX86CodeBase, a.Bytes());
      h.SetGpr(X86Gpr::RAX, init_rax);
      h.SetGpr(X86Gpr::RBX, 0ULL);
      const prism::IrBlock blk = h.RunAt(kX86CodeBase, 3U);
      for (const auto& inst : blk.insts) {
        EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
      }
      EXPECT_EQ(h.Gpr(X86Gpr::RBX), (init_rax == ~uint64_t{0}) ? 1ULL : 0ULL);
    }

    // `CF` live across `INC`: `add rax, rbx; inc rcx; adc rdx, r8`
    a.Clear();
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);  // wraps -> CF = 1
    a.Inc(8U, X86Gpr::RCX);               // must preserve CF = 1!
    a.Adc(8U, X86Gpr::RDX, X86Gpr::R8);   // rdx = 10 + 20 + 1 = 31
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, ~uint64_t{0});
    h.SetGpr(X86Gpr::RBX, 1ULL);
    h.SetGpr(X86Gpr::RCX, 41ULL);
    h.SetGpr(X86Gpr::RDX, 10ULL);
    h.SetGpr(X86Gpr::R8, 20ULL);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 42ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 31ULL);
  }

  // 3. Variable `CL` shift with `count == 0` must NOT kill prior live flags.
  {
    X86Asm a;
    a.Stc();                   // CF = 1
    a.ShlCl(8U, X86Gpr::RAX);  // if CL == 0, CF must stay 1!
    a.Setcc(2U, X86Gpr::RBX);  // SETC BL
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);

    for (uint8_t cl : {uint8_t{0}, uint8_t{1}}) {
      X86FrontendHarness hi;
      hi.WriteBytes(kX86CodeBase, a.Bytes());
      hi.SetGpr(X86Gpr::RAX, 0ULL);
      hi.SetGpr(X86Gpr::RCX, cl);
      hi.SetGpr(X86Gpr::RBX, 0ULL);
      hi.RunAt(kX86CodeBase, 4U);
      EXPECT_EQ(hi.Gpr(X86Gpr::RBX), (cl == 0U) ? 1ULL : 0ULL);

      X86FrontendHarness hj;
      hj.WriteBytes(kX86CodeBase, a.Bytes());
      hj.SetGpr(X86Gpr::RAX, 0ULL);
      hj.SetGpr(X86Gpr::RCX, cl);
      hj.SetGpr(X86Gpr::RBX, 0ULL);
      const prism::IrBlock jblk = hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu,
                                                               kX86CodeBase, nullptr, 4U, false);
      run_jit_block(hj, jblk);
      EXPECT_EQ(hj.Gpr(X86Gpr::RBX), hi.Gpr(X86Gpr::RBX));
    }
  }

  // 4. Precise `#PF` RFLAGS preservation: an ALU op before a faulting memory
  //    load MUST commit exact `RFLAGS` even when another ALU op follows the load
  //    in the same TB.
  {
    auto setup_paged_harness = [](X86FrontendHarness& h) {
      constexpr prism::Addr kPml4 = 0x20000ULL;
      constexpr prism::Addr kPdpt = 0x21000ULL;
      constexpr prism::Addr kPd = 0x22000ULL;
      constexpr prism::Addr kPt = 0x23000ULL;
      constexpr uint64_t kPteFlags =
          (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 5) | (uint64_t{1} << 6);
      h.WriteU64(kPml4, kPdpt | kPteFlags);
      h.WriteU64(kPdpt, kPd | kPteFlags);
      h.WriteU64(kPd, kPt | kPteFlags);
      // Identity-map only pages `0x1000` (code) and `0x7000` (stack); leave `0x200000` unmapped.
      h.WriteU64(kPt + (kX86CodeBase >> 12) * 8ULL, kX86CodeBase | kPteFlags);
      h.WriteU64(kPt + ((kX86StackTop & ~prism::kPageMask) >> 12) * 8ULL,
                 (kX86StackTop & ~prism::kPageMask) | kPteFlags);
      ASSERT_TRUE(h.sysregs.WriteCr3(kPml4).ok);
      ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Pae).ok);
      ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Pe | prism::kX86Cr0Pg).ok);
      h.mmu.FlushAllTlb();
      h.mmu.SyncActiveTlb(h.cpu, h.sysregs);

      X86Asm a;
      a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);  // 0x7FFF... + 1 -> SF=1, OF=1, AF=1, PF=1, CF=0, ZF=0
      a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RSI, 0);  // #PF at 0x200000!
      a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);         // Dead-flag overwrite AFTER the faulting load
      h.WriteBytes(kX86CodeBase, a.Bytes());

      h.SetGpr(X86Gpr::RAX, 0x7FFF'FFFF'FFFF'FFFFULL);
      h.SetGpr(X86Gpr::RBX, 1ULL);
      h.SetGpr(X86Gpr::RSI, 0x0020'0000ULL);
      prism::X86Rflags(h.cpu) =
          prism::kX86DefaultRflags | prism::kX86RflagsCf | prism::kX86RflagsZf;
      prism::X86CcOpSlot(h.cpu) = static_cast<uint64_t>(prism::X86CcOp::EFLAGS);
    };

    const uint64_t expected_arith =
        prism::kX86RflagsSf | prism::kX86RflagsOf | prism::kX86RflagsAf | prism::kX86RflagsPf;

    // `ir-interp`:
    {
      X86FrontendHarness hi;
      setup_paged_harness(hi);
      hi.RunAt(kX86CodeBase, 3U);
      ASSERT_TRUE(hi.cpu.trap_pending);
      EXPECT_EQ(prism::UnpackX86TrapVector(hi.cpu.pending_trap.code),
                static_cast<uint8_t>(prism::X86Exception::PF));
      EXPECT_EQ(hi.cpu.pending_trap.tval, 0x0020'0000ULL);
      const uint64_t rflags = prism::MaterializeRflags(hi.cpu);
      EXPECT_EQ(rflags & prism::kX86RflagsArithMask, expected_arith);
    }
    // Native host `jit`:
    {
      X86FrontendHarness hj;
      setup_paged_harness(hj);
      const prism::IrBlock jblk = hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu,
                                                               kX86CodeBase, nullptr, 3U, false);
      run_jit_block(hj, jblk);
      ASSERT_TRUE(hj.cpu.trap_pending);
      EXPECT_EQ(prism::UnpackX86TrapVector(hj.cpu.pending_trap.code),
                static_cast<uint8_t>(prism::X86Exception::PF));
      EXPECT_EQ(hj.cpu.pending_trap.tval, 0x0020'0000ULL);
      const uint64_t rflags = prism::MaterializeRflags(hj.cpu);
      EXPECT_EQ(rflags & prism::kX86RflagsArithMask, expected_arith);
    }
  }
}

TEST(X86TranslatorAluTest, ExtendedTryFuseCondExhaustiveAcrossAllWidthsIrAndJit) {
  auto width_mask = [](uint8_t sz) -> uint64_t {
    return (sz == 8U) ? ~uint64_t{0} : ((uint64_t{1} << (static_cast<unsigned>(sz) * 8U)) - 1ULL);
  };
  auto corner_vals = [](uint8_t sz) -> std::vector<uint64_t> {
    const unsigned bits = static_cast<unsigned>(sz) * 8U;
    const uint64_t mask = (sz == 8U) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1ULL);
    const uint64_t sign = uint64_t{1} << (bits - 1U);
    return {
        0ULL,
        1ULL,
        2ULL,
        static_cast<uint64_t>(-1LL) & mask,
        static_cast<uint64_t>(-2LL) & mask,
        sign,                  // INT_MIN
        (sign + 1ULL) & mask,  // INT_MIN + 1
        (sign - 1ULL) & mask,  // INT_MAX
        (sign - 2ULL) & mask,  // INT_MAX - 1
    };
  };

  auto verify_fused = [](prism::X86CcOp cc_op, uint64_t dst, uint64_t src, uint64_t src2,
                         std::initializer_list<uint8_t> ccs) {
    prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();
    prism::CpuState oracle{};
    prism::X86CcOpSlot(oracle) = static_cast<uint64_t>(cc_op);
    prism::X86CcDst(oracle) = dst;
    prism::X86CcSrc(oracle) = src;
    prism::X86CcSrc2(oracle) = src2;
    prism::X86Rflags(oracle) = prism::kX86DefaultRflags;

    for (uint8_t cc : ccs) {
      prism::IrBuilder builder(kX86CodeBase);
      builder.SetGpr0IsZero(false);
      prism::X86TransCtx ctx{builder,      helpers,           prism::X86TbSpecFlags{},
                             kX86CodeBase, kX86CodeBase + 1U, 0U};
      ctx.SetLazyCc(cc_op, builder.EmitConst(dst), builder.EmitConst(src), builder.EmitConst(src2));

      prism::X86FusedCond fused{};
      ASSERT_TRUE(ctx.TryFuseCond(cc, fused))
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc);
      const prism::IrTemp bit = builder.EmitSetCond(fused.cond, fused.lhs, fused.rhs);
      builder.EmitWriteGpr(0U, bit);
      builder.EmitExitDirect(0U, kX86CodeBase + 1U, 1U);

      prism::IrBlock blk = builder.TakeBlock();
      ASSERT_TRUE(prism::VerifyIr(blk));
      for (const auto& inst : blk.insts) {
        EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
      }

      prism::CpuState cpu{};
      prism::RunIrBlock(blk, cpu, {});
      EXPECT_EQ(cpu.gpr[0], prism::EvaluateX86Cond(cc, oracle) ? 1ULL : 0ULL)
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc) << " dst=" << dst
          << " src=" << src << " src2=" << src2;
    }
  };

  const std::initializer_list<uint8_t> kAllNonParity = {0, 1, 2, 3,  4,  5,  6,
                                                        7, 8, 9, 12, 13, 14, 15};
  const std::initializer_list<uint8_t> kShiftCcs = {4, 5, 8, 9};

  for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
    const uint64_t mask = width_mask(sz);
    const std::vector<uint64_t> vals = corner_vals(sz);

    // INC & DEC across all 4 widths, all corner values, both CF=0 and CF=1, all 14 CCs.
    for (uint64_t a : vals) {
      for (uint64_t cf : {0ULL, 1ULL}) {
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::INC8, sz), (a + 1ULL) & mask, a, cf,
                     kAllNonParity);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::DEC8, sz), (a - 1ULL) & mask, a, cf,
                     kAllNonParity);
      }
    }

    // ADD, SUB, LOGIC across all 4 widths and all corner-value pairs, all 14 CCs.
    for (uint64_t a : vals) {
      for (uint64_t b : vals) {
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::ADD8, sz), (a + b) & mask, a, b,
                     kAllNonParity);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SUB8, sz), (a - b) & mask, a, b,
                     kAllNonParity);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::LOGIC8, sz), (a & b) & mask, a, b,
                     kAllNonParity);
      }
    }

    // SHL, SHR, SAR (immediate non-zero counts) across all 4 widths, E/NE/S/NS.
    const unsigned bits = static_cast<unsigned>(sz) * 8U;
    for (uint64_t a : vals) {
      for (uint64_t cnt : {1ULL, 3ULL, static_cast<uint64_t>(bits - 1U)}) {
        const uint64_t shl_res = (a << cnt) & mask;
        const uint64_t shr_res = (a >> cnt) & mask;
        const int64_t sa = static_cast<int64_t>(a << (64U - bits)) >> (64U - bits);
        const uint64_t sar_res = static_cast<uint64_t>(sa >> cnt) & mask;
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SHL8, sz), shl_res, a, cnt, kShiftCcs);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SHR8, sz), shr_res, a, cnt, kShiftCcs);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SAR8, sz), sar_res, a, cnt, kShiftCcs);
      }
    }
  }

  // End-to-end `ir-interp` vs native host `jit` verification of fused `INC`/`DEC`/`ADD`/`SUB`/`SHL`
  // + `Jcc` with ZERO `CALL_HELPER` in the emitted TB.
  auto run_jit = [](X86FrontendHarness& h, const prism::IrBlock& raw_blk) {
    prism::IrBlock opt = raw_blk;
    prism::OptimizeIr(opt);
    ASSERT_TRUE(prism::VerifyIr(opt));
    auto tramp_res = prism::GetSharedHostTrampoline();
    ASSERT_TRUE(tramp_res.IsOk());
    auto cache_res = prism::CodeCache::Create(64U * 1024U);
    ASSERT_TRUE(cache_res.IsOk());
    prism::CodeCache cache = std::move(cache_res).Value();
    auto backend_res = prism::CreateHostJitBackend(*tramp_res.Value(), h.helpers.SlowPathHelpers());
    ASSERT_TRUE(backend_res.IsOk());
    auto tb_res = backend_res.Value()->Compile(opt, cache);
    ASSERT_TRUE(tb_res.IsOk());
    h.cpu.exec_budget = 64;
    h.cpu.slice_start_budget = 64;
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    ASSERT_TRUE(tramp_res.Value()->Enter(h.cpu, tb_res.Value().entry).IsOk());
  };

  struct FusedBranchCase {
    std::vector<uint8_t> code;
    uint64_t rax;
    uint64_t rbx;
    bool expect_taken;
  };
  auto make_inc_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);  // Establishes known CF=0 so INC's EmitReadCf fuses.
    a.Inc(8U, X86Gpr::RAX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_dec_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);  // Establishes known CF=0 so DEC's EmitReadCf fuses.
    a.Dec(8U, X86Gpr::RAX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_add_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_sub_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Sub(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_shl_jcc = [](uint8_t cc) {
    X86Asm a;
    a.ShlImm(8U, X86Gpr::RAX, 1U);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };

  const std::vector<FusedBranchCase> branch_cases = {
      {make_inc_jcc(0U), 0x7FFF'FFFF'FFFF'FFFFULL, 0ULL, true},  // INC INT64_MAX -> JO taken
      {make_inc_jcc(12U), 0x7FFF'FFFF'FFFF'FFFFULL, 0ULL,
       false},                                        // INC INT64_MAX -> JL not taken (SF=1,OF=1)
      {make_inc_jcc(14U), ~uint64_t{0}, 0ULL, true},  // INC -1 -> 0 -> JLE taken (ZF=1)
      {make_dec_jcc(0U), 0x8000'0000'0000'0000ULL, 0ULL, true},  // DEC INT64_MIN -> JO taken
      {make_dec_jcc(12U), 0x8000'0000'0000'0000ULL, 0ULL,
       true},                                  // DEC INT64_MIN -> JL taken (SF=0,OF=1)
      {make_dec_jcc(15U), 1ULL, 0ULL, false},  // DEC 1 -> 0 -> JG not taken
      {make_dec_jcc(15U), 2ULL, 0ULL, true},   // DEC 2 -> 1 -> JG taken
      {make_add_jcc(0U), 0x7FFF'FFFF'FFFF'FFFFULL, 1ULL, true},  // ADD overflow -> JO taken
      {make_add_jcc(2U), 0xFFFF'FFFF'FFFF'FFFFULL, 1ULL, true},  // ADD wrap -> JB taken
      {make_add_jcc(12U), 0x7FFF'FFFF'FFFF'FFFFULL, 1ULL,
       false},                                                   // ADD INT64_MAX+1 -> JL not taken
      {make_add_jcc(14U), 0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, true},  // JLE taken
      {make_sub_jcc(0U), 0x8000'0000'0000'0000ULL, 1ULL, true},  // SUB INT64_MIN-1 -> JO taken
      {make_shl_jcc(4U), 0x8000'0000'0000'0000ULL, 0ULL, true},  // SHL 1 -> 0 -> JE taken
      {make_shl_jcc(8U), 0x4000'0000'0000'0000ULL, 0ULL, true},  // SHL 1 -> sign bit -> JS taken
  };

  for (size_t idx = 0U; idx < branch_cases.size(); ++idx) {
    const FusedBranchCase& bc = branch_cases[idx];
    const prism::Addr expected_pc =
        kX86CodeBase + bc.code.size() + (bc.expect_taken ? 16ULL : 0ULL);

    X86FrontendHarness hi;
    hi.WriteBytes(kX86CodeBase, bc.code);
    hi.SetGpr(X86Gpr::RAX, bc.rax);
    hi.SetGpr(X86Gpr::RBX, bc.rbx);
    const prism::IrBlock blk = hi.RunAt(kX86CodeBase, 3U);
    for (const auto& inst : blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER) << "branch case " << idx;
    }
    EXPECT_EQ(hi.cpu.pc, expected_pc) << "ir-interp branch case " << idx;

    X86FrontendHarness hj;
    hj.WriteBytes(kX86CodeBase, bc.code);
    hj.SetGpr(X86Gpr::RAX, bc.rax);
    hj.SetGpr(X86Gpr::RBX, bc.rbx);
    const prism::IrBlock jblk =
        hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu, kX86CodeBase, nullptr, 3U, false);
    run_jit(hj, jblk);
    EXPECT_EQ(hj.cpu.pc, expected_pc) << "jit branch case " << idx;
    EXPECT_EQ(prism::MaterializeRflags(hj.cpu), prism::MaterializeRflags(hi.cpu))
        << "flags mismatch on branch case " << idx;
  }

  // Standalone TB-entry `inc rax; jle +16` preserves incoming `CF = 1` across
  // TB exit while still fusing `jle` inline (exactly 1 helper call for `EmitReadCf`).
  {
    X86Asm a;
    a.Inc(8U, X86Gpr::RAX);
    a.JccRel8(14U, 16);
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, ~uint64_t{0});
    prism::X86Rflags(h.cpu) = prism::kX86DefaultRflags | prism::kX86RflagsCf;
    prism::X86CcOpSlot(h.cpu) = static_cast<uint64_t>(prism::X86CcOp::EFLAGS);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    uint32_t helper_calls = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        ++helper_calls;
      }
    }
    EXPECT_EQ(helper_calls, 1U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + a.Size() + 16ULL);
    EXPECT_NE(prism::MaterializeRflags(h.cpu) & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(prism::MaterializeRflags(h.cpu) & prism::kX86RflagsZf, 0ULL);
  }
}

}  // namespace
