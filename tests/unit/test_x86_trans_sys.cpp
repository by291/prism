// =============================================================================
// tests/unit/test_x86_trans_sys.cpp — x86_64 Control & System Translator Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

#include "core/arch/x86_64/x86_trap.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/io_port_space.hpp"
#include "x86_frontend_test_helpers.hpp"

namespace {

using namespace prism::test;

class TestIoPortDev final : public prism::IoPortDevice {
 public:
  uint32_t ReadPort(uint16_t offset, uint8_t size) override {
    if (offset >= regs.size()) {
      return 0U;
    }
    uint32_t val = 0U;
    for (uint8_t i = 0U; i < size && (offset + i) < regs.size(); ++i) {
      val |= static_cast<uint32_t>(regs[offset + i]) << (i * 8U);
    }
    return val;
  }

  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
    last_write_offset = offset;
    last_write_size = size;
    last_write_val = value;
    for (uint8_t i = 0U; i < size && (offset + i) < regs.size(); ++i) {
      regs[offset + i] = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
    }
  }

  void Reset() override { regs.fill(0U); }

  std::array<uint8_t, 8> regs{};
  uint16_t last_write_offset = 0U;
  uint8_t last_write_size = 0U;
  uint32_t last_write_val = 0U;
};

TEST(X86TranslatorCtrlSysTest, FusedJccCmovSetccCallRetRepStringsAndSysOps) {
  auto set_user_page = [](X86FrontendHarness& h, bool user) {
    constexpr prism::Addr kPml4 = 0x30000ULL;
    constexpr prism::Addr kPdpt = 0x31000ULL;
    constexpr prism::Addr kPd = 0x32000ULL;
    constexpr uint64_t kU = 1ULL << 2;
    const uint64_t u_bit = user ? kU : 0ULL;
    ASSERT_TRUE(
        h.bus.WritePhys(kPml4, 8U, (kPdpt | (1ULL << 0) | (1ULL << 1) | (1ULL << 5)) | u_bit));
    ASSERT_TRUE(
        h.bus.WritePhys(kPdpt, 8U, (kPd | (1ULL << 0) | (1ULL << 1) | (1ULL << 5)) | u_bit));
    constexpr uint64_t kPdFlags =
        (1ULL << 0) | (1ULL << 1) | (1ULL << 5) | (1ULL << 6) | (1ULL << 7);
    ASSERT_TRUE(h.bus.WritePhys(kPd, 8U, kPdFlags | u_bit));
    h.mmu.FlushPagedTlb();
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
  };

  // 1. `CMP RAX, RBX; JGE target` fuses into inline `BRANCH_COND` with ZERO `CALL_HELPER`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Cmp(8, X86Gpr::RAX, X86Gpr::RBX);
    a.JccRel32(0xDU, 0x20);  // JGE +0x20
    const std::vector<uint8_t> code = a.Bytes();
    const prism::Addr fallthrough = kX86CodeBase + code.size();
    const prism::Addr target = fallthrough + 0x20ULL;
    h.WriteBytes(kX86CodeBase, code);

    // Signed taken: -1 >= -5.
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-1LL));
    h.SetGpr(X86Gpr::RBX, static_cast<uint64_t>(-5LL));
    const prism::IrBlock blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, target);
    EXPECT_EQ(blk.guest_insn_count, 2U);

    uint32_t call_helpers = 0U;
    uint32_t branch_conds = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        ++call_helpers;
      } else if (inst.op == prism::IrOp::BRANCH_COND) {
        ++branch_conds;
      }
    }
    EXPECT_EQ(call_helpers, 0U);
    EXPECT_EQ(branch_conds, 1U);

    // Signed not-taken: -5 >= 1 is false.
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-5LL));
    h.SetGpr(X86Gpr::RBX, 1ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, fallthrough);
  }

  // 2. `JMP`, `JRCXZ`, `LOOP`/`LOOPE`/`LOOPNE`, `CALL`/`RET`/`RET imm16`/`LEAVE`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.JmpRel8(0x10);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL + 0x10ULL);

    a.Clear();
    a.JmpReg(X86Gpr::R9);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::R9, kX86CodeBase + 0x80ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 0x80ULL);

    // JRCXZ taken (RCX == 0) and not-taken (RCX == 1).
    h.WriteBytes(kX86CodeBase, {0xE3, 0x0C});  // JRCXZ +12
    h.SetGpr(X86Gpr::RCX, 0ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 14ULL);
    h.SetGpr(X86Gpr::RCX, 1ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    // LOOP / LOOPE / LOOPNE.
    h.WriteBytes(kX86CodeBase, {0xE2, 0x08});  // LOOP +8
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 10ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    h.WriteBytes(kX86CodeBase, {0xE1, 0x08});  // LOOPE +8
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.SetRflags(prism::kX86RflagsZf);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 10ULL);
    h.SetRflags(0ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    h.WriteBytes(kX86CodeBase, {0xE0, 0x08});  // LOOPNE +8
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.SetRflags(0ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 10ULL);
    h.SetRflags(prism::kX86RflagsZf);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    // CALL rel32, CALL r64, LEAVE, RET, RET imm16.
    a.Clear();
    a.CallRel32(0x40);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSP, kX86StackTop);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 5ULL + 0x40ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 8ULL);
    EXPECT_EQ(h.ReadU64(kX86StackTop - 8ULL), kX86CodeBase + 5ULL);

    a.Clear();
    a.Leave();
    a.RetImm16(0x10);
    h.WriteBytes(kX86CodeBase + 0x45ULL, a.Bytes());
    h.WriteU64(kX86StackTop - 0x20ULL, 0xCAFE'BABEULL);           // saved RBP
    h.WriteU64(kX86StackTop - 0x18ULL, kX86CodeBase + 0x100ULL);  // return RIP
    h.SetGpr(X86Gpr::RBP, kX86StackTop - 0x20ULL);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 0x40ULL);
    h.RunAt(kX86CodeBase + 0x45ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBP), 0xCAFE'BABEULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 0x18ULL + 8ULL + 0x10ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 0x100ULL);

    // Non-canonical `RET` target must raise `#GP(0)` leaving `RSP` untouched.
    a.Clear();
    a.Ret();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.WriteU64(kX86StackTop - 8ULL, 0x0000'8000'0000'0000ULL);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 8ULL);
  }

  // 3. `CMOVcc` (including 32-bit zero-extension when FALSE) and `SETcc` (reg + mem).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Cmp(8, X86Gpr::RAX, X86Gpr::RBX);
    a.Cmovcc(4, 0x4U, X86Gpr::RCX, X86Gpr::RDX);        // CMOVE ECX, EDX (false -> still zero-ext!)
    a.Cmovcc(8, 0x5U, X86Gpr::R8, X86Gpr::RDX);         // CMOVNE R8, RDX (true)
    a.Setcc(0x5U, X86Gpr::RSI);                         // SETNE SIL
    a.EmitByte(0x0FU).EmitByte(0x95U).EmitByte(0x07U);  // SETNE byte ptr [RDI]
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.WriteU64(kX86DataBase, 0ULL);
    h.SetGpr(X86Gpr::RAX, 10ULL);
    h.SetGpr(X86Gpr::RBX, 20ULL);
    h.SetGpr(X86Gpr::RCX, 0xDEAD'BEEF'1234'5678ULL);
    h.SetGpr(X86Gpr::RDX, 0xAAAA'BBBB'CCCC'DDDDULL);
    h.SetGpr(X86Gpr::R8, 0ULL);
    h.SetGpr(X86Gpr::RSI, 0xFFFF'FFFF'FFFF'FF00ULL);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 5U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'0000'1234'5678ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::R8), 0xAAAA'BBBB'CCCC'DDDDULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 0xFFFF'FFFF'FFFF'FF01ULL);
    EXPECT_EQ(h.ReadU32(kX86DataBase), 1U);
    for (const auto& inst : blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
    }
  }

  // 4. Flag ops: `CLC`/`STC`/`CMC`/`CLD`/`STD`/`LAHF`/`SAHF`/`PUSHF`/`POPF`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Stc().Cmc().Stc().Std();
    a.EmitByte(0x9FU);  // LAHF
    a.EmitByte(0x9CU);  // PUSHFQ
    a.Cld().Clc();
    a.EmitByte(0x9DU);  // POPFQ
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetRflags(0ULL);
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.RunAt(kX86CodeBase, 9U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsDf, 0ULL);
    EXPECT_NE((h.Gpr(X86Gpr::RAX) >> 8) & prism::kX86RflagsCf, 0ULL);

    // SAHF restores SF/ZF/AF/PF/CF from AH without clobbering OF.
    h.WriteBytes(kX86CodeBase, {0x9EU});  // SAHF
    h.SetRflags(prism::kX86RflagsOf);
    h.SetGpr(X86Gpr::RAX, (prism::kX86RflagsZf | prism::kX86RflagsCf) << 8);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsOf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);

    // Ring 3 `POPFQ` cannot elevate `IOPL` or change `IF` when `CPL > IOPL`.
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.SetRflags(prism::kX86RflagsReserved1);
    h.WriteU64(kX86StackTop - 8ULL,
               prism::kX86RflagsIoplMask | prism::kX86RflagsIf | prism::kX86RflagsCf);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.WriteBytes(kX86CodeBase, {0x9DU});  // POPFQ
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsIoplMask, 0ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsIf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
  }

  // 5. String ops: `REP MOVSB`, `REP STOSQ`, `REPE CMPSB`, `REPNE SCASB` (DF=0 & DF=1), `LODSB`,
  //    plus mid-loop `stop_requested` yield without double-counting `instret`.
  {
    X86FrontendHarness h;
    const prism::Addr src_buf = kX86DataBase;
    const prism::Addr dst_buf = kX86DataBase + 0x100ULL;
    h.WriteBytes(src_buf, {'P', 'R', 'I', 'S', 'M', '!'});

    // REP MOVSB forward (DF=0).
    X86Asm a;
    a.Cld().Rep().Movs(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf);
    h.SetGpr(X86Gpr::RDI, dst_buf);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), src_buf + 6ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), dst_buf + 6ULL);
    EXPECT_EQ(std::memcmp(h.bus.DramHostPtr(dst_buf, 6U), "PRISM!", 6U), 0);

    // REP MOVSB backward (DF=1).
    const prism::Addr dst_rev = kX86DataBase + 0x200ULL;
    a.Clear();
    a.Std().Rep().Movs(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf + 5ULL);
    h.SetGpr(X86Gpr::RDI, dst_rev + 5ULL);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(std::memcmp(h.bus.DramHostPtr(dst_rev, 6U), "PRISM!", 6U), 0);

    // REP STOSQ forward (DF=0) and backward (DF=1).
    const prism::Addr stos_buf = kX86DataBase + 0x300ULL;
    a.Clear();
    a.Cld().Rep().Stos(8);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::RDI, stos_buf);
    h.SetGpr(X86Gpr::RCX, 3ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.ReadU64(stos_buf), 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.ReadU64(stos_buf + 8ULL), 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.ReadU64(stos_buf + 16ULL), 0x1122'3344'5566'7788ULL);

    a.Clear();
    a.Std().Rep().Stos(8);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0xDEAD'BEEF'CAFE'BABEULL);
    h.SetGpr(X86Gpr::RDI, stos_buf + 16ULL);
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.ReadU64(stos_buf + 16ULL), 0xDEAD'BEEF'CAFE'BABEULL);
    EXPECT_EQ(h.ReadU64(stos_buf + 8ULL), 0xDEAD'BEEF'CAFE'BABEULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), stos_buf);

    // REPE CMPSB stops on mismatch (index 3: 'S' vs 'X').
    h.WriteBytes(dst_buf, {'P', 'R', 'I', 'X', 'M', '!'});
    a.Clear();
    a.Cld().Rep().Cmps(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf);
    h.SetGpr(X86Gpr::RDI, dst_buf);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 2ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), src_buf + 4ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // REPNE SCASB forward & backward finds 'M' at offset 4.
    a.Clear();
    a.Cld().Repne().Scas(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 'M');
    h.SetGpr(X86Gpr::RDI, src_buf);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    a.Clear();
    a.Std().Repne().Scas(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 'R');
    h.SetGpr(X86Gpr::RDI, src_buf + 5ULL);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // Mid-loop `stop_requested` yield on `REP MOVSB`: rewinds `pc` with no double `instret`.
    std::atomic<bool> stop{true};
    h.env.stop_requested = &stop;
    a.Clear();
    a.Nop().Rep().Movs(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf);
    h.SetGpr(X86Gpr::RDI, dst_buf);
    h.SetGpr(X86Gpr::RCX, 4ULL);
    h.cpu.instret = 0ULL;
    h.RunAt(kX86CodeBase, 2U);
    h.env.stop_requested = nullptr;
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 1ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 3ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);
  }

  // 6. `RDFSBASE`/`RDGSBASE`/`WRFSBASE`/`WRGSBASE` (inline when enabled; `#UD` when disabled).
  {
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, {
                                   0xF3, 0x48, 0x0F, 0xAE, 0xD0,  // WRFSBASE RAX
                                   0xF3, 0x48, 0x0F, 0xAE, 0xDB,  // WRGSBASE RBX
                                   0xF3, 0x48, 0x0F, 0xAE, 0xC1,  // RDFSBASE RCX
                                   0xF3, 0x0F, 0xAE, 0xCA,        // RDGSBASE EDX (32-bit zext)
                               });
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Fsgsbase).ok);
    h.SetGpr(X86Gpr::RAX, 0x0000'1234'5678'9ABCULL);
    h.SetGpr(X86Gpr::RBX, 0x0000'0001'AABB'CCDDULL);
    h.SetGpr(X86Gpr::RDX, 0xFFFF'FFFF'FFFF'FFFFULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 4U);
    EXPECT_EQ(prism::X86FsBase(h.cpu), 0x0000'1234'5678'9ABCULL);
    EXPECT_EQ(prism::X86GsBase(h.cpu), 0x0000'0001'AABB'CCDDULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'1234'5678'9ABCULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0000'0000'AABB'CCDDULL);
    // On the 64-bit write path, the only `CALL_HELPER` instructions are the cold
    // non-canonical `#GP(0)` trap exits; `RDFSBASE`/`RDGSBASE` emit zero calls.
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        EXPECT_EQ(inst.imm, reinterpret_cast<uint64_t>(h.helpers.trap));
      }
    }
    const prism::IrBlock rd_blk = h.RunAt(kX86CodeBase + 10ULL, 2U);
    for (const auto& inst : rd_blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
    }

    // Non-canonical `WRFSBASE` raises `#GP(0)` without mutating `FS_BASE`.
    h.SetGpr(X86Gpr::RAX, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_EQ(prism::X86FsBase(h.cpu), 0x0000'1234'5678'9ABCULL);

    // Disabled `CR4.FSGSBASE` raises `#UD`.
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Fsgsbase).ok);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));
  }

  // 7. `SWAPGS`, `STAC`/`CLAC` (O(1) SoftTLB bank toggle), `IN`/`OUT`/`INS`/`OUTS`.
  {
    X86FrontendHarness h;
    TestIoPortDev io_dev;
    prism::IoPortSpace io_space;
    ASSERT_TRUE(io_space.RegisterPortRange(0x80U, 8U, &io_dev).IsOk());
    h.env.io_ports = &io_space;

    // SWAPGS.
    uint32_t msr_chg = 0U;
    ASSERT_TRUE(
        h.sysregs.WriteMsr(prism::kX86MsrKernelGsBase, 0xFFFF'8000'0000'1000ULL, h.cpu, msr_chg));
    prism::X86GsBase(h.cpu) = 0x0000'0000'0000'2000ULL;
    X86Asm a;
    a.Swapgs();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(prism::X86GsBase(h.cpu), 0xFFFF'8000'0000'1000ULL);
    EXPECT_EQ(h.sysregs.KernelGsBase(), 0x0000'0000'0000'2000ULL);

    // STAC / CLAC toggle `RFLAGS.AC` and `SoftTlb` bank in O(1) without flushing entries.
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Smap).ok);
    h.SetRflags(prism::kX86RflagsReserved1);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL);
    // Warm one slot in `SUPERVISOR` so we can verify STAC/CLAC doesn't flush it.
    uint64_t dummy = 0ULL;
    ASSERT_TRUE(h.mmu.Load(h.cpu, h.sysregs, kX86DataBase, prism::MemWidth::U64, dummy));
    const prism::SoftTlbEntry* sup_entries = h.tlb.Data(prism::TlbBank::KERNEL);
    const size_t tlb_idx = (kX86DataBase >> prism::kPageShift) & prism::SoftTlb::kIndexMask;
    EXPECT_EQ(sup_entries[tlb_idx].read_tag, kX86DataBase & ~prism::kPageMask);

    // Multi-instruction sequence `STAC; MOV RAX, [RDI]; CLAC`: `STAC` terminates its
    // TB with `exec_budget == 0` so the subsequent TB reloads the switched `tlb_ptr`.
    h.WriteU64(kX86DataBase + 0x40ULL, 0x0123'4567'89AB'CDEFULL);
    a.Clear();
    a.Stac();
    a.LoadMem(8, X86Gpr::RAX, X86Gpr::RDI, 0);
    a.Clac();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, kX86DataBase + 0x40ULL);
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.cpu.exec_budget = 100;
    const prism::IrBlock stac_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(stac_blk.guest_insn_count, 1U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 3ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL_USER_ACCESS);
    EXPECT_EQ(h.cpu.tlb_ptr, h.tlb.Data(prism::TlbBank::KERNEL_USER_ACCESS));
    EXPECT_EQ(sup_entries[tlb_idx].read_tag, kX86DataBase & ~prism::kPageMask);

    h.cpu.exec_budget = 100;
    const prism::IrBlock load_clac_blk = h.RunAt(kX86CodeBase + 3ULL);
    EXPECT_EQ(load_clac_blk.guest_insn_count, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x0123'4567'89AB'CDEFULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL);
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // `POPFQ` at CPL 0 flipping `AC` under `CR4.SMAP` syncs `SoftTlb` bank, zeroes
    // `exec_budget`, and terminates the TB; flipping `IF` 0 -> 1 also yields budget.
    a.Clear();
    a.EmitByte(0x9DU).Nop();  // POPFQ; NOP
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetRflags(prism::kX86RflagsReserved1);
    h.WriteU64(kX86StackTop - 8ULL, prism::kX86RflagsReserved1 | prism::kX86RflagsAc);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.cpu.exec_budget = 100;
    const prism::IrBlock popf_ac_on = h.RunAt(kX86CodeBase);
    EXPECT_EQ(popf_ac_on.guest_insn_count, 1U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL_USER_ACCESS);
    EXPECT_EQ(h.cpu.tlb_ptr, h.tlb.Data(prism::TlbBank::KERNEL_USER_ACCESS));
    EXPECT_EQ(h.cpu.exec_budget, 0);

    h.WriteU64(kX86StackTop - 8ULL, prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.cpu.exec_budget = 100;
    const prism::IrBlock popf_ac_off_if_on = h.RunAt(kX86CodeBase);
    EXPECT_EQ(popf_ac_off_if_on.guest_insn_count, 1U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsIf, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL);
    EXPECT_EQ(h.cpu.tlb_ptr, h.tlb.Data(prism::TlbBank::KERNEL));
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // STAC at CPL 3 raises `#UD`.
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    a.Clear();
    a.Stac();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // STAC at CPL 0 with `CR4.SMAP == 0` raises `#UD`.
    h.sysregs.SetCpl(0U);
    set_user_page(h, false);
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Smap).ok);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // IN / OUT through `IoPortSpace`.
    a.Clear();
    a.OutImm(1, 0x80U).InImm(1, 0x80U).OutDx(4).InDx(4);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x5AU);
    h.SetGpr(X86Gpr::RDX, 0x84U);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(io_dev.regs[0], 0x5AU);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x5AU);
    h.SetGpr(X86Gpr::RAX, 0x1234'5678ULL);
    h.RunAt(kX86CodeBase + 4ULL, 2U);
    EXPECT_EQ(io_dev.last_write_offset, 4U);
    EXPECT_EQ(io_dev.last_write_size, 4U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x1234'5678ULL);

    // INS/OUTS byte transfer.
    h.WriteBytes(kX86DataBase, {0xA5U});
    h.WriteBytes(kX86CodeBase, {0xFC, 0x6E, 0x6C});  // CLD; OUTSB; INSB
    h.SetGpr(X86Gpr::RDX, 0x82U);
    h.SetGpr(X86Gpr::RSI, kX86DataBase);
    h.SetGpr(X86Gpr::RDI, kX86DataBase + 16ULL);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(io_dev.regs[2], 0xA5U);
    EXPECT_EQ(*h.bus.DramHostPtr(kX86DataBase + 16ULL, 1U), 0xA5U);

    // `OUTSB` at CPL 3 with `IOPL == 0` and unmapped `[RSI]` must raise `#GP(0)`, not `#PF`.
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.SetRflags(prism::kX86RflagsReserved1);
    h.SetGpr(X86Gpr::RDX, 0x82U);
    h.SetGpr(X86Gpr::RSI, 0x0000'0000'DEAD'0000ULL);
    h.WriteBytes(kX86CodeBase, {0x6E});  // OUTSB
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
  }

  // 8. `CPUID`, `RDTSC`/`RDTSCP`, `RDMSR`/`WRMSR`, `MOV CR*`/`DR*`, `SYSCALL`/`SYSRET`,
  //    `CLI`/`STI`, `HLT` CPL 3 `#GP(0)`, descriptor ops, and fences.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Cpuid();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x756E'6547ULL);  // "Genu"

    // WRMSR -> RDMSR on `IA32_TSC_AUX`.
    a.Clear();
    a.Wrmsr().Rdmsr();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RCX, prism::kX86MsrTscAux);
    h.SetGpr(X86Gpr::RAX, 0x42U);
    h.SetGpr(X86Gpr::RDX, 0U);
    const prism::IrBlock wrmsr_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(wrmsr_blk.guest_insn_count, 1U);  // WRMSR terminates TB.
    h.SetGpr(X86Gpr::RAX, 0U);
    h.RunAt(kX86CodeBase + 2ULL, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x42U);

    // RDTSCP reads deterministic `tsc_source` and `IA32_TSC_AUX`.
    h.env.tsc_source = []() { return 0x0000'0002'0000'0003ULL; };
    a.Clear();
    a.Rdtscp();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 3ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 2ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x42U);

    // MOV CR* valid + invalid CR5 (`#UD`).
    a.Clear();
    a.MovFromCr(X86Gpr::RAX, 3U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), h.sysregs.Cr3());

    a.Clear();
    a.MovFromCr(X86Gpr::RAX, 5U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // SYSCALL -> REX.W SYSRETQ round-trip.
    uint32_t chg = 0U;
    ASSERT_TRUE(
        h.sysregs.WriteMsr(prism::kX86MsrEfer, h.sysregs.Efer() | prism::kX86EferSce, h.cpu, chg));
    ASSERT_TRUE(h.sysregs.WriteMsr(
        prism::kX86MsrStar, (uint64_t{0x0010U} << 48) | (uint64_t{0x0008U} << 32), h.cpu, chg));
    ASSERT_TRUE(h.sysregs.WriteMsr(prism::kX86MsrLstar, kX86CodeBase + 0x200ULL, h.cpu, chg));
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    a.Clear();
    a.Syscall();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.sysregs.Cpl(), 0U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 0x200ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), kX86CodeBase + 2ULL);

    a.Clear();
    a.Rex(true, false, false, false).Sysret();
    h.WriteBytes(kX86CodeBase + 0x200ULL, a.Bytes());
    h.SetGpr(X86Gpr::R11, prism::kX86RflagsReserved1);
    h.RunAt(kX86CodeBase + 0x200ULL);
    EXPECT_EQ(h.sysregs.Cpl(), 3U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    // Non-canonical `RCX` on `SYSRETQ` stays at CPL 0 with `#GP(0)`.
    h.sysregs.SetCpl(0U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.SetGpr(X86Gpr::RCX, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase + 0x200ULL);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_EQ(h.sysregs.Cpl(), 0U);

    // `STI` sets `IF`, yields `exec_budget = 0`, and enforces Intel's
    // 1-instruction interrupt shadow by keeping exactly 1 following instruction
    // inside the TB before terminating.
    h.cpu.exec_budget = 100;
    h.SetRflags(prism::kX86RflagsReserved1);
    a.Clear();
    a.Sti().Nop().Nop();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock sti_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(sti_blk.guest_insn_count, 2U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsIf, 0ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // `STI; HLT` (`native_safe_halt`) stays in a single TB with `hlt_if_enabled = true`.
    h.env.hlt_requested = false;
    h.env.hlt_if_enabled = false;
    h.SetRflags(prism::kX86RflagsReserved1);
    a.Clear();
    a.Sti().Hlt();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock sti_hlt_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(sti_hlt_blk.guest_insn_count, 2U);
    EXPECT_TRUE(h.env.hlt_requested);
    EXPECT_TRUE(h.env.hlt_if_enabled);

    // `HLT` at CPL 0 sets `hlt_requested`; at CPL 3 raises `#GP(0)`.
    h.env.hlt_requested = false;
    a.Clear();
    a.Hlt();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.env.hlt_requested);

    h.env.hlt_requested = false;
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.RunAt(kX86CodeBase);
    EXPECT_FALSE(h.env.hlt_requested);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    // `CLI` at CPL 3 with `IOPL == 0` raises `#GP(0)`.
    h.SetRflags(prism::kX86RflagsReserved1);
    a.Clear();
    a.Cli();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    // `MOV DR0` round-trip and invalid `DR8` (`#UD`).
    h.sysregs.SetCpl(0U);
    set_user_page(h, false);
    h.SetGpr(X86Gpr::RAX, 0x1234'5678ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x23, 0xC0});  // MOV DR0, RAX
    h.RunAt(kX86CodeBase);
    h.SetGpr(X86Gpr::RBX, 0ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x21, 0xC3});  // MOV RBX, DR0
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x1234'5678ULL);
    h.WriteBytes(kX86CodeBase, {0x44, 0x0F, 0x21, 0xC0});  // MOV RAX, DR8 -> #UD
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // `INT 0x80` sets software-interrupt trap targeting `next_rip`.
    a.Clear();
    a.Int(0x80U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.cpu.instret = 0ULL;
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code), 0x80U);
    EXPECT_TRUE(prism::UnpackX86TrapIsSoftInt(h.cpu.pending_trap.code));
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);

    // `LFENCE`/`SFENCE`/`MFENCE` emit `IrOp::FENCE`; `CLFLUSH` canonical check.
    a.Clear();
    a.Lfence().Sfence().Mfence();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock fence_blk = h.RunAt(kX86CodeBase, 3U);
    uint32_t fences = 0U;
    for (const auto& inst : fence_blk.insts) {
      if (inst.op == prism::IrOp::FENCE) {
        ++fences;
      }
    }
    EXPECT_EQ(fences, 3U);

    // `SGDT`/`SIDT` round-trip via `LGDT`/`LIDT`, plus `MOV_FROM_SREG`/`LAR`/`LSL`/`VERR`/`VERW`.
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x07,    // SGDT [RDI]
                                0x0F, 0x01, 0x17});  // LGDT [RDI]
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.sysregs.SetGdtr({0x0000'0000'0004'0000ULL, 0x7FU});
    h.RunAt(kX86CodeBase, 1U);
    h.sysregs.SetGdtr({0ULL, 0U});
    h.RunAt(kX86CodeBase + 3ULL, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().base, 0x0000'0000'0004'0000ULL);
    EXPECT_EQ(h.sysregs.Gdtr().limit, 0x7FU);

    // `MOV EAX, CS` / `LAR` / `LSL` / `VERR` / `VERW`.
    constexpr uint64_t kCodeDesc = 0x00AF'9B00'0000'FFFFULL;  // DPL=0, S=1, RX, G=1, L=1, P=1
    constexpr uint64_t kDataDesc = 0x00CF'9300'0000'FFFFULL;  // DPL=0, S=1, RW, G=1, DB=1, P=1
    h.WriteU64(kX86DataBase + 0x08ULL, kCodeDesc);
    h.WriteU64(kX86DataBase + 0x10ULL, kDataDesc);
    h.sysregs.SetGdtr({kX86DataBase, 0x1FU});
    prism::X86SegDesc cs0 = h.sysregs.Seg(X86Seg::CS);
    cs0.selector = 0x08U;
    h.sysregs.SetSeg(X86Seg::CS, cs0);
    h.WriteBytes(kX86CodeBase, {0x8C, 0xC8,          // MOV EAX, CS
                                0x0F, 0x02, 0xD8,    // LAR EBX, EAX
                                0x0F, 0x03, 0xC8,    // LSL ECX, EAX
                                0x0F, 0x00, 0xE0});  // VERR AX
    h.RunAt(kX86CodeBase, 4U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x08ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x00A0'9B00ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0xFFFF'FFFFULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x10ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x00, 0xE8});  // VERW AX (data writable -> ZF=1)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x08ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x00, 0xE8});  // VERW AX (code -> ZF=0)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);
  }
}

TEST(X86TranslatorTest, Non64SegBasesDescTableWidthsRep16AndLong64ZeroOverhead) {
  // 1. Verify `LONG_64` IR emits ZERO `HelperX86ReadSegBase` calls across all
  //    translated stack, memory, control, flag, and string I/O categories.
  {
    X86FrontendHarness h;
    auto assert_no_seg_base_helper = [&](const std::vector<uint8_t>& code, uint32_t max_insns) {
      h.WriteBytes(kX86CodeBase, code);
      const prism::IrBlock blk = h.translator.TranslateBlock(h.cpu, h.sysregs, h.mmu, kX86CodeBase,
                                                             nullptr, max_insns, false);
      for (const auto& inst : blk.insts) {
        if (inst.op == prism::IrOp::CALL_HELPER) {
          EXPECT_NE(inst.imm, reinterpret_cast<uint64_t>(h.helpers.read_seg_base));
        }
      }
    };

    // Straight-line + terminating `CALL` (PUSH, POP, MOV, LEAVE, PUSHF, INS, OUTS, CALL).
    assert_no_seg_base_helper(
        {0x50, 0x5B, 0x48, 0x8B, 0x07, 0xC9, 0x9C, 0x6C, 0x6E, 0xE8, 0x01, 0x00, 0x00, 0x00}, 8U);
    // `RET`, `JMP rel32`, `JMP [RDI]`, `Jcc rel8`, and `POPF` (each terminates a TB).
    assert_no_seg_base_helper({0xC3}, 1U);
    assert_no_seg_base_helper({0xE9, 0x04, 0x00, 0x00, 0x00}, 1U);
    assert_no_seg_base_helper({0xFF, 0x27}, 1U);
    assert_no_seg_base_helper({0x74, 0x04}, 1U);
    assert_no_seg_base_helper({0x9D}, 1U);
  }

  // 2. Verify `LGDT`/`LIDT`/`SGDT`/`SIDT` 24-bit (`op_size=2`), 32-bit (`4`), and 64-bit (`8`).
  {
    X86FrontendHarness h;
    constexpr prism::Addr kDescPtr = kX86DataBase;

    // 64-bit `lgdt (%rdi)` and `lidt (%rdi)` without REX.W read full 10-byte descriptors.
    const uint64_t base64 = 0xFFFF'8000'1234'5678ULL;
    const uint64_t idt_base64 = 0xFFFF'8000'8765'4321ULL;
    h.WriteBytes(kDescPtr, {0x3F, 0x00});
    h.WriteU64(kDescPtr + 2ULL, base64);
    h.WriteBytes(kDescPtr + 0x10ULL, {0xFF, 0x0F});
    h.WriteU64(kDescPtr + 0x12ULL, idt_base64);
    h.SetGpr(X86Gpr::RDI, kDescPtr);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x17});  // LGDT [RDI]
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().limit, 0x003FU);
    EXPECT_EQ(h.sysregs.Gdtr().base, base64);

    h.SetGpr(X86Gpr::RDI, kDescPtr + 0x10ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x1F});  // LIDT [RDI]
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.sysregs.Idtr().limit, 0x0FFFU);
    EXPECT_EQ(h.sysregs.Idtr().base, idt_base64);

    h.SetGpr(X86Gpr::RDI, kDescPtr + 0x20ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x0F});  // SIDT [RDI]
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kDescPtr + 0x22ULL), idt_base64);

    // Switch to `REAL_16` with `DS.base = 0x8000`, `SS.base = 0x9000`, `ES.base = 0xA000`.
    h.sysregs.ResetToRealMode(h.cpu, 0x0800U);
    h.sysregs.SetSeg(X86Seg::DS, {0x0800U, 0x8000ULL, 0xFFFFU,
                                  prism::x86_seg_flag::kP | prism::x86_seg_flag::kS});
    h.sysregs.SetSeg(X86Seg::SS, {0x0900U, 0x9000ULL, 0xFFFFU,
                                  prism::x86_seg_flag::kP | prism::x86_seg_flag::kS});
    h.sysregs.SetSeg(X86Seg::ES, {0x0A00U, 0xA000ULL, 0xFFFFU,
                                  prism::x86_seg_flag::kP | prism::x86_seg_flag::kS});
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);

    // Write pseudo-descriptor at `DS:0x0100` (`0x8100`): limit=0x001F, base=0x1234'5678.
    h.WriteBytes(0x8100ULL, {0x1F, 0x00, 0x78, 0x56, 0x34, 0x12});
    h.SetGpr(X86Gpr::RBX, 0xDEAD'0000'0000'0100ULL);
    // `lgdtw [bx]` / `lidtw [bx]` mask base to 24 bits (`0x0034'5678`).
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x17});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().limit, 0x001FU);
    EXPECT_EQ(h.sysregs.Gdtr().base, 0x0034'5678ULL);

    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x1F});  // lidtw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Idtr().limit, 0x001FU);
    EXPECT_EQ(h.sysregs.Idtr().base, 0x0034'5678ULL);

    // `0x66 lgdtl [bx]` / `0x66 lidtl [bx]` preserve full 32-bit base (`0x1234'5678`).
    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x17});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().base, 0x1234'5678ULL);

    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x1F});  // 66 lidtl [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Idtr().base, 0x1234'5678ULL);

    // `sgdtw [bx]` / `sidtw [bx]` write 24-bit masked base (`0x0034'5678`).
    h.SetGpr(X86Gpr::RBX, 0x0200ULL);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x07});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x0034'5678U);

    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x0F});  // sidtw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x0034'5678U);

    // `0x66 sgdtl [bx]` / `0x66 sidtl [bx]` write full 32-bit base (`0x1234'5678`).
    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x07});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x1234'5678U);

    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x0F});  // 66 sidtl [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x1234'5678U);

    // 16-bit ModR/M with segment bases: `[bx+si+4]` (DS), `[bp+2]` (SS), `es:[di]` (ES).
    h.WriteU64(0x8304ULL, 0x0000'0000'0000'1122ULL);
    h.WriteU64(0x9402ULL, 0x0000'0000'0000'3344ULL);
    h.WriteU64(0xA500ULL, 0x0000'0000'0000'5566ULL);
    h.SetGpr(X86Gpr::RBX, 0xBEEF'0000'0000'0200ULL);
    h.SetGpr(X86Gpr::RSI, 0xCAFE'0000'0000'0100ULL);
    h.SetGpr(X86Gpr::RBP, 0x0400ULL);
    h.SetGpr(X86Gpr::RDI, 0x0500ULL);
    h.WriteBytes(0x8000ULL, {
                                0x8B,
                                0x40,
                                0x04,  // mov ax, [bx+si+4]
                                0x8B,
                                0x4E,
                                0x02,  // mov cx, [bp+2]
                                0x26,
                                0x8B,
                                0x15,  // mov dx, es:[di]
                            });
    h.RunAt(0x8000ULL, 3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX) & 0xFFFFULL, 0x1122ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX) & 0xFFFFULL, 0x3344ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX) & 0xFFFFULL, 0x5566ULL);

    // 16-bit `REP MOVSB` with `CS:` override preserves upper `RCX`/`RSI`/`RDI` bits.
    h.WriteBytes(0x8600ULL, {0xDE, 0xAD, 0xBE, 0xEF});
    h.SetGpr(X86Gpr::RCX, 0xAAAA'BBBB'CCCC'0004ULL);
    h.SetGpr(X86Gpr::RSI, 0x1111'2222'3333'0600ULL);
    h.SetGpr(X86Gpr::RDI, 0x4444'5555'6666'0700ULL);
    prism::X86Rflags(h.cpu) &= ~prism::kX86RflagsDf;
    h.WriteBytes(0x8000ULL, {0x2E, 0xF3, 0xA4});  // cs rep movsb
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0xA700ULL), 0xEFBE'ADDEU);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0xAAAA'BBBB'CCCC'0000ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 0x1111'2222'3333'0604ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), 0x4444'5555'6666'0704ULL);

    // `LMSW` sets `CR0.PE` and cannot clear it; `SMSW` works even at CPL 3.
    h.SetGpr(X86Gpr::RAX, 0x0003ULL);             // PE=1, MP=1
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0xF0});  // lmsw %ax
    h.RunAt(0x8000ULL, 1U);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Pe, 0ULL);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Mp, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x0000ULL);  // attempt to clear PE -> must stay 1
    h.RunAt(0x8000ULL, 1U);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Pe, 0ULL);
    EXPECT_EQ(h.sysregs.Cr0() & prism::kX86Cr0Mp, 0ULL);

    h.sysregs.SetCpl(3U);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0xE3});  // smsw %bx (unprivileged)
    h.RunAt(0x8000ULL, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX) & 0xFFFFULL, h.sysregs.Cr0() & 0xFFFFULL);

    // Memory-form `SMSW [bx]` (unprivileged at CPL 3) and `LMSW [bx]` (CPL 0).
    h.SetGpr(X86Gpr::RBX, 0x0280ULL);
    h.WriteU64(0x8280ULL, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x27});  // smsw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.ReadU32(0x8280ULL),
              0xFFFF'0000U | static_cast<uint32_t>(h.sysregs.Cr0() & 0xFFFFULL));

    h.sysregs.SetCpl(0U);
    h.WriteBytes(0x8282ULL, {0x09, 0x00});        // PE=1, TS=1
    h.SetGpr(X86Gpr::RBX, 0x0282ULL);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x37});  // lmsw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Pe, 0ULL);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Ts, 0ULL);

    // Non-64 16-bit IP wraparound relative to `CS.base = 0x8000`:
    //   `CS:0xFFFD`: `E9 05 00` (`jmp +5` -> `(0x10000 + 5) & 0xFFFF = 0x0005` -> linear `0x8005`).
    h.WriteBytes(0x17FFDULL, {0xE9, 0x05, 0x00});
    h.RunAt(0x17FFDULL, 1U);
    EXPECT_EQ(h.cpu.pc, 0x8005ULL);

    //   `CS:0xFFFD`: `E8 09 00` (`call +9` -> pushes `IP=0x0000`, jumps to `0x8009`).
    h.SetGpr(X86Gpr::RSP, 0x0400ULL);
    h.WriteBytes(0x17FFDULL, {0xE8, 0x09, 0x00});
    h.RunAt(0x17FFDULL, 1U);
    EXPECT_EQ(h.cpu.pc, 0x8009ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), 0x03FEULL);
    EXPECT_EQ(h.ReadU32(0x93FEULL) & 0xFFFFU, 0x0000U);

    //   `CS:0x8009`: `C3` (`ret` -> pops `IP=0x0000` -> linear `0x8000`).
    h.WriteBytes(0x8009ULL, {0xC3});
    h.RunAt(0x8009ULL, 1U);
    EXPECT_EQ(h.cpu.pc, 0x8000ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), 0x0400ULL);

    // `WBINVD` and `INVD` trap `#GP(0)` at CPL 3 and succeed as no-ops at CPL 0.
    h.sysregs.SetCpl(3U);
    h.WriteBytes(0x8000ULL, {0x0F, 0x09});  // wbinvd
    h.RunAt(0x8000ULL, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    h.sysregs.SetCpl(0U);
    h.WriteBytes(0x8000ULL, {0x0F, 0x09, 0x0F, 0x08});  // wbinvd; invd
    h.RunAt(0x8000ULL, 2U);
    EXPECT_FALSE(h.cpu.trap_pending);
  }
}

}  // namespace
