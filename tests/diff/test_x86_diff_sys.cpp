// =============================================================================
// tests/diff/test_x86_diff_sys.cpp — x86_64 System, Trap & Debug Diff Tests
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
// Group 5: SYSCALL/SYSRET, INT n/IRETQ, #DE/#PF/#GP, STAC/CLAC (SMAP),
//          SWAPGS, RDFSBASE/WRGSBASE, and IN/OUT Port I/O
// =============================================================================

TEST(X86IrVsJitDiffTest, SystemTrapsSmapFsGsAndPortIoParity) {
  using P = PagingLayout;

  // 5a. SYSCALL/SYSRETQ, INT 0x42/IRETQ, SWAPGS, RDFSBASE/WRGSBASE, and STAC/CLAC under SMAP.
  {
    constexpr uint64_t kUserFs = 0x0000'7F00'0000'3333ULL;
    constexpr uint64_t kUserGs = 0x0000'0000'0000'1111ULL;
    constexpr uint64_t kKernGs = 0xFFFF'8800'0000'2222ULL;
    constexpr uint64_t kNewGs = 0xFFFF'8800'0000'4444ULL;
    constexpr uint64_t kUserSecret = 0x0123'4567'89AB'CDEFULL;

    CompareX86(
        [&](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/true);

          // Kernel entry: load IDT/TSS, enable CR4.FSGSBASE|SMAP, set MSRs, test
          // SWAPGS + RDFSBASE/WRGSBASE, then enter Ring 3.
          {
            X86Asm a;
            a.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
            a.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
            EmitLidtRax(a);
            a.MovRegImm32(X86Gpr::RAX, 0x28U);
            EmitLtrAx(a);

            a.MovFromCr(X86Gpr::RAX, 4U);
            a.OrImm(8U, X86Gpr::RAX,
                    static_cast<int32_t>(prism::kX86Cr4Fsgsbase | prism::kX86Cr4Smap));
            a.MovToCr(4U, X86Gpr::RAX);

            EmitWrmsrConst(a, prism::kX86MsrEfer,
                           prism::kX86EferLme | prism::kX86EferLma | prism::kX86EferSce);
            EmitWrmsrConst(a, prism::kX86MsrStar, (0x0010ULL << 48) | (0x0008ULL << 32));
            EmitWrmsrConst(a, prism::kX86MsrLstar, P::kSyscallHandler);
            EmitWrmsrConst(a, prism::kX86MsrSfmask, prism::kX86RflagsIf);
            EmitWrmsrConst(a, prism::kX86MsrFsBase, kUserFs);
            EmitWrmsrConst(a, prism::kX86MsrGsBase, kUserGs);
            EmitWrmsrConst(a, prism::kX86MsrKernelGsBase, kKernGs);

            a.Swapgs();
            EmitRdFsBase(a, /*is_64=*/true, X86Gpr::R12);
            a.MovRegImm64(X86Gpr::R13, kSentinel);
            EmitRdFsBase(a, /*is_64=*/false, X86Gpr::R13);  // 32-bit zero-ext
            a.MovRegImm64(X86Gpr::R14, kNewGs);
            EmitWrGsBase(a, /*is_64=*/true, X86Gpr::R14);
            a.Swapgs();  // GS_BASE = kUserGs, KERNEL_GS_BASE = kNewGs

            EmitEnterRing3(a, P::kUserEntry);
            e.WriteBytes(P::kKernelEntry, a.Bytes());
          }

          // INT 0x42 handler: STAC -> read user page -> CLAC -> IRETQ.
          {
            X86Asm a;
            a.Swapgs();
            a.MovRegImm32(X86Gpr::R8, 0x4242U);
            a.Stac();
            a.MovRegImm64(X86Gpr::RBX, P::kUserDataVa);
            a.LoadMem(8U, X86Gpr::R9, X86Gpr::RBX, 0);
            a.Clac();
            a.Swapgs();
            a.Iretq();
            e.WriteBytes(P::kInt42Handler, a.Bytes());
          }

          // SYSCALL handler: first call adds RDI to R9 and SYSRETQs; second call
          // triggers SMAP #PF (AC=0 reading user page).
          {
            X86Asm a;
            a.Swapgs();
            a.CmpImm(8U, X86Gpr::RSI, 0x99);
            const size_t je_disp = a.Size() + 2U;
            a.JccRel32(CC_E, 0);
            a.Add(8U, X86Gpr::R9, X86Gpr::RDI);
            a.MovRegReg(8U, X86Gpr::R10, X86Gpr::RCX);
            a.Swapgs();
            EmitSysretq(a);

            const size_t smap_fault = a.Size();
            // Switch off the Ring 3 stack before raising a CPL 0 `#PF` under SMAP,
            // otherwise hardware exception pushing would fault recursively on the U=1 stack.
            a.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
            a.MovRegImm64(X86Gpr::RBX, P::kUserDataVa);
            a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);  // must #PF under SMAP with AC=0
            a.Hlt();

            std::vector<uint8_t> code = a.Bytes();
            WriteRel32(code, je_disp, smap_fault);
            e.WriteBytes(P::kSyscallHandler, code);
          }

          // #PF handler: capture CR2 in R11 and error code in R15, then HLT.
          {
            X86Asm a;
            a.MovFromCr(X86Gpr::R11, 2U);
            a.Pop(X86Gpr::R15);
            a.Hlt();
            e.WriteBytes(P::kPfHandler, a.Bytes());
          }

          // Ring 3 user entry: write secret, INT 0x42, SYSCALL (+0x55), store R9, SYSCALL (0x99).
          {
            X86Asm a;
            a.MovRegImm64(X86Gpr::RBX, P::kUserDataVa);
            a.MovRegImm64(X86Gpr::RAX, kUserSecret);
            a.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
            a.Int(0x42U);
            a.MovRegImm32(X86Gpr::RDI, 0x55U);
            a.MovRegImm32(X86Gpr::RSI, 0U);
            a.Syscall();
            a.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::R9);
            a.MovRegImm32(X86Gpr::RSI, 0x99U);
            a.Syscall();
            e.WriteBytes(P::kUserEntry, a.Bytes());
          }

          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [&](const X86DiffEnv& e) {
          EXPECT_EQ(e.x86->SysRegs().Cpl(), 0U);
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x4242ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R9), kUserSecret + 0x55ULL);
          EXPECT_EQ(e.ReadU64(P::kUserDataPa + 8), kUserSecret + 0x55ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), kUserFs);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), static_cast<uint32_t>(kUserFs));
          EXPECT_EQ(prism::X86FsBase(e.ctx.cpu), kUserFs);
          EXPECT_EQ(prism::X86GsBase(e.ctx.cpu), kNewGs);
          EXPECT_EQ(e.x86->SysRegs().KernelGsBase(), kUserGs);
          // SMAP fault after CLAC: P=1, W=0, U=0 -> error code 0x1, CR2 = kUserDataVa.
          EXPECT_EQ(e.Gpr(X86Gpr::R11), P::kUserDataVa);
          EXPECT_EQ(e.x86->SysRegs().Cr2(), P::kUserDataVa);
          EXPECT_EQ(e.Gpr(X86Gpr::R15), 0x1ULL);
        });
  }

  // 5b. `#DE` (divide by zero), `#PF` (unmapped page), `#GP` (CPL 3 CLI & non-canonical access).
  {
    // #DE
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm32(X86Gpr::RAX, 100U);
          k.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);
          k.Xor(8U, X86Gpr::RBX, X86Gpr::RBX);
          k.Div(8U, X86Gpr::RBX);  // #DE
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R10);  // saved RIP
          h.MovRegImm32(X86Gpr::R12, 0xDE00U);
          h.Hlt();
          e.WriteBytes(P::kDeHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) { EXPECT_EQ(e.Gpr(X86Gpr::R12), 0xDE00ULL); });

    // #PF unmapped read
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::RBX, P::kUnmappedVa);
          k.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);  // #PF (P=0, W=0, U=0)
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R9);             // error code = 0
          h.MovFromCr(X86Gpr::R10, 2U);  // CR2
          h.Pop(X86Gpr::R11);            // saved RIP
          h.Hlt();
          e.WriteBytes(P::kPfHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), P::kUnmappedVa);
          EXPECT_EQ(e.x86->SysRegs().Cr2(), P::kUnmappedVa);
        });

    // #GP from CPL 3 privileged instruction (`CLI`).
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm32(X86Gpr::RAX, 0x28U);
          EmitLtrAx(k);
          EmitEnterRing3(k, P::kUserEntry);
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm u;
          u.Cli();  // #GP(0) at CPL 3
          e.WriteBytes(P::kUserEntry, u.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R9);   // error code = 0
          h.Pop(X86Gpr::R10);  // saved RIP
          h.Pop(X86Gpr::R11);  // saved CS = 0x23
          h.Hlt();
          e.WriteBytes(P::kGpHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), P::kUserEntry);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 0x23ULL);
        });

    // #GP from non-canonical memory access.
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::RBX, 0x0000'8000'0000'0000ULL);
          k.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);  // #GP(0)
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R9);   // error code = 0
          h.Pop(X86Gpr::R10);  // saved RIP
          h.MovRegImm32(X86Gpr::R12, 0x1313U);
          h.Hlt();
          e.WriteBytes(P::kGpHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0x1313ULL);
        });
  }

  // 5c. `IN`/`OUT` (`imm8` and `DX`, 8/16/32-bit) with deterministic I/O log parity.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RAX, 0xDEAD'BEEF'1234'5678ULL);
    a.OutImm(1U, 0x80U);
    a.OutImm(2U, 0x82U);
    a.OutImm(4U, 0x84U);

    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.InImm(1U, 0x80U);
    a.MovRegReg(8U, X86Gpr::R8, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.InImm(2U, 0x82U);
    a.MovRegReg(8U, X86Gpr::R9, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.InImm(4U, 0x84U);
    a.MovRegReg(8U, X86Gpr::R10, X86Gpr::RAX);

    a.MovRegImm32(X86Gpr::RDX, 0x3F8U);
    a.MovRegImm64(X86Gpr::RAX, 0x0102'0304'0506'0708ULL);
    a.OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, 0x3FAU);
    a.OutDx(2U);
    a.MovRegImm32(X86Gpr::RDX, 0x3FCU);
    a.OutDx(4U);

    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.MovRegImm32(X86Gpr::RDX, 0x3F8U);
    a.InDx(1U);
    a.MovRegReg(8U, X86Gpr::R11, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.MovRegImm32(X86Gpr::RDX, 0x3FAU);
    a.InDx(2U);
    a.MovRegReg(8U, X86Gpr::R12, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.MovRegImm32(X86Gpr::RDX, 0x3FCU);
    a.InDx(4U);
    a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RAX);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.io_80.Log().size(), 6U);
          EXPECT_EQ(e.io_com1.Log().size(), 6U);
          // 8-bit / 16-bit IN preserve upper bytes of RAX; 32-bit IN zeroes upper 32 bits.
          EXPECT_EQ(e.Gpr(X86Gpr::R8) >> 8, kSentinel >> 8);
          EXPECT_EQ(e.Gpr(X86Gpr::R9) >> 16, kSentinel >> 16);
          EXPECT_EQ(e.Gpr(X86Gpr::R10) >> 32, 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11) >> 8, kSentinel >> 8);
          EXPECT_EQ(e.Gpr(X86Gpr::R12) >> 16, kSentinel >> 16);
          EXPECT_EQ(e.Gpr(X86Gpr::R13) >> 32, 0ULL);
        });
  }
}

TEST(X86IrVsJitDiffTest, GuestDebugSingleStepExecAndDataWatchpointsParity) {
  constexpr Addr kGdtBase = 0x0000'2000ULL;
  constexpr Addr kIdtBase = 0x0000'3000ULL;
  constexpr Addr kDbHandler = 0x0000'4000ULL;
  constexpr Addr kDataWatchAddr = 0x0000'8100ULL;
  constexpr Addr kStosBuf = 0x0000'8200ULL;
  constexpr Addr kLogCountAddr = 0x0000'8400ULL;
  constexpr Addr kLogEntriesAddr = 0x0000'8420ULL;  // 24B/entry: rip, rflags, dr6

  auto write_idt_gate = [](X86DiffEnv& e, uint8_t vec, Addr target) {
    const uint64_t lo = (target & 0xFFFFULL) | (uint64_t{0x0008U} << 16U) |
                        (uint64_t{0x8EU} << 40U) | (((target >> 16U) & 0xFFFFULL) << 48U);
    const uint64_t hi = (target >> 32U) & 0xFFFF'FFFFULL;
    e.WriteU64(kIdtBase + static_cast<Addr>(vec) * 16U, lo);
    e.WriteU64(kIdtBase + static_cast<Addr>(vec) * 16U + 8U, hi);
  };

  Addr exec_bp_pc = 0ULL;
  Addr after_data_write = 0ULL;
  Addr after_mov_ss_shadow = 0ULL;
  Addr gd_fault_pc = 0ULL;

  CompareX86(
      [&](X86DiffEnv& e) {
        e.WriteU64(kGdtBase + 0x00ULL, 0ULL);
        e.WriteU64(kGdtBase + 0x08ULL, 0x00AF'9A00'0000'FFFFULL);
        e.WriteU64(kGdtBase + 0x10ULL, 0x00CF'9200'0000'FFFFULL);
        write_idt_gate(e, 1U, kDbHandler);

        // `#DB` handler: log `(saved_rip, saved_rflags, dr6)` into `kLogEntriesAddr`,
        // clear `DR6`, and return via `IRETQ`.
        X86Asm isr;
        isr.Push(X86Gpr::RAX).Push(X86Gpr::RBX).Push(X86Gpr::RDX);
        isr.MovRegImm64(X86Gpr::RBX, kLogCountAddr);
        isr.LoadMem(8U, X86Gpr::RDX, X86Gpr::RBX, 0);
        isr.AddImm(8U, X86Gpr::RDX, 1);
        isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
        isr.SubImm(8U, X86Gpr::RDX, 1);
        // idx * 24 = (idx << 4) + (idx << 3)
        isr.MovRegReg(8U, X86Gpr::RAX, X86Gpr::RDX);
        isr.ShlImm(8U, X86Gpr::RDX, 4U);
        isr.ShlImm(8U, X86Gpr::RAX, 3U);
        isr.Add(8U, X86Gpr::RDX, X86Gpr::RAX);
        isr.MovRegImm64(X86Gpr::RBX, kLogEntriesAddr);
        isr.Add(8U, X86Gpr::RBX, X86Gpr::RDX);
        isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 24);
        isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
        isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 40);
        isr.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
        isr.MovFromDr(X86Gpr::RAX, 6U);
        isr.StoreMem(8U, X86Gpr::RBX, 16, X86Gpr::RAX);
        isr.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
        isr.MovToDr(6U, X86Gpr::RAX);
        isr.Pop(X86Gpr::RDX).Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();
        e.WriteBytes(kDbHandler, isr.Bytes());

        // Main guest sequence exercising:
        //   1. DR0 exec BP (RF=1 pushed -> IRETQ resumes -> RF cleared).
        //   2. DR1 4B write-only data watchpoint in multi-insn TB (post-access replay).
        //   3. MOV SS shadow with TF=1 + REP STOSB per-iteration TF=1.
        //   4. DR7.GD fault `#DB` (`DR6.BD`) on `MOV RAX, DR0` (GD auto-cleared -> retry succeeds).
        //   5. CR4.DE=1 I/O port watchpoint (`OUT 0x80, AL`, zero double I/O).
        X86Asm a;
        a.MovRegImm64(X86Gpr::RSP, kStackTop);
        const size_t patch_exec_bp = a.Size() + 2U;
        a.MovRegImm64(X86Gpr::RAX, 0ULL);
        a.MovToDr(0U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RAX, kDataWatchAddr);
        a.MovToDr(1U, X86Gpr::RAX);
        // L0=1 (exec), L1=1 (4B write-only: R/W=01, LEN=11 -> 0xD).
        a.MovRegImm64(X86Gpr::RAX,
                      (uint64_t{1} << 0) | (uint64_t{1} << 2) | (uint64_t{0xDULL} << 20));
        a.MovToDr(7U, X86Gpr::RAX);

        exec_bp_pc = kCodeBase + a.Size();
        a.MovRegImm32(X86Gpr::R8, 0x1111U);  // #DB[0]: DR0 exec BP (fault, RF=1)
        a.MovRegImm64(X86Gpr::RBX, kDataWatchAddr);
        a.MovRegImm32(X86Gpr::RAX, 0xDEAD'BEEFU);
        a.StoreMem(4U, X86Gpr::RBX, 0, X86Gpr::RAX);  // #DB[1]: DR1 write WP (post-access)
        after_data_write = kCodeBase + a.Size();

        // Disable DR0/DR1, enable TF=1 across MOV SS + 1 insn + 2-iter REP STOSB.
        a.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
        a.MovToDr(7U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RDI, kStosBuf);
        a.MovRegImm32(X86Gpr::RCX, 2U);
        a.MovRegImm32(X86Gpr::RAX, 0x10U);
        a.Cld();
        a.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
        a.Popf();
        a.MovToSreg(prism::X86Seg::SS, X86Gpr::RAX);  // Suppresses `#DB` on this boundary.
        a.MovRegImm32(X86Gpr::RAX, 0x5AU);            // #DB[2]: BS after shadowed insn.
        after_mov_ss_shadow = kCodeBase + a.Size();
        a.Rep().Stos(1U);                             // #DB[3] (RCX=1) + #DB[4] (RCX=0).
        a.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags));  // #DB[5]
        a.Popf();                                                   // #DB[6] (TF=1->0)

        // Arm DR7.GD -> `MOV R10, DR0` faults `#DB` (#DB[7], DR6.BD=1), clears GD, retries cleanly.
        a.MovRegImm64(X86Gpr::RAX, prism::kX86Dr7Gd);
        a.MovToDr(7U, X86Gpr::RAX);
        gd_fault_pc = kCodeBase + a.Size();
        a.MovFromDr(X86Gpr::R10, 0U);

        // CR4.DE=1 I/O port watchpoint on port 0x80 (logged by `RecordingIoPortDevice`).
        a.MovFromCr(X86Gpr::RAX, 4U);
        a.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(prism::kX86Cr4De));
        a.MovToCr(4U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RAX, 0x80ULL);
        a.MovToDr(0U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RAX, (uint64_t{1} << 0) | (uint64_t{2} << 16));  // L0=1, I/O 1B
        a.MovToDr(7U, X86Gpr::RAX);
        a.MovRegImm32(X86Gpr::RAX, 0x42U);
        a.OutImm(1U, 0x80U);  // #DB[8]: post-access I/O WP, written ONCE!
        a.Hlt();

        auto code = a.Bytes();
        std::memcpy(code.data() + patch_exec_bp, &exec_bp_pc, 8U);
        e.WriteBytes(kCodeBase, code);
        e.Boot(kCodeBase, /*cr3=*/0ULL, kGdtBase);
        e.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
      },
      [&](const X86DiffEnv& e) {
        EXPECT_EQ(e.ReadU64(kLogCountAddr), 9ULL);
        auto entry_rip = [&](size_t i) { return e.ReadU64(kLogEntriesAddr + i * 24U + 0U); };
        auto entry_rflags = [&](size_t i) { return e.ReadU64(kLogEntriesAddr + i * 24U + 8U); };
        auto entry_dr6 = [&](size_t i) { return e.ReadU64(kLogEntriesAddr + i * 24U + 16U); };

        EXPECT_EQ(entry_rip(0U), exec_bp_pc);
        EXPECT_NE(entry_rflags(0U) & prism::kX86RflagsRf, 0ULL);
        EXPECT_EQ(entry_dr6(0U) & 0xE00FULL, prism::kX86Dr6B0);

        EXPECT_EQ(entry_rip(1U), after_data_write);
        EXPECT_EQ(entry_rflags(1U) & prism::kX86RflagsRf, 0ULL);
        EXPECT_EQ(entry_dr6(1U) & 0xE00FULL, prism::kX86Dr6B1);
        EXPECT_EQ(e.ReadU32(kDataWatchAddr), 0xDEAD'BEEFU);

        EXPECT_EQ(entry_rip(2U), after_mov_ss_shadow);
        EXPECT_EQ(entry_dr6(2U) & 0xE00FULL, prism::kX86Dr6Bs);

        EXPECT_EQ(entry_rip(7U), gd_fault_pc);
        EXPECT_NE(entry_rflags(7U) & prism::kX86RflagsRf, 0ULL);
        EXPECT_EQ(entry_dr6(7U) & 0xE00FULL, prism::kX86Dr6Bd);
        EXPECT_EQ(e.Gpr(X86Gpr::R10), exec_bp_pc);

        EXPECT_EQ(entry_dr6(8U) & 0xE00FULL, prism::kX86Dr6B0);
        EXPECT_EQ(e.io_80.Log().size(), 1U);  // Zero double I/O!
        EXPECT_EQ(e.ReadU8(kStosBuf + 0U), 0x5AU);
        EXPECT_EQ(e.ReadU8(kStosBuf + 1U), 0x5AU);
      });
}

}  // namespace
