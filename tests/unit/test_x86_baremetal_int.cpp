// =============================================================================
// tests/unit/test_x86_baremetal_int.cpp — x86_64 Bare-Metal Core & Boot Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "jit/backend/tb_types.hpp"
#include "machine/boot/elf_loader.hpp"
#include "x86_baremetal_test_helpers.hpp"

namespace {

using namespace prism::test_x86_baremetal;

// Builds a minimal `EM_X86_64` ELF64 binary for Test 1:
//   - Saves boot `RSI` into `R13`.
//   - Computes `fib(10) = 55` into `R12`.
//   - Copies `"OK!\n"` from `kSrcStr` to `kDstStr` via `REP MOVSB`.
//   - Emits `"OK!\n"` from `kDstStr` to COM1 port `0x3F8` via `OUT DX, AL`.
//   - Halts cleanly via `HLT`.
constexpr Addr kElfEntryPc = 0x1000ULL;
constexpr Addr kElfSrcStr = 0x2000ULL;
constexpr Addr kElfDstStr = 0x2100ULL;
constexpr Addr kElfBootParams = 0x3000ULL;
constexpr char kExpectedSerial[] = "OK!\n";

void BuildBareMetalX86Elf(const std::filesystem::path& elf_path) {
  X86Asm a;
  // Save `boot_params_addr` (`RSI`) into `R13`.
  a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RSI);

  // Compute Fibonacci(10) = 55:
  //   RAX = 0 (a), RBX = 1 (b), RCX = 10 (n).
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RBX, 1U);
  a.MovRegImm32(X86Gpr::RCX, 10U);
  const size_t fib_loop = a.Size();
  a.MovRegReg(8U, X86Gpr::RDX, X86Gpr::RAX);
  a.Add(8U, X86Gpr::RDX, X86Gpr::RBX);
  a.MovRegReg(8U, X86Gpr::RAX, X86Gpr::RBX);
  a.MovRegReg(8U, X86Gpr::RBX, X86Gpr::RDX);
  a.Dec(8U, X86Gpr::RCX);
  const int8_t fib_rel =
      static_cast<int8_t>(static_cast<int64_t>(fib_loop) - static_cast<int64_t>(a.Size() + 2U));
  a.JccRel8(5U /*JNE*/, fib_rel);
  a.MovRegReg(8U, X86Gpr::R12, X86Gpr::RAX);  // R12 = fib(10) = 55

  // Copy `"OK!\n"` from `kElfSrcStr` to `kElfDstStr` using `REP MOVSB`.
  a.Cld();
  a.MovRegImm64(X86Gpr::RSI, kElfSrcStr);
  a.MovRegImm64(X86Gpr::RDI, kElfDstStr);
  a.MovRegImm32(X86Gpr::RCX, 4U);
  a.Rep().Movs(1U);

  // Emit all 4 copied bytes to COM1 (`0x3F8`) using `OUT DX, AL`.
  a.MovRegImm64(X86Gpr::RSI, kElfDstStr);
  a.MovRegImm32(X86Gpr::RCX, 4U);
  a.MovRegImm32(X86Gpr::RDX, 0x3F8U);
  const size_t out_loop = a.Size();
  a.Lods(1U);
  a.OutDx(1U);
  a.Dec(8U, X86Gpr::RCX);
  const int8_t out_rel =
      static_cast<int8_t>(static_cast<int64_t>(out_loop) - static_cast<int64_t>(a.Size() + 2U));
  a.JccRel8(5U /*JNE*/, out_rel);

  a.Hlt();

  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_X86_64);

  auto add_seg = [&](const char* name, Addr paddr, const void* data, size_t size,
                     ELFIO::Elf_Xword sec_flags, ELFIO::Elf_Word seg_flags) {
    ELFIO::section* sec = writer.sections.add(name);
    sec->set_type(ELFIO::SHT_PROGBITS);
    sec->set_flags(sec_flags);
    sec->set_addr_align(16U);
    sec->set_data(static_cast<const char*>(data), static_cast<ELFIO::Elf_Word>(size));

    ELFIO::segment* seg = writer.segments.add();
    seg->set_type(ELFIO::PT_LOAD);
    seg->set_virtual_address(paddr);
    seg->set_physical_address(paddr);
    seg->set_flags(seg_flags);
    seg->set_align(0x1000U);
    seg->add_section_index(sec->get_index(), sec->get_addr_align());
  };

  add_seg(".text", kElfEntryPc, a.Bytes().data(), a.Bytes().size(),
          ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR, ELFIO::PF_R | ELFIO::PF_X);
  add_seg(".rodata", kElfSrcStr, kExpectedSerial, 4U, ELFIO::SHF_ALLOC, ELFIO::PF_R);

  writer.set_entry(kElfEntryPc);
  ASSERT_TRUE(writer.save(elf_path.string()));
}

struct BareMetalElfResult {
  prism::CpuState cpu{};
  std::string serial;
  std::string copied;
  bool halted = false;
};

BareMetalElfResult RunBareMetalElf(const std::filesystem::path& elf_path, bool use_jit) {
  AddressSpace bus(kDramBase, kDramSize);
  auto loaded = prism::LoadElf64(elf_path.string(), bus, GuestArch::X86_64);
  EXPECT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();

  IoPortSpace io_ports;
  StubSerialPort serial;
  EXPECT_TRUE(io_ports.RegisterPortRange(0x3F8U, 8U, &serial).IsOk());

  X86TestHarness h(bus, &io_ports, use_jit);
  CpuBootParams boot{};
  boot.entry_pc = loaded.Value().entry_pc;
  boot.arch_boot_args[0] = kElfBootParams;  // -> RSI
  boot.arch_boot_args[1] = 0ULL;            // flat Long Mode (CR0.PG = 0)
  boot.arch_boot_args[2] = 0ULL;
  h.Boot(boot);
  h.RunUntilHlt();

  BareMetalElfResult out{};
  out.cpu = h.ctx.cpu;
  out.serial = serial.Output();
  const uint8_t* dst = bus.DramHostPtr(kElfDstStr, 4U);
  if (dst != nullptr) {
    out.copied.assign(reinterpret_cast<const char*>(dst), 4U);
  }
  out.halted = h.x86->IsWfiRequested();
  return out;
}

TEST(X86BareMetalTest, BareMetalElf64ComputeAndIoPortOutput) {
  const auto tmp_elf = std::filesystem::temp_directory_path() / "prism_x86_baremetal_test.elf";
  BuildBareMetalX86Elf(tmp_elf);

  // Verify `LoadElf64` rejects `EM_X86_64` when a different guest arch is expected.
  {
    AddressSpace check_bus(kDramBase, kDramSize);
    EXPECT_FALSE(prism::LoadElf64(tmp_elf.string(), check_bus, GuestArch::RISCV64).IsOk());
  }

  const BareMetalElfResult ir = RunBareMetalElf(tmp_elf, /*use_jit=*/false);
  const BareMetalElfResult jit = RunBareMetalElf(tmp_elf, /*use_jit=*/true);
  std::filesystem::remove(tmp_elf);

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);
  EXPECT_EQ(ir.serial, kExpectedSerial);
  EXPECT_EQ(jit.serial, kExpectedSerial);
  EXPECT_EQ(ir.copied, kExpectedSerial);
  EXPECT_EQ(jit.copied, kExpectedSerial);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 55ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], kElfBootParams);

  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.cpu.gpr[r], ir.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
}

struct Ring3RunResult {
  prism::CpuState cpu{};
  uint64_t val0 = 0ULL;
  uint64_t val1 = 0ULL;
  uint8_t final_cpl = 0xFFU;
  bool halted = false;
};

Ring3RunResult RunRing3SyscallAndDemandPf(bool use_jit) {
  constexpr uint64_t kPteP = uint64_t{1} << 0;
  constexpr uint64_t kPteRw = uint64_t{1} << 1;
  constexpr uint64_t kPteU = uint64_t{1} << 2;

  constexpr Addr kKernelEntry = 0x1000ULL;
  constexpr Addr kPfHandler = 0x2000ULL;
  constexpr Addr kSyscallHandler = 0x3000ULL;
  constexpr Addr kUserEntry = 0x4000ULL;
  constexpr Addr kKernelStackTop = 0x5FF0ULL;
  constexpr Addr kTablesPage = 0x6000ULL;
  constexpr Addr kGdtBase = kTablesPage + 0x000ULL;
  constexpr Addr kIdtBase = kTablesPage + 0x100ULL;
  constexpr Addr kIdtrDesc = kTablesPage + 0x400ULL;
  constexpr Addr kTssBase = kTablesPage + 0x500ULL;
  constexpr Addr kUserStackTop = 0x7F00ULL;

  constexpr Addr kPml4 = 0x8000ULL;
  constexpr Addr kPdpt = 0x9000ULL;
  constexpr Addr kPd = 0xA000ULL;
  constexpr Addr kPt = 0xB000ULL;

  constexpr Addr kDemandVa = 0x0002'0000ULL;
  constexpr Addr kDemandPa = 0x0003'0000ULL;
  constexpr uint64_t kPayload = 0xCAFE'BABE'1234'5678ULL;
  constexpr uint64_t kSyscallDelta = 0x42ULL;
  constexpr uint64_t kUserDelta = 0x11ULL;

  AddressSpace bus(kDramBase, kDramSize);

  // Build 4-level identity page tables (leaving `kDemandVa` initially unmapped).
  WriteU64Phys(bus, kPml4 + 0U * 8U, kPdpt | kPteP | kPteRw | kPteU);
  WriteU64Phys(bus, kPdpt + 0U * 8U, kPd | kPteP | kPteRw | kPteU);
  WriteU64Phys(bus, kPd + 0U * 8U, kPt | kPteP | kPteRw | kPteU);

  for (Addr p = 0x1ULL; p <= 0xBULL; ++p) {
    uint64_t flags = kPteP | kPteRw;
    if (p == 0x4ULL || p == 0x7ULL) {
      flags |= kPteU;  // User text (`0x4000`) and user stack (`0x7000`).
    }
    WriteU64Phys(bus, kPt + p * 8U, (p << 12) | flags);
  }
  // Explicitly leave PT entry for `kDemandVa` (`0x20`) not present (`0`).
  WriteU64Phys(bus, kPt + (kDemandVa >> 12) * 8U, 0ULL);

  // GDT layout matching `SYSCALL`/`SYSRETQ` (`STAR[47:32]=0x08`, `STAR[63:48]=0x10`):
  //   0x00: null
  //   0x08: Ring 0 64-bit code (`L=1, DPL=0`)
  //   0x10: Ring 0 data (`D/B=1, DPL=0`)
  //   0x18: Ring 3 data (`D/B=1, DPL=3`) -> SS = 0x1B
  //   0x20: Ring 3 64-bit code (`L=1, DPL=3`) -> CS = 0x23
  //   0x28: 64-bit available TSS descriptor (16 bytes)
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

  // TSS64.RSP0 at offset 4.
  uint8_t* tss_rsp0 = bus.DramHostPtr(kTssBase + 4U, 8U);
  EXPECT_NE(tss_rsp0, nullptr);
  std::memcpy(tss_rsp0, &kKernelStackTop, 8U);

  // IDT64 vector 14 (`#PF`) -> interrupt gate `0x8E`, selector `0x08`.
  WriteIdtGate64(bus, kIdtBase, 14U, kPfHandler, 0x08U, 0x8EU);
  const uint16_t idtr_limit = 0x01FFU;
  uint8_t* idtr_ptr = bus.DramHostPtr(kIdtrDesc, 10U);
  EXPECT_NE(idtr_ptr, nullptr);
  std::memcpy(idtr_ptr, &idtr_limit, 2U);
  std::memcpy(idtr_ptr + 2U, &kIdtBase, 8U);

  // Kernel entry (`0x1000`): load IDTR/TR, enable `SYSCALL`/`SYSRETQ`, `IRETQ` to Ring 3.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RSP, kKernelStackTop);
    a.MovRegImm64(X86Gpr::RAX, kIdtrDesc);
    EmitLidtRax(a);
    a.MovRegImm32(X86Gpr::RAX, 0x28U);
    EmitLtrAx(a);

    auto emit_wrmsr = [&](uint32_t msr, uint64_t val) {
      a.MovRegImm32(X86Gpr::RCX, msr);
      a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
      a.MovRegImm32(X86Gpr::RDX, static_cast<uint32_t>(val >> 32));
      a.Wrmsr();
    };
    emit_wrmsr(prism::kX86MsrEfer, prism::kX86EferLme | prism::kX86EferLma | prism::kX86EferSce);
    emit_wrmsr(prism::kX86MsrStar, (0x0010ULL << 48) | (0x0008ULL << 32));
    emit_wrmsr(prism::kX86MsrLstar, kSyscallHandler);
    emit_wrmsr(prism::kX86MsrSfmask, prism::kX86RflagsIf);

    a.Xor(4U, X86Gpr::R8, X86Gpr::R8);    // syscall completion flag = 0
    a.Xor(4U, X86Gpr::R12, X86Gpr::R12);  // #PF count = 0

    // Push Ring-3 `IRETQ` frame: SS, RSP, RFLAGS, CS, RIP.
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

  // `#PF` handler (`0x2000`): records CR2/error code, maps `kDemandVa -> kDemandPa`,
  // executes `INVLPG [R10]`, increments `R12`, pops error code, and executes `IRETQ`
  // while preserving user GPRs (`RBX`, `RDX`) across the fault!
  {
    X86Asm a;
    a.MovFromCr(X86Gpr::R10, 2U);  // R10 = faulting linear address
    a.Pop(X86Gpr::R9);             // R9 = #PF error code (R11 is clobbered by SYSCALL)
    a.Push(X86Gpr::RBX);
    a.Push(X86Gpr::RDX);
    a.MovRegImm64(X86Gpr::RBX, kPt + (kDemandVa >> 12) * 8U);
    a.MovRegImm64(X86Gpr::RDX, kDemandPa | kPteP | kPteRw | kPteU);
    a.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
    EmitInvlpgR10(a);
    a.Inc(8U, X86Gpr::R12);
    a.Pop(X86Gpr::RDX);
    a.Pop(X86Gpr::RBX);
    a.Iretq();
    WriteBytesPhys(bus, kPfHandler, a.Bytes());
  }

  // `SYSCALL` handler (`0x3000`):
  //   - First call (`R8 == 0`): records saved user RIP (`RCX`) in `R13`, arg in `R14`,
  //     adds `RDI` into `RAX` / `R15`, sets `R8 = 1`, and returns via `SYSRETQ`.
  //   - Second call (`R8 != 0`): halts cleanly in Ring 0 via `HLT`.
  {
    X86Asm a;
    a.CmpImm(8U, X86Gpr::R8, 0);
    const size_t jne_disp = a.Size() + 2U;
    a.JccRel32(5U /*JNE*/, 0);
    a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RCX);
    a.MovRegReg(8U, X86Gpr::R14, X86Gpr::RAX);
    a.Add(8U, X86Gpr::RAX, X86Gpr::RDI);
    a.MovRegReg(8U, X86Gpr::R15, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::R8, 1U);
    EmitSysretq(a);

    const size_t halt_off = a.Size();
    a.Hlt();
    std::vector<uint8_t> code = a.Bytes();
    WriteRel32(code, jne_disp, halt_off);
    WriteBytesPhys(bus, kSyscallHandler, code);
  }

  // Ring 3 user entry (`0x4000`):
  //   - Writes `kPayload` to unmapped `kDemandVa` (triggers demand `#PF`, retried after map).
  //   - Reads it back, adds `kUserDelta`, invokes `SYSCALL` with `RDI = kSyscallDelta`.
  //   - Stores returned `RAX` to `[kDemandVa + 8]`, then invokes `SYSCALL` again to halt.
  Addr expected_user_ret_rip = 0ULL;
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RBX, kDemandVa);
    a.MovRegImm64(X86Gpr::RAX, kPayload);
    a.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);
    a.AddImm(8U, X86Gpr::RAX, static_cast<int32_t>(kUserDelta));
    a.MovRegImm32(X86Gpr::RDI, static_cast<uint32_t>(kSyscallDelta));
    a.Syscall();
    expected_user_ret_rip = kUserEntry + a.Size();
    a.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
    a.Syscall();
    WriteBytesPhys(bus, kUserEntry, a.Bytes());
  }

  X86TestHarness h(bus, /*io=*/nullptr, use_jit);
  CpuBootParams boot{};
  boot.entry_pc = kKernelEntry;
  boot.arch_boot_args[1] = kPml4;
  boot.arch_boot_args[2] = kGdtBase;
  h.Boot(boot);
  h.RunUntilHlt();

  Ring3RunResult out{};
  out.cpu = h.ctx.cpu;
  (void)bus.ReadPhys(kDemandPa, 8U, out.val0);
  (void)bus.ReadPhys(kDemandPa + 8U, 8U, out.val1);
  out.final_cpl = h.x86->SysRegs().Cpl();
  out.halted = h.x86->IsWfiRequested();
  EXPECT_EQ(out.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], expected_user_ret_rip);
  return out;
}

TEST(X86BareMetalTest, PagingRing3SyscallSysretAndDemandPageFault) {
  const Ring3RunResult ir = RunRing3SyscallAndDemandPf(/*use_jit=*/false);
  const Ring3RunResult jit = RunRing3SyscallAndDemandPf(/*use_jit=*/true);

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);
  EXPECT_EQ(ir.final_cpl, 0U);
  EXPECT_EQ(jit.final_cpl, 0U);

  // Demand `#PF` fired exactly once on user write to non-present `0x20000`.
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R10)], 0x0002'0000ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x6ULL);  // U=1, W=1, P=0
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 1ULL);
  EXPECT_EQ(ir.val0, 0xCAFE'BABE'1234'5678ULL);
  EXPECT_EQ(ir.val1, 0xCAFE'BABE'1234'5678ULL + 0x11ULL + 0x42ULL);
  EXPECT_EQ(jit.val0, ir.val0);
  EXPECT_EQ(jit.val1, ir.val1);

  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.cpu.gpr[r], ir.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
}

struct StraddleSmcResult {
  prism::CpuState cpu{};
  bool non_straddle_ok = false;
  bool straddle_flag_ok = false;
  size_t smc_page1_hits = 0U;
  size_t smc_page0_hits = 0U;
  uint64_t page_invalidations = 0ULL;
  bool halted = false;
};

StraddleSmcResult RunCrossPageStraddleAndSmc(bool use_jit) {
  constexpr uint64_t kPteP = uint64_t{1} << 0;
  constexpr uint64_t kPteRw = uint64_t{1} << 1;

  constexpr Addr kPml4 = 0x8000ULL;
  constexpr Addr kPdpt = 0x9000ULL;
  constexpr Addr kPd = 0xA000ULL;
  constexpr Addr kPt = 0xB000ULL;

  constexpr Addr kPage0 = 0x10000ULL;
  constexpr Addr kPage1 = 0x11000ULL;
  constexpr Addr kDriver = 0x12000ULL;
  constexpr Addr kStraddlePc = 0x10FFBULL;

  AddressSpace bus(kDramBase, kDramSize);
  WriteU64Phys(bus, kPml4, kPdpt | kPteP | kPteRw);
  WriteU64Phys(bus, kPdpt, kPd | kPteP | kPteRw);
  WriteU64Phys(bus, kPd, kPt | kPteP | kPteRw);
  WriteU64Phys(bus, kPt + (kPage0 >> 12) * 8U, kPage0 | kPteP | kPteRw);
  WriteU64Phys(bus, kPt + (kDriver >> 12) * 8U, kDriver | kPteP | kPteRw);
  // Leave `kPage1` (`0x11000`) explicitly unmapped first!
  WriteU64Phys(bus, kPt + (kPage1 >> 12) * 8U, 0ULL);

  StraddleSmcResult out{};
  X86TestHarness h(bus, /*io=*/nullptr, use_jit);

  // Part A: 5-byte `JMP rel32` at `0x10FFB..0x10FFF` ending cleanly on page 0.
  {
    X86Asm tail;
    const int32_t rel =
        static_cast<int32_t>(static_cast<int64_t>(kDriver) - static_cast<int64_t>(kStraddlePc + 5));
    tail.JmpRel32(rel);
    EXPECT_EQ(tail.Size(), 5U);
    WriteBytesPhys(bus, kStraddlePc, tail.Bytes());

    X86Asm drv;
    drv.MovRegImm32(X86Gpr::R8, 0x1111U);
    drv.Hlt();
    WriteBytesPhys(bus, kDriver, drv.Bytes());

    CpuBootParams boot{};
    boot.entry_pc = kStraddlePc;
    boot.arch_boot_args[1] = kPml4;
    h.Boot(boot);

    // `PrepareTbFetch` must NOT translate `0x11000` when the instruction ends at `0x10FFF`.
    const prism::TbFetchResult fe =
        h.x86->PrepareTbFetch(h.ctx, kStraddlePc, /*has_breakpoints=*/false, /*isa_profile=*/0U,
                              /*mark_before_lookup=*/false, nullptr, /*trace_trap=*/false, nullptr);
    EXPECT_EQ(fe.outcome, prism::TbFetchResult::Outcome::READY);
    EXPECT_FALSE(fe.is_straddle);
    EXPECT_EQ(fe.phys_page1, prism::kInvalidPhysPage);
    EXPECT_EQ(fe.spec_flags & prism::kTbSpecFlagStraddle, 0U);

    h.RunUntilHlt();
    out.non_straddle_ok =
        h.x86->IsWfiRequested() && (h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R8)] == 0x1111ULL);
  }

  // Part B: map `kPage1` (`0x11000`), install 7-byte straddling `MOV RAX, imm32`
  // (`48 C7 C0 11 22 33 44`) at `0x10FFB..0x11001` followed by `JMP kDriver` at `0x11002`.
  WriteU64Phys(bus, kPt + (kPage1 >> 12) * 8U, kPage1 | kPteP | kPteRw);
  {
    X86Asm straddle;
    EmitMovRaxImm32(straddle, 0x4433'2211U);
    EXPECT_EQ(straddle.Size(), 7U);
    const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(kDriver) -
                                             static_cast<int64_t>(kStraddlePc + 7U + 5U));
    straddle.JmpRel32(rel);
    WriteBytesPhys(bus, kStraddlePc, straddle.Bytes());

    // Driver at `0x12000` runs 3 passes over the straddling instruction:
    //   - Pass 0: records `R9 = RAX` (`0x44332211`), patches page-1 bytes
    //     `[0x11000..0x11001]` from `33 44` to `55 66`, loops back to `kStraddlePc`.
    //   - Pass 1: records `R10 = RAX` (`0x66552211`), patches page-0 byte
    //     `[0x10FFE]` from `11` to `AA`, loops back to `kStraddlePc`.
    //   - Pass 2: records `R11 = RAX` (`0x665522AA`), executes `HLT`.
    X86Asm d;
    d.CmpImm(8U, X86Gpr::RCX, 0);
    const size_t jne0 = d.Size() + 2U;
    d.JccRel32(5U /*JNE*/, 0);
    d.MovRegReg(8U, X86Gpr::R9, X86Gpr::RAX);
    d.MovRegImm64(X86Gpr::RBX, kPage1);
    d.MovRegImm32(X86Gpr::RDX, 0x6655U);
    d.StoreMem(2U, X86Gpr::RBX, 0, X86Gpr::RDX);
    d.Inc(8U, X86Gpr::RCX);
    d.MovRegImm64(X86Gpr::RBX, kStraddlePc);
    d.JmpReg(X86Gpr::RBX);

    const size_t pass1 = d.Size();
    d.CmpImm(8U, X86Gpr::RCX, 1);
    const size_t jne1 = d.Size() + 2U;
    d.JccRel32(5U /*JNE*/, 0);
    d.MovRegReg(8U, X86Gpr::R10, X86Gpr::RAX);
    d.MovRegImm64(X86Gpr::RBX, kStraddlePc + 3U);  // `0x10FFE` (page 0)
    d.MovRegImm32(X86Gpr::RDX, 0xAAU);
    d.StoreMem(1U, X86Gpr::RBX, 0, X86Gpr::RDX);
    d.Inc(8U, X86Gpr::RCX);
    d.MovRegImm64(X86Gpr::RBX, kStraddlePc);
    d.JmpReg(X86Gpr::RBX);

    const size_t pass2 = d.Size();
    d.MovRegReg(8U, X86Gpr::R11, X86Gpr::RAX);
    d.Hlt();

    std::vector<uint8_t> drv_bytes = d.Bytes();
    WriteRel32(drv_bytes, jne0, pass1);
    WriteRel32(drv_bytes, jne1, pass2);
    WriteBytesPhys(bus, kDriver, drv_bytes);
  }

  // Fresh boot after replacing Part A code pages with Part B straddle code.
  h.smc_writes.clear();
  if (use_jit) {
    h.ctx.engine->FlushAll(h.ctx);
    bus.ClearAllCodePages(0U);
  }
  CpuBootParams boot{};
  boot.entry_pc = kStraddlePc;
  boot.arch_boot_args[1] = kPml4;
  h.Boot(boot);
  h.x86->FlushAllTlb(h.ctx);

  const prism::TbFetchResult fe_straddle =
      h.x86->PrepareTbFetch(h.ctx, kStraddlePc, /*has_breakpoints=*/false, /*isa_profile=*/0U,
                            /*mark_before_lookup=*/false, nullptr, /*trace_trap=*/false, nullptr);
  out.straddle_flag_ok = (fe_straddle.outcome == prism::TbFetchResult::Outcome::READY) &&
                         fe_straddle.is_straddle && (fe_straddle.phys_page1 == kPage1) &&
                         ((fe_straddle.spec_flags & prism::kTbSpecFlagStraddle) != 0U);

  h.RunUntilHlt();
  out.cpu = h.ctx.cpu;
  out.halted = h.x86->IsWfiRequested();
  out.page_invalidations = h.ctx.stats.page_invalidations;
  for (Addr pa : h.smc_writes) {
    if ((pa & ~prism::kPageMask) == kPage1) {
      ++out.smc_page1_hits;
    } else if ((pa & ~prism::kPageMask) == kPage0) {
      ++out.smc_page0_hits;
    }
  }
  return out;
}

TEST(X86BareMetalTest, CrossPageStraddleTbAndSelfModifyingCode) {
  const StraddleSmcResult ir = RunCrossPageStraddleAndSmc(/*use_jit=*/false);
  const StraddleSmcResult jit = RunCrossPageStraddleAndSmc(/*use_jit=*/true);

  ASSERT_TRUE(ir.non_straddle_ok);
  ASSERT_TRUE(jit.non_straddle_ok);
  ASSERT_TRUE(ir.straddle_flag_ok);
  ASSERT_TRUE(jit.straddle_flag_ok);
  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);

  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x4433'2211ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R10)], 0x6655'2211ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R11)], 0x6655'22AAULL);

  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x4433'2211ULL);
  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R10)], 0x6655'2211ULL);
  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R11)], 0x6655'22AAULL);

  // Under JIT, overwriting both page 1 and page 0 of the straddling TB must
  // trigger `on_code_page_write` and invalidate the cached straddle TB.
  EXPECT_GE(jit.smc_page1_hits, 1U);
  EXPECT_GE(jit.smc_page0_hits, 1U);
  EXPECT_GE(jit.page_invalidations, 2ULL);
}

TEST(X86BareMetalTest, X86CpuGdbContractAndSipiReset) {
  AddressSpace bus(kDramBase, kDramSize);
  CpuContext ctx(1U);
  auto cpu = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/1U);
  X86Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);

  // Secondary AP starts powered off waiting for SIPI.
  CpuBootParams boot{};
  boot.entry_pc = 0x1000ULL;
  boot.secondary_start_off = true;
  ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
  EXPECT_TRUE(raw->IsPoweredOff());
  EXPECT_FALSE(raw->HasPendingPowerOn());
  EXPECT_EQ(raw->FormatThreadExtraInfo(ctx), "CPU 1 (OFF)");

  ASSERT_TRUE(raw->RequestSipi(0x08U));
  EXPECT_TRUE(raw->HasPendingPowerOn());
  ASSERT_TRUE(raw->ConsumePendingPowerOn(ctx));
  EXPECT_FALSE(raw->IsPoweredOff());
  EXPECT_EQ(raw->SysRegs().ExecMode(), prism::X86ExecMode::REAL_16);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0800U);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).base, 0x8000ULL);
  EXPECT_EQ(ctx.cpu.pc, 0x8000ULL);

  // Canonical i386:x86-64 GDB register contract (`0..56`, 536 bytes total).
  EXPECT_EQ(raw->Arch(), GuestArch::X86_64);
  EXPECT_EQ(raw->GdbCoreRegCount(), 57U);
  EXPECT_EQ(raw->GdbPcRegNum(), 16U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(0U), 8U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(16U), 8U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(17U), 4U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(18U), 4U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(24U), 10U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(32U), 4U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(40U), 16U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(56U), 4U);

  const auto xml = raw->BuildGdbTargetXmlMap();
  ASSERT_EQ(xml.size(), 5U);
  ASSERT_TRUE(xml.contains("target.xml"));
  ASSERT_TRUE(xml.contains("64bit-core.xml"));
  ASSERT_TRUE(xml.contains("64bit-sse.xml"));
  ASSERT_TRUE(xml.contains("64bit-segments.xml"));
  ASSERT_TRUE(xml.contains("x86_64-sysregs.xml"));
  EXPECT_NE(xml.at("target.xml").find("i386:x86-64"), std::string::npos);

  const std::vector<uint8_t> rax_in = {0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB, 0x90};
  ASSERT_TRUE(raw->WriteGdbReg(ctx, 0U, rax_in));
  std::vector<uint8_t> rax_out;
  ASSERT_TRUE(raw->ReadGdbReg(ctx, 0U, rax_out));
  EXPECT_EQ(rax_out, rax_in);

  const std::vector<uint8_t> eflags_in = {0x46, 0x02, 0x00, 0x00};  // PF|ZF|IF|reserved1
  ASSERT_TRUE(raw->WriteGdbReg(ctx, 17U, eflags_in));
  std::vector<uint8_t> eflags_out;
  ASSERT_TRUE(raw->ReadGdbReg(ctx, 17U, eflags_out));
  EXPECT_EQ(eflags_out, eflags_in);

  const std::vector<uint8_t> payload = {0xDE, 0xAD, 0xBE, 0xEF};
  ASSERT_TRUE(raw->DebugWriteMemory(ctx, 0x2000ULL, payload));
  std::vector<uint8_t> readback;
  ASSERT_TRUE(raw->DebugReadMemory(ctx, 0x2000ULL, payload.size(), readback));
  EXPECT_EQ(readback, payload);
}

// Lightweight stub `X86ApicTarget` for verifying `HLT`, `IF`, NMI, IRQ, timer
// deadline, and triple-fault wake semantics in `X86Cpu`.
class StubApicTarget final : public prism::X86ApicTarget {
 public:
  uint8_t ReadTpr() const noexcept override { return tpr; }
  void WriteTpr(uint8_t v) noexcept override { tpr = v; }
  uint64_t ReadApicBase() const noexcept override { return apic_base; }
  void WriteApicBase(uint64_t v) noexcept override { apic_base = v; }
  uint64_t ReadTscDeadline() const noexcept override { return tsc_deadline; }
  void WriteTscDeadline(uint64_t v) noexcept override { tsc_deadline = v; }

  bool AcknowledgePendingVector(uint8_t& vector_out) noexcept override {
    if (!has_irq) {
      return false;
    }
    vector_out = irq_vector;
    has_irq = false;
    return true;
  }

  bool HasPendingInterrupt(bool if_enabled) const noexcept override {
    return if_enabled && has_irq;
  }

  bool HasPendingNmi() const noexcept override { return has_nmi; }
  void ConsumePendingNmi() noexcept override { has_nmi = false; }
  uint64_t TimerDeadline() const noexcept override { return timer_deadline; }

  uint8_t tpr = 0U;
  uint64_t apic_base = prism::X86SysRegBank::kDefaultApicBase | prism::X86SysRegBank::kApicBaseBsp;
  uint64_t tsc_deadline = 0ULL;
  uint64_t timer_deadline = std::numeric_limits<uint64_t>::max();
  uint8_t irq_vector = 0x40U;
  bool has_irq = false;
  bool has_nmi = false;
};

TEST(X86BareMetalTest, HltWakeIrqTripleFaultAndAtomicSipi) {
  constexpr Addr kCodePc = 0x1000ULL;
  constexpr Addr kHandlerPc = 0x2000ULL;
  constexpr Addr kIdtBase = 0x3000ULL;
  constexpr Addr kGdtBase = 0x3800ULL;
  constexpr Addr kStackTop = 0x4FF0ULL;
  constexpr uint64_t kTimerDeadline = 1234ULL;

  AddressSpace bus(kDramBase, kDramSize);
  // Populate Ring-0 64-bit code/data descriptors in GDT for IDT64 delivery.
  WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9BU, 0xA0U));
  WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x93U, 0xC0U));

  StubApicTarget apic;
  apic.timer_deadline = kTimerDeadline;

  CpuContext ctx(0U);
  auto cpu = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/0U, /*io_ports=*/nullptr,
                                      /*on_code_page_write=*/nullptr, /*smp_mode=*/false,
                                      /*tsc_source=*/nullptr, &apic);
  X86Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);
  ctx.engine = prism::CreateIrInterpExecutionEngine(ExecutionOptions{});

  CpuRuntimeHooks hooks{};
  hooks.bus = &bus;
  raw->BindRuntimeHooks(ctx, hooks);

  // Set up minimal IDT64 entries for NMI (2) and external IRQ (0x40).
  WriteIdtGate64(bus, kIdtBase, static_cast<uint8_t>(prism::X86Exception::NMI), kHandlerPc, 0x08U,
                 0x8EU);
  WriteIdtGate64(bus, kIdtBase, 0x40U, kHandlerPc, 0x08U, 0x8EU);

  // 1. `CLI; HLT` (`IF == 0`): maskable IRQ and timer must NOT wake; NMI MUST wake
  //    and `DeliverPendingIrq` must clear `hlt_requested`.
  {
    X86Asm a;
    a.Cli().Hlt();
    WriteBytesPhys(bus, kCodePc, a.Bytes());

    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    boot.arch_boot_args[2] = kGdtBase;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kStackTop;
    raw->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x07FFU});

    ASSERT_TRUE(ctx.engine->RunSlice(ctx, 16U, nullptr).IsOk());
    EXPECT_TRUE(raw->IsWfiRequested());
    EXPECT_FALSE(raw->Env().hlt_if_enabled);

    apic.has_irq = true;
    EXPECT_FALSE(raw->HasWfiWakeEvent());
    uint64_t snap_deadline = 0ULL;
    EXPECT_EQ(raw->SnapshotWfiWakeMask(snap_deadline), prism::kX86WfiWakeNmi);
    EXPECT_EQ(snap_deadline, std::numeric_limits<uint64_t>::max());
    EXPECT_FALSE(raw->DeliverPendingIrq(ctx, false, nullptr));
    EXPECT_TRUE(raw->IsWfiRequested());

    apic.has_nmi = true;
    EXPECT_TRUE(raw->HasWfiWakeEvent());
    EXPECT_TRUE(raw->DeliverPendingIrq(ctx, false, nullptr));
    EXPECT_FALSE(raw->IsWfiRequested());
    EXPECT_FALSE(apic.has_nmi);
    EXPECT_EQ(ctx.cpu.pc, kHandlerPc);
  }

  // 2. `STI; HLT` (`IF == 1`): maskable IRQ and timer wake cleanly, and
  //    `DeliverPendingIrq` clears `hlt_requested` when consuming the sole IRQ.
  {
    X86Asm a;
    a.Sti().Hlt();
    WriteBytesPhys(bus, kCodePc, a.Bytes());

    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    boot.arch_boot_args[2] = kGdtBase;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kStackTop;
    raw->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x07FFU});

    // Execute `STI` and `HLT` (note `STI` ends the slice in `HelperX86CliSti`).
    ASSERT_TRUE(ctx.engine->RunSlice(ctx, 16U, nullptr).IsOk());
    ASSERT_TRUE(ctx.engine->RunSlice(ctx, 16U, nullptr).IsOk());
    EXPECT_TRUE(raw->IsWfiRequested());
    EXPECT_TRUE(raw->Env().hlt_if_enabled);

    uint64_t snap_deadline = 0ULL;
    EXPECT_EQ(raw->SnapshotWfiWakeMask(snap_deadline),
              prism::kX86WfiWakeNmi | prism::kX86WfiWakeMaskable);
    EXPECT_EQ(snap_deadline, kTimerDeadline);

    apic.has_irq = true;
    EXPECT_TRUE(raw->HasWfiWakeEvent());
    EXPECT_TRUE(raw->DeliverPendingIrq(ctx, false, nullptr));
    EXPECT_FALSE(raw->IsWfiRequested());
    EXPECT_FALSE(apic.has_irq);
    EXPECT_EQ(ctx.cpu.pc, kHandlerPc);
  }

  // 3. Triple fault keeps the vCPU in shutdown even with NMI, IRQ, and a past
  //    timer deadline armed; `ResetToBoot` clears shutdown.
  {
    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    raw->SysRegs().SetIdtr(prism::X86DescTable{0ULL, 0U});
    prism::X86Rflags(ctx.cpu) |= prism::kX86RflagsIf;

    raw->DeliverPendingTrap(ctx, prism::MakeX86Exception(prism::X86Exception::UD), false, nullptr);
    EXPECT_TRUE(raw->IsTripleFaulted());
    EXPECT_TRUE(raw->IsWfiRequested());

    apic.has_nmi = true;
    apic.has_irq = true;
    apic.timer_deadline = 10ULL;
    EXPECT_FALSE(raw->HasWfiWakeEvent());
    EXPECT_FALSE(raw->DeliverPendingIrq(ctx, false, nullptr));
    uint64_t snap_deadline = 0ULL;
    EXPECT_EQ(raw->SnapshotWfiWakeMask(snap_deadline), 0ULL);
    EXPECT_EQ(snap_deadline, std::numeric_limits<uint64_t>::max());
    uint64_t next_deadline = 0ULL;
    EXPECT_FALSE(raw->ComputeNextTimerDeadline(100ULL, 5ULL, true, next_deadline));
    EXPECT_EQ(next_deadline, std::numeric_limits<uint64_t>::max());

    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    EXPECT_FALSE(raw->IsTripleFaulted());
    EXPECT_FALSE(raw->IsWfiRequested());
  }

  // 4. Atomic `power_state_` SIPI transitions reject duplicate/running SIPIs
  //    and preserve the winning vector without TOCTOU tearing.
  {
    CpuContext ap_ctx(1U);
    auto ap_cpu = std::make_unique<X86Cpu>(bus, ap_ctx.tlb, /*cpu_id=*/1U);
    X86Cpu* ap = ap_cpu.get();
    ap_ctx.arch = std::move(ap_cpu);

    CpuBootParams ap_boot{};
    ap_boot.entry_pc = kCodePc;
    ap_boot.secondary_start_off = true;
    ap_ctx.ResetToBoot(ap_boot, /*is_warm_reboot=*/false);
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_FALSE(ap->HasPendingPowerOn());

    EXPECT_TRUE(ap->RequestSipi(0x0AU));
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_TRUE(ap->HasPendingPowerOn());
    // Duplicate SIPI while pending must fail rather than overwriting the vector.
    EXPECT_FALSE(ap->RequestSipi(0x0BU));

    EXPECT_TRUE(ap->ConsumePendingPowerOn(ap_ctx));
    EXPECT_FALSE(ap->IsPoweredOff());
    EXPECT_FALSE(ap->HasPendingPowerOn());
    EXPECT_EQ(ap->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0A00U);
    EXPECT_EQ(ap->SysRegs().Seg(prism::X86Seg::CS).base, 0xA000ULL);
    // Second consume and SIPI while running must both fail cleanly.
    EXPECT_FALSE(ap->ConsumePendingPowerOn(ap_ctx));
    EXPECT_FALSE(ap->RequestSipi(0x0CU));

    // RequestInit() on kPowerOff is an idempotent no-op.
    ap->SetPoweredOff(true);
    ap->RequestInit();
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_FALSE(ap->HasPendingPowerOn());
    EXPECT_FALSE(ap->ConsumePendingPowerOn(ap_ctx));

    // RequestInit() on kPowerRunning enters kPowerInitPending; ConsumePendingPowerOn()
    // resets to Real Mode at CS=0 and parks in kPowerOff (returns false).
    ap->SetPoweredOff(false);
    ap_ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RAX)] = 0xDEAD'BEEFULL;
    ap_ctx.cpu.pc = 0x1234'5678ULL;
    ap->RequestInit();
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_FALSE(ap->HasPendingPowerOn());
    EXPECT_FALSE(ap->ConsumePendingPowerOn(ap_ctx));
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_EQ(ap_ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RAX)], 0ULL);
    EXPECT_EQ(ap->SysRegs().Seg(prism::X86Seg::CS).selector, 0U);
    EXPECT_EQ(ap_ctx.cpu.pc, 0ULL);

    // SIPI arriving immediately after INIT (while kPowerInitPending is still unconsumed)
    // must NOT be dropped and must boot with the winning SIPI vector.
    ap->SetPoweredOff(false);
    ap->RequestInit();
    EXPECT_TRUE(ap->RequestSipi(0x09U));
    EXPECT_TRUE(ap->HasPendingPowerOn());
    EXPECT_FALSE(ap->RequestSipi(0x0DU));  // Duplicate SIPI rejected.
    EXPECT_TRUE(ap->ConsumePendingPowerOn(ap_ctx));
    EXPECT_FALSE(ap->IsPoweredOff());
    EXPECT_EQ(ap->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0900U);
    EXPECT_EQ(ap_ctx.cpu.pc, 0x9000ULL);
  }
}

TEST(X86BareMetalTest, LinuxBootParamsHandoffAndNumCpusTopology) {
  AddressSpace bus(kDramBase, kDramSize);
  CpuContext ctx(0U);
  auto cpu = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/0U, /*io_ports=*/nullptr,
                                      /*on_code_page_write=*/nullptr, /*smp_mode=*/false,
                                      /*tsc_source=*/nullptr, /*apic_target=*/nullptr,
                                      /*num_cpus=*/4U);
  X86Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);

  // Constructor forwards `num_cpus` to `X86SysRegBank` CPUID topology leaves.
  EXPECT_EQ(raw->SysRegs().NumCpus(), 4U);
  const auto leaf1 = raw->SysRegs().ExecuteCpuid(0x01U, 0U);
  EXPECT_EQ((leaf1.ebx >> 16) & 0xFFU, 4U);
  EXPECT_NE(leaf1.edx & (1U << 28), 0U);
  EXPECT_EQ(raw->SysRegs().ExecuteCpuid(0x0BU, 1U).ebx, 4U);

  constexpr Addr kEntryPc = 0x0010'0000ULL;
  constexpr Addr kCr3 = 0x0000'2000ULL;
  constexpr Addr kGdtBase = 0x0000'1000ULL;
  constexpr Addr kBootParams = 0x0001'0000ULL;

  // 1. Linux 64-bit `bzImage` handoff (`boot_params_addr != 0`).
  CpuBootParams linux_boot{};
  linux_boot.entry_pc = kEntryPc;
  linux_boot.arch_boot_args[0] = kBootParams;
  linux_boot.arch_boot_args[1] = kCr3;
  linux_boot.arch_boot_args[2] = kGdtBase;
  ctx.ResetToBoot(linux_boot, /*is_warm_reboot=*/false);

  namespace segf = prism::x86_seg_flag;
  const uint32_t expected_cs_flags =
      segf::kP | segf::kS | segf::kG | segf::kL | segf::kTypeCodeReadExec;
  const uint32_t expected_ds_flags =
      segf::kP | segf::kS | segf::kG | segf::kDb | segf::kTypeDataReadWrite;

  EXPECT_EQ(ctx.cpu.pc, kEntryPc);
  EXPECT_EQ(raw->SysRegs().Cr3(), kCr3);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).selector, 0x10U);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).flags, expected_cs_flags);
  for (prism::X86Seg seg : {prism::X86Seg::DS, prism::X86Seg::ES, prism::X86Seg::SS,
                            prism::X86Seg::FS, prism::X86Seg::GS}) {
    EXPECT_EQ(raw->SysRegs().Seg(seg).selector, 0x18U);
    EXPECT_EQ(raw->SysRegs().Seg(seg).flags, expected_ds_flags);
  }
  EXPECT_EQ(raw->SysRegs().Gdtr().base, kGdtBase);
  EXPECT_EQ(raw->SysRegs().Gdtr().limit, 0x1FU);
  EXPECT_EQ(ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], 0x0000'FF00ULL);
  EXPECT_EQ(ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSI)], kBootParams);

  // 2. Bare-metal ELF64 (`boot_params_addr == 0`) stays unchanged.
  CpuBootParams elf_boot{};
  elf_boot.entry_pc = kEntryPc;
  elf_boot.arch_boot_args[0] = 0ULL;
  elf_boot.arch_boot_args[1] = kCr3;
  elf_boot.arch_boot_args[2] = kGdtBase;
  ctx.ResetToBoot(elf_boot, /*is_warm_reboot=*/false);

  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).selector, 0x08U);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).flags, expected_cs_flags);
  for (prism::X86Seg seg : {prism::X86Seg::DS, prism::X86Seg::ES, prism::X86Seg::SS,
                            prism::X86Seg::FS, prism::X86Seg::GS}) {
    EXPECT_EQ(raw->SysRegs().Seg(seg).selector, 0x10U);
    EXPECT_EQ(raw->SysRegs().Seg(seg).flags, expected_ds_flags);
  }
  EXPECT_EQ(raw->SysRegs().Gdtr().base, kGdtBase);
  EXPECT_EQ(raw->SysRegs().Gdtr().limit, 0xFFFFU);
  EXPECT_EQ(ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], 0ULL);
  EXPECT_EQ(ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSI)], 0ULL);
}

TEST(X86BareMetalTest, RetfqSameAndOuterPrivilegeAndInvalidCsFault) {
  auto bus_res = AddressSpace::Create(kDramBase, kDramSize);
  ASSERT_TRUE(bus_res.IsOk()) << bus_res.GetStatus().Message();
  AddressSpace bus = std::move(bus_res.Value());

  constexpr Addr kGdtBase = 0x1000ULL;
  constexpr Addr kCodePc = 0x2000ULL;
  constexpr Addr kStackTop = 0x8000ULL;
  constexpr Addr kUserStack = 0x9000ULL;

  // GDT entries:
  //   0x00: null
  //   0x08: kernel 64-bit code (DPL 0)
  //   0x10: kernel 64-bit code (DPL 0, Linux `__BOOT_CS` / `__KERNEL_CS`)
  //   0x18: kernel data (DPL 0)
  //   0x20: user data (DPL 3, selector 0x23)
  //   0x28: user 64-bit code (DPL 3, selector 0x2B)
  const uint64_t gdt[6] = {
      0x0000'0000'0000'0000ULL, 0x00AF'9A00'0000'FFFFULL, 0x00AF'9A00'0000'FFFFULL,
      0x00CF'9200'0000'FFFFULL, 0x00CF'F200'0000'FFFFULL, 0x00AF'FA00'0000'FFFFULL,
  };
  for (size_t i = 0; i < 6U; ++i) {
    WriteU64Phys(bus, kGdtBase + i * 8U, gdt[i]);
  }

  // 1. Same-privilege `lretq` (`48 CB`) + `retfq 8` (`48 CA 08 00`) under both IR and JIT.
  //    Code at `0x2000`:
  //      0x2000: 6A 10                   push 0x10
  //      0x2002: 48 8D 05 03 00 00 00    lea rax, [rip + 3]  ; -> 0x200C
  //      0x2009: 50                      push rax
  //      0x200A: 48 CB                   lretq
  //      0x200C: 6A 00                   push 0              ; 8-byte arg discarded by `retfq 8`
  //      0x200E: 6A 08                   push 0x08
  //      0x2010: 48 8D 05 05 00 00 00    lea rax, [rip + 5]  ; -> 0x201C
  //      0x2017: 50                      push rax
  //      0x2018: 48 CA 08 00             retfq 8
  //      0x201C: 48 C7 C3 42 00 00 00    mov rbx, 0x42
  //      0x2023: F4                      hlt
  const std::vector<uint8_t> same_priv_code = {
      0x6A, 0x10, 0x48, 0x8D, 0x05, 0x03, 0x00, 0x00, 0x00, 0x50, 0x48, 0xCB,
      0x6A, 0x00, 0x6A, 0x08, 0x48, 0x8D, 0x05, 0x05, 0x00, 0x00, 0x00, 0x50,
      0x48, 0xCA, 0x08, 0x00, 0x48, 0xC7, 0xC3, 0x42, 0x00, 0x00, 0x00, 0xF4,
  };
  WriteBytesPhys(bus, kCodePc, same_priv_code);

  for (const bool use_jit : {false, true}) {
    X86TestHarness h(bus, /*io=*/nullptr, use_jit);
    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    boot.arch_boot_args[2] = kGdtBase;
    h.Boot(boot);
    h.x86->SysRegs().SetGdtr(prism::X86DescTable{kGdtBase, 0x2FU});
    h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kStackTop;

    h.RunUntilHlt();
    EXPECT_TRUE(h.x86->IsWfiRequested()) << (use_jit ? "JIT" : "IR");
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RBX)], 0x42ULL);
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], kStackTop);
    EXPECT_EQ(h.x86->SysRegs().Seg(prism::X86Seg::CS).selector, 0x08U);
    EXPECT_EQ(h.x86->SysRegs().Cpl(), 0U);
  }

  // 2. Outer-privilege `retfq` (CPL 0 -> CPL 3) and null CS `#GP(0)` via `ExecuteX86Retf`.
  {
    CpuContext ctx(0U);
    auto cpu_up = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/0U);
    X86Cpu* raw = cpu_up.get();
    ctx.arch = std::move(cpu_up);
    prism::X86Mmu mmu(bus, ctx.tlb);

    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    boot.arch_boot_args[2] = kGdtBase;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    raw->SysRegs().SetGdtr(prism::X86DescTable{kGdtBase, 0x2FU});

    // Stack frame for CPL 0 -> CPL 3 `retfq 0`: [RIP, CS=0x2B, RSP=kUserStack, SS=0x23].
    const Addr frame = kStackTop - 32U;
    WriteU64Phys(bus, frame + 0U, 0x3000ULL);
    WriteU64Phys(bus, frame + 8U, 0x2BULL);
    WriteU64Phys(bus, frame + 16U, kUserStack);
    WriteU64Phys(bus, frame + 24U, 0x23ULL);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = frame;

    ASSERT_TRUE(prism::ExecuteX86Retf(ctx.cpu, raw->SysRegs(), mmu, /*op_size=*/8U, /*imm16=*/0U));
    EXPECT_EQ(ctx.cpu.pc, 0x3000ULL);
    EXPECT_EQ(ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], kUserStack);
    EXPECT_EQ(raw->SysRegs().Cpl(), 3U);
    EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).selector, 0x2BU);
    EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::SS).selector, 0x23U);
    EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::DS).selector, 0U);

    // Null CS selector raises `#GP(0)`.
    WriteU64Phys(bus, kUserStack - 16U, 0x3000ULL);
    WriteU64Phys(bus, kUserStack - 8U, 0ULL);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kUserStack - 16U;
    EXPECT_FALSE(prism::ExecuteX86Retf(ctx.cpu, raw->SysRegs(), mmu, /*op_size=*/8U, /*imm16=*/0U));
    EXPECT_TRUE(ctx.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(ctx.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
  }
}

TEST(X86BareMetalTest, StiInterruptShadowAcrossPageBoundaryAndSingleStep) {
  auto bus_res = AddressSpace::Create(kDramBase, kDramSize);
  ASSERT_TRUE(bus_res.IsOk()) << bus_res.GetStatus().Message();
  AddressSpace bus = std::move(bus_res.Value());

  struct StubPendingApic final : prism::X86ApicTarget {
    bool irq_pending = true;
    bool nmi_pending = false;
    uint8_t vec = 0x40U;
    uint32_t ack_count = 0U;

    uint8_t ReadTpr() const noexcept override { return 0U; }
    void WriteTpr(uint8_t) noexcept override {}
    uint64_t ReadApicBase() const noexcept override { return 0xFEE0'0900ULL; }
    void WriteApicBase(uint64_t) noexcept override {}
    uint64_t ReadTscDeadline() const noexcept override { return 0ULL; }
    void WriteTscDeadline(uint64_t) noexcept override {}
    bool HasPendingNmi() const noexcept override { return nmi_pending; }
    void ConsumePendingNmi() noexcept override { nmi_pending = false; }
    bool HasPendingInterrupt(bool if_enabled) const noexcept override {
      return if_enabled && irq_pending;
    }
    bool AcknowledgePendingVector(uint8_t& vector_out) noexcept override {
      if (!irq_pending) {
        return false;
      }
      irq_pending = false;
      vector_out = vec;
      ++ack_count;
      return true;
    }
    uint64_t TimerDeadline() const noexcept override {
      return std::numeric_limits<uint64_t>::max();
    }
  };

  // Place `STI` at the final byte of page 2 (`0x2FFF`) and `HLT` at `0x3000`.
  constexpr Addr kGdtBase = 0x1000ULL;
  constexpr Addr kStiPc = 0x2FFFULL;
  constexpr Addr kHltPc = 0x3000ULL;
  constexpr Addr kIdtBase = 0x4000ULL;
  constexpr Addr kIsrPc = 0x5000ULL;
  WriteU64Phys(bus, kGdtBase + 0U, 0ULL);
  WriteU64Phys(bus, kGdtBase + 8U, 0x00AF'9A00'0000'FFFFULL);  // 0x08: 64-bit code
  bus.WritePhys(kStiPc, 1U, 0xFBU);                            // STI
  bus.WritePhys(kHltPc, 1U, 0xF4U);                            // HLT
  bus.WritePhys(kIsrPc, 1U, 0xF4U);                            // ISR: HLT

  // Minimal 64-bit IDT entry for vector `0x40` pointing to `kIsrPc`.
  const Addr gate = kIdtBase + 0x40U * 16U;
  const uint64_t lo = (kIsrPc & 0xFFFFULL) | (uint64_t{0x08U} << 16) | (uint64_t{0x8E00U} << 32) |
                      (((kIsrPc >> 16) & 0xFFFFULL) << 48);
  const uint64_t hi = kIsrPc >> 32;
  WriteU64Phys(bus, gate + 0U, lo);
  WriteU64Phys(bus, gate + 8U, hi);

  for (const bool use_jit : {false, true}) {
    StubPendingApic apic;
    X86TestHarness h(bus, /*io=*/nullptr, use_jit, /*cpu_id=*/0U, &apic);
    CpuBootParams boot{};
    boot.entry_pc = kStiPc;
    boot.arch_boot_args[2] = kGdtBase;
    h.Boot(boot);
    h.x86->SysRegs().SetGdtr(prism::X86DescTable{kGdtBase, 0x1FU});
    h.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
    h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = 0x9000ULL;

    // 1. Execute `STI` at `0x2FFF`: page boundary forces TB exit at `0x3000`.
    auto r1 = h.ctx.engine->RunSlice(h.ctx, 64U, /*breakpoints=*/nullptr);
    ASSERT_TRUE(r1.IsOk());
    EXPECT_EQ(h.ctx.cpu.pc, kHltPc);
    EXPECT_FALSE(h.x86->IsWfiRequested());

    // 2. Immediate `DeliverPendingIrq` at `0x3000` MUST inhibit maskable IRQ due to `STI` shadow.
    EXPECT_FALSE(h.x86->DeliverPendingIrq(h.ctx, false, nullptr));
    EXPECT_EQ(apic.ack_count, 0U);
    EXPECT_EQ(h.ctx.cpu.pc, kHltPc);

    // 3. Next slice executes `HLT` at `0x3000` with `IF = 1`, advancing PC to `0x3001`.
    auto r2 = h.ctx.engine->RunSlice(h.ctx, 64U, /*breakpoints=*/nullptr);
    ASSERT_TRUE(r2.IsOk());
    EXPECT_TRUE(h.x86->IsWfiRequested());
    EXPECT_EQ(h.ctx.cpu.pc, kHltPc + 1ULL);

    // 4. Now the shadow has expired and `DeliverPendingIrq` delivers vector `0x40` cleanly.
    EXPECT_TRUE(h.x86->DeliverPendingIrq(h.ctx, false, nullptr));
    EXPECT_EQ(apic.ack_count, 1U);
    EXPECT_EQ(h.ctx.cpu.pc, kIsrPc);
    EXPECT_FALSE(h.x86->IsWfiRequested());
  }
}

TEST(X86BareMetalTest, Trampoline16To32To64AndRealModeCallFarRetf) {
  // Layout in 4 MiB flat DRAM:
  //   0x08000: 16-bit Real Mode trampoline (`CS = 0x0800, IP = 0 -> linear 0x8000`)
  //   0x08100: 32-bit Protected Mode -> IA-32e Compatibility Mode stage
  //   0x08200: 64-bit Long Mode entry (`CS = 0x10`)
  //   0x08300: 6-byte `lgdtl` pseudo-descriptor & `m16:32` far-jump target
  //   0x09020: Real-mode `CALL FAR` target (`CS = 0x0900, IP = 0x0020`)
  //   0x10000: GDT (`0x08`=code32, `0x10`=code64, `0x18`=data32)
  //   0x20000..0x22000: 4-level page tables identity-mapping `[0, 2 MiB)`
  //                     and mapping `0x0040'0000 -> 0x0003'0000` (proves paging!)
  constexpr Addr kRmBase = 0x08000ULL;
  constexpr Addr kPm32Entry = 0x08100ULL;
  constexpr Addr kLm64Entry = 0x08200ULL;
  constexpr Addr kDataOff = 0x0300ULL;  // `CS:0300` = linear `0x08300`
  constexpr Addr kGdtPtrPa = kRmBase + kDataOff;
  constexpr Addr kFarPtrPa = kRmBase + 0x0310ULL;
  constexpr Addr kRmCallTargetSeg = 0x0900U;
  constexpr Addr kRmCallTargetOff = 0x0020U;
  constexpr Addr kRmCallTargetPa = (kRmCallTargetSeg << 4) + kRmCallTargetOff;
  constexpr Addr kGdtBase = 0x10000ULL;
  constexpr Addr kPml4Pa = 0x20000ULL;
  constexpr Addr kPdptPa = 0x21000ULL;
  constexpr Addr kPdPa = 0x22000ULL;
  constexpr Addr kPtPa = 0x23000ULL;
  constexpr Addr kResultVa = 0x0040'0000ULL;
  constexpr Addr kResultPa = 0x0003'0000ULL;
  constexpr uint64_t kPteP = 1ULL << 0;
  constexpr uint64_t kPteW = 1ULL << 1;
  constexpr uint64_t kPteA = 1ULL << 5;
  constexpr uint64_t kPteD = 1ULL << 6;
  constexpr uint64_t kPtePs = 1ULL << 7;

  // Helper to emit little-endian integers directly into a byte vector.
  auto emit_u16 = [](std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFU));
  };
  auto emit_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) {
      v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFU));
    }
  };
  auto emit_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) {
      v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFU));
    }
  };

  for (const bool use_jit : {false, true}) {
    AddressSpace bus(kDramBase, kDramSize);

    // Build GDT (`0x08` = 32-bit flat code, `0x10` = 64-bit code, `0x18` = 32-bit flat data).
    WriteU64Phys(bus, kGdtBase + 0x00ULL, 0ULL);
    WriteU64Phys(bus, kGdtBase + 0x08ULL, 0x00CF'9A00'0000'FFFFULL);
    WriteU64Phys(bus, kGdtBase + 0x10ULL, 0x00AF'9A00'0000'FFFFULL);
    WriteU64Phys(bus, kGdtBase + 0x18ULL, 0x00CF'9200'0000'FFFFULL);

    // Build 6-byte `lgdtl` pseudo-descriptor at `kGdtPtrPa` and `m16:32` far pointer at
    // `kFarPtrPa`.
    std::vector<uint8_t> gdt_ptr;
    emit_u16(gdt_ptr, 0x001FU);
    emit_u32(gdt_ptr, static_cast<uint32_t>(kGdtBase));
    WriteBytesPhys(bus, kGdtPtrPa, gdt_ptr);

    std::vector<uint8_t> far_ptr;
    emit_u32(far_ptr, static_cast<uint32_t>(kLm64Entry));
    emit_u16(far_ptr, 0x0010U);
    WriteBytesPhys(bus, kFarPtrPa, far_ptr);

    // Build 4-level page tables: identity-map `[0, 2 MiB)` and map `0x400000 -> 0x30000`.
    WriteU64Phys(bus, kPml4Pa, kPdptPa | kPteP | kPteW | kPteA);
    WriteU64Phys(bus, kPdptPa, kPdPa | kPteP | kPteW | kPteA);
    WriteU64Phys(bus, kPdPa + 0U, kPteP | kPteW | kPteA | kPteD | kPtePs);
    WriteU64Phys(bus, kPdPa + 16U, kPtPa | kPteP | kPteW | kPteA);
    WriteU64Phys(bus, kPtPa + 0U, kResultPa | kPteP | kPteW | kPteA | kPteD);

    // Part A: 16-bit Real Mode trampoline (`CS = 0x0800`, linear `0x8000`).
    std::vector<uint8_t> rm_code = {
        0xFA, 0xFC,        // cli; cld
        0x0F, 0x09,        // wbinvd
        0x8C, 0xC8,        // mov %cs, %ax
        0x8E, 0xD8,        // mov %ax, %ds
        0x8E, 0xD0,        // mov %ax, %ss
        0xBC, 0x00, 0x0F,  // mov $0x0F00, %sp
        0xB8, 0x5A, 0xA5,  // mov $0xA55A, %ax
        0x50,              // push %ax (to 0x8000 + 0x0EFE)
        0x31, 0xC0,        // xor %ax, %ax
        0x5E,              // pop %si (expects 0xA55A)
        0xBB,              // mov $kDataOff, %bx
    };
    emit_u16(rm_code, static_cast<uint16_t>(kDataOff));
    rm_code.insert(rm_code.end(), {
                                      0x66,
                                      0x0F,
                                      0x01,
                                      0x17,  // 66 lgdtl (%bx)
                                      0x0F,
                                      0x01,
                                      0xE0,  // smsw %ax
                                      0x0C,
                                      0x01,  // or $1, %al
                                      0x0F,
                                      0x01,
                                      0xF0,  // lmsw %ax (CR0.PE = 1)
                                      0x66,
                                      0xEA,  // ljmpl $0x0008, $kPm32Entry
                                  });
    emit_u32(rm_code, static_cast<uint32_t>(kPm32Entry));
    emit_u16(rm_code, 0x0008U);
    WriteBytesPhys(bus, kRmBase, rm_code);

    // 32-bit Protected Mode -> IA-32e Compatibility Mode -> far jump to 64-bit Long Mode.
    std::vector<uint8_t> pm32_code = {
        0x66, 0xB8, 0x18, 0x00,  // mov $0x18, %ax
        0x8E, 0xD8,              // mov %ax, %ds
        0x8E, 0xC0,              // mov %ax, %es
        0x8E, 0xD0,              // mov %ax, %ss
        0xBC,                    // mov $0x0000E000, %esp
    };
    emit_u32(pm32_code, 0x0000'E000U);
    pm32_code.insert(pm32_code.end(), {
                                          0x0F,
                                          0x20,
                                          0xE0,  // mov %cr4, %eax
                                          0x0C,
                                          0x20,  // or $0x20, %al (PAE)
                                          0x0F,
                                          0x22,
                                          0xE0,  // mov %eax, %cr4
                                          0xB8,  // mov $kPml4Pa, %eax
                                      });
    emit_u32(pm32_code, static_cast<uint32_t>(kPml4Pa));
    pm32_code.insert(pm32_code.end(),
                     {
                         0x0F, 0x22, 0xD8,              // mov %eax, %cr3
                         0xB9, 0x80, 0x00, 0x00, 0xC0,  // mov $0xC0000080, %ecx
                         0x0F, 0x32,                    // rdmsr
                         0x0D, 0x00, 0x09, 0x00, 0x00,  // or $0x900, %eax (LME|NXE)
                         0x0F, 0x30,                    // wrmsr
                         0x0F, 0x20, 0xC0,              // mov %cr0, %eax
                         0x0D, 0x01, 0x00, 0x00, 0x80,  // or $0x80000001, %eax
                         0x0F, 0x22, 0xC0,              // mov %eax, %cr0 (PG|PE)
                         0xFF, 0x2D,                    // ljmpl *kFarPtrPa
                     });
    emit_u32(pm32_code, static_cast<uint32_t>(kFarPtrPa));
    WriteBytesPhys(bus, kPm32Entry, pm32_code);

    // 64-bit Long Mode target: 64-bit arithmetic, stack round-trip, paged store, `HLT`.
    std::vector<uint8_t> lm64_code = {0x48, 0xB8};    // movabs $0x1122334455667788, %rax
    emit_u64(lm64_code, 0x1122'3344'5566'7788ULL);
    lm64_code.insert(lm64_code.end(), {0x48, 0xBA});  // movabs $0x1111111111111111, %rdx
    emit_u64(lm64_code, 0x1111'1111'1111'1111ULL);
    lm64_code.insert(lm64_code.end(), {
                                          0x48,
                                          0x01,
                                          0xD0,  // add %rdx, %rax
                                          0x50,  // push %rax
                                          0x5B,  // pop %rbx
                                          0xBF,  // mov $kResultVa, %edi
                                      });
    emit_u32(lm64_code, static_cast<uint32_t>(kResultVa));
    lm64_code.insert(lm64_code.end(), {
                                          0x48,
                                          0x89,
                                          0x1F,  // mov %rbx, (%rdi)
                                          0xF4,  // hlt
                                      });
    WriteBytesPhys(bus, kLm64Entry, lm64_code);

    // Run trampoline starting in 16-bit Real Mode via `ResetToRealMode`.
    X86TestHarness h(bus, /*io=*/nullptr, use_jit, /*cpu_id=*/1U);
    std::vector<uint8_t> priv_banks;
    auto orig_priv_cb = h.x86->Env().on_priv_change;
    h.x86->Env().on_priv_change = [&](uint8_t bank) {
      priv_banks.push_back(bank);
      if (orig_priv_cb) {
        orig_priv_cb(bank);
      }
    };
    CpuBootParams boot{};
    boot.entry_pc = 0x1000ULL;
    boot.secondary_start_off = true;
    h.Boot(boot);
    ASSERT_TRUE(h.x86->RequestSipi(0x08U));
    ASSERT_TRUE(h.x86->ConsumePendingPowerOn(h.ctx));
    ASSERT_EQ(h.ctx.cpu.pc, kRmBase);
    h.RunUntilHlt(/*max_slices=*/64, /*slice_budget=*/1000U);

    EXPECT_TRUE(h.x86->IsWfiRequested()) << "use_jit=" << use_jit;
    EXPECT_EQ(h.x86->SysRegs().ExecMode(), prism::X86ExecMode::LONG_64) << "use_jit=" << use_jit;
    EXPECT_EQ(h.x86->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0010U);
    EXPECT_NE(h.x86->SysRegs().Cr0() & prism::kX86Cr0Pg, 0ULL);
    EXPECT_NE(h.x86->SysRegs().Efer() & prism::kX86EferLma, 0ULL);
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSI)] & 0xFFFFULL, 0xA55AULL);
    EXPECT_EQ(h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RBX)], 0x2233'4455'6677'8899ULL);
    EXPECT_EQ(ReadU64Phys(bus, kResultPa), 0x2233'4455'6677'8899ULL);
    // `CR0.PG` 0 -> 1 in IA-32e Compatibility Mode must switch engine priv bank to supervisor (1).
    ASSERT_FALSE(priv_banks.empty());
    EXPECT_EQ(priv_banks.front(), prism::kPrivBankSupervisor);

    // Part B: Real Mode `CALL FAR` (`0x9A`) + `RETF` (`0xCB`) round-trip across segments.
    std::vector<uint8_t> caller = {
        0x8C, 0xC8,        // mov %cs, %ax
        0x8E, 0xD0,        // mov %ax, %ss
        0xBC, 0x00, 0x0E,  // mov $0x0E00, %sp
        0x9A,              // lcall $0x0900, $0x0020
    };
    emit_u16(caller, static_cast<uint16_t>(kRmCallTargetOff));
    emit_u16(caller, static_cast<uint16_t>(kRmCallTargetSeg));
    caller.push_back(0xF4);  // hlt
    WriteBytesPhys(bus, kRmBase, caller);
    WriteBytesPhys(bus, kRmCallTargetPa,
                   std::vector<uint8_t>{0xB8, 0x34, 0x12, 0xCB});  // mov $0x1234, %ax; retf

    X86TestHarness h2(bus, /*io=*/nullptr, use_jit, /*cpu_id=*/2U);
    h2.Boot(boot);
    ASSERT_TRUE(h2.x86->RequestSipi(0x08U));
    ASSERT_TRUE(h2.x86->ConsumePendingPowerOn(h2.ctx));
    h2.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = 0xDEAD'BEEF'0000'0000ULL;
    h2.RunUntilHlt(/*max_slices=*/32, /*slice_budget=*/1000U);

    EXPECT_TRUE(h2.x86->IsWfiRequested()) << "use_jit=" << use_jit;
    EXPECT_EQ(h2.x86->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0800U);
    EXPECT_EQ(h2.x86->SysRegs().Seg(prism::X86Seg::CS).base, kRmBase);
    EXPECT_EQ(h2.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RAX)] & 0xFFFFULL, 0x1234ULL);
    // Upper 48 bits of `RSP` remain preserved across 16-bit real-mode `MOV SP`, `CALL FAR`, and
    // `RETF`.
    EXPECT_EQ(h2.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], 0xDEAD'BEEF'0000'0E00ULL);
    EXPECT_EQ(h2.ctx.cpu.pc, kRmBase + caller.size());

    // Part C: Protected Mode (`CR0.PE == 1`) indirect `CALL FAR` (`0xFF /3`) + `RETF` (`0xCB`)
    // across non-zero `CS.base`, and `REX.W FF /5` (`m16:64` far jump) in `LONG_64`.
    // GDT entries:
    //   0x08: 32-bit flat code (base=0)
    //   0x10: 64-bit code (base=0, L=1)
    //   0x18: 32-bit flat data (base=0)
    //   0x20: 32-bit code with non-zero base `0x0001'1000` (`0x00CF'9A01'0000'FFFF` -> base
    //   0x00010000;
    //         encode base = `0x0001'1000`: bytes 2..4 = 00 10 01, byte 7 = 00 ->
    //         0x00CF'9A01'1000'FFFF)
    WriteU64Phys(bus, kGdtBase + 0x20ULL, 0x00CF'9A01'1000'FFFFULL);
    constexpr Addr kPmCallerPa = 0x0001'1000ULL;
    constexpr Addr kPmCalleePa = 0x0001'1040ULL;
    constexpr Addr kPmCallPtrPa = 0x0001'2000ULL;
    constexpr Addr kLmFarPtrPa = 0x0001'2010ULL;
    constexpr Addr kLmTargetPa = 0x0001'3000ULL;

    // `m16:32` pointer targeting `CS=0x20, EIP=0x40` (linear `0x11040`).
    std::vector<uint8_t> pm_call_ptr;
    emit_u32(pm_call_ptr, 0x0000'0040U);
    emit_u16(pm_call_ptr, 0x0020U);
    WriteBytesPhys(bus, kPmCallPtrPa, pm_call_ptr);

    // `m16:64` pointer targeting `CS=0x10, RIP=kLmTargetPa`.
    std::vector<uint8_t> lm_far_ptr;
    emit_u64(lm_far_ptr, kLmTargetPa);
    emit_u16(lm_far_ptr, 0x0010U);
    WriteBytesPhys(bus, kLmFarPtrPa, lm_far_ptr);

    // Protected-mode caller at `0x20:0x0000` (linear `0x11000`):
    //   `lcall *0x12000` (with DS=0x18 flat base 0) -> `0x20:0x0040` -> returns via `retf` ->
    //   `hlt`.
    std::vector<uint8_t> pm_caller = {0xFF, 0x1D};  // lcall *disp32
    emit_u32(pm_caller, static_cast<uint32_t>(kPmCallPtrPa));
    pm_caller.push_back(0xF4);                      // hlt
    WriteBytesPhys(bus, kPmCallerPa, pm_caller);
    WriteBytesPhys(
        bus, kPmCalleePa,
        std::vector<uint8_t>{0xB8, 0x78, 0x56, 0x34, 0x12, 0xCB});  // mov $0x12345678, %eax; retf

    X86TestHarness h3(bus, /*io=*/nullptr, use_jit, /*cpu_id=*/3U);
    h3.Boot(boot);
    ASSERT_TRUE(h3.x86->RequestSipi(0x08U));
    ASSERT_TRUE(h3.x86->ConsumePendingPowerOn(h3.ctx));
    h3.x86->SysRegs().SetGdtr(prism::X86DescTable{kGdtBase, 0x002FU});
    h3.x86->SysRegs().WriteCr0(h3.x86->SysRegs().Cr0() | prism::kX86Cr0Pe);
    h3.x86->SysRegs().SetSeg(
        prism::X86Seg::CS,
        prism::X86SegDesc{0x20U, 0x0001'1000ULL, 0xFFFF'FFFFU,
                          prism::x86_seg_flag::kP | prism::x86_seg_flag::kS |
                              prism::x86_seg_flag::kG | prism::x86_seg_flag::kDb |
                              prism::x86_seg_flag::kTypeCodeReadExec});
    const prism::X86SegDesc flat_ds32{0x18U, 0ULL, 0xFFFF'FFFFU,
                                      prism::x86_seg_flag::kP | prism::x86_seg_flag::kS |
                                          prism::x86_seg_flag::kG | prism::x86_seg_flag::kDb |
                                          prism::x86_seg_flag::kTypeDataReadWrite};
    h3.x86->SysRegs().SetSeg(prism::X86Seg::DS, flat_ds32);
    h3.x86->SysRegs().SetSeg(prism::X86Seg::SS, flat_ds32);
    h3.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = 0x0000'E000ULL;
    h3.ctx.cpu.pc = kPmCallerPa;
    h3.ctx.cpu.next_pc = kPmCallerPa;
    h3.x86->MmuDev().SyncActiveTlb(h3.ctx.cpu, h3.x86->SysRegs());
    h3.RunUntilHlt(/*max_slices=*/32, /*slice_budget=*/1000U);

    EXPECT_TRUE(h3.x86->IsWfiRequested()) << "use_jit=" << use_jit;
    EXPECT_EQ(h3.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RAX)], 0x1234'5678ULL);
    EXPECT_EQ(h3.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)], 0x0000'E000ULL);
    EXPECT_EQ(h3.ctx.cpu.pc, kPmCallerPa + pm_caller.size());

    // `REX.W FF /5` (`ljmpq *m16:64`) in `LONG_64`.
    std::vector<uint8_t> lm_jmp = {0x48, 0xBF};       // movabs $kLmFarPtrPa, %rdi
    emit_u64(lm_jmp, kLmFarPtrPa);
    lm_jmp.insert(lm_jmp.end(), {0x48, 0xFF, 0x2F});  // ljmpq *(%rdi)
    WriteBytesPhys(bus, 0x0001'3100ULL, lm_jmp);
    WriteBytesPhys(bus, kLmTargetPa,
                   std::vector<uint8_t>{0x48, 0xC7, 0xC0, 0xEF, 0xBE, 0xAD, 0xDE,
                                        0xF4});  // mov $-0x21524111, %rax; hlt

    X86TestHarness h4(bus, /*io=*/nullptr, use_jit, /*cpu_id=*/4U);
    CpuBootParams lm_boot{};
    lm_boot.entry_pc = 0x0001'3100ULL;
    lm_boot.arch_boot_args[2] = kGdtBase;
    h4.Boot(lm_boot);
    h4.x86->SysRegs().SetGdtr(prism::X86DescTable{kGdtBase, 0x002FU});
    h4.RunUntilHlt(/*max_slices=*/32, /*slice_budget=*/1000U);

    EXPECT_TRUE(h4.x86->IsWfiRequested()) << "use_jit=" << use_jit;
    EXPECT_EQ(h4.x86->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0010U);
    EXPECT_EQ(h4.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RAX)], 0xFFFF'FFFF'DEAD'BEEFULL);
    EXPECT_EQ(h4.ctx.cpu.pc, kLmTargetPa + 8ULL);
  }
}

}  // namespace
