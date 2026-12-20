// =============================================================================
// tests/unit/test_a64_baremetal.cpp — End-to-End Bare-Metal AArch64 ELF64 Tests
// =============================================================================
//
// Synthesizes a genuine `EM_AARCH64` little-endian ELF64 image, loads it via
// `LoadElf64(..., GuestArch::AARCH64)`, and executes it on `CpuContext` +
// `Aarch64Cpu` under BOTH `IrInterpExecutionEngine` and `JitExecutionEngine`:
//   1. Boots in EL1h (`ResetToBoot`), configures `VBAR_EL1`, `SP_EL1`, `SP_EL0`,
//      enables FP/ASIMD (`CPACR_EL1.FPEN = 0b11`), constructs 4 KiB Stage-1
//      VMSAv8-64 page tables (identity mapping + high-VA alias mapping), and
//      enables `SCTLR_EL1.M = 1` + `ISB`.
//   2. Executes `ERET` down to EL0t.
//   3. In EL0t, executes a 128-bit ASIMD/NEON vector accumulation loop,
//      `LDP`/`STP` stack frame ops, `FEAT_LSE` `LDADD`, writes results through
//      the high-VA mapped data page, and invokes `SVC #0x42`.
//   4. Traps into EL1 vector table (`VBAR_EL1 + 0x400`), reads `ESR_EL1` &
//      `ELR_EL1`, records verified state, and executes `HVC #0` handled by
//      `psci_handler` for clean halt.
//   5. Verifies identical architectural state & DRAM across both engines, plus
//      `Aarch64Cpu` GDB register/memory/CPSR-banking inspection contracts.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/mmu/address_space.hpp"
#include "core/types.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/boot/elf_loader.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "tests/a64_asm_gen.hpp"

namespace {

using prism::A64Ec;
using prism::Aarch64Cpu;
using prism::Addr;
using prism::AddressSpace;
using prism::CpuBootParams;
using prism::CpuContext;
using prism::CpuRuntimeHooks;
using prism::ExecutionCallbacks;
using prism::ExecutionOptions;
using prism::GuestArch;

namespace a64 = prism::a64;
namespace asm64 = prism::a64_asm;
namespace sys = prism::a64_sysreg;

constexpr Addr kDramBase = 0x4000'0000ULL;
constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB

constexpr Addr kEntryPc = kDramBase + 0x0000'1000ULL;
constexpr Addr kVectorsPc = kDramBase + 0x0000'2000ULL;  // 2 KiB-aligned VBAR_EL1
constexpr Addr kEl0Pc = kDramBase + 0x0000'3000ULL;
constexpr Addr kEl1Stack = kDramBase + 0x0001'8000ULL;
constexpr Addr kEl0Stack = kDramBase + 0x0001'4000ULL;
constexpr Addr kDataPhys = kDramBase + 0x0002'0000ULL;
constexpr Addr kDataAliasVa = 0x0000'0000'0010'0000ULL;  // Mapped to `kDataPhys` via Stage-1!

// Page table layout in DRAM (4 KiB granule, 39-bit VA -> L1/L2/L3 tables).
constexpr Addr kPtL1 = kDramBase + 0x0010'0000ULL;
constexpr Addr kPtL2Low = kDramBase + 0x0010'1000ULL;   // Covers VA 0x0000_0000 .. 0x3FFF_FFFF
constexpr Addr kPtL2Dram = kDramBase + 0x0010'2000ULL;  // Covers VA 0x4000_0000 .. 0x7FFF_FFFF
constexpr Addr kPtL3Alias = kDramBase + 0x0010'3000ULL;

// Emits a 64-bit constant into `Xd` using up to 4 `MOVZ`/`MOVK` instructions.
void EmitLoadImm64(std::vector<uint32_t>& out, uint8_t rd, uint64_t val) {
  out.push_back(asm64::Movz(true, rd, static_cast<uint16_t>(val & 0xFFFFU), 0U));
  for (uint8_t hw = 1U; hw < 4U; ++hw) {
    const uint16_t chunk = static_cast<uint16_t>((val >> (hw * 16U)) & 0xFFFFU);
    if (chunk != 0U) {
      out.push_back(asm64::Movk(true, rd, chunk, hw));
    }
  }
}

// Writes a minimal `EM_AARCH64` ELF64 image containing EL1 boot code, EL1 vector
// table, and EL0 workload to `elf_path`.
void BuildBareMetalA64Elf(const std::filesystem::path& elf_path) {
  // 1. EL1 entry code at `kEntryPc`:
  //    - Set `SP_EL1 = kEl1Stack`, `SP_EL0 = kEl0Stack`, `VBAR_EL1 = kVectorsPc`.
  //    - Enable FP/ASIMD (`CPACR_EL1.FPEN = 0b11`).
  //    - Configure `MAIR_EL1`, `TCR_EL1` (4 KiB, T0SZ=25 -> 39-bit VA), `TTBR0_EL1 = kPtL1`.
  //    - Enable Stage-1 MMU (`SCTLR_EL1 = M | C | I | SPAN`) + `ISB`.
  //    - Prepare `ELR_EL1 = kEl0Pc`, `SPSR_EL1 = EL0t (0)` and execute `ERET`!
  std::vector<uint32_t> el1_boot;
  EmitLoadImm64(el1_boot, 1, kEl1Stack);
  el1_boot.push_back(asm64::AddImm(true, 31, 1, 0U));  // MOV SP, X1
  EmitLoadImm64(el1_boot, 1, kEl0Stack);
  el1_boot.push_back(asm64::Msr(sys::kSpEl0, 1));
  EmitLoadImm64(el1_boot, 1, kVectorsPc);
  el1_boot.push_back(asm64::Msr(sys::kVbarEl1, 1));

  EmitLoadImm64(el1_boot, 1, a64::kCpacrFpenMask);
  el1_boot.push_back(asm64::Msr(sys::kCpacrEl1, 1));

  EmitLoadImm64(el1_boot, 1, 0xFFULL);  // MAIR attr 0 = Normal WBWA
  el1_boot.push_back(asm64::Msr(sys::kMairEl1, 1));

  // TCR_EL1: T0SZ=25 (39-bit), TG0=0 (4 KiB), EPD1=1 (disable TTBR1).
  EmitLoadImm64(el1_boot, 1, 25ULL | a64::kTcrEpd1);
  el1_boot.push_back(asm64::Msr(sys::kTcrEl1, 1));

  EmitLoadImm64(el1_boot, 1, kPtL1);
  el1_boot.push_back(asm64::Msr(sys::kTtbr0El1, 1));

  EmitLoadImm64(el1_boot, 1, a64::kSctlrM | a64::kSctlrC | a64::kSctlrI | a64::kSctlrSpan);
  el1_boot.push_back(asm64::Msr(sys::kSctlrEl1, 1));
  el1_boot.push_back(asm64::Isb());

  EmitLoadImm64(el1_boot, 1, kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  EmitLoadImm64(el1_boot, 1, a64::kPstateEl0);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // 2. EL1 Synchronous Exception Handler from Lower EL (AArch64) at `kVectorsPc + 0x400`:
  //    - Read `ESR_EL1` -> X10, `ELR_EL1` -> X11.
  //    - Load EL0's stored sum from `[kDataPhys]` -> X12.
  //    - Execute `HVC #0` with X0 = 0x84000008 (PSCI SYSTEM_OFF) to halt cleanly!
  std::vector<uint32_t> el1_sync_lower;
  el1_sync_lower.push_back(asm64::Mrs(10, sys::kEsrEl1));
  el1_sync_lower.push_back(asm64::Mrs(11, sys::kElrEl1));
  EmitLoadImm64(el1_sync_lower, 13, kDataPhys);
  el1_sync_lower.push_back(asm64::LdrStrUimm(3, 1, 12, 13, 0));  // LDR X12, [X13]
  EmitLoadImm64(el1_sync_lower, 0, 0x8400'0008ULL);              // PSCI SYSTEM_OFF
  el1_sync_lower.push_back(asm64::Hvc(0U));
  el1_sync_lower.push_back(asm64::B(0));

  // 3. EL0 user workload at `kEl0Pc`:
  //    - Push frame onto `SP_EL0`, run 4-iteration NEON `ADD V0.4S, V0.4S, V1.4S` loop
  //      starting from `V0 = {0,0,0,0}`, `V1 = {10,10,10,10}` -> `V0 = {40,40,40,40}`.
  //    - Reduce with `ADDV S2, V0.4S` -> `160`, extract to `W3` via `FMOV W3, S2`.
  //    - Store `X3` to `[kDataAliasVa]` (mapped through Stage-1 to `kDataPhys`!),
  //      then perform `FEAT_LSE` `LDADD X4(7), X5, [kDataAliasVa]` -> `[kDataPhys] = 167`!
  //    - Pop frame, set `X0 = 0x1234`, and invoke `SVC #0x42`!
  std::vector<uint32_t> el0_code;
  el0_code.push_back(asm64::LdrStrPair(2, false, 3, 29, 30, 31, -2));  // STP X29, X30, [SP, #-16]!
  el0_code.push_back(asm64::Movz(true, 1, 10U));
  el0_code.push_back(asm64::Movz(true, 2, 4U));                        // loop counter = 4
  el0_code.push_back(0x4E04'0FE0U);                                    // DUP V0.4S, WZR (0)
  el0_code.push_back(0x4E04'0C21U);                                    // DUP V1.4S, W1 (10)
  // Loop head (index 5):
  el0_code.push_back(0x4EA1'8400U);                                  // ADD V0.4S, V0.4S, V1.4S
  el0_code.push_back(asm64::SubsImm(true, 2, 2, 1U));
  el0_code.push_back(asm64::BCond(1U, -8));                          // B.NE -8 (back to ADD)
  el0_code.push_back(0x4EB1'B802U);                                  // ADDV S2, V0.4S (= 160)
  el0_code.push_back(0x1E26'0043U);                                  // FMOV W3, S2 (= 160)
  EmitLoadImm64(el0_code, 6, kDataAliasVa);
  el0_code.push_back(asm64::LdrStrUimm(3, 0, 3, 6, 0));              // STR X3, [kDataAliasVa]
  el0_code.push_back(asm64::Movz(true, 4, 7U));
  el0_code.push_back(asm64::LseLdop(3, 0, false, 4, 5, 6));          // LDADD X4(7), X5, [X6]
  el0_code.push_back(asm64::LdrStrPair(2, true, 1, 29, 30, 31, 2));  // LDP X29, X30, [SP], #16
  el0_code.push_back(asm64::Movz(true, 0, 0x1234U));
  el0_code.push_back(asm64::Svc(0x42U));

  // Build ELF64 with `ELFIO` (`EM_AARCH64`, `ELFCLASS64`, `ELFDATA2LSB`).
  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_AARCH64);

  auto add_code_seg = [&](const char* name, Addr paddr, const std::vector<uint32_t>& words) {
    ELFIO::section* sec = writer.sections.add(name);
    sec->set_type(ELFIO::SHT_PROGBITS);
    sec->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
    sec->set_addr_align(4U);
    sec->set_data(reinterpret_cast<const char*>(words.data()),
                  static_cast<ELFIO::Elf_Word>(words.size() * 4U));

    ELFIO::segment* seg = writer.segments.add();
    seg->set_type(ELFIO::PT_LOAD);
    seg->set_virtual_address(paddr);
    seg->set_physical_address(paddr);
    seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
    seg->set_align(0x1000U);
    seg->add_section_index(sec->get_index(), sec->get_addr_align());
  };

  add_code_seg(".boot", kEntryPc, el1_boot);
  add_code_seg(".vec_sync_lower", kVectorsPc + 0x400ULL, el1_sync_lower);
  add_code_seg(".el0_text", kEl0Pc, el0_code);

  writer.set_entry(kEntryPc);
  ASSERT_TRUE(writer.save(elf_path.string()));
}

// Populates 4 KiB Stage-1 VMSAv8-64 page tables in `bus`:
//   - Identity maps `[0x4000_0000, 0x4020_0000)` (2 MiB L2 block, EL0/EL1 RWX)
//   - Maps `kDataAliasVa` (4 KiB L3 page, EL0/EL1 RW) -> `kDataPhys`
void InstallStage1PageTables(AddressSpace& bus) {
  constexpr uint64_t kTable = 0x3ULL;
  constexpr uint64_t kBlock = 0x1ULL;
  constexpr uint64_t kPage = 0x3ULL;
  constexpr uint64_t kAf = uint64_t{1} << 10;
  constexpr uint64_t kApRwAll = 1ULL << 6;  // AP[2:1]=01 -> EL1 RW, EL0 RW

  // L1[0] -> kPtL2Low (VA 0x0000_0000 .. 0x3FFF_FFFF)
  // L1[1] -> kPtL2Dram (VA 0x4000_0000 .. 0x7FFF_FFFF)
  ASSERT_TRUE(bus.WritePhys(kPtL1 + 0U * 8U, 8U, kPtL2Low | kTable));
  ASSERT_TRUE(bus.WritePhys(kPtL1 + 1U * 8U, 8U, kPtL2Dram | kTable));

  // L2Dram[0]: 2 MiB identity block for `0x4000_0000 .. 0x401F_FFFF` (EL1+EL0 RWX;
  // note: for EL1 code execution, AP[2:1]=01 implies PXN in ARMv8-A! So map boot/vectors
  // at `0x4000_0000 .. 0x4000_2FFF` via L3 with AP[2:1]=00 (EL1 RWX) and EL0 code/stack
  // with AP[2:1]=01 (EL0 RWX), OR map `0x4000_0000 .. 0x401F_FFFF` cleanly via an L3 table!).
  constexpr Addr kPtL3Dram = kDramBase + 0x0010'4000ULL;
  ASSERT_TRUE(bus.WritePhys(kPtL2Dram + 0U * 8U, 8U, kPtL3Dram | kTable));

  // Map 64 4-KiB pages of `[0x4000_0000, 0x4004_0000)`:
  //   - Pages `0..2` (`0x0000..0x2FFF`: boot + EL1 vectors): EL1 RWX (`AP=00`)
  //   - Page `3` (`0x3000`: EL0 text): EL1 RO / EL0 RO + exec (`AP=11`, shared RX!)
  //   - Pages `4..63` (`0x4000..0x3FFFF`: stacks & data): EL1+EL0 RW (`AP=01`)
  for (uint64_t p = 0; p < 64ULL; ++p) {
    const Addr pa = kDramBase + p * 0x1000ULL;
    uint64_t ap = (p <= 2ULL) ? (0ULL << 6) : ((p == 3ULL) ? (3ULL << 6) : kApRwAll);
    ASSERT_TRUE(bus.WritePhys(kPtL3Dram + p * 8U, 8U, pa | kPage | kAf | ap));
  }

  // L2Low[0] -> kPtL3Alias (covers VA `0x0000_0000 .. 0x001F_FFFF`).
  // Index for `kDataAliasVa = 0x0010_0000`: `(0x10_0000 >> 12) & 0x1FF = 0x100`.
  ASSERT_TRUE(bus.WritePhys(kPtL2Low + 0U * 8U, 8U, kPtL3Alias | kTable));
  ASSERT_TRUE(bus.WritePhys(kPtL3Alias + 0x100U * 8U, 8U, kDataPhys | kPage | kAf | kApRwAll));
  (void)kBlock;
}

struct BareMetalRunResult {
  prism::CpuState cpu{};
  uint64_t final_data_word = 0ULL;
  uint64_t esr_el1 = 0ULL;
  uint64_t elr_el1 = 0ULL;
  bool halted_via_psci = false;
};

BareMetalRunResult RunBareMetalElf(const std::filesystem::path& elf_path, bool use_jit) {
  AddressSpace bus(kDramBase, kDramSize);
  auto loaded = prism::LoadElf64(elf_path.string(), bus, GuestArch::AARCH64);
  EXPECT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();

  InstallStage1PageTables(bus);

  std::atomic<bool> stop{false};
  bool halted_via_psci = false;

  CpuContext ctx(0U);
  auto a64_cpu = std::make_unique<Aarch64Cpu>(
      bus, ctx.tlb, /*cpu_id=*/0U, /*on_code_page_write=*/nullptr, /*smp_mode=*/false,
      /*counter_source=*/nullptr, /*gic_target=*/nullptr,
      [&](prism::CpuState& c, uint32_t imm16, bool is_smc) -> bool {
        if (!is_smc && imm16 == 0U && c.gpr[0] == 0x8400'0008ULL) {
          halted_via_psci = true;
          stop.store(true, std::memory_order_release);
          return true;
        }
        return false;
      });
  Aarch64Cpu* a64_raw = a64_cpu.get();
  ctx.arch = std::move(a64_cpu);

  ExecutionOptions opts{};
  if (use_jit) {
    ExecutionCallbacks cbs{};
    cbs.should_stop = [&]() { return stop.load(std::memory_order_acquire); };
    cbs.safepoint_requested = []() { return false; };
    cbs.drain_pending_smc = [](CpuContext&) {};
    cbs.mark_code_page = [&](CpuContext&, Addr paddr) { bus.MarkCodePage(paddr, 0U); };
    cbs.clear_all_code_pages = [&](CpuContext&) { bus.ClearAllCodePages(0U); };
    cbs.request_shared_flush = [](CpuContext&) {};
    auto eng_res = prism::CreateJitExecutionEngine(ctx, bus, opts, std::move(cbs));
    EXPECT_TRUE(eng_res.IsOk()) << eng_res.GetStatus().Message();
    ctx.engine = std::move(eng_res.Value());
  } else {
    ctx.engine = prism::CreateIrInterpExecutionEngine(opts);
  }

  CpuRuntimeHooks hooks{};
  hooks.bus = &bus;
  hooks.stop_requested = &stop;
  hooks.on_flush_vaddr_cache = [&]() { ctx.engine->FlushVaddr(ctx); };
  hooks.on_flush_non_global_vaddr = [&]() { ctx.engine->FlushNonGlobalVaddr(ctx); };
  hooks.on_flush_vaddr_page = [&](uint64_t va, bool wide, bool asid) {
    ctx.engine->FlushVaddrPage(ctx, va, wide, asid);
  };
  hooks.on_priv_change = [&](uint8_t bank) { ctx.engine->SyncPriv(ctx, bank); };
  ctx.arch->BindRuntimeHooks(ctx, hooks);

  CpuBootParams boot{};
  boot.entry_pc = loaded.Value().entry_pc;
  boot.dtb_addr = 0x4000'0100ULL;
  ctx.arch->ResetToBoot(ctx, boot, /*is_warm_reboot=*/false);

  // Execute bounded slices until PSCI SYSTEM_OFF halts cleanly.
  for (int slice = 0; slice < 64 && !stop.load(std::memory_order_acquire); ++slice) {
    auto res = ctx.engine->RunSlice(ctx, /*slice_budget=*/1000U, /*breakpoints=*/nullptr);
    EXPECT_TRUE(res.IsOk()) << res.GetStatus().Message();
  }

  BareMetalRunResult out{};
  out.cpu = ctx.cpu;
  (void)bus.ReadPhys(kDataPhys, 8U, out.final_data_word);
  out.esr_el1 = a64_raw->SysRegs().EsrEl1();
  out.elr_el1 = a64_raw->SysRegs().ElrEl1();
  out.halted_via_psci = halted_via_psci;
  return out;
}

TEST(A64BareMetalTest, Elf64BootStage1MmuEl0NeonSvcAndPsciHaltParityAcrossEngines) {
  const auto tmp_elf = std::filesystem::temp_directory_path() / "prism_a64_baremetal_test.elf";
  BuildBareMetalA64Elf(tmp_elf);

  // Verify `LoadElf64` rejects `EM_AARCH64` when `GuestArch::RISCV64` is expected.
  {
    AddressSpace check_bus(kDramBase, kDramSize);
    EXPECT_FALSE(prism::LoadElf64(tmp_elf.string(), check_bus, GuestArch::RISCV64).IsOk());
  }

  const BareMetalRunResult ir_res = RunBareMetalElf(tmp_elf, /*use_jit=*/false);
  const BareMetalRunResult jit_res = RunBareMetalElf(tmp_elf, /*use_jit=*/true);
  std::filesystem::remove(tmp_elf);

  ASSERT_TRUE(ir_res.halted_via_psci);
  ASSERT_TRUE(jit_res.halted_via_psci);

  // Expected architectural outcomes from the bare-metal EL1 -> EL0 -> SVC -> EL1 -> HVC flow:
  //   - `X3 = 160` (4 * 4 * 10 NEON sum), `X5 = 160` (old value from `LDADD`),
  //   - `[kDataPhys] = 167` (`160 + 7`), `X12 = 167`,
  //   - `ESR_EL1 = PackA64Esr(SVC_A64, 0x42)`, `X10 = ESR_EL1`, `X11 = ELR_EL1`.
  EXPECT_EQ(ir_res.final_data_word, 167ULL);
  EXPECT_EQ(jit_res.final_data_word, 167ULL);
  EXPECT_EQ(ir_res.cpu.gpr[3], 160ULL);
  EXPECT_EQ(ir_res.cpu.gpr[5], 160ULL);
  EXPECT_EQ(ir_res.cpu.gpr[12], 167ULL);
  EXPECT_EQ(ir_res.esr_el1, prism::PackA64Esr(A64Ec::SVC_A64, 0x42U));
  EXPECT_EQ(ir_res.cpu.gpr[10], ir_res.esr_el1);
  EXPECT_EQ(ir_res.cpu.gpr[11], ir_res.elr_el1);
  EXPECT_EQ(a64::CurrentEl(prism::A64Pstate(ir_res.cpu)), 1U);

  // Full bit-for-bit parity between `IrInterpExecutionEngine` and `JitExecutionEngine`!
  for (size_t r = 0; r < 32U; ++r) {
    EXPECT_EQ(jit_res.cpu.gpr[r], ir_res.cpu.gpr[r]) << "GPR mismatch at X" << r;
    EXPECT_EQ(jit_res.cpu.fpr[r], ir_res.cpu.fpr[r]) << "V.lo mismatch at V" << r;
    EXPECT_EQ(jit_res.cpu.vreg_hi[r], ir_res.cpu.vreg_hi[r]) << "V.hi mismatch at V" << r;
  }
  EXPECT_EQ(prism::A64Pstate(jit_res.cpu), prism::A64Pstate(ir_res.cpu));
  EXPECT_EQ(jit_res.cpu.nzcv, ir_res.cpu.nzcv);
  EXPECT_EQ(jit_res.esr_el1, ir_res.esr_el1);
  EXPECT_EQ(jit_res.elr_el1, ir_res.elr_el1);
}

TEST(A64BareMetalTest, Aarch64CpuGdbContractCpsrBankingAndDebugMemory) {
  AddressSpace bus(kDramBase, kDramSize);
  CpuContext ctx(2U);
  auto cpu = std::make_unique<Aarch64Cpu>(bus, ctx.tlb, /*cpu_id=*/2U);
  Aarch64Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);

  CpuBootParams boot{};
  boot.entry_pc = kEntryPc;
  boot.dtb_addr = 0x4000'0800ULL;
  raw->ResetToBoot(ctx, boot, false);

  EXPECT_EQ(raw->Arch(), GuestArch::AARCH64);
  EXPECT_EQ(raw->GdbCoreRegCount(), 34U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(0U), 8U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(32U), 8U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(33U), 4U);
  EXPECT_EQ(raw->GdbPcRegNum(), 32U);
  EXPECT_EQ(raw->FormatThreadExtraInfo(ctx), "CPU 2 (EL1)");

  // Verify `target.xml` describes `aarch64` core & FPU registers.
  const auto xml = raw->BuildGdbTargetXmlMap();
  ASSERT_TRUE(xml.contains("target.xml"));
  EXPECT_NE(xml.at("target.xml").find("<architecture>aarch64</architecture>"), std::string::npos);

  // Verify writing 32-bit `CPSR` (reg 33) swaps `SP_EL1` <-> `SP_EL0` cleanly.
  ctx.cpu.gpr[31] = 0xAAAA'BBBB'0000'0000ULL;
  prism::A64SpEl0(ctx.cpu) = 0x1111'2222'0000'0000ULL;
  std::vector<uint8_t> cpsr_el0 = {0x00, 0x00, 0x00, 0x60};  // EL0t + Z=1, C=1
  ASSERT_TRUE(raw->WriteGdbReg(ctx, 33U, cpsr_el0));
  EXPECT_EQ(a64::CurrentEl(prism::A64Pstate(ctx.cpu)), 0U);
  EXPECT_EQ(ctx.cpu.nzcv, a64::kPstateZ | a64::kPstateC);
  EXPECT_EQ(ctx.cpu.gpr[31], 0x1111'2222'0000'0000ULL);
  EXPECT_EQ(raw->FormatThreadExtraInfo(ctx), "CPU 2 (EL0)");

  // Read back 128-bit `V5` after writing via GDB.
  std::vector<uint8_t> v_in(16U);
  for (uint8_t i = 0; i < 16U; ++i) {
    v_in[i] = static_cast<uint8_t>(0xA0U + i);
  }
  ASSERT_TRUE(raw->WriteGdbReg(ctx, Aarch64Cpu::kGdbRegV0 + 5U, v_in));
  std::vector<uint8_t> v_out;
  ASSERT_TRUE(raw->ReadGdbReg(ctx, Aarch64Cpu::kGdbRegV0 + 5U, v_out));
  EXPECT_EQ(v_out, v_in);

  // Side-effect-free debug memory write/read.
  const std::vector<uint8_t> payload = {0xDE, 0xAD, 0xBE, 0xEF};
  ASSERT_TRUE(raw->DebugWriteMemory(ctx, kDataPhys, payload));
  std::vector<uint8_t> readback;
  ASSERT_TRUE(raw->DebugReadMemory(ctx, kDataPhys, payload.size(), readback));
  EXPECT_EQ(readback, payload);
}

}  // namespace
