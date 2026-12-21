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
  hooks.on_flush_vaddr_page = [&](uint64_t va, uint8_t inv_page_shift, bool asid) {
    ctx.engine->FlushVaddrPage(ctx, va, inv_page_shift, asid);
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
    EXPECT_EQ(jit_res.cpu.vreg_lo[r], ir_res.cpu.vreg_lo[r]) << "V.lo mismatch at V" << r;
    EXPECT_EQ(jit_res.cpu.vreg_hi[r], ir_res.cpu.vreg_hi[r]) << "V.hi mismatch at V" << r;
  }
  EXPECT_EQ(prism::A64Pstate(jit_res.cpu), prism::A64Pstate(ir_res.cpu));
  EXPECT_EQ(prism::A64Nzcv(jit_res.cpu), prism::A64Nzcv(ir_res.cpu));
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
  EXPECT_EQ(prism::A64Nzcv(ctx.cpu), a64::kPstateZ | a64::kPstateC);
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

// -----------------------------------------------------------------------------
// Guest-Internal Hardware Debug End-to-End Bare-Metal Tests (IR-Interp & JIT)
// -----------------------------------------------------------------------------

namespace {

constexpr Addr kLogPhys = kDramBase + 0x0002'4000ULL;
constexpr Addr kUnmappedVa = 0x0000'0000'0010'1000ULL;  // Unmapped L3 slot in `kPtL3Alias`.

struct DebugRunOutcome {
  prism::CpuState cpu{};
  bool halted_via_psci = false;
  uint64_t trap_count = 0ULL;
  struct TrapRecord {
    uint64_t esr = 0ULL;
    uint64_t elr = 0ULL;
    uint64_t far = 0ULL;
    uint64_t spsr = 0ULL;
    uint64_t extra = 0ULL;
  };
  std::vector<TrapRecord> traps;
  uint64_t data_word0 = 0ULL;
  uint64_t data_word4 = 0ULL;
  uint64_t data_word6 = 0ULL;
};

void WriteCodeWords(AddressSpace& bus, Addr addr, const std::vector<uint32_t>& words) {
  uint8_t* ptr = bus.DramHostPtr(addr, words.size() * 4U);
  ASSERT_NE(ptr, nullptr);
  std::memcpy(ptr, words.data(), words.size() * 4U);
}

// Emits EL1 Stage-1 MMU + VBAR + SP bootstrap (with optional `TCR_EL1.TBI0` and
// `SCTLR_EL1.DZE`), leaving CPU in EL1h ready for test-specific setup.
void EmitEl1MmuBootstrap(std::vector<uint32_t>& out, bool enable_tbi0, bool enable_dze) {
  EmitLoadImm64(out, 1, kEl1Stack);
  out.push_back(asm64::AddImm(true, 31, 1, 0U));  // MOV SP, X1
  EmitLoadImm64(out, 1, kEl0Stack);
  out.push_back(asm64::Msr(sys::kSpEl0, 1));
  EmitLoadImm64(out, 1, kVectorsPc);
  out.push_back(asm64::Msr(sys::kVbarEl1, 1));
  EmitLoadImm64(out, 1, 0xFFULL);  // MAIR attr 0 = Normal WBWA
  out.push_back(asm64::Msr(sys::kMairEl1, 1));

  const uint64_t tcr = 25ULL | a64::kTcrEpd1 | (enable_tbi0 ? a64::kTcrTbi0 : 0ULL);
  EmitLoadImm64(out, 1, tcr);
  out.push_back(asm64::Msr(sys::kTcrEl1, 1));

  EmitLoadImm64(out, 1, kPtL1);
  out.push_back(asm64::Msr(sys::kTtbr0El1, 1));

  const uint64_t sctlr = a64::kSctlrM | a64::kSctlrC | a64::kSctlrI | a64::kSctlrSpan |
                         (enable_dze ? a64::kSctlrDze : 0ULL);
  EmitLoadImm64(out, 1, sctlr);
  out.push_back(asm64::Msr(sys::kSctlrEl1, 1));
  out.push_back(asm64::Isb());
}

// Emits a snippet inside an EL1 sync handler that appends
// `{ESR_EL1, ELR_EL1, FAR_EL1, SPSR_EL1, X<extra_reg>}` into `[kLogPhys + 8 + X19*40]`
// and increments `X19` (stored at `[kLogPhys]`). Clobbers X14..X18.
void EmitAppendTrapLog(std::vector<uint32_t>& out, uint8_t extra_reg) {
  EmitLoadImm64(out, 14, kLogPhys);
  out.push_back(asm64::LdrStrUimm(3, 1, 15, 14, 0));  // LDR X15, [kLogPhys] (count)
  out.push_back(asm64::AddImm(true, 16, 15, 1U));     // X16 = count + 1
  out.push_back(asm64::LdrStrUimm(3, 0, 16, 14, 0));  // STR X16, [kLogPhys]
  // Slot offset = 8 + count * 40 (`count * 5 * 8`).
  out.push_back(asm64::AddSubShifted(true, false, false, 16, 15, 15, 0, 2));  // X16 = count*5
  out.push_back(asm64::AddSubShifted(true, false, false, 14, 14, 16, 0, 3));  // X14 += count*40
  out.push_back(asm64::Mrs(17, sys::kEsrEl1));
  out.push_back(asm64::LdrStrUimm(3, 0, 17, 14, 1));                          // [slot+0]  = ESR_EL1
  out.push_back(asm64::Mrs(17, sys::kElrEl1));
  out.push_back(asm64::LdrStrUimm(3, 0, 17, 14, 2));                          // [slot+8]  = ELR_EL1
  out.push_back(asm64::Mrs(17, sys::kFarEl1));
  out.push_back(asm64::LdrStrUimm(3, 0, 17, 14, 3));                          // [slot+16] = FAR_EL1
  out.push_back(asm64::Mrs(17, sys::kSpsrEl1));
  out.push_back(asm64::LdrStrUimm(3, 0, 17, 14, 4));         // [slot+24] = SPSR_EL1
  out.push_back(asm64::LdrStrUimm(3, 0, extra_reg, 14, 5));  // [slot+32] = extra
}

void EmitPsciHalt(std::vector<uint32_t>& out) {
  EmitLoadImm64(out, 0, 0x8400'0008ULL);  // PSCI SYSTEM_OFF
  out.push_back(asm64::Hvc(0U));
  out.push_back(asm64::B(0));
}

DebugRunOutcome RunDebugBareMetal(const std::vector<uint32_t>& el1_boot,
                                  const std::vector<uint32_t>& el1_sync_spx,
                                  const std::vector<uint32_t>& el1_sync_lower,
                                  const std::vector<uint32_t>& el0_code, bool use_jit,
                                  const std::function<void(AddressSpace&)>& extra_bus_setup = {}) {
  AddressSpace bus(kDramBase, kDramSize);
  InstallStage1PageTables(bus);
  WriteCodeWords(bus, kEntryPc, el1_boot);
  if (!el1_sync_spx.empty()) {
    WriteCodeWords(bus, kVectorsPc + 0x200ULL, el1_sync_spx);
  }
  if (!el1_sync_lower.empty()) {
    WriteCodeWords(bus, kVectorsPc + 0x400ULL, el1_sync_lower);
  }
  if (!el0_code.empty()) {
    WriteCodeWords(bus, kEl0Pc, el0_code);
  }
  if (extra_bus_setup) {
    extra_bus_setup(bus);
  }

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
  hooks.on_flush_low_half_vaddr = [&]() { ctx.engine->FlushLowHalfNonGlobalVaddr(ctx); };
  hooks.on_flush_spec_vaddr = [&](bool user_only, bool fp_only) {
    ctx.engine->FlushSpecVaddr(ctx, user_only, fp_only);
  };
  hooks.on_flush_vaddr_page = [&](uint64_t va, uint8_t inv_page_shift, bool asid) {
    ctx.engine->FlushVaddrPage(ctx, va, inv_page_shift, asid);
  };
  hooks.on_priv_change = [&](uint8_t bank) { ctx.engine->SyncPriv(ctx, bank); };
  ctx.arch->BindRuntimeHooks(ctx, hooks);

  CpuBootParams boot{};
  boot.entry_pc = kEntryPc;
  ctx.arch->ResetToBoot(ctx, boot, /*is_warm_reboot=*/false);

  for (int slice = 0; slice < 256 && !stop.load(std::memory_order_acquire); ++slice) {
    auto res = ctx.engine->RunSlice(ctx, /*slice_budget=*/1000U, /*breakpoints=*/nullptr);
    EXPECT_TRUE(res.IsOk()) << res.GetStatus().Message();
  }

  DebugRunOutcome out{};
  out.cpu = ctx.cpu;
  out.halted_via_psci = halted_via_psci;
  (void)bus.ReadPhys(kLogPhys, 8U, out.trap_count);
  for (uint64_t i = 0ULL; i < std::min<uint64_t>(out.trap_count, 32ULL); ++i) {
    const Addr base = kLogPhys + 8ULL + (i * 40ULL);
    DebugRunOutcome::TrapRecord rec{};
    (void)bus.ReadPhys(base + 0ULL, 8U, rec.esr);
    (void)bus.ReadPhys(base + 8ULL, 8U, rec.elr);
    (void)bus.ReadPhys(base + 16ULL, 8U, rec.far);
    (void)bus.ReadPhys(base + 24ULL, 8U, rec.spsr);
    (void)bus.ReadPhys(base + 32ULL, 8U, rec.extra);
    out.traps.push_back(rec);
  }
  (void)bus.ReadPhys(kDataPhys + 0ULL, 8U, out.data_word0);
  (void)bus.ReadPhys(kDataPhys + 32ULL, 8U, out.data_word4);
  (void)bus.ReadPhys(kDataPhys + 48ULL, 8U, out.data_word6);
  return out;
}

}  // namespace

TEST(A64BareMetalTest, GuestSoftwareStepEl0SvcDataAbortAndEl1SelfStep) {
  // EL1 boot: setup MMU, enable `MDSCR_EL1.SS = 1`, set `X20 = 0`, `X22 = kUnmappedVa`,
  // and `ERET` to `kEl0Pc` with `SPSR_EL1 = EL0t | SS` (`Active-not-pending`).
  std::vector<uint32_t> el1_boot;
  EmitEl1MmuBootstrap(el1_boot, /*enable_tbi0=*/false, /*enable_dze=*/false);
  EmitLoadImm64(el1_boot, 1, prism::kA64MdscrSs);
  el1_boot.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  el1_boot.push_back(asm64::Movz(true, 20, 0U));
  EmitLoadImm64(el1_boot, 22, kUnmappedVa);
  EmitLoadImm64(el1_boot, 1, kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  EmitLoadImm64(el1_boot, 1, a64::kPstateEl0 | a64::kPstateSs);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // EL0 code at `kEl0Pc`:
  //   +0x00: ADD X20, X20, #1     -> retires, next fetch traps `SOFT_STEP_LOWER` at +0x04
  //   +0x04: SVC #0x7             -> clears `SPSR_EL1.SS = 0`; `ERET` immediately traps
  //                                  `SOFT_STEP_LOWER` at +0x08 (before +0x08 executes!)
  //   +0x08: ADD X20, X20, #10    -> retires after re-arming `SPSR.SS = 1`
  //   +0x0C: LDR X21, [X22]       -> Data Abort (`kUnmappedVa`), MUST preserve `SPSR.SS = 1`!
  const std::vector<uint32_t> el0_code = {
      asm64::AddImm(true, 20, 20, 1U),
      asm64::Svc(0x7U),
      asm64::AddImm(true, 20, 20, 10U),
      asm64::LdrStrUimm(3, 1, 21, 22, 0),
  };

  // EL1 sync handler from EL0 (`VBAR + 0x400`):
  //   - Log `{ESR, ELR, FAR, SPSR, X20}`.
  //   - If `EC == SVC_A64` (0x15): `ERET` WITHOUT modifying `SPSR_EL1` so cleared
  //     `SPSR_EL1.SS = 0` takes effect immediately!
  //   - If `EC == SOFT_STEP_LOWER` (0x32): re-arm `SPSR_EL1 = EL0t | SS` and `ERET`.
  //   - Else (`DATA_ABORT_LOWER`): run EL1 self-step sequence (`MDSCR = SS | KDE`,
  //     2 masked insns with `D=1`, then `MSR DAIFClr, #8` -> next insn traps `0x33`!).
  std::vector<uint32_t> el1_sync_lower;
  EmitAppendTrapLog(el1_sync_lower, /*extra_reg=*/20);
  el1_sync_lower.push_back(asm64::Mrs(17, sys::kEsrEl1));
  el1_sync_lower.push_back(asm64::Bitfield(true, 2U, 17, 17, 26U, 31U));  // LSR #26 (EC)

  // If EC == SVC_A64 (0x15): just `ERET` preserving cleared `SPSR_EL1.SS`.
  el1_sync_lower.push_back(asm64::SubsImm(true, 31, 17, static_cast<uint16_t>(A64Ec::SVC_A64)));
  el1_sync_lower.push_back(asm64::BCond(1U, 8));  // B.NE +8 (skip ERET)
  el1_sync_lower.push_back(asm64::Eret());

  // If EC == SOFT_STEP_LOWER (0x32): re-arm `SPSR_EL1 = EL0t | SS` and `ERET`.
  el1_sync_lower.push_back(
      asm64::SubsImm(true, 31, 17, static_cast<uint16_t>(A64Ec::SOFT_STEP_LOWER)));
  const size_t skip_rearm_idx = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());  // patched B.NE to EL1 self-step phase
  EmitLoadImm64(el1_sync_lower, 1, a64::kPstateEl0 | a64::kPstateSs);
  el1_sync_lower.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_sync_lower.push_back(asm64::Eret());

  const size_t el1_self_step_idx = el1_sync_lower.size();
  el1_sync_lower[skip_rearm_idx] =
      asm64::BCond(1U, static_cast<int32_t>((el1_self_step_idx - skip_rearm_idx) * 4U));

  // EL1 self-step phase: `MDSCR = SS | KDE`, `PSTATE.D` is currently `1` (masked).
  EmitLoadImm64(el1_sync_lower, 1, prism::kA64MdscrSs | prism::kA64MdscrKde);
  el1_sync_lower.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  el1_sync_lower.push_back(asm64::Movz(true, 24, 0U));
  el1_sync_lower.push_back(asm64::AddImm(true, 24, 24, 1U));  // Masked by D=1
  el1_sync_lower.push_back(asm64::AddImm(true, 24, 24, 1U));  // Masked by D=1
  // `MSR DAIFClr, #8` (`op1=3, CRm=8, op2=7`): clears `PSTATE.D = 0` while `PSTATE.SS == 0`!
  el1_sync_lower.push_back(asm64::MsrPstateImm(3U, 8U, 7U));
  const Addr expected_el1_step_pc =
      kVectorsPc + 0x400ULL + static_cast<Addr>(el1_sync_lower.size()) * 4ULL;
  el1_sync_lower.push_back(asm64::AddImm(true, 24, 24, 100U));  // Must trap `SOFT_STEP_SAME`!
  EmitPsciHalt(el1_sync_lower);

  // EL1 sync handler from EL1h (`VBAR + 0x200`): log `{ESR, ELR, FAR, SPSR, X24}` and halt.
  std::vector<uint32_t> el1_sync_spx;
  EmitAppendTrapLog(el1_sync_spx, /*extra_reg=*/24);
  EmitPsciHalt(el1_sync_spx);

  for (bool use_jit : {false, true}) {
    SCOPED_TRACE(use_jit ? "jit" : "ir-interp");
    const DebugRunOutcome r =
        RunDebugBareMetal(el1_boot, el1_sync_spx, el1_sync_lower, el0_code, use_jit);
    ASSERT_TRUE(r.halted_via_psci);
    ASSERT_EQ(r.traps.size(), 6U);

    // Trap 0: `SOFT_STEP_LOWER` at `kEl0Pc + 4` after `ADD X20, #1` retired (`X20 == 1`).
    EXPECT_EQ(r.traps[0].esr, prism::PackA64Esr(A64Ec::SOFT_STEP_LOWER, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[0].elr, kEl0Pc + 4ULL);
    EXPECT_EQ(r.traps[0].extra, 1ULL);

    // Trap 1: `SVC #0x7` at `kEl0Pc + 4` -> `ELR = kEl0Pc + 8`, `SPSR_EL1.SS` CLEARED (`0`)!
    EXPECT_EQ(r.traps[1].esr, prism::PackA64Esr(A64Ec::SVC_A64, 0x7U));
    EXPECT_EQ(r.traps[1].elr, kEl0Pc + 8ULL);
    EXPECT_EQ(r.traps[1].spsr & a64::kPstateSs, 0ULL);

    // Trap 2: Immediate `SOFT_STEP_LOWER` at `kEl0Pc + 8` after `ERET` (`X20` STILL `1`!).
    EXPECT_EQ(r.traps[2].esr, prism::PackA64Esr(A64Ec::SOFT_STEP_LOWER, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[2].elr, kEl0Pc + 8ULL);
    EXPECT_EQ(r.traps[2].extra, 1ULL);

    // Trap 3: `SOFT_STEP_LOWER` at `kEl0Pc + 12` after `ADD X20, #10` retired (`X20 == 11`).
    EXPECT_EQ(r.traps[3].esr, prism::PackA64Esr(A64Ec::SOFT_STEP_LOWER, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[3].elr, kEl0Pc + 12ULL);
    EXPECT_EQ(r.traps[3].extra, 11ULL);

    // Trap 4: `DATA_ABORT_LOWER` at `kEl0Pc + 12` preserves `SPSR_EL1.SS == 1`!
    EXPECT_EQ(prism::UnpackA64EsrEc(r.traps[4].esr), A64Ec::DATA_ABORT_LOWER);
    EXPECT_EQ(r.traps[4].elr, kEl0Pc + 12ULL);
    EXPECT_EQ(r.traps[4].far, kUnmappedVa);
    EXPECT_NE(r.traps[4].spsr & a64::kPstateSs, 0ULL);

    // Trap 5: EL1 self-step `SOFT_STEP_SAME` right after `DAIFClr #8` (`X24 == 2`, not `102`).
    EXPECT_EQ(r.traps[5].esr, prism::PackA64Esr(A64Ec::SOFT_STEP_SAME, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[5].elr, expected_el1_step_pc);
    EXPECT_EQ(r.traps[5].extra, 2ULL);
  }
}

TEST(A64BareMetalTest, GuestExecBreakpointsTbiPriorityAndFetchFaultOrdering) {
  // EL1 boot: enable TBI0 (`TBID0 = 0`), `MDSCR = MDE | KDE`, arm `DBGBVR0 = kEl0Pc + 4`
  // (untagged) with `PMC = EL0`, and `ERET` to tagged `0xAB00... | kEl0Pc`.
  std::vector<uint32_t> el1_boot;
  EmitEl1MmuBootstrap(el1_boot, /*enable_tbi0=*/true, /*enable_dze=*/false);
  EmitLoadImm64(el1_boot, 1, prism::kA64MdscrMde | prism::kA64MdscrKde);
  el1_boot.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  EmitLoadImm64(el1_boot, 1, kEl0Pc + 4ULL);
  el1_boot.push_back(asm64::Msr(sys::DbgBvrEl1(0U), 1));
  EmitLoadImm64(el1_boot, 1, 1ULL | (2ULL << 1) | (0xFULL << 5));  // E=1, PMC=EL0, BAS=0xF
  el1_boot.push_back(asm64::Msr(sys::DbgBcrEl1(0U), 1));

  el1_boot.push_back(asm64::Movz(true, 20, 0U));
  EmitLoadImm64(el1_boot, 25, kUnmappedVa);
  EmitLoadImm64(el1_boot, 1, 0xAB00'0000'0000'0000ULL | kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  EmitLoadImm64(el1_boot, 1, a64::kPstateEl0);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // EL0 code at `kEl0Pc`:
  //   +0x00: ADD X20, X20, #1
  //   +0x04: ADD X20, X20, #10   (BP0 target; also Active-pending SS priority check)
  //   +0x08: BR X25              (jumps to `kUnmappedVa` armed with BP0 -> `INSN_ABORT` wins!)
  const std::vector<uint32_t> el0_code = {
      asm64::AddImm(true, 20, 20, 1U),
      asm64::AddImm(true, 20, 20, 10U),
      asm64::Br(25),
  };

  // EL1 sync handler from EL0 (`VBAR + 0x400`):
  //   Stage 0 (trap 0 = `BREAKPOINT_LOWER` at `+4`): enable `MDSCR.SS = 1` with `SPSR.SS = 0`
  //     (`Active-pending`) and `ERET` to same `+4` -> `SOFT_STEP_LOWER` must beat `DBGBVR0`!
  //   Stage 1 (trap 1 = `SOFT_STEP_LOWER` at `+4`): disable `SS`, retarget `DBGBVR0 = kUnmappedVa`,
  //     advance `ELR = kEl0Pc + 8` (`BR X25`), and `ERET` -> `INSN_ABORT_LOWER` must beat
  //     `DBGBVR0`!
  //   Stage 2 (trap 2 = `INSN_ABORT_LOWER` at `kUnmappedVa`): test EL1 `DBGBVR1` (`PMC = EL1`)
  //     first masked (`D=1`, must NOT fire) and then unmasked (`D=0`, must fire `BREAKPOINT_SAME`)!
  std::vector<uint32_t> el1_sync_lower;
  EmitAppendTrapLog(el1_sync_lower, /*extra_reg=*/20);
  EmitLoadImm64(el1_sync_lower, 14, kLogPhys);
  el1_sync_lower.push_back(asm64::LdrStrUimm(3, 1, 15, 14, 0));  // X15 = trap_count (1, 2, 3)

  // If count == 1: enable SS alongside MDE, keep `SPSR.SS = 0`, `ERET` to same `ELR`.
  el1_sync_lower.push_back(asm64::SubsImm(true, 31, 15, 1U));
  const size_t br_stage1_idx = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());
  EmitLoadImm64(el1_sync_lower, 1, prism::kA64MdscrMde | prism::kA64MdscrKde | prism::kA64MdscrSs);
  el1_sync_lower.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  EmitLoadImm64(el1_sync_lower, 1, a64::kPstateEl0);
  el1_sync_lower.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_sync_lower.push_back(asm64::Eret());

  // If count == 2: disable SS, retarget BP0 to `kUnmappedVa`, `ELR = kEl0Pc + 8`, `ERET`.
  const size_t stage1_idx = el1_sync_lower.size();
  el1_sync_lower[br_stage1_idx] =
      asm64::BCond(1U, static_cast<int32_t>((stage1_idx - br_stage1_idx) * 4U));
  el1_sync_lower.push_back(asm64::SubsImm(true, 31, 15, 2U));
  const size_t br_stage2_idx = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());
  EmitLoadImm64(el1_sync_lower, 1, prism::kA64MdscrMde | prism::kA64MdscrKde);
  el1_sync_lower.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  EmitLoadImm64(el1_sync_lower, 1, kUnmappedVa);
  el1_sync_lower.push_back(asm64::Msr(sys::DbgBvrEl1(0U), 1));
  EmitLoadImm64(el1_sync_lower, 1, kEl0Pc + 8ULL);
  el1_sync_lower.push_back(asm64::Msr(sys::kElrEl1, 1));
  el1_sync_lower.push_back(asm64::Eret());

  // Stage 2 (count == 3): test EL1 `DBGBVR1` (`PMC = EL1`) masked (`D=1`) then unmasked (`D=0`).
  const size_t stage2_idx = el1_sync_lower.size();
  el1_sync_lower[br_stage2_idx] =
      asm64::BCond(1U, static_cast<int32_t>((stage2_idx - br_stage2_idx) * 4U));
  el1_sync_lower.push_back(asm64::Movz(true, 26, 0U));
  const size_t patch_bvr1_lo = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());
  el1_sync_lower.push_back(asm64::Nop());
  el1_sync_lower.push_back(asm64::Nop());
  el1_sync_lower.push_back(asm64::Nop());
  el1_sync_lower.push_back(asm64::Msr(sys::DbgBvrEl1(1U), 1));
  EmitLoadImm64(el1_sync_lower, 1, 1ULL | (1ULL << 1) | (0xFULL << 5));  // E=1, PMC=EL1, BAS=0xF
  el1_sync_lower.push_back(asm64::Msr(sys::DbgBcrEl1(1U), 1));

  // First pass (`X26 == 0`, `D == 1`): passes through `el1_bp_pc`, increments `X26 = 1`,
  // clears `PSTATE.D = 0` via `MSR DAIFClr, #8`, and loops back to `el1_bp_pc` -> traps `0x31`!
  const size_t el1_bp_idx = el1_sync_lower.size();
  const Addr expected_el1_bp_pc = kVectorsPc + 0x400ULL + static_cast<Addr>(el1_bp_idx) * 4ULL;
  el1_sync_lower.push_back(asm64::AddImm(true, 26, 26, 1U));  // `el1_bp_pc`!
  el1_sync_lower.push_back(asm64::MsrPstateImm(3U, 8U, 7U));  // Clear `PSTATE.D`
  el1_sync_lower.push_back(asm64::B(-8));                     // Branch back to `el1_bp_pc`!

  // Patch the 4-instruction 64-bit load of `expected_el1_bp_pc` into `X1`.
  el1_sync_lower[patch_bvr1_lo + 0U] =
      asm64::Movz(true, 1, static_cast<uint16_t>(expected_el1_bp_pc & 0xFFFFU), 0U);
  el1_sync_lower[patch_bvr1_lo + 1U] =
      asm64::Movk(true, 1, static_cast<uint16_t>((expected_el1_bp_pc >> 16) & 0xFFFFU), 1U);
  el1_sync_lower[patch_bvr1_lo + 2U] =
      asm64::Movk(true, 1, static_cast<uint16_t>((expected_el1_bp_pc >> 32) & 0xFFFFU), 2U);
  el1_sync_lower[patch_bvr1_lo + 3U] =
      asm64::Movk(true, 1, static_cast<uint16_t>((expected_el1_bp_pc >> 48) & 0xFFFFU), 3U);

  // EL1h sync handler (`VBAR + 0x200`): log `{ESR, ELR, FAR, SPSR, X26}` and halt.
  std::vector<uint32_t> el1_sync_spx;
  EmitAppendTrapLog(el1_sync_spx, /*extra_reg=*/26);
  EmitPsciHalt(el1_sync_spx);

  for (bool use_jit : {false, true}) {
    SCOPED_TRACE(use_jit ? "jit" : "ir-interp");
    const DebugRunOutcome r =
        RunDebugBareMetal(el1_boot, el1_sync_spx, el1_sync_lower, el0_code, use_jit);
    ASSERT_TRUE(r.halted_via_psci);
    ASSERT_EQ(r.traps.size(), 4U);

    // Trap 0: EL0 `BREAKPOINT_LOWER` (`0x30`) with TBI match (`X20 == 1`, `+4` not executed).
    EXPECT_EQ(r.traps[0].esr, prism::PackA64Esr(A64Ec::BREAKPOINT_LOWER, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[0].elr, kEl0Pc + 4ULL);
    EXPECT_EQ(r.traps[0].extra, 1ULL);

    // Trap 1: `Active-pending` `SOFT_STEP_LOWER` (`0x32`) beats `DBGBVR0` at same PC!
    EXPECT_EQ(r.traps[1].esr, prism::PackA64Esr(A64Ec::SOFT_STEP_LOWER, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[1].elr, kEl0Pc + 4ULL);
    EXPECT_EQ(r.traps[1].extra, 1ULL);

    // Trap 2: `INSN_ABORT_LOWER` (`0x20`) beats `DBGBVR0` on unmapped PC!
    EXPECT_EQ(prism::UnpackA64EsrEc(r.traps[2].esr), A64Ec::INSN_ABORT_LOWER);
    EXPECT_EQ(r.traps[2].elr, kUnmappedVa);

    // Trap 3: EL1 `BREAKPOINT_SAME` (`0x31`) fires only after `PSTATE.D = 0` (`X26 == 1`).
    EXPECT_EQ(r.traps[3].esr, prism::PackA64Esr(A64Ec::BREAKPOINT_SAME, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[3].elr, expected_el1_bp_pc);
    EXPECT_EQ(r.traps[3].extra, 1ULL);
  }
}

TEST(A64BareMetalTest, GuestWatchpointsLscBasMaskTbiLseDcZvaAndDataAbortPriority) {
  // EL1 boot: enable TBI0, `SCTLR_EL1.DZE = 1`, `MDSCR_EL1.MDE = 1`, and start
  // with `DBGWVR0 = kDataAliasVa`, `LSC = 01` (load-only), `PAC = EL0`, `BAS = 0xFF`.
  std::vector<uint32_t> el1_boot;
  EmitEl1MmuBootstrap(el1_boot, /*enable_tbi0=*/true, /*enable_dze=*/true);
  EmitLoadImm64(el1_boot, 1, prism::kA64MdscrMde);
  el1_boot.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  EmitLoadImm64(el1_boot, 1, kDataAliasVa);
  el1_boot.push_back(asm64::Msr(sys::DbgWvrEl1(0U), 1));
  EmitLoadImm64(el1_boot, 1, 1ULL | (2ULL << 1) | (1ULL << 3) | (0xFFULL << 5));
  el1_boot.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));

  // Registers passed to EL0:
  //   X20 = kDataAliasVa, X21 = tagged `0xAB00.. | kDataAliasVa`, X22 = kUnmappedVa,
  //   X23 = 0x1122334455667788, X24 = 0xDEAD_BEEF_CAFE_BABE, X25 = 0x55AA_55AA_55AA_55AA.
  EmitLoadImm64(el1_boot, 20, kDataAliasVa);
  EmitLoadImm64(el1_boot, 21, 0xAB00'0000'0000'0000ULL | kDataAliasVa);
  EmitLoadImm64(el1_boot, 22, kUnmappedVa);
  EmitLoadImm64(el1_boot, 23, 0x1122'3344'5566'7788ULL);
  EmitLoadImm64(el1_boot, 24, 0xDEAD'BEEF'CAFE'BABEULL);
  EmitLoadImm64(el1_boot, 25, 0x55AA'55AA'55AA'55AAULL);

  EmitLoadImm64(el1_boot, 1, kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  EmitLoadImm64(el1_boot, 1, a64::kPstateEl0);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // EL0 test sequence (`kEl0Pc`):
  //   0 (+0x00): STR X23, [X20]         (LSC=01 load-only -> MUST pass! `[0] = X23`)
  //   1 (+0x04): LDR X26, [X20]         (LSC=01 -> trap 0: `WATCHPOINT_LOWER`, `WnR=0`)
  //   2 (+0x08): STR W24, [X20]         (Handler switched to `LSC=10, BAS=0x10` byte 4 ->
  //                                      4B store to bytes 0..3 MUST pass! `[0].lo = CAFEBABE`)
  //   3 (+0x0C): STR X25, [X21]         (8B store via tagged `0xAB..` -> trap 1: `WnR=1`,
  //                                      `FAR = 0xAB00..0010_0004`, memory UNCHANGED!)
  //   4 (+0x10): LDADD X25, X27, [X20]  (Handler switched to `LSC=01, BAS=0xFF` -> trap 2:
  //                                      LSE RMW matches load WP, `WnR=1`, memory UNCHANGED!)
  //   5 (+0x14): LDADD X25, X27, [X20]  (Handler switched to `LSC=10, BAS=0xFF` -> trap 3:
  //                                      LSE RMW matches store WP, `WnR=1`, memory UNCHANGED!)
  //   6 (+0x18): STR X25, [X20, #48]    (Handler switched to `MASK=6` 64B window -> trap 4:
  //                                      `FAR = kDataAliasVa + 48`, `[+48]` UNCHANGED!)
  //   7 (+0x1C): DC ZVA, X28            (Handler set `X28 = kDataAliasVa + 16`,
  //                                      `DBGWVR0 = kDataAliasVa + 32, BAS=0xFF, LSC=10` ->
  //                                      trap 5: `WnR=1, CM=0`, `FAR = kDataAliasVa + 32`,
  //                                      `[+32]` stays non-zero!)
  //   8 (+0x20): STR X25, [X22]         (Handler set `DBGWVR0 = kUnmappedVa, BAS=0xFF, LSC=10` ->
  //                                      trap 6: `DATA_ABORT_LOWER` MUST beat Guest WP!)
  const std::vector<uint32_t> el0_code = {
      asm64::LdrStrUimm(3, 0, 23, 20, 0),       // +0x00 STR X23, [X20]
      asm64::LdrStrUimm(3, 1, 26, 20, 0),       // +0x04 LDR X26, [X20]
      asm64::LdrStrUimm(2, 0, 24, 20, 0),       // +0x08 STR W24, [X20]
      asm64::LdrStrUimm(3, 0, 25, 21, 0),       // +0x0C STR X25, [X21]
      asm64::LseLdop(3, 0, false, 25, 27, 20),  // +0x10 LDADD X25, X27, [X20]
      asm64::LseLdop(3, 0, false, 25, 27, 20),  // +0x14 LDADD X25, X27, [X20]
      asm64::LdrStrUimm(3, 0, 25, 20, 6),       // +0x18 STR X25, [X20, #48]
      asm64::Sys(3, 7, 4, 1, 28),               // +0x1C DC ZVA, X28
      asm64::LdrStrUimm(3, 0, 25, 22, 0),       // +0x20 STR X25, [X22]
  };

  // EL1 sync handler from EL0: logs `{ESR, ELR, FAR, SPSR, [kDataPhys]}`,
  // reconfigures `DBGWVR0/WCR0` for the next sub-case, advances `ELR += 4`, and `ERET`s.
  std::vector<uint32_t> el1_sync_lower;
  EmitLoadImm64(el1_sync_lower, 13, kDataPhys);
  el1_sync_lower.push_back(asm64::LdrStrUimm(3, 1, 12, 13, 0));  // X12 = [kDataPhys] snapshot
  EmitAppendTrapLog(el1_sync_lower, /*extra_reg=*/12);

  // Advance `ELR_EL1 += 4` to skip the trapped EL0 instruction.
  el1_sync_lower.push_back(asm64::Mrs(17, sys::kElrEl1));
  el1_sync_lower.push_back(asm64::AddImm(true, 17, 17, 4U));
  el1_sync_lower.push_back(asm64::Msr(sys::kElrEl1, 17));

  EmitLoadImm64(el1_sync_lower, 14, kLogPhys);
  el1_sync_lower.push_back(asm64::LdrStrUimm(3, 1, 15, 14, 0));  // X15 = trap_count (1..7)

  auto emit_case = [&](uint16_t count_val, const std::function<void()>& body) {
    el1_sync_lower.push_back(asm64::SubsImm(true, 31, 15, count_val));
    const size_t br_idx = el1_sync_lower.size();
    el1_sync_lower.push_back(asm64::Nop());
    body();
    el1_sync_lower.push_back(asm64::Eret());
    const size_t next_idx = el1_sync_lower.size();
    el1_sync_lower[br_idx] = asm64::BCond(1U, static_cast<int32_t>((next_idx - br_idx) * 4U));
  };

  // After trap 1 (`LDR`): set `LSC = 10, BAS = 0x10` (byte 4 only).
  emit_case(1U, [&]() {
    EmitLoadImm64(el1_sync_lower, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0x10ULL << 5));
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  });
  // After trap 2 (tagged `STR X`): set `LSC = 01, BAS = 0xFF` for LSE load-WP check.
  emit_case(2U, [&]() {
    EmitLoadImm64(el1_sync_lower, 1, 1ULL | (2ULL << 1) | (1ULL << 3) | (0xFFULL << 5));
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  });
  // After trap 3 (LSE load-WP): set `LSC = 10, BAS = 0xFF` for LSE store-WP check.
  emit_case(3U, [&]() {
    EmitLoadImm64(el1_sync_lower, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0xFFULL << 5));
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  });
  // After trap 4 (LSE store-WP): set `MASK = 6` (64B window), `LSC = 10` for `STR [X20, #48]`.
  emit_case(4U, [&]() {
    EmitLoadImm64(el1_sync_lower, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (6ULL << 24));
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  });
  // After trap 5 (`MASK=6` store): set `DBGWVR0 = kDataAliasVa + 32`, `BAS = 0xFF`, `LSC = 10`,
  // `X28 = kDataAliasVa + 16` for `DC ZVA`.
  emit_case(5U, [&]() {
    EmitLoadImm64(el1_sync_lower, 1, kDataAliasVa + 32ULL);
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWvrEl1(0U), 1));
    EmitLoadImm64(el1_sync_lower, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0xFFULL << 5));
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
    EmitLoadImm64(el1_sync_lower, 28, kDataAliasVa + 16ULL);
  });
  // After trap 6 (`DC ZVA`): set `DBGWVR0 = kUnmappedVa`, `BAS = 0xFF`, `LSC = 10` for Data Abort
  // priority check.
  emit_case(6U, [&]() {
    EmitLoadImm64(el1_sync_lower, 1, kUnmappedVa);
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWvrEl1(0U), 1));
    EmitLoadImm64(el1_sync_lower, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0xFFULL << 5));
    el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  });
  // After trap 7 (Data Abort): halt cleanly!
  EmitPsciHalt(el1_sync_lower);

  constexpr uint64_t kSentinel32 = 0x7777'7777'7777'7777ULL;
  constexpr uint64_t kSentinel48 = 0x8888'8888'8888'8888ULL;
  auto init_data = [&](AddressSpace& bus) {
    ASSERT_TRUE(bus.WritePhys(kDataPhys + 32ULL, 8U, kSentinel32));
    ASSERT_TRUE(bus.WritePhys(kDataPhys + 48ULL, 8U, kSentinel48));
  };

  for (bool use_jit : {false, true}) {
    SCOPED_TRACE(use_jit ? "jit" : "ir-interp");
    const DebugRunOutcome r =
        RunDebugBareMetal(el1_boot, {}, el1_sync_lower, el0_code, use_jit, init_data);
    ASSERT_TRUE(r.halted_via_psci);
    ASSERT_EQ(r.traps.size(), 7U);

    // Trap 0: Load watchpoint (`WnR = 0`, `DFSC = 0x22`), initial store committed `0x1122..7788`.
    EXPECT_EQ(r.traps[0].esr, prism::PackA64Esr(A64Ec::WATCHPOINT_LOWER, prism::kA64DebugIssFsc));
    EXPECT_EQ(r.traps[0].elr, kEl0Pc + 4ULL);
    EXPECT_EQ(r.traps[0].far, kDataAliasVa);
    EXPECT_EQ(r.traps[0].extra, 0x1122'3344'5566'7788ULL);

    // Trap 1: `BAS = 0x10` (byte 4) + TBI tagged `STR X` -> 4B store at `+0x08` passed
    // (`0x11223344CAFEBABE`), 8B tagged store trapped with RAW tagged `FAR = 0xAB00..0010_0004`,
    // `WnR = 1, CM = 0`, and memory NOT mutated!
    const uint64_t expected_wp_write_esr = prism::PackA64Esr(
        A64Ec::WATCHPOINT_LOWER, prism::kA64DebugIssFsc | prism::kA64DataAbortWnr);
    EXPECT_EQ(r.traps[1].esr, expected_wp_write_esr);
    EXPECT_EQ(r.traps[1].elr, kEl0Pc + 12ULL);
    EXPECT_EQ(r.traps[1].far, 0xAB00'0000'0000'0000ULL | (kDataAliasVa + 4ULL));
    EXPECT_EQ(r.traps[1].extra, 0x1122'3344'CAFE'BABEULL);

    // Trap 2 & Trap 3: `FEAT_LSE` `LDADD` matched BOTH load-only (`LSC=01`) and store-only
    // (`LSC=10`) watchpoints with `WnR = 1` and left `[kDataPhys]` unmutated!
    EXPECT_EQ(r.traps[2].esr, expected_wp_write_esr);
    EXPECT_EQ(r.traps[2].elr, kEl0Pc + 16ULL);
    EXPECT_EQ(r.traps[2].far, kDataAliasVa);
    EXPECT_EQ(r.traps[2].extra, 0x1122'3344'CAFE'BABEULL);

    EXPECT_EQ(r.traps[3].esr, expected_wp_write_esr);
    EXPECT_EQ(r.traps[3].elr, kEl0Pc + 20ULL);
    EXPECT_EQ(r.traps[3].far, kDataAliasVa);
    EXPECT_EQ(r.traps[3].extra, 0x1122'3344'CAFE'BABEULL);

    // Trap 4: `MASK = 6` (64-byte power-of-2 range) hit at `kDataAliasVa + 48`.
    EXPECT_EQ(r.traps[4].esr, expected_wp_write_esr);
    EXPECT_EQ(r.traps[4].elr, kEl0Pc + 24ULL);
    EXPECT_EQ(r.traps[4].far, kDataAliasVa + 48ULL);

    // Trap 5: `DC ZVA` hit store watchpoint with **`WnR = 1, CM = 0`** (`ISS = 0x62`),
    // `FAR = kDataAliasVa + 32`, and left memory unzeroed!
    EXPECT_EQ(r.traps[5].esr, expected_wp_write_esr);
    EXPECT_EQ(r.traps[5].esr & prism::kA64DataAbortCm, 0ULL);
    EXPECT_EQ(r.traps[5].elr, kEl0Pc + 28ULL);
    EXPECT_EQ(r.traps[5].far, kDataAliasVa + 32ULL);

    // Trap 6: `DATA_ABORT_LOWER` beat Guest Watchpoint on unmapped VA!
    EXPECT_EQ(prism::UnpackA64EsrEc(r.traps[6].esr), A64Ec::DATA_ABORT_LOWER);
    EXPECT_EQ(r.traps[6].elr, kEl0Pc + 32ULL);
    EXPECT_EQ(r.traps[6].far, kUnmappedVa);

    // Synchronous pre-access semantics: none of the trapped stores/`LDADD`/`DC ZVA` mutated RAM!
    EXPECT_EQ(r.data_word0, 0x1122'3344'CAFE'BABEULL);
    EXPECT_EQ(r.data_word4, kSentinel32);
    EXPECT_EQ(r.data_word6, kSentinel48);
  }
}

}  // namespace
