// =============================================================================
// tests/unit/test_gdb_aarch64.cpp — AArch64 Machine GDB Debug & Watchpoint Tests
// =============================================================================

#include "unit/gdb_test_helpers.hpp"

#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <elfio/elfio.hpp>

#include "core/arch/aarch64/a64_debug_unit.hpp"
#include "core/arch/aarch64/a64_defs.hpp"
#include "core/mmu/address_space.hpp"
#include "jit/backend/jit_target.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/machine.hpp"
#include "tests/a64_asm_gen.hpp"

namespace {

using namespace prism::test_gdb;

void EmitA64Imm64(std::vector<uint32_t>& out, uint8_t rd, uint64_t val) {
  out.push_back(prism::a64_asm::Movz(true, rd, static_cast<uint16_t>(val & 0xFFFFU), 0U));
  for (uint8_t hw = 1U; hw < 4U; ++hw) {
    const uint16_t chunk = static_cast<uint16_t>((val >> (hw * 16U)) & 0xFFFFU);
    if (chunk != 0U) {
      out.push_back(prism::a64_asm::Movk(true, rd, chunk, hw));
    }
  }
}

std::string WriteTempA64Elf(const std::string& name, uint64_t entry_pc,
                            const std::vector<std::pair<uint64_t, std::vector<uint32_t>>>& segs) {
  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_AARCH64);
  writer.set_entry(entry_pc);

  size_t idx = 0U;
  for (const auto& [addr, words] : segs) {
    ELFIO::section* sec = writer.sections.add(".seg" + std::to_string(idx++));
    sec->set_type(ELFIO::SHT_PROGBITS);
    sec->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
    sec->set_addr_align(4U);
    sec->set_address(addr);
    sec->set_data(reinterpret_cast<const char*>(words.data()),
                  static_cast<ELFIO::Elf_Word>(words.size() * 4U));

    ELFIO::segment* seg = writer.segments.add();
    seg->set_type(ELFIO::PT_LOAD);
    seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
    seg->set_virtual_address(addr);
    seg->set_physical_address(addr);
    seg->set_align(0x1000U);
    seg->add_section_index(sec->get_index(), sec->get_addr_align());
  }

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("prism_gdb_a64_" + name + "_" + std::to_string(getpid()) + ".elf");
  EXPECT_TRUE(writer.save(path.string()));
  return path.string();
}

prism::MachineConfig MakeA64GdbConfig(const std::string& elf_path,
                                      prism::MachineConfig::ExecMode mode) {
  prism::MachineConfig cfg{};
  cfg.platform.arch = prism::GuestArch::AARCH64;
  cfg.platform.board_kind = prism::BoardKind::VIRT;
  cfg.platform.exec_mode = mode;
  cfg.platform.ram_mb = 32U;
  cfg.platform.num_cpus = 1U;
  cfg.boot.kernel_path = elf_path;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;
  return cfg;
}

TEST(GdbA64MachineTest, HostGdbPriorityOverGuestDebugAndCpsrPreservesPstateSs) {
  namespace a64 = prism::a64;
  namespace asm64 = prism::a64_asm;
  namespace sys = prism::a64_sysreg;

  constexpr prism::Addr kDramBase = 0x4000'0000ULL;
  constexpr prism::Addr kEntry = kDramBase + 0x0000'1000ULL;
  constexpr prism::Addr kVectors = kDramBase + 0x0000'2000ULL;
  constexpr prism::Addr kEl0Pc = kDramBase + 0x0000'3000ULL;
  constexpr prism::Addr kWatchAddr = kDramBase + 0x0002'0000ULL;

  // EL1 boot: install `VBAR_EL1`, arm Guest `DBGBVR0 = kEl0Pc`, `DBGWVR0 = kWatchAddr`
  // (`LSC=10` store-only, `PAC=EL0`, `BAS=0xFF`), `MDSCR_EL1 = MDE | SS`, and `ERET`
  // to `kEl0Pc` with `SPSR_EL1 = EL0t | SS` (`Active-not-pending`).
  std::vector<uint32_t> el1_boot;
  EmitA64Imm64(el1_boot, 1, kVectors);
  el1_boot.push_back(asm64::Msr(sys::kVbarEl1, 1));
  EmitA64Imm64(el1_boot, 1, kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::DbgBvrEl1(0U), 1));
  EmitA64Imm64(el1_boot, 1, 1ULL | (2ULL << 1) | (0xFULL << 5));  // E=1, PMC=EL0, BAS=0xF
  el1_boot.push_back(asm64::Msr(sys::DbgBcrEl1(0U), 1));
  EmitA64Imm64(el1_boot, 1, kWatchAddr);
  el1_boot.push_back(asm64::Msr(sys::DbgWvrEl1(0U), 1));
  EmitA64Imm64(el1_boot, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0xFFULL << 5));
  el1_boot.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  EmitA64Imm64(el1_boot, 1, prism::kA64MdscrMde | prism::kA64MdscrSs);
  el1_boot.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  el1_boot.push_back(asm64::Movz(true, 12, 0U));  // X12 = guest debug handler entry counter
  EmitA64Imm64(el1_boot, 20, kWatchAddr);
  EmitA64Imm64(el1_boot, 21, 0x1234'5678'9ABC'DEF0ULL);
  EmitA64Imm64(el1_boot, 1, kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  EmitA64Imm64(el1_boot, 1, a64::kPstateEl0 | a64::kPstateSs);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // EL0 code at `kEl0Pc`:
  //   +0x00: ADD X9, X9, #1          (Co-located with Host `Z0` + Guest `DBGBVR0`)
  //   +0x04: STR X21, [X20]          (Co-located with Host `Z2` + Guest `DBGWVR0`)
  //   +0x08: SVC #0x99               (Signals clean test completion -> PSCI SYSTEM_OFF)
  const std::vector<uint32_t> el0_code = {
      asm64::AddImm(true, 9, 9, 1U),
      asm64::LdrStrUimm(3, 0, 21, 20, 0),
      asm64::Svc(0x99U),
  };

  // EL1 sync handler (`kVectors + 0x400`):
  //   - If `EC == SVC_A64`: PSCI `SYSTEM_OFF` (`HVC #0` with `X0 = 0x84000008`).
  //   - Else (Guest BP / WP / SoftStep): increment `X12`, disarm the firing debug
  //     source (`DBGBCR0 = 0`, `DBGWCR0 = 0`, `MDSCR_EL1 = MDE`), and `ERET`!
  std::vector<uint32_t> el1_sync_lower;
  el1_sync_lower.push_back(asm64::Mrs(17, sys::kEsrEl1));
  el1_sync_lower.push_back(asm64::Bitfield(true, 2U, 17, 17, 26U, 31U));  // EC
  el1_sync_lower.push_back(
      asm64::SubsImm(true, 31, 17, static_cast<uint16_t>(prism::A64Ec::SVC_A64)));
  const size_t br_dbg_idx = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());
  EmitA64Imm64(el1_sync_lower, 0, 0x8400'0008ULL);
  el1_sync_lower.push_back(asm64::Hvc(0U));
  el1_sync_lower.push_back(asm64::B(0));

  const size_t dbg_idx = el1_sync_lower.size();
  el1_sync_lower[br_dbg_idx] = asm64::BCond(1U, static_cast<int32_t>((dbg_idx - br_dbg_idx) * 4U));
  el1_sync_lower.push_back(asm64::AddImm(true, 12, 12, 1U));
  // If `EC == BREAKPOINT_LOWER`: disarm `DBGBCR0` and `MDSCR.SS` so we reach `STR X21, [X20]`.
  el1_sync_lower.push_back(
      asm64::SubsImm(true, 31, 17, static_cast<uint16_t>(prism::A64Ec::BREAKPOINT_LOWER)));
  const size_t br_not_bp = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());
  el1_sync_lower.push_back(asm64::Msr(sys::DbgBcrEl1(0U), 31));
  EmitA64Imm64(el1_sync_lower, 1, prism::kA64MdscrMde);
  el1_sync_lower.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  el1_sync_lower.push_back(asm64::Eret());

  const size_t not_bp_idx = el1_sync_lower.size();
  el1_sync_lower[br_not_bp] = asm64::BCond(1U, static_cast<int32_t>((not_bp_idx - br_not_bp) * 4U));
  // Else (`WATCHPOINT_LOWER`): disarm `DBGWCR0` and `ERET` so `STR` completes cleanly!
  el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 31));
  el1_sync_lower.push_back(asm64::Eret());

  for (const auto mode :
       {prism::MachineConfig::ExecMode::IR_INTERP, prism::MachineConfig::ExecMode::JIT}) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempA64Elf(
        "host_gdb_over_guest_dbg", kEntry,
        {{kEntry, el1_boot}, {kVectors + 0x400ULL, el1_sync_lower}, {kEl0Pc, el0_code}});

    auto machine_res = prism::Machine::Create(MakeA64GdbConfig(elf_path, mode));
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();
    const uint16_t port = machine->GdbBoundPort();

    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    ASSERT_EQ(reply, "OK");

    // 1. Verify `WriteGdbReg(kGdbRegCpsr = 33 = 0x21)` preserves `PSTATE.SS` (bit 21)!
    std::string cpsr_orig;
    ASSERT_TRUE(client.Exchange("p21", cpsr_orig));
    uint32_t orig_cpsr_val = 0U;
    ASSERT_TRUE(DecodeRegLe32(cpsr_orig, orig_cpsr_val));
    const uint32_t with_ss = orig_cpsr_val | static_cast<uint32_t>(a64::kPstateSs);
    ASSERT_TRUE(client.Exchange("P21=" + EncodeRegLe32(with_ss), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p21", reply));
    EXPECT_EQ(reply, EncodeRegLe32(with_ss));
    // Restore original CPSR before continuing.
    ASSERT_TRUE(client.Exchange("P21=" + EncodeRegLe32(orig_cpsr_val), reply));
    ASSERT_EQ(reply, "OK");

    // 2. Arm Host GDB `Z0` at `kEl0Pc` (co-located with Guest `DBGBVR0` + `MDSCR.SS`)
    //    and `Z2` at `kWatchAddr` (co-located with Guest `DBGWVR0`).
    ASSERT_TRUE(client.Exchange(fmt::format("Z0,{:x},4", kEl0Pc), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z2,{:x},8", kWatchAddr), reply));
    ASSERT_EQ(reply, "OK");

    // 3. Continue: Host GDB `Z0` MUST stop at `kEl0Pc` BEFORE Guest `DBGBVR0` fires
    //    (`X12 == 0`, `PC == kEl0Pc`, `CPSR` shows `PSTATE.SS == 1` restored by `ERET`)!
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "T05swbreak:;thread:01;");
    ASSERT_TRUE(client.Exchange("p20", reply));  // GDB reg 32 (`0x20`) = PC
    EXPECT_EQ(reply, EncodeRegLe64(kEl0Pc));
    ASSERT_TRUE(client.Exchange("pc", reply));   // GDB reg 12 (`0xc`) = X12
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));
    ASSERT_TRUE(client.Exchange("p21", reply));
    uint32_t el0_cpsr = 0U;
    ASSERT_TRUE(DecodeRegLe32(reply, el0_cpsr));
    EXPECT_NE(el0_cpsr & static_cast<uint32_t>(a64::kPstateSs), 0U);

    // 4. Remove Host `Z0` and continue: Guest `DBGBVR0` fires once (`X12 == 1`),
    //    disarms BP0 + SS, retries `ADD X9, #1`, then `STR X21, [X20]` hits Host
    //    GDB `Z2` BEFORE Guest `DBGWVR0` fires (`X12` STILL `1`, `PC == kEl0Pc + 4`,
    //    memory STILL `0`!).
    ASSERT_TRUE(client.Exchange(fmt::format("z0,{:x},4", kEl0Pc), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05watch:{:x};thread:01;", kWatchAddr));
    ASSERT_TRUE(client.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEl0Pc + 4ULL));
    ASSERT_TRUE(client.Exchange("pc", reply));
    EXPECT_EQ(reply, EncodeRegLe64(1ULL));
    uint64_t mem_before = 1ULL;
    ASSERT_TRUE(machine->Bus().ReadPhys(kWatchAddr, 8U, mem_before));
    EXPECT_EQ(mem_before, 0ULL);

    // 5. Remove Host `Z2` and continue: Guest `DBGWVR0` fires (`X12 == 2`), disarms
    //    itself, retries `STR` (committing `0x123456789ABCDEF0`), then `SVC #0x99`
    //    halts via PSCI `SYSTEM_OFF` -> `W00`!
    ASSERT_TRUE(client.Exchange(fmt::format("z2,{:x},8", kWatchAddr), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    guard.Join();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine->Cpu(0U).gpr[12], 2ULL);
    uint64_t mem_after = 0ULL;
    ASSERT_TRUE(machine->Bus().ReadPhys(kWatchAddr, 8U, mem_after));
    EXPECT_EQ(mem_after, 0x1234'5678'9ABC'DEF0ULL);
  }
}

TEST(GdbA64MachineTest, HostGdbTbiAndLseReadWatchpointTakePriorityOverGuestDebug) {
  namespace a64 = prism::a64;
  namespace asm64 = prism::a64_asm;
  namespace sys = prism::a64_sysreg;

  constexpr prism::Addr kDramBase = 0x4000'0000ULL;
  constexpr prism::Addr kEntry = kDramBase + 0x0000'1000ULL;
  constexpr prism::Addr kVectors = kDramBase + 0x0000'2000ULL;
  constexpr prism::Addr kPtL1 = kDramBase + 0x0010'0000ULL;
  constexpr prism::Addr kPtL2 = kDramBase + 0x0010'1000ULL;
  constexpr prism::Addr kEl0Pc = kDramBase + 0x0020'0000ULL;
  constexpr prism::Addr kWatchTbi = kDramBase + 0x0022'0000ULL;
  constexpr prism::Addr kWatchLse = kDramBase + 0x0022'0008ULL;

  // EL1 boot: enable Stage-1 MMU with `TCR_EL1.TBI0 = 1`, arm Guest:
  //   - `DBGWVR0 = kWatchTbi` (`PAC=EL0, LSC=10` store-only, `BAS=0xFF`)
  //   - `DBGWVR1 = kWatchLse` (`PAC=EL0, LSC=01` load-only, `BAS=0xFF`)
  //   - `MDSCR_EL1 = MDE`
  // and `ERET` to `kEl0Pc` (`EL0t`).
  std::vector<uint32_t> el1_boot;
  EmitA64Imm64(el1_boot, 1, kVectors);
  el1_boot.push_back(asm64::Msr(sys::kVbarEl1, 1));
  EmitA64Imm64(el1_boot, 1, 0xFFULL);  // MAIR attr 0 = Normal WBWA
  el1_boot.push_back(asm64::Msr(sys::kMairEl1, 1));
  EmitA64Imm64(el1_boot, 1, 25ULL | a64::kTcrEpd1 | a64::kTcrTbi0);
  el1_boot.push_back(asm64::Msr(sys::kTcrEl1, 1));
  EmitA64Imm64(el1_boot, 1, kPtL1);
  el1_boot.push_back(asm64::Msr(sys::kTtbr0El1, 1));
  EmitA64Imm64(el1_boot, 1, a64::kSctlrM | a64::kSctlrC | a64::kSctlrI | a64::kSctlrSpan);
  el1_boot.push_back(asm64::Msr(sys::kSctlrEl1, 1));
  el1_boot.push_back(asm64::Isb());

  EmitA64Imm64(el1_boot, 1, kWatchTbi);
  el1_boot.push_back(asm64::Msr(sys::DbgWvrEl1(0U), 1));
  EmitA64Imm64(el1_boot, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0xFFULL << 5));
  el1_boot.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));

  EmitA64Imm64(el1_boot, 1, kWatchLse);
  el1_boot.push_back(asm64::Msr(sys::DbgWvrEl1(1U), 1));
  EmitA64Imm64(el1_boot, 1, 1ULL | (2ULL << 1) | (1ULL << 3) | (0xFFULL << 5));
  el1_boot.push_back(asm64::Msr(sys::DbgWcrEl1(1U), 1));

  EmitA64Imm64(el1_boot, 1, prism::kA64MdscrMde);
  el1_boot.push_back(asm64::Msr(sys::kMdscrEl1, 1));

  el1_boot.push_back(asm64::Movz(true, 12, 0U));  // Guest watchpoint trap count
  EmitA64Imm64(el1_boot, 20, 0xAB00'0000'0000'0000ULL | kWatchTbi);
  EmitA64Imm64(el1_boot, 21, 0xAAAA'BBBB'CCCC'DDDDULL);
  EmitA64Imm64(el1_boot, 22, kWatchLse);
  EmitA64Imm64(el1_boot, 23, 5ULL);

  EmitA64Imm64(el1_boot, 1, kEl0Pc);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  EmitA64Imm64(el1_boot, 1, a64::kPstateEl0);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // EL0 code at `kEl0Pc`:
  //   +0x00: STR X21, [X20]         (TBI-tagged store -> Host `Z2` on canonical `kWatchTbi` wins!)
  //   +0x04: LDADD X23, X24, [X22]  (LSE RMW -> Host `Z3` read WP on `kWatchLse` wins!)
  //   +0x08: SVC #0x55              (Halt cleanly)
  const std::vector<uint32_t> el0_code = {
      asm64::LdrStrUimm(3, 0, 21, 20, 0),
      asm64::LseLdop(3, 0, false, 23, 24, 22),
      asm64::Svc(0x55U),
  };

  // EL1 sync handler (`kVectors + 0x400`): increments `X12` on guest watchpoint,
  // disarms both watchpoints, and retries, or halts via PSCI on `SVC`.
  std::vector<uint32_t> el1_sync_lower;
  el1_sync_lower.push_back(asm64::Mrs(17, sys::kEsrEl1));
  el1_sync_lower.push_back(asm64::Bitfield(true, 2U, 17, 17, 26U, 31U));
  el1_sync_lower.push_back(
      asm64::SubsImm(true, 31, 17, static_cast<uint16_t>(prism::A64Ec::SVC_A64)));
  const size_t br_wp_idx = el1_sync_lower.size();
  el1_sync_lower.push_back(asm64::Nop());
  EmitA64Imm64(el1_sync_lower, 0, 0x8400'0008ULL);
  el1_sync_lower.push_back(asm64::Hvc(0U));
  el1_sync_lower.push_back(asm64::B(0));

  const size_t wp_idx = el1_sync_lower.size();
  el1_sync_lower[br_wp_idx] = asm64::BCond(1U, static_cast<int32_t>((wp_idx - br_wp_idx) * 4U));
  el1_sync_lower.push_back(asm64::AddImm(true, 12, 12, 1U));
  // First guest WP trap (`X12 == 1`) disarms only `DBGWCR0` (keeping `DBGWCR1`
  // armed for the LSE `LDADD` Host-Z3 vs Guest-LSC01 priority check!); second
  // guest WP trap (`X12 == 2`) disarms `DBGWCR1`.
  el1_sync_lower.push_back(asm64::SubsImm(true, 31, 12, 1U));
  el1_sync_lower.push_back(asm64::BCond(1U, 12));
  el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 31));
  el1_sync_lower.push_back(asm64::Eret());
  el1_sync_lower.push_back(asm64::Msr(sys::DbgWcrEl1(1U), 31));
  el1_sync_lower.push_back(asm64::Eret());

  for (const auto mode :
       {prism::MachineConfig::ExecMode::IR_INTERP, prism::MachineConfig::ExecMode::JIT}) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempA64Elf(
        "host_gdb_tbi_lse_wp", kEntry,
        {{kEntry, el1_boot}, {kVectors + 0x400ULL, el1_sync_lower}, {kEl0Pc, el0_code}});

    auto machine_res = prism::Machine::Create(MakeA64GdbConfig(elf_path, mode));
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();

    // Populate minimal 39-bit Stage-1 tables:
    //   - `L1[1]` -> `kPtL2`
    //   - `L2[0]` (`0x4000_0000..0x401F_FFFF`): 2 MiB block, EL1 RWX (`AP = 00`)
    //   - `L2[1]` (`0x4020_0000..0x403F_FFFF`): 2 MiB block, EL0 RWX (`AP = 01`)
    constexpr uint64_t kTable = 0x3ULL;
    constexpr uint64_t kBlock = 0x1ULL;
    constexpr uint64_t kAf = uint64_t{1} << 10;
    constexpr uint64_t kApEl0Rw = uint64_t{1} << 6;
    ASSERT_TRUE(machine->Bus().WritePhys(kPtL1 + 1U * 8U, 8U, kPtL2 | kTable));
    ASSERT_TRUE(machine->Bus().WritePhys(kPtL2 + 0U * 8U, 8U, kDramBase | kBlock | kAf));
    ASSERT_TRUE(machine->Bus().WritePhys(kPtL2 + 1U * 8U, 8U,
                                         (kDramBase + 0x0020'0000ULL) | kBlock | kAf | kApEl0Rw));

    const uint16_t port = machine->GdbBoundPort();
    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    ASSERT_EQ(reply, "OK");

    // Arm Host GDB `Z2` (write) on canonical `kWatchTbi` and `Z3` (read) on `kWatchLse`.
    ASSERT_TRUE(client.Exchange(fmt::format("Z2,{:x},8", kWatchTbi), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z3,{:x},8", kWatchLse), reply));
    ASSERT_EQ(reply, "OK");

    // 1. TBI-tagged `STR X21, [0xAB00.. | kWatchTbi]`: Host GDB `Z2` MUST win BEFORE
    //    Guest `DBGWVR0` fires (`X12 == 0`, `PC == kEl0Pc`, memory still 0)!
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05watch:{:x};thread:01;", kWatchTbi));
    ASSERT_TRUE(client.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEl0Pc));
    ASSERT_TRUE(client.Exchange("pc", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));

    // Remove `Z2` and continue: Guest `DBGWVR0` fires (`X12 == 1`), disarms Guest WPs,
    // retries `STR`, and then `LDADD` hits Host GDB `Z3` (`rwatch`) BEFORE `LDADD` commits!
    ASSERT_TRUE(client.Exchange(fmt::format("z2,{:x},8", kWatchTbi), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05rwatch:{:x};thread:01;", kWatchLse));
    ASSERT_TRUE(client.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEl0Pc + 4ULL));
    ASSERT_TRUE(client.Exchange("pc", reply));
    EXPECT_EQ(reply, EncodeRegLe64(1ULL));

    // Remove `Z3` and continue to clean exit: Guest `DBGWVR1` (`LSC=01`) fires once
    // (`X12 == 2`), disarms itself, retries `LDADD` (committing `5`), and `SVC` halts!
    ASSERT_TRUE(client.Exchange(fmt::format("z3,{:x},8", kWatchLse), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    guard.Join();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine->Cpu(0U).gpr[12], 2ULL);
    uint64_t lse_val = 0ULL;
    ASSERT_TRUE(machine->Bus().ReadPhys(kWatchLse, 8U, lse_val));
    EXPECT_EQ(lse_val, 5ULL);
  }
}

}  // namespace
