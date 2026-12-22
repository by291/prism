// =============================================================================
// tests/unit/test_gdb_riscv.cpp — RISC-V Machine GDB Loopback & Target XML Tests
// =============================================================================

#include "unit/gdb_test_helpers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <elfio/elfio.hpp>

#include "common/rv64_asm.hpp"
#include "common/wait_helpers.hpp"
#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/arch/riscv/trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"
#include "jit/backend/jit_target.hpp"
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/arch/riscv/riscv_gdb.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/machine.hpp"

namespace {

using namespace prism::test_asm;
using namespace prism::test_gdb;

std::string WriteTempRv64Elf(const std::string& name, uint64_t entry_pc,
                             const std::vector<uint32_t>& insns) {
  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_RISCV);
  writer.set_entry(entry_pc);

  ELFIO::section* text = writer.sections.add(".text");
  text->set_type(ELFIO::SHT_PROGBITS);
  text->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
  text->set_addr_align(4);
  text->set_address(entry_pc);

  std::vector<char> bytes(insns.size() * 4U);
  for (size_t i = 0; i < insns.size(); ++i) {
    const uint32_t w = insns[i];
    bytes[i * 4U + 0U] = static_cast<char>(w & 0xFFU);
    bytes[i * 4U + 1U] = static_cast<char>((w >> 8) & 0xFFU);
    bytes[i * 4U + 2U] = static_cast<char>((w >> 16) & 0xFFU);
    bytes[i * 4U + 3U] = static_cast<char>((w >> 24) & 0xFFU);
  }
  text->set_data(bytes.data(), static_cast<ELFIO::Elf_Word>(bytes.size()));

  ELFIO::segment* seg = writer.segments.add();
  seg->set_type(ELFIO::PT_LOAD);
  seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
  seg->set_virtual_address(entry_pc);
  seg->set_physical_address(entry_pc);
  seg->set_align(0x1000);
  seg->add_section_index(text->get_index(), text->get_addr_align());

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("prism_gdb_" + name + "_" + std::to_string(::getpid()) + ".elf");
  writer.save(path.string());
  return path.string();
}

class GdbMachineTest : public ::testing::TestWithParam<prism::MachineConfig::ExecMode> {
 protected:
  void SetUp() override {
    if (GetParam() == prism::MachineConfig::ExecMode::JIT && !prism::HostHasJitBackend()) {
      GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
    }
  }
};

TEST_P(GdbMachineTest, EntryPauseInspectStepBreakpointStepOverAndDetach) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program:
  //   +0:  addi x10, x0, 0           (counter = 0)
  //   +4:  addi x11, x0, 3           (limit = 3)
  //   +8:  auipc x12, 0              (x12 = 0x8000_0008)
  //   +12: addi x12, x12, 24         (x12 = 0x8000_0020 = indirect callee)
  //   +16: addi x10, x10, 1          (loop head)
  //   +20: jalr x1, 0(x12)           (indirect call to +32; BP #1 here at +20)
  //   +24: blt  x10, x11, -8         (if x10 < 3 goto +16)
  //   +28: jal  x0, +12              (goto +40 poweroff)
  //   +32: addi x13, x13, 10         (indirect callee; BP #2 here at +32)
  //   +36: jalr x0, 0(x1)            (return to +24)
  //   +40: lui  x5, 0x100            (SifiveTest MMIO 0x100000)
  //   +44: lui  x6, 5                (0x5000)
  //   +48: addi x6, x6, 0x555        (0x5555 = SifiveTest PASS)
  //   +52: sw   x6, 0(x5)            (clean poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Addi(10, 0, 0), Addi(11, 0, 3),  Auipc(12, 0U),     Addi(12, 12, 24), Addi(10, 10, 1),
      Jalr(1, 12, 0), Blt(10, 11, -8), Jal(0, 12),        Addi(13, 13, 10), Jalr(0, 1, 0),
      Lui(5, 0x100U), Lui(6, 5U),      Addi(6, 6, 0x555), Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("bp_loop", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();
  ASSERT_GT(port, 0U);

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // Entry pause at `0x8000_0000`.
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  // Single-step 1 instruction: `pc` moves to `0x8000_0004`.
  ASSERT_TRUE(client.Exchange("s", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 4ULL));

  // Set breakpoints at `+20` (mid-loop) and `+32` (indirect `jalr` target).
  ASSERT_TRUE(client.Exchange("Z0,80000014,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z0,80000020,4", reply));
  EXPECT_EQ(reply, "OK");

  // Continue -> hit `+20` (`x10 == 1`).
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 20ULL));
  ASSERT_TRUE(client.Exchange("pa", reply));
  EXPECT_EQ(reply, EncodeRegLe64(1ULL));

  // Continue directly from active BP at `+20` (step-over!) -> indirect `jalr` hits `+32`.
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 32ULL));

  // Continue directly from active BP at `+32` -> loops back and hits `+20` again (`x10 == 2`).
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 20ULL));
  ASSERT_TRUE(client.Exchange("pa", reply));
  EXPECT_EQ(reply, EncodeRegLe64(2ULL));

  // Detach clears breakpoints and lets guest finish cleanly via `SifiveTest`.
  ASSERT_TRUE(client.Exchange("D", reply));
  EXPECT_EQ(reply, "OK");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(machine->Cpu().gpr[10], 3ULL);
  EXPECT_EQ(machine->Cpu().gpr[13], 30ULL);
}

TEST_P(GdbMachineTest, CtrlCInterruptsWfiAndSpinLoopAndKillExits) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  //   +0:  wfi
  //   +4:  jal x0, -4          (WFI loop)
  //   +8:  addi x10, x10, 1    (tight spin loop)
  //   +12: jal x0, -4
  const std::vector<uint32_t> insns{
      Wfi(),
      Jal(0, -4),
      Addi(10, 10, 1),
      Jal(0, -4),
  };
  const std::string elf_path = WriteTempRv64Elf("ctrlc_wfi", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // 1. Continue into `WFI` loop, wait briefly, interrupt with `Ctrl-C` (`0x03`).
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  // 2. Redirect `pc` to tight spin loop at `+8`, continue, interrupt with `Ctrl-C`.
  ASSERT_TRUE(client.Exchange("P20=" + EncodeRegLe64(kEntry + 8ULL), reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  ASSERT_TRUE(client.Exchange("pa", reply));
  uint64_t spin_count = 0;
  ASSERT_TRUE(DecodeRegLe64(reply, spin_count));
  EXPECT_GT(spin_count, 0ULL);

  // 3. Kill (`k`) terminates `Machine::Run()` cleanly with exit code 0.
  ASSERT_TRUE(client.SendPacket("k"));
  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
}

TEST_P(GdbMachineTest, SmpEntryFreezeSecondaryBreakpointCrossHartStepAndContinue) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid         (0xF1402573: x10 = hart_id)
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  addi x11, x11, 1          (Hart 0 spin loop)
  //   +12: jal  x0, -4               (Hart 0 -> +8)
  //   +16: addi x12, x0, 42          (Hart 1 unique path; BP set here)
  //   +20: addi x12, x12, 1          (x12 = 43)
  //   +24: lui  x5, 0x100            (SifiveTest 0x100000)
  //   +28: lui  x6, 5                (0x5000)
  //   +32: addi x6, x6, 0x555        (0x5555 PASS)
  //   +36: sw   x6, 0(x5)            (poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Addi(11, 11, 1),
      Jal(0, -4),
      Addi(12, 0, 42),
      Addi(12, 12, 1),
      Lui(5, 0x100U),
      Lui(6, 5U),
      Addi(6, 6, 0x555),
      Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("smp_bp_step", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.num_cpus = 2U;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();
  ASSERT_GT(port, 0U);

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // 1. Entry pause freezes BOTH harts at `kEntry` before secondary threads spawn.
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("qfThreadInfo", reply));
  EXPECT_EQ(reply, "m01,02");

  ASSERT_TRUE(client.Exchange("Hg1", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  ASSERT_TRUE(client.Exchange("Hg2", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  // 2. `vCont;s:2;c` steps ONLY Hart 1 (`mhartid` -> `x10 == 1`, `pc == kEntry + 4`)
  //    while Hart 0 remains frozen at `kEntry`.
  ASSERT_TRUE(client.Exchange("vCont;s:2;c", reply));
  EXPECT_EQ(reply, "T05thread:02;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 4ULL));
  ASSERT_TRUE(client.Exchange("pa", reply));
  EXPECT_EQ(reply, EncodeRegLe64(1ULL));

  ASSERT_TRUE(client.Exchange("Hg1", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  // 3. Set software breakpoint at `+16` (Hart 1's path) and continue -> Hart 1 stops.
  ASSERT_TRUE(client.Exchange("Z0,80000010,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:02;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 16ULL));

  // 4. Cross-hart step then continue WITHOUT removing the breakpoint:
  //    Step Hart 0 once (`vCont;s:1;c`), then send `c` -> Hart 1 must still step
  //    over its reported breakpoint at `+16` and power off the machine (`W00`).
  ASSERT_TRUE(client.Exchange("vCont;s:1;c", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("Hg2", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 16ULL));

  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "W00");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(machine->Cpu(1U).gpr[12], 43ULL);
}

TEST_P(GdbMachineTest, SmpCtrlCInterruptsWfiAndSpinningHartsAndAbruptDisconnectCleansUp) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid         (0xF1402573)
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  wfi                       (0x10500073: Hart 0 parks in WFI)
  //   +12: jal  x0, -4               (Hart 0 -> +8)
  //   +16: addi x11, x11, 1          (Hart 1 spins)
  //   +20: jal  x0, -4               (Hart 1 -> +16)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Wfi(),
      Jal(0, -4),
      Addi(11, 11, 1),
      Jal(0, -4),
  };
  const std::string elf_path = WriteTempRv64Elf("smp_wfi_ctrlc", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.num_cpus = 2U;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = false;  // Exercise `--gdb-nowait` late attach on SMP!

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();
  ASSERT_GT(port, 0U);

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  // Wait briefly so Hart 0 enters WFI and Hart 1 spins before late-attaching.
  prism::test::SleepMs(15);

  {
    TestRspClient client1(port);
    ASSERT_TRUE(client1.Connected());

    std::string reply;
    ASSERT_TRUE(client1.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.Exchange("?", reply));
    EXPECT_EQ(reply, "T02thread:01;");

    // Resume, let both harts run, then send async Ctrl-C (`0x03`).
    ASSERT_TRUE(client1.SendRaw(EncodePacket("c")));
    prism::test::SleepMs(15);
    ASSERT_TRUE(client1.SendRaw(std::string("\x03", 1)));
    ASSERT_TRUE(client1.RecvPacket(reply));
    EXPECT_EQ(reply, "T02thread:01;");

    // Insert a breakpoint on Hart 1's loop, resume, then drop the TCP socket
    // abruptly while harts are running to verify safepoint disconnect cleanup.
    ASSERT_TRUE(client1.Exchange("Z0,80000010,4", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.SendRaw(EncodePacket("c")));
    // Let client1's destructor close the socket abruptly mid-run.
  }

  // Allow the emulator's async poll loop to observe EOF and clear stale breakpoints.
  prism::test::SleepMs(20);

  // Reconnect a second client, verify `client1`'s stale breakpoint on Hart 1
  // was cleared (continuing does not hit `0x80000010`), and terminate via `k`.
  {
    TestRspClient client2(port);
    ASSERT_TRUE(client2.Connected());
    std::string reply;
    ASSERT_TRUE(client2.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client2.Exchange("?", reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("c")));
    prism::test::SleepMs(15);
    ASSERT_TRUE(client2.SendRaw(std::string("\x03", 1)));
    ASSERT_TRUE(client2.RecvPacket(reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("k")));
  }

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
}

TEST_P(GdbMachineTest, WatchpointsWriteReadAccessAmoCboZeroAndColocatedBreakpoint) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kDataAddr = 0x8000'1000ULL;

  // Program at `kEntry` (`0x8000'0000`):
  //   +0:  lui  x10, 0x80001         (sign-extended in RV64; clear upper 32 bits next)
  //   +4:  slli x10, x10, 32
  //   +8:  srli x10, x10, 32         (x10 = 0x8000'1000)
  //   +12: addi x11, x0, 0x11        (initial value = 0x11)
  //   +16: sd   x11, 0(x10)          (warmup store -> populates SoftTLB write_tag)
  //   +20: ld   x12, 0(x10)          (warmup load  -> populates SoftTLB read_tag)
  //   +24: addi x11, x0, 0x22        (Z0 breakpoint set here to arm watchpoints after warmup)
  //   +28: sd   x11, 0(x10)          (co-located Z0 BP + Z2 write watchpoint on 0x8000'1000)
  //   +32: ld   x13, 0(x10)          (Z3 read watchpoint on 0x8000'1000)
  //   +36: amoadd.d x14, x11, (x10)  (Z4 access watchpoint on 0x8000'1004..+4)
  //   +40: cbo.zero (x10)            (Z2 write watchpoint on 0x8000'1020)
  //   +44: lui  x5, 0x100            (SifiveTest 0x100000)
  //   +48: lui  x6, 5
  //   +52: addi x6, x6, 0x555
  //   +56: sw   x6, 0(x5)            (poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Lui(10, 0x80001U), Slli(10, 10, 32U),   Srli(10, 10, 32U), Addi(11, 0, 0x11),
      Sd(11, 10, 0),     Ld(12, 10, 0),       Addi(11, 0, 0x22), Sd(11, 10, 0),
      Ld(13, 10, 0),     AmoaddD(14, 10, 11), CboZero(10),       Lui(5, 0x100U),
      Lui(6, 5U),        Addi(6, 6, 0x555),   Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("gdb_watchpoints_all", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // 1. Run past SoftTLB warmup and pause at `+24` (`0x8000'0018`).
  ASSERT_TRUE(client.Exchange("Z0,80000018,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("z0,80000018,4", reply));
  EXPECT_EQ(reply, "OK");

  // 2. Co-located `Z0` + `Z2` on `+28` (`sd x11, 0(x10)`):
  //    First `c` stops on `Z0` at `+28`; second `c` (WITHOUT removing either `Z0`
  //    or `Z2`) must report `T05watch:80001000;thread:01;` with memory still `0x11`,
  //    and third `c` (still with `Z2` armed!) must step over the watchpoint cleanly
  //    and commit `0x22`!
  ASSERT_TRUE(client.Exchange("Z0,8000001c,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z2,80001000,8", reply));
  EXPECT_EQ(reply, "OK");

  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 28ULL));

  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05watch:80001000;thread:01;");
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "T05watch:80001000;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 28ULL));
  // Pre-access guarantee: memory at `0x8000'1000` still holds `0x11`!
  ASSERT_TRUE(client.Exchange("m80001000,8", reply));
  EXPECT_EQ(reply, EncodeRegLe64(0x11ULL));

  // Remove `Z0`, keep `Z2` armed, add `Z3` on `0x8000'1000` -> `c` commits `sd`
  // (`0x22`) and stops on `+32` (`ld`) with `rwatch:80001000`.
  ASSERT_TRUE(client.Exchange("z0,8000001c,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z3,80001000,8", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05rwatch:80001000;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 32ULL));
  ASSERT_TRUE(client.Exchange("m80001000,8", reply));
  EXPECT_EQ(reply, EncodeRegLe64(0x22ULL));

  // 3. Remove `Z2`/`Z3`, add `Z4` access watchpoint on upper half `0x8000'1004` (len 4)
  //    and `Z2` write watchpoint on `0x8000'1020` (len 4, inside `cbo.zero` 64B block).
  ASSERT_TRUE(client.Exchange("z2,80001000,8", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("z3,80001000,8", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z4,80001004,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z2,80001020,4", reply));
  EXPECT_EQ(reply, "OK");

  // `amoadd.d` at `+36` overlaps `0x8000'1004` -> `T05awatch:80001004;thread:01;`.
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05awatch:80001004;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 36ULL));

  // Remove `Z4` (which also sits inside `cbo.zero`'s 64-byte block), then
  // continue: steps over `amoadd.d` (`0x22 + 0x22 == 0x44`) and hits `cbo.zero`
  // at `+40` via `Z2` on `0x8000'1020`.
  ASSERT_TRUE(client.Exchange("z4,80001004,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05watch:80001020;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 40ULL));
  ASSERT_TRUE(client.Exchange("m80001000,8", reply));
  EXPECT_EQ(reply, EncodeRegLe64(0x44ULL));

  // Final `c` steps over `cbo.zero` (zeroing `0x8000'1000`) and powers off (`W00`).
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "W00");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  uint64_t final_word = 0xDEADULL;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr, 8, final_word));
  EXPECT_EQ(final_word, 0ULL);
  EXPECT_EQ(machine->Cpu().gpr[13], 0x22ULL);
  EXPECT_EQ(machine->Cpu().gpr[14], 0x22ULL);
}

TEST_P(GdbMachineTest, SmpSecondaryHartWatchpointLrScReservationAndAbruptDisconnect) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kSharedWord = 0x8000'1000ULL;

  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  wfi                       (Hart 0 parks in WFI)
  //   +12: jal  x0, -4               (Hart 0 -> +8)
  //   +16: lui  x11, 0x80001
  //   +20: slli x11, x11, 32
  //   +24: srli x11, x11, 32         (x11 = 0x8000'1000)
  //   +28: addi x12, x0, 0x77
  //   +32: lr.d x13, (x11)           (Hart 1 reserves `kSharedWord`)
  //   +36: sc.d x14, x12, (x11)      (watched by `Z2`; reservation MUST survive GDB stop!)
  //   +40: addi x15, x15, 1          (post-SC spin loop on Hart 1; writes `kSharedWord+8`)
  //   +44: sd   x15, 8(x11)          (watched during abrupt-disconnect phase)
  //   +48: jal  x0, -8               (Hart 1 -> +40)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Wfi(),
      Jal(0, -4),
      Lui(11, 0x80001U),
      Slli(11, 11, 32U),
      Srli(11, 11, 32U),
      Addi(12, 0, 0x77),
      LrD(13, 11),
      ScD(14, 11, 12),
      Addi(15, 15, 1),
      Sd(15, 11, 8),
      Jal(0, -8),
  };
  const std::string elf_path = WriteTempRv64Elf("smp_gdb_watchpoint", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.num_cpus = 2U;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  {
    TestRspClient client1(port);
    ASSERT_TRUE(client1.Connected());

    std::string reply;
    ASSERT_TRUE(client1.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");

    // 1. Arm `Z2` write watchpoint on `kSharedWord` -> Hart 1 stops at `sc.d` (`+36`).
    ASSERT_TRUE(client1.Exchange("Z2,80001000,8", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.Exchange("c", reply));
    EXPECT_EQ(reply, "T05watch:80001000;thread:02;");
    ASSERT_TRUE(client1.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + 36ULL));
    ASSERT_TRUE(client1.Exchange("m80001000,8", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));

    // Simulate GNU GDB `have_nonsteppable_watchpoint`: remove `z2`, `vCont;s:2;c`,
    // verify `sc.d` SUCCEEDED (`x14 == 0` AND `*[kSharedWord] == 0x77`!).
    ASSERT_TRUE(client1.Exchange("z2,80001000,8", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.Exchange("vCont;s:2;c", reply));
    EXPECT_EQ(reply, "T05thread:02;");
    ASSERT_TRUE(client1.Exchange("pe", reply));  // x14 = sc.d result (0 == success)
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));
    ASSERT_TRUE(client1.Exchange("m80001000,8", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x77ULL));

    // 2. Arm `Z2` on `kSharedWord + 8`, resume, and abruptly drop `client1`!
    ASSERT_TRUE(client1.Exchange("Z2,80001008,8", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.SendRaw(EncodePacket("c")));
  }

  // Allow the emulator to detect EOF and clear `client1`'s watchpoints before reconnect.
  prism::test::SleepMs(20);

  // 3. Reconnect `client2`: verify stale watchpoint from `client1` was cleared
  //    (continuing for 15ms and sending Ctrl-C returns `T02thread:01;` without
  //    stopping on `80001008`), then terminate cleanly via `k`.
  {
    TestRspClient client2(port);
    ASSERT_TRUE(client2.Connected());
    std::string reply;
    ASSERT_TRUE(client2.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client2.Exchange("?", reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("c")));
    prism::test::SleepMs(15);
    ASSERT_TRUE(client2.SendRaw(std::string("\x03", 1)));
    ASSERT_TRUE(client2.RecvPacket(reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("k")));
  }

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  uint64_t written_val = 0;
  ASSERT_TRUE(machine->Bus().ReadPhys(kSharedWord, 8, written_val));
  EXPECT_EQ(written_val, 0x77ULL);
}

INSTANTIATE_TEST_SUITE_P(BothBackends, GdbMachineTest,
                         ::testing::Values(prism::MachineConfig::ExecMode::JIT,
                                           prism::MachineConfig::ExecMode::IR_INTERP));

TEST(GdbMachineReviewFixesTest, WarmedJumpCacheEvictedOnIndirectTargetBreakpoint) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Loop that repeatedly invokes indirect callee at `+24` (`0x8000_0018`) to warm `JumpCache`:
  //   +0:  auipc x12, 0
  //   +4:  addi  x12, x12, 24        (x12 = 0x8000_0018)
  //   +8:  addi  x10, x10, 1         (loop head)
  //   +12: jalr  x1, 0(x12)          (indirect call -> warms JumpCache[+24])
  //   +16: jal   x0, -8              (loop forever -> +8)
  //   +20: addi  x0, x0, 0           (pad)
  //   +24: addi  x13, x13, 1         (indirect callee: BP will be inserted HERE after warmup!)
  //   +28: jalr  x0, 0(x1)           (return -> +16)
  const std::vector<uint32_t> insns{
      Auipc(12, 0U), Addi(12, 12, 24), Addi(10, 10, 1), Jalr(1, 12, 0), Jal(0, -8),
      Nop(),         Addi(13, 13, 1),  Jalr(0, 1, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("warm_jumpcache_bp", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine = prism::Machine::Create(cfg).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);  // Warm JumpCache on `+24` over thousands of iterations.
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  // Insert `Z0` at indirect target `+24` (`0x8000_0018`) and continue under JIT.
  ASSERT_TRUE(client.Exchange("Z0,80000018,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 24ULL));

  ASSERT_TRUE(client.SendPacket("k"));
  runner.join();
  std::filesystem::remove(elf_path);
  ASSERT_TRUE(run_res.IsOk());
}

TEST(GdbMachineReviewFixesTest, NowaitLateAttachWakesWfiWithoutUnsolicitedStop) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  const std::vector<uint32_t> insns{
      Wfi(),       // wfi
      Jal(0, -4),  // j -4
  };
  const std::string elf_path = WriteTempRv64Elf("nowait_wfi", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = prism::HostHasJitBackend() ? prism::MachineConfig::ExecMode::JIT
                                                      : prism::MachineConfig::ExecMode::IR_INTERP;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = false;  // `--gdb-nowait`: enter WFI immediately before client attaches.

  auto machine = prism::Machine::Create(cfg).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  prism::test::SleepMs(20);  // Let guest settle inside `HandleWfiIdle()`.

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  // Freshly attached client must NOT receive an unsolicited stop packet before `?`.
  std::string unsolicited;
  EXPECT_FALSE(client.RecvPacket(unsolicited, /*timeout_ms=*/60));

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "S02");

  ASSERT_TRUE(client.SendPacket("k"));
  runner.join();
  std::filesystem::remove(elf_path);
  ASSERT_TRUE(run_res.IsOk());
}

TEST(GdbMachineReviewFixesTest, GdbWriteFrmInvalidFlushesVaddrCacheAndTrapsDynamicFp) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program in M-mode:
  //   +0:  auipc x5, 0
  //   +4:  addi  x5, x5, 40           (x5 = +40 = trap handler)
  //   +8:  csrrw x0, mtvec, x5        (0x305)
  //   +12: lui   x6, 6                (0x6000 = mstatus.FS Dirty)
  //   +16: csrrs x0, mstatus, x6      (0x300)
  //   +20: fadd.d f0, f0, f0, dyn     (loop head: dynamic `rm = 7` -> 0x02007053)
  //   +24: addi  x10, x10, 1
  //   +28: jal   x0, -8               (loop back to +20)
  //   +32: addi  x0, x0, 0
  //   +36: addi  x0, x0, 0
  //   +40: addi  x11, x0, 99          (trap handler: reached iff `fadd.d` trapped!)
  //   +44: lui   x5, 0x100            (SifiveTest 0x100000)
  //   +48: lui   x6, 5
  //   +52: addi  x6, x6, 0x555
  //   +56: sw    x6, 0(x5)            (clean poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Auipc(5, 0U),
      Addi(5, 5, 40),
      Csrrw(0, prism::csr::kMtvec, 5),
      Lui(6, 6U),
      Csrrs(0, prism::csr::kMstatus, 6),
      FaddD(0, 0, 0, 7U),  // fadd.d f0, f0, f0, dyn (rm=7)
      Addi(10, 10, 1),
      Jal(0, -8),
      Nop(),
      Nop(),
      Addi(11, 0, 99),
      Lui(5, 0x100U),
      Lui(6, 5U),
      Addi(6, 6, 0x555),
      Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("gdb_frm_flush", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;
  cfg.runtime.max_insns = 50'000'000ULL;  // Bounds test runtime if stale TB fails to trap.

  auto machine = prism::Machine::Create(cfg).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));

  // Run the `fadd.d` loop under valid `frm = 0` so the TB at `+20` is compiled
  // and cached in `TbCache::vaddr_slots_` with `frm_invalid == 0`.
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  // Write reserved `frm = 5` via GDB `P` (`frm` CSR `0x002` -> regnum `65 + 2 = 67 = 0x43`).
  // Without `FlushVaddrJit()`, the stale `frm_invalid == 0` TB would keep spinning forever!
  ASSERT_TRUE(client.Exchange("P43=" + EncodeRegLe64(5ULL), reply));
  EXPECT_EQ(reply, "OK");

  // Detach -> `fadd.d` MUST immediately trap `ILLEGAL_INSTRUCTION` to `+40`,
  // setting `x11 = 99` and powering off cleanly via `SifiveTest`.
  ASSERT_TRUE(client.Exchange("D", reply));
  EXPECT_EQ(reply, "OK");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk());
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(machine->Cpu().gpr[11], 99ULL);
}

TEST(GdbMachineReviewFixesTest, WatchpointFiresAcrossSubPagePmpExecuteBoundaryInJit) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kTrapHandler = 0x8000'0400ULL;
  constexpr uint64_t kSFullCode = 0x8000'1000ULL;
  constexpr uint64_t kSSubCode = 0x8000'2000ULL;
  constexpr uint64_t kDataAddr = 0x8000'4000ULL;

  auto emit_li32 = [](std::vector<uint32_t>& code, prism::RegIdx rd, uint32_t val) {
    const int32_t lo = static_cast<int32_t>(val << 20) >> 20;
    const uint32_t hi = (val - static_cast<uint32_t>(lo)) >> 12;
    code.push_back(Lui(rd, hi));
    if (lo != 0) {
      code.push_back(Addi(rd, rd, lo));
    }
    if ((val & 0x8000'0000U) != 0U) {
      code.push_back(Slli(rd, rd, 32U));
      code.push_back(Srli(rd, rd, 32U));
    }
  };

  std::vector<uint32_t> insns(0x2100U / 4U, 0U);
  auto write_prog = [&](uint64_t addr, const std::vector<uint32_t>& prog) {
    const size_t base_idx = static_cast<size_t>((addr - kEntry) / 4ULL);
    ASSERT_LE(base_idx + prog.size(), insns.size());
    std::copy(prog.begin(), prog.end(), insns.begin() + static_cast<std::ptrdiff_t>(base_idx));
  };

  // M-mode startup (`0x8000'0000`): park secondary harts in `WFI`, configure
  // sub-page 32-byte NAPOT execute Entry 0 (`[0x8000'2000..0x8000'201F]`), full
  // 4 KiB R|W data Entry 1 (`0x8000'4000`), and full 4 KiB R|X Entry 2
  // (`0x8000'1000`), then `mret` to S-mode at `kSFullCode`.
  {
    std::vector<uint32_t> boot;
    boot.push_back(Csrrs(10, prism::csr::kMhartid, 0));  // csrr x10, mhartid
    const size_t bne_idx = boot.size();
    boot.push_back(0U);
    emit_li32(boot, 5, static_cast<uint32_t>(kTrapHandler));
    boot.push_back(Csrrw(0, prism::csr::kMtvec, 5));
    emit_li32(boot, 5, static_cast<uint32_t>((kSSubCode >> 2) | 0x3ULL));
    boot.push_back(Csrrw(0, prism::csr::kPmpaddr0, 5));
    emit_li32(boot, 5, static_cast<uint32_t>((kDataAddr >> 2) | 0x1FFULL));
    boot.push_back(Csrrw(0, static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U), 5));
    emit_li32(boot, 5, static_cast<uint32_t>((kSFullCode >> 2) | 0x1FFULL));
    boot.push_back(Csrrw(0, static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U), 5));
    const uint32_t cfg0 =
        static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX) |
        (static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW)
         << 8) |
        (static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX)
         << 16);
    emit_li32(boot, 5, cfg0);
    boot.push_back(Csrrw(0, prism::csr::kPmpcfg0, 5));
    emit_li32(boot, 10, static_cast<uint32_t>(kDataAddr));
    boot.push_back(Addi(11, 0, 0x55));
    emit_li32(boot, 13, static_cast<uint32_t>(kSSubCode + 8ULL));
    boot.push_back(Lui(5, 1U));
    boot.push_back(Srli(5, 5, 1U));  // 0x800 (`MPP = S`)
    boot.push_back(Csrrw(0, prism::csr::kMstatus, 5));
    emit_li32(boot, 5, static_cast<uint32_t>(kSFullCode));
    boot.push_back(Csrrw(0, prism::csr::kMepc, 5));
    boot.push_back(Mret());
    const size_t park_idx = boot.size();
    boot[bne_idx] = Bne(10, 0, static_cast<int32_t>((park_idx - bne_idx) * 4U));
    boot.push_back(Wfi());
    boot.push_back(Jal(0, -4));
    write_prog(kEntry, boot);
  }

  // M-mode trap handler (`0x8000'0400`): record `mcause` in `x15` and power off.
  write_prog(kTrapHandler, {
                               Csrrs(15, prism::csr::kMcause, 0),
                               Lui(5, 0x100U),
                               Lui(6, 5U),
                               Addi(6, 6, 0x555),
                               Sw(6, 5, 0),
                               Jal(0, 0),
                           });

  // S-mode full-page code (`0x8000'1000`): exercises `DIRECT_UNCHAINED` and
  // `INDIRECT_MISS` `ResolveTb` transitions into the sub-page PMP region.
  write_prog(kSFullCode, {
                             Jal(0, 0x1000),     // -> `0x8000'2000`
                             Addi(12, 0, 0x66),  // x12 = 0x66
                             Jalr(0, 13, 0),     // jalr x0, 0(x13) -> `0x8000'2008`
                         });

  // S-mode sub-page PMP NAPOT code (`0x8000'2000..0x8000'201F`): forces
  // `!pmp_exec_uniform` IR fallback in `ResolveTb` across all 3 call sites.
  write_prog(kSSubCode, {
                            Sd(11, 10, 0),    // +0:  sd x11, 0(x10) (via DIRECT_UNCHAINED)
                            Jal(0, -0x1000),  // +4:  jal -> `0x8000'1004`
                            Sd(12, 10, 0),    // +8:  sd x12, 0(x10) (via INDIRECT_MISS)
                            Sd(11, 10, 0),    // +12: sd x11, 0(x10) (via top-of-loop ResolveTb)
                            Ecall(),          // +16: ecall -> M-mode poweroff
                        });

  for (const uint32_t num_harts : {1U, 2U}) {
    SCOPED_TRACE("num_harts=" + std::to_string(num_harts));
    const std::string elf_path =
        WriteTempRv64Elf("pmp_subpage_watch_" + std::to_string(num_harts), kEntry, insns);

    prism::MachineConfig cfg;
    cfg.boot.kernel_path = elf_path;
    cfg.platform.ram_mb = 8;
    cfg.platform.num_cpus = num_harts;
    cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
    cfg.runtime.enable_stdin = false;
    cfg.debug.gdb_listen = "127.0.0.1:0";
    cfg.debug.gdb_wait = true;

    auto machine_res = prism::Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();
    const uint16_t port = machine->GdbBoundPort();
    ASSERT_GT(port, 0U);

    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner runner_guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");

    ASSERT_TRUE(client.Exchange("Z2,80004000,8", reply));
    EXPECT_EQ(reply, "OK");

    auto expect_watch_at = [&](uint64_t expected_pc, uint64_t expected_mem) {
      ASSERT_TRUE(client.SendPacket("c"));
      ASSERT_TRUE(client.RecvPacket(reply, /*timeout_ms=*/2000))
          << "Timed out waiting for watchpoint stop at pc=0x" << std::hex << expected_pc;
      ASSERT_EQ(reply, "T05watch:80004000;thread:01;");
      ASSERT_TRUE(client.Exchange("p20", reply));
      EXPECT_EQ(reply, EncodeRegLe64(expected_pc));
      ASSERT_TRUE(client.Exchange("m80004000,8", reply));
      EXPECT_EQ(reply, EncodeRegLe64(expected_mem));
    };

    ASSERT_NO_FATAL_FAILURE(expect_watch_at(kSSubCode, 0ULL));
    ASSERT_NO_FATAL_FAILURE(expect_watch_at(kSSubCode + 8ULL, 0x55ULL));
    ASSERT_NO_FATAL_FAILURE(expect_watch_at(kSSubCode + 12ULL, 0x66ULL));

    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    runner_guard.Join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine->Cpu(0U).gpr[15],
              static_cast<uint64_t>(prism::ExceptionCode::ENVIRONMENT_CALL_FROM_S));
    uint64_t final_word = 0;
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr, 8, final_word));
    EXPECT_EQ(final_word, 0x55ULL);
  }
}

TEST(GdbMachineReviewFixesTest, MultiHartContinueStepsOverWatchpointOnNonCurrentSiblingHart) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kDataAddr = 0x8000'1000ULL;
  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  addi x11, x11, 1          (Hart 0 spin loop)
  //   +12: jal  x0, -4
  //   +16: lui  x12, 0x80001
  //   +20: slli x12, x12, 32
  //   +24: srli x12, x12, 32         (x12 = 0x8000'1000)
  //   +28: addi x13, x0, 0x42        (x13 = 0x42)
  //   +32: sd   x13, 0(x12)          (Hart 1 watched store executed once)
  //   +36: addi x14, x0, 99          (post-store sentinel)
  //   +40: lui  x5, 0x100            (SifiveTest 0x100000)
  //   +44: lui  x6, 5
  //   +48: addi x6, x6, 0x555
  //   +52: sw   x6, 0(x5)            (poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Addi(11, 11, 1),
      Jal(0, -4),
      Lui(12, 0x80001U),
      Slli(12, 12, 32U),
      Srli(12, 12, 32U),
      Addi(13, 0, 0x42),
      Sd(13, 12, 0),
      Addi(14, 0, 99),
      Lui(5, 0x100U),
      Lui(6, 5U),
      Addi(6, 6, 0x555),
      Sw(6, 5, 0),
  };

  std::vector<prism::MachineConfig::ExecMode> modes{prism::MachineConfig::ExecMode::IR_INTERP};
  if (prism::HostHasJitBackend()) {
    modes.push_back(prism::MachineConfig::ExecMode::JIT);
  }

  for (const auto mode : modes) {
    const std::string elf_path = WriteTempRv64Elf("smp_sibling_watch_stepover", kEntry, insns);

    prism::MachineConfig cfg;
    cfg.boot.kernel_path = elf_path;
    cfg.platform.ram_mb = 8;
    cfg.platform.num_cpus = 2U;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_stdin = false;
    cfg.debug.gdb_listen = "127.0.0.1:0";
    cfg.debug.gdb_wait = true;

    auto machine_res = prism::Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();
    const uint16_t port = machine->GdbBoundPort();

    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner runner_guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");

    // Arm `Z2` write watchpoint on `0x8000'1000`.
    ASSERT_TRUE(client.Exchange("Z2,80001000,8", reply));
    EXPECT_EQ(reply, "OK");

    // Step Hart 1 (`vCont;s:2`) through `+0, +4, +16, +20, +24, +28` (6 instructions)
    // until it reaches `+32` (`sd x13, 0(x12)`), then one more `vCont;s:2` hits `watch:`.
    for (int step = 0; step < 6; ++step) {
      ASSERT_TRUE(client.Exchange("vCont;s:2", reply));
      EXPECT_EQ(reply, "T05thread:02;");
    }
    ASSERT_TRUE(client.Exchange("vCont;s:2", reply));
    EXPECT_EQ(reply, "T05watch:80001000;thread:02;");

    // Verify Hart 1 stopped pre-access at `+32`.
    ASSERT_TRUE(client.Exchange("Hg2", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + 32ULL));
    ASSERT_TRUE(client.Exchange("m80001000,8", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));

    // Switch focus by stepping Hart 0 (`vCont;s:1`), changing `cur_hart` to `0`
    // while Hart 1 remains parked on its reported pre-access watchpoint at `+32`.
    ASSERT_TRUE(client.Exchange("vCont;s:1", reply));
    EXPECT_EQ(reply, "T05thread:01;");

    // Issue `c` WITHOUT removing `Z2`: Hart 1 MUST step over its reported
    // watchpoint, commit `0x42`, and power off cleanly (`W00`) rather than
    // re-triggering `T05watch:80001000;thread:02;`.
    ASSERT_TRUE(client.Exchange("c", reply));
    ASSERT_EQ(reply, "W00");

    runner_guard.Join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    uint64_t stored_val = 0;
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr, 8, stored_val));
    EXPECT_EQ(stored_val, 0x42ULL);
    EXPECT_EQ(machine->Cpu(1U).gpr[14], 99ULL);
  }
}

TEST(GdbTargetXmlTest, DefaultCsrListFiltersByIsaExtensionsAndSupervisorMode) {
  auto contains_name = [](std::span<const prism::GdbCsrEntry> list, std::string_view name) -> bool {
    return std::any_of(list.begin(), list.end(), [&](const prism::GdbCsrEntry& entry) {
      return entry.name != nullptr && std::string_view(entry.name) == name;
    });
  };

  // 1. Full RV64GC + Zicntr + Sstc configuration publishes all 62 built-in CSRs.
  const auto full_isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const std::vector<prism::GdbCsrEntry> full_csrs = prism::BuildDefaultGdbCsrList(full_isa);
  EXPECT_EQ(full_csrs.size(), 62U);
  EXPECT_TRUE(contains_name(full_csrs, "fflags"));
  EXPECT_TRUE(contains_name(full_csrs, "satp"));
  EXPECT_TRUE(contains_name(full_csrs, "stimecmp"));
  EXPECT_TRUE(contains_name(full_csrs, "cycle"));
  EXPECT_TRUE(contains_name(full_csrs, "mstatus"));
  EXPECT_TRUE(contains_name(full_csrs, "pmpaddr15"));

  // 2. RV64IMAC (S-mode enabled, without F/Zicntr/Sstc) omits the 7 gated CSRs (55 total).
  const auto imac_isa = prism::IsaConfig::Parse("rv64imac").Value();
  const std::vector<prism::GdbCsrEntry> imac_csrs = prism::BuildDefaultGdbCsrList(imac_isa);
  EXPECT_EQ(imac_csrs.size(), 55U);
  EXPECT_TRUE(contains_name(imac_csrs, "satp"));
  EXPECT_TRUE(contains_name(imac_csrs, "mstatus"));
  EXPECT_FALSE(contains_name(imac_csrs, "fflags"));
  EXPECT_FALSE(contains_name(imac_csrs, "cycle"));
  EXPECT_FALSE(contains_name(imac_csrs, "stimecmp"));

  // 3. M/U-only RV64I with S-mode disabled omits all 12 S-mode CSRs plus FP/Zicntr (44 total).
  auto m_only_isa = prism::IsaConfig::Parse("rv64i").Value();
  m_only_isa.SetSupervisor(false);
  const std::vector<prism::GdbCsrEntry> m_only_csrs = prism::BuildDefaultGdbCsrList(m_only_isa);
  EXPECT_EQ(m_only_csrs.size(), 44U);
  EXPECT_TRUE(contains_name(m_only_csrs, "mstatus"));
  EXPECT_FALSE(contains_name(m_only_csrs, "satp"));
  EXPECT_FALSE(contains_name(m_only_csrs, "sstatus"));
  EXPECT_FALSE(contains_name(m_only_csrs, "stimecmp"));
  EXPECT_FALSE(contains_name(m_only_csrs, "fflags"));
  EXPECT_FALSE(contains_name(m_only_csrs, "cycle"));
}

TEST(GdbTargetXmlTest, BuildGdbTargetXmlMapCoversFpuVariantsAndCsrRegnums) {
  // 1. F+D configuration emits all 5 annexes, 64-bit `riscv_double` FPRs, and
  //    canonical `65 + csr_addr` CSR regnums (`satp`: 449, `mstatus`: 833).
  const auto fd_isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const std::vector<prism::GdbCsrEntry> fd_csrs = prism::BuildDefaultGdbCsrList(fd_isa);
  const auto fd_docs = prism::BuildGdbTargetXmlMap(fd_isa, fd_csrs);

  ASSERT_EQ(fd_docs.size(), 5U);
  ASSERT_TRUE(fd_docs.contains("target.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-cpu.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-fpu.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-virtual.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-csr.xml"));

  EXPECT_NE(fd_docs.at("target.xml").find("<xi:include href=\"riscv-64bit-fpu.xml\"/>"),
            std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-fpu.xml").find("<union id=\"riscv_double\">"),
            std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-fpu.xml")
                .find("<reg name=\"ft0\" bitsize=\"64\" type=\"riscv_double\" regnum=\"33\"/>"),
            std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-virtual.xml")
                .find("<reg name=\"priv\" bitsize=\"64\" regnum=\"65\"/>"),
            std::string::npos);
  EXPECT_NE(
      fd_docs.at("riscv-64bit-csr.xml").find("<reg name=\"satp\" bitsize=\"64\" regnum=\"449\"/>"),
      std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-csr.xml")
                .find("<reg name=\"mstatus\" bitsize=\"64\" regnum=\"833\"/>"),
            std::string::npos);

  // 2. F-only configuration emits 32-bit `ieee_single` FPRs without `riscv_double`.
  const auto f_only_isa = prism::IsaConfig::Parse("rv64imafc_zicsr").Value();
  const auto f_only_docs =
      prism::BuildGdbTargetXmlMap(f_only_isa, prism::BuildDefaultGdbCsrList(f_only_isa));

  ASSERT_EQ(f_only_docs.size(), 5U);
  ASSERT_TRUE(f_only_docs.contains("riscv-64bit-fpu.xml"));
  EXPECT_NE(f_only_docs.at("riscv-64bit-fpu.xml")
                .find("<reg name=\"ft0\" bitsize=\"32\" type=\"ieee_single\" regnum=\"33\"/>"),
            std::string::npos);
  EXPECT_EQ(f_only_docs.at("riscv-64bit-fpu.xml").find("riscv_double"), std::string::npos);

  // 3. No-F configuration omits `riscv-64bit-fpu.xml` and its `<xi:include>`.
  const auto no_f_isa = prism::IsaConfig::Parse("rv64imac").Value();
  const auto no_f_docs =
      prism::BuildGdbTargetXmlMap(no_f_isa, prism::BuildDefaultGdbCsrList(no_f_isa));

  ASSERT_EQ(no_f_docs.size(), 4U);
  EXPECT_FALSE(no_f_docs.contains("riscv-64bit-fpu.xml"));
  EXPECT_EQ(no_f_docs.at("target.xml").find("<xi:include href=\"riscv-64bit-fpu.xml\"/>"),
            std::string::npos);
}

TEST(GdbTargetXmlTest, MachineGdbAdapterInitCsrListAvoidsLiveDebugReadCallbacks) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  prism::AddressSpace bus(0x8000'0000ULL, 4096U);

  uint64_t mtime_calls = 0ULL;
  std::vector<std::unique_ptr<prism::CpuContext>> cpus;
  auto ctx = std::make_unique<prism::CpuContext>(0U);
  ctx->arch = std::make_unique<prism::RiscvCpu>(isa, bus, ctx->tlb, nullptr, /*smp_mode=*/false,
                                                [&]() -> uint64_t {
                                                  ++mtime_calls;
                                                  return 0x1234'5678ULL;
                                                });
  cpus.push_back(std::move(ctx));

  // Constructing `MachineGdbAdapter` and building Target XML enumerates static
  // CSR metadata and must not trigger any live `mtime` / `DebugRead` callbacks.
  prism::MachineGdbAdapter adapter(cpus, nullptr);
  const auto xml_docs = adapter.BuildTargetXmlMap();
  EXPECT_EQ(mtime_calls, 0ULL);

  const auto csr_xml_it = xml_docs.find("riscv-64bit-csr.xml");
  ASSERT_NE(csr_xml_it, xml_docs.end());
  EXPECT_NE(csr_xml_it->second.find("name=\"time\""), std::string::npos);
  EXPECT_NE(csr_xml_it->second.find("name=\"stimecmp\""), std::string::npos);
  EXPECT_NE(csr_xml_it->second.find("name=\"satp\""), std::string::npos);
  EXPECT_NE(csr_xml_it->second.find("name=\"mstatus\""), std::string::npos);

  // Sanity check: an explicit debugger read of `time` DOES invoke `mtime_source`.
  std::vector<uint8_t> time_bytes;
  ASSERT_TRUE(adapter.ReadReg(0U, prism::kGdbRegCsrBase + prism::csr::kTime, time_bytes));
  EXPECT_EQ(mtime_calls, 1ULL);
}

}  // namespace
