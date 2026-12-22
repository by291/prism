// =============================================================================
// tests/unit/test_gdb_x86.cpp — x86_64 Q35 Machine GDB Debug & Target XML Tests
// =============================================================================

#include "unit/gdb_test_helpers.hpp"

#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <elfio/elfio.hpp>

#include "common/wait_helpers.hpp"
#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "core/mmu/address_space.hpp"
#include "jit/backend/jit_target.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/arch/x86_64/x86_gdb.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"
#include "machine/machine.hpp"

namespace {

using namespace prism::test_asm;
using namespace prism::test_gdb;

std::string WriteTempX86Elf(const std::string& name, uint64_t entry_pc,
                            const std::vector<uint8_t>& code) {
  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_X86_64);
  writer.set_entry(entry_pc);

  ELFIO::section* text = writer.sections.add(".text");
  text->set_type(ELFIO::SHT_PROGBITS);
  text->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
  text->set_addr_align(16);
  text->set_address(entry_pc);
  text->set_data(reinterpret_cast<const char*>(code.data()),
                 static_cast<ELFIO::Elf_Word>(code.size()));

  ELFIO::segment* seg = writer.segments.add();
  seg->set_type(ELFIO::PT_LOAD);
  seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
  seg->set_virtual_address(entry_pc);
  seg->set_physical_address(entry_pc);
  seg->set_align(0x1000);
  seg->add_section_index(text->get_index(), text->get_addr_align());

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("prism_gdb_x86_" + name + "_" + std::to_string(::getpid()) + ".elf");
  writer.save(path.string());
  return path.string();
}

std::vector<prism::MachineConfig::ExecMode> ActiveX86GdbExecModes() {
  std::vector<prism::MachineConfig::ExecMode> modes{prism::MachineConfig::ExecMode::IR_INTERP};
  if (prism::HostHasJitBackend()) {
    modes.push_back(prism::MachineConfig::ExecMode::JIT);
  }
  return modes;
}

prism::MachineConfig MakeX86GdbConfig(const std::string& elf_path,
                                      prism::MachineConfig::ExecMode mode, uint32_t num_cpus = 1U) {
  prism::MachineConfig cfg{};
  cfg.platform.arch = prism::GuestArch::X86_64;
  cfg.platform.board_kind = prism::BoardKind::Q35;
  cfg.platform.exec_mode = mode;
  cfg.platform.ram_mb = 16U;
  cfg.platform.num_cpus = num_cpus;
  cfg.boot.kernel_path = elf_path;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;
  return cfg;
}

void EmitQ35Poweroff(prism::test_asm::X86Asm& a) {
  a.MovRegImm32(prism::X86Gpr::RDX, prism::x86_q35_map::kAcpiPm1aCnt);
  a.MovRegImm32(prism::X86Gpr::RAX, 0x3400U);
  a.OutDx(2U);
  a.Cli().Hlt().JmpRel8(-3);
}

std::string ReadFullXmlAnnex(TestRspClient& client, const std::string& annex) {
  std::string out;
  uint64_t offset = 0ULL;
  for (int iter = 0; iter < 64; ++iter) {
    std::string reply;
    const std::string req = fmt::format("qXfer:features:read:{}:{:x},1000", annex, offset);
    if (!client.Exchange(req, reply) || reply.empty()) {
      return {};
    }
    if (reply[0] != 'm' && reply[0] != 'l') {
      return {};
    }
    std::string chunk;
    if (!UnescapeBinary(std::string_view(reply).substr(1U), chunk)) {
      return {};
    }
    out.append(chunk);
    offset += chunk.size();
    if (reply[0] == 'l') {
      return out;
    }
  }
  return {};
}

std::string EncodeRegLe80(uint64_t mant, uint16_t sign_exp) {
  std::array<uint8_t, 10> bytes{};
  for (size_t i = 0U; i < 8U; ++i) {
    bytes[i] = static_cast<uint8_t>((mant >> (i * 8U)) & 0xFFULL);
  }
  bytes[8] = static_cast<uint8_t>(sign_exp & 0xFFU);
  bytes[9] = static_cast<uint8_t>((sign_exp >> 8U) & 0xFFU);
  return BytesToHex(bytes);
}

std::string EncodeRegLe128(uint64_t lo, uint64_t hi) {
  return EncodeRegLe64(lo) + EncodeRegLe64(hi);
}

TEST(GdbX86MachineTest, TargetXmlCanonicalGprOrderAllRegBanksAndAtomicRollback) {
  constexpr uint64_t kEntry = 0x10'0000ULL;
  prism::test_asm::X86Asm a;
  a.Nop().Nop();
  EmitQ35Poweroff(a);

  for (const auto mode : ActiveX86GdbExecModes()) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempX86Elf("xml_and_regs", kEntry, a.Bytes());

    auto machine_res = prism::Machine::Create(MakeX86GdbConfig(elf_path, mode));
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

    // 1. Verify `target.xml` and all 4 annexes via `qXfer:features:read`.
    const std::string target_xml = ReadFullXmlAnnex(client, "target.xml");
    EXPECT_NE(target_xml.find("<architecture>i386:x86-64</architecture>"), std::string::npos);
    EXPECT_NE(target_xml.find("<xi:include href=\"64bit-core.xml\"/>"), std::string::npos);
    EXPECT_NE(target_xml.find("<xi:include href=\"64bit-sse.xml\"/>"), std::string::npos);
    EXPECT_NE(target_xml.find("<xi:include href=\"64bit-segments.xml\"/>"), std::string::npos);
    EXPECT_NE(target_xml.find("<xi:include href=\"x86_64-sysregs.xml\"/>"), std::string::npos);

    const std::string core_xml = ReadFullXmlAnnex(client, "64bit-core.xml");
    EXPECT_NE(core_xml.find("org.gnu.gdb.i386.core"), std::string::npos);
    EXPECT_NE(core_xml.find("name=\"rbx\" bitsize=\"64\" type=\"int64\" regnum=\"1\""),
              std::string::npos);
    EXPECT_NE(core_xml.find("name=\"rcx\" bitsize=\"64\" type=\"int64\" regnum=\"2\""),
              std::string::npos);
    EXPECT_NE(core_xml.find("name=\"rbp\" bitsize=\"64\" type=\"data_ptr\" regnum=\"6\""),
              std::string::npos);
    EXPECT_NE(core_xml.find("name=\"rsp\" bitsize=\"64\" type=\"data_ptr\" regnum=\"7\""),
              std::string::npos);
    EXPECT_NE(core_xml.find("name=\"rip\" bitsize=\"64\" type=\"code_ptr\" regnum=\"16\""),
              std::string::npos);
    EXPECT_NE(core_xml.find("name=\"eflags\" bitsize=\"32\" type=\"i386_eflags\" regnum=\"17\""),
              std::string::npos);
    EXPECT_NE(core_xml.find("<field name=\"IOPL\" start=\"12\" end=\"13\"/>"), std::string::npos);
    EXPECT_NE(core_xml.find("name=\"st0\" bitsize=\"80\" type=\"i387_ext\" regnum=\"24\""),
              std::string::npos);
    EXPECT_NE(
        core_xml.find("name=\"fop\" bitsize=\"32\" type=\"int\" group=\"float\" regnum=\"39\""),
        std::string::npos);

    const std::string sse_xml = ReadFullXmlAnnex(client, "64bit-sse.xml");
    EXPECT_NE(sse_xml.find("org.gnu.gdb.i386.sse"), std::string::npos);
    EXPECT_NE(sse_xml.find("name=\"xmm0\" bitsize=\"128\" type=\"vec128\" regnum=\"40\""),
              std::string::npos);
    EXPECT_NE(
        sse_xml.find(
            "name=\"mxcsr\" bitsize=\"32\" type=\"i386_mxcsr\" group=\"vector\" regnum=\"56\""),
        std::string::npos);

    const std::string segs_xml = ReadFullXmlAnnex(client, "64bit-segments.xml");
    EXPECT_NE(segs_xml.find("name=\"fs_base\" bitsize=\"64\" type=\"int\" regnum=\"57\""),
              std::string::npos);
    EXPECT_NE(segs_xml.find("name=\"gs_base\" bitsize=\"64\" type=\"int\" regnum=\"58\""),
              std::string::npos);

    const std::string sys_xml = ReadFullXmlAnnex(client, "x86_64-sysregs.xml");
    EXPECT_NE(sys_xml.find("org.prism.x86_64.sysregs"), std::string::npos);
    EXPECT_NE(sys_xml.find("name=\"kernel_gs_base\" bitsize=\"64\" group=\"system\" regnum=\"59\""),
              std::string::npos);
    EXPECT_NE(sys_xml.find("name=\"tsc\" bitsize=\"64\" group=\"system\" regnum=\"70\""),
              std::string::npos);

    // 2. Canonical GNU GDB GPR numbering (`0..15`): seed distinct values into
    //    `CpuState::gpr[X86Gpr]` (ModR/M order) and verify `g` and `p` return
    //    exact canonical GDB order (`0=rax, 1=rbx, 2=rcx, 3=rdx, 4=rsi, 5=rdi,
    //    6=rbp, 7=rsp, 8..15=r8..r15`).
    static constexpr std::array<prism::X86Gpr, 16> kCanonGprs = {
        prism::X86Gpr::RAX, prism::X86Gpr::RBX, prism::X86Gpr::RCX, prism::X86Gpr::RDX,
        prism::X86Gpr::RSI, prism::X86Gpr::RDI, prism::X86Gpr::RBP, prism::X86Gpr::RSP,
        prism::X86Gpr::R8,  prism::X86Gpr::R9,  prism::X86Gpr::R10, prism::X86Gpr::R11,
        prism::X86Gpr::R12, prism::X86Gpr::R13, prism::X86Gpr::R14, prism::X86Gpr::R15,
    };
    for (uint32_t gdb_reg = 0U; gdb_reg < 16U; ++gdb_reg) {
      const uint64_t val = 0xAA00'0000'0000'0000ULL | (uint64_t{gdb_reg + 1U} << 32) |
                           static_cast<uint64_t>(gdb_reg);
      ASSERT_TRUE(client.Exchange(fmt::format("P{:x}={}", gdb_reg, EncodeRegLe64(val)), reply));
      EXPECT_EQ(reply, "OK");
      EXPECT_EQ(machine->Cpu(0U).gpr[static_cast<size_t>(kCanonGprs[gdb_reg])], val)
          << "Canonical GDB reg " << gdb_reg << " mapped to wrong ModR/M slot";
    }

    // Verify 536-byte (`1072` hex char) `g` packet layout and round-trip `G`.
    std::string g_reply;
    ASSERT_TRUE(client.Exchange("g", g_reply));
    ASSERT_EQ(g_reply.size(), prism::kX86GdbCorePacketBytes * 2U);
    for (uint32_t gdb_reg = 0U; gdb_reg < 16U; ++gdb_reg) {
      const uint64_t expected = 0xAA00'0000'0000'0000ULL | (uint64_t{gdb_reg + 1U} << 32) |
                                static_cast<uint64_t>(gdb_reg);
      EXPECT_EQ(g_reply.substr(gdb_reg * 16U, 16U), EncodeRegLe64(expected));
      ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", gdb_reg), reply));
      EXPECT_EQ(reply, EncodeRegLe64(expected));
    }
    EXPECT_EQ(g_reply.substr(16U * 16U, 16U), EncodeRegLe64(kEntry));

    // Malformed `G` packets (wrong length / bad hex) must be rejected without
    // modifying any register.
    ASSERT_TRUE(client.Exchange("G" + g_reply.substr(0, g_reply.size() - 2U), reply));
    EXPECT_EQ(reply, "E01");
    ASSERT_TRUE(client.Exchange("G" + g_reply + "00", reply));
    EXPECT_EQ(reply, "E01");
    std::string bad_hex = g_reply;
    bad_hex[0] = 'z';
    ASSERT_TRUE(client.Exchange("G" + bad_hex, reply));
    EXPECT_EQ(reply, "E01");
    ASSERT_TRUE(client.Exchange("p0", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0xAA00'0001'0000'0000ULL));

    // Round-trip valid 536-byte `G` with updated `rbx` (reg 1) and verify.
    std::string g_mod = g_reply;
    const std::string new_rbx = EncodeRegLe64(0x1122'3344'5566'7788ULL);
    g_mod.replace(1U * 16U, 16U, new_rbx);
    ASSERT_TRUE(client.Exchange("G" + g_mod, reply));
    EXPECT_EQ(reply, "OK");
    EXPECT_EQ(machine->Cpu(0U).gpr[static_cast<size_t>(prism::X86Gpr::RBX)],
              0x1122'3344'5566'7788ULL);

    // 3. `eflags` (`17 = 0x11`: reserved bit 1 always preserved), segment
    //    registers (`cs..gs` = 18..23 = 0x12..0x17), and `CS.RPL -> CPL` sync.
    ASSERT_TRUE(client.Exchange("P11=" + EncodeRegLe32(0x0000'0044U), reply));  // PF|ZF, bit 1 = 0
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p11", reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x0000'0046U));  // Reserved bit 1 forced set.

    ASSERT_TRUE(client.Exchange("P14=" + EncodeRegLe32(0x23U), reply));  // ds
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p14", reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x23U));

    ASSERT_TRUE(client.Exchange("P12=" + EncodeRegLe32(0x33U), reply));  // cs (RPL=3)
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("qThreadExtraInfo,1", reply));
    std::vector<uint8_t> cpl3_bytes;
    ASSERT_TRUE(HexToBytes(reply, cpl3_bytes));
    EXPECT_EQ(std::string(cpl3_bytes.begin(), cpl3_bytes.end()), "CPU 0 (LM CPL3)");
    ASSERT_TRUE(client.Exchange("P12=" + EncodeRegLe32(0x08U), reply));  // restore cs (RPL=0)
    EXPECT_EQ(reply, "OK");

    // 4. x87 FPU (`st0..st7` with non-zero TOP = 5, plus `fctrl`..`fop`).
    const uint16_t fsw_top5 = static_cast<uint16_t>(5U << prism::kX86FswTopShift);
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFstat, EncodeRegLe32(fsw_top5)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFctrl, EncodeRegLe32(0x037AU)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFiseg, EncodeRegLe32(0x0010U)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFioff, EncodeRegLe32(0x1234'5678U)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFoseg, EncodeRegLe32(0x0018U)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFooff, EncodeRegLe32(0x8765'4321U)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFop, EncodeRegLe32(0xFFFFU)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFiseg), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x0010U));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFioff), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x1234'5678U));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFoseg), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x0018U));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFooff), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x8765'4321U));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFop), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x07FFU));  // 11-bit x87 opcode mask.

    // Write `st0` (physical slot 5) and `st3` (physical slot `(5 + 3) & 7 = 0`).
    const std::string st0_hex = EncodeRegLe80(0xC90F'DAA2'2168'C235ULL, 0x4000U);  // pi
    const std::string st3_hex = EncodeRegLe80(0x8000'0000'0000'0000ULL, 0x3FFFU);  // 1.0
    ASSERT_TRUE(
        client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegStBase + 0U, st0_hex), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(
        client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegStBase + 3U, st3_hex), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegStBase + 0U), reply));
    EXPECT_EQ(reply, st0_hex);
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegStBase + 3U), reply));
    EXPECT_EQ(reply, st3_hex);

    // Physical slots 5 and 0 must now be tagged valid (`00`), all others empty (`11`):
    // `ftag` = 0xFFFF with bits [1:0]=00 (phys 0) and [11:10]=00 (phys 5) -> 0xF3FC.
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFtag), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0xF3FCU));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFctrl), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x037AU));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFstat), reply));
    EXPECT_EQ(reply, EncodeRegLe32(fsw_top5));

    // Rotate TOP to 0: `st0` now reads physical slot 0 (1.0) and `st5` reads physical slot 5 (pi)!
    ASSERT_TRUE(
        client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegFstat, EncodeRegLe32(0U)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegStBase + 0U), reply));
    EXPECT_EQ(reply, st3_hex);
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegStBase + 5U), reply));
    EXPECT_EQ(reply, st0_hex);

    // Explicitly clear all x87 tags via `ftag` (`P22`), then write `+0.0` into
    // empty `st0` (phys slot 0) and verify `ftag` tags slot 0 as zero (`01` -> `0xFFFD`).
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFtag, EncodeRegLe32(0xFFFFU)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFtag), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0xFFFFU));
    const std::string pos_zero_hex = EncodeRegLe80(0ULL, 0U);
    ASSERT_TRUE(client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegStBase + 0U, pos_zero_hex),
                                reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFtag), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0xFFFDU));

    // 5. SSE `xmm0..xmm15` (16 bytes) and `mxcsr` (masked by `kX86MxcsrValidMask = 0xFFFF`).
    const std::string xmm7_hex = EncodeRegLe128(0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL);
    ASSERT_TRUE(
        client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegXmmBase + 7U, xmm7_hex), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegXmmBase + 7U), reply));
    EXPECT_EQ(reply, xmm7_hex);
    EXPECT_EQ(machine->Cpu(0U).vreg_lo[7], 0x0123'4567'89AB'CDEFULL);
    EXPECT_EQ(machine->Cpu(0U).vreg_hi[7], 0xFEDC'BA98'7654'3210ULL);

    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegMxcsr, EncodeRegLe32(0xFFFF'9F80U)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegMxcsr), reply));
    EXPECT_EQ(reply, EncodeRegLe32(0x0000'9F80U));

    // 6. `fs_base`, `gs_base`, `kernel_gs_base`, `cr0..cr4`, `cr8`, `efer`, and read-only `tsc`.
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFsBase, EncodeRegLe64(0x0000'7FFF'1234'0000ULL)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegFsBase), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x0000'7FFF'1234'0000ULL));

    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegGsBase, EncodeRegLe64(0xFFFF'8880'0000'1000ULL)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegGsBase), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0xFFFF'8880'0000'1000ULL));

    // Non-canonical `fs_base` rejected.
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegFsBase, EncodeRegLe64(0x0001'0000'0000'0000ULL)),
        reply));
    EXPECT_EQ(reply, "E01");

    ASSERT_TRUE(client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegKernelGsBase,
                                            EncodeRegLe64(0xFFFF'8880'0000'2000ULL)),
                                reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegKernelGsBase), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0xFFFF'8880'0000'2000ULL));

    // `cr2`, `cr3`, `cr4`, `cr8`, `efer`, `star`/`lstar`/`sfmask`.
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr2, EncodeRegLe64(0xFFFF'8000'DEAD'BEEFULL)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr2), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0xFFFF'8000'DEAD'BEEFULL));

    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr3, EncodeRegLe64(0x0000'0000'0000'2000ULL)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr3), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x0000'0000'0000'2000ULL));

    const uint64_t new_cr4 = prism::kX86Cr4Pae | prism::kX86Cr4Osfxsr | prism::kX86Cr4Fsgsbase;
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr4, EncodeRegLe64(new_cr4)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr4), reply));
    EXPECT_EQ(reply, EncodeRegLe64(new_cr4));

    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr8, EncodeRegLe64(0x0AULL)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr8), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x0AULL));
    // Verify LAPIC TPR (`0xFEE00080`) updated to `0xA0` (`(0xA << 4)`).
    ASSERT_TRUE(client.Exchange("mfee00080,4", reply));
    EXPECT_EQ(reply, EncodeRegLe32(0xA0U));

    // `efer`: enable `SCE|NXE` (keeping `LME|LMA` intact), verify `LMA` stays
    // read-only when caller attempts to clear it, and reject reserved bit 63.
    const uint64_t new_efer =
        prism::kX86EferSce | prism::kX86EferLme | prism::kX86EferLma | prism::kX86EferNxe;
    ASSERT_TRUE(client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegEfer,
                                            EncodeRegLe64(new_efer & ~prism::kX86EferLma)),
                                reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegEfer), reply));
    EXPECT_EQ(reply, EncodeRegLe64(new_efer));
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegEfer, EncodeRegLe64(uint64_t{1} << 63)), reply));
    EXPECT_EQ(reply, "E01");

    // `star`, `lstar`, `sfmask`, `apic_base` round-trips & validation.
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegStar, EncodeRegLe64(0x001B'0008'0000'0000ULL)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegStar), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x001B'0008'0000'0000ULL));

    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegLstar, EncodeRegLe64(0xFFFF'8000'0010'0000ULL)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegLstar), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0xFFFF'8000'0010'0000ULL));

    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegSfmask, EncodeRegLe64(0x0000'0700ULL)), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegSfmask), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x0000'0700ULL));

    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegApicBase), reply));
    EXPECT_EQ(reply, EncodeRegLe64(prism::X86SysRegBank::kDefaultApicBase |
                                   prism::X86SysRegBank::kApicBaseBsp));

    // `cr0`: set `TS` bit cleanly, reject illegal `NW=1, CD=0`.
    std::string cr0_hex;
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr0), cr0_hex));
    uint64_t cr0_val = 0ULL;
    ASSERT_TRUE(DecodeRegLe64(cr0_hex, cr0_val));
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr0, EncodeRegLe64(cr0_val | prism::kX86Cr0Ts)),
        reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr0, EncodeRegLe64(cr0_val | prism::kX86Cr0Nw)),
        reply));
    EXPECT_EQ(reply, "E01");

    // `tsc`: readable, read-only on write (`E01`).
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegTsc), reply));
    EXPECT_EQ(reply.size(), 16U);
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegTsc, EncodeRegLe64(0x1234ULL)), reply));
    EXPECT_EQ(reply, "E01");

    ASSERT_TRUE(client.SendPacket("k"));
    guard.Join();
    ASSERT_TRUE(run_res.IsOk());
  }
}

TEST(GdbX86MachineTest, AtomicCrossPageDebugWriteRollsBackOnUnmappedSecondPage) {
  constexpr prism::Addr kDramBase = 0ULL;
  constexpr size_t kDramSize = 64ULL * 1024ULL;
  prism::AddressSpace bus(kDramBase, kDramSize);
  prism::SoftTlb tlb;
  uint32_t smc_calls = 0U;
  prism::X86Mmu mmu(bus, tlb, [&](uint64_t) { ++smc_calls; }, /*smp_mode=*/false);

  prism::CpuState cpu{};
  prism::X86SysRegBank sysregs(0U);

  // Build 4-level page tables mapping VA `0x20000` -> PA `0x8000` (page 0)
  // while leaving VA `0x21000` (page 1) unmapped (`P = 0`).
  constexpr prism::Addr kPml4 = 0x1000ULL;
  constexpr prism::Addr kPdpt = 0x2000ULL;
  constexpr prism::Addr kPd = 0x3000ULL;
  constexpr prism::Addr kPt = 0x4000ULL;
  constexpr prism::Addr kPage0Pa = 0x8000ULL;
  constexpr prism::Addr kPage0Va = 0x20000ULL;
  constexpr uint64_t kPteRw = 0x03ULL;  // Present | Writable

  ASSERT_TRUE(bus.WritePhys(kPml4 + 0U, 8U, kPdpt | kPteRw));
  ASSERT_TRUE(bus.WritePhys(kPdpt + 0U, 8U, kPd | kPteRw));
  ASSERT_TRUE(bus.WritePhys(kPd + 0U, 8U, kPt | kPteRw));
  ASSERT_TRUE(bus.WritePhys(kPt + (0x20U * 8U), 8U, kPage0Pa | kPteRw));

  sysregs.ResetToLongMode(cpu, kPage0Va, kPml4, 0ULL);
  mmu.SyncActiveTlb(cpu, sysregs);

  // Seed sentinel bytes at the tail of page 0 (`0x8FF8..0x8FFF`) and mark it a code page.
  ASSERT_TRUE(bus.WritePhys(kPage0Pa + 0xFF8ULL, 8U, 0xCAFE'BABE'DEAD'BEEFULL));
  bus.MarkCodePage(kPage0Pa);

  // Attempt a 16-byte `DebugWrite` straddling mapped VA `0x20FF8..0x20FFF` into
  // unmapped VA `0x21000..0x21007`: MUST fail atomically with page 0 untouched
  // and zero SMC callbacks!
  const std::array<uint8_t, 16> cross_data = {
      0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
      0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01,
  };
  EXPECT_FALSE(
      mmu.DebugWrite(cpu, sysregs, kPage0Va + 0xFF8ULL, cross_data.data(), cross_data.size()));

  uint64_t page0_tail = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kPage0Pa + 0xFF8ULL, 8U, page0_tail));
  EXPECT_EQ(page0_tail, 0xCAFE'BABE'DEAD'BEEFULL);
  EXPECT_EQ(smc_calls, 0U);

  // Also test unpaged (`CR0.PG == 0`) straddle from last valid DRAM page
  // (`0xFFF8..0xFFFF`) into unmapped physical page (`0x10000..0x10007`).
  sysregs.ResetToLongMode(cpu, 0x8000ULL, /*cr3=*/0ULL, 0ULL);
  ASSERT_TRUE(bus.WritePhys(0xFFF8ULL, 8U, 0x1111'2222'3333'4444ULL));
  EXPECT_FALSE(mmu.DebugWrite(cpu, sysregs, 0xFFF8ULL, cross_data.data(), cross_data.size()));
  uint64_t unpaged_tail = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(0xFFF8ULL, 8U, unpaged_tail));
  EXPECT_EQ(unpaged_tail, 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(smc_calls, 0U);

  // Valid 2-page `DebugWrite` across two marked code pages (`0x8FF8..0x9007`)
  // succeeds and fires SMC notifications for both pages (`smc_calls == 2`).
  constexpr prism::Addr kPage1Pa = 0x9000ULL;
  bus.MarkCodePage(kPage1Pa);
  EXPECT_TRUE(
      mmu.DebugWrite(cpu, sysregs, kPage0Pa + 0xFF8ULL, cross_data.data(), cross_data.size()));
  ASSERT_TRUE(bus.ReadPhys(kPage0Pa + 0xFF8ULL, 8U, page0_tail));
  EXPECT_EQ(page0_tail, 0x8877'6655'4433'2211ULL);
  uint64_t page1_head = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kPage1Pa, 8U, page1_head));
  EXPECT_EQ(page1_head, 0x01FF'EEDD'CCBB'AA99ULL);
  EXPECT_EQ(smc_calls, 2U);
}

TEST(GdbX86MachineTest, BreakpointsSingleStepAndWatchpointsWithStepOver) {
  constexpr uint64_t kEntry = 0x10'0000ULL;
  constexpr uint64_t kDataAddr = 0x20'0000ULL;

  // Build bare-metal x86_64 test program with known instruction offsets:
  //   entry:     mov rbx, kDataAddr
  //   off_step1: mov eax, 0x42
  //   off_swbp:  mov qword ptr [rbx], rax       (Z0 swbreak + Z2 write watchpoint)
  //   off_hwbp:  mov rcx, qword ptr [rbx]       (Z1 hwbreak + Z3 read watchpoint)
  //   off_awp:   mov qword ptr [rbx + 8], rcx   (Z4 access watchpoint)
  //              mov r8d, 0x99
  //              <ACPI S5 poweroff>
  prism::test_asm::X86Asm a;
  a.MovRegImm64(prism::X86Gpr::RBX, kDataAddr);
  const uint64_t off_step1 = a.Size();
  a.MovRegImm32(prism::X86Gpr::RAX, 0x42U);
  const uint64_t off_swbp = a.Size();
  a.StoreMem(8U, prism::X86Gpr::RBX, 0, prism::X86Gpr::RAX);
  const uint64_t off_hwbp = a.Size();
  a.LoadMem(8U, prism::X86Gpr::RCX, prism::X86Gpr::RBX, 0);
  const uint64_t off_awp = a.Size();
  a.StoreMem(8U, prism::X86Gpr::RBX, 8, prism::X86Gpr::RCX);
  a.MovRegImm32(prism::X86Gpr::R8, 0x99U);
  EmitQ35Poweroff(a);

  for (const auto mode : ActiveX86GdbExecModes()) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempX86Elf("bp_wp_step", kEntry, a.Bytes());

    auto machine_res = prism::Machine::Create(MakeX86GdbConfig(elf_path, mode));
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

    // 1. Single-step (`s`) advances `RIP` from `off_step0` to `off_step1`.
    ASSERT_TRUE(client.Exchange("s", reply));
    EXPECT_EQ(reply, "T05thread:01;");
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + off_step1));
    ASSERT_TRUE(client.Exchange("p1", reply));  // `rbx` = regnum 1!
    EXPECT_EQ(reply, EncodeRegLe64(kDataAddr));

    // 2. Arm `Z0` (swbreak) at `off_swbp`, `Z1` (hwbreak) at `off_hwbp`,
    //    `Z2` (write wp) at `kDataAddr`, `Z3` (read wp) at `kDataAddr`,
    //    and `Z4` (access wp) at `kDataAddr + 8`.
    ASSERT_TRUE(client.Exchange(fmt::format("Z0,{:x},1", kEntry + off_swbp), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z1,{:x},1", kEntry + off_hwbp), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z2,{:x},8", kDataAddr), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z3,{:x},8", kDataAddr), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z4,{:x},8", kDataAddr + 8ULL), reply));
    EXPECT_EQ(reply, "OK");

    // Continue -> hit `Z0` at `off_swbp`.
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "T05swbreak:;thread:01;");
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + off_swbp));

    // Remove `Z0`, continue -> post-access `Z2` write watchpoint on `[rbx]`
    // (matching x86 `DR0..DR3` / GNU GDB `amd64-tdep.c`: store has already
    // committed `0x42` and `$rip` points to the following instruction).
    ASSERT_TRUE(client.Exchange(fmt::format("z0,{:x},1", kEntry + off_swbp), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05watch:{:x};thread:01;", kDataAddr));
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + off_hwbp));
    ASSERT_TRUE(client.Exchange(fmt::format("m{:x},8", kDataAddr), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x42ULL));

    // Continue WITHOUT removing `Z2` -> hits unreported `Z1` at `off_hwbp`.
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "T05hwbreak:;thread:01;");
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + off_hwbp));
    ASSERT_TRUE(client.Exchange(fmt::format("m{:x},8", kDataAddr), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x42ULL));

    // Remove `Z1`, continue -> post-access `Z3` read watchpoint at `off_hwbp`
    // (`rcx` has loaded `0x42` and `$rip` points to `off_awp`).
    ASSERT_TRUE(client.Exchange(fmt::format("z1,{:x},1", kEntry + off_hwbp), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05rwatch:{:x};thread:01;", kDataAddr));
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + off_awp));
    ASSERT_TRUE(client.Exchange("p2", reply));  // `rcx` = regnum 2!
    EXPECT_EQ(reply, EncodeRegLe64(0x42ULL));

    // Continue WITHOUT removing `Z3` -> executes `off_awp` and stops post-access
    // on `Z4` access watchpoint (`kDataAddr + 8` already holds `0x42`).
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05awatch:{:x};thread:01;", kDataAddr + 8ULL));
    ASSERT_TRUE(client.Exchange(fmt::format("m{:x},8", kDataAddr + 8ULL), reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x42ULL));

    // Continue WITHOUT removing `Z4` -> executes `mov r8d, 0x99` and powers off cleanly (`W00`).
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    guard.Join();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    uint64_t val_hi = 0ULL;
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr + 8ULL, 8U, val_hi));
    EXPECT_EQ(val_hi, 0x42ULL);
    EXPECT_EQ(machine->Cpu(0U).gpr[static_cast<size_t>(prism::X86Gpr::R8)], 0x99ULL);
  }
}

TEST(GdbX86MachineTest, SmpThreadExtraInfoSelectionVContAndRealModeCsRebase) {
  constexpr uint64_t kEntry = 0x10'0000ULL;
  constexpr uint64_t kApEntry = 0x8000ULL;

  // CPU 0 writes a 16-bit Real Mode loop at `0x8000` (`nop; inc ax; jmp -4`),
  // sends LAPIC INIT + SIPI (vector `0x08` -> `0x8000`) to CPU 1, then spins
  // waiting on `r12` (so GDB can interrupt, inspect both threads, and step CPU 1).
  prism::test_asm::X86Asm a;
  a.MovRegImm64(prism::X86Gpr::RDI, kApEntry);
  // 16-bit Real Mode bytes at `0x8000`: `90` (nop), `40` (inc ax), `eb fc` (jmp -4 -> 0x8000).
  a.MovRegImm32(prism::X86Gpr::RAX, 0xFCEB'4090U);
  a.StoreMem(4U, prism::X86Gpr::RDI, 0, prism::X86Gpr::RAX);

  // Send INIT IPI to APIC ID 1 (`ICR_HI = 1 << 24`, `ICR_LO = 0x00004500`).
  a.MovRegImm64(prism::X86Gpr::RSI, prism::x86_q35_map::kLapicBase);
  a.MovRegImm32(prism::X86Gpr::RAX, 1U << 24);
  a.StoreMem(4U, prism::X86Gpr::RSI, 0x310, prism::X86Gpr::RAX);
  a.MovRegImm32(prism::X86Gpr::RAX, 0x0000'4500U);
  a.StoreMem(4U, prism::X86Gpr::RSI, 0x300, prism::X86Gpr::RAX);

  // Send SIPI vector `0x08` to APIC ID 1 (`ICR_LO = 0x00004608`).
  a.MovRegImm32(prism::X86Gpr::RAX, 1U << 24);
  a.StoreMem(4U, prism::X86Gpr::RSI, 0x310, prism::X86Gpr::RAX);
  a.MovRegImm32(prism::X86Gpr::RAX, 0x0000'4608U);
  a.StoreMem(4U, prism::X86Gpr::RSI, 0x300, prism::X86Gpr::RAX);

  // Spin loop on CPU 0 (`inc r12; jmp -5`).
  const size_t spin_off = a.Size();
  a.Inc(8U, prism::X86Gpr::R12);
  a.JmpRel8(static_cast<int8_t>(static_cast<int>(spin_off) - static_cast<int>(a.Size() + 2U)));

  for (const auto mode : ActiveX86GdbExecModes()) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempX86Elf("smp_vcont", kEntry, a.Bytes());

    auto machine_res = prism::Machine::Create(MakeX86GdbConfig(elf_path, mode, /*num_cpus=*/2U));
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

    // 1. Before SIPI: Thread 1 is `CPU 0 (LM CPL0)` and Thread 2 is `CPU 1 (OFF)`.
    ASSERT_TRUE(client.Exchange("qfThreadInfo", reply));
    EXPECT_EQ(reply, "m01,02");

    auto read_extra_info = [&](const std::string& tid) -> std::string {
      std::string hex;
      if (!client.Exchange("qThreadExtraInfo," + tid, hex)) {
        return {};
      }
      std::vector<uint8_t> bytes;
      if (!HexToBytes(hex, bytes)) {
        return {};
      }
      return std::string(bytes.begin(), bytes.end());
    };
    EXPECT_EQ(read_extra_info("1"), "CPU 0 (LM CPL0)");
    EXPECT_EQ(read_extra_info("2"), "CPU 1 (OFF)");

    // 2. Continue in short slices until CPU 0 sends INIT+SIPI and CPU 1 enters
    //    Real Mode (`CPU 1 (RM CPL0)`), avoiding fixed-sleep flakes under load.
    bool ap_online = false;
    for (int attempt = 0; attempt < 50; ++attempt) {
      ASSERT_TRUE(client.SendPacket("c"));
      prism::test::SleepMs(10);
      ASSERT_TRUE(client.SendRaw("\x03"));
      ASSERT_TRUE(client.RecvPacket(reply));
      ASSERT_TRUE(reply.starts_with("T02thread:")) << "Unexpected stop reply: " << reply;
      if (read_extra_info("2") == "CPU 1 (RM CPL0)") {
        ap_online = true;
        break;
      }
    }
    ASSERT_TRUE(ap_online) << "AP did not enter Real Mode; last extra info: "
                           << read_extra_info("2");

    // 3. Switch general thread to CPU 1 (`Hg2`), inspect `cs == 0x0800`, and
    //    step CPU 1 via `vCont;s:2` while verifying CPU 0's `r12` does not move.
    ASSERT_TRUE(client.Exchange("Hg1", reply));
    EXPECT_EQ(reply, "OK");
    std::string r12_before;
    ASSERT_TRUE(client.Exchange("pc", r12_before));  // `r12` = regnum 12 (`0xc`).

    ASSERT_TRUE(client.Exchange("Hg2", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p12", reply));  // `cs` = regnum 18 (`0x12`).
    EXPECT_EQ(reply, EncodeRegLe32(0x0800U));

    ASSERT_TRUE(client.Exchange("vCont;s:2", reply));
    EXPECT_EQ(reply, "T05thread:02;");

    ASSERT_TRUE(client.Exchange("Hg1", reply));
    EXPECT_EQ(reply, "OK");
    std::string r12_after;
    ASSERT_TRUE(client.Exchange("pc", r12_after));
    EXPECT_EQ(r12_after, r12_before);

    // 4. Verify Real Mode `cs` write rebases `cpu.pc` while preserving logical IP.
    ASSERT_TRUE(client.Exchange("Hg2", reply));
    EXPECT_EQ(reply, "OK");
    std::string ap_rip_hex;
    ASSERT_TRUE(client.Exchange("p10", ap_rip_hex));
    uint64_t ap_rip_before = 0ULL;
    ASSERT_TRUE(DecodeRegLe64(ap_rip_hex, ap_rip_before));
    const uint64_t logical_ip = ap_rip_before - kApEntry;
    ASSERT_TRUE(client.Exchange("P12=" + EncodeRegLe32(0x0900U), reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p10", ap_rip_hex));
    uint64_t ap_rip_after = 0ULL;
    ASSERT_TRUE(DecodeRegLe64(ap_rip_hex, ap_rip_after));
    EXPECT_EQ(ap_rip_after, 0x9000ULL + logical_ip);

    ASSERT_TRUE(client.SendPacket("k"));
    guard.Join();
    ASSERT_TRUE(run_res.IsOk());
  }
}

TEST(GdbX86MachineTest, CtrlCInterruptsBothHltIdleAndSpinLoops) {
  constexpr uint64_t kEntry = 0x10'0000ULL;

  // Program A: `cli; hlt; jmp -3` (exercises WFI/HLT wake on async Ctrl-C).
  prism::test_asm::X86Asm hlt_asm;
  hlt_asm.Cli().Hlt().JmpRel8(-3);

  // Program B: tight spin loop `inc rax; jmp -5` (exercises running-slice Ctrl-C).
  prism::test_asm::X86Asm spin_asm;
  const size_t loop_off = spin_asm.Size();
  spin_asm.Inc(8U, prism::X86Gpr::RAX);
  spin_asm.JmpRel8(
      static_cast<int8_t>(static_cast<int>(loop_off) - static_cast<int>(spin_asm.Size() + 2U)));

  struct Case {
    const char* name;
    std::vector<uint8_t> code;
  };
  const std::array<Case, 2> cases = {{
      {"hlt", hlt_asm.Bytes()},
      {"spin", spin_asm.Bytes()},
  }};

  for (const auto mode : ActiveX86GdbExecModes()) {
    for (const auto& c : cases) {
      SCOPED_TRACE(std::string(c.name) + "_" +
                   (mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp"));
      const std::string elf_path = WriteTempX86Elf(std::string("ctrlc_") + c.name, kEntry, c.code);

      auto machine_res = prism::Machine::Create(MakeX86GdbConfig(elf_path, mode));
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

      ASSERT_TRUE(client.SendPacket("c"));
      prism::test::SleepMs(25);
      ASSERT_TRUE(client.SendRaw("\x03"));
      ASSERT_TRUE(client.RecvPacket(reply));
      EXPECT_EQ(reply, "S02");

      ASSERT_TRUE(client.SendPacket("k"));
      guard.Join();
      ASSERT_TRUE(run_res.IsOk());
    }
  }
}

TEST(GdbX86MachineTest, PageFaultTakesPriorityOverDataWatchpoint) {
  constexpr uint64_t kEntry = 0x10'0000ULL;
  constexpr uint64_t kPfHandlerOff = 0x200ULL;
  constexpr uint64_t kPfHandler = kEntry + kPfHandlerOff;
  constexpr uint64_t kStackTop = 0x18'0000ULL;
  constexpr uint64_t kIdtBase = 0x19'0000ULL;
  constexpr uint64_t kIdtrAddr = 0x19'0800ULL;
  constexpr uint64_t kGdtBase = 0x19'1000ULL;
  constexpr uint64_t kGdtrAddr = 0x19'1800ULL;
  constexpr uint64_t kPml4 = 0x1A'0000ULL;
  constexpr uint64_t kPdpt = 0x1A'1000ULL;
  constexpr uint64_t kPd = 0x1A'2000ULL;
  constexpr uint64_t kUnmappedVa = 0x0040'0000ULL;  // Unmapped 2 MiB slot (`PD[2] == 0`)

  // Guest program:
  //   entry:     mov rsp, kStackTop
  //              mov rdx, kGdtrAddr
  //              lgdt [rdx]
  //              mov rcx, kIdtrAddr
  //              lidt [rcx]
  //              mov rbx, kUnmappedVa
  //              mov eax, 0x55
  //              mov qword ptr [rbx], rax  (must raise #PF, NOT T05watch!)
  //              mov r8d, 0xDEAD           (unreachable)
  //              <ACPI S5 poweroff>
  //   kPfHandler (offset 0x200):
  //              mov r8d, 0xBEEF
  //              <ACPI S5 poweroff>
  prism::test_asm::X86Asm a;
  a.MovRegImm64(prism::X86Gpr::RSP, kStackTop);
  a.MovRegImm64(prism::X86Gpr::RDX, kGdtrAddr);
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x12U);  // `lgdt [rdx]`
  a.MovRegImm64(prism::X86Gpr::RCX, kIdtrAddr);
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x19U);  // `lidt [rcx]`
  a.MovRegImm64(prism::X86Gpr::RBX, kUnmappedVa);
  a.MovRegImm32(prism::X86Gpr::RAX, 0x55U);
  a.StoreMem(8U, prism::X86Gpr::RBX, 0, prism::X86Gpr::RAX);
  a.MovRegImm32(prism::X86Gpr::R8, 0xDEADU);
  EmitQ35Poweroff(a);

  ASSERT_LE(a.Size(), kPfHandlerOff);
  while (a.Size() < kPfHandlerOff) {
    a.EmitByte(0x90U);
  }
  a.MovRegImm32(prism::X86Gpr::R8, 0xBEEFU);
  EmitQ35Poweroff(a);

  for (const auto mode : ActiveX86GdbExecModes()) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempX86Elf("pf_over_wp", kEntry, a.Bytes());

    auto machine_res = prism::Machine::Create(MakeX86GdbConfig(elf_path, mode));
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();

    // Populate 4-level identity page tables for `[0, 2 MiB)` (leaving `kUnmappedVa` unmapped).
    constexpr uint64_t kPteNonLeaf = 0x03ULL;  // Present | Writable
    constexpr uint64_t kPteLargeRw = 0x83ULL;  // Present | Writable | 2 MiB PS
    ASSERT_TRUE(machine->Bus().WritePhys(kPml4, 8U, kPdpt | kPteNonLeaf));
    ASSERT_TRUE(machine->Bus().WritePhys(kPdpt, 8U, kPd | kPteNonLeaf));
    ASSERT_TRUE(machine->Bus().WritePhys(kPd, 8U, 0ULL | kPteLargeRw));

    // Populate 3-entry 64-bit GDT (`0x00` null, `0x08` 64-bit flat code, `0x10` flat data)
    // and 10-byte GDTR descriptor so `#PF` gate selector `0x0008` resolves cleanly.
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtBase, 8U, 0ULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtBase + 8U, 8U, 0x00AF'9A00'0000'FFFFULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtBase + 16U, 8U, 0x00CF'9200'0000'FFFFULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtrAddr, 2U, 0x0017ULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtrAddr + 2U, 8U, kGdtBase));

    // Populate 64-bit IDT vector 14 (`#PF`) interrupt gate targeting `kPfHandler`.
    const uint64_t pf_gate_addr = kIdtBase + (14ULL * 16ULL);
    const uint64_t gate_lo = (kPfHandler & 0xFFFFULL) | (uint64_t{0x0008U} << 16U) |
                             (uint64_t{0x8EU} << 40U) | (((kPfHandler >> 16U) & 0xFFFFULL) << 48U);
    const uint64_t gate_hi = (kPfHandler >> 32U) & 0xFFFF'FFFFULL;
    ASSERT_TRUE(machine->Bus().WritePhys(pf_gate_addr, 8U, gate_lo));
    ASSERT_TRUE(machine->Bus().WritePhys(pf_gate_addr + 8U, 8U, gate_hi));

    // Populate 10-byte IDTR descriptor `{limit=0xFF, base=kIdtBase}`.
    ASSERT_TRUE(machine->Bus().WritePhys(kIdtrAddr, 2U, 0x00FFULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kIdtrAddr + 2U, 8U, kIdtBase));

    const uint16_t port = machine->GdbBoundPort();
    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    ASSERT_EQ(reply, "OK");

    // Enable paging via GDB `P` (`CR3 = kPml4`, `CR0 |= CR0.PG`).
    std::string cr0_hex;
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr0), cr0_hex));
    uint64_t cr0 = 0ULL;
    ASSERT_TRUE(DecodeRegLe64(cr0_hex, cr0));
    ASSERT_TRUE(client.Exchange(fmt::format("P{:x}={}", prism::kX86GdbRegCr3, EncodeRegLe64(kPml4)),
                                reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(
        fmt::format("P{:x}={}", prism::kX86GdbRegCr0, EncodeRegLe64(cr0 | (uint64_t{1} << 31U))),
        reply));
    ASSERT_EQ(reply, "OK");

    // Arm write watchpoint on unmapped `kUnmappedVa` and breakpoint on `#PF` handler.
    ASSERT_TRUE(client.Exchange(fmt::format("Z2,{:x},8", kUnmappedVa), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z0,{:x},1", kPfHandler), reply));
    ASSERT_EQ(reply, "OK");

    // Continue: `#PF` MUST take priority over `Z2` and enter `kPfHandler` with `CR2 == kUnmappedVa`
    // (never firing a spurious post-access `T05watch` inside the fault handler).
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "T05swbreak:;thread:01;");
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kPfHandler));
    ASSERT_TRUE(client.Exchange(fmt::format("p{:x}", prism::kX86GdbRegCr2), reply));
    EXPECT_EQ(reply, EncodeRegLe64(kUnmappedVa));

    // Remove breakpoint and continue -> `#PF` handler sets `r8 = 0xBEEF` and powers off cleanly.
    ASSERT_TRUE(client.Exchange(fmt::format("z0,{:x},1", kPfHandler), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    guard.Join();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine->Cpu(0U).gpr[static_cast<size_t>(prism::X86Gpr::R8)], 0xBEEFULL);
  }
}

TEST(GdbX86MachineTest, HostGdbBreakpointAndWatchpointTakePriorityOverGuestDebug) {
  constexpr prism::Addr kEntry = 0x0010'0000ULL;
  constexpr prism::Addr kGdtBase = 0x0002'0000ULL;
  constexpr prism::Addr kGdtrAddr = 0x0002'0100ULL;
  constexpr prism::Addr kIdtBase = 0x0002'1000ULL;
  constexpr prism::Addr kIdtrAddr = 0x0002'2000ULL;
  constexpr prism::Addr kStackTop = 0x0002'8000ULL;
  constexpr prism::Addr kWatchAddr = 0x0002'9000ULL;
  constexpr size_t kDbHandlerOff = 0x200U;
  constexpr prism::Addr kDbHandler = kEntry + kDbHandlerOff;

  // Guest program:
  //   - Loads GDT + IDT64 (vector 1 = `kDbHandler` incrementing R12 and clearing DR6).
  //   - Arms DR0 = `bp_pc` (exec BP) and DR1 = `kWatchAddr` (8B write WP).
  //   - Executes `bp_pc` (`MOV R9, 0x1111`): Host `Z0` MUST win over Guest `DR0`!
  //   - Sets `TF = 1` via `POPF`, then executes `MOV [kWatchAddr], RAX`:
  //     Host `Z2` MUST win over BOTH Guest `DR1` AND `RFLAGS.TF = 1`, and
  //     `finalize_watch_stop` MUST retire the store and stop cleanly at
  //     `after_store_pc` without entering `kDbHandler`!
  prism::test_asm::X86Asm a;
  a.MovRegImm64(prism::X86Gpr::RSP, kStackTop);
  a.Xor(8U, prism::X86Gpr::R12, prism::X86Gpr::R12);
  a.MovRegImm64(prism::X86Gpr::RDX, kGdtrAddr);
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x12U);  // `lgdt [rdx]`
  a.MovRegImm64(prism::X86Gpr::RCX, kIdtrAddr);
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x19U);  // `lidt [rcx]`

  const size_t patch_bp_pc = a.Size() + 2U;
  a.MovRegImm64(prism::X86Gpr::RAX, 0ULL);
  a.MovToDr(0U, prism::X86Gpr::RAX);
  a.MovRegImm64(prism::X86Gpr::RAX, kWatchAddr);
  a.MovToDr(1U, prism::X86Gpr::RAX);
  // L0=1 (exec), L1=1 (8B write-only: R/W=01, LEN=10 -> 0b1001 = 0x9).
  a.MovRegImm64(prism::X86Gpr::RAX, (uint64_t{1} << 0) | (uint64_t{1} << 2) | (uint64_t{9} << 20));
  a.MovToDr(7U, prism::X86Gpr::RAX);

  const prism::Addr bp_pc = kEntry + a.Size();
  a.MovRegImm32(prism::X86Gpr::R9, 0x1111U);
  a.MovRegImm64(prism::X86Gpr::RBX, kWatchAddr);
  a.MovRegImm64(prism::X86Gpr::RAX, 0xABCD'1234'5678'9999ULL);
  // Arm TF=1 right before the watched store so BOTH `TF=1` and Guest `DR1`
  // coincide with Host GDB `Z2` on `MOV [RBX], RAX`!
  a.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
  a.Popf();
  a.StoreMem(8U, prism::X86Gpr::RBX, 0, prism::X86Gpr::RAX);
  const prism::Addr after_store_pc = kEntry + a.Size();
  // Clear TF and power off cleanly.
  a.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags));
  a.Popf();
  EmitQ35Poweroff(a);

  ASSERT_LE(a.Size(), kDbHandlerOff);
  while (a.Size() < kDbHandlerOff) {
    a.EmitByte(0x90U);
  }
  // `#DB` handler: increment R12, clear DR6, IRETQ.
  a.Push(prism::X86Gpr::RAX);
  a.AddImm(8U, prism::X86Gpr::R12, 1);
  a.Xor(8U, prism::X86Gpr::RAX, prism::X86Gpr::RAX);
  a.MovToDr(6U, prism::X86Gpr::RAX);
  a.Pop(prism::X86Gpr::RAX).Iretq();

  auto bytes = a.Bytes();
  std::memcpy(bytes.data() + patch_bp_pc, &bp_pc, 8U);

  for (const auto mode : ActiveX86GdbExecModes()) {
    SCOPED_TRACE(mode == prism::MachineConfig::ExecMode::JIT ? "jit" : "ir-interp");
    const std::string elf_path = WriteTempX86Elf("host_gdb_over_guest_db", kEntry, bytes);

    auto machine_res = prism::Machine::Create(MakeX86GdbConfig(elf_path, mode));
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();

    // Populate GDT (`0x08` 64-bit code, `0x10` flat data) and IDT64 gate 1 (`#DB`).
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtBase, 8U, 0ULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtBase + 8U, 8U, 0x00AF'9A00'0000'FFFFULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtBase + 16U, 8U, 0x00CF'9200'0000'FFFFULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtrAddr, 2U, 0x0017ULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kGdtrAddr + 2U, 8U, kGdtBase));

    const uint64_t db_gate_addr = kIdtBase + (1ULL * 16ULL);
    const uint64_t gate_lo = (kDbHandler & 0xFFFFULL) | (uint64_t{0x0008U} << 16U) |
                             (uint64_t{0x8EU} << 40U) | (((kDbHandler >> 16U) & 0xFFFFULL) << 48U);
    const uint64_t gate_hi = (kDbHandler >> 32U) & 0xFFFF'FFFFULL;
    ASSERT_TRUE(machine->Bus().WritePhys(db_gate_addr, 8U, gate_lo));
    ASSERT_TRUE(machine->Bus().WritePhys(db_gate_addr + 8U, 8U, gate_hi));
    ASSERT_TRUE(machine->Bus().WritePhys(kIdtrAddr, 2U, 0x00FFULL));
    ASSERT_TRUE(machine->Bus().WritePhys(kIdtrAddr + 2U, 8U, kIdtBase));

    const uint16_t port = machine->GdbBoundPort();
    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    ASSERT_EQ(reply, "OK");

    // Arm Host GDB `Z0` at `bp_pc` (co-located with Guest DR0) and `Z2` at `kWatchAddr`
    // (co-located with Guest DR1 + TF=1).
    ASSERT_TRUE(client.Exchange(fmt::format("Z0,{:x},1", bp_pc), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange(fmt::format("Z2,{:x},8", kWatchAddr), reply));
    ASSERT_EQ(reply, "OK");

    // 1. Continue: Host GDB `Z0` MUST stop at `bp_pc` BEFORE Guest DR0 runs `#DB` (R12 == 0).
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "T05swbreak:;thread:01;");
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(bp_pc));
    ASSERT_TRUE(client.Exchange("pc", reply));  // GDB reg 12 == R12
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));

    // Remove Host `Z0` and continue: Guest DR0 fires once (R12 == 1), then `MOV [kWatchAddr], RAX`
    // hits Host GDB `Z2` with simultaneous `TF=1` + Guest DR1. `finalize_watch_stop` MUST retire
    // the store cleanly, stopping at `after_store_pc` with committed memory and R12 STILL == 1!
    ASSERT_TRUE(client.Exchange(fmt::format("z0,{:x},1", bp_pc), reply));
    ASSERT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, fmt::format("T05watch:{:x};thread:01;", kWatchAddr));
    ASSERT_TRUE(client.Exchange("p10", reply));
    EXPECT_EQ(reply, EncodeRegLe64(after_store_pc));
    ASSERT_TRUE(client.Exchange("pc", reply));
    EXPECT_EQ(reply, EncodeRegLe64(1ULL));
    uint64_t stored_val = 0ULL;
    ASSERT_TRUE(machine->Bus().ReadPhys(kWatchAddr, 8U, stored_val));
    EXPECT_EQ(stored_val, 0xABCD'1234'5678'9999ULL);

    // Continue to clean ACPI S5 exit.
    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    guard.Join();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
  }
}

}  // namespace
