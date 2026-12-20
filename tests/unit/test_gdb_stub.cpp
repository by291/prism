// =============================================================================
// tests/unit/test_gdb_stub.cpp — GDB RSP Codec, Protocol, & Machine Loop Tests
// =============================================================================

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>
#include <elfio/elfio.hpp>

#include "common/rv64_asm.hpp"
#include "common/wait_helpers.hpp"
#include "common/x86_asm.hpp"
#include "core/arch/aarch64/a64_debug_unit.hpp"
#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/arch/riscv/trap.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "core/mmu/address_space.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"
#include "debug/gdb_target_xml.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/ir/ir_builder.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/arch/x86_64/x86_gdb.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/machine.hpp"
#include "tests/a64_asm_gen.hpp"

namespace {

using namespace prism::test_asm;

using prism::gdb::BytesToHex;
using prism::gdb::ComputeChecksum;
using prism::gdb::DecodeRegLe32;
using prism::gdb::DecodeRegLe64;
using prism::gdb::EncodePacket;
using prism::gdb::EncodeRegLe32;
using prism::gdb::EncodeRegLe64;
using prism::gdb::EscapeBinary;
using prism::gdb::HexToBytes;
using prism::gdb::ParseHexU64;
using prism::gdb::RspEventKind;
using prism::gdb::RspParser;
using prism::gdb::UnescapeBinary;

std::span<const uint8_t> AsBytes(std::string_view text) noexcept {
  return {reinterpret_cast<const uint8_t*>(text.data()), text.size()};
}

TEST(GdbRspTest, EncodeDecodeHexAndEndianness) {
  // Checksum and packet framing.
  EXPECT_EQ(ComputeChecksum("OK"), 0x9AU);
  EXPECT_EQ(EncodePacket("OK"), "$OK#9a");
  EXPECT_EQ(EncodePacket(""), "$#00");

  // Binary escape / unescape round-trip over all 4 RSP special bytes (`#`, `$`, `}`, `*`).
  const std::string raw = std::string("A#B$C}D*E\x00Z", 11);
  const std::string escaped = EscapeBinary(raw);
  EXPECT_EQ(escaped.find('#'), std::string::npos);
  EXPECT_EQ(escaped.find('$'), std::string::npos);
  EXPECT_EQ(escaped.find('*'), std::string::npos);
  std::string unescaped;
  ASSERT_TRUE(UnescapeBinary(escaped, unescaped));
  EXPECT_EQ(unescaped, raw);
  EXPECT_FALSE(UnescapeBinary("abc}", unescaped));  // Dangling escape prefix rejected.

  // Hex byte encoding & decoding (rejecting odd length or non-hex digits).
  const std::vector<uint8_t> sample{0x00U, 0x0AU, 0x7FU, 0xFFU};
  EXPECT_EQ(BytesToHex(sample), "000a7fff");

  std::vector<uint8_t> decoded;
  ASSERT_TRUE(HexToBytes("000A7fFF", decoded));
  EXPECT_EQ(decoded, sample);
  EXPECT_FALSE(HexToBytes("abc", decoded));
  EXPECT_FALSE(HexToBytes("0g", decoded));

  // Little-endian fixed-width register codecs.
  EXPECT_EQ(EncodeRegLe64(0x0102'0304'0506'0708ULL), "0807060504030201");
  EXPECT_EQ(EncodeRegLe32(0x1234'5678U), "78563412");

  uint64_t val64 = 0;
  ASSERT_TRUE(DecodeRegLe64("0807060504030201", val64));
  EXPECT_EQ(val64, 0x0102'0304'0506'0708ULL);
  EXPECT_FALSE(DecodeRegLe64("0807", val64));

  uint32_t val32 = 0;
  ASSERT_TRUE(DecodeRegLe32("78563412", val32));
  EXPECT_EQ(val32, 0x1234'5678U);
  EXPECT_FALSE(DecodeRegLe32("78", val32));

  // Big-endian hex integer parser with overflow rejection.
  uint64_t parsed = 0;
  ASSERT_TRUE(ParseHexU64("80000000", parsed));
  EXPECT_EQ(parsed, 0x8000'0000ULL);
  ASSERT_TRUE(ParseHexU64("ffffffffffffffff", parsed));
  EXPECT_EQ(parsed, ~uint64_t{0});
  EXPECT_FALSE(ParseHexU64("", parsed));
  EXPECT_FALSE(ParseHexU64("10000000000000000", parsed));
  EXPECT_FALSE(ParseHexU64("12xz", parsed));
}

TEST(GdbRspTest, IncrementalParserHandlesFragmentedPacketsInterruptsAndBadChecksums) {
  RspParser parser;

  // Feed fragmented bytes: ACK, split `$g#67`, standalone Ctrl-C (`0x03`),
  // stray noise + `$?#3f`, NACK, and a corrupted checksum packet `$OK#00`.
  parser.Feed(AsBytes("+$g"));
  parser.Feed(AsBytes("#67"));
  parser.Feed(AsBytes("\x03"));
  parser.Feed(AsBytes("noise$?#3f-$OK#00"));

  const auto e0 = parser.PopEvent();
  ASSERT_TRUE(e0.has_value());
  EXPECT_EQ(e0->kind, RspEventKind::ACK);

  const auto e1 = parser.PopEvent();
  ASSERT_TRUE(e1.has_value());
  EXPECT_EQ(e1->kind, RspEventKind::PACKET);
  EXPECT_EQ(e1->payload, "g");

  const auto e2 = parser.PopEvent();
  ASSERT_TRUE(e2.has_value());
  EXPECT_EQ(e2->kind, RspEventKind::INTERRUPT);

  const auto e3 = parser.PopEvent();
  ASSERT_TRUE(e3.has_value());
  EXPECT_EQ(e3->kind, RspEventKind::PACKET);
  EXPECT_EQ(e3->payload, "?");

  const auto e4 = parser.PopEvent();
  ASSERT_TRUE(e4.has_value());
  EXPECT_EQ(e4->kind, RspEventKind::NACK);

  const auto e5 = parser.PopEvent();
  ASSERT_TRUE(e5.has_value());
  EXPECT_EQ(e5->kind, RspEventKind::BAD_CHECKSUM);

  EXPECT_FALSE(parser.PopEvent().has_value());

  // Stray `$` mid-frame or during checksum restarts parsing cleanly for the subsequent valid frame.
  parser.Feed(AsBytes("$partial$OK#9a$bad#$OK#9a"));
  const auto e6 = parser.PopEvent();
  ASSERT_TRUE(e6.has_value());
  EXPECT_EQ(e6->kind, RspEventKind::PACKET);
  EXPECT_EQ(e6->payload, "OK");

  const auto e7 = parser.PopEvent();
  ASSERT_TRUE(e7.has_value());
  EXPECT_EQ(e7->kind, RspEventKind::BAD_CHECKSUM);

  const auto e8 = parser.PopEvent();
  ASSERT_TRUE(e8.has_value());
  EXPECT_EQ(e8->kind, RspEventKind::PACKET);
  EXPECT_EQ(e8->payload, "OK");
}

class MockGdbTarget : public prism::GdbTarget {
 public:
  struct HartRegs {
    std::array<uint64_t, 32> gpr{};
    std::array<uint64_t, 32> fpr{};
    uint64_t pc = 0x8000'0000ULL;
    uint64_t priv = 3ULL;
    std::unordered_map<uint16_t, uint64_t> csr_values;
    std::vector<uint8_t> mem;
    std::string extra_info;
  };

  explicit MockGdbTarget(prism::IsaConfig isa, uint32_t hart_count = 1U)
      : harts_(std::max<uint32_t>(1U, hart_count)), isa_(isa) {
    csrs_ = {
        {prism::csr::kFflags, "fflags"},   {prism::csr::kFrm, "frm"},
        {prism::csr::kFcsr, "fcsr"},       {prism::csr::kSatp, "satp"},
        {prism::csr::kMstatus, "mstatus"},
    };
    for (uint32_t h = 0U; h < harts_.size(); ++h) {
      harts_[h].csr_values[prism::csr::kSatp] = 0x8000'0000'0008'0001ULL + h;
      harts_[h].csr_values[prism::csr::kMstatus] = 0x0000'000A'0000'6000ULL;
      harts_[h].mem.resize(256, static_cast<uint8_t>(0x5AU + h));
      harts_[h].extra_info = "Hart " + std::to_string(h) + " (M)";
    }
  }

  std::unordered_map<std::string, std::string> BuildTargetXmlMap() const override {
    return prism::BuildGdbTargetXmlMap(isa_, csrs_);
  }

  uint32_t CoreRegCount() const noexcept override { return prism::kGdbRegCountCore; }

  size_t CoreRegByteSize(uint32_t /*regnum*/) const noexcept override { return 8U; }

  uint32_t CpuCount() const noexcept override { return static_cast<uint32_t>(harts_.size()); }

  std::string ThreadExtraInfo(uint32_t hart_id) const override {
    return (hart_id < harts_.size()) ? harts_[hart_id].extra_info : "";
  }

  bool ReadReg(uint32_t hart_id, uint32_t regnum, std::vector<uint8_t>& out) const override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    const HartRegs& h = harts_[hart_id];
    if (regnum < 32U) {
      return AppendLe64(h.gpr[regnum], out);
    }
    if (regnum == prism::kGdbRegPc) {
      return AppendLe64(h.pc, out);
    }
    if (regnum >= prism::kGdbRegFprBase && regnum < prism::kGdbRegFprBase + 32U &&
        isa_.Has(prism::IsaExt::F)) {
      const uint64_t val = h.fpr[regnum - prism::kGdbRegFprBase];
      return isa_.Has(prism::IsaExt::D) ? AppendLe64(val, out)
                                        : AppendLe32(static_cast<uint32_t>(val), out);
    }
    if (regnum == prism::kGdbRegPriv) {
      return AppendLe64(h.priv, out);
    }
    if (regnum > prism::kGdbRegCsrBase && regnum < prism::kGdbRegCsrBase + 4096U) {
      const auto it = h.csr_values.find(static_cast<uint16_t>(regnum - prism::kGdbRegCsrBase));
      if (it == h.csr_values.end()) {
        return false;
      }
      return AppendLe64(it->second, out);
    }
    return false;
  }

  bool WriteReg(uint32_t hart_id, uint32_t regnum, std::span<const uint8_t> data) override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    if (fail_write_reg_.has_value() && regnum == *fail_write_reg_) {
      return false;
    }
    HartRegs& h = harts_[hart_id];
    if (regnum == 0U) {
      return data.size() == 8U;  // `x0` writes are architectural no-ops.
    }
    if (regnum < 32U && data.size() == 8U) {
      h.gpr[regnum] = ReadLe64(data);
      return true;
    }
    if (regnum == prism::kGdbRegPc && data.size() == 8U) {
      h.pc = ReadLe64(data);
      return true;
    }
    if (regnum >= prism::kGdbRegFprBase && regnum < prism::kGdbRegFprBase + 32U &&
        isa_.Has(prism::IsaExt::F)) {
      if (isa_.Has(prism::IsaExt::D) && data.size() == 8U) {
        h.fpr[regnum - prism::kGdbRegFprBase] = ReadLe64(data);
        return true;
      }
      if (!isa_.Has(prism::IsaExt::D) && data.size() == 4U) {
        h.fpr[regnum - prism::kGdbRegFprBase] = 0xFFFF'FFFF'0000'0000ULL | ReadLe32(data);
        return true;
      }
      return false;
    }
    if (regnum == prism::kGdbRegPriv && data.size() == 8U) {
      h.priv = ReadLe64(data);
      return true;
    }
    if (regnum > prism::kGdbRegCsrBase && regnum < prism::kGdbRegCsrBase + 4096U &&
        data.size() == 8U) {
      const uint16_t addr = static_cast<uint16_t>(regnum - prism::kGdbRegCsrBase);
      if (!h.csr_values.contains(addr)) {
        return false;
      }
      h.csr_values[addr] = ReadLe64(data);
      return true;
    }
    return false;
  }

  bool ReadMemory(uint32_t hart_id, prism::Addr vaddr, size_t len,
                  std::vector<uint8_t>& out) const override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    const auto& mem = harts_[hart_id].mem;
    if (vaddr < 0x1000ULL || (vaddr - 0x1000ULL) + len > mem.size()) {
      return false;
    }
    const size_t off = static_cast<size_t>(vaddr - 0x1000ULL);
    out.assign(mem.begin() + static_cast<std::ptrdiff_t>(off),
               mem.begin() + static_cast<std::ptrdiff_t>(off + len));
    return true;
  }

  bool WriteMemory(uint32_t hart_id, prism::Addr vaddr, std::span<const uint8_t> data) override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    auto& mem = harts_[hart_id].mem;
    if (vaddr < 0x1000ULL || (vaddr - 0x1000ULL) + data.size() > mem.size()) {
      return false;
    }
    const size_t off = static_cast<size_t>(vaddr - 0x1000ULL);
    std::memcpy(mem.data() + off, data.data(), data.size());
    return true;
  }

  bool AddBreakpoint(prism::Addr vaddr, bool is_hw) override {
    (is_hw ? hw_bps_ : sw_bps_).insert(vaddr);
    return true;
  }

  bool RemoveBreakpoint(prism::Addr vaddr, bool is_hw) override {
    (is_hw ? hw_bps_ : sw_bps_).erase(vaddr);
    return true;
  }

  bool AddWatchpoint(prism::Addr vaddr, uint64_t len, prism::WatchpointType type) override {
    const prism::Watchpoint wp{.addr = vaddr, .len = len, .type = type};
    if (std::find(watchpoints_.begin(), watchpoints_.end(), wp) == watchpoints_.end()) {
      watchpoints_.push_back(wp);
    }
    return true;
  }

  bool RemoveWatchpoint(prism::Addr vaddr, uint64_t len, prism::WatchpointType type) override {
    const prism::Watchpoint wp{.addr = vaddr, .len = len, .type = type};
    const auto it = std::find(watchpoints_.begin(), watchpoints_.end(), wp);
    if (it != watchpoints_.end()) {
      watchpoints_.erase(it);
    }
    return true;
  }

  void ClearAllBreakpoints() override {
    sw_bps_.clear();
    hw_bps_.clear();
    watchpoints_.clear();
  }

  std::vector<HartRegs> harts_;
  std::array<uint64_t, 32>& gpr_ = harts_[0].gpr;
  std::array<uint64_t, 32>& fpr_ = harts_[0].fpr;
  uint64_t& pc_ = harts_[0].pc;
  uint64_t& priv_ = harts_[0].priv;
  std::unordered_map<uint16_t, uint64_t>& csr_values_ = harts_[0].csr_values;
  std::vector<uint8_t>& mem_ = harts_[0].mem;
  std::unordered_set<prism::Addr> sw_bps_;
  std::unordered_set<prism::Addr> hw_bps_;
  std::vector<prism::Watchpoint> watchpoints_;
  std::optional<uint32_t> fail_write_reg_;

  void AddExtraCsr(uint16_t addr, const char* name) { csrs_.push_back({addr, name}); }

 private:
  static bool AppendLe64(uint64_t v, std::vector<uint8_t>& out) {
    out.resize(8U);
    for (size_t i = 0; i < 8U; ++i) {
      out[i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFULL);
    }
    return true;
  }

  static bool AppendLe32(uint32_t v, std::vector<uint8_t>& out) {
    out.resize(4U);
    for (size_t i = 0; i < 4U; ++i) {
      out[i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFU);
    }
    return true;
  }

  static uint64_t ReadLe64(std::span<const uint8_t> d) {
    uint64_t v = 0;
    for (size_t i = 0; i < 8U; ++i) {
      v |= static_cast<uint64_t>(d[i]) << (i * 8U);
    }
    return v;
  }

  static uint32_t ReadLe32(std::span<const uint8_t> d) {
    uint32_t v = 0;
    for (size_t i = 0; i < 4U; ++i) {
      v |= static_cast<uint32_t>(d[i]) << (i * 8U);
    }
    return v;
  }

  prism::IsaConfig isa_;
  std::vector<prism::GdbCsrEntry> csrs_;
};

TEST(GdbStubTest, ProtocolDispatchCoversXmlRegsMemoryBreakpointsAndControl) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  target.gpr_[10] = 0x1122'3344'5566'7788ULL;
  target.fpr_[0] = 0x3FF0'0000'0000'0000ULL;

  // Create a stub without binding a socket (unit-test protocol mode).
  auto stub = prism::GdbStub::CreateForTest(target);
  ASSERT_NE(stub, nullptr);

  prism::GdbAction action = prism::GdbAction::NONE;

  // Handshake, thread queries, and no-ack mode.
  const std::string supported = stub->HandlePacketForTest(
      "qSupported:multiprocess+;swbreak+;hwbreak+", prism::GdbStopReason::TRAP, action);
  EXPECT_NE(supported.find("qXfer:features:read+"), std::string::npos);
  EXPECT_NE(supported.find("QStartNoAckMode+"), std::string::npos);
  EXPECT_NE(supported.find("vContSupported+"), std::string::npos);
  EXPECT_EQ(stub->HandlePacketForTest("QStartNoAckMode", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("qAttached", prism::GdbStopReason::TRAP, action), "1");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, action), "QC01");
  EXPECT_EQ(stub->HandlePacketForTest("qfThreadInfo", prism::GdbStopReason::TRAP, action), "m01");
  EXPECT_EQ(stub->HandlePacketForTest("qsThreadInfo", prism::GdbStopReason::TRAP, action), "l");
  EXPECT_EQ(stub->HandlePacketForTest("Hg0", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Hc-1", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::SW_BREAK, action),
            "T05swbreak:;thread:01;");

  // XML target description pagination (`m` -> `l`) and annex coverage.
  const std::string page0 = stub->HandlePacketForTest("qXfer:features:read:target.xml:0,40",
                                                      prism::GdbStopReason::TRAP, action);
  ASSERT_FALSE(page0.empty());
  EXPECT_EQ(page0[0], 'm');
  const std::string full_target = stub->HandlePacketForTest("qXfer:features:read:target.xml:0,1000",
                                                            prism::GdbStopReason::TRAP, action);
  ASSERT_FALSE(full_target.empty());
  EXPECT_EQ(full_target[0], 'l');
  EXPECT_NE(full_target.find("riscv:rv64"), std::string::npos);
  EXPECT_NE(full_target.find("riscv-64bit-fpu.xml"), std::string::npos);

  const std::string csr_xml = stub->HandlePacketForTest(
      "qXfer:features:read:riscv-64bit-csr.xml:0,2000", prism::GdbStopReason::TRAP, action);
  EXPECT_NE(csr_xml.find("name=\"satp\""), std::string::npos);
  EXPECT_EQ(stub->HandlePacketForTest("qXfer:features:read:unknown.xml:0,100",
                                      prism::GdbStopReason::TRAP, action),
            "E00");

  // `g` / `G` (33 * 8 = 264 bytes = 528 hex chars) and `p` / `P` (GPR, PC, FPR, priv, CSR).
  const std::string g_reply = stub->HandlePacketForTest("g", prism::GdbStopReason::TRAP, action);
  EXPECT_EQ(g_reply.size(), 33U * 16U);
  EXPECT_EQ(g_reply.substr(10U * 16U, 16U), EncodeRegLe64(0x1122'3344'5566'7788ULL));
  EXPECT_EQ(g_reply.substr(32U * 16U, 16U), EncodeRegLe64(0x8000'0000ULL));
  EXPECT_EQ(stub->HandlePacketForTest("G" + g_reply + "00", prism::GdbStopReason::TRAP, action),
            "E01");  // Oversized `G` payload rejected.

  EXPECT_EQ(stub->HandlePacketForTest("p20", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(0x8000'0000ULL));
  EXPECT_EQ(stub->HandlePacketForTest("p21", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(0x3FF0'0000'0000'0000ULL));
  EXPECT_EQ(stub->HandlePacketForTest("p41", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(3ULL));
  EXPECT_EQ(stub->HandlePacketForTest("P20=" + EncodeRegLe64(0x8000'0100ULL),
                                      prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(target.pc_, 0x8000'0100ULL);

  // CSR `satp` (`0x180`) sits at `65 + 0x180 = 0x1C1`.
  EXPECT_EQ(stub->HandlePacketForTest("p1c1", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(0x8000'0000'0008'0001ULL));
  EXPECT_EQ(stub->HandlePacketForTest("P1c1=" + EncodeRegLe64(0x8000'0000'0008'0009ULL),
                                      prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(target.csr_values_[prism::csr::kSatp], 0x8000'0000'0008'0009ULL);

  // Memory read/write (`m`, `M`, `X`), max packet size guard, and unmapped fault (`E14`).
  EXPECT_EQ(stub->HandlePacketForTest("M1000,4:deadbeef", prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(stub->HandlePacketForTest("m1000,4", prism::GdbStopReason::TRAP, action), "deadbeef");
  EXPECT_EQ(stub->HandlePacketForTest("m1000,7ff", prism::GdbStopReason::TRAP, action), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("m5000,4", prism::GdbStopReason::TRAP, action), "E14");

  // Breakpoints (`Z0`/`z0`, `Z1`/`z1`), watchpoints (`Z2`/`z2`), and unknown `Z5`.
  EXPECT_EQ(stub->HandlePacketForTest("Z0,80000040,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.sw_bps_.contains(0x8000'0040ULL));
  EXPECT_EQ(stub->HandlePacketForTest("Z1,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.hw_bps_.contains(0x8000'0080ULL));
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(target.watchpoints_.size(), 1U);
  EXPECT_EQ(stub->HandlePacketForTest("z2,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.watchpoints_.empty());
  EXPECT_EQ(stub->HandlePacketForTest("Z5,80000080,4", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(stub->HandlePacketForTest("z0,80000040,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_FALSE(target.sw_bps_.contains(0x8000'0040ULL));

  // Execution control (`vCont?`, `vCont;s`, `c<addr>`, `D`, `k`) and unknown command.
  EXPECT_EQ(stub->HandlePacketForTest("vCont?", prism::GdbStopReason::TRAP, action),
            "vCont;c;C;s;S");
  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("vCont;s:01", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(action, prism::GdbAction::STEP);

  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("c80000200", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(action, prism::GdbAction::CONTINUE);
  EXPECT_EQ(target.pc_, 0x8000'0200ULL);

  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("D", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(action, prism::GdbAction::DETACH);
  EXPECT_TRUE(target.hw_bps_.empty());

  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("k", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(action, prism::GdbAction::KILL);

  EXPECT_EQ(stub->HandlePacketForTest("qUnknownVendorCmd", prism::GdbStopReason::TRAP, action), "");
}

TEST(GdbStubTest, TcpLoopbackHandlesNoAckCtrlCAndReconnect) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  if (!stub_res.IsOk()) {
    GTEST_SKIP() << "Loopback socket bind unavailable in current environment: "
                 << stub_res.GetStatus().Message();
  }
  auto stub = std::move(stub_res).Value();
  ASSERT_GT(stub->BoundPort(), 0U);

  auto connect_client = [](uint16_t port) -> int {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      return -1;
    }
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return -1;
    }
    return fd;
  };

  // Client 1: connect, negotiate `QStartNoAckMode`, send `c`, then send async `0x03` (`Ctrl-C`).
  const int c1 = connect_client(stub->BoundPort());
  ASSERT_GE(c1, 0);

  const std::string req_noack = EncodePacket("QStartNoAckMode");
  const std::string req_cont = EncodePacket("c");
  ASSERT_EQ(::send(c1, req_noack.data(), req_noack.size(), 0),
            static_cast<ssize_t>(req_noack.size()));
  ASSERT_EQ(::send(c1, req_cont.data(), req_cont.size(), 0), static_cast<ssize_t>(req_cont.size()));

  const prism::GdbAction a1 =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0U, 0, []() { return false; }).action;
  EXPECT_EQ(a1, prism::GdbAction::CONTINUE);
  EXPECT_TRUE(stub->HasClient());

  // Send async Ctrl-C (`0x03`) and verify `PollRunning()` detects it promptly.
  const uint8_t ctrl_c = 0x03U;
  ASSERT_EQ(::send(c1, &ctrl_c, 1, 0), 1);

  EXPECT_TRUE(prism::test::WaitUntil([&]() { return stub->PollRunning(); }));

  // Drop client 1 abruptly and verify a second client can reconnect cleanly.
  ::close(c1);
  EXPECT_TRUE(prism::test::WaitUntil([&]() {
    (void)stub->PollRunning();
    return !stub->HasClient();
  }));

  const int c2 = connect_client(stub->BoundPort());
  ASSERT_GE(c2, 0);
  const std::string req_kill = EncodePacket("k");
  ASSERT_EQ(::send(c2, req_kill.data(), req_kill.size(), 0), static_cast<ssize_t>(req_kill.size()));
  const prism::GdbAction a2 =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0U, 0, []() { return false; }).action;
  EXPECT_EQ(a2, prism::GdbAction::KILL);
  ::close(c2);
}

TEST(GdbStubTest, SocketsHaveCloseOnExecAndNonBlockingSet) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  if (!stub_res.IsOk()) {
    GTEST_SKIP() << "Loopback socket bind unavailable in current environment: "
                 << stub_res.GetStatus().Message();
  }
  auto stub = std::move(stub_res).Value();

  // 1. Listening socket must carry both `FD_CLOEXEC` and `O_NONBLOCK`.
  const int listen_fd = stub->PollFd();
  ASSERT_GE(listen_fd, 0);
  const int listen_fd_flags = ::fcntl(listen_fd, F_GETFD, 0);
  ASSERT_GE(listen_fd_flags, 0);
  EXPECT_NE(listen_fd_flags & FD_CLOEXEC, 0);
  const int listen_fl_flags = ::fcntl(listen_fd, F_GETFL, 0);
  ASSERT_GE(listen_fl_flags, 0);
  EXPECT_NE(listen_fl_flags & O_NONBLOCK, 0);

  // 2. Accepted client socket must also carry both `FD_CLOEXEC` and `O_NONBLOCK`.
  const int client = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(client, 0);
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(stub->BoundPort());
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(client, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    (void)stub->PollRunning();
    return stub->HasClient();
  }));

  const int accepted_fd = stub->PollFd();
  ASSERT_GE(accepted_fd, 0);
  ASSERT_NE(accepted_fd, listen_fd);
  const int accepted_fd_flags = ::fcntl(accepted_fd, F_GETFD, 0);
  ASSERT_GE(accepted_fd_flags, 0);
  EXPECT_NE(accepted_fd_flags & FD_CLOEXEC, 0);
  const int accepted_fl_flags = ::fcntl(accepted_fd, F_GETFL, 0);
  ASSERT_GE(accepted_fl_flags, 0);
  EXPECT_NE(accepted_fl_flags & O_NONBLOCK, 0);

  ::close(client);
}

TEST(GdbStubTest, PipelinedContinueAndCtrlCAndAckModeBadChecksumNack) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  ASSERT_TRUE(stub_res.IsOk()) << stub_res.GetStatus().Message();
  auto stub = std::move(stub_res).Value();

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(stub->BoundPort());
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);

  // 1. In default ACK mode, a bad checksum (`$?#00`) must receive `-`, then valid
  //    `$?#3f` receives `+` followed by `$T05thread:01;#...`, and pipelined `$c#63\x03`
  //    in the exact same buffer must still trigger `PollRunning() == true`.
  const std::string wire = "$?#00" + EncodePacket("?") + EncodePacket("c") + std::string("\x03", 1);
  ASSERT_EQ(::send(fd, wire.data(), wire.size(), 0), static_cast<ssize_t>(wire.size()));

  const prism::GdbAction act =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0U, 0, []() { return false; }).action;
  EXPECT_EQ(act, prism::GdbAction::CONTINUE);
  EXPECT_TRUE(stub->HasPendingEvents());

  // Read stub responses and verify `-` NACK preceded `+` ACK and stop reply.
  std::string recv_buf;
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  while (::poll(&pfd, 1, 50) > 0) {
    char tmp[256];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) {
      break;
    }
    recv_buf.append(tmp, static_cast<size_t>(n));
  }
  ASSERT_GE(recv_buf.size(), 2U);
  EXPECT_EQ(recv_buf[0], '-');
  EXPECT_EQ(recv_buf[1], '+');
  EXPECT_NE(recv_buf.find("$T05thread:01;#"), std::string::npos);

  // 2. Without sending any further bytes on the socket, `PollRunning()` must detect
  //    the already-buffered `0x03` from the pipelined `$c#63\x03` read!
  EXPECT_TRUE(stub->PollRunning());
  ::close(fd);
}

TEST(GdbStubTest, ConcurrentPollFdAndHasClientWithAcceptCloseIsRaceFree) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  if (!stub_res.IsOk()) {
    GTEST_SKIP() << "Loopback socket bind unavailable in current environment: "
                 << stub_res.GetStatus().Message();
  }
  auto stub = std::move(stub_res).Value();
  const uint16_t port = stub->BoundPort();
  ASSERT_GT(port, 0U);

  std::atomic<bool> done{false};
  std::atomic<bool> saw_invalid_fd{false};
  std::thread reader([&]() {
    while (!done.load(std::memory_order_acquire)) {
      if (stub->PollFd() < 0) {
        saw_invalid_fd.store(true, std::memory_order_relaxed);
      }
      (void)stub->HasClient();
    }
  });

  for (int iter = 0; iter < 50; ++iter) {
    const int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(cfd, 0);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::connect(cfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);

    ASSERT_TRUE(prism::test::WaitUntil([&]() { return stub->PollRunning(); }));
    EXPECT_TRUE(stub->HasClient());

    ::close(cfd);
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      (void)stub->PollRunning();
      return !stub->HasClient();
    }));
  }

  done.store(true, std::memory_order_release);
  reader.join();
  EXPECT_FALSE(saw_invalid_fd.load(std::memory_order_relaxed));
}

// -----------------------------------------------------------------------------
// In-Process Machine + GdbStub Loopback Tests (JIT & IR_INTERP)
// -----------------------------------------------------------------------------

namespace {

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

// Tiny synchronous RSP test client talking over loopback TCP.
class TestRspClient {
 public:
  explicit TestRspClient(uint16_t port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) {
      return;
    }
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  ~TestRspClient() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

  bool Connected() const noexcept { return fd_ >= 0; }

  bool SendRaw(std::string_view data) {
    size_t sent = 0;
    while (sent < data.size()) {
      const ssize_t n = ::send(fd_, data.data() + sent, data.size() - sent, 0);
      if (n <= 0) {
        return false;
      }
      sent += static_cast<size_t>(n);
    }
    return true;
  }

  bool SendPacket(std::string_view payload) { return SendRaw(EncodePacket(payload)); }

  // Generous 5-second default timeout preserves reliability under TSan/ASan runs.
  bool RecvPacket(std::string& out_payload, int timeout_ms = 5000) {
    for (;;) {
      while (const auto ev = parser_.PopEvent()) {
        if (ev->kind == RspEventKind::PACKET) {
          out_payload = ev->payload;
          return true;
        }
      }
      struct pollfd pfd{};
      pfd.fd = fd_;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1, timeout_ms) <= 0) {
        return false;
      }
      uint8_t buf[512];
      const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
      if (n <= 0) {
        return false;
      }
      parser_.Feed({buf, static_cast<size_t>(n)});
    }
  }

  bool Exchange(std::string_view payload, std::string& out_reply, int timeout_ms = 5000) {
    return SendPacket(payload) && RecvPacket(out_reply, timeout_ms);
  }

 private:
  int fd_ = -1;
  RspParser parser_;
};

}  // namespace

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

TEST(GdbRspTest, OversizedPacketEmitsBadChecksumAndSwallowsRemainder) {
  RspParser parser;

  // Exceed `kMaxPacketBytes` and embed stray `+`, `0x03`, and `-` bytes in the tail
  // before the frame terminator `#00`, followed by a valid `$g#67` packet.
  std::string stream;
  stream.reserve(RspParser::kMaxPacketBytes + 64U);
  stream.push_back('$');
  stream.append(RspParser::kMaxPacketBytes + 16U, 'a');
  stream.append("+\x03-#00$g#67");

  parser.Feed(
      std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(stream.data()), stream.size()));

  // Must report a single `BAD_CHECKSUM` for the oversized frame without parsing
  // trailing body bytes (`+`, `0x03`, `-`) as stray events, then yield `"g"`.
  const auto e1 = parser.PopEvent();
  ASSERT_TRUE(e1.has_value());
  EXPECT_EQ(e1->kind, RspEventKind::BAD_CHECKSUM);

  const auto e2 = parser.PopEvent();
  ASSERT_TRUE(e2.has_value());
  EXPECT_EQ(e2->kind, RspEventKind::PACKET);
  EXPECT_EQ(e2->payload, "g");

  EXPECT_FALSE(parser.PopEvent().has_value());
}

TEST(GdbStubTest, XferFeaturesRespectsEscapedLengthBoundAndPacketSize) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);

  // Add enough CSR entries (including escapable `#`/`$` chars) to exceed the
  // 4096-byte advertised `PacketSize` and exercise binary-escape expansion.
  target.AddExtraCsr(0x101U, "csr#$special");
  for (uint16_t i = 0; i < 90U; ++i) {
    target.AddExtraCsr(static_cast<uint16_t>(0x800U + i), "long_csr_entry_name");
  }

  auto stub = prism::GdbStub::CreateForTest(target);
  prism::GdbAction action = prism::GdbAction::NONE;

  // Verify small chunk lengths (including `0`, `16`) and oversized requests
  // (`0x2000` > `PacketSize=4096`) never exceed the wire payload bound (`4092`).
  const std::string zero_len = stub->HandlePacketForTest("qXfer:features:read:target.xml:0,0",
                                                         prism::GdbStopReason::TRAP, action);
  EXPECT_EQ(zero_len, "m");

  const std::string big_req = stub->HandlePacketForTest(
      "qXfer:features:read:riscv-64bit-csr.xml:0,2000", prism::GdbStopReason::TRAP, action);
  ASSERT_FALSE(big_req.empty());
  EXPECT_LE(big_req.size(), 4092U);
  EXPECT_EQ(big_req[0], 'm');

  // Paginate the entire `riscv-64bit-csr.xml` in 16-byte slices and verify every
  // escaped chunk stays within `1 + 16` bytes and reassembles losslessly.
  std::string reassembled;
  uint64_t offset = 0;
  for (int iter = 0; iter < 2048; ++iter) {
    const std::string req = fmt::format("qXfer:features:read:riscv-64bit-csr.xml:{:x},10", offset);
    const std::string reply = stub->HandlePacketForTest(req, prism::GdbStopReason::TRAP, action);
    ASSERT_FALSE(reply.empty());
    ASSERT_TRUE(reply[0] == 'm' || reply[0] == 'l');
    EXPECT_LE(reply.size(), 1U + 16U);

    std::string unescaped;
    ASSERT_TRUE(prism::gdb::UnescapeBinary(std::string_view(reply).substr(1U), unescaped));
    ASSERT_FALSE(unescaped.empty());
    reassembled.append(unescaped);
    offset += unescaped.size();
    if (reply[0] == 'l') {
      break;
    }
  }

  EXPECT_NE(reassembled.find("csr#$special"), std::string::npos);
  EXPECT_NE(reassembled.find("</feature>"), std::string::npos);
}

TEST(GdbStubTest, WriteAllRegsRollsBackOnMidLoopFailure) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub = prism::GdbStub::CreateForTest(target);

  // Seed distinctive initial values for `x1..x12` and `pc`.
  prism::GdbAction action = prism::GdbAction::NONE;
  for (uint32_t r = 1U; r <= 12U; ++r) {
    const std::string pkt = fmt::format("P{:x}={}", r, EncodeRegLe64(0x1000ULL + r));
    ASSERT_EQ(stub->HandlePacketForTest(pkt, prism::GdbStopReason::TRAP, action), "OK");
  }
  ASSERT_EQ(stub->HandlePacketForTest("P20=" + EncodeRegLe64(0x8000'1234ULL),
                                      prism::GdbStopReason::TRAP, action),
            "OK");

  // Inject a write failure at register 10 and send a `G` packet modifying all 33 regs.
  target.fail_write_reg_ = 10U;
  std::string g_write = "G";
  for (uint32_t r = 0U; r < 33U; ++r) {
    g_write.append(EncodeRegLe64(0xDEAD'0000ULL + r));
  }

  EXPECT_EQ(stub->HandlePacketForTest(g_write, prism::GdbStopReason::TRAP, action), "E01");

  // Registers `x1..x9` written before the failure at `x10` must be rolled back!
  for (uint32_t r = 1U; r <= 12U; ++r) {
    EXPECT_EQ(target.gpr_[r], 0x1000ULL + r) << "Register x" << r << " was not rolled back";
  }
  EXPECT_EQ(target.pc_, 0x8000'1234ULL);
}

TEST(GdbStubTest, MultiHartThreadQueriesSelectionVContAndStopReplies) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa, /*hart_count=*/3U);
  target.harts_[0].gpr[10] = 0x1000'0000'0000'0001ULL;
  target.harts_[1].gpr[10] = 0x2000'0000'0000'0002ULL;
  target.harts_[2].gpr[10] = 0x3000'0000'0000'0003ULL;
  target.harts_[1].pc = 0x8000'2222ULL;
  target.harts_[2].pc = 0x8000'3333ULL;
  target.harts_[1].extra_info = "Hart 1 (S, WFI)";

  auto stub = prism::GdbStub::CreateForTest(target);
  ASSERT_NE(stub, nullptr);

  prism::GdbResumeRequest req{};

  // 1. Thread enumeration, thread-alive queries, and `qThreadExtraInfo`.
  EXPECT_EQ(stub->HandlePacketForTest("qfThreadInfo", prism::GdbStopReason::TRAP, req, 0U),
            "m01,02,03");
  EXPECT_EQ(stub->HandlePacketForTest("qsThreadInfo", prism::GdbStopReason::TRAP, req, 0U), "l");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, req, 0U), "QC01");

  EXPECT_EQ(stub->HandlePacketForTest("T01", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("T2", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("T03", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("T04", prism::GdbStopReason::TRAP, req, 0U), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("T0", prism::GdbStopReason::TRAP, req, 0U), "E01");

  const std::string extra_hex =
      stub->HandlePacketForTest("qThreadExtraInfo,2", prism::GdbStopReason::TRAP, req, 0U);
  std::vector<uint8_t> extra_bytes;
  ASSERT_TRUE(HexToBytes(extra_hex, extra_bytes));
  EXPECT_EQ(std::string(extra_bytes.begin(), extra_bytes.end()), "Hart 1 (S, WFI)");
  EXPECT_EQ(stub->HandlePacketForTest("qThreadExtraInfo,9", prism::GdbStopReason::TRAP, req, 0U),
            "E01");

  // 2. Thread-tagged stop replies on multi-hart targets (including `T02thread:..;`).
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::SW_BREAK, req, 1U),
            "T05swbreak:;thread:02;");
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::HW_BREAK, req, 2U),
            "T05hwbreak:;thread:03;");
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::INTERRUPT, req, 2U),
            "T02thread:03;");

  // 3. `Hg<tid>` routes register & memory reads/writes independently per hart.
  EXPECT_EQ(stub->HandlePacketForTest("Hg2", prism::GdbStopReason::TRAP, req, 1U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, req, 1U), "QC02");
  EXPECT_EQ(stub->HandlePacketForTest("pa", prism::GdbStopReason::TRAP, req, 1U),
            EncodeRegLe64(0x2000'0000'0000'0002ULL));
  EXPECT_EQ(stub->HandlePacketForTest("p20", prism::GdbStopReason::TRAP, req, 1U),
            EncodeRegLe64(0x8000'2222ULL));
  EXPECT_EQ(stub->HandlePacketForTest("m1000,2", prism::GdbStopReason::TRAP, req, 1U), "5b5b");

  // Mutating Hart 2 (`tid = 3`) leaves Hart 0 and Hart 1 untouched.
  EXPECT_EQ(stub->HandlePacketForTest("Hg03", prism::GdbStopReason::TRAP, req, 1U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Pa=" + EncodeRegLe64(0xCAFE'BABEULL),
                                      prism::GdbStopReason::TRAP, req, 1U),
            "OK");
  EXPECT_EQ(target.harts_[2].gpr[10], 0xCAFE'BABEULL);
  EXPECT_EQ(target.harts_[1].gpr[10], 0x2000'0000'0000'0002ULL);
  EXPECT_EQ(target.harts_[0].gpr[10], 0x1000'0000'0000'0001ULL);

  // Wildcard `Hg0` resets general selection back to `stop_hart`; out-of-range fails.
  EXPECT_EQ(stub->HandlePacketForTest("Hg0", prism::GdbStopReason::TRAP, req, 1U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, req, 1U), "QC02");
  EXPECT_EQ(stub->HandlePacketForTest("Hg4", prism::GdbStopReason::TRAP, req, 1U), "E01");

  // 4. `Hc<tid>` + legacy `s` and multi-clause `vCont` target selection.
  EXPECT_EQ(stub->HandlePacketForTest("Hc3", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("s", prism::GdbStopReason::TRAP, req, 0U), "");
  EXPECT_EQ(req.action, prism::GdbAction::STEP);
  EXPECT_EQ(req.target_cpu, 2U);

  // GNU GDB default `stepi` on Thread 2 sends `vCont;s:2;c` -> must step Hart 1.
  EXPECT_EQ(stub->HandlePacketForTest("vCont;s:2;c", prism::GdbStopReason::TRAP, req, 0U), "");
  EXPECT_EQ(req.action, prism::GdbAction::STEP);
  EXPECT_EQ(req.target_cpu, 1U);

  EXPECT_EQ(stub->HandlePacketForTest("vCont;c:1;s:3", prism::GdbStopReason::TRAP, req, 0U), "");
  EXPECT_EQ(req.action, prism::GdbAction::STEP);
  EXPECT_EQ(req.target_cpu, 2U);

  EXPECT_EQ(stub->HandlePacketForTest("vCont;c", prism::GdbStopReason::TRAP, req, 1U), "");
  EXPECT_EQ(req.action, prism::GdbAction::CONTINUE);
  EXPECT_EQ(req.target_cpu, 1U);

  // Reject invalid `vCont` thread IDs and malformed signal clauses.
  EXPECT_EQ(stub->HandlePacketForTest("vCont;s:4;c", prism::GdbStopReason::TRAP, req, 0U), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("vCont;Szz:1", prism::GdbStopReason::TRAP, req, 0U), "E01");
}

TEST(GdbStubTest, WatchpointProtocolDispatchAndStopReplies) {
  const auto isa = prism::IsaConfig::Parse("rv64gc").Value();
  MockGdbTarget target(isa, /*hart_count=*/2U);
  auto stub = prism::GdbStub::CreateForTest(target);

  prism::GdbResumeRequest req{};
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80001000,8", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Z3,80002000,4", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Z4,80003000,10;X1,0", prism::GdbStopReason::TRAP, req),
            "OK");
  EXPECT_EQ(target.watchpoints_.size(), 3U);
  EXPECT_EQ(target.watchpoints_[0].type, prism::WatchpointType::WRITE);
  EXPECT_EQ(target.watchpoints_[1].type, prism::WatchpointType::READ);
  EXPECT_EQ(target.watchpoints_[2].type, prism::WatchpointType::ACCESS);
  EXPECT_EQ(target.watchpoints_[2].len, 0x10ULL);

  // Zero-length or malformed watchpoints are rejected with `E01`; unknown type returns `""`.
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80001000,0", prism::GdbStopReason::TRAP, req), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("Z2,zzzz,4", prism::GdbStopReason::TRAP, req), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("Z5,80001000,4", prism::GdbStopReason::TRAP, req), "");

  // Stop-reply formatting for `WATCH_WRITE`, `WATCH_READ`, `WATCH_ACCESS` on Thread 2.
  EXPECT_EQ(
      stub->HandlePacketForTest("?", prism::GdbStopReason::WATCH_WRITE, req, 1U, 0x8000'1004ULL),
      "T05watch:80001004;thread:02;");
  EXPECT_EQ(
      stub->HandlePacketForTest("?", prism::GdbStopReason::WATCH_READ, req, 0U, 0x8000'2000ULL),
      "T05rwatch:80002000;thread:01;");
  EXPECT_EQ(
      stub->HandlePacketForTest("?", prism::GdbStopReason::WATCH_ACCESS, req, 1U, 0x8000'3008ULL),
      "T05awatch:80003008;thread:02;");

  EXPECT_EQ(stub->HandlePacketForTest("z2,80001000,8", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("z3,80002000,4", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("z4,80003000,10", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_TRUE(target.watchpoints_.empty());
}

// Ensures GDB test runner threads are cleanly stopped/joined and temporary
// ELF files removed even if an early `ASSERT_*` aborts the test body.
struct ScopedGdbTestRunner {
  TestRspClient& client;
  std::thread& runner;
  const std::string& elf_path;
  bool joined = false;

  void Join() {
    if (!joined && runner.joinable()) {
      runner.join();
      joined = true;
    }
  }

  ~ScopedGdbTestRunner() {
    if (!joined) {
      if (client.Connected()) {
        (void)client.SendRaw("\x03");
        std::string drain;
        (void)client.RecvPacket(drain, 200);
        (void)client.SendPacket("k");
      }
      if (runner.joinable()) {
        runner.join();
      }
    }
    std::filesystem::remove(elf_path);
  }
};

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

TEST(GdbWatchpointTest, WatchpointSetsDebugExitPendingWithoutTouchingTrapOrReservation) {
  constexpr prism::Addr kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 64ULL * 1024ULL;
  constexpr prism::Addr kWatchedAddr = kDramBase + 0x2000ULL;
  constexpr prism::Addr kTestPc = kDramBase + 0x100ULL;
  const prism::TrapCause kSentinelTrap =
      prism::TrapCause::Exception(prism::ExceptionCode::ILLEGAL_INSTRUCTION, 0xCAFE'BABEULL);

  const auto isa = prism::IsaConfig::Parse("rv64gc_zicboz").Value();
  prism::AddressSpace bus(kDramBase, kDramSize);
  prism::SoftTlb tlb;
  prism::Mmu mmu(bus, tlb);
  prism::CsrBank csrs(isa);

  ASSERT_TRUE(bus.WritePhys(kWatchedAddr, 8U, 0x1122'3344'5566'7788ULL));

  const std::vector<prism::Watchpoint> watchpoints = {
      prism::Watchpoint{.addr = kWatchedAddr, .len = 8ULL, .type = prism::WatchpointType::ACCESS},
  };
  mmu.SetWatchpoints(&watchpoints);

  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &bus;
  env.gdb_watchpoints = &watchpoints;

  auto reset_cpu = [&]() {
    prism::CpuState cpu{};
    cpu.priv = prism::PrivMode::MACHINE;
    cpu.pc = kTestPc;
    cpu.instret = 100ULL;
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.trap_pending = false;
    cpu.debug_exit_pending = false;
    cpu.pending_trap = kSentinelTrap;
    cpu.reservation_valid = true;
    cpu.reservation_paddr = kDramBase + 0x3000ULL;
    cpu.reservation_value = 0xABCDULL;
    cpu.reservation_size = 8U;
    return cpu;
  };

  auto expect_watch_state = [&](const prism::CpuState& cpu, uint64_t expected_instret) {
    EXPECT_TRUE(cpu.debug_exit_pending);
    EXPECT_TRUE(cpu.HasPendingExit());
    EXPECT_FALSE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.is_interrupt, kSentinelTrap.is_interrupt);
    EXPECT_EQ(cpu.pending_trap.code, kSentinelTrap.code);
    EXPECT_EQ(cpu.pending_trap.tval, kSentinelTrap.tval);
    EXPECT_TRUE(cpu.reservation_valid);
    EXPECT_EQ(cpu.reservation_paddr, kDramBase + 0x3000ULL);
    EXPECT_EQ(cpu.reservation_value, 0xABCDULL);
    EXPECT_EQ(cpu.reservation_size, 8U);
    EXPECT_EQ(cpu.pc, kTestPc);
    EXPECT_EQ(cpu.instret, expected_instret);
    EXPECT_EQ(env.gdb_watch_info.type, prism::WatchpointType::ACCESS);
    EXPECT_EQ(env.gdb_watch_info.addr, kWatchedAddr);
  };

  // 1. Direct `HelperLoadSlow` watchpoint hit.
  {
    prism::CpuState cpu = reset_cpu();
    (void)prism::HelperLoadSlow(&cpu, kWatchedAddr, prism::PackMemArg(prism::MemWidth::U64, 3U),
                                kTestPc, 0ULL);
    expect_watch_state(cpu, 103ULL);
  }

  // 2. Direct `HelperStoreSlow` watchpoint hit (pre-access: DRAM untouched).
  {
    prism::CpuState cpu = reset_cpu();
    (void)prism::HelperStoreSlow(&cpu, kWatchedAddr, 0xDEAD'BEEF'0000'1111ULL,
                                 prism::PackMemArg(prism::MemWidth::U64, 5U), kTestPc);
    expect_watch_state(cpu, 105ULL);
    uint64_t mem_after = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(kWatchedAddr, 8U, mem_after));
    EXPECT_EQ(mem_after, 0x1122'3344'5566'7788ULL);
  }

  // 3. `RunIrBlock` with `SharedIrRuntimeHooks`-equivalent hooks (`!cpu.HasPendingExit()`):
  //    verify BOTH outer and inner abort guards in `GUEST_LOAD`, `GUEST_STORE`,
  //    `CBO_ZERO`, and `CALL_HELPER` never re-set `cpu.trap_pending = true` and
  //    abort before any trailing `WRITE_GPR` / `EXIT_DIRECT` executes.
  prism::IrRuntimeHooks hooks{};
  hooks.guest_load = [](prism::CpuState& cpu, prism::Addr vaddr, prism::MemWidth width,
                        prism::Addr pc, uint16_t insns, uint64_t& out) -> bool {
    out = prism::HelperLoadSlow(&cpu, vaddr, prism::PackMemArg(width, insns), pc, 0ULL);
    return !cpu.HasPendingExit();
  };
  hooks.guest_store = [](prism::CpuState& cpu, prism::Addr vaddr, uint64_t val,
                         prism::MemWidth width, prism::Addr pc, uint16_t insns) -> bool {
    (void)prism::HelperStoreSlow(&cpu, vaddr, val, prism::PackMemArg(width, insns), pc);
    return !cpu.HasPendingExit();
  };
  hooks.cbo_zero = [](prism::CpuState& cpu, prism::Addr vaddr, uint16_t insns,
                      prism::Addr pc) -> bool {
    (void)prism::HelperCboZero(&cpu, vaddr, insns, pc, 0ULL);
    return !cpu.HasPendingExit();
  };

  // 3a. `GUEST_LOAD` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 2U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    const prism::IrTemp loaded_t = b.EmitGuestLoad(prism::MemWidth::U64, addr_t);
    b.EmitWriteGpr(10U, loaded_t);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 3U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[10] = 0x9999ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 102ULL);
    EXPECT_EQ(cpu.gpr[10], 0x9999ULL);
  }

  // 3b. `GUEST_STORE` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 4U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    const prism::IrTemp val_t = b.EmitConst(0xAAAA'BBBB'CCCC'DDDDULL);
    b.EmitGuestStore(prism::MemWidth::U64, addr_t, val_t);
    const prism::IrTemp marker_t = b.EmitConst(1U);
    b.EmitWriteGpr(11U, marker_t);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 5U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[11] = 0ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 104ULL);
    EXPECT_EQ(cpu.gpr[11], 0ULL);
  }

  // 3c. `CBO_ZERO` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 6U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    b.EmitCboZero(addr_t);
    const prism::IrTemp marker_t = b.EmitConst(1U);
    b.EmitWriteGpr(12U, marker_t);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 7U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[12] = 0ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 106ULL);
    EXPECT_EQ(cpu.gpr[12], 0ULL);
  }

  // 3d. `CALL_HELPER` (`HelperLoadSlow`) watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 7U);
    const prism::IrTemp a0 = b.EmitConst(kWatchedAddr);
    const prism::IrTemp a1 = b.EmitConst(prism::PackMemArg(prism::MemWidth::U64, 7U));
    const prism::IrTemp a2 = b.EmitConst(kTestPc);
    const prism::IrTemp a3 = b.EmitConst(0ULL);
    const prism::IrTemp ret =
        b.EmitCallHelper(reinterpret_cast<void*>(&prism::HelperLoadSlow), {a0, a1, a2, a3});
    b.EmitWriteGpr(13U, ret);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 8U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[13] = 0x7777ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 107ULL);
    EXPECT_EQ(cpu.gpr[13], 0x7777ULL);
  }

  // 4. `ExecutionEngine` clear-on-exit invariant in BOTH `IR_INTERP` and `JIT`:
  //    `StepOne` and `RunSlice` report `hit_watchpoint == true`, unconditionally
  //    clear `cpu.debug_exit_pending == false`, and preserve `trap_pending == false`,
  //    `pending_trap == kSentinelTrap`, and `reservation_valid == true`.
  const uint32_t ld_insn = Ld(10U, 11U, 0);  // `ld a0, 0(a1)`
  ASSERT_TRUE(bus.WritePhys(kTestPc, 4U, ld_insn));

  for (const bool use_jit : {false, true}) {
    prism::CpuContext hart(0U);
    auto rv_cpu = std::make_unique<prism::RiscvCpu>(isa, bus, hart.tlb, nullptr,
                                                    /*smp_mode=*/false);
    prism::RiscvCpu& rv = *rv_cpu;
    hart.arch = std::move(rv_cpu);

    prism::CpuRuntimeHooks rhooks{};
    rhooks.bus = &bus;
    hart.arch->BindRuntimeHooks(hart, rhooks);
    hart.arch->SetGdbWatchpoints(&watchpoints);

    if (use_jit) {
      auto eng_res = prism::CreateJitExecutionEngine(hart, bus, prism::ExecutionOptions{},
                                                     prism::ExecutionCallbacks{});
      ASSERT_TRUE(eng_res.IsOk()) << eng_res.GetStatus().Message();
      hart.engine = std::move(eng_res).Value();
    } else {
      hart.engine = prism::CreateIrInterpExecutionEngine(prism::ExecutionOptions{});
    }

    auto init_hart = [&]() {
      hart.cpu.pc = kTestPc;
      hart.cpu.priv = prism::PrivMode::MACHINE;
      hart.cpu.gpr[10] = 0x5555ULL;
      hart.cpu.gpr[11] = kWatchedAddr;
      hart.cpu.tlb_ptr = hart.tlb.Data();
      hart.cpu.machine_ptr = &rv.Env();
      hart.cpu.trap_pending = false;
      hart.cpu.debug_exit_pending = false;
      hart.cpu.pending_trap = kSentinelTrap;
      hart.cpu.reservation_valid = true;
      hart.cpu.reservation_paddr = kDramBase + 0x3000ULL;
    };

    init_hart();
    auto slice_res = hart.engine->RunSlice(hart, 64ULL, nullptr);
    ASSERT_TRUE(slice_res.IsOk()) << slice_res.GetStatus().Message();
    EXPECT_TRUE(slice_res.Value().hit_watchpoint);
    EXPECT_FALSE(hart.cpu.debug_exit_pending);
    EXPECT_FALSE(hart.cpu.trap_pending);
    EXPECT_EQ(hart.cpu.pending_trap.code, kSentinelTrap.code);
    EXPECT_EQ(hart.cpu.pending_trap.tval, kSentinelTrap.tval);
    EXPECT_TRUE(hart.cpu.reservation_valid);
    EXPECT_EQ(hart.cpu.pc, kTestPc);
    EXPECT_EQ(hart.cpu.gpr[10], 0x5555ULL);

    init_hart();
    EXPECT_TRUE(hart.engine->StepOne(hart, nullptr));
    EXPECT_FALSE(hart.cpu.debug_exit_pending);
    EXPECT_FALSE(hart.cpu.trap_pending);
    EXPECT_EQ(hart.cpu.pending_trap.code, kSentinelTrap.code);
    EXPECT_EQ(hart.cpu.pending_trap.tval, kSentinelTrap.tval);
    EXPECT_TRUE(hart.cpu.reservation_valid);
    EXPECT_EQ(hart.cpu.pc, kTestPc);
    EXPECT_EQ(hart.cpu.gpr[10], 0x5555ULL);
  }
}

TEST(GdbStubTest, VariableWidthCoreRegsReadWriteAndRollback) {
  // Simulates an AArch64-style core register layout:
  //   - reg 0..32: 64-bit registers (`X0..X30`, `SP`, `PC` -> 33 * 8 = 264 bytes)
  //   - reg 33:    32-bit `CPSR` (`4` bytes)
  //   Total `g`/`G` payload = 268 bytes (536 hex chars).
  class MixedWidthTarget final : public prism::GdbTarget {
   public:
    MixedWidthTarget() {
      for (uint32_t i = 0; i < 33U; ++i) {
        regs64_[i] = 0x1000'0000'0000'0000ULL + i;
      }
      cpsr_ = 0x6000'03C5U;
    }

    std::unordered_map<std::string, std::string> BuildTargetXmlMap() const override {
      return {
          {"target.xml", "<target version=\"1.0\"><architecture>aarch64</architecture></target>"}};
    }
    uint32_t CoreRegCount() const noexcept override { return 34U; }
    size_t CoreRegByteSize(uint32_t regnum) const noexcept override {
      return (regnum == 33U) ? 4U : 8U;
    }
    uint32_t PcRegNum() const noexcept override { return 32U; }

    bool ReadReg(uint32_t cpu_id, uint32_t regnum, std::vector<uint8_t>& out) const override {
      if (cpu_id != 0U || regnum >= 34U) {
        return false;
      }
      if (regnum == 33U) {
        out.resize(4U);
        for (size_t i = 0; i < 4U; ++i) {
          out[i] = static_cast<uint8_t>((cpsr_ >> (i * 8U)) & 0xFFU);
        }
        return true;
      }
      out.resize(8U);
      for (size_t i = 0; i < 8U; ++i) {
        out[i] = static_cast<uint8_t>((regs64_[regnum] >> (i * 8U)) & 0xFFULL);
      }
      return true;
    }

    bool WriteReg(uint32_t cpu_id, uint32_t regnum, std::span<const uint8_t> data) override {
      if (cpu_id != 0U || regnum >= 34U || data.size() != CoreRegByteSize(regnum)) {
        return false;
      }
      if (fail_reg_.has_value() && *fail_reg_ == regnum) {
        return false;
      }
      if (regnum == 33U) {
        uint32_t v = 0U;
        for (size_t i = 0; i < 4U; ++i) {
          v |= static_cast<uint32_t>(data[i]) << (i * 8U);
        }
        cpsr_ = v;
        return true;
      }
      uint64_t v = 0ULL;
      for (size_t i = 0; i < 8U; ++i) {
        v |= static_cast<uint64_t>(data[i]) << (i * 8U);
      }
      regs64_[regnum] = v;
      return true;
    }

    bool ReadMemory(uint32_t, prism::Addr, size_t, std::vector<uint8_t>&) const override {
      return false;
    }
    bool WriteMemory(uint32_t, prism::Addr, std::span<const uint8_t>) override { return false; }
    bool AddBreakpoint(prism::Addr, bool) override { return false; }
    bool RemoveBreakpoint(prism::Addr, bool) override { return false; }
    void ClearAllBreakpoints() override {}

    std::array<uint64_t, 33> regs64_{};
    uint32_t cpsr_ = 0U;
    std::optional<uint32_t> fail_reg_;
  };

  MixedWidthTarget target;
  auto stub = prism::GdbStub::CreateForTest(target);
  prism::GdbAction action = prism::GdbAction::NONE;

  // 1. `g` serializes 33*8 + 4 = 268 bytes (536 hex chars).
  const std::string g_reply = stub->HandlePacketForTest("g", prism::GdbStopReason::TRAP, action);
  ASSERT_EQ(g_reply.size(), 268U * 2U);
  EXPECT_EQ(g_reply.substr(264U * 2U, 8U), "c5030060");

  // 2. `G` rejects wrong payload size (e.g., RV64's 264 bytes).
  EXPECT_EQ(stub->HandlePacketForTest("G" + std::string(264U * 2U, '0'), prism::GdbStopReason::TRAP,
                                      action),
            "E01");

  // 3. `G` updates all 34 mixed-width registers atomically.
  std::vector<uint8_t> new_payload(268U, 0U);
  new_payload[0] = 0xAAU;    // reg 0 = 0xAA
  new_payload[264] = 0x11U;  // CPSR = 0x44332211
  new_payload[265] = 0x22U;
  new_payload[266] = 0x33U;
  new_payload[267] = 0x44U;
  EXPECT_EQ(stub->HandlePacketForTest("G" + prism::gdb::BytesToHex(new_payload),
                                      prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(target.regs64_[0], 0xAAULL);
  EXPECT_EQ(target.cpsr_, 0x4433'2211U);

  // 4. Failure on CPSR (reg 33) rolls back earlier 64-bit register writes cleanly.
  target.fail_reg_ = 33U;
  std::vector<uint8_t> rollback_payload(268U, 0x77U);
  EXPECT_EQ(stub->HandlePacketForTest("G" + prism::gdb::BytesToHex(rollback_payload),
                                      prism::GdbStopReason::TRAP, action),
            "E01");
  EXPECT_EQ(target.regs64_[0], 0xAAULL);
  EXPECT_EQ(target.cpsr_, 0x4433'2211U);
}

// -----------------------------------------------------------------------------
// x86_64 (`i386:x86-64`, Q35) GDB Target XML, Registers, Atomic DebugWrite,
// Breakpoints, Watchpoints, SMP, and Ctrl-C Machine Tests (IR_INTERP & JIT)
// -----------------------------------------------------------------------------

namespace {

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

}  // namespace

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
    EXPECT_EQ(machine->Cpu(0U).fpr[7], 0x0123'4567'89AB'CDEFULL);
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

namespace {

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

}  // namespace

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
