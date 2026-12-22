#pragma once

// =============================================================================
// tests/unit/gdb_test_helpers.hpp — Shared GDB RSP & Loopback Test Fixtures
// =============================================================================

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_target.hpp"
#include "machine/arch/riscv/riscv_gdb.hpp"

namespace prism::test_gdb {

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

inline std::span<const uint8_t> AsBytes(std::string_view text) noexcept {
  return {reinterpret_cast<const uint8_t*>(text.data()), text.size()};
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

}  // namespace prism::test_gdb
