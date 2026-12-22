// =============================================================================
// tests/unit/test_gdb_rsp.cpp — GDB RSP Codec, Stub Dispatch & Watchpoint Tests
// =============================================================================

#include "unit/gdb_test_helpers.hpp"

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
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>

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
#include "jit/ir/ir_builder.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/machine.hpp"

namespace {

using namespace prism::test_asm;
using namespace prism::test_gdb;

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
    cpu.pc = kTestPc;
    cpu.instret = 100ULL;
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.trap_pending = false;
    cpu.debug_exit_pending = false;
    cpu.pending_trap = kSentinelTrap;
    env.reservation.Set(cpu, kDramBase + 0x3000ULL, 8U, 0xABCDULL);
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
    EXPECT_EQ(env.reservation.paddr, kDramBase + 0x3000ULL);
    EXPECT_EQ(env.reservation.value_lo, 0xABCDULL);
    EXPECT_EQ(env.reservation.size, 8U);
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
  //    `CACHE_ZERO_64`, and `CALL_HELPER` never re-set `cpu.trap_pending = true` and
  //    abort before any trailing `WRITE_GPR` / `EXIT_DIRECT` executes.
  prism::IrRuntimeHooks hooks{};
  hooks.guest_load = [](prism::CpuState& cpu, prism::Addr vaddr, prism::MemWidth width,
                        uint8_t mem_flags, prism::Addr pc, uint16_t insns, uint64_t& out) -> bool {
    out = prism::HelperLoadSlow(&cpu, vaddr, prism::PackMemArg(width, insns, mem_flags), pc, 0ULL);
    return !cpu.HasPendingExit();
  };
  hooks.guest_store = [](prism::CpuState& cpu, prism::Addr vaddr, uint64_t val,
                         prism::MemWidth width, uint8_t mem_flags, prism::Addr pc,
                         uint16_t insns) -> bool {
    (void)prism::HelperStoreSlow(&cpu, vaddr, val, prism::PackMemArg(width, insns, mem_flags), pc);
    return !cpu.HasPendingExit();
  };
  hooks.cache_zero_64 = [](prism::CpuState& cpu, prism::Addr vaddr, uint16_t insns,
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

  // 3c. `CACHE_ZERO_64` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 6U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    b.EmitCacheZero64(addr_t);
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
      hart.cpu.gpr[10] = 0x5555ULL;
      hart.cpu.gpr[11] = kWatchedAddr;
      hart.cpu.tlb_ptr = hart.tlb.Data();
      hart.cpu.machine_ptr = &rv.Env();
      hart.cpu.trap_pending = false;
      hart.cpu.debug_exit_pending = false;
      hart.cpu.pending_trap = kSentinelTrap;
      rv.Env().reservation.Set(hart.cpu, kDramBase + 0x3000ULL, 8U, 0xABCDULL);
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

}  // namespace
