// =============================================================================
// tests/unit/test_machine_components.cpp — Unit Tests for Machine Sub-Components
// =============================================================================

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/mmu.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "host/audio/audio_backend.hpp"
#include "host/display/display_backend.hpp"
#include "host/fs/fuse_protocol.hpp"
#include "host/fs/fuse_server.hpp"
#include "host/io/io_event_loop.hpp"
#include "host/net/net_backend.hpp"
#include "hw/intc/aplic.hpp"
#include "hw/intc/imsic.hpp"
#include "hw/intc/plic.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"
#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_blk.hpp"
#include "hw/virtio/virtio_fs.hpp"
#include "hw/virtio/virtio_gpu.hpp"
#include "hw/virtio/virtio_input.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "hw/virtio/virtio_net.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "hw/virtio/virtio_snd.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/ir/ir_op.hpp"
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/board_factory.hpp"
#include "machine/boards/sifive_u/sifive_u_board.hpp"
#include "machine/boards/virt/virt_board.hpp"
#include "machine/boards/virt/virt_map.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/host_console.hpp"
#include "machine/host_io_session.hpp"
#include "machine/machine.hpp"
#include "machine/smp_coordinator.hpp"

namespace {

using prism::HostConsole;

// Helper that constructs a `CpuContext` backed by `board.CreateArchCpu(...)`
// and binds its runtime environment to `board.Bus()` for unit tests.
std::unique_ptr<prism::CpuContext> MakeTestCpuContext(prism::PlatformBoard& board, uint32_t cpu_id,
                                                      bool smp_mode) {
  auto ctx = std::make_unique<prism::CpuContext>(cpu_id);
  ctx->arch = board.CreateArchCpu(cpu_id, ctx->tlb, nullptr, smp_mode);
  prism::CpuRuntimeHooks hooks{};
  hooks.bus = &board.Bus();
  ctx->arch->BindRuntimeHooks(*ctx, hooks);
  ctx->cpu.tlb_ptr = ctx->tlb.Data();
  return ctx;
}

TEST(MachineComponentsTest, HostConsoleEscapeSequenceAndPassthroughBehavior) {
  HostConsole console(/*enable_stdin=*/true, /*stdin_fd=*/-1);
  std::string received;
  auto sink = [&](uint8_t b) { received.push_back(static_cast<char>(b)); };

  // 1. Non-TTY mode forwards every byte verbatim, including `0x01 'x'`.
  const std::array<uint8_t, 4> raw_seq{'a', 0x01U, 'x', 'b'};
  EXPECT_FALSE(console.ProcessInputBytes(raw_seq, /*tty_active=*/false, sink));
  EXPECT_EQ(received, std::string("a\x01xb", 4));
  received.clear();

  // 2. TTY mode: `Ctrl-A Ctrl-A` forwards a single literal `0x01`.
  const std::array<uint8_t, 2> double_ctrl_a{0x01U, 0x01U};
  EXPECT_FALSE(console.ProcessInputBytes(double_ctrl_a, /*tty_active=*/true, sink));
  EXPECT_EQ(received, std::string("\x01", 1));
  received.clear();

  // 3. TTY mode: `Ctrl-A <other>` forwards both `0x01` and `<other>`, even
  //    when split across consecutive read chunks.
  const std::array<uint8_t, 1> just_ctrl_a{0x01U};
  const std::array<uint8_t, 1> letter_z{'z'};
  EXPECT_FALSE(console.ProcessInputBytes(just_ctrl_a, /*tty_active=*/true, sink));
  EXPECT_TRUE(received.empty());
  EXPECT_FALSE(console.ProcessInputBytes(letter_z, /*tty_active=*/true, sink));
  EXPECT_EQ(received, std::string("\x01z", 2));
  received.clear();

  // 4. TTY mode: `Ctrl-A x` and `Ctrl-A X` both request clean emulator exit.
  const std::array<uint8_t, 2> exit_lower{0x01U, 'x'};
  EXPECT_TRUE(console.ProcessInputBytes(exit_lower, /*tty_active=*/true, sink));
  EXPECT_TRUE(received.empty());

  const std::array<uint8_t, 2> exit_upper{0x01U, 'X'};
  EXPECT_TRUE(console.ProcessInputBytes(exit_upper, /*tty_active=*/true, sink));
  EXPECT_TRUE(received.empty());

  // 4b. TTY mode: `Ctrl+C` (`0x03`), `Ctrl+Z` (`0x1A`), and `Ctrl+\` (`0x1C`)
  //     pass straight through to guest jobs, while `Ctrl-A h` does not forward or exit.
  const std::array<uint8_t, 5> job_ctrl_and_help{0x03U, 0x1AU, 0x1CU, 0x01U, 'h'};
  EXPECT_FALSE(console.ProcessInputBytes(job_ctrl_and_help, /*tty_active=*/true, sink));
  EXPECT_EQ(received, std::string("\x03\x1A\x1C", 3));
  received.clear();

  // 5. Test-injected interrupt sets `SigintReceived()` and resets on `ResetRunState()`.
  EXPECT_FALSE(console.SigintReceived());
  console.TriggerInterruptForTest();
  EXPECT_TRUE(console.SigintReceived());
  console.ResetRunState();
  EXPECT_FALSE(console.SigintReceived());
}

TEST(MachineComponentsTest, HostConsoleEventLoopAttachmentAndEofHandling) {
  int stdin_pipe[2] = {-1, -1};
  ASSERT_EQ(::pipe(stdin_pipe), 0);

  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{stdin_pipe[0], stdin_pipe[1]}};

  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  HostConsole console(/*enable_stdin=*/true, stdin_pipe[0]);
  auto session = console.BeginSession();
  EXPECT_FALSE(session.TtyActive());
  EXPECT_TRUE(console.CanPollStdin());

  std::string received;
  bool exit_requested = false;
  bool eof_notified = false;
  console.AttachToEventLoop(
      loop, [&](uint8_t b) { received.push_back(static_cast<char>(b)); },
      [&]() { exit_requested = true; }, [&]() { eof_notified = true; });
  EXPECT_TRUE(loop.HasActiveFdWatches());

  // Writing bytes to the pipe delivers them via `IoEventLoop::PollOnce`.
  const char stdin_msg[] = "hi";
  ASSERT_EQ(::write(stdin_pipe[1], stdin_msg, 2), 2);
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_FALSE(exit_requested);
  EXPECT_FALSE(eof_notified);
  EXPECT_EQ(received, "hi");

  // Closing the write end of stdin pipe triggers EOF, detaches the watch, and
  // invokes `on_eof_notify` so parked WFI harts wake immediately.
  ::close(stdin_pipe[1]);
  guard.fds[1] = -1;
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_FALSE(console.CanPollStdin());
  EXPECT_TRUE(eof_notified);
  EXPECT_FALSE(loop.HasActiveFdWatches());

  console.DetachFromEventLoop();
}

TEST(HostConsoleTest, RegularFileAndDevNullStdinDrainToEofCleanly) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  // 1. Regular file exceeding one 64-byte read chunk drains completely via
  //    posted steps and triggers EOF cleanly on both macOS and Linux.
  std::string file_tmpl = (std::filesystem::temp_directory_path() / "prism_hc_reg_XXXXXX").string();
  const int reg_fd = ::mkstemp(file_tmpl.data());
  ASSERT_GE(reg_fd, 0);

  struct FileGuard {
    int fd;
    std::string path;
    ~FileGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } reg_guard{reg_fd, file_tmpl};

  const std::string payload = "hi\n" + std::string(140U, 'Z') + "end\n";
  ASSERT_EQ(::write(reg_fd, payload.data(), payload.size()), static_cast<ssize_t>(payload.size()));
  ASSERT_EQ(::lseek(reg_fd, 0, SEEK_SET), 0);

  {
    HostConsole console(/*enable_stdin=*/true, reg_fd);
    auto session = console.BeginSession();
    EXPECT_FALSE(session.TtyActive());

    std::mutex rx_mu;
    std::string received;
    std::atomic<bool> eof_notified{false};

    console.AttachToEventLoop(
        loop,
        [&](uint8_t b) {
          std::lock_guard<std::mutex> lock(rx_mu);
          received.push_back(static_cast<char>(b));
        },
        []() {}, [&]() { eof_notified.store(true, std::memory_order_release); });

    EXPECT_TRUE(
        prism::test::WaitUntil([&]() { return eof_notified.load(std::memory_order_acquire); }));
    EXPECT_FALSE(console.CanPollStdin());

    {
      std::lock_guard<std::mutex> lock(rx_mu);
      EXPECT_EQ(received, payload);
    }

    console.DetachFromEventLoop();
  }

  // 2. `/dev/null` is rejected by `kqueue`/`epoll` (`uv_poll_init` fails); the
  //    fallback drain helper observes immediate EOF cleanly without hanging.
  const int null_fd = ::open("/dev/null", O_RDONLY);
  ASSERT_GE(null_fd, 0);

  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } null_guard{null_fd};

  {
    HostConsole console(/*enable_stdin=*/true, null_fd);
    auto session = console.BeginSession();
    EXPECT_FALSE(session.TtyActive());

    std::atomic<int> rx_count{0};
    std::atomic<bool> eof_notified{false};

    console.AttachToEventLoop(
        loop, [&](uint8_t) { rx_count.fetch_add(1, std::memory_order_relaxed); }, []() {},
        [&]() { eof_notified.store(true, std::memory_order_release); });

    EXPECT_TRUE(
        prism::test::WaitUntil([&]() { return eof_notified.load(std::memory_order_acquire); }));
    EXPECT_FALSE(console.CanPollStdin());
    EXPECT_EQ(rx_count.load(std::memory_order_acquire), 0);

    console.DetachFromEventLoop();
  }

  loop.Stop();
}

TEST(HostConsoleTest, SessionRestoresOriginalStdinStatusFlags) {
  int stdin_pipe[2] = {-1, -1};
  ASSERT_EQ(::pipe(stdin_pipe), 0);

  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{stdin_pipe[0], stdin_pipe[1]}};

  const int initial_flags = ::fcntl(stdin_pipe[0], F_GETFL, 0);
  ASSERT_GE(initial_flags, 0);
  ASSERT_EQ(initial_flags & O_NONBLOCK, 0);

  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  HostConsole console(/*enable_stdin=*/true, stdin_pipe[0]);
  {
    auto session = console.BeginSession();
    console.AttachToEventLoop(loop, [](uint8_t) {}, []() {}, []() {});

    // `uv_poll_init` inside `IoEventLoop::AddFd` flips `O_NONBLOCK` on the fd.
    const int attached_flags = ::fcntl(stdin_pipe[0], F_GETFL, 0);
    ASSERT_GE(attached_flags, 0);
    EXPECT_NE(attached_flags & O_NONBLOCK, 0);

    console.DetachFromEventLoop();
  }

  // Exiting `HostConsole::Session` must restore the original status flags so
  // `O_NONBLOCK` never leaks back to the host shell or parent process.
  const int restored_flags = ::fcntl(stdin_pipe[0], F_GETFL, 0);
  ASSERT_GE(restored_flags, 0);
  EXPECT_EQ(restored_flags & O_NONBLOCK, 0);
}

TEST(HostConsoleTest, ConcurrentDetachAndEofAreRaceFree) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  // 1. Race pipe EOF on the I/O thread against `DetachFromEventLoop()` and
  //    immediate `HostConsole` destruction while `loop` keeps running.
  for (int iter = 0; iter < 30; ++iter) {
    int pipe_fds[2] = {-1, -1};
    ASSERT_EQ(::pipe(pipe_fds), 0);

    std::atomic<int> rx_count{0};
    std::atomic<int> eof_count{0};
    auto console = std::make_unique<HostConsole>(/*enable_stdin=*/true, pipe_fds[0]);
    auto session = console->BeginSession();

    console->AttachToEventLoop(
        loop, [&](uint8_t) { rx_count.fetch_add(1, std::memory_order_relaxed); }, []() {},
        [&]() { eof_count.fetch_add(1, std::memory_order_relaxed); });

    std::atomic<bool> go{false};
    std::thread eof_thread([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if ((iter % 2) == 0) {
        const char ch = 'a';
        const ssize_t n = ::write(pipe_fds[1], &ch, 1);
        (void)n;
      }
      ::close(pipe_fds[1]);
      pipe_fds[1] = -1;
    });

    std::thread detach_thread([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      console->DetachFromEventLoop();
    });

    go.store(true, std::memory_order_release);
    eof_thread.join();
    detach_thread.join();

    // Destroy `HostConsole` immediately while the background loop is still
    // running to catch any missing teardown barrier under ASan/TSan.
    {
      auto release_session = std::move(session);
    }
    console.reset();
    ::close(pipe_fds[0]);
  }

  // 2. Also race posted regular-file chunk draining against `DetachFromEventLoop()`
  //    and immediate `HostConsole` destruction.
  std::string file_tmpl =
      (std::filesystem::temp_directory_path() / "prism_hc_race_XXXXXX").string();
  const int reg_fd = ::mkstemp(file_tmpl.data());
  ASSERT_GE(reg_fd, 0);

  struct FileGuard {
    int fd;
    std::string path;
    ~FileGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } reg_guard{reg_fd, file_tmpl};

  const std::string bulk(4096U, 'R');
  ASSERT_EQ(::write(reg_fd, bulk.data(), bulk.size()), static_cast<ssize_t>(bulk.size()));

  for (int iter = 0; iter < 10; ++iter) {
    ASSERT_EQ(::lseek(reg_fd, 0, SEEK_SET), 0);

    std::atomic<int> rx_count{0};
    auto console = std::make_unique<HostConsole>(/*enable_stdin=*/true, reg_fd);
    console->AttachToEventLoop(
        loop, [&](uint8_t) { rx_count.fetch_add(1, std::memory_order_relaxed); }, []() {}, []() {});
    console->DetachFromEventLoop();
    console.reset();
  }

  // Synchronize with the loop thread so any cancelled posted chunks have drained
  // harmlessly without touching the destroyed `HostConsole` instances.
  loop.RunOnLoopSync([]() {});
  loop.Stop();
}

TEST(HostConsoleTest, TtySessionSignalsAndRawModeLifecycle) {
  int master_fd = ::posix_openpt(O_RDWR | O_NOCTTY);
  if (master_fd < 0) {
    GTEST_SKIP() << "PTY allocation unavailable in current environment";
  }

  int slave_fd = -1;
  struct PtyGuard {
    int& master;
    int& slave;
    ~PtyGuard() {
      if (slave >= 0) {
        ::close(slave);
      }
      if (master >= 0) {
        ::close(master);
      }
    }
  } pty_guard{master_fd, slave_fd};

  if (::grantpt(master_fd) != 0 || ::unlockpt(master_fd) != 0) {
    GTEST_SKIP() << "PTY grantpt/unlockpt unavailable in current environment";
  }
  const char* slave_name = ::ptsname(master_fd);
  if (slave_name == nullptr) {
    GTEST_SKIP() << "PTY ptsname unavailable in current environment";
  }
  slave_fd = ::open(slave_name, O_RDWR | O_NOCTTY);
  if (slave_fd < 0 || ::isatty(slave_fd) != 1) {
    GTEST_SKIP() << "PTY slave open unavailable in current environment";
  }

  struct winsize ws{};
  ws.ws_col = 132U;
  ws.ws_row = 43U;
  ASSERT_EQ(::ioctl(master_fd, TIOCSWINSZ, &ws), 0);

  struct termios orig_termios{};
  ASSERT_EQ(::tcgetattr(slave_fd, &orig_termios), 0);
  const int orig_fl = ::fcntl(slave_fd, F_GETFL, 0);
  ASSERT_GE(orig_fl, 0);

  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  HostConsole console(/*enable_stdin=*/true, slave_fd);
  {
    auto session = console.BeginSession();
    ASSERT_TRUE(session.TtyActive());
    EXPECT_TRUE(console.TtyActive());

    // Raw mode clears `ICANON | ECHO | ISIG` and `IXON` while preserving `OPOST`.
    struct termios raw_termios{};
    ASSERT_EQ(::tcgetattr(slave_fd, &raw_termios), 0);
    EXPECT_EQ(raw_termios.c_lflag & static_cast<tcflag_t>(ICANON | ECHO | ISIG), 0U);
    EXPECT_EQ(raw_termios.c_iflag & static_cast<tcflag_t>(IXON), 0U);
    EXPECT_EQ(raw_termios.c_oflag & static_cast<tcflag_t>(OPOST),
              orig_termios.c_oflag & static_cast<tcflag_t>(OPOST));

    std::atomic<uint16_t> resized_cols{0U};
    std::atomic<uint16_t> resized_rows{0U};
    std::atomic<bool> exit_requested{false};
    std::atomic<int> wake_count{0};

    console.AttachToEventLoop(
        loop, [](uint8_t) {}, [&]() { exit_requested.store(true, std::memory_order_release); },
        [&]() { wake_count.fetch_add(1, std::memory_order_acq_rel); },
        [&](uint16_t cols, uint16_t rows) {
          resized_cols.store(cols, std::memory_order_release);
          resized_rows.store(rows, std::memory_order_release);
        });

    // 1. `SIGWINCH` routes through `IoEventLoop::AddSignal` to `on_resize`.
    ASSERT_EQ(::raise(SIGWINCH), 0);
    EXPECT_TRUE(prism::test::WaitUntil(
        [&]() { return resized_cols.load(std::memory_order_acquire) == 132U; }));
    EXPECT_EQ(resized_rows.load(std::memory_order_acquire), 43U);

    // 2. `SIGINT` sets per-instance `SigintReceived()` and wakes via `on_eof_notify`.
    EXPECT_FALSE(console.SigintReceived());
    ASSERT_EQ(::raise(SIGINT), 0);
    EXPECT_TRUE(prism::test::WaitUntil([&]() {
      return console.SigintReceived() && wake_count.load(std::memory_order_acquire) >= 1;
    }));

    // 3. `Ctrl-A x` on the interactive TTY invokes `on_exit_requested`.
    const std::array<uint8_t, 2> ctrl_a_x{0x01U, 'x'};
    ASSERT_EQ(::write(master_fd, ctrl_a_x.data(), ctrl_a_x.size()), 2);
    EXPECT_TRUE(
        prism::test::WaitUntil([&]() { return exit_requested.load(std::memory_order_acquire); }));

    console.DetachFromEventLoop();
  }

  // Session destruction restores original `termios` and `F_GETFL` flags.
  EXPECT_FALSE(console.TtyActive());
  struct termios restored_termios{};
  ASSERT_EQ(::tcgetattr(slave_fd, &restored_termios), 0);
  EXPECT_EQ(restored_termios.c_lflag, orig_termios.c_lflag);
  EXPECT_EQ(restored_termios.c_iflag, orig_termios.c_iflag);
  EXPECT_EQ(::fcntl(slave_fd, F_GETFL, 0) & O_NONBLOCK, orig_fl & O_NONBLOCK);

  loop.Stop();
}

TEST(MachineComponentsTest, VirtBoardRegistersVirtMapDevicesAndSyncsIrqLines) {
  std::atomic<bool> stop_flag{false};
  int exit_code = -1;
  std::string uart_out;

  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 2U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.uart_tx_callback = [&](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };
  cfg.on_poweroff = [&](int code) {
    exit_code = code;
    stop_flag.store(true, std::memory_order_release);
  };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  const auto primary = board.Bus().PrimaryDramSegment();
  ASSERT_TRUE(primary.has_value());
  EXPECT_EQ(primary->base, prism::virt_map::kDramBase);
  EXPECT_EQ(primary->size, 4ULL * 1024ULL * 1024ULL);

  // UART TX via physical bus routes to the configured callback.
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kUartBase, 1U, 'Z'));
  EXPECT_EQ(uart_out, "Z");

  // CLINT `msip[1]` and PLIC S-mode IRQ propagate through `SyncHartIrqLines`.
  prism::CsrBank csrs(prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value());
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kClintBase + 4ULL, 4U, 1ULL));
  board.SyncHartIrqLines(1U, csrs);
  EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqMsip, 0ULL);

  // `HelperStoreSlow` writing `SifiveTest` zeros `cpu.exec_budget` via `RuntimeEnv::stop_requested`
  // (without any global thread-local variables).
  prism::SoftTlb tlb;
  prism::Mmu mmu(board.Bus(), tlb);
  prism::CpuState cpu{};
  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &board.Bus();
  env.stop_requested = &stop_flag;
  cpu.machine_ptr = &env;
  cpu.exec_budget = 100;

  (void)prism::HelperStoreSlow(&cpu, prism::virt_map::kSifiveTestBase,
                               prism::virt_map::kSifiveFinisherPass,
                               prism::PackMemArg(prism::MemWidth::U32, 1U), 0x8000'0000ULL);
  EXPECT_TRUE(stop_flag.load(std::memory_order_acquire));
  EXPECT_EQ(exit_code, 0);
  EXPECT_EQ(cpu.exec_budget, 0);
}

TEST(MachineComponentsTest, SmpCoordinatorSmcQueueAndUnifiedWfiHandling) {
  prism::PlatformBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_cpus = 2U;
  bcfg.isa_str = "rv64gc_zicntr_sstc";
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  HostConsole console(/*enable_stdin=*/false, /*stdin_fd=*/-1);
  std::vector<std::unique_ptr<prism::CpuContext>> harts;
  harts.push_back(MakeTestCpuContext(board, 0U, /*smp_mode=*/true));
  harts.push_back(MakeTestCpuContext(board, 1U, /*smp_mode=*/true));

  prism::SmpCoordinator smp(board, harts, console, /*logger=*/nullptr);

  // 1. Mark code page on both CPUs, broadcast from CPU 0: CPU 0 invalidates
  //    synchronously while CPU 1 receives a queued remote SMC entry.
  const prism::Addr code_page = prism::virt_map::kDramBase;
  smp.MarkCpuCodePage(*harts[0], code_page);
  smp.MarkCpuCodePage(*harts[1], code_page);
  EXPECT_EQ(board.Bus().CodePageHartMask(code_page), 0x3U);

  harts[0]->cpu.exec_budget = 100;
  harts[1]->cpu.exec_budget = 100;
  smp.BroadcastCodePageWrite(code_page + 16ULL, /*origin_cpu_id=*/0);
  EXPECT_EQ(board.Bus().CodePageHartMask(code_page), 0x2U);
  EXPECT_EQ(harts[0]->cpu.exec_budget, 0);
  EXPECT_TRUE(harts[1]->has_pending_smc.load(std::memory_order_acquire));
  EXPECT_EQ(harts[1]->cpu.exec_budget, 100);  // Remote CPU's budget untouched!

  smp.DrainPendingSmc(*harts[1]);
  EXPECT_FALSE(harts[1]->has_pending_smc.load(std::memory_order_acquire));
  EXPECT_EQ(board.Bus().CodePageHartMask(code_page), 0U);
  EXPECT_EQ(harts[1]->cpu.exec_budget, 0);

  // 2. First caller wins `RequestStop(exit_code)`.
  smp.RequestStop(42);
  smp.RequestStop(99);
  EXPECT_TRUE(smp.StopRequested());
  EXPECT_EQ(smp.FinalExitCode(), 42);
  smp.ResetRunState();
  EXPECT_FALSE(smp.StopRequested());

  // 3. Single-CPU unified `HandleWfiIdle`: advances virtual CLINT to armed `mtimecmp`.
  harts.pop_back();
  auto& rv0 = static_cast<prism::RiscvCpu&>(*harts[0]->arch);
  rv0.Env().wfi_requested = true;
  ASSERT_TRUE(
      rv0.Csrs().DebugWriteWithChanges(prism::csr::kMie, harts[0]->cpu, prism::csr::kIrqMtip).ok);
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kClintBase + prism::Clint::kMtimecmpOffset, 8U,
                                    500ULL));

  const prism::WfiOutcome outcome = smp.HandleWfiIdle(*harts[0]);
  EXPECT_TRUE(outcome.keep_running);
  EXPECT_FALSE(outcome.external_wake);
  EXPECT_FALSE(harts[0]->arch->IsWfiRequested());
  EXPECT_GE(board.ClintDev().Mtime(), 500ULL);
}

TEST(MachineComponentsTest, ExecutionEngineIrAndJitStepAndBreakpoints) {
  prism::PlatformBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_cpus = 1U;
  bcfg.isa_str = "rv64gc_zicntr_sstc";
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // Write two `addi` instructions at `kDramBase`:
  //   0x8000_0000: addi x10, x0, 7   (0x00700513)
  //   0x8000_0004: addi x11, x10, 5  (0x00550593)
  const std::array<uint32_t, 2> insns = {0x00700513U, 0x00550593U};
  uint8_t* dram = board.Bus().DramHostPtr(prism::virt_map::kDramBase, sizeof(insns));
  ASSERT_NE(dram, nullptr);
  std::memcpy(dram, insns.data(), sizeof(insns));

  std::vector<std::unique_ptr<prism::CpuContext>> harts;
  harts.push_back(MakeTestCpuContext(board, 0U, /*smp_mode=*/false));
  prism::CpuContext& hart = *harts[0];
  hart.cpu.pc = prism::virt_map::kDramBase;

  prism::ExecutionOptions opts{};
  opts.code_cache_bytes = 2ULL * 1024ULL * 1024ULL;
  prism::ExecutionCallbacks cbs{};

  // Helper that resets guest registers/PC and verifies breakpoint stop + single-step.
  // `IrInterpExecutionEngine::RunSlice` runs one TB (stopping right before the
  // breakpoint with `pc == kDramBase + 4`), while `JitExecutionEngine::RunSlice`
  // loops hops internally and reports `hit_breakpoint == true`.
  auto verify_engine = [&](std::unique_ptr<prism::ExecutionEngine> engine, bool expect_hit_bp) {
    hart.cpu.pc = prism::virt_map::kDramBase;
    hart.cpu.gpr[10] = 0ULL;
    hart.cpu.gpr[11] = 0ULL;
    hart.engine = std::move(engine);

    prism::MachineGdbAdapter gdb_adapter(harts, [&]() { hart.engine->FlushAll(hart); });
    EXPECT_FALSE(gdb_adapter.BuildTargetXmlMap().empty());
    EXPECT_TRUE(gdb_adapter.AddBreakpoint(prism::virt_map::kDramBase + 4ULL, /*is_hw=*/false));
    EXPECT_EQ(gdb_adapter.BreakpointStopReason(prism::virt_map::kDramBase + 4ULL),
              prism::GdbStopReason::SW_BREAK);

    auto slice_res = hart.engine->RunSlice(hart, 64ULL, &gdb_adapter.AllBreakpoints());
    ASSERT_TRUE(slice_res.IsOk()) << slice_res.GetStatus().Message();
    if (expect_hit_bp) {
      EXPECT_TRUE(slice_res.Value().hit_breakpoint);
    }
    EXPECT_EQ(hart.cpu.gpr[10], 7ULL);
    EXPECT_EQ(hart.cpu.gpr[11], 0ULL);
    EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 4ULL);

    // Single-stepping executes instruction 1 via shared IR without polluting JIT caches.
    hart.engine->StepOne(hart, &gdb_adapter.AllBreakpoints());
    EXPECT_EQ(hart.cpu.gpr[11], 12ULL);
    EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 8ULL);
  };

  // Always exercise the reference flat-IR execution engine on every host ISA.
  verify_engine(prism::CreateIrInterpExecutionEngine(opts), /*expect_hit_bp=*/false);

  // Exercise the native JIT execution engine when supported on this host ISA,
  // or verify `CreateJitExecutionEngine` fails cleanly with `UNIMPLEMENTED`.
  auto jit_res = prism::CreateJitExecutionEngine(hart, board.Bus(), opts, cbs);
  if (prism::HostHasJitBackend()) {
    ASSERT_TRUE(jit_res.IsOk()) << jit_res.GetStatus().Message();
    verify_engine(std::move(jit_res).Value(), /*expect_hit_bp=*/true);
  } else {
    ASSERT_FALSE(jit_res.IsOk());
    EXPECT_EQ(jit_res.GetStatus().Code(), prism::ErrorCode::UNIMPLEMENTED);
  }
}

TEST(MachineComponentsTest, IrInterpRunSliceHonorsSliceBudget) {
  prism::PlatformBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_cpus = 1U;
  bcfg.isa_str = "rv64gc_zicntr_sstc";
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // Place a 10-instruction linear RV64 sequence in DRAM:
  //   9x `addi x10, x10, 1` (`0x00150513`) followed by `jal x0, 0` (`0x0000006f`)
  // so an unlimited single-TB run terminates cleanly after all 10 instructions.
  constexpr uint32_t kAddiX10One = 0x00150513U;
  constexpr uint32_t kJalSelf = 0x0000006fU;
  const std::array<uint32_t, 10> insns = {
      kAddiX10One, kAddiX10One, kAddiX10One, kAddiX10One, kAddiX10One,
      kAddiX10One, kAddiX10One, kAddiX10One, kAddiX10One, kJalSelf,
  };
  uint8_t* dram = board.Bus().DramHostPtr(prism::virt_map::kDramBase, sizeof(insns));
  ASSERT_NE(dram, nullptr);
  std::memcpy(dram, insns.data(), sizeof(insns));

  auto hart_ptr = MakeTestCpuContext(board, 0U, /*smp_mode=*/false);
  prism::CpuContext& hart = *hart_ptr;
  auto& rv = static_cast<prism::RiscvCpu&>(*hart.arch);
  hart.cpu.pc = prism::virt_map::kDramBase;

  prism::ExecutionOptions opts{};
  hart.engine = prism::CreateIrInterpExecutionEngine(opts);

  // 1. Bounded `slice_budget = 2` clamps single-block translation to exact 2 insns.
  auto slice1 = hart.engine->RunSlice(hart, /*slice_budget=*/2ULL, nullptr);
  ASSERT_TRUE(slice1.IsOk()) << slice1.GetStatus().Message();
  EXPECT_EQ(slice1.Value().max_expected_insns, 2U);
  EXPECT_EQ(hart.cpu.instret, 2ULL);
  EXPECT_EQ(hart.cpu.gpr[10], 2ULL);
  EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 8ULL);

  // 2. Armed `Sdtrig` `execute=1` trigger on the same 4 KiB page overrides a
  //    larger `slice_budget` down to 1 instruction per slice.
  ASSERT_TRUE(rv.Csrs().WriteWithChanges(prism::csr::kTselect, hart.cpu, 0ULL).ok);
  const uint64_t exec_mctrl =
      prism::csr::kMcontrol6Type | prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute;
  ASSERT_TRUE(rv.Csrs().WriteWithChanges(prism::csr::kTdata1, hart.cpu, exec_mctrl).ok);
  ASSERT_TRUE(
      rv.Csrs()
          .WriteWithChanges(prism::csr::kTdata2, hart.cpu, prism::virt_map::kDramBase + 0x100ULL)
          .ok);
  ASSERT_TRUE(rv.Csrs().HasExecTriggerOnPage(hart.cpu.pc, rv.Csrs().Priv()));

  auto slice2 = hart.engine->RunSlice(hart, /*slice_budget=*/4ULL, nullptr);
  ASSERT_TRUE(slice2.IsOk()) << slice2.GetStatus().Message();
  EXPECT_EQ(slice2.Value().max_expected_insns, 1U);
  EXPECT_EQ(hart.cpu.instret, 3ULL);
  EXPECT_EQ(hart.cpu.gpr[10], 3ULL);
  EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 12ULL);

  // Disarm the execute trigger and retire the remaining 7 instructions cleanly
  // with `slice_budget = 0` (unlimited, up to `MaxTbInsns()`).
  ASSERT_TRUE(rv.Csrs().WriteWithChanges(prism::csr::kTdata1, hart.cpu, 0ULL).ok);
  ASSERT_FALSE(rv.Csrs().HasExecTriggerOnPage(hart.cpu.pc, rv.Csrs().Priv()));

  auto slice3 = hart.engine->RunSlice(hart, /*slice_budget=*/0ULL, nullptr);
  ASSERT_TRUE(slice3.IsOk()) << slice3.GetStatus().Message();
  EXPECT_EQ(slice3.Value().max_expected_insns, hart.arch->MaxTbInsns());
  EXPECT_EQ(hart.cpu.instret, 10ULL);
  EXPECT_EQ(hart.cpu.gpr[10], 9ULL);
  EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 36ULL);
}

TEST(MachineComponentsTest, VirtBoardMultiSlotVirtioRegistryAndResetDevices) {
  class DummyRngBackend final : public prism::VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 4U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const prism::VirtqueueConfig> QueueConfigs() const noexcept override {
      return queues_;
    }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t, prism::VirtioTransportAccess&) override {}
    void OnReset() override { ++reset_count; }

    std::array<prism::VirtqueueConfig, 1> queues_{{prism::VirtqueueConfig{.max_size = 16U}}};
    uint32_t reset_count = 0U;
  };

  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // With no `--drive`, neither PCI nor MMIO mounts a block device (matching QEMU `virt`).
  EXPECT_EQ(board.VirtioBlkDev(), nullptr);
  EXPECT_EQ(board.VirtioSlot(0U), nullptr);
  EXPECT_TRUE(board.ActiveVirtioSlots().empty());

  // Explicitly attaching a memory-backed block device in Slot 0 and an RNG
  // backend in Slot 2 exposes both in `ActiveVirtioSlots()`.
  auto blk_backend = std::make_unique<prism::VirtioBlkBackend>();
  blk_backend->AttachMemoryImage(std::vector<uint8_t>(4096U, 0U));
  ASSERT_TRUE(board.AttachVirtioDevice(0U, std::move(blk_backend)).IsOk());

  auto rng = std::make_unique<DummyRngBackend>();
  DummyRngBackend* rng_ptr = rng.get();
  ASSERT_TRUE(board.AttachVirtioDevice(2U, std::move(rng)).IsOk());
  EXPECT_FALSE(board.AttachVirtioDevice(2U, std::make_unique<DummyRngBackend>()).IsOk());
  EXPECT_FALSE(board
                   .AttachVirtioDevice(prism::virt_map::kVirtioSlotCount,
                                       std::make_unique<DummyRngBackend>())
                   .IsOk());

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 2U);
  EXPECT_EQ(active[0].slot, 0U);
  EXPECT_EQ(active[0].base, prism::virt_map::VirtioSlotBase(0U));
  EXPECT_EQ(active[0].irq, prism::virt_map::VirtioSlotIrq(0U));
  EXPECT_EQ(active[1].slot, 2U);
  EXPECT_EQ(active[1].base, prism::virt_map::VirtioSlotBase(2U));
  EXPECT_EQ(active[1].irq, prism::virt_map::VirtioSlotIrq(2U));

  uint64_t dev_id = 99ULL;
  ASSERT_TRUE(board.Bus().ReadPhys(
      prism::virt_map::VirtioSlotBase(2U) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
  EXPECT_EQ(dev_id, 4ULL);

  // `ResetDevices()` resets all VirtIO slots, UART, PLIC, and CLINT cleanly.
  board.ClintDev().AdvanceTicks(1234ULL);
  board.Uart().Write(prism::Uart16550::kRegScr, 1U, 0x5AU);
  board.VirtioSlot(2U)->Write(prism::VirtioMmioDevice::kRegStatus, 4U, 3U);

  board.ResetDevices();
  EXPECT_EQ(board.ClintDev().Mtime(), 0ULL);
  EXPECT_EQ(board.Uart().Read(prism::Uart16550::kRegScr, 1U), 0ULL);
  EXPECT_EQ(board.VirtioSlot(2U)->Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);
  EXPECT_EQ(rng_ptr->reset_count, 1U);
}

TEST(MachineComponentsTest, VirtBoardPciDefaultMountingWarmResetAndSixShares) {
  namespace vm = prism::virt_map;

  const auto base_dir = std::filesystem::temp_directory_path() /
                        ("prism_pci_board_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(base_dir);
  std::filesystem::create_directories(base_dir);
  const auto disk_path = base_dir / "disk.raw";
  {
    std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(4096U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }

  std::vector<prism::ShareConfig> shares;
  for (int i = 0; i < 6; ++i) {
    const auto dir = base_dir / ("share_" + std::to_string(i));
    std::filesystem::create_directories(dir);
    shares.push_back(prism::ShareConfig{dir.string(), "s" + std::to_string(i), false});
  }

  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{base_dir};

  // Default transport is PCI: empty `disk_path` mounts no block device.
  {
    prism::PlatformBoardConfig empty_cfg{};
    empty_cfg.ram_mb = 4;
    empty_cfg.num_cpus = 1U;
    empty_cfg.isa_str = "rv64gc_zicntr_sstc";
    auto res = prism::VirtBoard::Create(empty_cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_EQ(res.Value()->TransportMode(), vm::VirtioTransportMode::PCI);
    EXPECT_EQ(res.Value()->VirtioBlkDev(), nullptr);
    EXPECT_TRUE(res.Value()->ActiveVirtioSlots().empty());
  }

  // Mount blk + rng + console + 6 VirtIO-fs shares over PCI (exceeding MMIO's 4-share cap).
  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.disk_path = disk_path.string();
  cfg.enable_virtio_rng = true;
  cfg.enable_virtio_console = true;
  cfg.shares = shares;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  EXPECT_NE(board.VirtioBlkDev(), nullptr);
  EXPECT_NE(board.VirtioConsoleDev(), nullptr);
  EXPECT_TRUE(board.ActiveVirtioSlots().empty());
  EXPECT_EQ(board.VirtioTransports().size(), 9U);

  // Verify ECAM exposes Root Bridge at Slot 0 and 9 Modern VirtIO-PCI devices at Slots 1..9.
  const std::array<uint16_t, 9> expected_dev_ids = {
      0x1042U,                                               // blk
      0x1044U,                                               // rng
      0x1043U,                                               // console
      0x105AU, 0x105AU, 0x105AU, 0x105AU, 0x105AU, 0x105AU,  // 6x virtio-fs
  };
  for (uint8_t i = 0U; i < expected_dev_ids.size(); ++i) {
    const uint8_t slot = static_cast<uint8_t>(i + 1U);
    const uint64_t ecam_addr = vm::kPcieEcamBase + (static_cast<uint64_t>(slot) << 15);
    uint64_t id_dword = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(ecam_addr, 4U, id_dword));
    EXPECT_EQ(id_dword & 0xFFFFU, prism::VirtioPciDevice::kVendorIdVirtio);
    EXPECT_EQ(id_dword >> 16, expected_dev_ids[i]);
  }

  // Program BAR0 + `Command.MSE` on Slot 1 and confirm `ResetDevices()` clears PCI state.
  const uint64_t slot1_ecam = vm::kPcieEcamBase + (1ULL << 15);
  ASSERT_TRUE(board.Bus().WritePhys(slot1_ecam + prism::PciDevice::kCfgBar0, 4U,
                                    vm::kPcieMmio32Base + 0x10000ULL));
  ASSERT_TRUE(board.Bus().WritePhys(slot1_ecam + prism::PciDevice::kCfgCommand, 2U,
                                    prism::PciDevice::kCmdMemorySpace));

  board.ResetDevices();
  uint64_t cmd = 99ULL;
  ASSERT_TRUE(board.Bus().ReadPhys(slot1_ecam + prism::PciDevice::kCfgCommand, 2U, cmd));
  EXPECT_EQ(cmd, 0ULL);
  board.ShutdownAsyncIo();
}

TEST(MachineComponentsTest, IoEventLoopPollOnceOneshotAndTimers) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{pipe_fds[0], pipe_fds[1]}};

  EXPECT_FALSE(loop.HasActiveFdWatches());

  // 1. Oneshot watch auto-disarms after firing and can be re-armed via `UpdateFd`.
  int oneshot_hits = 0;
  const prism::WatchId wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kRead,
      [&](int fd, prism::PollEvents revents) {
        EXPECT_EQ(fd, pipe_fds[0]);
        EXPECT_TRUE(prism::HasEvent(revents, prism::PollEvents::kRead));
        ++oneshot_hits;
      },
      /*oneshot=*/true);
  ASSERT_NE(wid, prism::kInvalidWatchId);
  EXPECT_TRUE(loop.HasActiveFdWatches());

  const char ch = 'A';
  ASSERT_EQ(::write(pipe_fds[1], &ch, 1), 1);

  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_EQ(oneshot_hits, 1);
  EXPECT_FALSE(loop.HasActiveFdWatches());  // Auto-disarmed.

  // Data is still unread in pipe, so a second `PollOnce` must NOT fire while disarmed.
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/5), 0U);
  EXPECT_EQ(oneshot_hits, 1);

  // Re-arming via `UpdateFd` fires again cleanly.
  EXPECT_TRUE(loop.UpdateFd(wid, prism::PollEvents::kRead));
  EXPECT_TRUE(loop.HasActiveFdWatches());
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_EQ(oneshot_hits, 2);

  char drained = 0;
  ASSERT_EQ(::read(pipe_fds[0], &drained, 1), 1);
  EXPECT_EQ(drained, 'A');
  loop.RemoveFd(wid);

  // 2. One-shot and repeating timers fire deterministically under `PollOnce`.
  int oneshot_timer_hits = 0;
  int repeat_timer_hits = 0;
  const prism::TimerId t1 = loop.AddTimer(std::chrono::milliseconds(5), /*repeating=*/false,
                                          [&]() { ++oneshot_timer_hits; });
  const prism::TimerId t2 = loop.AddTimer(std::chrono::milliseconds(5), /*repeating=*/true,
                                          [&]() { ++repeat_timer_hits; });
  ASSERT_NE(t1, prism::kInvalidTimerId);
  ASSERT_NE(t2, prism::kInvalidTimerId);

  for (int i = 0; i < 6 && repeat_timer_hits < 2; ++i) {
    (void)loop.PollOnce(/*timeout_ms=*/30);
  }
  EXPECT_EQ(oneshot_timer_hits, 1);
  EXPECT_GE(repeat_timer_hits, 2);
  loop.RemoveTimer(t2);
}

TEST(MachineComponentsTest, IoEventLoopThreadSafeReentrantAndCrossThreadRemove) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  int p1[2] = {-1, -1};
  int p2[2] = {-1, -1};
  ASSERT_EQ(::pipe(p1), 0);
  ASSERT_EQ(::pipe(p2), 0);

  struct PipeGuard {
    int fds[4];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{p1[0], p1[1], p2[0], p2[1]}};

  ASSERT_TRUE(loop.Start().IsOk());
  EXPECT_TRUE(loop.IsRunning());

  // 1. Re-entrant `RemoveFd` from inside its own callback must not deadlock.
  std::atomic<bool> reentrant_done{false};
  prism::WatchId self_wid = prism::kInvalidWatchId;
  self_wid = loop.AddFd(p1[0], prism::PollEvents::kRead, [&](int fd, prism::PollEvents) {
    char buf[8];
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    (void)n;
    loop.RemoveFd(self_wid);
    reentrant_done.store(true, std::memory_order_release);
  });

  const char byte = 'X';
  ASSERT_EQ(::write(p1[1], &byte, 1), 1);
  EXPECT_TRUE(
      prism::test::WaitUntil([&]() { return reentrant_done.load(std::memory_order_acquire); }));

  // 2. Cross-thread `RemoveFd` must block until an in-flight callback finishes.
  std::atomic<bool> cb_entered{false};
  std::atomic<bool> cb_finished{false};
  const prism::WatchId barrier_wid =
      loop.AddFd(p2[0], prism::PollEvents::kRead, [&](int fd, prism::PollEvents) {
        char buf[8];
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        (void)n;
        cb_entered.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        cb_finished.store(true, std::memory_order_release);
      });

  ASSERT_EQ(::write(p2[1], &byte, 1), 1);
  ASSERT_TRUE(prism::test::WaitUntil([&]() { return cb_entered.load(std::memory_order_acquire); }));

  // `RemoveFd` returns strictly AFTER `cb_finished` becomes true.
  loop.RemoveFd(barrier_wid);
  EXPECT_TRUE(cb_finished.load(std::memory_order_acquire));

  loop.Stop();
  EXPECT_FALSE(loop.IsRunning());
}

TEST(MachineComponentsTest, IoEventLoopPostRunsTasksOnLoopThreadAndWakesPoll) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  // 1. Synchronous `PollOnce` runs posted tasks immediately without waiting for timeout.
  std::vector<uint32_t> order;
  loop.Post([&]() { order.push_back(1U); });
  loop.Post([&]() { order.push_back(2U); });
  EXPECT_EQ(loop.PollOnce(500), 2U);
  ASSERT_EQ(order.size(), 2U);
  EXPECT_EQ(order[0], 1U);
  EXPECT_EQ(order[1], 2U);

  // 2. Background thread `Post` wakes sleeping `::poll()` immediately and executes on I/O thread.
  ASSERT_TRUE(loop.Start().IsOk());
  std::atomic<bool> done{false};
  std::thread::id caller_tid = std::this_thread::get_id();
  std::thread::id worker_tid{};

  loop.Post([&]() {
    worker_tid = std::this_thread::get_id();
    // Re-entrant `Post` inside a posted task must also run cleanly.
    loop.Post([&]() { done.store(true, std::memory_order_release); });
  });

  EXPECT_TRUE(prism::test::WaitUntil([&]() { return done.load(std::memory_order_acquire); }));
  EXPECT_NE(worker_tid, std::thread::id{});
  EXPECT_NE(worker_tid, caller_tid);

  loop.Stop();
  EXPECT_FALSE(loop.IsRunning());
}

TEST(IoEventLoopTest, RunOnLoopSyncExecutesOnIoThreadAndSupportsReentrancy) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  const std::thread::id caller_tid = std::this_thread::get_id();

  // 1. When stopped, `RunOnLoopSync` executes inline on the caller thread.
  std::thread::id stopped_tid{};
  loop.RunOnLoopSync([&]() { stopped_tid = std::this_thread::get_id(); });
  EXPECT_EQ(stopped_tid, caller_tid);

  // 2. When running, `RunOnLoopSync` marshals onto the background I/O thread
  //    and supports nested re-entrant `RunOnLoopSync` without deadlocking.
  ASSERT_TRUE(loop.Start().IsOk());

  std::thread::id outer_tid{};
  std::thread::id inner_tid{};
  bool inner_ran = false;
  loop.RunOnLoopSync([&]() {
    outer_tid = std::this_thread::get_id();
    loop.RunOnLoopSync([&]() {
      inner_tid = std::this_thread::get_id();
      inner_ran = true;
    });
  });

  EXPECT_TRUE(inner_ran);
  EXPECT_NE(outer_tid, std::thread::id{});
  EXPECT_NE(outer_tid, caller_tid);
  EXPECT_EQ(inner_tid, outer_tid);

  // 3. After `Stop()`, `RunOnLoopSync` again executes inline on the caller thread.
  loop.Stop();
  std::thread::id post_stop_tid{};
  loop.RunOnLoopSync([&]() { post_stop_tid = std::this_thread::get_id(); });
  EXPECT_EQ(post_stop_tid, caller_tid);
}

TEST(IoEventLoopTest, SignalWatchDeliversAndRemovesCleanly) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  EXPECT_EQ(loop.AddSignal(0, [](int) {}), prism::kInvalidSignalId);
  EXPECT_EQ(loop.AddSignal(SIGUSR1, nullptr), prism::kInvalidSignalId);
  EXPECT_FALSE(loop.RemoveSignal(prism::kInvalidSignalId));

  ASSERT_TRUE(loop.Start().IsOk());

  std::atomic<int> observed_signum{0};
  std::atomic<int> hits{0};
  const prism::SignalId sig_id = loop.AddSignal(SIGUSR1, [&](int signum) {
    observed_signum.store(signum, std::memory_order_release);
    hits.fetch_add(1, std::memory_order_acq_rel);
  });
  ASSERT_NE(sig_id, prism::kInvalidSignalId);

  ASSERT_EQ(::raise(SIGUSR1), 0);
  EXPECT_TRUE(prism::test::WaitUntil([&]() { return hits.load(std::memory_order_acquire) >= 1; }));
  EXPECT_EQ(observed_signum.load(std::memory_order_acquire), SIGUSR1);

  EXPECT_TRUE(loop.RemoveSignal(sig_id));
  EXPECT_FALSE(loop.RemoveSignal(sig_id));

  loop.Stop();
}

TEST(IoEventLoopTest, ConcurrentStopCallsAreSafe) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  for (int iter = 0; iter < 5; ++iter) {
    ASSERT_TRUE(loop.Start().IsOk());

    std::atomic<int> ticks{0};
    const prism::TimerId tid =
        loop.AddTimer(std::chrono::milliseconds(5), /*repeating=*/true,
                      [&]() { ticks.fetch_add(1, std::memory_order_relaxed); });
    ASSERT_NE(tid, prism::kInvalidTimerId);

    std::atomic<bool> go{false};
    std::thread t1([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      loop.Stop();
    });
    std::thread t2([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      loop.Stop();
    });

    go.store(true, std::memory_order_release);
    t1.join();
    t2.join();

    EXPECT_FALSE(loop.IsRunning());
    loop.RemoveTimer(tid);
  }
}

TEST(IoEventLoopTest, PollOnceRespectsDisconnectAndNonZeroTimeout) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  // 1. Empty loop returns immediately with `0` without sleeping for `timeout_ms`.
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 0U);

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{pipe_fds[0], pipe_fds[1]}};

  // 2. Idle watch with non-zero timeout returns `0` cleanly after timeout without hanging.
  prism::PollEvents observed = prism::PollEvents::kNone;
  bool active_during_oneshot_cb = false;
  const prism::WatchId wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kRead,
      [&](int /*fd*/, prism::PollEvents revents) {
        observed = revents;
        active_during_oneshot_cb = loop.HasActiveFdWatches();
      },
      /*oneshot=*/true);
  ASSERT_NE(wid, prism::kInvalidWatchId);
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/20), 0U);
  EXPECT_EQ(observed, prism::PollEvents::kNone);

  // 3. Closing the write end delivers `kHangUp` (`UV_DISCONNECT`) and keeps
  //    `HasActiveFdWatches()` true while the oneshot callback is executing.
  ::close(pipe_fds[1]);
  guard.fds[1] = -1;
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_TRUE(prism::HasEvent(observed, prism::PollEvents::kHangUp));
  EXPECT_TRUE(active_during_oneshot_cb);
  EXPECT_FALSE(loop.HasActiveFdWatches());
  loop.RemoveFd(wid);

  // 4. `PollEvents::kHangUp`-only watch (like `libslirp`'s `ERR|HUP` backpressure
  //    state) maps to non-zero `UV_DISCONNECT`, registers cleanly without
  //    failing or spinning, and transitions to `kRead` (`UV_READABLE | UV_DISCONNECT`)
  //    via `UpdateFd` to deliver `kHangUp` portably on both macOS `kqueue` and
  //    Linux `epoll`.
  prism::PollEvents hup_only_events = prism::PollEvents::kNone;
  const prism::WatchId hup_wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kHangUp,
      [&](int /*fd*/, prism::PollEvents revents) { hup_only_events = revents; },
      /*oneshot=*/true);
  ASSERT_NE(hup_wid, prism::kInvalidWatchId);
  EXPECT_TRUE(loop.HasActiveFdWatches());
  EXPECT_TRUE(loop.UpdateFd(hup_wid, prism::PollEvents::kRead));
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_TRUE(prism::HasEvent(hup_only_events, prism::PollEvents::kHangUp));
  loop.RemoveFd(hup_wid);
  EXPECT_FALSE(loop.HasActiveFdWatches());
}

TEST(IoEventLoopTest, PollOnceDrainsPostFromLastOneshotWatch) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{pipe_fds[0], pipe_fds[1]}};

  // Register a single `oneshot` watch (the only handle on the loop). Once it
  // fires, `uv_loop_alive()` drops to 0, yet a `Post()` queued from inside the
  // callback must still execute during this same `PollOnce()` call.
  bool fd_ran = false;
  bool posted_ran = false;
  const prism::WatchId wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kRead,
      [&](int fd, prism::PollEvents) {
        char ch = 0;
        const ssize_t n = ::read(fd, &ch, 1);
        (void)n;
        fd_ran = true;
        loop.Post([&]() { posted_ran = true; });
      },
      /*oneshot=*/true);
  ASSERT_NE(wid, prism::kInvalidWatchId);

  const char byte = 'P';
  ASSERT_EQ(::write(pipe_fds[1], &byte, 1), 1);

  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 2U);
  EXPECT_TRUE(fd_ran);
  EXPECT_TRUE(posted_ran);
  EXPECT_FALSE(loop.HasActiveFdWatches());
  loop.RemoveFd(wid);
}

TEST(IoEventLoopTest, ConcurrentRunOnLoopSyncWithStopAndReentrantStop) {
  // 1. Concurrent `RunOnLoopSync()` racing with `Stop()` must never strand a
  //    waiter or race under TSan across repeated start/stop cycles.
  {
    auto loop_res = prism::IoEventLoop::Create();
    ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
    prism::IoEventLoop& loop = *loop_res.Value();

    for (int iter = 0; iter < 10; ++iter) {
      ASSERT_TRUE(loop.Start().IsOk());

      std::atomic<bool> go{false};
      std::atomic<int> sync_runs{0};
      constexpr int kCalls = 8;

      std::thread sync_thread([&]() {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (int i = 0; i < kCalls; ++i) {
          loop.RunOnLoopSync([&]() { sync_runs.fetch_add(1, std::memory_order_relaxed); });
        }
      });

      std::thread stop_thread([&]() {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        loop.Stop();
      });

      go.store(true, std::memory_order_release);
      sync_thread.join();
      stop_thread.join();

      EXPECT_EQ(sync_runs.load(std::memory_order_acquire), kCalls);
      EXPECT_FALSE(loop.IsRunning());
    }
  }

  // 2. Re-entrant `Stop()` from inside a posted task (both queued before
  //    `Start()` to leave a residual `loop_.stop_flag`, and queued while
  //    running) must allow subsequent `RunOnLoopSync()` and clean loop
  //    destruction without stranding or failing `uv_loop_close()`.
  for (bool post_before_start : {true, false}) {
    auto loop_res = prism::IoEventLoop::Create();
    ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
    std::unique_ptr<prism::IoEventLoop> loop = std::move(loop_res).Value();

    std::atomic<bool> self_stop_ran{false};
    auto enqueue_self_stop = [&]() {
      loop->Post([&]() {
        loop->Stop();
        self_stop_ran.store(true, std::memory_order_release);
      });
    };

    if (post_before_start) {
      enqueue_self_stop();
      ASSERT_TRUE(loop->Start().IsOk());
    } else {
      ASSERT_TRUE(loop->Start().IsOk());
      enqueue_self_stop();
    }

    ASSERT_TRUE(
        prism::test::WaitUntil([&]() { return self_stop_ran.load(std::memory_order_acquire); }));

    // `RunOnLoopSync` waits cleanly for `ThreadMain()` to exit and runs inline.
    bool post_self_stop_ran = false;
    loop->RunOnLoopSync([&]() { post_self_stop_ran = true; });
    EXPECT_TRUE(post_self_stop_ran);

    // Destructor calls `Stop()` and drains all close callbacks cleanly.
    loop.reset();
  }
}

TEST(MachineComponentsTest, VirtBoardMountsVirtioNetInSlot3WhenBackendProvided) {
  class StubNetBackend final : public prism::NetBackend {
   public:
    void SetRxCallback(RxFrameCallback) override {}
    void SendFrame(std::span<const uint8_t>) override {}
    void Reset() override {}
  };

  StubNetBackend stub_net;
  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  cfg.net_backend = &stub_net;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  ASSERT_NE(board.VirtioNetDev(), nullptr);
  ASSERT_NE(board.VirtioNet(), nullptr);

  uint64_t dev_id = 0ULL;
  ASSERT_TRUE(
      board.Bus().ReadPhys(prism::virt_map::VirtioSlotBase(prism::virt_map::kVirtioNetSlot) +
                               prism::VirtioMmioDevice::kRegDeviceId,
                           4U, dev_id));
  EXPECT_EQ(dev_id, prism::VirtioNetBackend::kDeviceIdNet);

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 1U);
  EXPECT_EQ(active[0].slot, prism::virt_map::kVirtioNetSlot);
  EXPECT_EQ(active[0].base, prism::virt_map::VirtioSlotBase(prism::virt_map::kVirtioNetSlot));
  EXPECT_EQ(active[0].irq, prism::virt_map::VirtioSlotIrq(prism::virt_map::kVirtioNetSlot));
}

TEST(MachineComponentsTest, VirtBoardMountsVirtioFsInSlots4To7) {
  std::string tmpl1 = (std::filesystem::temp_directory_path() / "prism_vb_fs1_XXXXXX").string();
  std::string tmpl2 = (std::filesystem::temp_directory_path() / "prism_vb_fs2_XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmpl1.data()), nullptr);
  ASSERT_NE(::mkdtemp(tmpl2.data()), nullptr);

  struct DirCleanup {
    std::string p1;
    std::string p2;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p1, ec);
      std::filesystem::remove_all(p2, ec);
    }
  } cleanup{tmpl1, tmpl2};

  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  cfg.shares = {
      prism::ShareConfig{tmpl1, "host", false},
      prism::ShareConfig{tmpl2, "rodata", true},
  };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 2U);
  EXPECT_EQ(active[0].slot, prism::virt_map::kVirtioFsSlotBase);
  EXPECT_EQ(active[1].slot, prism::virt_map::kVirtioFsSlotBase + 1U);

  for (uint32_t i = 0U; i < 2U; ++i) {
    const uint32_t slot = prism::virt_map::kVirtioFsSlotBase + i;
    uint64_t dev_id = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(
        prism::virt_map::VirtioSlotBase(slot) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
    EXPECT_EQ(dev_id, prism::VirtioFsBackend::kDeviceIdFs);
  }
}

TEST(MachineComponentsTest, SmpWfiHonorsShortTimerWhenSiblingActive) {
  prism::PlatformBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_cpus = 2U;
  bcfg.isa_str = "rv64gc_zicntr_sstc";
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();
  board.ClintDev().EnableWallClock(prism::virt_map::kTimebaseHz);

  HostConsole console(/*enable_stdin=*/false, /*stdin_fd=*/-1);
  std::vector<std::unique_ptr<prism::CpuContext>> harts;
  harts.push_back(MakeTestCpuContext(board, 0U, /*smp_mode=*/true));
  harts.push_back(MakeTestCpuContext(board, 1U, /*smp_mode=*/true));

  prism::SmpCoordinator smp(board, harts, console, /*logger=*/nullptr);

  // CPU 0 remains active (not parked in WFI), while CPU 1 arms a short 150 us
  // `MTIP` timer (`1500` ticks at 10 MHz) and enters `HandleWfiIdle`.
  auto& rv1 = static_cast<prism::RiscvCpu&>(*harts[1]->arch);
  rv1.Env().wfi_requested = true;
  ASSERT_TRUE(
      rv1.Csrs().DebugWriteWithChanges(prism::csr::kMie, harts[1]->cpu, prism::csr::kIrqMtip).ok);
  const uint64_t now = board.ClintDev().Mtime();
  const uint64_t deadline_ticks = now + 1500ULL;  // 150 us at 10 MHz.
  ASSERT_TRUE(board.Bus().WritePhys(
      prism::virt_map::kClintBase + prism::Clint::kMtimecmpOffset + 8ULL, 8U, deadline_ticks));

  const prism::WfiOutcome out = smp.HandleWfiIdle(*harts[1]);
  EXPECT_TRUE(out.keep_running);
  EXPECT_FALSE(harts[1]->arch->IsWfiRequested());
  EXPECT_GE(board.ClintDev().Mtime(), deadline_ticks);
  EXPECT_TRUE(board.ClintDev().MtipPending(1U));
}

TEST(MachineComponentsTest, SafepointUnlocksActionAndWakesSteppedWfiHart) {
  prism::PlatformBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_cpus = 2U;
  bcfg.isa_str = "rv64gc_zicntr_sstc";
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  HostConsole console(/*enable_stdin=*/false, /*stdin_fd=*/-1);
  std::vector<std::unique_ptr<prism::CpuContext>> harts;
  harts.push_back(MakeTestCpuContext(board, 0U, /*smp_mode=*/true));
  harts.push_back(MakeTestCpuContext(board, 1U, /*smp_mode=*/true));

  prism::SmpCoordinator smp(board, harts, console, /*logger=*/nullptr);
  smp.ResetRunState();

  // Park CPU 1 in a `RunCpuLoop`-style WFI loop (`HandleWfiIdle` returns on
  // periodic 2 ms slices while a sibling is active, looping until `wfi_requested`
  // is cleared by an IRQ or by GDB stepping / redirecting PC at a safepoint).
  auto& rv1 = static_cast<prism::RiscvCpu&>(*harts[1]->arch);
  rv1.Env().wfi_requested = true;
  std::atomic<bool> hart1_entered{false};
  std::atomic<bool> hart1_exited{false};
  std::thread hart1_thread([&]() {
    hart1_entered.store(true, std::memory_order_release);
    while (harts[1]->arch->IsWfiRequested()) {
      smp.CheckSafepoint();
      if (!harts[1]->arch->IsWfiRequested()) {
        break;
      }
      const prism::WfiOutcome out =
          smp.HandleWfiIdle(*harts[1], /*has_external_wake_sources=*/[]() { return true; });
      EXPECT_TRUE(out.keep_running);
    }
    hart1_exited.store(true, std::memory_order_release);
    smp.MarkCpuExited();
  });

  while (!hart1_entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  // CPU 0 runs a GDB-style safepoint (`wake_wfi_after = true`), mutating CPU 1's
  // `wfi_requested` safely while CPU 1 is parked. CPU 1 must NOT exit early
  // during `action()`, and MUST exit promptly once `RunAtSafepoint` completes.
  bool ran = smp.RunAtSafepoint(
      [&]() {
        EXPECT_FALSE(hart1_exited.load(std::memory_order_acquire));
        harts[1]->arch->ClearWfiRequested();
        harts[1]->cpu.pc = prism::virt_map::kDramBase + 0x100ULL;
      },
      /*wake_wfi_after=*/true);
  EXPECT_TRUE(ran);

  hart1_thread.join();
  EXPECT_TRUE(hart1_exited.load(std::memory_order_acquire));
  EXPECT_EQ(harts[1]->cpu.pc, prism::virt_map::kDramBase + 0x100ULL);
  smp.MarkCpuExited();
}

TEST(VirtBoardAsyncIoTest, SharedPoolAttachedAndDrainsCleanlyOnResetAndShutdown) {
  std::string share_dir =
      (std::filesystem::temp_directory_path() / "prism_vb_async_XXXXXX").string();
  ASSERT_NE(::mkdtemp(share_dir.data()), nullptr);
  const auto disk_path = std::filesystem::temp_directory_path() / "prism_vb_async_disk_test.img";

  struct Cleanup {
    std::string dir;
    std::filesystem::path disk;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      std::filesystem::remove(disk, ec);
    }
  } cleanup{share_dir, disk_path};

  {
    std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(4096U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }
  {
    std::ofstream f(std::filesystem::path(share_dir) / "probe.txt", std::ios::binary);
    f << "hello-async-board";
  }

  std::atomic<int> wake_count{0};
  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  cfg.disk_path = disk_path.string();
  cfg.shares = {prism::ShareConfig{share_dir, "shared", false}};
  cfg.on_irq_wake = [&]() { wake_count.fetch_add(1, std::memory_order_relaxed); };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  EXPECT_FALSE(board.HasInFlightAsyncIo());

  auto setup_queue = [](prism::VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum,
                        uint64_t desc_pa, uint64_t avail_pa, uint64_t used_pa) {
    dev.Write(prism::VirtioMmioDevice::kRegQueueSel, 4U, qidx);
    dev.Write(prism::VirtioMmioDevice::kRegQueueNum, 4U, qnum);
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverHigh, 4U,
              static_cast<uint32_t>(avail_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceHigh, 4U,
              static_cast<uint32_t>(used_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueReady, 4U, 1U);
    dev.Write(prism::VirtioMmioDevice::kRegStatus, 4U, prism::VirtioMmioDevice::kStatusDriverOk);
  };

  constexpr uint64_t kDram = prism::virt_map::kDramBase;
  prism::AddressSpace& bus = board.Bus();

  // 1. Submit an async VirtIO-blk write + FLUSH on Slot 0.
  prism::VirtioMmioDevice* blk_ptr = board.VirtioSlot(prism::virt_map::kVirtioBlkSlot);
  ASSERT_NE(blk_ptr, nullptr);
  prism::VirtioMmioDevice& blk = *blk_ptr;
  constexpr uint64_t kBlkDesc = kDram + 0x10000ULL;
  constexpr uint64_t kBlkAvail = kDram + 0x11000ULL;
  constexpr uint64_t kBlkUsed = kDram + 0x12000ULL;
  constexpr uint64_t kBlkReq = kDram + 0x13000ULL;
  constexpr uint64_t kBlkData = kDram + 0x14000ULL;
  constexpr uint64_t kBlkStatus = kDram + 0x15000ULL;
  setup_queue(blk, 0U, 16U, kBlkDesc, kBlkAvail, kBlkUsed);

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  const BlkReq write_req{prism::VirtioBlkBackend::kReqOut, 0U, 2ULL};
  const BlkReq flush_req{prism::VirtioBlkBackend::kReqFlush, 0U, 0ULL};
  std::memcpy(bus.DramHostPtr(kBlkReq, sizeof(write_req)), &write_req, sizeof(write_req));
  std::memcpy(bus.DramHostPtr(kBlkReq + 32ULL, sizeof(flush_req)), &flush_req, sizeof(flush_req));
  std::memset(bus.DramHostPtr(kBlkData, 512U), 0x7E, 512U);
  std::memset(bus.DramHostPtr(kBlkStatus, 16U), 0xFF, 16U);

  const std::array<prism::VirtqDesc, 5> blk_descs = {{
      {kBlkReq, 16U, prism::VirtioMmioDevice::kDescFlagNext, 1U},
      {kBlkData, 512U, prism::VirtioMmioDevice::kDescFlagNext, 2U},
      {kBlkStatus, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
      {kBlkReq + 32ULL, 16U, prism::VirtioMmioDevice::kDescFlagNext, 4U},
      {kBlkStatus + 8ULL, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kBlkDesc, sizeof(blk_descs)), blk_descs.data(), sizeof(blk_descs));
  const uint16_t blk_ring[2] = {0U, 3U};
  const uint16_t blk_avail_idx = 2U;
  std::memcpy(bus.DramHostPtr(kBlkAvail + 4ULL, sizeof(blk_ring)), blk_ring, sizeof(blk_ring));
  std::memcpy(bus.DramHostPtr(kBlkAvail + 2ULL, sizeof(blk_avail_idx)), &blk_avail_idx,
              sizeof(blk_avail_idx));

  // 2. Submit an async VirtIO-fs `FUSE_LOOKUP` on Slot 4 simultaneously.
  prism::VirtioMmioDevice* fs_dev = board.VirtioSlot(prism::virt_map::kVirtioFsSlotBase);
  ASSERT_NE(fs_dev, nullptr);
  constexpr uint64_t kFsDesc = kDram + 0x20000ULL;
  constexpr uint64_t kFsAvail = kDram + 0x21000ULL;
  constexpr uint64_t kFsUsed = kDram + 0x22000ULL;
  constexpr uint64_t kFsIn = kDram + 0x23000ULL;
  constexpr uint64_t kFsOut = kDram + 0x24000ULL;
  setup_queue(*fs_dev, prism::VirtioFsBackend::kQueueRequest, 16U, kFsDesc, kFsAvail, kFsUsed);

  const std::string fname = "probe.txt";
  prism::fuse::FuseInHeader hdr{};
  hdr.len = static_cast<uint32_t>(sizeof(hdr) + fname.size() + 1U);
  hdr.opcode = prism::fuse::kOpLookup;
  hdr.unique = 7ULL;
  hdr.nodeid = prism::fuse::kRootNodeId;
  std::memcpy(bus.DramHostPtr(kFsIn, sizeof(hdr)), &hdr, sizeof(hdr));
  std::memcpy(bus.DramHostPtr(kFsIn + sizeof(hdr), fname.size() + 1U), fname.c_str(),
              fname.size() + 1U);

  const std::array<prism::VirtqDesc, 2> fs_descs = {{
      {kFsIn, hdr.len, prism::VirtioMmioDevice::kDescFlagNext, 1U},
      {kFsOut, 256U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kFsDesc, sizeof(fs_descs)), fs_descs.data(), sizeof(fs_descs));
  const uint16_t fs_head = 0U;
  const uint16_t fs_avail_idx = 1U;
  std::memcpy(bus.DramHostPtr(kFsAvail + 4ULL, 2U), &fs_head, 2U);
  std::memcpy(bus.DramHostPtr(kFsAvail + 2ULL, 2U), &fs_avail_idx, 2U);

  blk.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, 0U);
  fs_dev->Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U,
                prism::VirtioFsBackend::kQueueRequest);

  // Non-destructive `DrainAsyncIo()` must wait for both devices cleanly without
  // discarding the disk write or resetting device state.
  board.DrainAsyncIo();

  uint16_t blk_used_idx = 0U;
  uint16_t fs_used_idx = 0U;
  std::memcpy(&blk_used_idx, bus.DramHostPtr(kBlkUsed + 2ULL, 2U), 2U);
  std::memcpy(&fs_used_idx, bus.DramHostPtr(kFsUsed + 2ULL, 2U), 2U);
  EXPECT_EQ(blk_used_idx, 2U);
  EXPECT_EQ(fs_used_idx, 1U);
  EXPECT_EQ(*bus.DramHostPtr(kBlkStatus, 1U), prism::VirtioBlkBackend::kStatusOk);
  EXPECT_EQ(*bus.DramHostPtr(kBlkStatus + 8ULL, 1U), prism::VirtioBlkBackend::kStatusOk);

  prism::fuse::FuseOutHeader out_hdr{};
  std::memcpy(&out_hdr, bus.DramHostPtr(kFsOut, sizeof(out_hdr)), sizeof(out_hdr));
  EXPECT_EQ(out_hdr.error, 0);
  EXPECT_TRUE(
      prism::test::WaitUntil([&]() { return wake_count.load(std::memory_order_acquire) >= 1; }));

  // Verify the written sector persisted cleanly on disk.
  {
    std::ifstream in(disk_path, std::ios::binary);
    in.seekg(2 * 512);
    char b = 0;
    in.read(&b, 1);
    EXPECT_EQ(static_cast<uint8_t>(b), 0x7EU);
  }

  board.ResetDevices();
  EXPECT_EQ(blk.Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);
  EXPECT_EQ(fs_dev->Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);

  board.ShutdownAsyncIo();
  board.ShutdownAsyncIo();  // Must be idempotent.
  EXPECT_FALSE(board.HasInFlightAsyncIo());
}

TEST(VirtBoardAsyncIoTest, CrossDeviceBackpressureDoesNotStallSiblingDevice) {
  std::string share_dir =
      (std::filesystem::temp_directory_path() / "prism_vb_cross_bp_XXXXXX").string();
  ASSERT_NE(::mkdtemp(share_dir.data()), nullptr);
  struct DirCleanup {
    std::string dir;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{share_dir};
  {
    std::ofstream f(std::filesystem::path(share_dir) / "item.txt", std::ios::binary);
    f << "cross-device";
  }

  prism::AddressSpace bus(prism::virt_map::kDramBase, 512ULL * 1024ULL);
  prism::Plic plic(1U);

  auto blk_backend = std::make_unique<prism::VirtioBlkBackend>();
  prism::VirtioBlkBackend* blk_raw = blk_backend.get();
  blk_raw->AttachMemoryImage(std::vector<uint8_t>(8U * 512U, 0x4DU));
  prism::VirtioMmioDevice blk_dev(bus, plic, 1U, std::move(blk_backend));

  auto srv_res = prism::FuseServer::Create(prism::ShareConfig{share_dir, "xshare", false});
  ASSERT_TRUE(srv_res.IsOk());
  auto fs_backend = std::make_unique<prism::VirtioFsBackend>(std::move(srv_res).Value());
  prism::VirtioFsBackend* fs_raw = fs_backend.get();
  prism::VirtioMmioDevice fs_dev(bus, plic, 5U, std::move(fs_backend));

  // Share a 1-worker, 1-slot `AsyncIoPool` between BOTH devices: Device A fills
  // the pool while Device B starts with `in_flight == 0` and hits backpressure.
  prism::AsyncIoPool tiny_pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
  blk_raw->AttachAsyncIo(&tiny_pool, &blk_dev.Transport());
  fs_raw->AttachAsyncIo(&tiny_pool, &fs_dev.Transport());

  auto setup_queue = [](prism::VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum,
                        uint64_t desc_pa, uint64_t avail_pa, uint64_t used_pa) {
    dev.Write(prism::VirtioMmioDevice::kRegQueueSel, 4U, qidx);
    dev.Write(prism::VirtioMmioDevice::kRegQueueNum, 4U, qnum);
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverHigh, 4U,
              static_cast<uint32_t>(avail_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceHigh, 4U,
              static_cast<uint32_t>(used_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueReady, 4U, 1U);
    dev.Write(prism::VirtioMmioDevice::kRegStatus, 4U, prism::VirtioMmioDevice::kStatusDriverOk);
  };

  constexpr uint64_t kDram = prism::virt_map::kDramBase;
  constexpr uint64_t kBlkDesc = kDram + 0x10000ULL;
  constexpr uint64_t kBlkAvail = kDram + 0x11000ULL;
  constexpr uint64_t kBlkUsed = kDram + 0x12000ULL;
  constexpr uint64_t kFsDesc = kDram + 0x20000ULL;
  constexpr uint64_t kFsAvail = kDram + 0x21000ULL;
  constexpr uint64_t kFsUsed = kDram + 0x22000ULL;
  setup_queue(blk_dev, 0U, 16U, kBlkDesc, kBlkAvail, kBlkUsed);
  setup_queue(fs_dev, prism::VirtioFsBackend::kQueueRequest, 16U, kFsDesc, kFsAvail, kFsUsed);

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  constexpr uint16_t kN = 4U;
  for (uint16_t i = 0U; i < kN; ++i) {
    const uint64_t req_pa = kDram + 0x30000ULL + i * 32ULL;
    const uint64_t data_pa = kDram + 0x34000ULL + i * 512ULL;
    const uint64_t st_pa = kDram + 0x38000ULL + i * 16ULL;
    const BlkReq req{prism::VirtioBlkBackend::kReqIn, 0U, static_cast<uint64_t>(i)};
    std::memcpy(bus.DramHostPtr(req_pa, sizeof(req)), &req, sizeof(req));
    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    const std::array<prism::VirtqDesc, 3> descs = {{
        {req_pa, 16U, prism::VirtioMmioDevice::kDescFlagNext, static_cast<uint16_t>(d0 + 1U)},
        {data_pa, 512U,
         prism::VirtioMmioDevice::kDescFlagNext | prism::VirtioMmioDevice::kDescFlagWrite,
         static_cast<uint16_t>(d0 + 2U)},
        {st_pa, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kBlkDesc + d0 * sizeof(prism::VirtqDesc), sizeof(descs)),
                descs.data(), sizeof(descs));
    std::memcpy(bus.DramHostPtr(kBlkAvail + 4ULL + i * 2ULL, 2U), &d0, 2U);

    const std::string fname = "item.txt";
    prism::fuse::FuseInHeader hdr{};
    hdr.len = static_cast<uint32_t>(sizeof(hdr) + fname.size() + 1U);
    hdr.opcode = prism::fuse::kOpLookup;
    hdr.unique = 10U + i;
    hdr.nodeid = prism::fuse::kRootNodeId;
    const uint64_t in_pa = kDram + 0x40000ULL + i * 256ULL;
    const uint64_t out_pa = kDram + 0x44000ULL + i * 256ULL;
    std::memcpy(bus.DramHostPtr(in_pa, sizeof(hdr)), &hdr, sizeof(hdr));
    std::memcpy(bus.DramHostPtr(in_pa + sizeof(hdr), fname.size() + 1U), fname.c_str(),
                fname.size() + 1U);
    const uint16_t fd0 = static_cast<uint16_t>(i * 2U);
    const std::array<prism::VirtqDesc, 2> fdescs = {{
        {in_pa, hdr.len, prism::VirtioMmioDevice::kDescFlagNext, static_cast<uint16_t>(fd0 + 1U)},
        {out_pa, 256U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kFsDesc + fd0 * sizeof(prism::VirtqDesc), sizeof(fdescs)),
                fdescs.data(), sizeof(fdescs));
    std::memcpy(bus.DramHostPtr(kFsAvail + 4ULL + i * 2ULL, 2U), &fd0, 2U);
  }
  std::memcpy(bus.DramHostPtr(kBlkAvail + 2ULL, 2U), &kN, 2U);
  std::memcpy(bus.DramHostPtr(kFsAvail + 2ULL, 2U), &kN, 2U);

  // Blast Device A (blk) then immediately Device B (fs) onto the 1-slot pool.
  blk_dev.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, 0U);
  fs_dev.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, prism::VirtioFsBackend::kQueueRequest);

  uint16_t blk_used = 0U;
  uint16_t fs_used = 0U;
  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    blk_used = prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kBlkUsed + 2ULL, 2U));
    fs_used = prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kFsUsed + 2ULL, 2U));
    return blk_used == kN && fs_used == kN;
  }));

  EXPECT_EQ(blk_used, kN);
  EXPECT_EQ(fs_used, kN);

  blk_raw->AttachAsyncIo(nullptr, nullptr);
  fs_raw->AttachAsyncIo(nullptr, nullptr);
  tiny_pool.Shutdown();
}

TEST(VirtBoardTest, MountsVirtioGpuAndInputOnlyWhenDisplaySinkProvided) {
  class StubDisplaySink final : public prism::DisplaySink {
   public:
    uint32_t PreferredWidth() const noexcept override { return 800U; }
    uint32_t PreferredHeight() const noexcept override { return 600U; }
    void PresentFrame(uint32_t, uint32_t, uint32_t, std::span<const uint8_t>,
                      const prism::DisplayRect&) override {}
    void BlankDisplay() override { ++blank_calls; }
    void SetKeyboardCallback(InputEventCallback) override {}
    void SetPointerCallback(InputEventCallback) override {}
    void Reset() override {}

    int blank_calls = 0;
  };

  // 1. Default board with no display sink must mount zero GPU/input devices.
  prism::PlatformBoardConfig headless_cfg{};
  headless_cfg.ram_mb = 16;
  headless_cfg.num_cpus = 1U;
  auto headless_res = prism::VirtBoard::Create(headless_cfg);
  ASSERT_TRUE(headless_res.IsOk()) << headless_res.GetStatus().Message();
  EXPECT_EQ(headless_res.Value()->VirtioGpuDev(), nullptr);
  EXPECT_EQ(headless_res.Value()->VirtioKeyboardDev(), nullptr);
  EXPECT_EQ(headless_res.Value()->VirtioTabletDev(), nullptr);

  // 2. PCI board with a `DisplaySink` mounts VirtIO-GPU (`0x1050`) + Keyboard + Tablet (`0x1052`).
  StubDisplaySink sink;
  prism::PlatformBoardConfig pci_cfg{};
  pci_cfg.ram_mb = 16;
  pci_cfg.num_cpus = 1U;
  pci_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::PCI;
  pci_cfg.display_sink = &sink;
  auto pci_res = prism::VirtBoard::Create(pci_cfg);
  ASSERT_TRUE(pci_res.IsOk()) << pci_res.GetStatus().Message();
  prism::VirtBoard& pci_board = *pci_res.Value();

  ASSERT_NE(pci_board.VirtioGpuDev(), nullptr);
  ASSERT_NE(pci_board.VirtioKeyboardDev(), nullptr);
  ASSERT_NE(pci_board.VirtioTabletDev(), nullptr);
  EXPECT_EQ(pci_board.VirtioGpuDev()->DeviceId(), prism::VirtioGpuBackend::kDeviceIdGpu);
  EXPECT_EQ(pci_board.VirtioKeyboardDev()->DeviceId(), prism::VirtioInputBackend::kDeviceIdInput);
  EXPECT_EQ(pci_board.VirtioTabletDev()->DeviceId(), prism::VirtioInputBackend::kDeviceIdInput);
  EXPECT_EQ(pci_board.VirtioKeyboard()->Kind(), prism::VirtioInputKind::KEYBOARD);
  EXPECT_EQ(pci_board.VirtioTablet()->Kind(), prism::VirtioInputKind::TABLET);

  // Verify PCIe ECAM exposes Vendor `0x1AF4` with Device IDs `0x1050` (GPU) and 2x `0x1052`
  // (Input).
  int gpu_pci_count = 0;
  int input_pci_count = 0;
  for (uint32_t dev = 1U; dev < 32U; ++dev) {
    const uint64_t ecam_addr = prism::virt_map::kPcieEcamBase + (static_cast<uint64_t>(dev) << 15U);
    uint64_t vid_did = 0ULL;
    ASSERT_TRUE(pci_board.Bus().ReadPhys(ecam_addr, 4U, vid_did));
    if (static_cast<uint32_t>(vid_did) == 0xFFFFFFFFU) {
      continue;
    }
    const uint16_t vendor = static_cast<uint16_t>(vid_did & 0xFFFFU);
    const uint16_t device = static_cast<uint16_t>((vid_did >> 16U) & 0xFFFFU);
    if (vendor == 0x1AF4U && device == 0x1050U) {
      ++gpu_pci_count;
    } else if (vendor == 0x1AF4U && device == 0x1052U) {
      ++input_pci_count;
    }
  }
  EXPECT_EQ(gpu_pci_count, 1);
  EXPECT_EQ(input_pci_count, 2);

  // `ResetDevices()` must reset VirtIO-GPU and blank the attached `DisplaySink`.
  pci_board.ResetDevices();
  EXPECT_GE(sink.blank_calls, 1);

  // 3. MMIO board with a `DisplaySink` also mounts GPU + Keyboard + Tablet uniformly.
  prism::PlatformBoardConfig mmio_cfg{};
  mmio_cfg.ram_mb = 16;
  mmio_cfg.num_cpus = 1U;
  mmio_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  mmio_cfg.display_sink = &sink;
  auto mmio_res = prism::VirtBoard::Create(mmio_cfg);
  ASSERT_TRUE(mmio_res.IsOk()) << mmio_res.GetStatus().Message();
  EXPECT_NE(mmio_res.Value()->VirtioGpuDev(), nullptr);
  EXPECT_NE(mmio_res.Value()->VirtioKeyboardDev(), nullptr);
  EXPECT_NE(mmio_res.Value()->VirtioTabletDev(), nullptr);
  EXPECT_EQ(mmio_res.Value()->ActiveVirtioSlots().size(), 3U);
}

TEST(VirtBoardTest, MountsVirtioSndOnlyWhenAudioSinkProvided) {
  class StubAudioSink final : public prism::AudioSink {
   public:
    void SetControlCompleteCallback(prism::AudioControlCompleteCallback) override {}
    void SetPcmCompleteCallback(prism::AudioPcmCompleteCallback) override {}
    void Prepare(uint32_t, uint64_t, const prism::AudioStreamParams&) override {}
    void Start(uint32_t, uint64_t) override {}
    void Stop(uint32_t, uint64_t) override {}
    void Release(uint32_t, uint64_t) override {}
    void SubmitPcm(uint32_t, uint64_t, std::vector<uint8_t>) override {}
    void Reset() override { ++reset_calls; }

    int reset_calls = 0;
  };

  // 1. Headless board with no audio sink omits VirtIO-snd completely.
  prism::PlatformBoardConfig headless_cfg{};
  headless_cfg.ram_mb = 16;
  headless_cfg.num_cpus = 1U;
  auto headless_res = prism::VirtBoard::Create(headless_cfg);
  ASSERT_TRUE(headless_res.IsOk()) << headless_res.GetStatus().Message();
  EXPECT_EQ(headless_res.Value()->VirtioSndDev(), nullptr);
  EXPECT_EQ(headless_res.Value()->VirtioSnd(), nullptr);

  // 2. PCI board with an `AudioSink` mounts VirtIO-snd (`0x1AF4:0x1059`, class `0x040100`).
  StubAudioSink sink;
  prism::PlatformBoardConfig pci_cfg{};
  pci_cfg.ram_mb = 16;
  pci_cfg.num_cpus = 1U;
  pci_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::PCI;
  pci_cfg.audio_sink = &sink;
  auto pci_res = prism::VirtBoard::Create(pci_cfg);
  ASSERT_TRUE(pci_res.IsOk()) << pci_res.GetStatus().Message();
  prism::VirtBoard& pci_board = *pci_res.Value();

  ASSERT_NE(pci_board.VirtioSndDev(), nullptr);
  ASSERT_NE(pci_board.VirtioSnd(), nullptr);
  EXPECT_EQ(pci_board.VirtioSndDev()->DeviceId(), prism::VirtioSndBackend::kDeviceIdSnd);

  int snd_pci_count = 0;
  uint32_t snd_class_code = 0U;
  for (uint32_t dev = 1U; dev < 32U; ++dev) {
    const uint64_t ecam_addr = prism::virt_map::kPcieEcamBase + (static_cast<uint64_t>(dev) << 15U);
    uint64_t vid_did = 0ULL;
    ASSERT_TRUE(pci_board.Bus().ReadPhys(ecam_addr, 4U, vid_did));
    if (static_cast<uint32_t>(vid_did) == 0xFFFFFFFFU) {
      continue;
    }
    const uint16_t vendor = static_cast<uint16_t>(vid_did & 0xFFFFU);
    const uint16_t device = static_cast<uint16_t>((vid_did >> 16U) & 0xFFFFU);
    if (vendor == 0x1AF4U && device == 0x1059U) {
      ++snd_pci_count;
      uint64_t rev_class = 0ULL;
      ASSERT_TRUE(pci_board.Bus().ReadPhys(ecam_addr + 8ULL, 4U, rev_class));
      snd_class_code = static_cast<uint32_t>(rev_class >> 8U);
    }
  }
  EXPECT_EQ(snd_pci_count, 1);
  EXPECT_EQ(snd_class_code, 0x040100U);

  // `DrainAsyncIo()` without a reset must be non-destructive; `ResetDevices()`
  // resets the sink exactly once.
  pci_board.DrainAsyncIo();
  EXPECT_EQ(sink.reset_calls, 0);
  pci_board.ResetDevices();
  EXPECT_EQ(sink.reset_calls, 1);
  pci_board.DrainAsyncIo();
  EXPECT_EQ(sink.reset_calls, 1);

  // 3. MMIO board with an `AudioSink` also mounts VirtIO-snd uniformly.
  prism::PlatformBoardConfig mmio_cfg{};
  mmio_cfg.ram_mb = 16;
  mmio_cfg.num_cpus = 1U;
  mmio_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  mmio_cfg.audio_sink = &sink;
  auto mmio_res = prism::VirtBoard::Create(mmio_cfg);
  ASSERT_TRUE(mmio_res.IsOk()) << mmio_res.GetStatus().Message();
  ASSERT_NE(mmio_res.Value()->VirtioSndDev(), nullptr);
  EXPECT_EQ(mmio_res.Value()->VirtioSndDev()->DeviceId(), prism::VirtioSndBackend::kDeviceIdSnd);
  EXPECT_EQ(mmio_res.Value()->ActiveVirtioSlots().size(), 1U);
}

TEST(VirtBoardTest, MountsPlicAplicAndAplicImsicPerAiaMode) {
  namespace vm = prism::virt_map;

  // 1. Default `AiaMode::NONE` mounts legacy PLIC and exposes no IMSIC target.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.aia_mode = vm::AiaMode::NONE;
    auto res = prism::VirtBoard::Create(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_NE(res.Value()->PlicDev(), nullptr);
    EXPECT_EQ(res.Value()->IrqCtrl().HartImsicTarget(0U), nullptr);
  }

  // 2. `AiaMode::APLIC` mounts M/S APLIC in Direct Delivery mode and routes
  //    delegated UART IRQ 10 to S-mode `SEIP` on hart 0.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.aia_mode = vm::AiaMode::APLIC;
    auto res = prism::VirtBoard::Create(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    prism::VirtBoard& board = *res.Value();

    EXPECT_EQ(board.PlicDev(), nullptr);
    EXPECT_EQ(board.IrqCtrl().HartImsicTarget(0U), nullptr);

    // Enable M-APLIC, delegate source 10 (UART) to child S-APLIC, configure
    // S-APLIC Direct Delivery for level-high source 10 -> hart 0, enable IDC 0.
    ASSERT_TRUE(board.Bus().WritePhys(vm::kAplicMBase + prism::Aplic::kRegDomainCfg, 4U,
                                      prism::Aplic::kDomainCfgIe));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicMBase + prism::Aplic::kRegSourceCfgBase + (vm::kUartIrq - 1U) * 4ULL, 4U,
        prism::Aplic::kSourceCfgDelegate));
    ASSERT_TRUE(board.Bus().WritePhys(vm::kAplicSBase + prism::Aplic::kRegDomainCfg, 4U,
                                      prism::Aplic::kDomainCfgIe));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicSBase + prism::Aplic::kRegSourceCfgBase + (vm::kUartIrq - 1U) * 4ULL, 4U,
        prism::Aplic::kSmLevel1));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicSBase + prism::Aplic::kRegTargetBase + (vm::kUartIrq - 1U) * 4ULL, 4U, 1U));
    ASSERT_TRUE(
        board.Bus().WritePhys(vm::kAplicSBase + prism::Aplic::kRegSetIeNum, 4U, vm::kUartIrq));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicSBase + prism::Aplic::kRegIdcBase + prism::Aplic::kIdcDelivery, 4U, 1U));

    // Trigger UART RX IRQ and verify it reaches S-mode `SEIP` via `SyncHartIrqLines`.
    ASSERT_TRUE(board.Bus().WritePhys(vm::kUartBase + 1ULL, 1U, 1U));  // IER.RX_ENABLE
    board.Uart().PushRxByte('A');

    prism::CsrBank csrs(prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value());
    board.SyncHartIrqLines(0U, csrs);
    EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqSeip, 0ULL);

    // Claiming from S-APLIC IDC0 returns source 10.
    uint64_t claimi = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(
        vm::kAplicSBase + prism::Aplic::kRegIdcBase + prism::Aplic::kIdcClaimi, 4U, claimi));
    EXPECT_EQ(claimi >> 16, vm::kUartIrq);
  }

  // 3. `AiaMode::APLIC_IMSIC` mounts M/S APLIC + M/S IMSIC and delivers posted
  //    PCIe MSI-X writes directly into the target hart's S-IMSIC file.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.aia_mode = vm::AiaMode::APLIC_IMSIC;
    auto res = prism::VirtBoard::Create(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    prism::VirtBoard& board = *res.Value();

    EXPECT_EQ(board.PlicDev(), nullptr);
    prism::ImsicCsrTarget* const hart1_imsic = board.IrqCtrl().HartImsicTarget(1U);
    ASSERT_NE(hart1_imsic, nullptr);

    // Enable S-IMSIC delivery and EIID 7 on hart 1.
    hart1_imsic->WriteIndirect(/*is_machine=*/false, prism::Imsic::kSelEiDelivery, 1ULL);
    hart1_imsic->WriteIndirect(/*is_machine=*/false, prism::Imsic::kSelEieBase, 1ULL << 7);

    // Simulate a posted PCIe MSI-X write targeting hart 1's S-IMSIC `seteipnum_le`.
    board.IrqCtrl().WriteMsi(vm::kImsicSBase + vm::kImsicHartStride, 7U);
    EXPECT_TRUE(board.IrqCtrl().SeipPending(1U));
    EXPECT_FALSE(board.IrqCtrl().SeipPending(0U));

    const uint64_t topei = hart1_imsic->ClaimTopei(/*is_machine=*/false);
    EXPECT_EQ(topei, (7ULL << 16) | 7ULL);
    EXPECT_FALSE(board.IrqCtrl().SeipPending(1U));
  }
}

TEST(BoardFactoryTest, CreatesVirtAndSifiveUAndRejectsInvalidOptions) {
  // 0. Default CPU counts per `(GuestArch, BoardKind)`.
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::RISCV64, prism::BoardKind::VIRT), 1U);
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::RISCV64, prism::BoardKind::SIFIVE_U),
            2U);
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::AARCH64, prism::BoardKind::VIRT), 1U);

  // 1. `CreateBoard(BoardKind::VIRT)` produces a homogeneous `virt` board.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.arch = prism::GuestArch::RISCV64;
    cfg.kind = prism::BoardKind::VIRT;
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.isa_str = "rv64gc_zicntr_sstc";
    auto res = prism::CreateBoard(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    const prism::PlatformBoard& board = *res.Value();
    EXPECT_EQ(board.Arch(), prism::GuestArch::RISCV64);
    EXPECT_EQ(board.Kind(), prism::BoardKind::VIRT);
    EXPECT_EQ(board.Name(), "virt");
    EXPECT_EQ(board.CpuCount(), 2U);
    EXPECT_EQ(board.PrimaryAppCpuId(), 0U);
    EXPECT_EQ(board.CpuIsaProfile(0U), 0U);
    EXPECT_EQ(board.CpuIsaProfile(1U), 0U);
    const auto& virt_board = static_cast<const prism::VirtBoard&>(board);
    EXPECT_TRUE(virt_board.HartIsa(0U).HasSupervisor());
    EXPECT_EQ(virt_board.HartIsa(0U).MaxSatpMode(), 10U);
    EXPECT_NE(board.PrimaryConsole(), nullptr);
  }

  // 2. `CreateBoard(BoardKind::SIFIVE_U)` produces a heterogeneous FU540 board
  //    with E51 Hart 0 (M-only, no F/D, `satp` capped at 0) and U54 Harts 1..2
  //    (Sv39 ceiling = 8, `isa_profile = 1`), plus working GPIO reset/poweroff.
  {
    int reset_count = 0;
    int poweroff_code = -1;
    std::string uart_out;

    prism::PlatformBoardConfig cfg{};
    cfg.arch = prism::GuestArch::RISCV64;
    cfg.kind = prism::BoardKind::SIFIVE_U;
    cfg.ram_mb = 16;
    cfg.num_cpus = 3U;
    cfg.isa_str = "rv64gc_zicntr_sstc";
    cfg.uart_tx_callback = [&](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };
    cfg.on_reset = [&]() { ++reset_count; };
    cfg.on_poweroff = [&](int code) { poweroff_code = code; };

    auto res = prism::CreateBoard(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    prism::PlatformBoard& board = *res.Value();

    EXPECT_EQ(board.Arch(), prism::GuestArch::RISCV64);
    EXPECT_EQ(board.Kind(), prism::BoardKind::SIFIVE_U);
    EXPECT_EQ(board.Name(), "sifive_u");
    EXPECT_EQ(board.CpuCount(), 3U);
    EXPECT_EQ(board.PrimaryAppCpuId(), 1U);
    EXPECT_EQ(board.DefaultBootCmdline(), "console=ttySIF0 earlycon=sbi");
    EXPECT_NE(board.PrimaryConsole(), nullptr);

    // Heterogeneous ISA profiles: Hart 0 = E51, Harts 1..2 = U54.
    EXPECT_EQ(board.CpuIsaProfile(0U), 0U);
    EXPECT_EQ(board.CpuIsaProfile(1U), 1U);
    EXPECT_EQ(board.CpuIsaProfile(2U), 1U);
    const auto& fu540 = static_cast<const prism::SifiveUBoard&>(board);
    EXPECT_FALSE(fu540.HartIsa(0U).HasSupervisor());
    EXPECT_FALSE(fu540.HartIsa(0U).Has(prism::IsaExt::F));
    EXPECT_EQ(fu540.HartIsa(0U).MaxSatpMode(), 0U);
    EXPECT_TRUE(fu540.HartIsa(1U).HasSupervisor());
    EXPECT_TRUE(fu540.HartIsa(1U).Has(prism::IsaExt::D));
    EXPECT_EQ(fu540.HartIsa(1U).MaxSatpMode(), 8U);  // Sv39 cap.

    // Verify MMIO routing to SiFive UART0, CCache, PRCI, and GPIO pin 10/11.
    namespace sm = prism::sifive_u_map;
    ASSERT_TRUE(board.Bus().WritePhys(sm::kUart0Base + prism::SifiveUart::kRegTxData, 4U, 'U'));
    EXPECT_EQ(uart_out, "U");

    uint64_t ccache_cfg = 0ULL;
    ASSERT_TRUE(
        board.Bus().ReadPhys(sm::kCCacheBase + prism::SifiveCCache::kRegConfig, 4U, ccache_cfg));
    EXPECT_EQ(ccache_cfg, prism::SifiveCCache::kConfigValue);

    // Driving GPIO pin 10 LOW fires warm reset; pin 11 LOW fires poweroff(0).
    const uint32_t pin10 = 1U << sm::kGpioResetPin;
    const uint32_t pin11 = 1U << sm::kGpioPoweroffPin;
    ASSERT_TRUE(
        board.Bus().WritePhys(sm::kGpioBase + prism::SifiveGpio::kRegOutputEn, 4U, pin10 | pin11));
    EXPECT_EQ(reset_count, 0);
    EXPECT_EQ(poweroff_code, -1);

    ASSERT_TRUE(board.Bus().WritePhys(sm::kGpioBase + prism::SifiveGpio::kRegOutputVal, 4U, pin11));
    EXPECT_EQ(reset_count, 1);
    EXPECT_EQ(poweroff_code, -1);

    ASSERT_TRUE(board.Bus().WritePhys(sm::kGpioBase + prism::SifiveGpio::kRegOutputVal, 4U, pin10));
    EXPECT_EQ(poweroff_code, 0);

    // Heterogeneous GDB adapter: enumerates U54 CPU 1 CSRs and returns 0 on
    // E51 CPU 0 FPR/S-mode reads while rejecting writes to E51-unimplemented regs.
    std::vector<std::unique_ptr<prism::CpuContext>> harts;
    for (uint32_t h = 0U; h < board.CpuCount(); ++h) {
      harts.push_back(MakeTestCpuContext(board, h, /*smp_mode=*/true));
    }
    prism::MachineGdbAdapter gdb_adapter(harts, nullptr, nullptr, board.PrimaryAppCpuId());
    std::vector<uint8_t> reg_bytes;
    EXPECT_TRUE(gdb_adapter.ReadReg(/*cpu_id=*/0U, prism::kGdbRegFprBase, reg_bytes));
    EXPECT_EQ(reg_bytes, std::vector<uint8_t>(8U, 0U));
    EXPECT_FALSE(gdb_adapter.WriteReg(/*cpu_id=*/0U, prism::kGdbRegFprBase, reg_bytes));
    EXPECT_TRUE(
        gdb_adapter.ReadReg(/*cpu_id=*/0U, prism::kGdbRegCsrBase + prism::csr::kSatp, reg_bytes));
    EXPECT_EQ(reg_bytes, std::vector<uint8_t>(8U, 0U));
    EXPECT_FALSE(
        gdb_adapter.WriteReg(/*cpu_id=*/0U, prism::kGdbRegCsrBase + prism::csr::kSatp, reg_bytes));
  }

  // 3. `ValidateBoardConfig` accepts `--drive`/`--net` on `sifive_u` (wired to
  //    QSPI2 SD card and Cadence GEM), while rejecting invalid CPU counts and
  //    `virt`-only flags (`--aia`, `--vnc`, `--share`, `--audio`,
  //    `--console virtio`, explicit `--virtio-transport`).
  {
    prism::MachineConfig base{};
    base.platform.board_kind = prism::BoardKind::SIFIVE_U;
    base.platform.num_cpus = 2U;
    EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

    auto with_disk_and_net = base;
    with_disk_and_net.boot.disk_path = "disk.img";
    with_disk_and_net.platform.net_mode = prism::MachineConfig::NetMode::USER;
    EXPECT_TRUE(prism::ValidateBoardConfig(with_disk_and_net).IsOk());

    auto expect_invalid = [](const prism::MachineConfig& bad) {
      const prism::Status st = prism::ValidateBoardConfig(bad);
      EXPECT_FALSE(st.IsOk());
      EXPECT_EQ(st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
    };

    auto bad_smp1 = base;
    bad_smp1.platform.num_cpus = 1U;
    expect_invalid(bad_smp1);

    auto bad_smp6 = base;
    bad_smp6.platform.num_cpus = 6U;
    expect_invalid(bad_smp6);

    auto bad_aia = base;
    bad_aia.platform.aia_mode = prism::AiaMode::APLIC;
    expect_invalid(bad_aia);

    auto bad_vnc = base;
    bad_vnc.platform.vnc = prism::VncConfig{.port = 5900U};
    expect_invalid(bad_vnc);

    auto bad_audio = base;
    bad_audio.platform.audio = prism::AudioConfig{.kind = prism::AudioBackendKind::NULL_SINK};
    expect_invalid(bad_audio);

    auto bad_con = base;
    bad_con.platform.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
    expect_invalid(bad_con);

    auto bad_vt = base;
    bad_vt.platform.virtio_transport = prism::VirtioTransportMode::PCI;
    expect_invalid(bad_vt);
  }

  // 4. Multi-arch `(GuestArch, BoardKind)` routing for `AARCH64`:
  //    `(AARCH64, VIRT)` succeeds and builds `ArmVirtBoard`, while
  //    `(AARCH64, SIFIVE_U)` returns `INVALID_ARGUMENT` in both helpers.
  {
    prism::MachineConfig arm_virt{};
    arm_virt.platform.arch = prism::GuestArch::AARCH64;
    arm_virt.platform.board_kind = prism::BoardKind::VIRT;
    arm_virt.platform.num_cpus = 2U;
    EXPECT_TRUE(prism::ValidateBoardConfig(arm_virt).IsOk());

    prism::PlatformBoardConfig bcfg_virt{};
    bcfg_virt.arch = prism::GuestArch::AARCH64;
    bcfg_virt.kind = prism::BoardKind::VIRT;
    bcfg_virt.ram_mb = 32U;
    bcfg_virt.num_cpus = 2U;
    auto res_virt = prism::CreateBoard(bcfg_virt);
    ASSERT_TRUE(res_virt.IsOk());
    EXPECT_EQ(res_virt.Value()->Arch(), prism::GuestArch::AARCH64);
    EXPECT_EQ(res_virt.Value()->Kind(), prism::BoardKind::VIRT);
    EXPECT_EQ(res_virt.Value()->CpuCount(), 2U);

    prism::MachineConfig arm_fu540{};
    arm_fu540.platform.arch = prism::GuestArch::AARCH64;
    arm_fu540.platform.board_kind = prism::BoardKind::SIFIVE_U;
    arm_fu540.platform.num_cpus = 2U;
    const prism::Status st_fu540 = prism::ValidateBoardConfig(arm_fu540);
    EXPECT_FALSE(st_fu540.IsOk());
    EXPECT_EQ(st_fu540.Code(), prism::ErrorCode::INVALID_ARGUMENT);

    prism::PlatformBoardConfig bcfg_fu540{};
    bcfg_fu540.arch = prism::GuestArch::AARCH64;
    bcfg_fu540.kind = prism::BoardKind::SIFIVE_U;
    bcfg_fu540.num_cpus = 2U;
    auto res_fu540 = prism::CreateBoard(bcfg_fu540);
    EXPECT_FALSE(res_fu540.IsOk());
    EXPECT_EQ(res_fu540.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
}

TEST(MachineComponentsTest, X86Q35BoardDefaultsValidationAndBootArgs) {
  // 1. `BoardKind::Q35` identity and per-arch CLI defaults.
  EXPECT_EQ(prism::BoardKindName(prism::BoardKind::Q35), "q35");
  EXPECT_EQ(prism::ParseBoardKind("q35"), prism::BoardKind::Q35);
  EXPECT_EQ(prism::DefaultBoardKindForArch(prism::GuestArch::X86_64), prism::BoardKind::Q35);
  EXPECT_EQ(prism::DefaultBoardKindForArch(prism::GuestArch::RISCV64), prism::BoardKind::VIRT);
  EXPECT_EQ(prism::DefaultBoardKindForArch(prism::GuestArch::AARCH64), prism::BoardKind::VIRT);
  EXPECT_EQ(prism::DefaultIsaForArch(prism::GuestArch::RISCV64), prism::kDefaultRiscv64Isa);
  EXPECT_TRUE(prism::DefaultIsaForArch(prism::GuestArch::AARCH64).empty());
  EXPECT_TRUE(prism::DefaultIsaForArch(prism::GuestArch::X86_64).empty());
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::X86_64, prism::BoardKind::Q35), 1U);

  // 2. Valid `X86_64 + Q35` configs (`jit` and `ir-interp`, SMP `1..kMaxCpus`,
  //    default or explicit PCI VirtIO).
  prism::MachineConfig base{};
  base.platform.arch = prism::GuestArch::X86_64;
  base.platform.board_kind = prism::BoardKind::Q35;
  base.platform.isa_str.clear();
  base.platform.num_cpus = 1U;
  base.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

  auto valid_ir = base;
  valid_ir.platform.exec_mode = prism::MachineConfig::ExecMode::IR_INTERP;
  valid_ir.platform.num_cpus = prism::kMaxCpus;
  valid_ir.platform.virtio_transport = prism::VirtioTransportMode::PCI;
  EXPECT_TRUE(prism::ValidateBoardConfig(valid_ir).IsOk());

  // 3. Disallowed arch/board pairs and feature flags.
  auto expect_invalid = [](const prism::MachineConfig& bad) {
    const prism::Status st = prism::ValidateBoardConfig(bad);
    EXPECT_FALSE(st.IsOk());
    EXPECT_EQ(st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
  };

  auto x86_virt = base;
  x86_virt.platform.board_kind = prism::BoardKind::VIRT;
  expect_invalid(x86_virt);

  auto x86_fu540 = base;
  x86_fu540.platform.board_kind = prism::BoardKind::SIFIVE_U;
  expect_invalid(x86_fu540);

  auto rv_q35 = base;
  rv_q35.platform.arch = prism::GuestArch::RISCV64;
  expect_invalid(rv_q35);

  auto arm_q35 = base;
  arm_q35.platform.arch = prism::GuestArch::AARCH64;
  expect_invalid(arm_q35);

  auto bad_smp0 = base;
  bad_smp0.platform.num_cpus = 0U;
  expect_invalid(bad_smp0);

  auto bad_smp_hi = base;
  bad_smp_hi.platform.num_cpus = prism::kMaxCpus + 1U;
  expect_invalid(bad_smp_hi);

  auto with_bios = base;
  with_bios.boot.bios_path = "bios.bin";
  expect_invalid(with_bios);

  auto with_aia_aplic = base;
  with_aia_aplic.platform.aia_mode = prism::AiaMode::APLIC;
  expect_invalid(with_aia_aplic);

  auto with_aia_imsic = base;
  with_aia_imsic.platform.aia_mode = prism::AiaMode::APLIC_IMSIC;
  expect_invalid(with_aia_imsic);

  auto with_mmio = base;
  with_mmio.platform.virtio_transport = prism::VirtioTransportMode::MMIO;
  expect_invalid(with_mmio);

  auto with_hvf = base;
  with_hvf.platform.exec_mode = prism::MachineConfig::ExecMode::HVF;
  expect_invalid(with_hvf);

  auto with_kvm = base;
  with_kvm.platform.exec_mode = prism::MachineConfig::ExecMode::KVM;
  expect_invalid(with_kvm);

  // 4. `CreateBoard` instantiates `X86Q35Board` for `X86_64 + Q35` and returns
  //    `INVALID_ARGUMENT` for mismatched `(arch, kind)` pairs.
  prism::PlatformBoardConfig bcfg{};
  bcfg.arch = prism::GuestArch::X86_64;
  bcfg.kind = prism::BoardKind::Q35;
  bcfg.ram_mb = 4U;
  bcfg.num_cpus = 1U;
  auto q35_res = prism::CreateBoard(bcfg);
  ASSERT_TRUE(q35_res.IsOk()) << q35_res.GetStatus().Message();
  EXPECT_EQ(q35_res.Value()->Arch(), prism::GuestArch::X86_64);
  EXPECT_EQ(q35_res.Value()->Kind(), prism::BoardKind::Q35);
  EXPECT_EQ(q35_res.Value()->Name(), "q35");
  EXPECT_NE(q35_res.Value()->PrimaryConsole(), nullptr);

  auto expect_create_invalid = [](prism::GuestArch arch, prism::BoardKind kind) {
    prism::PlatformBoardConfig cfg{};
    cfg.arch = arch;
    cfg.kind = kind;
    cfg.num_cpus = 1U;
    auto res = prism::CreateBoard(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  };
  expect_create_invalid(prism::GuestArch::X86_64, prism::BoardKind::VIRT);
  expect_create_invalid(prism::GuestArch::X86_64, prism::BoardKind::SIFIVE_U);
  expect_create_invalid(prism::GuestArch::RISCV64, prism::BoardKind::Q35);
  expect_create_invalid(prism::GuestArch::AARCH64, prism::BoardKind::Q35);

  // 5. Arch-neutral `arch_boot_args` defaults to all zeros and carries 4
  //    independent 64-bit handoff values.
  const prism::PlatformBootInfo default_plat_boot{};
  EXPECT_EQ(default_plat_boot.arch_boot_args, (std::array<uint64_t, 4>{0ULL, 0ULL, 0ULL, 0ULL}));

  prism::CpuBootParams cpu_boot{};
  EXPECT_EQ(cpu_boot.arch_boot_args, (std::array<uint64_t, 4>{0ULL, 0ULL, 0ULL, 0ULL}));
  cpu_boot.arch_boot_args = {
      0x0001'0000ULL,
      0x0002'0000ULL,
      0x0003'0000ULL,
      0xDEAD'BEEF'CAFE'BABEULL,
  };
  EXPECT_EQ(cpu_boot.arch_boot_args[0], 0x0001'0000ULL);
  EXPECT_EQ(cpu_boot.arch_boot_args[1], 0x0002'0000ULL);
  EXPECT_EQ(cpu_boot.arch_boot_args[2], 0x0003'0000ULL);
  EXPECT_EQ(cpu_boot.arch_boot_args[3], 0xDEAD'BEEF'CAFE'BABEULL);
}

// Minimal arch-neutral `ArchCpu` double exercising `ExecutionEngine`'s
// post-instruction guest debug hooks (`SetGuestDebugSingleStep`,
// `CheckAndDeliverPostInsnDebug`) and deferred post-access replay contract
// (`NeedsPostAccessDebugReplay`) across both `IrInterpExecutionEngine` and
// `JitExecutionEngine`.
class MockDebugArchCpu final : public prism::ArchCpu {
 public:
  static constexpr prism::Addr kBasePc = 0x1000ULL;
  static constexpr prism::Addr kWatchedPc = 0x1004ULL;
  static constexpr prism::Addr kDebugHandlerPc = 0x9000ULL;
  static constexpr uint64_t kDeferredReplayTrapCode = 0x1001ULL;
  static constexpr uint64_t kSyncFaultTrapCode = 0x0013ULL;

  enum class InsnAction : uint8_t {
    NORMAL = 0,
    SYNC_TRAP = 1,
    HOST_GDB_WATCH = 2,
    DEFERRED_DATA_WATCH = 3,
    DEFERRED_THEN_HOST_GDB_WATCH = 4,
  };

  static uint64_t StepHelper(prism::CpuState* cpu, uint64_t insn_pc, uint64_t insns_so_far,
                             uint64_t /*a2*/, uint64_t /*a3*/) {
    auto* self = static_cast<MockDebugArchCpu*>(cpu->machine_ptr);
    self->helper_pcs.push_back(insn_pc);
    self->helper_saw_single_step.push_back(self->single_step_active);

    const InsnAction act =
        (insn_pc == self->special_pc) ? self->special_action : InsnAction::NORMAL;

    if (act == InsnAction::HOST_GDB_WATCH) {
      cpu->pc = insn_pc;
      cpu->instret += insns_so_far;
      cpu->debug_exit_pending = true;
      return 0ULL;
    }

    if (act == InsnAction::SYNC_TRAP) {
      cpu->pc = insn_pc;
      cpu->instret += insns_so_far;
      cpu->trap_pending = true;
      cpu->pending_trap = prism::TrapCause::RawException(kSyncFaultTrapCode, 0xDEADULL);
      return 0ULL;
    }

    if (act == InsnAction::DEFERRED_DATA_WATCH) {
      if (!self->single_step_active || self->always_request_replay) {
        cpu->pc = insn_pc;
        cpu->instret += insns_so_far;
        cpu->trap_pending = true;
        cpu->pending_trap = prism::TrapCause::RawException(kDeferredReplayTrapCode, 0x2000ULL);
        return 0ULL;
      }
      // Single-step replay: commit architectural side effect and latch post-access debug.
      cpu->gpr[2] = 42ULL;
      self->pending_data_watch = true;
      return 0ULL;
    }

    if (act == InsnAction::DEFERRED_THEN_HOST_GDB_WATCH) {
      if (!self->single_step_active) {
        cpu->pc = insn_pc;
        cpu->instret += insns_so_far;
        cpu->trap_pending = true;
        cpu->pending_trap = prism::TrapCause::RawException(kDeferredReplayTrapCode, 0x2000ULL);
        return 0ULL;
      }
      // During replay, a host GDB watchpoint on the same instruction takes priority.
      cpu->pc = insn_pc;
      cpu->instret += insns_so_far;
      cpu->debug_exit_pending = true;
      return 0ULL;
    }

    cpu->gpr[1] += 1ULL;
    return 0ULL;
  }

  static uint64_t DummySlowPath(prism::CpuState* /*cpu*/, uint64_t /*a0*/, uint64_t /*a1*/,
                                uint64_t /*a2*/, uint64_t /*a3*/) {
    return 0ULL;
  }

  prism::GuestArch Arch() const noexcept override { return prism::GuestArch::RISCV64; }
  uint8_t ActivePrivBank(const prism::CpuState& /*cpu*/) const noexcept override { return 0U; }
  std::string_view PrivModeLabel(const prism::CpuState& /*cpu*/) const noexcept override {
    return "M";
  }
  uint32_t MaxTbInsns() const noexcept override { return 8U; }

  prism::JitSlowPathHelpers SlowPathHelpers() const noexcept override {
    return prism::JitSlowPathHelpers{
        .load_slow = &DummySlowPath,
        .store_slow = &DummySlowPath,
        .cache_zero_64 = &DummySlowPath,
    };
  }
  const prism::IrRuntimeHooks& IrHooks() const noexcept override { return ir_hooks_; }
  void BindRuntimeHooks(prism::CpuContext& ctx, const prism::CpuRuntimeHooks& /*hooks*/) override {
    ctx.cpu.machine_ptr = this;
  }

  bool HasExecTriggerOnPage(const prism::CpuState& /*cpu*/,
                            prism::Addr /*pc*/) const noexcept override {
    return exec_trigger_on_page;
  }

  bool CheckAndDeliverExecTrigger(prism::CpuContext& /*ctx*/, bool /*trace_trap*/,
                                  spdlog::logger* /*logger*/) override {
    ++exec_trigger_checks;
    return false;
  }

  void SetGuestDebugSingleStep(bool active) noexcept override {
    single_step_active = active;
    single_step_transitions.push_back(active);
  }

  bool CheckAndDeliverPostInsnDebug(prism::CpuContext& ctx, bool retired_without_trap,
                                    bool /*trace_trap*/, spdlog::logger* /*logger*/) override {
    post_insn_retired_flags.push_back(retired_without_trap);
    events.push_back(retired_without_trap ? "post_insn:retired" : "post_insn:trap");
    if (!retired_without_trap) {
      pending_data_watch = false;
      return false;
    }
    if (deliver_post_insn_debug || pending_data_watch) {
      pending_data_watch = false;
      ctx.cpu.pc = kDebugHandlerPc;
      return true;
    }
    return false;
  }

  bool NeedsPostAccessDebugReplay(const prism::CpuState& cpu) const noexcept override {
    ++needs_replay_checks;
    return cpu.trap_pending && cpu.pending_trap.code == kDeferredReplayTrapCode;
  }

  prism::TbFetchResult PrepareTbFetch(
      prism::CpuContext& /*ctx*/, prism::Addr pc, bool /*has_breakpoints*/, uint8_t /*isa_profile*/,
      bool /*mark_before_lookup*/,
      const std::function<void(prism::CpuContext&, prism::Addr)>& /*mark_code_page*/,
      bool /*trace_trap*/, spdlog::logger* /*logger*/) override {
    if (force_non_cacheable) {
      return prism::TbFetchResult{.outcome = prism::TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK};
    }
    return prism::TbFetchResult{
        .outcome = prism::TbFetchResult::Outcome::READY,
        .phys_pc = pc,
        .phys_page1 = prism::kInvalidPhysPage,
        .spec_flags = 0U,
        .allow_pcrel = false,
    };
  }

  prism::IrBlock TranslateBlock(prism::CpuContext& /*ctx*/, prism::Addr pc,
                                const std::unordered_set<prism::Addr>* /*breakpoints*/,
                                uint32_t max_insns_override, uint32_t /*spec_flags*/) override {
    const uint32_t count = (max_insns_override == 1U) ? 1U : multi_insn_count;
    prism::IrBlock block{};
    block.start_pc = pc;
    block.guest_insn_count = count;
    block.pcrel = false;

    prism::IrTemp next_temp = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
      const prism::Addr insn_pc = pc + (static_cast<prism::Addr>(i) * 4ULL);
      const prism::IrTemp t_pc = next_temp++;
      const prism::IrTemp t_insns = next_temp++;

      prism::IrInst c_pc{};
      c_pc.op = prism::IrOp::CONST_I64;
      c_pc.dst = t_pc;
      c_pc.imm = insn_pc;
      block.insts.push_back(c_pc);

      prism::IrInst c_insns{};
      c_insns.op = prism::IrOp::CONST_I64;
      c_insns.dst = t_insns;
      c_insns.imm = i;
      block.insts.push_back(c_insns);

      prism::IrInst call{};
      call.op = prism::IrOp::CALL_HELPER;
      call.dst = prism::kInvalidTemp;
      call.imm = reinterpret_cast<uint64_t>(&StepHelper);
      call.subop = static_cast<uint8_t>(prism::CallHelperEffect::CLOBBER_ALL);
      call.helper_argc = 2U;
      call.helper_args[0] = t_pc;
      call.helper_args[1] = t_insns;
      call.guest_pc = insn_pc;
      call.insns_so_far = static_cast<uint16_t>(i);
      block.insts.push_back(call);
    }

    prism::IrInst exit_inst{};
    exit_inst.op = prism::IrOp::EXIT_DIRECT;
    exit_inst.subop = 0U;
    exit_inst.imm = pc + (static_cast<prism::Addr>(count) * 4ULL);
    exit_inst.insns_so_far = static_cast<uint16_t>(count);
    block.insts.push_back(exit_inst);

    block.temp_count = next_temp;
    return block;
  }

  void DeliverPendingTrap(prism::CpuContext& /*ctx*/, const prism::TrapCause& trap,
                          bool /*trace_trap*/, spdlog::logger* /*logger*/) override {
    delivered_traps.push_back(trap);
    events.push_back("deliver_trap");
  }

  bool DeliverPendingIrq(prism::CpuContext& /*ctx*/, bool /*trace_irq*/,
                         spdlog::logger* /*logger*/) override {
    return false;
  }

  bool IsWfiRequested() const noexcept override { return false; }
  void ClearWfiRequested() noexcept override {}
  bool HasWfiWakeEvent() const noexcept override { return false; }
  uint64_t SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept override {
    cpu_timer_deadline_out = UINT64_MAX;
    return 0ULL;
  }
  bool ComputeNextTimerDeadline(uint64_t /*timer_now*/, uint64_t /*board_timer_cmp*/,
                                bool /*board_timer_cmp_valid*/,
                                uint64_t& next_deadline_out) const noexcept override {
    next_deadline_out = UINT64_MAX;
    return false;
  }

  void ResetToBoot(prism::CpuContext& /*ctx*/, const prism::CpuBootParams& /*boot*/,
                   bool /*is_warm_reboot*/) override {}
  void FlushAllTlb(prism::CpuContext& /*ctx*/) override {}
  void SetGdbWatchpoints(const std::vector<prism::Watchpoint>* /*watchpoints*/) override {}
  void SetSuppressWatchpointsOnce(bool /*suppress*/) noexcept override {}
  prism::WatchpointHit LastWatchpointHit() const noexcept override { return {}; }
  std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap() const override { return {}; }
  uint32_t GdbCoreRegCount() const noexcept override { return 0U; }
  size_t GdbCoreRegByteSize(uint32_t /*regnum*/) const noexcept override { return 8U; }
  bool ReadGdbReg(const prism::CpuContext& /*ctx*/, uint32_t /*regnum*/,
                  std::vector<uint8_t>& /*out*/) const override {
    return false;
  }
  bool WriteGdbReg(prism::CpuContext& /*ctx*/, uint32_t /*regnum*/,
                   std::span<const uint8_t> /*data*/) override {
    return false;
  }
  bool DebugReadMemory(const prism::CpuContext& /*ctx*/, prism::Addr /*vaddr*/, size_t /*len*/,
                       std::vector<uint8_t>& /*out*/) const override {
    return false;
  }
  bool DebugWriteMemory(const prism::CpuContext& /*ctx*/, prism::Addr /*vaddr*/,
                        std::span<const uint8_t> /*data*/) override {
    return false;
  }
  std::string FormatThreadExtraInfo(const prism::CpuContext& /*ctx*/) const override { return ""; }

  void ResetObservations() {
    single_step_active = false;
    pending_data_watch = false;
    exec_trigger_checks = 0U;
    needs_replay_checks = 0U;
    helper_pcs.clear();
    helper_saw_single_step.clear();
    single_step_transitions.clear();
    post_insn_retired_flags.clear();
    delivered_traps.clear();
    events.clear();
  }

  // Configuration knobs.
  bool exec_trigger_on_page = false;
  bool force_non_cacheable = false;
  bool deliver_post_insn_debug = false;
  bool always_request_replay = false;
  uint32_t multi_insn_count = 2U;
  prism::Addr special_pc = kBasePc;
  InsnAction special_action = InsnAction::NORMAL;

  // Live state & recorded observations.
  bool single_step_active = false;
  bool pending_data_watch = false;
  uint32_t exec_trigger_checks = 0U;
  mutable uint32_t needs_replay_checks = 0U;
  std::vector<prism::Addr> helper_pcs;
  std::vector<bool> helper_saw_single_step;
  std::vector<bool> single_step_transitions;
  std::vector<bool> post_insn_retired_flags;
  std::vector<prism::TrapCause> delivered_traps;
  std::vector<std::string> events;

 private:
  prism::IrRuntimeHooks ir_hooks_{};
};

TEST(MachineComponentsTest, PostInsnDebugHooksRespectTrapAndHostGdbPriority) {
  auto make_ctx = [](MockDebugArchCpu*& arch_out) {
    auto ctx = std::make_unique<prism::CpuContext>(0U);
    auto mock = std::make_unique<MockDebugArchCpu>();
    arch_out = mock.get();
    ctx->arch = std::move(mock);
    prism::CpuRuntimeHooks hooks{};
    ctx->arch->BindRuntimeHooks(*ctx, hooks);
    ctx->cpu.tlb_ptr = ctx->tlb.Data();
    return ctx;
  };

  prism::ExecutionOptions opts{};
  opts.code_cache_bytes = 2ULL * 1024ULL * 1024ULL;
  prism::AddressSpace dummy_bus(/*dram_base=*/0x0ULL, /*dram_size=*/64ULL * 1024ULL);
  prism::ExecutionCallbacks cbs{};

  auto run_suite = [&](bool use_jit) {
    MockDebugArchCpu* mock = nullptr;
    auto ctx = make_ctx(mock);
    if (use_jit) {
      auto jit_res = prism::CreateJitExecutionEngine(*ctx, dummy_bus, opts, cbs);
      ASSERT_TRUE(jit_res.IsOk()) << jit_res.GetStatus().Message();
      ctx->engine = std::move(jit_res).Value();
    } else {
      ctx->engine = prism::CreateIrInterpExecutionEngine(opts);
    }

    // 1. Clean retirement under single-step (`HasExecTriggerOnPage == true`):
    //    `SetGuestDebugSingleStep(true)` is active during `RunIrBlock` and
    //    restored to `false` on exit; when `CheckAndDeliverPostInsnDebug`
    //    delivers a guest debug exception, `exec_budget` is zeroed so the slice
    //    breaks cleanly after 1 instruction instead of looping `slice_budget`.
    mock->ResetObservations();
    mock->exec_trigger_on_page = true;
    mock->deliver_post_insn_debug = true;
    mock->special_action = MockDebugArchCpu::InsnAction::NORMAL;
    ctx->cpu.pc = MockDebugArchCpu::kBasePc;
    ctx->cpu.instret = 0ULL;
    ctx->cpu.gpr[1] = 0ULL;
    ctx->cpu.exec_budget = 64;

    auto res1 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
    ASSERT_TRUE(res1.IsOk()) << res1.GetStatus().Message();
    EXPECT_FALSE(res1.Value().hit_watchpoint);
    EXPECT_EQ(ctx->cpu.instret, 1ULL);
    EXPECT_EQ(ctx->cpu.gpr[1], 1ULL);
    EXPECT_EQ(ctx->cpu.pc, MockDebugArchCpu::kDebugHandlerPc);
    EXPECT_EQ(ctx->cpu.exec_budget, 0);
    EXPECT_FALSE(mock->single_step_active);
    EXPECT_EQ(mock->helper_saw_single_step, (std::vector<bool>{true}));
    EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
    EXPECT_EQ(mock->post_insn_retired_flags, (std::vector<bool>{true}));
    EXPECT_TRUE(mock->delivered_traps.empty());

    // 2. Synchronous trap (`retired_without_trap == false`):
    //    `CheckAndDeliverPostInsnDebug(ctx, false, ...)` runs BEFORE
    //    `DeliverPendingTrap(...)`, and single-step context is restored.
    mock->ResetObservations();
    mock->exec_trigger_on_page = true;
    mock->deliver_post_insn_debug = true;
    mock->special_pc = MockDebugArchCpu::kBasePc;
    mock->special_action = MockDebugArchCpu::InsnAction::SYNC_TRAP;
    ctx->cpu.pc = MockDebugArchCpu::kBasePc;
    ctx->cpu.instret = 0ULL;
    ctx->cpu.exec_budget = 64;

    auto res2 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
    ASSERT_TRUE(res2.IsOk()) << res2.GetStatus().Message();
    EXPECT_FALSE(res2.Value().hit_watchpoint);
    EXPECT_FALSE(ctx->cpu.trap_pending);
    EXPECT_FALSE(mock->single_step_active);
    EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
    EXPECT_EQ(mock->post_insn_retired_flags, (std::vector<bool>{false}));
    ASSERT_EQ(mock->delivered_traps.size(), 1U);
    EXPECT_EQ(mock->delivered_traps[0].code, MockDebugArchCpu::kSyncFaultTrapCode);
    EXPECT_EQ(mock->delivered_traps[0].tval, 0xDEADULL);
    EXPECT_EQ(mock->events, (std::vector<std::string>{"post_insn:trap", "deliver_trap"}));

    // 3. Host GDB watchpoint priority (`debug_exit_pending == true`):
    //    `CheckAndDeliverPostInsnDebug`, `NeedsPostAccessDebugReplay`, and
    //    `DeliverPendingTrap` are ALL skipped; `debug_exit_pending` is cleared;
    //    `hit_watchpoint` is `true`; single-step context is restored.
    mock->ResetObservations();
    mock->exec_trigger_on_page = true;
    mock->deliver_post_insn_debug = true;
    mock->special_pc = MockDebugArchCpu::kBasePc;
    mock->special_action = MockDebugArchCpu::InsnAction::HOST_GDB_WATCH;
    ctx->cpu.pc = MockDebugArchCpu::kBasePc;
    ctx->cpu.instret = 0ULL;

    auto res3 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
    ASSERT_TRUE(res3.IsOk()) << res3.GetStatus().Message();
    EXPECT_TRUE(res3.Value().hit_watchpoint);
    EXPECT_FALSE(ctx->cpu.debug_exit_pending);
    EXPECT_FALSE(mock->single_step_active);
    EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
    EXPECT_TRUE(mock->post_insn_retired_flags.empty());
    EXPECT_EQ(mock->needs_replay_checks, 0U);
    EXPECT_TRUE(mock->delivered_traps.empty());
    // 4. In JIT mode, `NON_CACHEABLE_FALLBACK` (`HandleNonCacheableFallback`)
    //    routes through `RunIrInterpBlock(..., max_insns_override = 1U)` and
    //    invokes `SetGuestDebugSingleStep` + `CheckAndDeliverPostInsnDebug`.
    if (use_jit) {
      mock->ResetObservations();
      mock->exec_trigger_on_page = false;
      mock->force_non_cacheable = true;
      mock->deliver_post_insn_debug = true;
      mock->special_action = MockDebugArchCpu::InsnAction::NORMAL;
      ctx->cpu.pc = MockDebugArchCpu::kBasePc;
      ctx->cpu.instret = 0ULL;
      ctx->cpu.gpr[1] = 0ULL;
      ctx->cpu.exec_budget = 64;
      ctx->engine->FlushAll(*ctx);

      auto res4 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
      ASSERT_TRUE(res4.IsOk()) << res4.GetStatus().Message();
      EXPECT_FALSE(res4.Value().hit_watchpoint);
      EXPECT_EQ(ctx->cpu.instret, 1ULL);
      EXPECT_EQ(ctx->cpu.gpr[1], 1ULL);
      EXPECT_EQ(ctx->cpu.pc, MockDebugArchCpu::kDebugHandlerPc);
      EXPECT_EQ(ctx->cpu.exec_budget, 0);
      EXPECT_FALSE(mock->single_step_active);
      EXPECT_EQ(mock->helper_saw_single_step, (std::vector<bool>{true}));
      EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
      EXPECT_EQ(mock->post_insn_retired_flags, (std::vector<bool>{true}));
      mock->force_non_cacheable = false;
    }
  };

  run_suite(/*use_jit=*/false);
  if (prism::HostHasJitBackend()) {
    run_suite(/*use_jit=*/true);
  }
}

TEST(MachineComponentsTest, DeferredPostAccessDebugReplayInIrInterpAndJit) {
  auto make_ctx = [](MockDebugArchCpu*& arch_out) {
    auto ctx = std::make_unique<prism::CpuContext>(0U);
    auto mock = std::make_unique<MockDebugArchCpu>();
    arch_out = mock.get();
    ctx->arch = std::move(mock);
    prism::CpuRuntimeHooks hooks{};
    ctx->arch->BindRuntimeHooks(*ctx, hooks);
    ctx->cpu.tlb_ptr = ctx->tlb.Data();
    return ctx;
  };

  prism::ExecutionOptions opts{};
  opts.code_cache_bytes = 2ULL * 1024ULL * 1024ULL;
  prism::AddressSpace dummy_bus(/*dram_base=*/0x0ULL, /*dram_size=*/64ULL * 1024ULL);
  prism::ExecutionCallbacks cbs{};

  auto run_replay_suite = [&](bool use_jit) {
    MockDebugArchCpu* mock = nullptr;
    auto ctx = make_ctx(mock);
    if (use_jit) {
      auto jit_res = prism::CreateJitExecutionEngine(*ctx, dummy_bus, opts, cbs);
      ASSERT_TRUE(jit_res.IsOk()) << jit_res.GetStatus().Message();
      ctx->engine = std::move(jit_res).Value();
    } else {
      ctx->engine = prism::CreateIrInterpExecutionEngine(opts);
    }

    // 1. Multi-instruction TB (`0x1000` normal, `0x1004` deferred data watch):
    //    First pass executes `0x1000` and aborts `0x1004` before committing;
    //    `ExecutionEngine` clears `trap_pending` and replays `0x1004` with
    //    `SetGuestDebugSingleStep(true)`, committing `gpr[2] = 42` and then
    //    delivering the post-access debug trap via `CheckAndDeliverPostInsnDebug`.
    mock->ResetObservations();
    mock->exec_trigger_on_page = false;
    mock->deliver_post_insn_debug = false;
    mock->always_request_replay = false;
    mock->multi_insn_count = 2U;
    mock->special_pc = MockDebugArchCpu::kWatchedPc;
    mock->special_action = MockDebugArchCpu::InsnAction::DEFERRED_DATA_WATCH;
    ctx->cpu.pc = MockDebugArchCpu::kBasePc;
    ctx->cpu.instret = 0ULL;
    ctx->cpu.gpr[1] = 0ULL;
    ctx->cpu.gpr[2] = 0ULL;

    auto res1 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
    ASSERT_TRUE(res1.IsOk()) << res1.GetStatus().Message();
    EXPECT_FALSE(res1.Value().hit_watchpoint);
    EXPECT_FALSE(ctx->cpu.trap_pending);
    EXPECT_EQ(ctx->cpu.gpr[1], 1ULL);
    EXPECT_EQ(ctx->cpu.gpr[2], 42ULL);
    EXPECT_EQ(ctx->cpu.instret, 2ULL);
    EXPECT_EQ(ctx->cpu.pc, MockDebugArchCpu::kDebugHandlerPc);
    EXPECT_EQ(ctx->cpu.exec_budget, 0);
    EXPECT_FALSE(mock->single_step_active);
    EXPECT_EQ(mock->helper_pcs,
              (std::vector<prism::Addr>{MockDebugArchCpu::kBasePc, MockDebugArchCpu::kWatchedPc,
                                        MockDebugArchCpu::kWatchedPc}));
    EXPECT_EQ(mock->helper_saw_single_step, (std::vector<bool>{false, false, true}));
    EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
    EXPECT_EQ(mock->post_insn_retired_flags, (std::vector<bool>{true}));
    EXPECT_TRUE(mock->delivered_traps.empty());

    // 2. Host GDB watchpoint encountered during deferred replay still wins
    //    over guest post-access debug and propagates `hit_watchpoint == true`.
    mock->ResetObservations();
    mock->special_pc = MockDebugArchCpu::kWatchedPc;
    mock->special_action = MockDebugArchCpu::InsnAction::DEFERRED_THEN_HOST_GDB_WATCH;
    ctx->cpu.pc = MockDebugArchCpu::kBasePc;
    ctx->cpu.instret = 0ULL;
    ctx->cpu.gpr[1] = 0ULL;
    ctx->cpu.gpr[2] = 0ULL;
    ctx->engine->FlushAll(*ctx);

    auto res2 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
    ASSERT_TRUE(res2.IsOk()) << res2.GetStatus().Message();
    EXPECT_TRUE(res2.Value().hit_watchpoint);
    EXPECT_FALSE(ctx->cpu.debug_exit_pending);
    EXPECT_FALSE(ctx->cpu.trap_pending);
    EXPECT_EQ(ctx->cpu.pc, MockDebugArchCpu::kWatchedPc);
    EXPECT_EQ(ctx->cpu.instret, 1ULL);
    EXPECT_FALSE(mock->single_step_active);
    EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
    EXPECT_TRUE(mock->post_insn_retired_flags.empty());
    EXPECT_TRUE(mock->delivered_traps.empty());

    // 3. Recursion guard (`!is_debug_replay`): even if `NeedsPostAccessDebugReplay`
    //    stays `true` during the replay step itself, `RunIrInterpBlock` replays
    //    at most once and falls back to `CheckAndDeliverPostInsnDebug(..., false)`
    //    + `DeliverPendingTrap(...)` without recursing infinitely.
    mock->ResetObservations();
    mock->always_request_replay = true;
    mock->special_pc = MockDebugArchCpu::kWatchedPc;
    mock->special_action = MockDebugArchCpu::InsnAction::DEFERRED_DATA_WATCH;
    ctx->cpu.pc = MockDebugArchCpu::kBasePc;
    ctx->cpu.instret = 0ULL;
    ctx->cpu.gpr[1] = 0ULL;
    ctx->cpu.gpr[2] = 0ULL;
    ctx->engine->FlushAll(*ctx);

    auto res3 = ctx->engine->RunSlice(*ctx, /*slice_budget=*/64ULL, nullptr);
    ASSERT_TRUE(res3.IsOk()) << res3.GetStatus().Message();
    EXPECT_FALSE(res3.Value().hit_watchpoint);
    EXPECT_FALSE(ctx->cpu.trap_pending);
    EXPECT_FALSE(mock->single_step_active);
    EXPECT_EQ(mock->helper_pcs,
              (std::vector<prism::Addr>{MockDebugArchCpu::kBasePc, MockDebugArchCpu::kWatchedPc,
                                        MockDebugArchCpu::kWatchedPc}));
    EXPECT_EQ(mock->single_step_transitions, (std::vector<bool>{true, false}));
    EXPECT_EQ(mock->post_insn_retired_flags, (std::vector<bool>{false}));
    ASSERT_EQ(mock->delivered_traps.size(), 1U);
    EXPECT_EQ(mock->delivered_traps[0].code, MockDebugArchCpu::kDeferredReplayTrapCode);
    EXPECT_EQ(mock->events, (std::vector<std::string>{"post_insn:trap", "deliver_trap"}));
  };

  run_replay_suite(/*use_jit=*/false);
  if (prism::HostHasJitBackend()) {
    run_replay_suite(/*use_jit=*/true);
  }
}

TEST(MachineComponentsTest, BoardDescriptorLookupAndValidationRules) {
  using ExecMode = prism::MachineConfig::ExecMode;
  using Transport = prism::VirtioTransportMode;

  // 1. Valid `(GuestArch, BoardKind)` descriptors exist with non-null
  //    board-owned validation and factory hooks.
  const prism::BoardDescriptor* rv_virt =
      prism::FindBoardDescriptor(prism::GuestArch::RISCV64, prism::BoardKind::VIRT);
  ASSERT_NE(rv_virt, nullptr);
  EXPECT_EQ(rv_virt->name, "virt");
  EXPECT_EQ(rv_virt->default_cpus, 1U);
  EXPECT_TRUE(rv_virt->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(rv_virt->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_FALSE(rv_virt->SupportsExecMode(ExecMode::HVF));
  EXPECT_FALSE(rv_virt->SupportsExecMode(ExecMode::KVM));
  EXPECT_TRUE(rv_virt->SupportsVirtio());
  EXPECT_TRUE(rv_virt->SupportsVirtioTransport(Transport::PCI));
  EXPECT_TRUE(rv_virt->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(rv_virt->validate_fn, nullptr);
  EXPECT_NE(rv_virt->create_fn, nullptr);

  const prism::BoardDescriptor* rv_fu540 =
      prism::FindBoardDescriptor(prism::GuestArch::RISCV64, prism::BoardKind::SIFIVE_U);
  ASSERT_NE(rv_fu540, nullptr);
  EXPECT_EQ(rv_fu540->name, "sifive_u");
  EXPECT_EQ(rv_fu540->min_cpus, 2U);
  EXPECT_EQ(rv_fu540->max_cpus, 5U);
  EXPECT_EQ(rv_fu540->default_cpus, 2U);
  EXPECT_TRUE(rv_fu540->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(rv_fu540->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_FALSE(rv_fu540->SupportsExecMode(ExecMode::HVF));
  EXPECT_FALSE(rv_fu540->SupportsVirtio());
  EXPECT_FALSE(rv_fu540->SupportsVirtioTransport(Transport::PCI));
  EXPECT_FALSE(rv_fu540->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(rv_fu540->validate_fn, nullptr);
  EXPECT_NE(rv_fu540->create_fn, nullptr);

  const prism::BoardDescriptor* arm_virt =
      prism::FindBoardDescriptor(prism::GuestArch::AARCH64, prism::BoardKind::VIRT);
  ASSERT_NE(arm_virt, nullptr);
  EXPECT_EQ(arm_virt->name, "virt");
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::HVF));
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::KVM));
  EXPECT_TRUE(arm_virt->SupportsVirtio());
  EXPECT_TRUE(arm_virt->SupportsVirtioTransport(Transport::PCI));
  EXPECT_TRUE(arm_virt->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(arm_virt->validate_fn, nullptr);
  EXPECT_NE(arm_virt->create_fn, nullptr);

  const prism::BoardDescriptor* x86_q35 =
      prism::FindBoardDescriptor(prism::GuestArch::X86_64, prism::BoardKind::Q35);
  ASSERT_NE(x86_q35, nullptr);
  EXPECT_EQ(x86_q35->name, "q35");
  EXPECT_TRUE(x86_q35->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(x86_q35->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_FALSE(x86_q35->SupportsExecMode(ExecMode::HVF));
  EXPECT_FALSE(x86_q35->SupportsExecMode(ExecMode::KVM));
  EXPECT_TRUE(x86_q35->SupportsVirtio());
  EXPECT_TRUE(x86_q35->SupportsVirtioTransport(Transport::PCI));
  EXPECT_FALSE(x86_q35->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(x86_q35->validate_fn, nullptr);
  EXPECT_NE(x86_q35->create_fn, nullptr);

  // Invalid pairs return `nullptr`.
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::X86_64, prism::BoardKind::VIRT), nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::AARCH64, prism::BoardKind::Q35), nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::RISCV64, prism::BoardKind::Q35), nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::X86_64, prism::BoardKind::SIFIVE_U),
            nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::AARCH64, prism::BoardKind::SIFIVE_U),
            nullptr);

  // 2. Board-owned validators reject board-incompatible options (`--htif`,
  //    `--bios`, `--dtb-dump`, `--aia`).
  auto expect_invalid = [](const prism::MachineConfig& cfg) {
    const prism::Status st = prism::ValidateBoardConfig(cfg);
    EXPECT_FALSE(st.IsOk());
    EXPECT_EQ(st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
  };

  prism::MachineConfig arm_htif{};
  arm_htif.platform.arch = prism::GuestArch::AARCH64;
  arm_htif.platform.board_kind = prism::BoardKind::VIRT;
  arm_htif.runtime.enable_htif = true;
  expect_invalid(arm_htif);

  prism::MachineConfig x86_htif{};
  x86_htif.platform.arch = prism::GuestArch::X86_64;
  x86_htif.platform.board_kind = prism::BoardKind::Q35;
  x86_htif.runtime.enable_htif = true;
  expect_invalid(x86_htif);

  prism::MachineConfig x86_dtb{};
  x86_dtb.platform.arch = prism::GuestArch::X86_64;
  x86_dtb.platform.board_kind = prism::BoardKind::Q35;
  x86_dtb.boot.dtb_dump_path = "/tmp/q35.dtb";
  expect_invalid(x86_dtb);

  prism::MachineConfig x86_mmio{};
  x86_mmio.platform.arch = prism::GuestArch::X86_64;
  x86_mmio.platform.board_kind = prism::BoardKind::Q35;
  x86_mmio.platform.virtio_transport = Transport::MMIO;
  expect_invalid(x86_mmio);

  // 3. `sifive_u` rejects explicit `virtio_transport`, `ConsoleMode::VIRTIO`,
  //    `vnc`, `shares`, `audio`, and `aia`, while allowing `AUTO`/`UART` and `std::nullopt`.
  prism::MachineConfig fu_base{};
  fu_base.platform.arch = prism::GuestArch::RISCV64;
  fu_base.platform.board_kind = prism::BoardKind::SIFIVE_U;
  fu_base.platform.num_cpus = 2U;
  fu_base.platform.console_mode = prism::MachineConfig::ConsoleMode::AUTO;
  EXPECT_TRUE(prism::ValidateBoardConfig(fu_base).IsOk());

  auto fu_uart = fu_base;
  fu_uart.platform.console_mode = prism::MachineConfig::ConsoleMode::UART;
  EXPECT_TRUE(prism::ValidateBoardConfig(fu_uart).IsOk());

  auto fu_vt_pci = fu_base;
  fu_vt_pci.platform.virtio_transport = Transport::PCI;
  expect_invalid(fu_vt_pci);

  auto fu_con_virtio = fu_base;
  fu_con_virtio.platform.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
  expect_invalid(fu_con_virtio);

  auto fu_share = fu_base;
  fu_share.platform.shares.push_back(prism::ShareConfig{.host_path = "/tmp", .tag = "host"});
  expect_invalid(fu_share);

  auto fu_aia = fu_base;
  fu_aia.platform.aia_mode = prism::AiaMode::APLIC;
  expect_invalid(fu_aia);

  // 4. `EffectiveVirtioTransport()` and `EffectiveVirtioFsDaxMb()` single-point defaults.
  prism::MachineConfig jit_cfg{};
  jit_cfg.platform.arch = prism::GuestArch::AARCH64;
  jit_cfg.platform.board_kind = prism::BoardKind::VIRT;
  jit_cfg.platform.exec_mode = ExecMode::JIT;
  EXPECT_EQ(jit_cfg.platform.EffectiveVirtioTransport(), Transport::PCI);
  EXPECT_EQ(jit_cfg.platform.EffectiveVirtioFsDaxMb(), prism::kVirtioFsDefaultDaxMb);

  jit_cfg.platform.virtio_transport = Transport::MMIO;
  EXPECT_EQ(jit_cfg.platform.EffectiveVirtioTransport(), Transport::MMIO);

  for (auto accel_mode : {ExecMode::HVF, ExecMode::KVM}) {
    prism::MachineConfig accel_cfg{};
    accel_cfg.platform.arch = prism::GuestArch::AARCH64;
    accel_cfg.platform.board_kind = prism::BoardKind::VIRT;
    accel_cfg.platform.exec_mode = accel_mode;
    EXPECT_FALSE(accel_cfg.platform.virtio_fs_dax_mb.has_value());
    EXPECT_EQ(accel_cfg.platform.EffectiveVirtioFsDaxMb(), 0U);
    EXPECT_TRUE(prism::ValidateBoardConfig(accel_cfg).IsOk());

    accel_cfg.platform.virtio_fs_dax_mb = 64U;
    EXPECT_EQ(accel_cfg.platform.EffectiveVirtioFsDaxMb(), 64U);
    expect_invalid(accel_cfg);

    accel_cfg.platform.virtio_fs_dax_mb = 0U;
    EXPECT_TRUE(prism::ValidateBoardConfig(accel_cfg).IsOk());
  }
}

TEST(MachineComponentsTest, ComputeDramBytesBoundsAndOverflow) {
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;

  auto ok_res = prism::ComputeDramBytes(16U, 64ULL * kMiB, "TestBoard");
  ASSERT_TRUE(ok_res.IsOk()) << ok_res.GetStatus().Message();
  EXPECT_EQ(ok_res.Value(), 16ULL * kMiB);

  auto exact_res = prism::ComputeDramBytes(64U, 64ULL * kMiB, "TestBoard");
  ASSERT_TRUE(exact_res.IsOk()) << exact_res.GetStatus().Message();
  EXPECT_EQ(exact_res.Value(), 64ULL * kMiB);

  auto zero_res = prism::ComputeDramBytes(0U, 64ULL * kMiB, "TestBoard");
  ASSERT_FALSE(zero_res.IsOk());
  EXPECT_EQ(zero_res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);

  auto over_max_res = prism::ComputeDramBytes(65U, 64ULL * kMiB, "TestBoard");
  ASSERT_FALSE(over_max_res.IsOk());
  EXPECT_EQ(over_max_res.GetStatus().Code(), prism::ErrorCode::OUT_OF_RANGE);

  auto overflow_res =
      prism::ComputeDramBytes(std::numeric_limits<size_t>::max(), ~uint64_t{0}, "TestBoard");
  ASSERT_FALSE(overflow_res.IsOk());
  EXPECT_EQ(overflow_res.GetStatus().Code(), prism::ErrorCode::OVERFLOW_ERROR);
}

TEST(MachineComponentsTest, HostIoSessionLifecycleAndIdempotentStop) {
  prism::HostIoSession session(/*enable_stdin=*/false);
  ASSERT_NE(session.Console(), nullptr);
  EXPECT_EQ(session.IoLoop(), nullptr);
  EXPECT_EQ(session.UserNet(), nullptr);
  EXPECT_EQ(session.Vnc(), nullptr);
  EXPECT_EQ(session.Audio(), nullptr);
  EXPECT_TRUE(session.BoundHostFwdPorts().empty());
  EXPECT_EQ(session.VncBoundPort(), 0U);

  const prism::Status loop_st = session.CreateEventLoop();
  ASSERT_TRUE(loop_st.IsOk()) << loop_st.Message();
  ASSERT_NE(session.IoLoop(), nullptr);
  ASSERT_TRUE(session.IoLoop()->Start().IsOk());

  // Verify strict teardown ordering: `ShutdownAsyncIo()` -> `DetachEventLoop()`
  // (while `io_loop` is still running) -> `io_loop->Stop()` -> `DrainAsyncIo()`.
  class RecordingBoard final : public prism::PlatformBoard {
   public:
    explicit RecordingBoard(prism::AddressSpace bus, prism::IoEventLoop& loop)
        : bus_(std::move(bus)), loop_(loop) {}

    prism::GuestArch Arch() const noexcept override { return prism::GuestArch::RISCV64; }
    prism::BoardKind Kind() const noexcept override { return prism::BoardKind::VIRT; }
    std::string_view Name() const noexcept override { return "recording"; }
    uint32_t CpuCount() const noexcept override { return 1U; }
    uint8_t CpuIsaProfile(uint32_t) const noexcept override { return 0U; }
    uint32_t PrimaryAppCpuId() const noexcept override { return 0U; }
    std::string_view DefaultBootCmdline() const noexcept override { return ""; }
    prism::AddressSpace& Bus() noexcept override { return bus_; }
    const prism::AddressSpace& Bus() const noexcept override { return bus_; }
    prism::ConsoleDevice* PrimaryConsole() noexcept override { return nullptr; }
    const prism::ConsoleDevice* PrimaryConsole() const noexcept override { return nullptr; }
    std::unique_ptr<prism::ArchCpu> CreateArchCpu(uint32_t, prism::SoftTlb&,
                                                  std::function<void(uint64_t)>, bool) override {
      return nullptr;
    }
    void SyncCpuIrqLines(uint32_t, prism::ArchCpu&) const noexcept override {}
    uint64_t TimerNow() const noexcept override { return 0ULL; }
    uint64_t TimerFreqHz() const noexcept override { return 1ULL; }
    bool TimerIsWallClock() const noexcept override { return false; }
    void AdvanceTimerTicks(uint64_t) noexcept override {}
    void AdvanceTimerTo(uint64_t) noexcept override {}
    bool CpuTimerCompare(uint32_t, uint64_t&) const noexcept override { return false; }
    bool HasPendingWfiIrq(uint32_t, uint64_t, uint64_t) const noexcept override { return false; }
    void DetachEventLoop() override {
      events.push_back(loop_.IsRunning() ? "detach_running" : "detach_stopped");
    }
    void ResetDevices() override {}
    void DrainAsyncIo() override {
      events.push_back(loop_.IsRunning() ? "drain_running" : "drain_stopped");
    }
    void ShutdownAsyncIo() override {
      events.push_back(loop_.IsRunning() ? "shutdown_running" : "shutdown_stopped");
    }
    prism::Status ReloadBootImages() override { return prism::Status::Ok(); }
    const prism::PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

    std::vector<std::string> events;

   private:
    prism::AddressSpace bus_;
    prism::IoEventLoop& loop_;
    prism::PlatformBootInfo boot_info_{};
  };

  auto bus_res = prism::AddressSpace::Create(prism::virt_map::kDramBase, 4096U);
  ASSERT_TRUE(bus_res.IsOk()) << bus_res.GetStatus().Message();
  RecordingBoard board(std::move(bus_res).Value(), *session.IoLoop());

  session.DetachAndStop(&board, /*gdb=*/nullptr, /*drain_async_io=*/true,
                        /*shutdown_async_io=*/true);
  EXPECT_FALSE(session.IoLoop()->IsRunning());
  EXPECT_EQ(board.events,
            (std::vector<std::string>{"shutdown_running", "detach_running", "drain_stopped"}));

  // Repeated `DetachAndStop()` calls (plus destructor teardown) must be safe
  // and deadlock-free even without an attached board or GDB controller.
  session.DetachAndStop(/*board=*/nullptr, /*gdb=*/nullptr, /*drain_async_io=*/false,
                        /*shutdown_async_io=*/false);
  session.DetachAndStop(/*board=*/nullptr, /*gdb=*/nullptr, /*drain_async_io=*/true,
                        /*shutdown_async_io=*/true);
}

}  // namespace
