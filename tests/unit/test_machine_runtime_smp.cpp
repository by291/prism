// =============================================================================
// tests/unit/test_machine_runtime_smp.cpp — Console, EventLoop, Engine & SMP Tests
// =============================================================================

#include "unit/machine_components_test_helpers.hpp"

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
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/mmu.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "host/io/io_event_loop.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/ir/ir_op.hpp"
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/boards/virt/virt_board.hpp"
#include "machine/boards/virt/virt_map.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/host_console.hpp"
#include "machine/machine.hpp"
#include "machine/smp_coordinator.hpp"

namespace {

using prism::HostConsole;
using prism::test_machine_components::MakeTestCpuContext;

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

}  // namespace
