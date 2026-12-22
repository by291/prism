// =============================================================================
// machine/gdb_session_controller.cpp — Multi-CPU All-Stop GDB Session Control
// =============================================================================

#include "machine/gdb_session_controller.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "core/cpu/watchpoint.hpp"
#include "debug/gdb_stub.hpp"
#include "host/io/io_event_loop.hpp"
#include "machine/arch_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/platform_config.hpp"
#include "machine/smp_coordinator.hpp"

namespace prism {
namespace {

static_assert(std::is_same_v<WatchId, uint64_t>,
              "GdbSessionController::gdb_watch_id_ must match IoEventLoop::WatchId");
static_assert(kInvalidWatchId == 0ULL,
              "GdbSessionController::gdb_watch_id_ default must match kInvalidWatchId");

bool IsWatchStopReason(GdbStopReason reason) noexcept {
  return reason == GdbStopReason::WATCH_WRITE || reason == GdbStopReason::WATCH_READ ||
         reason == GdbStopReason::WATCH_ACCESS;
}

GdbStopReason WatchStopReasonFor(WatchpointType type) noexcept {
  switch (type) {
    case WatchpointType::WRITE:
      return GdbStopReason::WATCH_WRITE;
    case WatchpointType::READ:
      return GdbStopReason::WATCH_READ;
    case WatchpointType::ACCESS:
      return GdbStopReason::WATCH_ACCESS;
  }
  return GdbStopReason::WATCH_WRITE;
}

// Scoped RAII guard enabling single-instruction watchpoint suppression on
// `arch` for the enclosing scope and always clearing it on exit.
class WatchpointSuppressGuard {
 public:
  WatchpointSuppressGuard(ArchCpu& arch, bool active = true) noexcept
      : arch_(arch), active_(active) {
    if (active_) {
      arch_.SetSuppressWatchpointsOnce(true);
    }
  }

  ~WatchpointSuppressGuard() {
    if (active_) {
      arch_.SetSuppressWatchpointsOnce(false);
    }
  }

  WatchpointSuppressGuard(const WatchpointSuppressGuard&) = delete;
  WatchpointSuppressGuard& operator=(const WatchpointSuppressGuard&) = delete;

 private:
  ArchCpu& arch_;
  bool active_;
};

}  // namespace

GdbSessionController::GdbSessionController(std::shared_ptr<spdlog::logger> logger,
                                           std::vector<std::unique_ptr<CpuContext>>& cpus,
                                           SmpCoordinator& smp, IoEventLoop& io_loop,
                                           bool wait_on_start, bool no_reboot, uint64_t max_insns,
                                           GdbHostHooks hooks)
    : logger_(std::move(logger)),
      cpus_(cpus),
      smp_(smp),
      io_loop_(io_loop),
      wait_on_start_(wait_on_start),
      no_reboot_(no_reboot),
      max_insns_(max_insns),
      hooks_(std::move(hooks)) {}

GdbSessionController::~GdbSessionController() {
  // Synchronously detach the GDB fd watch from `io_loop_` strictly BEFORE
  // `stub_` destroys and closes `listen_fd_`/`client_fd_`.
  SyncWatch(false);

  // Clear watchpoint vector pointers on every CPU before `adapter_` destroys
  // its backing `watchpoints_` storage.
  for (auto& ctx : cpus_) {
    if (ctx != nullptr && ctx->arch != nullptr) {
      ctx->arch->SetGdbWatchpoints(nullptr);
    }
  }
}

Result<std::unique_ptr<GdbSessionController>> GdbSessionController::Create(
    std::shared_ptr<spdlog::logger> logger, std::vector<std::unique_ptr<CpuContext>>& cpus,
    SmpCoordinator& smp, IoEventLoop& io_loop, std::string_view listen_addr, bool wait_on_start,
    bool no_reboot, uint64_t max_insns, GdbHostHooks hooks, uint32_t primary_app_cpu_id,
    uint32_t max_hw_breakpoints, uint32_t max_hw_watchpoints) {
  std::unique_ptr<GdbSessionController> ctrl(
      new GdbSessionController(std::move(logger), cpus, smp, io_loop, wait_on_start, no_reboot,
                               max_insns, std::move(hooks)));

  ctrl->adapter_ = std::make_unique<MachineGdbAdapter>(
      ctrl->cpus_,
      [raw = ctrl.get()]() {
        if (raw->hooks_.flush_all_jit) {
          raw->hooks_.flush_all_jit();
        }
      },
      [raw = ctrl.get()]() {
        // Flush all SoftTLB banks across every CPU on watchpoint
        // add/remove/clear (strictly inside GDB's safepoint or entry pause).
        for (auto& ctx : raw->cpus_) {
          if (ctx != nullptr && ctx->arch != nullptr) {
            ctx->arch->FlushAllTlb(*ctx);
          }
        }
      },
      primary_app_cpu_id, max_hw_breakpoints, max_hw_watchpoints);

  auto stub_res = GdbStub::Create(std::string(listen_addr), *ctrl->adapter_, ctrl->logger_);
  if (!stub_res.IsOk()) {
    return stub_res.GetStatus();
  }
  ctrl->stub_ = std::move(stub_res).Value();

  const auto* const watchpoints = &ctrl->adapter_->Watchpoints();
  for (auto& ctx : ctrl->cpus_) {
    if (ctx != nullptr && ctx->arch != nullptr) {
      ctx->arch->SetGdbWatchpoints(watchpoints);
    }
  }

  return ctrl;
}

uint16_t GdbSessionController::BoundPort() const noexcept {
  return stub_ ? stub_->BoundPort() : 0U;
}

void GdbSessionController::ResetForRun() noexcept {
  gdb_wake_requested_.store(false, std::memory_order_release);
  gdb_wfi_interrupted_.store(false, std::memory_order_release);
  gdb_stop_epoch_.store(0ULL, std::memory_order_release);
  gdb_exit_notified_.store(false, std::memory_order_release);
}

void GdbSessionController::ResetForWarmReboot() noexcept {
  gdb_wake_requested_.store(false, std::memory_order_release);
  gdb_wfi_interrupted_.store(false, std::memory_order_release);
  gdb_exit_notified_.store(false, std::memory_order_release);
}

void GdbSessionController::SyncWatch(bool arm) {
  if (!arm || stub_ == nullptr) {
    if (gdb_watch_id_ != kInvalidWatchId) {
      io_loop_.RemoveFd(gdb_watch_id_);
      gdb_watch_id_ = kInvalidWatchId;
      watched_gdb_fd_ = -1;
    }
    return;
  }

  const int fd = stub_->PollFd();
  if (fd < 0) {
    SyncWatch(false);
    return;
  }

  if (fd != watched_gdb_fd_) {
    SyncWatch(false);
    gdb_watch_id_ = io_loop_.AddFd(
        fd, PollEvents::kRead,
        [this](int /*fd*/, PollEvents /*revents*/) {
          gdb_wake_requested_.store(true, std::memory_order_release);
          smp_.NotifyWakeAll();
          smp_.KickRunningCpus();
        },
        /*oneshot=*/true);
    watched_gdb_fd_ = fd;
    return;
  }

  if (gdb_watch_id_ != kInvalidWatchId) {
    (void)io_loop_.UpdateFd(gdb_watch_id_, PollEvents::kRead);
  }
}

const std::unordered_set<Addr>* GdbSessionController::ActiveBreakpoints() const noexcept {
  return adapter_ ? &adapter_->AllBreakpoints() : nullptr;
}

std::optional<GdbStopReason> GdbSessionController::BreakpointStopReason(Addr pc) const noexcept {
  if (adapter_ == nullptr || !adapter_->AllBreakpoints().contains(pc)) {
    return std::nullopt;
  }
  return adapter_->BreakpointStopReason(pc);
}

bool GdbSessionController::HasPollFd() const noexcept {
  return stub_ != nullptr && stub_->PollFd() >= 0;
}

bool GdbSessionController::ShouldNotifyExit() const noexcept {
  // Keep the GDB TCP session and breakpoints alive across warm reboots; only
  // report process exit (`W<exit_code>`) when the machine is terminating.
  const bool reached_insn_limit = (max_insns_ > 0ULL && smp_.TotalGuestInsns() >= max_insns_);
  const bool sigint = hooks_.sigint_received && hooks_.sigint_received();
  return !(smp_.RebootRequested() && !no_reboot_ && !sigint && !reached_insn_limit);
}

void GdbSessionController::NotifyExit(int exit_code) {
  if (stub_ != nullptr && !gdb_exit_notified_.exchange(true, std::memory_order_acq_rel)) {
    stub_->NotifyExit(exit_code);
  }
}

void GdbSessionController::EnterInitialPause() {
  gdb_exit_notified_.store(false, std::memory_order_release);
  ServeSession(/*initial_stop_cpu=*/0U, GdbStopReason::TRAP);
}

bool GdbSessionController::PollPrimarySocket(CpuContext& ctx) {
  if (stub_ == nullptr) {
    return false;
  }

  const bool wfi_wake = ConsumeWfiInterrupted();
  const bool fd_wake = ConsumeWakeRequested();
  if (!wfi_wake && !fd_wake) {
    return false;
  }

  // Detach the fd from `IoEventLoop` BEFORE polling so an abrupt EOF closing
  // `client_fd_` never violates `IoEventLoop`'s fd lifetime rule.
  SyncWatch(false);
  bool disconnected = false;
  if (stub_->PollRunningDeferredDisconnect(disconnected)) {
    EnterStop(ctx.cpu_id, GdbStopReason::INTERRUPT);
    return true;
  }
  if (disconnected) {
    ClearBreakpointsAtSafepoint();
    return true;
  }
  SyncWatch(true);
  return false;
}

void GdbSessionController::ServeSession(uint32_t initial_stop_cpu, GdbStopReason initial_reason,
                                        Addr initial_watch_addr) {
  if (stub_ == nullptr || adapter_ == nullptr) {
    return;
  }

  // Record that an interactive GDB stop ran in this safepoint so any sibling
  // follower waiting on a concurrent `Ctrl-C` or stale watchpoint hit does not
  // trigger a duplicate or phantom stop.
  gdb_stop_epoch_.fetch_add(1U, std::memory_order_acq_rel);

  // Synchronously detach the GDB fd from `IoEventLoop` before entering
  // `ServeUntilResume` so `IoEventLoop` never polls a socket owned by `GdbStub`.
  SyncWatch(false);
  gdb_wake_requested_.store(false, std::memory_order_release);
  gdb_wfi_interrupted_.store(false, std::memory_order_release);

  const auto* const active_bps = &adapter_->AllBreakpoints();
  uint32_t cur_cpu = (initial_stop_cpu < cpus_.size()) ? initial_stop_cpu : 0U;
  GdbStopReason reason = initial_reason;
  Addr watch_addr = initial_watch_addr;
  int exit_code = 0;

  // Track CPUs that reported stopping on a breakpoint or pre-access watchpoint
  // during this session. Keying watchpoint stops on the exact stopped `pc`
  // ensures editing `$pc` never leaks watchpoint or IRQ suppression onto the
  // newly selected instruction. `post_access_watch_stop[cid]` marks CPUs that
  // just retired a post-access watched instruction (`GdbWatchpointPostAccess()`)
  // and landed on the next PC without having reported any breakpoint there yet.
  std::array<bool, kMaxCpus> reported_bp_cpus{};
  std::array<bool, kMaxCpus> post_access_watch_stop{};
  std::array<std::optional<Addr>, kMaxCpus> reported_watch_pc{};
  if (initial_reason == GdbStopReason::SW_BREAK || initial_reason == GdbStopReason::HW_BREAK) {
    reported_bp_cpus[cur_cpu] = true;
  }

  auto is_at_reported_watch = [&](uint32_t cid) noexcept {
    return cid < cpus_.size() && reported_watch_pc[cid].has_value() &&
           *reported_watch_pc[cid] == cpus_[cid]->cpu.pc;
  };

  auto notify_exit_once = [this](int code) {
    if (ShouldNotifyExit()) {
      NotifyExit(code);
    }
  };

  // Steps `cid` over a reported pre-access watchpoint (suppressing GDB
  // watchpoints for that single instruction so raw RSP clients issuing `c`
  // without removing `Z2`/`Z3`/`Z4` advance cleanly) OR over an active
  // breakpoint (without suppressing watchpoints so a co-located BP + watchpoint
  // on the same load/store reports the watchpoint immediately instead of
  // infinitely re-hitting the breakpoint).
  auto run_step_on_owner = [&](CpuContext& target, bool& step_hit_watch) -> bool {
    bool exited = false;
    smp_.RunOnParkedCpu(target.cpu_id,
                        [&]() { exited = hooks_.step_one(target, exit_code, step_hit_watch); });
    return exited;
  };

  // Finalizes a watchpoint trap before reporting `T05watch`/`rwatch`/`awatch`:
  // on post-access architectures (x86_64 `DR0..DR3`), retires the watched
  // instruction immediately so guest memory reflects the store and `$rip`
  // points to the following instruction (matching GNU GDB `amd64-tdep.c`).
  // On pre-access architectures (RISC-V, AArch64), records `reported_watch_pc`
  // so GDB's `have_nonsteppable_watchpoint` step or raw `c` retires it next.
  auto finalize_watch_stop = [&](uint32_t cid) -> bool {
    if (cid >= cpus_.size()) {
      return false;
    }
    CpuContext& target = *cpus_[cid];
    if (!target.arch->GdbWatchpointPostAccess()) {
      reported_watch_pc[cid] = target.cpu.pc;
      post_access_watch_stop[cid] = false;
      return false;
    }

    reported_watch_pc[cid].reset();
    reported_bp_cpus[cid] = false;
    target.arch->ClearWfiRequested();
    bool step_hit_watch = false;
    bool exited = false;
    {
      WatchpointSuppressGuard suppress_guard(*target.arch);
      exited = run_step_on_owner(target, step_hit_watch);
    }
    if (exited) {
      notify_exit_once(exit_code);
      return true;
    }
    post_access_watch_stop[cid] = true;
    return false;
  };

  if (IsWatchStopReason(initial_reason) && finalize_watch_stop(cur_cpu)) {
    return;
  }

  auto step_over_if_bp_or_watch = [&](uint32_t cid, bool& hit_new_watch,
                                      WatchpointHit& new_watch) -> bool {
    hit_new_watch = false;
    if (cid >= cpus_.size()) {
      return false;
    }

    CpuContext& target = *cpus_[cid];
    if (post_access_watch_stop[cid]) {
      // Do not step past an unreported breakpoint sitting at the instruction
      // immediately following a post-access watchpoint.
      post_access_watch_stop[cid] = false;
      return false;
    }

    if (is_at_reported_watch(cid)) {
      reported_watch_pc[cid].reset();
      reported_bp_cpus[cid] = false;
      target.arch->ClearWfiRequested();
      bool step_hit_watch = false;
      bool exited = false;
      {
        WatchpointSuppressGuard suppress_guard(*target.arch);
        exited = run_step_on_owner(target, step_hit_watch);
      }
      if (exited) {
        notify_exit_once(exit_code);
        return true;
      }
      return false;
    }

    if (!active_bps->contains(target.cpu.pc)) {
      return false;
    }

    reported_bp_cpus[cid] = false;
    target.arch->ClearWfiRequested();
    bool step_hit_watch = false;
    const bool exited = run_step_on_owner(target, step_hit_watch);
    if (step_hit_watch) {
      new_watch = target.arch->LastWatchpointHit();
      hit_new_watch = true;
      return false;
    }
    if (exited) {
      notify_exit_once(exit_code);
      return true;
    }
    return false;
  };

  for (;;) {
    const GdbResumeRequest resume = stub_->ServeUntilResume(
        reason, cur_cpu, exit_code,
        [this]() { return hooks_.sigint_received && hooks_.sigint_received(); }, watch_addr);

    if (resume.action == GdbAction::KILL) {
      smp_.RequestStop(0);
      return;
    }

    if (resume.action == GdbAction::DETACH) {
      SyncWatch(true);
      return;
    }

    if (resume.action == GdbAction::STEP) {
      const uint32_t target_id = (resume.target_cpu < cpus_.size()) ? resume.target_cpu : cur_cpu;
      CpuContext& target = *cpus_[target_id];
      if (target.arch->IsPoweredOff()) {
        // Never advance a powered-off secondary CPU (e.g., ARM64 before `PSCI CPU_ON`).
        cur_cpu = target_id;
        reason = GdbStopReason::TRAP;
        watch_addr = 0ULL;
        continue;
      }
      const bool stepping_reported_watch = is_at_reported_watch(target_id);
      reported_bp_cpus[target_id] = false;
      post_access_watch_stop[target_id] = false;
      reported_watch_pc[target_id].reset();

      // Suppress pending IRQ delivery specifically when stepping over a
      // reported pre-access watchpoint so GNU GDB's non-steppable `rwatch`/
      // `awatch` (`z3`/`z4` + `vCont;s`) always retires the watched instruction
      // instead of being diverted into a timer/IPI trap handler.
      if (!stepping_reported_watch) {
        if (hooks_.sync_irq_and_deliver && hooks_.sync_irq_and_deliver(target)) {
          cur_cpu = target_id;
          reason = GdbStopReason::TRAP;
          watch_addr = 0ULL;
          continue;
        }
      }

      target.arch->ClearWfiRequested();
      bool step_hit_watch = false;
      bool exited = false;
      {
        WatchpointSuppressGuard suppress_guard(*target.arch, stepping_reported_watch);
        exited = run_step_on_owner(target, step_hit_watch);
      }

      if (step_hit_watch) {
        const WatchpointHit hit = target.arch->LastWatchpointHit();
        if (finalize_watch_stop(target_id)) {
          return;
        }
        cur_cpu = target_id;
        reason = WatchStopReasonFor(hit.type);
        watch_addr = hit.addr;
        continue;
      }

      if (exited) {
        notify_exit_once(exit_code);
        return;
      }

      cur_cpu = target_id;
      reason = GdbStopReason::TRAP;
      watch_addr = 0ULL;
      continue;
    }

    if (resume.action == GdbAction::CONTINUE) {
      bool hit_new_watch = false;
      WatchpointHit new_watch{};
      if (step_over_if_bp_or_watch(cur_cpu, hit_new_watch, new_watch)) {
        return;
      }
      if (hit_new_watch) {
        if (finalize_watch_stop(cur_cpu)) {
          return;
        }
        reason = WatchStopReasonFor(new_watch.type);
        watch_addr = new_watch.addr;
        continue;
      }

      // Step over any sibling CPU still parked on a previously reported
      // breakpoint or pre-access watchpoint (not just `initial_stop_cpu`,
      // since cross-CPU stepping can update `cur_cpu` after a sibling hit).
      for (uint32_t cid = 0U; cid < cpus_.size(); ++cid) {
        if (cid == cur_cpu || (!reported_bp_cpus[cid] && !is_at_reported_watch(cid))) {
          continue;
        }
        if (step_over_if_bp_or_watch(cid, hit_new_watch, new_watch)) {
          return;
        }
        if (hit_new_watch) {
          if (finalize_watch_stop(cid)) {
            return;
          }
          cur_cpu = cid;
          reason = WatchStopReasonFor(new_watch.type);
          watch_addr = new_watch.addr;
          break;
        }
      }
      if (hit_new_watch) {
        continue;
      }

      // If pipelined bytes (for example `$c#63\x03`) are already buffered in
      // `GdbStub`'s parser, signal an immediate wake on CPU 0 rather than
      // waiting for kernel socket readiness.
      if (stub_->HasPendingEvents()) {
        gdb_wake_requested_.store(true, std::memory_order_release);
      } else {
        SyncWatch(true);
      }
      return;
    }
  }
}

void GdbSessionController::EnterStop(uint32_t cpu_id, GdbStopReason reason, Addr watch_addr,
                                     uint64_t expected_stop_epoch) {
  if (stub_ == nullptr || adapter_ == nullptr) {
    return;
  }

  if (reason == GdbStopReason::INTERRUPT) {
    // Distinguish a concurrent `SharedTbStore` `CodeCache` flush from a real
    // GDB stop via `gdb_stop_epoch_`: if a flush won the safepoint first, retry
    // so `Ctrl-C` / late-attach is never lost and `gdb_watch_id_` is re-armed.
    const uint64_t start_epoch = gdb_stop_epoch_.load(std::memory_order_acquire);
    while (!smp_.StopRequested()) {
      const bool ran = smp_.RunAtSafepoint([&]() { ServeSession(cpu_id, reason); },
                                           /*wake_wfi_after=*/true);
      if (ran) {
        return;
      }
      if (gdb_stop_epoch_.load(std::memory_order_acquire) != start_epoch) {
        return;
      }
    }
    return;
  }

  if (IsWatchStopReason(reason)) {
    (void)smp_.RunAtSafepoint(
        [&]() {
          if (!stub_->HasClient()) {
            adapter_->ClearAllBreakpoints();
            SyncWatch(true);
            return;
          }
          if (gdb_stop_epoch_.load(std::memory_order_acquire) != expected_stop_epoch ||
              adapter_->Watchpoints().empty()) {
            return;
          }
          ServeSession(cpu_id, reason, watch_addr);
        },
        /*wake_wfi_after=*/true);
    return;
  }

  (void)smp_.RunAtSafepoint(
      [&]() {
        if (!stub_->HasClient()) {
          adapter_->ClearAllBreakpoints();
          SyncWatch(true);
          return;
        }
        const Addr pc = cpus_[cpu_id]->cpu.pc;
        if (adapter_->AllBreakpoints().contains(pc)) {
          ServeSession(cpu_id, adapter_->BreakpointStopReason(pc));
        }
      },
      /*wake_wfi_after=*/true);
}

void GdbSessionController::ClearBreakpointsAtSafepoint() {
  if (adapter_ == nullptr || stub_ == nullptr) {
    return;
  }

  // Abrupt client disconnect while CPUs are running: clear breakpoints, flush
  // `SharedTbStore` + all CPU caches, and re-arm `listen_fd_` strictly inside
  // a global safepoint so no sibling CPU races on `all_breakpoints_` or JIT code.
  while (!smp_.StopRequested()) {
    const bool ran = smp_.RunAtSafepoint(
        [&]() {
          if (!stub_->HasClient()) {
            adapter_->ClearAllBreakpoints();
            SyncWatch(true);
          }
        },
        /*wake_wfi_after=*/false);
    if (ran) {
      return;
    }
  }
}

}  // namespace prism
