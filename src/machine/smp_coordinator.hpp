#pragma once

// =============================================================================
// machine/smp_coordinator.hpp — Multi-CPU SMC Coherence, WFI, & Lifecycle
// =============================================================================
//
// Centralizes all arch-neutral cross-CPU coordination:
//   - Wait-free Dekker self-modifying-code (SMC) coherence: per-page CPU
//     bitmask marking, remote `SoftTlbEntry::write_tag` shootdowns across
//     `seq_cst` fences, per-CPU pending SMC queues, and local invalidation.
//   - Unified `HandleWfiIdle` covering both single-CPU (with optional GDB
//     socket multiplexing) and multi-CPU (`condition_variable` barrier,
//     earliest-timer advancement, and lock-free board wake polling).
//   - Deadlock-free global safepoint barrier for shared `CodeCache` resets and
//     all-stop multi-CPU GDB sessions.
//   - Atomic stop flag, exit code, retired-instruction accounting, and worker
//     thread error capture.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "core/status.hpp"
#include "core/types.hpp"
#include "machine/platform_config.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

struct CpuContext;
class HostConsole;
class PlatformBoard;
class SharedTbStore;

// Outcome of one `WFI` idle pass on a CPU.
struct WfiOutcome {
  bool keep_running = true;    // `false` signals clean halt/exit for this CPU.
  bool external_wake = false;  // `true` when `extra_wake_ready()` broke `WFI` (e.g. GDB).
};

// Coordinates cross-CPU SMC coherence, `WFI` sleep/wake, and shutdown state.
class SmpCoordinator {
 public:
  SmpCoordinator(PlatformBoard& board, std::vector<std::unique_ptr<CpuContext>>& cpus,
                 HostConsole& console, std::shared_ptr<spdlog::logger> logger);

  SmpCoordinator(const SmpCoordinator&) = delete;
  SmpCoordinator& operator=(const SmpCoordinator&) = delete;

  // Attaches the machine-owned `SharedTbStore` used when `--smp > 1`.
  void AttachSharedTbStore(SharedTbStore* shared_store) noexcept { shared_store_ = shared_store; }

  // Attaches an optional hardware-accelerator kick callback (e.g., `hv_vcpus_exit`)
  // invoked on stop, reboot, global safepoint entry, SIGINT, and GDB readiness.
  // Never invoked on routine `NotifyWakeAll()` I/O completions.
  void SetKickCpusCallback(std::function<void()> cb) { kick_cpus_cb_ = std::move(cb); }
  void KickRunningCpus() const noexcept;

  // RAII guard binding the current OS thread to `cpu_id` so `RunOnParkedCpu()`
  // can dispatch hardware-affine tasks (such as GDB `StepOne`) onto the exact
  // owning thread of any parked vCPU.
  class ScopedCpuThreadBind {
   public:
    explicit ScopedCpuThreadBind(uint32_t cpu_id) noexcept;
    ~ScopedCpuThreadBind() noexcept;
    ScopedCpuThreadBind(const ScopedCpuThreadBind&) = delete;
    ScopedCpuThreadBind& operator=(const ScopedCpuThreadBind&) = delete;

   private:
    uint32_t prev_cpu_id_ = 0U;
  };

  // Executes `task` on `target_cpu`'s owning OS thread while all CPUs are parked
  // inside a global safepoint (or directly if already running on `target_cpu`).
  void RunOnParkedCpu(uint32_t target_cpu, std::function<void()> task);

  // Resets all per-run stop, reboot, error, counter, and WFI coordination state.
  void ResetRunState();

  // Resets stop, reboot, error, and WFI state between warm-reboot passes while
  // preserving `total_guest_insns_` so `--max-insns` and `--stats` accumulate
  // monotonically across reboots within a single `Machine::Run()`.
  void PrepareForReboot();

  // Signals global machine termination with `exit_code` (first caller wins)
  // and wakes any CPUs sleeping inside `WFI`.
  void RequestStop(int exit_code);

  // Requests a warm machine reboot: latches `reboot_requested_` before calling
  // `RequestStop(0)` so all CPUs exit their current execution pass cleanly.
  void RequestReboot();

  bool StopRequested() const noexcept { return stop_requested_.load(std::memory_order_acquire); }
  bool RebootRequested() const noexcept {
    return reboot_requested_.load(std::memory_order_acquire);
  }
  const std::atomic<bool>* StopRequestedFlag() const noexcept { return &stop_requested_; }
  int FinalExitCode() const noexcept { return final_exit_code_.load(std::memory_order_acquire); }

  // Returns `true` when either an internal stop or host `SIGINT` was requested.
  bool ShouldStop() const noexcept;

  // Captures the first non-OK worker status and requests global shutdown.
  void RecordWorkerError(const Status& st);
  bool HasWorkerError() const noexcept { return has_worker_error_.load(std::memory_order_acquire); }
  const Status& WorkerError() const noexcept { return worker_error_; }

  // Wakes all CPUs currently parked inside `wake_cv_` (called on IPI / external IRQ).
  void NotifyWakeAll();

  uint64_t TotalGuestInsns() const noexcept {
    return total_guest_insns_.load(std::memory_order_relaxed);
  }

  // Updates per-CPU and aggregate retired guest instruction counters.
  void AddRetiredInsns(CpuContext& ctx, uint64_t delta) noexcept;

  // Cross-CPU SMC coherence & per-CPU JIT invalidation protocol.
  void MarkCpuCodePage(CpuContext& ctx, Addr paddr);
  void ShootdownRemoteWriteTags(uint32_t self_cpu_id);
  void BroadcastCodePageWrite(uint64_t paddr, int32_t origin_cpu_id);
  void DrainPendingSmc(CpuContext& ctx);
  void InvalidateCpuCodePage(CpuContext& ctx, uint64_t page_base);
  void FlushAllCpuJit(CpuContext& ctx);

  // Deadlock-free global safepoint barrier for shared `CodeCache` resets and
  // multi-CPU GDB all-stop pauses. `safepoint_mu_` is NEVER nested with
  // `wake_mu_` or `SharedTbStore::mu_`, and is unlocked while `action()` runs
  // (with `safepoint_requested_ == true`) so blocking GDB sessions never stall
  // sibling WFI transitions. Setting `wake_wfi_after = true` bumps
  // `wfi_wake_epoch_` and calls `NotifyWakeAll()` after releasing the barrier
  // so GDB-stepped or PC-redirected WFI CPUs resume immediately.
  bool SafepointRequested() const noexcept {
    return safepoint_requested_.load(std::memory_order_acquire);
  }
  void CheckSafepoint();
  void MarkCpuExited();
  bool RunAtSafepoint(const std::function<void()>& action, bool wake_wfi_after = false);
  void RequestSharedFlush();

  // Synchronous safepoint-based cross-CPU broadcasts for architectures with
  // hardware-broadcast TLB/I-cache invalidation (AArch64 `TLBI *IS`, `IC IALLUIS`).
  void BroadcastTlbFlush(uint32_t origin_cpu_id, uint8_t scope, uint64_t vaddr, bool asid_scoped);
  void BroadcastIcacheFlush(uint32_t origin_cpu_id);

  // Parks a powered-off secondary CPU (`ArchCpu::IsPoweredOff() == true`)
  // safepoint-safely on `wake_cv_` until stop, safepoint, or `PSCI CPU_ON`.
  // Returns `false` if global machine stop was requested.
  bool WaitWhilePoweredOff(CpuContext& ctx);

  // Unified single-CPU and multi-CPU `WFI` idle handler backed by `wake_cv_`.
  // `has_external_wake_sources` reports whether host I/O sources (such as open
  // stdin, GDB, or async VirtIO sockets) can still wake an idle guest with no
  // armed timers; `extra_wake_ready` signals non-IRQ wakeups (such as GDB).
  WfiOutcome HandleWfiIdle(CpuContext& ctx,
                           const std::function<bool()>& has_external_wake_sources = {},
                           const std::function<bool()>& extra_wake_ready = {});

 private:
  struct IdleSafepointGuard;

  // Computes the earliest enabled timer deadline for `ctx`.
  // Returns `true` if a deadline is already `<= TimerNow()` (immediate wake).
  bool ComputeNextTimerDeadline(CpuContext& ctx, uint64_t& next_timer_out) const noexcept;

  // Marks/unmarks a CPU sleeping inside `HandleWfiIdle` as parked for global
  // safepoints without ever nesting `safepoint_mu_` with `wake_mu_`.
  void EnterWfiSafepoint();
  void LeaveWfiSafepoint();
  void WaitSafepointRelease(std::unique_lock<std::mutex>& lock);

  PlatformBoard& board_;
  std::vector<std::unique_ptr<CpuContext>>& cpus_;
  HostConsole& console_;
  std::shared_ptr<spdlog::logger> logger_;
  SharedTbStore* shared_store_ = nullptr;
  std::function<void()> kick_cpus_cb_;

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  uint32_t sleeping_cpus_ = 0;
  std::array<uint64_t, kMaxCpus> cpu_next_timer_{};
  std::array<uint64_t, kMaxCpus> cpu_wfi_wake_mask_{};
  std::atomic<uint64_t> wfi_wake_epoch_{0ULL};

  std::mutex safepoint_mu_;
  std::condition_variable safepoint_cv_;
  std::atomic<bool> safepoint_requested_{false};
  uint32_t total_active_cpus_ = 0;
  uint32_t parked_cpus_ = 0;
  uint32_t parked_task_cpu_ = ~uint32_t{0};
  std::function<void()>* parked_task_ = nullptr;
  bool parked_task_done_ = false;

  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> reboot_requested_{false};
  std::atomic<int> final_exit_code_{0};
  std::atomic<uint64_t> total_guest_insns_{0};

  std::mutex worker_error_mu_;
  std::atomic<bool> has_worker_error_{false};
  Status worker_error_ = Status::Ok();
};

}  // namespace prism
