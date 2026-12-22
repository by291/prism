// =============================================================================
// machine/smp_coordinator.cpp — Cross-CPU SMC Coherence & Unified WFI Idle
// =============================================================================

#include "machine/smp_coordinator.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "core/mmu/address_space.hpp"
#include "jit/backend/shared_tb_store.hpp"
#include "machine/arch_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/host_console.hpp"
#include "machine/platform_board.hpp"

namespace prism {
namespace {

constexpr uint32_t kUnboundCpuId = ~uint32_t{0};
thread_local uint32_t t_bound_cpu_id = kUnboundCpuId;

}  // namespace

SmpCoordinator::ScopedCpuThreadBind::ScopedCpuThreadBind(uint32_t cpu_id) noexcept
    : prev_cpu_id_(t_bound_cpu_id) {
  t_bound_cpu_id = cpu_id;
}

SmpCoordinator::ScopedCpuThreadBind::~ScopedCpuThreadBind() noexcept {
  t_bound_cpu_id = prev_cpu_id_;
}

void SmpCoordinator::KickRunningCpus() const noexcept {
  if (kick_cpus_cb_) {
    kick_cpus_cb_();
  }
}
namespace {

// Converts remaining timer ticks into a bounded host sleep slice (50 us..2 ms)
// in overflow-free 64-bit arithmetic so wall-clock WFI stays responsive to
// interactive stdin, GDB `Ctrl-C`, and remote IPIs.
uint64_t ComputeWallWfiWaitUs(uint64_t ticks_left, uint64_t hz) noexcept {
  constexpr uint64_t kMinWaitUs = 50ULL;
  constexpr uint64_t kMaxWaitUs = 2000ULL;
  constexpr uint64_t kUsPerSec = 1'000'000ULL;

  if (ticks_left == 0ULL) {
    return kMinWaitUs;
  }

  const uint64_t safe_hz = std::max<uint64_t>(1ULL, hz);
  // Saturate at `kMaxWaitUs` (2 ms = 1/500 s) before multiplying so portable
  // 64-bit arithmetic never overflows for arbitrary timer frequencies.
  const uint64_t max_ticks_for_cap =
      (safe_hz / 500ULL) + ((safe_hz % 500ULL) != 0ULL ? 1ULL : 0ULL);
  if (ticks_left >= max_ticks_for_cap) {
    return kMaxWaitUs;
  }

  const uint64_t us = (ticks_left <= (std::numeric_limits<uint64_t>::max() / kUsPerSec))
                          ? ((ticks_left * kUsPerSec) / safe_hz)
                          : (ticks_left / std::max<uint64_t>(1ULL, safe_hz / kUsPerSec));
  return std::clamp(us, kMinWaitUs, kMaxWaitUs);
}

}  // namespace

SmpCoordinator::SmpCoordinator(PlatformBoard& board, std::vector<std::unique_ptr<CpuContext>>& cpus,
                               HostConsole& console, std::shared_ptr<spdlog::logger> logger)
    : board_(board), cpus_(cpus), console_(console), logger_(std::move(logger)) {
  cpu_next_timer_.fill(std::numeric_limits<uint64_t>::max());
  cpu_wfi_wake_mask_.fill(0ULL);
}

void SmpCoordinator::ResetRunState() {
  PrepareForReboot();
  total_guest_insns_.store(0, std::memory_order_relaxed);
}

void SmpCoordinator::PrepareForReboot() {
  stop_requested_.store(false, std::memory_order_release);
  reboot_requested_.store(false, std::memory_order_release);
  final_exit_code_.store(0, std::memory_order_release);
  has_worker_error_.store(false, std::memory_order_release);
  worker_error_ = Status::Ok();
  sleeping_cpus_ = 0;
  cpu_next_timer_.fill(std::numeric_limits<uint64_t>::max());
  cpu_wfi_wake_mask_.fill(0ULL);
  wfi_wake_epoch_.store(0ULL, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lock(safepoint_mu_);
    safepoint_requested_.store(false, std::memory_order_release);
    total_active_cpus_ = static_cast<uint32_t>(cpus_.size());
    parked_cpus_ = 0U;
  }
}

void SmpCoordinator::RequestStop(int exit_code) {
  bool expected = false;
  if (stop_requested_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    final_exit_code_.store(exit_code, std::memory_order_release);
  }

  // Wake any CPU (single-CPU or SMP) parked inside `HandleWfiIdle`, and pull
  // any hardware-accelerated vCPU out of `hv_vcpu_run()` immediately.
  NotifyWakeAll();
  KickRunningCpus();
}

void SmpCoordinator::RequestReboot() {
  // Publish `reboot_requested_` before asserting `stop_requested_` so any CPU
  // or outer orchestration check that sees `StopRequested()` immediately sees
  // the reboot intent.
  reboot_requested_.store(true, std::memory_order_release);
  RequestStop(0);
}

bool SmpCoordinator::ShouldStop() const noexcept {
  return stop_requested_.load(std::memory_order_acquire) || console_.SigintReceived();
}

void SmpCoordinator::RecordWorkerError(const Status& st) {
  {
    std::lock_guard<std::mutex> lock(worker_error_mu_);
    if (!has_worker_error_.load(std::memory_order_relaxed)) {
      worker_error_ = st;
      has_worker_error_.store(true, std::memory_order_release);
    }
  }
  RequestStop(1);
}

void SmpCoordinator::NotifyWakeAll() {
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
  }
  wake_cv_.notify_all();
}

void SmpCoordinator::AddRetiredInsns(CpuContext& ctx, uint64_t delta) noexcept {
  ctx.stats.guest_insns += delta;
  if (cpus_.size() > 1U) {
    total_guest_insns_.fetch_add(delta, std::memory_order_relaxed);
  } else {
    total_guest_insns_.store(ctx.stats.guest_insns, std::memory_order_relaxed);
  }
}

void SmpCoordinator::MarkCpuCodePage(CpuContext& ctx, Addr paddr) {
  const uint32_t self_bit = uint32_t{1} << ctx.cpu_id;
  if ((board_.Bus().CodePageHartMask(paddr) & self_bit) != 0U) {
    return;
  }

  const bool first_marker = board_.Bus().MarkCodePage(paddr, ctx.cpu_id);
  // Always clear our own SoftTLB `write_tag`s so any prior virtual alias on
  // this CPU cannot bypass SMC detection on subsequent stores.
  ctx.tlb.InvalidateAllWriteTags();

  if (first_marker && cpus_.size() > 1U) {
    // Dekker wait-free shootdown: clear every remote CPU's `write_tag` slots
    // across `seq_cst` fences BEFORE `TranslateBlock()` fetches guest bytes.
    ShootdownRemoteWriteTags(ctx.cpu_id);
  }
}

void SmpCoordinator::ShootdownRemoteWriteTags(uint32_t self_cpu_id) {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  for (const auto& other : cpus_) {
    if (other->cpu_id != self_cpu_id) {
      other->tlb.InvalidateAllWriteTags();
    }
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void SmpCoordinator::BroadcastCodePageWrite(uint64_t paddr, int32_t origin_cpu_id) {
  const uint64_t page_base = paddr & ~kPageMask;
  uint32_t mask = board_.Bus().CodePageHartMask(page_base);
  if (mask == 0U) {
    return;
  }

  if (shared_store_ != nullptr) {
    // Invalidate all shared TBs spanning `page_base` FIRST (unconditionally
    // advancing `SmcWriteSeq()` and clearing `kSharedCodePageBit`), then re-load
    // the per-CPU mask so any sibling CPU that marked `page_base` just before
    // invalidation is guaranteed to receive its pending `LocalVaddrCache` flush.
    (void)shared_store_->InvalidatePhysPage(page_base);
    mask = board_.Bus().CodePageHartMask(page_base);
  }

  for (const auto& ctx : cpus_) {
    if ((mask & (uint32_t{1} << ctx->cpu_id)) == 0U) {
      continue;
    }

    if (static_cast<int32_t>(ctx->cpu_id) == origin_cpu_id) {
      InvalidateCpuCodePage(*ctx, page_base);
    } else {
      // Never mutate a remote CPU's JIT cache or `CpuState::exec_budget`;
      // enqueue the physical page for drain on that CPU's own thread (or via
      // slow-store sync when `origin_cpu_id == -1` from VirtIO DMA).
      {
        std::lock_guard<std::mutex> lock(ctx->smc_mu);
        ctx->pending_smc_pages.push_back(page_base);
      }
      ctx->has_pending_smc.store(true, std::memory_order_release);
    }
  }
}

void SmpCoordinator::DrainPendingSmc(CpuContext& ctx) {
  if (!ctx.has_pending_smc.load(std::memory_order_acquire)) {
    return;
  }

  std::vector<uint64_t> pages;
  {
    std::lock_guard<std::mutex> lock(ctx.smc_mu);
    pages.swap(ctx.pending_smc_pages);
    ctx.has_pending_smc.store(false, std::memory_order_release);
  }

  for (uint64_t page_base : pages) {
    InvalidateCpuCodePage(ctx, page_base);
  }
}

void SmpCoordinator::InvalidateCpuCodePage(CpuContext& ctx, uint64_t page_base) {
  if (ctx.engine != nullptr) {
    ctx.engine->InvalidatePhysPage(ctx, page_base);
  }

  // Unmark this CPU's bit on `page_base` so physical pages freed by the OS and
  // reused for data/stack regain native SoftTLB write fast paths once no CPU
  // holds compiled TBs on that page.
  board_.Bus().UnmarkCodePage(page_base, ctx.cpu_id);
  ctx.cpu.exec_budget = 0;
}

void SmpCoordinator::FlushAllCpuJit(CpuContext& ctx) {
  if (ctx.engine != nullptr) {
    ctx.engine->FlushAll(ctx);
  }
  board_.Bus().ClearAllCodePages(ctx.cpu_id);
}

void SmpCoordinator::WaitSafepointRelease(std::unique_lock<std::mutex>& lock) {
  const uint32_t self_cpu = t_bound_cpu_id;
  for (;;) {
    safepoint_cv_.wait(lock, [this, self_cpu]() {
      return !safepoint_requested_.load(std::memory_order_relaxed) ||
             (parked_task_ != nullptr && parked_task_cpu_ == self_cpu);
    });
    if (parked_task_ != nullptr && parked_task_cpu_ == self_cpu) {
      std::function<void()>* const task = parked_task_;
      parked_task_ = nullptr;
      lock.unlock();
      (*task)();
      lock.lock();
      parked_task_done_ = true;
      safepoint_cv_.notify_all();
      continue;
    }
    break;
  }
}

void SmpCoordinator::RunOnParkedCpu(uint32_t target_cpu, std::function<void()> task) {
  if (!task) {
    return;
  }

  // Execute inline if we are already on `target_cpu`'s owning thread (or if no
  // worker threads are active, such as single-CPU JIT initial pause).
  if (t_bound_cpu_id == target_cpu || t_bound_cpu_id == kUnboundCpuId || cpus_.size() <= 1U) {
    task();
    return;
  }

  std::unique_lock<std::mutex> lock(safepoint_mu_);
  parked_task_cpu_ = target_cpu;
  parked_task_ = &task;
  parked_task_done_ = false;
  safepoint_cv_.notify_all();
  safepoint_cv_.wait(lock, [this]() { return parked_task_done_; });
  parked_task_cpu_ = kUnboundCpuId;
}

void SmpCoordinator::CheckSafepoint() {
  if (!safepoint_requested_.load(std::memory_order_acquire)) {
    return;
  }

  std::unique_lock<std::mutex> lock(safepoint_mu_);
  if (!safepoint_requested_.load(std::memory_order_relaxed)) {
    return;
  }

  ++parked_cpus_;
  safepoint_cv_.notify_all();
  WaitSafepointRelease(lock);
  --parked_cpus_;
}

// RAII guard counting an idle (powered-off or WFI-sleeping) CPU as parked for
// global safepoints strictly before locking `wake_mu_` and unmarking it after
// unlocking `wake_mu_`, keeping `safepoint_mu_` and `wake_mu_` disjoint.
struct SmpCoordinator::IdleSafepointGuard {
  SmpCoordinator& self;
  explicit IdleSafepointGuard(SmpCoordinator& s) : self(s) { self.EnterWfiSafepoint(); }
  ~IdleSafepointGuard() { self.LeaveWfiSafepoint(); }
  IdleSafepointGuard(const IdleSafepointGuard&) = delete;
  IdleSafepointGuard& operator=(const IdleSafepointGuard&) = delete;
};

void SmpCoordinator::EnterWfiSafepoint() {
  std::lock_guard<std::mutex> lock(safepoint_mu_);
  ++parked_cpus_;
  safepoint_cv_.notify_all();
}

void SmpCoordinator::LeaveWfiSafepoint() {
  std::unique_lock<std::mutex> lock(safepoint_mu_);
  WaitSafepointRelease(lock);
  --parked_cpus_;
}

void SmpCoordinator::MarkCpuExited() {
  std::lock_guard<std::mutex> lock(safepoint_mu_);
  if (total_active_cpus_ > 0U) {
    --total_active_cpus_;
  }
  safepoint_cv_.notify_all();
}

bool SmpCoordinator::RunAtSafepoint(const std::function<void()>& action, bool wake_wfi_after) {
  std::unique_lock<std::mutex> lock(safepoint_mu_);

  if (safepoint_requested_.load(std::memory_order_relaxed)) {
    // Another CPU is already leading a safepoint flush or GDB pause: park as
    // a follower until the leader completes so we never double-flush or race.
    ++parked_cpus_;
    safepoint_cv_.notify_all();
    WaitSafepointRelease(lock);
    --parked_cpus_;
    return false;
  }

  // Become the safepoint leader and kick any hardware-accelerated sibling vCPUs
  // strictly OUTSIDE `safepoint_mu_` so `safepoint_mu_` stays a leaf lock.
  safepoint_requested_.store(true, std::memory_order_release);
  ++parked_cpus_;
  if (parked_cpus_ < total_active_cpus_ && kick_cpus_cb_) {
    lock.unlock();
    KickRunningCpus();
    lock.lock();
  }
  safepoint_cv_.wait(lock, [this]() { return parked_cpus_ >= total_active_cpus_; });

  // Release `safepoint_mu_` while executing `action()` (keeping
  // `safepoint_requested_ == true` so no parked CPU can resume) so long
  // blocking actions such as `GdbStub::ServeUntilResume()` never stall CPUs
  // transitioning from `WFI` into `LeaveWfiSafepoint()`.
  if (action) {
    lock.unlock();
    action();
    lock.lock();
  }

  safepoint_requested_.store(false, std::memory_order_release);
  --parked_cpus_;
  safepoint_cv_.notify_all();
  lock.unlock();

  // Strictly outside `safepoint_mu_` (never nesting `safepoint_mu_` and
  // `wake_mu_`), bump `wfi_wake_epoch_` and wake all `WFI` sleepers so any
  // CPU stepped or PC-modified by GDB exits `HandleWfiIdle` in 0 ms.
  if (wake_wfi_after) {
    wfi_wake_epoch_.fetch_add(1U, std::memory_order_acq_rel);
    NotifyWakeAll();
  }
  return true;
}

void SmpCoordinator::RequestSharedFlush() {
  if (shared_store_ == nullptr) {
    return;
  }

  (void)RunAtSafepoint([this]() {
    shared_store_->FlushAll();
    for (const auto& ctx : cpus_) {
      board_.Bus().ClearAllCodePages(ctx->cpu_id);
    }
  });
}

void SmpCoordinator::BroadcastTlbFlush(uint32_t origin_cpu_id, uint8_t scope, uint64_t vaddr,
                                       bool asid_scoped) {
  if (cpus_.size() <= 1U) {
    return;
  }

  // Park all sibling CPUs at a deadlock-free safepoint before touching their
  // owner-private `SoftTlb` and `LocalVaddrCache` structures.
  (void)RunAtSafepoint([this, origin_cpu_id, scope, vaddr, asid_scoped]() {
    for (const auto& ctx : cpus_) {
      if (ctx->cpu_id == origin_cpu_id) {
        continue;
      }
      ctx->arch->FlushTlbLocal(*ctx, scope, vaddr, asid_scoped);
    }
  });
}

void SmpCoordinator::BroadcastIcacheFlush(uint32_t origin_cpu_id) {
  if (cpus_.size() <= 1U) {
    return;
  }

  // Every store or DMA write to a marked physical code page already invalidated
  // `SharedTbStore` and enqueued `pending_smc_pages` on sibling CPUs. Fast-path
  // return with zero safepoint when no sibling has pending SMC pages to drain;
  // otherwise drain ONLY those modified pages at a safepoint without wiping the
  // entire shared JIT code cache or code-page write-protection marks.
  bool any_pending = false;
  for (const auto& ctx : cpus_) {
    if (ctx->cpu_id != origin_cpu_id && ctx->has_pending_smc.load(std::memory_order_acquire)) {
      any_pending = true;
      break;
    }
  }
  if (!any_pending) {
    return;
  }

  (void)RunAtSafepoint([this, origin_cpu_id]() {
    for (const auto& ctx : cpus_) {
      if (ctx->cpu_id == origin_cpu_id) {
        continue;
      }
      DrainPendingSmc(*ctx);
    }
  });
}

bool SmpCoordinator::WaitWhilePoweredOff(CpuContext& ctx) {
  if (ShouldStop()) {
    return false;
  }
  if (ctx.arch->HasPendingPowerOn()) {
    return true;
  }

  // Park inside `IdleSafepointGuard` BEFORE acquiring `wake_mu_` so global
  // safepoints (GDB all-stop, shared CodeCache flush, `TLBI *IS`) never stall
  // waiting for a powered-off secondary CPU.
  {
    IdleSafepointGuard guard(*this);
    std::unique_lock<std::mutex> lock(wake_mu_);
    cpu_next_timer_[ctx.cpu_id] = std::numeric_limits<uint64_t>::max();
    cpu_wfi_wake_mask_[ctx.cpu_id] = 0ULL;
    ++sleeping_cpus_;

    wake_cv_.wait(lock, [&]() {
      return ShouldStop() || SafepointRequested() || ctx.arch->HasPendingPowerOn() ||
             !ctx.arch->IsPoweredOff();
    });

    --sleeping_cpus_;
  }

  return !ShouldStop();
}

bool SmpCoordinator::ComputeNextTimerDeadline(CpuContext& ctx,
                                              uint64_t& next_timer_out) const noexcept {
  uint64_t board_cmp = std::numeric_limits<uint64_t>::max();
  const bool board_cmp_valid = board_.CpuTimerCompare(ctx.cpu_id, board_cmp);
  return ctx.arch->ComputeNextTimerDeadline(board_.TimerNow(), board_cmp, board_cmp_valid,
                                            next_timer_out);
}

WfiOutcome SmpCoordinator::HandleWfiIdle(CpuContext& ctx,
                                         const std::function<bool()>& has_external_wake_sources,
                                         const std::function<bool()>& extra_wake_ready) {
  board_.SyncCpuIrqLines(ctx.cpu_id, *ctx.arch);
  if (ShouldStop()) {
    ctx.arch->ClearWfiRequested();
    return {.keep_running = false, .external_wake = false};
  }

  if (ctx.arch->IsPoweredOff()) {
    // Exit HLT immediately when an INIT IPI transitions a live AP to powered-off
    // so `Machine::RunCpuLoop` enters the owning-thread reset and park path.
    ctx.arch->ClearWfiRequested();
    return {.keep_running = true, .external_wake = true};
  }

  if (extra_wake_ready && extra_wake_ready()) {
    ctx.arch->ClearWfiRequested();
    return {.keep_running = true, .external_wake = true};
  }

  if (ctx.arch->HasWfiWakeEvent()) {
    ctx.arch->ClearWfiRequested();
    return {.keep_running = true, .external_wake = false};
  }

  uint64_t next_timer = std::numeric_limits<uint64_t>::max();
  if (ComputeNextTimerDeadline(ctx, next_timer)) {
    board_.SyncCpuIrqLines(ctx.cpu_id, *ctx.arch);
    ctx.arch->ClearWfiRequested();
    return {.keep_running = true, .external_wake = false};
  }

  // Snapshot enabled WFI wake lines and any CPU-local timer deadline strictly
  // BEFORE entering `IdleSafepointGuard` so `has_enabled_wake()` inside the
  // condition-variable wait only touches lock-free board atomics and never
  // races with concurrent GDB safepoints inspecting `ctx.arch`.
  uint64_t cpu_timer_deadline = std::numeric_limits<uint64_t>::max();
  const uint64_t wake_mask = ctx.arch->SnapshotWfiWakeMask(cpu_timer_deadline);
  const uint64_t wake_epoch = wfi_wake_epoch_.load(std::memory_order_acquire);

  auto ext_sources_active = [&]() -> bool {
    return has_external_wake_sources && has_external_wake_sources();
  };

  auto has_enabled_wake = [&]() -> bool {
    if (ShouldStop() || SafepointRequested() || ctx.arch->IsPoweredOff() ||
        wfi_wake_epoch_.load(std::memory_order_acquire) != wake_epoch) {
      return true;
    }
    if (extra_wake_ready && extra_wake_ready()) {
      return true;
    }
    if (board_.HasPendingWfiIrq(ctx.cpu_id, wake_mask, cpu_timer_deadline)) {
      return true;
    }
    if (next_timer != std::numeric_limits<uint64_t>::max() && board_.TimerNow() >= next_timer) {
      return true;
    }
    return false;
  };

  // Count this CPU as parked for global safepoints BEFORE acquiring `wake_mu_`
  // and leave the safepoint AFTER releasing `wake_mu_`, keeping `safepoint_mu_`
  // and `wake_mu_` 100% disjoint (mathematically deadlock-free).
  {
    IdleSafepointGuard safepoint_guard(*this);
    std::unique_lock<std::mutex> lock(wake_mu_);
    cpu_next_timer_[ctx.cpu_id] = next_timer;
    cpu_wfi_wake_mask_[ctx.cpu_id] = wake_mask;
    ++sleeping_cpus_;

    if (!has_enabled_wake()) {
      if (sleeping_cpus_ == cpus_.size()) {
        // Every CPU (including the sole CPU when `--smp 1`) is simultaneously
        // parked in `WFI`: compute the earliest pending timer across all CPUs.
        uint64_t min_timer = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0U; i < cpus_.size(); ++i) {
          min_timer = std::min(min_timer, cpu_next_timer_[i]);
        }

        const bool has_ext = ext_sources_active();
        if (min_timer == std::numeric_limits<uint64_t>::max() && !has_ext) {
          // Guard against halting the VM while a sibling CPU already has a
          // pending power-on (e.g., SIPI/PSCI CPU_ON) or enabled WFI IRQ that
          // has not yet exited its wait loop and decremented `sleeping_cpus_`.
          auto any_sibling_waking = [&]() -> bool {
            for (size_t i = 0U; i < cpus_.size(); ++i) {
              if (cpus_[i]->arch->HasPendingPowerOn() ||
                  board_.HasPendingWfiIrq(static_cast<uint32_t>(i), cpu_wfi_wake_mask_[i],
                                          std::numeric_limits<uint64_t>::max())) {
                return true;
              }
            }
            return false;
          };
          if (any_sibling_waking()) {
            wake_cv_.wait_for(lock, std::chrono::milliseconds(1), [&]() {
              return has_enabled_wake() || sleeping_cpus_ < cpus_.size() || !any_sibling_waking();
            });
          } else {
            --sleeping_cpus_;
            cpu_next_timer_[ctx.cpu_id] = std::numeric_limits<uint64_t>::max();
            cpu_wfi_wake_mask_[ctx.cpu_id] = 0ULL;
            lock.unlock();
            if (logger_ != nullptr) {
              logger_->warn("WFI executed with no enabled timers or host wake sources; halting");
            }
            RequestStop(0);
            return {.keep_running = false, .external_wake = false};
          }
        } else if (board_.TimerIsWallClock()) {
          // Wall-clock mode (Linux): wait for real time or any async I/O / IRQ
          // wakeup without warping the platform counter ahead.
          uint64_t wait_us = 10'000ULL;
          if (min_timer != std::numeric_limits<uint64_t>::max()) {
            const uint64_t cur = board_.TimerNow();
            const uint64_t ticks_left = (min_timer > cur) ? (min_timer - cur) : 0ULL;
            wait_us = ComputeWallWfiWaitUs(ticks_left, board_.TimerFreqHz());
          }
          wake_cv_.wait_for(lock, std::chrono::microseconds(wait_us), [&]() {
            return has_enabled_wake() ||
                   (min_timer == std::numeric_limits<uint64_t>::max() && !ext_sources_active());
          });
        } else if (min_timer != std::numeric_limits<uint64_t>::max()) {
          // Instruction-tick mode (`xv6` / bare metal): when interactive host
          // sources are active, pause briefly so idle guests stay responsive
          // without burning 100% CPU before advancing virtual timer ticks.
          if (has_ext) {
            wake_cv_.wait_for(lock, std::chrono::milliseconds(2), has_enabled_wake);
          }
          if (!has_enabled_wake() && sleeping_cpus_ == cpus_.size()) {
            board_.AdvanceTimerTo(min_timer);
            wake_cv_.notify_all();
          }
        } else {
          // No timer armed, but external host wake sources are active: wait
          // until an IRQ, stop signal, GDB wakeup, or source EOF arrives.
          wake_cv_.wait_for(lock, std::chrono::milliseconds(10),
                            [&]() { return has_enabled_wake() || !ext_sources_active(); });
        }
      } else {
        // At least one sibling CPU is actively running; honor this CPU's own
        // pending timer deadline instead of sleeping a flat 2 ms so short SMP
        // timers (`hrtimer`, `usleep`, RCU sync) never oversleep.
        uint64_t wait_us = 2000ULL;
        if (board_.TimerIsWallClock() && next_timer != std::numeric_limits<uint64_t>::max()) {
          const uint64_t cur = board_.TimerNow();
          const uint64_t ticks_left = (next_timer > cur) ? (next_timer - cur) : 0ULL;
          wait_us = ComputeWallWfiWaitUs(ticks_left, board_.TimerFreqHz());
        }
        wake_cv_.wait_for(lock, std::chrono::microseconds(wait_us), has_enabled_wake);
      }
    }

    --sleeping_cpus_;
    cpu_next_timer_[ctx.cpu_id] = std::numeric_limits<uint64_t>::max();
    cpu_wfi_wake_mask_[ctx.cpu_id] = 0ULL;
  }

  const bool ext_woke = extra_wake_ready && extra_wake_ready();
  board_.SyncCpuIrqLines(ctx.cpu_id, *ctx.arch);
  if (ext_woke || ctx.arch->HasWfiWakeEvent() || ctx.arch->IsPoweredOff()) {
    ctx.arch->ClearWfiRequested();
  }

  return {.keep_running = !ShouldStop(), .external_wake = ext_woke};
}

}  // namespace prism
