#pragma once

// =============================================================================
// hw/virtio/virtio_async_dispatcher.hpp — Shared Async VirtIO Queue Dispatcher
// =============================================================================
//
// Non-template orchestration helper composed by asynchronous VirtIO device
// backends (`VirtioBlkBackend`, `VirtioFsBackend`) to share a single verified
// implementation of:
//   - Two-step `AsyncIoPool::TryReserve()` backpressure before popping guest
//     available descriptor chains (`PopAvail`), preventing dropped chains or
//     blocking syscalls while holding `VirtioTransport::mu_`.
//   - Capacity-watcher registration on `AsyncIoPool` so cross-device saturation
//     automatically re-drains queues that observed backpressure.
//   - Monotonic `reset_gen_` generation guarding across both worker start and
//     `VirtioTransport::WithLockedAccess()` completion writebacks so stale
//     pre-reset work never mutates post-reset guest memory, used rings, or IRQs.
//   - In-flight worker tracking and blocking `Drain()` / `Detach()` barriers.
//
// LOCK ORDERING & TEARDOWN INVARIANTS:
//   1. Strict global lock order: `VirtioTransport::mu_` ->
//      `VirtioAsyncDispatcher::mu_` (never reversed). Backends with their own
//      leaf locks (e.g. `VirtioBlkBackend::flush_mu_`) must never nest them
//      with `VirtioAsyncDispatcher::mu_`.
//   2. Owning backends MUST declare `VirtioAsyncDispatcher` as their LAST data
//      member AND explicitly call `Detach(on_drained)` at the top of their
//      destructor before closing backing files or destroying sub-objects.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

// Reusable asynchronous VirtIO queue dispatcher over a shared `AsyncIoPool`.
class VirtioAsyncDispatcher {
 public:
  // Upper bound on per-device virtqueues tracked for backpressure re-draining.
  // Matches `VirtioTransport`'s 64-bit `dirty_queue_mask` and comfortably covers
  // multi-queue backends such as `VirtioFsBackend` (`1` hiprio + up to `16`
  // request queues = `17` queues).
  static constexpr size_t kMaxQueues = 64U;

  // Outcome returned by a backend's `prepare_fn` inside `DrainQueue`.
  enum class PrepareOutcome : uint8_t {
    SUBMIT,
    COMPLETED_INLINE,
  };

  // Lightweight result returned by `prepare_fn` inside `DrainQueue` (when
  // returning `SUBMIT`, the backend has already called `submit(worker_fn)`).
  struct PrepareResult {
    PrepareOutcome outcome = PrepareOutcome::COMPLETED_INLINE;
    uint32_t inline_bytes_written = 0U;
  };

  explicit VirtioAsyncDispatcher(size_t num_queues);
  ~VirtioAsyncDispatcher();

  VirtioAsyncDispatcher(const VirtioAsyncDispatcher&) = delete;
  VirtioAsyncDispatcher& operator=(const VirtioAsyncDispatcher&) = delete;
  VirtioAsyncDispatcher(VirtioAsyncDispatcher&&) = delete;
  VirtioAsyncDispatcher& operator=(VirtioAsyncDispatcher&&) = delete;

  // Returns `true` when both an `AsyncIoPool` and `VirtioTransport` are attached.
  bool IsAttached() const noexcept { return pool_ != nullptr && transport_ != nullptr; }

  // Returns the current reset generation counter with acquire semantics.
  uint64_t ResetGen() const noexcept { return reset_gen_.load(std::memory_order_acquire); }

  // Attaches (or detaches when either pointer is null) an `AsyncIoPool` and
  // owning `VirtioTransport`. Always detaches and drains any prior wiring
  // first, invoking `on_drained` once `in_flight_ == 0`.
  void Attach(AsyncIoPool* pool, VirtioTransport* transport,
              std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn,
              const std::function<void()>& on_drained = {});

  // Unregisters the pool capacity watcher, clears pending re-drain flags,
  // blocks until all in-flight worker tasks exit (`Drain(on_drained)`), and
  // resets the pool/transport bindings.
  void Detach(const std::function<void()>& on_drained = {});

  // Non-blocking reset hook safe to invoke under `VirtioTransport::mu_`.
  // Increments `reset_gen_`, clears all `pending_redrain_` flags, notifies
  // `drain_cv_` under `mu_`, and returns the new generation number.
  uint64_t BeginReset() noexcept;

  // Blocks until `in_flight_ == 0`, then invokes `on_drained` (if non-empty)
  // after releasing `mu_`. Must NOT be called while holding `VirtioTransport::mu_`.
  void Drain(const std::function<void()>& on_drained = {});

  // Drains available chains from `queue_idx` under `VirtioTransport::mu_`,
  // reusing `scratch_chain_`, reserving pool capacity prior to each `PopAvail`,
  // and invoking `prepare_fn(chain, transport, gen, submit)` where `submit(fn)`
  // wraps `fn` once with `InFlightGuard` directly into an inline-SBO `AsyncTask`.
  template <typename PrepareFn>
  void DrainQueue(uint32_t queue_idx, VirtioTransportAccess& transport, PrepareFn&& prepare_fn) {
    if (!IsAttached() || queue_idx >= num_queues_) {
      return;
    }

    if (scratch_chain_.descs.capacity() < 8U) {
      scratch_chain_.descs.reserve(8U);
    }

    bool completed_inline = false;

    while (true) {
      // Reserve bounded queue capacity BEFORE popping from the guest `avail`
      // ring so backpressure leaves unpopped chains intact for automatic re-drain
      // instead of dropping chains or running blocking I/O under `VirtioTransport::mu_`.
      if (!pool_->TryReserve()) {
        // Dekker store-before-recheck against `AsyncIoPool::WorkerLoop()` /
        // `CancelReservation()`: publish `pending_redrain_` with `seq_cst` before
        // probing `TryReserve()` a second time so a concurrent slot release either
        // makes the second probe succeed or observes `pending_redrain_ == true`.
        pending_redrain_[queue_idx].store(true, std::memory_order_seq_cst);
        if (!pool_->TryReserve()) {
          break;
        }
        pending_redrain_[queue_idx].store(false, std::memory_order_release);
      }

      if (!transport.PopAvail(queue_idx, scratch_chain_)) {
        pool_->CancelReservation();
        pending_redrain_[queue_idx].store(false, std::memory_order_release);
        break;
      }

      const uint64_t gen = reset_gen_.load(std::memory_order_acquire);
      bool submitted = false;

      auto submit = [this, gen, &submitted](auto&& worker_fn) {
        using Fn = std::decay_t<decltype(worker_fn)>;
        {
          // Strict lock order: `VirtioTransport::mu_` -> `VirtioAsyncDispatcher::mu_`.
          std::lock_guard<std::mutex> lock(mu_);
          ++in_flight_;
        }
        submitted = true;
        pool_->SubmitReserved(
            AsyncTask([this, gen, task = std::forward<decltype(worker_fn)>(worker_fn)]() mutable {
              struct InFlightGuard {
                VirtioAsyncDispatcher& self;
                ~InFlightGuard() { self.FinishInFlight(); }
              } guard{*this};

              // Move `task` into a local declared after `guard` so any captures
              // inside `task` are destroyed strictly before `in_flight_` drops
              // to zero and `Drain()` is allowed to return.
              Fn local_task = std::move(task);

              // Abort early if the device was already reset while queued.
              if (reset_gen_.load(std::memory_order_acquire) != gen) {
                return;
              }
              local_task();
            }));
      };

      const PrepareResult res = prepare_fn(scratch_chain_, transport, gen, submit);

      if (res.outcome == PrepareOutcome::COMPLETED_INLINE || !submitted) {
        if (!submitted) {
          pool_->CancelReservation();
        }
        if (transport.PushUsed(queue_idx, scratch_chain_.head_idx, res.inline_bytes_written)) {
          completed_inline = true;
        }
        continue;
      }
    }

    if (completed_inline) {
      transport.RaiseUsedIrq();
    }
  }

  // Acquires `VirtioTransport::mu_` via `WithLockedAccess`, drops stale
  // completions when `reset_gen_ != expected_gen`, runs `writeback_fn` to write
  // guest DMA results, pushes `{head_idx, bytes_written}` to the used ring
  // (raising an IRQ only if `PushUsed` succeeds), and re-drains `queue_idx` if
  // backpressure left `pending_redrain_[queue_idx]` set.
  template <typename WritebackFn>
  void CompleteOnTransport(uint64_t expected_gen, uint32_t queue_idx, uint16_t head_idx,
                           WritebackFn&& writeback_fn) {
    if (transport_ == nullptr) {
      return;
    }

    transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
      // Re-check reset generation under `VirtioTransport::mu_` so a concurrent
      // guest reset never observes stale DMA writes, used entries, or IRQs.
      if (reset_gen_.load(std::memory_order_acquire) != expected_gen) {
        return;
      }

      const uint32_t bytes_written = writeback_fn(access);

      if (access.PushUsed(queue_idx, head_idx, bytes_written)) {
        access.RaiseUsedIrq();
      }

      if (queue_idx < num_queues_ && pending_redrain_[queue_idx].load(std::memory_order_acquire) &&
          redrain_queue_fn_) {
        redrain_queue_fn_(queue_idx, access);
      }
    });
  }

 private:
  void FinishInFlight() noexcept;

  size_t num_queues_ = 0U;
  AsyncIoPool* pool_ = nullptr;
  VirtioTransport* transport_ = nullptr;
  uint64_t capacity_watcher_id_ = 0ULL;
  std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn_;
  // Reusable descriptor-chain buffer guarded by `VirtioTransport::mu_`.
  VirtqChain scratch_chain_{};

  std::atomic<uint64_t> reset_gen_{0ULL};
  std::array<std::atomic<bool>, kMaxQueues> pending_redrain_{};

  // Lock ordering: `VirtioTransport::mu_` -> `VirtioAsyncDispatcher::mu_`.
  std::mutex mu_;
  std::condition_variable drain_cv_;
  size_t in_flight_ = 0U;
};

}  // namespace prism
