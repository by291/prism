#pragma once

// =============================================================================
// hw/virtio/async_io_pool.hpp — Shared Bounded Multi-Worker Async I/O Pool
// =============================================================================
//
// Owns a fixed pool of host worker threads shared across asynchronous VirtIO
// peripherals (`VirtioBlkBackend` and `VirtioFsBackend`) so blocking host
// filesystem and disk syscalls (`pread`, `pwrite`, `fsync`, `openat`, etc.)
// execute off vCPU hart threads without stalling guest execution or sibling
// MMIO accesses.
//
// CONCURRENCY & BACKPRESSURE DESIGN:
//   1. Two-step reservation (`TryReserve` + `SubmitReserved` / `CancelReservation`)
//      lets VirtIO backends check bounded queue capacity BEFORE popping a guest
//      descriptor chain from `avail`, so saturated queues never drop chains and
//      never fall back to running blocking I/O under `VirtioMmioDevice::mu_`.
//   2. Tasks are popped strictly in FIFO order (`std::deque`), allowing
//      `VirtioBlkBackend` write barriers (`VIRTIO_BLK_T_FLUSH`) to wait for all
//      earlier `kReqOut` submissions without worker-pool starvation deadlocks.
//   3. Capacity watchers (`RegisterCapacityWatcher`) are invoked strictly on
//      worker threads (never inside `TryReserve` / `CancelReservation`) whenever
//      slots free up after backpressure, ensuring even cross-device saturation
//      cannot stall a sibling VirtIO device whose own `in_flight_ == 0`.
//   4. `HasInFlight()` tracks every reserved, queued, and executing task; when
//      the count transitions `1 -> 0`, `on_idle_wake_` fires outside `mu_` so a
//      headless hart parked in `WFI` re-evaluates its halt/IRQ condition.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prism {

// Move-only zero-overhead callable wrapper with 256-byte inline small-buffer
// optimization (SBO). Avoids heap allocations for hot `VirtioBlkBackend` and
// `VirtioFsBackend` async tasks while seamlessly falling back to heap storage
// for oversized callables.
class AsyncTask {
 public:
  static constexpr size_t kInlineSize = 256U;
  static constexpr size_t kInlineAlign = alignof(std::max_align_t);

  template <typename F>
  static constexpr bool FitsInline() noexcept {
    using Decay = std::decay_t<F>;
    return sizeof(Decay) <= kInlineSize && alignof(Decay) <= kInlineAlign &&
           std::is_nothrow_move_constructible_v<Decay>;
  }

  AsyncTask() noexcept = default;
  AsyncTask(std::nullptr_t) noexcept {}

  template <typename F, typename Decay = std::decay_t<F>,
            std::enable_if_t<!std::is_same_v<Decay, AsyncTask>, int> = 0>
  AsyncTask(F&& fn) {
    if constexpr (FitsInline<Decay>()) {
      ::new (&storage_) Decay(std::forward<F>(fn));
      ops_ = &kInlineOps<Decay>;
    } else {
      auto* ptr = new Decay(std::forward<F>(fn));
      ::new (&storage_) Decay*(ptr);
      ops_ = &kHeapOps<Decay>;
    }
  }

  AsyncTask(AsyncTask&& other) noexcept : ops_(other.ops_) {
    if (ops_ != nullptr) {
      ops_->move_construct(&storage_, &other.storage_);
      other.ops_ = nullptr;
    }
  }

  AsyncTask& operator=(AsyncTask&& other) noexcept {
    if (this != &other) {
      Reset();
      ops_ = other.ops_;
      if (ops_ != nullptr) {
        ops_->move_construct(&storage_, &other.storage_);
        other.ops_ = nullptr;
      }
    }
    return *this;
  }

  AsyncTask(const AsyncTask&) = delete;
  AsyncTask& operator=(const AsyncTask&) = delete;

  ~AsyncTask() { Reset(); }

  explicit operator bool() const noexcept { return ops_ != nullptr; }

  void operator()() {
    if (ops_ != nullptr) {
      ops_->invoke(&storage_);
    }
  }

  void Reset() noexcept {
    if (ops_ != nullptr) {
      ops_->destroy(&storage_);
      ops_ = nullptr;
    }
  }

 private:
  struct Ops {
    void (*invoke)(void*);
    void (*move_construct)(void* dst, void* src) noexcept;
    void (*destroy)(void*) noexcept;
  };

  template <typename Decay>
  static constexpr Ops kInlineOps = {
      [](void* s) { (*std::launder(reinterpret_cast<Decay*>(s)))(); },
      [](void* dst, void* src) noexcept {
        Decay* src_obj = std::launder(reinterpret_cast<Decay*>(src));
        ::new (dst) Decay(std::move(*src_obj));
        src_obj->~Decay();
      },
      [](void* s) noexcept { std::launder(reinterpret_cast<Decay*>(s))->~Decay(); },
  };

  template <typename Decay>
  static constexpr Ops kHeapOps = {
      [](void* s) { (**std::launder(reinterpret_cast<Decay**>(s)))(); },
      [](void* dst, void* src) noexcept {
        Decay** src_ptr = std::launder(reinterpret_cast<Decay**>(src));
        ::new (dst) Decay*(*src_ptr);
        *src_ptr = nullptr;
      },
      [](void* s) noexcept {
        Decay** ptr = std::launder(reinterpret_cast<Decay**>(s));
        delete *ptr;
        *ptr = nullptr;
      },
  };

  alignas(kInlineAlign) std::byte storage_[kInlineSize];
  const Ops* ops_ = nullptr;
};

// Shared bounded FIFO worker thread pool for host-side asynchronous VirtIO I/O.
class AsyncIoPool {
 public:
  // Default upper bound on simultaneously reserved + queued tasks across all
  // attached VirtIO-blk and VirtIO-fs devices (exceeds the combined virtqueue
  // capacity of 1 block slot + 4 fs slots = 1664).
  static constexpr size_t kDefaultMaxQueueDepth = 2048U;

  // Resolves the default worker thread count: `clamp(hardware_concurrency, 2, 4)`.
  static size_t DefaultWorkerCount() noexcept;

  explicit AsyncIoPool(size_t num_workers = DefaultWorkerCount(),
                       size_t max_queue_depth = kDefaultMaxQueueDepth,
                       std::function<void()> on_idle_wake = {});
  ~AsyncIoPool();

  AsyncIoPool(const AsyncIoPool&) = delete;
  AsyncIoPool& operator=(const AsyncIoPool&) = delete;

  // Non-blocking capacity reservation called BEFORE popping a guest `avail`
  // descriptor chain. Returns `false` if shutting down or `reserved + queued`
  // has reached `max_queue_depth_`. Increments `active_tasks_` on success.
  bool TryReserve() noexcept;

  // Releases a slot acquired via `TryReserve()` when the caller does not submit
  // a task (for example, `PopAvail` returned `false` or the chain was invalid).
  void CancelReservation() noexcept;

  // Enqueues `task` into a slot previously acquired via `TryReserve()`. Never
  // blocks and cannot fail. Workers execute queued tasks in strict FIFO pop order.
  void SubmitReserved(AsyncTask task);

  // Convenience wrapper (`TryReserve` + `SubmitReserved`) for standalone callers.
  bool TrySubmit(AsyncTask task);

  // Registers a callback invoked from worker threads whenever queue capacity
  // frees up after a `TryReserve()` backpressure event. Returns a non-zero ID.
  uint64_t RegisterCapacityWatcher(std::function<void()> on_capacity);

  // Removes a previously registered capacity watcher and blocks strictly until
  // any currently executing invocations of `watcher_id` have returned
  // (guaranteeing safe backend destruction without stalling on sibling watchers).
  void UnregisterCapacityWatcher(uint64_t watcher_id);

  // Returns `true` iff any reserved, queued, or currently executing task exists.
  bool HasInFlight() const noexcept { return active_tasks_.load(std::memory_order_acquire) > 0U; }

  // Marks the pool as stopping, drains all already-queued tasks, and joins
  // every worker thread. Safe to call multiple times.
  void Shutdown();

  size_t WorkerCount() const noexcept { return worker_count_; }
  size_t MaxQueueDepth() const noexcept { return max_queue_depth_; }

 private:
  void WorkerLoop();
  void NotifyCapacityWatchers();
  void ReleaseActiveTask() noexcept;

  size_t worker_count_ = 0U;
  size_t max_queue_depth_ = kDefaultMaxQueueDepth;
  std::function<void()> on_idle_wake_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable watcher_cv_;

  std::deque<AsyncTask> queue_;
  size_t reserved_ = 0U;
  bool had_backpressure_ = false;
  bool capacity_notify_pending_ = false;
  bool stopping_ = false;

  struct CapacityWatcherEntry {
    std::function<void()> callback;
    size_t in_flight = 0U;
    bool removed = false;
  };

  uint64_t next_watcher_id_ = 1ULL;
  std::unordered_map<uint64_t, CapacityWatcherEntry> capacity_watchers_;

  std::atomic<size_t> active_tasks_{0U};
  std::vector<std::thread> workers_;
};

}  // namespace prism
