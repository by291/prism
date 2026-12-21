// =============================================================================
// hw/virtio/async_io_pool.cpp — Shared Bounded Multi-Worker Async I/O Pool
// =============================================================================

#include "hw/virtio/async_io_pool.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

namespace prism {

size_t AsyncIoPool::DefaultWorkerCount() noexcept {
  const size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
  return std::clamp<size_t>(hw, 2U, 4U);
}

AsyncIoPool::AsyncIoPool(size_t num_workers, size_t max_queue_depth,
                         std::function<void()> on_idle_wake)
    : worker_count_(std::max<size_t>(1U, num_workers)),
      max_queue_depth_(std::max<size_t>(1U, max_queue_depth)),
      on_idle_wake_(std::move(on_idle_wake)) {
  workers_.reserve(worker_count_);
  for (size_t i = 0U; i < worker_count_; ++i) {
    workers_.emplace_back([this]() { WorkerLoop(); });
  }
}

AsyncIoPool::~AsyncIoPool() {
  Shutdown();
}

bool AsyncIoPool::TryReserve() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (stopping_) {
    return false;
  }

  if (reserved_ + queue_.size() >= max_queue_depth_) {
    had_backpressure_ = true;
    return false;
  }

  ++reserved_;
  active_tasks_.fetch_add(1U, std::memory_order_acq_rel);
  return true;
}

void AsyncIoPool::CancelReservation() noexcept {
  bool wake_one = false;
  bool wake_all = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    assert(reserved_ > 0U);
    --reserved_;

    // Wake every worker if `Shutdown()` is waiting for the final reserved slot
    // to finish draining so workers can observe `stopping_ && reserved_ == 0U`.
    // Otherwise, if another thread observed backpressure while we held this
    // temporary reservation, delegate watcher notification to a worker thread so
    // this caller never re-enters `VirtioMmioDevice::mu_` inline.
    if (stopping_ && reserved_ == 0U) {
      wake_all = true;
    } else if (had_backpressure_ && !stopping_ && (reserved_ + queue_.size() < max_queue_depth_)) {
      had_backpressure_ = false;
      capacity_notify_pending_ = true;
      wake_one = true;
    }
  }

  if (wake_all) {
    cv_.notify_all();
  } else if (wake_one) {
    cv_.notify_one();
  }

  ReleaseActiveTask();
}

void AsyncIoPool::SubmitReserved(AsyncTask task) {
  bool wake_all = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    assert(reserved_ > 0U);
    --reserved_;
    queue_.push_back(std::move(task));
    // Wake all workers on the final post-`Shutdown()` submission so one pops
    // the task while remaining workers exit on `stopping_ && reserved_ == 0U`.
    wake_all = stopping_ && (reserved_ == 0U);
  }

  if (wake_all) {
    cv_.notify_all();
  } else {
    cv_.notify_one();
  }
}

bool AsyncIoPool::TrySubmit(AsyncTask task) {
  if (!TryReserve()) {
    return false;
  }

  SubmitReserved(std::move(task));
  return true;
}

uint64_t AsyncIoPool::RegisterCapacityWatcher(std::function<void()> on_capacity) {
  if (!on_capacity) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t id = next_watcher_id_++;
  capacity_watchers_.emplace(id, CapacityWatcherEntry{.callback = std::move(on_capacity)});
  return id;
}

void AsyncIoPool::UnregisterCapacityWatcher(uint64_t watcher_id) {
  if (watcher_id == 0ULL) {
    return;
  }

  // Declared before `lock` so any captured callable state is destroyed strictly
  // outside the leaf lock `mu_`.
  std::function<void()> dropped_cb;
  std::unique_lock<std::mutex> lock(mu_);
  auto it = capacity_watchers_.find(watcher_id);
  if (it == capacity_watchers_.end()) {
    return;
  }

  it->second.removed = true;
  dropped_cb = std::move(it->second.callback);
  if (it->second.in_flight == 0U) {
    capacity_watchers_.erase(it);
    return;
  }

  // Wait strictly for in-flight invocations of `watcher_id` so the caller can
  // safely destroy its backend without blocking behind unrelated slow watchers.
  watcher_cv_.wait(lock, [this, watcher_id]() {
    return capacity_watchers_.find(watcher_id) == capacity_watchers_.end();
  });
}

void AsyncIoPool::Shutdown() {
  std::vector<std::thread> to_join;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!stopping_) {
      stopping_ = true;
      capacity_notify_pending_ = false;
      had_backpressure_ = false;
    }
    to_join.swap(workers_);
  }

  cv_.notify_all();
  for (std::thread& worker : to_join) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void AsyncIoPool::ReleaseActiveTask() noexcept {
  // Fire the idle wake callback strictly outside `mu_` when the final reserved,
  // queued, or executing task drains to zero so a parked headless WFI hart
  // wakes and re-checks its pending IRQ / halt condition.
  if (active_tasks_.fetch_sub(1U, std::memory_order_acq_rel) == 1U && on_idle_wake_) {
    on_idle_wake_();
  }
}

void AsyncIoPool::NotifyCapacityWatchers() {
  std::vector<uint64_t> watcher_ids;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_ || capacity_watchers_.empty()) {
      return;
    }

    watcher_ids.reserve(capacity_watchers_.size());
    for (const auto& [id, entry] : capacity_watchers_) {
      if (!entry.removed) {
        watcher_ids.push_back(id);
      }
    }
  }

  // Track `in_flight` strictly around each individual callback invocation (never
  // across the whole snapshot) so unregistering sibling watcher B never blocks
  // behind unrelated slow watcher A regardless of map iteration order.
  for (const uint64_t id : watcher_ids) {
    std::function<void()> cb;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stopping_) {
        break;
      }
      auto it = capacity_watchers_.find(id);
      if (it == capacity_watchers_.end() || it->second.removed) {
        continue;
      }
      cb = it->second.callback;
      ++it->second.in_flight;
    }

    cb();

    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = capacity_watchers_.find(id);
      assert(it != capacity_watchers_.end());
      if (it != capacity_watchers_.end()) {
        assert(it->second.in_flight > 0U);
        --it->second.in_flight;
        if (it->second.in_flight == 0U && it->second.removed) {
          capacity_watchers_.erase(it);
          watcher_cv_.notify_all();
        }
      }
    }
  }
}

void AsyncIoPool::WorkerLoop() {
  while (true) {
    AsyncTask task;
    bool run_watchers = false;

    {
      std::unique_lock<std::mutex> lock(mu_);
      // Keep workers alive while `reserved_ > 0U` even when `stopping_` is set
      // so concurrent `SubmitReserved()` callers never enqueue into a dead pool.
      cv_.wait(lock, [this]() {
        return !queue_.empty() || capacity_notify_pending_ || (stopping_ && reserved_ == 0U);
      });

      if (!queue_.empty()) {
        // Strict FIFO pop order ensures any barrier task (`VIRTIO_BLK_T_FLUSH`)
        // is only popped after all earlier submissions have been popped or run.
        task = std::move(queue_.front());
        queue_.pop_front();

        if (had_backpressure_ && !stopping_ && (reserved_ + queue_.size() < max_queue_depth_)) {
          had_backpressure_ = false;
          run_watchers = true;
        }
      } else if (capacity_notify_pending_) {
        capacity_notify_pending_ = false;
        run_watchers = !stopping_;
      } else if (stopping_ && reserved_ == 0U) {
        return;
      }
    }

    // Notify waiting devices immediately after freeing a queue slot so sibling
    // workers can pick up backpressured chains while this worker runs `task`.
    if (run_watchers) {
      NotifyCapacityWatchers();
    }

    if (task) {
      task();
      ReleaseActiveTask();
    }
  }
}

}  // namespace prism
