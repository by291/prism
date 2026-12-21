// =============================================================================
// hw/virtio/virtio_async_dispatcher.cpp — Shared Async VirtIO Queue Dispatcher
// =============================================================================

#include "hw/virtio/virtio_async_dispatcher.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

VirtioAsyncDispatcher::VirtioAsyncDispatcher(size_t num_queues)
    : num_queues_(std::min(num_queues, kMaxQueues)) {
  assert(num_queues <= kMaxQueues);

  for (auto& flag : pending_redrain_) {
    flag.store(false, std::memory_order_relaxed);
  }
}

VirtioAsyncDispatcher::~VirtioAsyncDispatcher() {
  Detach();
}

void VirtioAsyncDispatcher::Attach(
    AsyncIoPool* pool, VirtioTransport* transport,
    std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn,
    const std::function<void()>& on_drained) {
  Detach(on_drained);

  if (pool == nullptr || transport == nullptr) {
    return;
  }

  pool_ = pool;
  transport_ = transport;
  redrain_queue_fn_ = std::move(redrain_queue_fn);

  // Register a capacity watcher so if a sibling device saturates the shared
  // `AsyncIoPool` while this backend has `in_flight_ == 0`, freeing any slot
  // wakes every queue with `pending_redrain_` armed.
  capacity_watcher_id_ = pool_->RegisterCapacityWatcher([this]() {
    // Capture `reset_gen_` before scanning `pending_redrain_` so a concurrent
    // `BeginReset()` invalidates this wakeup before we acquire `VirtioTransport::mu_`.
    const uint64_t gen = reset_gen_.load(std::memory_order_acquire);
    bool any_pending = false;
    for (size_t q = 0U; q < num_queues_; ++q) {
      if (pending_redrain_[q].load(std::memory_order_acquire)) {
        any_pending = true;
        break;
      }
    }
    if (!any_pending) {
      return;
    }

    transport_->WithLockedAccess([this, gen](VirtioTransportAccess& access) {
      if (!redrain_queue_fn_ || reset_gen_.load(std::memory_order_acquire) != gen) {
        return;
      }
      for (size_t q = 0U; q < num_queues_; ++q) {
        if (pending_redrain_[q].load(std::memory_order_acquire)) {
          redrain_queue_fn_(static_cast<uint32_t>(q), access);
        }
      }
    });
  });
}

void VirtioAsyncDispatcher::Detach(const std::function<void()>& on_drained) {
  if (pool_ != nullptr && capacity_watcher_id_ != 0ULL) {
    pool_->UnregisterCapacityWatcher(capacity_watcher_id_);
    capacity_watcher_id_ = 0ULL;
  }

  for (size_t q = 0U; q < num_queues_; ++q) {
    pending_redrain_[q].store(false, std::memory_order_release);
  }

  Drain(on_drained);

  pool_ = nullptr;
  transport_ = nullptr;
  redrain_queue_fn_ = {};
}

uint64_t VirtioAsyncDispatcher::BeginReset() noexcept {
  const uint64_t new_gen = reset_gen_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  for (size_t q = 0U; q < num_queues_; ++q) {
    pending_redrain_[q].store(false, std::memory_order_release);
  }

  // Wake any `mu_`-synchronized waiters without blocking under `VirtioTransport::mu_`.
  std::lock_guard<std::mutex> lock(mu_);
  drain_cv_.notify_all();
  return new_gen;
}

void VirtioAsyncDispatcher::Drain(const std::function<void()>& on_drained) {
  {
    std::unique_lock<std::mutex> lock(mu_);
    drain_cv_.wait(lock, [this]() { return in_flight_ == 0U; });
  }

  if (on_drained) {
    on_drained();
  }
}

void VirtioAsyncDispatcher::FinishInFlight() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (in_flight_ > 0U) {
    --in_flight_;
  }
  if (in_flight_ == 0U) {
    drain_cv_.notify_all();
  }
}

}  // namespace prism
