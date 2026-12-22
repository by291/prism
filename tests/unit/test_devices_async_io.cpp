// =============================================================================
// tests/unit/test_devices_async_io.cpp — AsyncIoPool & VirtioAsyncDispatcher Tests
// =============================================================================

#include "unit/devices_test_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/wait_helpers.hpp"
#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_async_dispatcher.hpp"

namespace {

using namespace prism::test_devices;
using prism::AsyncIoPool;
using prism::VirtioAsyncDispatcher;

TEST(AsyncIoPoolTest, FifoParallelBackpressureCapacityWatcherAndIdleWake) {
  EXPECT_GE(AsyncIoPool::DefaultWorkerCount(), 2U);
  EXPECT_LE(AsyncIoPool::DefaultWorkerCount(), 4U);

  // 1. Multi-worker parallelism: 2 workers must reach a shared rendezvous
  //    simultaneously without deadlocking.
  {
    std::atomic<int> arrived{0};
    std::promise<void> both_arrived;
    auto both_arrived_future = both_arrived.get_future().share();
    std::atomic<int> idle_wakes{0};

    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/16U,
                     [&]() { idle_wakes.fetch_add(1, std::memory_order_relaxed); });
    EXPECT_EQ(pool.WorkerCount(), 2U);
    EXPECT_FALSE(pool.HasInFlight());

    for (int i = 0; i < 2; ++i) {
      ASSERT_TRUE(pool.TrySubmit([&]() {
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == 1) {
          both_arrived.set_value();
        }
        both_arrived_future.wait();
      }));
    }

    EXPECT_EQ(both_arrived_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    pool.Shutdown();
    pool.Shutdown();  // Must be idempotent.
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_GE(idle_wakes.load(std::memory_order_acquire), 1);
  }

  // 2. Bounded backpressure (`max_queue_depth = 1`, `num_workers = 1`),
  //    capacity watcher firing when a slot frees, and `CancelReservation` idle wake.
  {
    std::atomic<int> idle_wakes{0};
    std::atomic<int> watcher_calls{0};
    std::promise<void> task1_started;
    std::promise<void> release_task1;
    std::promise<void> watcher_fired;
    std::atomic<bool> watcher_signaled{false};
    std::vector<int> order;
    std::mutex order_mu;

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U,
                     [&]() { idle_wakes.fetch_add(1, std::memory_order_relaxed); });

    const uint64_t watcher_id = pool.RegisterCapacityWatcher([&]() {
      watcher_calls.fetch_add(1, std::memory_order_relaxed);
      if (!watcher_signaled.exchange(true, std::memory_order_acq_rel)) {
        watcher_fired.set_value();
      }
    });
    ASSERT_NE(watcher_id, 0ULL);

    // Task 1 occupies the single worker.
    ASSERT_TRUE(pool.TrySubmit([&]() {
      task1_started.set_value();
      release_task1.get_future().wait();
      std::lock_guard<std::mutex> lock(order_mu);
      order.push_back(1);
    }));
    ASSERT_EQ(task1_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);

    // Task 2 fills the 1-slot queue; a third reservation must fail and arm backpressure.
    ASSERT_TRUE(pool.TryReserve());
    EXPECT_TRUE(pool.HasInFlight());
    EXPECT_FALSE(pool.TryReserve());
    pool.SubmitReserved([&]() {
      std::lock_guard<std::mutex> lock(order_mu);
      order.push_back(2);
    });
    EXPECT_FALSE(pool.TryReserve());

    // Unblock Task 1 -> worker pops Task 2 -> capacity frees -> watcher fires.
    release_task1.set_value();
    ASSERT_EQ(watcher_fired.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_GE(watcher_calls.load(std::memory_order_acquire), 1);

    // Submit Task 3 after watcher signals; verify strict FIFO completion order.
    ASSERT_TRUE(pool.TrySubmit([&]() {
      std::lock_guard<std::mutex> lock(order_mu);
      order.push_back(3);
    }));

    pool.UnregisterCapacityWatcher(watcher_id);
    pool.Shutdown();
    EXPECT_EQ(order, (std::vector<int>{1, 2, 3}));
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_GE(idle_wakes.load(std::memory_order_acquire), 1);

    // Post-shutdown `TryReserve` must cleanly return `false`.
    EXPECT_FALSE(pool.TryReserve());
  }

  // 3. `CancelReservation` on the sole reserved slot must clear `HasInFlight()`
  //    and fire `on_idle_wake_` cleanly.
  {
    std::atomic<int> idle_wakes{0};
    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U,
                     [&]() { idle_wakes.fetch_add(1, std::memory_order_relaxed); });
    ASSERT_TRUE(pool.TryReserve());
    EXPECT_TRUE(pool.HasInFlight());
    pool.CancelReservation();
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_EQ(idle_wakes.load(std::memory_order_acquire), 1);
  }
}

TEST(AsyncIoPoolTest, ShutdownWaitsForReservedTaskSubmissionAndCancellationWithoutDeadlock) {
  // Case A: `Shutdown()` must wait until an already-reserved slot is submitted
  // via `SubmitReserved()` and execute that task before returning.
  {
    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/4U);
    ASSERT_TRUE(pool.TryReserve());
    EXPECT_TRUE(pool.HasInFlight());

    std::atomic<bool> shutdown_finished{false};
    std::atomic<bool> task_executed{false};
    std::thread shutdown_thread([&]() {
      pool.Shutdown();
      shutdown_finished.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(shutdown_finished.load(std::memory_order_acquire));

    pool.SubmitReserved([&]() { task_executed.store(true, std::memory_order_release); });
    shutdown_thread.join();

    EXPECT_TRUE(shutdown_finished.load(std::memory_order_acquire));
    EXPECT_TRUE(task_executed.load(std::memory_order_acquire));
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_FALSE(pool.TryReserve());
  }

  // Case B: `Shutdown()` must wait for an in-flight reservation and wake cleanly
  // when `CancelReservation()` releases it without deadlocking.
  {
    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/4U);
    ASSERT_TRUE(pool.TryReserve());

    std::atomic<bool> shutdown_finished{false};
    std::thread shutdown_thread([&]() {
      pool.Shutdown();
      shutdown_finished.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(shutdown_finished.load(std::memory_order_acquire));

    pool.CancelReservation();
    shutdown_thread.join();

    EXPECT_TRUE(shutdown_finished.load(std::memory_order_acquire));
    EXPECT_FALSE(pool.HasInFlight());
  }
}

TEST(VirtioAsyncDispatcherTest, CapacityWatcherRedrainAndStaleResetGenDrop) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 128ULL * 1024ULL;

  // Minimal 2-queue test backend composing `VirtioAsyncDispatcher` as its last member.
  class DispatcherTestBackend final : public VirtioDeviceBackend {
   public:
    using PrepareHook = std::function<VirtioAsyncDispatcher::PrepareResult(
        uint32_t, const VirtqChain&, VirtioTransportAccess&, uint64_t,
        std::function<void(prism::AsyncTask)>)>;

    explicit DispatcherTestBackend(PrepareHook prepare_hook)
        : prepare_hook_(std::move(prepare_hook)) {}

    ~DispatcherTestBackend() override {
      dispatcher_.Detach([this]() { on_drained_calls.fetch_add(1U, std::memory_order_acq_rel); });
    }

    void Attach(AsyncIoPool* pool, prism::VirtioTransport* transport) {
      dispatcher_.Attach(
          pool, transport,
          [this](uint32_t queue_idx, VirtioTransportAccess& access) {
            DrainQueue(queue_idx, access);
          },
          [this]() { on_drained_calls.fetch_add(1U, std::memory_order_acq_rel); });
    }

    VirtioAsyncDispatcher& Dispatcher() noexcept { return dispatcher_; }

    uint32_t DeviceId() const noexcept override { return 99U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }

    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      DrainQueue(queue_idx, transport);
    }

    void OnReset() override { (void)dispatcher_.BeginReset(); }

    void DrainAsync() override {
      dispatcher_.Drain([this]() { on_drained_calls.fetch_add(1U, std::memory_order_acq_rel); });
    }

    std::atomic<uint32_t> on_drained_calls{0U};

   private:
    void DrainQueue(uint32_t queue_idx, VirtioTransportAccess& transport) {
      dispatcher_.DrainQueue(
          queue_idx, transport,
          [this, queue_idx](const VirtqChain& chain, VirtioTransportAccess& access, uint64_t gen,
                            auto&& submit) {
            return prepare_hook_(queue_idx, chain, access, gen,
                                 [&](prism::AsyncTask task) { submit(std::move(task)); });
          });
    }

    std::array<VirtqueueConfig, 2> queues_ = {{
        VirtqueueConfig{.max_size = 16U},
        VirtqueueConfig{.max_size = 16U},
    }};
    PrepareHook prepare_hook_;
    VirtioAsyncDispatcher dispatcher_{2U};
  };

  // 1. Backpressure capacity-watcher re-drain across both queues when a sibling
  //    saturates the shared pool while this backend has `in_flight_ == 0`.
  {
    AddressSpace bus(kDramBase, kDramSize);
    Plic plic;
    plic.Write(1ULL * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    DispatcherTestBackend* backend = nullptr;
    auto backend_ptr = std::make_unique<DispatcherTestBackend>(
        [&](uint32_t queue_idx, const VirtqChain& chain, VirtioTransportAccess& /*access*/,
            uint64_t gen,
            std::function<void(prism::AsyncTask)> submit) -> VirtioAsyncDispatcher::PrepareResult {
          const uint64_t dst_addr = chain.descs[0].addr;
          const uint16_t head_idx = chain.head_idx;
          const uint8_t marker = static_cast<uint8_t>(0x40U + queue_idx * 0x10U + head_idx);
          submit(prism::AsyncTask([backend, gen, queue_idx, head_idx, dst_addr, marker]() {
            backend->Dispatcher().CompleteOnTransport(
                gen, queue_idx, head_idx, [&](VirtioTransportAccess& access) -> uint32_t {
                  return access.DmaWrite(dst_addr, &marker, 1U) ? 1U : 0U;
                });
          }));
          return VirtioAsyncDispatcher::PrepareResult{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
              .inline_bytes_written = 0U,
          };
        });
    backend = backend_ptr.get();
    VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
    backend->Attach(&pool, &dev.Transport());
    EXPECT_TRUE(backend->Dispatcher().IsAttached());

    constexpr uint64_t kQ0Desc = kDramBase + 0x0000ULL;
    constexpr uint64_t kQ0Avail = kDramBase + 0x1000ULL;
    constexpr uint64_t kQ0Used = kDramBase + 0x2000ULL;
    constexpr uint64_t kQ1Desc = kDramBase + 0x3000ULL;
    constexpr uint64_t kQ1Avail = kDramBase + 0x4000ULL;
    constexpr uint64_t kQ1Used = kDramBase + 0x5000ULL;
    constexpr uint64_t kBufBase = kDramBase + 0x6000ULL;

    SetupVirtioV2Queue(dev, 8U, kQ0Desc, kQ0Avail, kQ0Used, 0U);
    SetupVirtioV2Queue(dev, 8U, kQ1Desc, kQ1Avail, kQ1Used, 1U);

    // Saturate the 1-worker, 1-slot pool externally so `TryReserve()` fails
    // while `backend` has zero in-flight jobs of its own.
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    ASSERT_TRUE(pool.TrySubmit([&]() {
      blocker_started.set_value();
      release_blocker.get_future().wait();
    }));
    ASSERT_EQ(blocker_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    ASSERT_TRUE(pool.TrySubmit([]() {}));
    EXPECT_FALSE(pool.TryReserve());

    // Post 2 chains on queue 0 and 1 chain on queue 1; both arm `pending_redrain_`.
    WriteVirtqDesc(bus, kQ0Desc, 0U, kBufBase + 0ULL, 1U, kVirtqDescFlagWrite, 0U);
    WriteVirtqDesc(bus, kQ0Desc, 1U, kBufBase + 16ULL, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ0Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ0Avail + 6ULL, 1U);
    WriteDramU16(bus, kQ0Avail + 2ULL, 2U);

    WriteVirtqDesc(bus, kQ1Desc, 0U, kBufBase + 32ULL, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ1Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ1Avail + 2ULL, 1U);

    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 1ULL);
    EXPECT_EQ(ReadDramU16(bus, kQ0Used + 2ULL), 0U);
    EXPECT_EQ(ReadDramU16(bus, kQ1Used + 2ULL), 0U);

    // Release sibling blocker -> pool capacity watcher re-drains both queues.
    release_blocker.set_value();
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kQ0Used + 2ULL, 2U)) == 2U &&
             prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kQ1Used + 2ULL, 2U)) == 1U;
    }));

    EXPECT_EQ(ReadDramU8(bus, kBufBase + 0ULL), 0x40U);
    EXPECT_EQ(ReadDramU8(bus, kBufBase + 16ULL), 0x41U);
    EXPECT_EQ(ReadDramU8(bus, kBufBase + 32ULL), 0x50U);
    EXPECT_TRUE(plic.SeipPending());

    backend->Attach(nullptr, nullptr);
    EXPECT_FALSE(backend->Dispatcher().IsAttached());
    pool.Shutdown();
  }

  // 2. Stale `reset_gen_` drops both an in-flight `CompleteOnTransport` writeback
  //    and a queued pre-reset task before it even executes.
  {
    AddressSpace bus(kDramBase, kDramSize);
    Plic plic;
    plic.Write(1ULL * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    std::promise<void> chain0_started;
    std::promise<void> allow_chain0_finish;
    std::atomic<uint32_t> writeback_calls{0U};
    std::atomic<uint32_t> chain1_task_calls{0U};

    DispatcherTestBackend* backend = nullptr;
    auto backend_ptr = std::make_unique<DispatcherTestBackend>(
        [&](uint32_t queue_idx, const VirtqChain& chain, VirtioTransportAccess& /*access*/,
            uint64_t gen,
            std::function<void(prism::AsyncTask)> submit) -> VirtioAsyncDispatcher::PrepareResult {
          const uint64_t dst_addr = chain.descs[0].addr;
          const uint16_t head_idx = chain.head_idx;
          submit(prism::AsyncTask([&, backend, gen, queue_idx, head_idx, dst_addr]() {
            if (head_idx == 0U) {
              chain0_started.set_value();
              allow_chain0_finish.get_future().wait();
            } else {
              chain1_task_calls.fetch_add(1U, std::memory_order_acq_rel);
            }

            backend->Dispatcher().CompleteOnTransport(
                gen, queue_idx, head_idx, [&](VirtioTransportAccess& access) -> uint32_t {
                  writeback_calls.fetch_add(1U, std::memory_order_acq_rel);
                  const uint8_t bad_byte = 0xEEU;
                  return access.DmaWrite(dst_addr, &bad_byte, 1U) ? 1U : 0U;
                });
          }));
          return VirtioAsyncDispatcher::PrepareResult{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
              .inline_bytes_written = 0U,
          };
        });
    backend = backend_ptr.get();
    VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/4U);
    backend->Attach(&pool, &dev.Transport());

    constexpr uint64_t kQ0Desc = kDramBase + 0x0000ULL;
    constexpr uint64_t kQ0Avail = kDramBase + 0x1000ULL;
    constexpr uint64_t kQ0Used = kDramBase + 0x2000ULL;
    constexpr uint64_t kBuf0 = kDramBase + 0x3000ULL;
    constexpr uint64_t kBuf1 = kDramBase + 0x3010ULL;

    ASSERT_TRUE(bus.WritePhys(kBuf0, 1, 0xAAULL));
    ASSERT_TRUE(bus.WritePhys(kBuf1, 1, 0xBBULL));
    SetupVirtioV2Queue(dev, 8U, kQ0Desc, kQ0Avail, kQ0Used, 0U);

    WriteVirtqDesc(bus, kQ0Desc, 0U, kBuf0, 1U, kVirtqDescFlagWrite, 0U);
    WriteVirtqDesc(bus, kQ0Desc, 1U, kBuf1, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ0Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ0Avail + 6ULL, 1U);
    WriteDramU16(bus, kQ0Avail + 2ULL, 2U);

    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    ASSERT_EQ(chain0_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);

    // Issue guest `Status = 0` reset while chain 0 is in-flight and chain 1 is queued.
    const uint64_t gen_before_reset = backend->Dispatcher().ResetGen();
    const uint32_t drained_before_reset = backend->on_drained_calls.load(std::memory_order_acquire);
    std::promise<void> reset_done;
    auto reset_done_fut = reset_done.get_future();
    std::thread reset_thread([&]() {
      dev.Write(VirtioMmioDevice::kRegStatus, 4, 0ULL);
      reset_done.set_value();
    });

    ASSERT_TRUE(prism::test::WaitUntil(
        [&]() { return backend->Dispatcher().ResetGen() > gen_before_reset; }));

    // Unblock chain 0; both chain 0's `CompleteOnTransport` and queued chain 1 must drop cleanly.
    allow_chain0_finish.set_value();
    ASSERT_EQ(reset_done_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    reset_thread.join();

    EXPECT_EQ(writeback_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(chain1_task_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ReadDramU16(bus, kQ0Used + 2ULL), 0U);
    EXPECT_EQ(ReadDramU8(bus, kBuf0), 0xAAU);
    EXPECT_EQ(ReadDramU8(bus, kBuf1), 0xBBU);
    EXPECT_FALSE(plic.SeipPending());
    EXPECT_EQ(backend->on_drained_calls.load(std::memory_order_acquire), drained_before_reset + 1U);

    backend->Attach(nullptr, nullptr);
    pool.Shutdown();
  }
}

TEST(AsyncIoPoolTest, UnregisterCapacityWatcherDoesNotBlockOnSiblingWatcher) {
  AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/1U);

  std::promise<void> watcher_a_entered;
  auto watcher_a_entered_fut = watcher_a_entered.get_future();
  std::atomic<bool> watcher_a_signaled{false};
  std::promise<void> release_watcher_a;
  auto release_watcher_a_fut = release_watcher_a.get_future().share();
  std::atomic<uint32_t> watcher_b_calls{0U};

  const uint64_t watcher_a = pool.RegisterCapacityWatcher([&]() {
    if (!watcher_a_signaled.exchange(true, std::memory_order_acq_rel)) {
      watcher_a_entered.set_value();
    }
    release_watcher_a_fut.wait();
  });
  const uint64_t watcher_b = pool.RegisterCapacityWatcher(
      [&]() { watcher_b_calls.fetch_add(1U, std::memory_order_relaxed); });
  ASSERT_NE(watcher_a, 0ULL);
  ASSERT_NE(watcher_b, 0ULL);

  // Occupy both workers and fill the 1-slot queue so `TryReserve()` arms backpressure.
  std::promise<void> blocker1_started;
  std::promise<void> blocker2_started;
  std::promise<void> release_blockers;
  auto release_blockers_fut = release_blockers.get_future().share();

  ASSERT_TRUE(pool.TrySubmit([&]() {
    blocker1_started.set_value();
    release_blockers_fut.wait();
  }));
  ASSERT_EQ(blocker1_started.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  ASSERT_TRUE(pool.TrySubmit([&]() {
    blocker2_started.set_value();
    release_blockers_fut.wait();
  }));
  ASSERT_EQ(blocker2_started.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  ASSERT_TRUE(pool.TrySubmit([]() {}));
  EXPECT_FALSE(pool.TryReserve());

  // Release both blockers so a worker pops the queued item and blocks inside `watcher_a`.
  release_blockers.set_value();
  ASSERT_EQ(watcher_a_entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);

  // Unregistering sibling `watcher_b` must return immediately while `watcher_a` is blocked.
  std::promise<void> unreg_b_done;
  auto unreg_b_done_fut = unreg_b_done.get_future();
  std::thread unreg_b_thread([&]() {
    pool.UnregisterCapacityWatcher(watcher_b);
    unreg_b_done.set_value();
  });
  EXPECT_EQ(unreg_b_done_fut.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);

  // Unregistering `watcher_a` itself must block until `release_watcher_a` is signaled.
  std::promise<void> unreg_a_done;
  auto unreg_a_done_fut = unreg_a_done.get_future();
  std::thread unreg_a_thread([&]() {
    pool.UnregisterCapacityWatcher(watcher_a);
    unreg_a_done.set_value();
  });
  prism::test::SleepMs(30);
  EXPECT_EQ(unreg_a_done_fut.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);

  release_watcher_a.set_value();
  EXPECT_EQ(unreg_b_done_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  EXPECT_EQ(unreg_a_done_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  unreg_b_thread.join();
  unreg_a_thread.join();

  // Unknown and already-unregistered watcher IDs must return cleanly.
  pool.UnregisterCapacityWatcher(0ULL);
  pool.UnregisterCapacityWatcher(watcher_b);
  pool.UnregisterCapacityWatcher(999999ULL);

  pool.Shutdown();
}

TEST(VirtioAsyncDispatcherTest, BackpressureDekkerRecheckAndStaleResetWatcherDrop) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 128ULL * 1024ULL;

  class DispatcherTestBackend final : public VirtioDeviceBackend {
   public:
    using PrepareHook = std::function<VirtioAsyncDispatcher::PrepareResult(
        uint32_t, const VirtqChain&, VirtioTransportAccess&, uint64_t,
        std::function<void(prism::AsyncTask)>)>;

    explicit DispatcherTestBackend(PrepareHook prepare_hook)
        : prepare_hook_(std::move(prepare_hook)) {}

    ~DispatcherTestBackend() override { dispatcher_.Detach(); }

    void Attach(AsyncIoPool* pool, prism::VirtioTransport* transport) {
      dispatcher_.Attach(pool, transport,
                         [this](uint32_t queue_idx, VirtioTransportAccess& access) {
                           DrainQueue(queue_idx, access);
                         });
    }

    VirtioAsyncDispatcher& Dispatcher() noexcept { return dispatcher_; }

    uint32_t DeviceId() const noexcept override { return 99U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }

    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      DrainQueue(queue_idx, transport);
    }

    void OnReset() override { (void)dispatcher_.BeginReset(); }
    void DrainAsync() override { dispatcher_.Drain(); }

   private:
    void DrainQueue(uint32_t queue_idx, VirtioTransportAccess& transport) {
      dispatcher_.DrainQueue(
          queue_idx, transport,
          [this, queue_idx](const VirtqChain& chain, VirtioTransportAccess& access, uint64_t gen,
                            auto&& submit) {
            return prepare_hook_(queue_idx, chain, access, gen,
                                 [&](prism::AsyncTask task) { submit(std::move(task)); });
          });
    }

    std::array<VirtqueueConfig, 1> queues_ = {{VirtqueueConfig{.max_size = 16U}}};
    PrepareHook prepare_hook_;
    VirtioAsyncDispatcher dispatcher_{1U};
  };

  // Subtest A: Dekker store-before-recheck high-contention stress across 200
  // batches on a 2-worker, 1-slot pool (zero lost wakeups).
  {
    AddressSpace bus(kDramBase, kDramSize);
    Plic plic;
    plic.Write(1ULL * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    DispatcherTestBackend* backend = nullptr;
    auto backend_ptr = std::make_unique<DispatcherTestBackend>(
        [&](uint32_t queue_idx, const VirtqChain& chain, VirtioTransportAccess& /*access*/,
            uint64_t gen,
            std::function<void(prism::AsyncTask)> submit) -> VirtioAsyncDispatcher::PrepareResult {
          const uint64_t dst_addr = chain.descs[0].addr;
          const uint16_t head_idx = chain.head_idx;
          const uint8_t marker = static_cast<uint8_t>(head_idx);
          submit(prism::AsyncTask([backend, gen, queue_idx, head_idx, dst_addr, marker]() {
            backend->Dispatcher().CompleteOnTransport(
                gen, queue_idx, head_idx, [&](VirtioTransportAccess& access) -> uint32_t {
                  return access.DmaWrite(dst_addr, &marker, 1U) ? 1U : 0U;
                });
          }));
          return VirtioAsyncDispatcher::PrepareResult{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
              .inline_bytes_written = 0U,
          };
        });
    backend = backend_ptr.get();
    VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/1U);
    backend->Attach(&pool, &dev.Transport());

    constexpr uint32_t kQueueSize = 16U;
    constexpr uint32_t kIterations = 200U;
    constexpr uint32_t kBatchSize = 4U;
    constexpr uint64_t kQ0Desc = kDramBase + 0x0000ULL;
    constexpr uint64_t kQ0Avail = kDramBase + 0x1000ULL;
    constexpr uint64_t kQ0Used = kDramBase + 0x2000ULL;
    constexpr uint64_t kBufBase = kDramBase + 0x3000ULL;

    SetupVirtioV2Queue(dev, kQueueSize, kQ0Desc, kQ0Avail, kQ0Used, 0U);
    uint8_t* const avail_idx_ptr = bus.DramHostPtr(kQ0Avail + 2ULL, 2U);
    uint8_t* const used_idx_ptr = bus.DramHostPtr(kQ0Used + 2ULL, 2U);
    ASSERT_NE(avail_idx_ptr, nullptr);
    ASSERT_NE(used_idx_ptr, nullptr);

    uint16_t posted = 0U;
    bool ring_wait_ok = true;
    std::thread producer([&]() {
      for (uint32_t iter = 0U; iter < kIterations; ++iter) {
        ring_wait_ok = prism::test::WaitUntil([&]() {
          const uint16_t used_idx = prism::test::AtomicLoadU16Acquire(used_idx_ptr);
          return static_cast<uint16_t>(posted - used_idx) + kBatchSize <= kQueueSize;
        });
        if (!ring_wait_ok) {
          return;
        }

        for (uint32_t j = 0U; j < kBatchSize; ++j) {
          const uint16_t slot = static_cast<uint16_t>(posted % kQueueSize);
          WriteVirtqDesc(bus, kQ0Desc, slot, kBufBase + static_cast<uint64_t>(slot) * 16ULL, 1U,
                         kVirtqDescFlagWrite, 0U);
          WriteDramU16(bus, kQ0Avail + 4ULL + static_cast<uint64_t>(slot) * 2ULL, slot);
          ++posted;
          std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(avail_idx_ptr))
              .store(posted, std::memory_order_release);
          dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
        }
      }
    });
    producer.join();

    ASSERT_TRUE(ring_wait_ok);
    constexpr uint16_t kTotalChains = static_cast<uint16_t>(kIterations * kBatchSize);
    EXPECT_EQ(posted, kTotalChains);
    ASSERT_TRUE(prism::test::WaitUntil(
        [&]() { return prism::test::AtomicLoadU16Acquire(used_idx_ptr) == kTotalChains; },
        std::chrono::seconds(5)));

    backend->Attach(nullptr, nullptr);
    pool.Shutdown();
  }

  // Subtest B: A capacity watcher that captured `gen0` before `BeginReset()`
  // must drop its re-drain inside `WithLockedAccess` even when `pending_redrain_`
  // is re-armed for `gen1` and pool capacity is available.
  {
    AddressSpace bus(kDramBase, kDramSize);
    Plic plic;
    std::atomic<uint32_t> prepare_calls{0U};

    auto backend_ptr = std::make_unique<DispatcherTestBackend>(
        [&](uint32_t /*queue_idx*/, const VirtqChain& /*chain*/, VirtioTransportAccess& /*access*/,
            uint64_t /*gen*/,
            std::function<void(prism::AsyncTask)>) -> VirtioAsyncDispatcher::PrepareResult {
          prepare_calls.fetch_add(1U, std::memory_order_acq_rel);
          return VirtioAsyncDispatcher::PrepareResult{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::COMPLETED_INLINE,
              .inline_bytes_written = 0U,
          };
        });
    DispatcherTestBackend* backend = backend_ptr.get();
    VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
    backend->Attach(&pool, &dev.Transport());

    constexpr uint64_t kQ0Desc = kDramBase + 0x0000ULL;
    constexpr uint64_t kQ0Avail = kDramBase + 0x1000ULL;
    constexpr uint64_t kQ0Used = kDramBase + 0x2000ULL;
    constexpr uint64_t kBuf0 = kDramBase + 0x3000ULL;

    SetupVirtioV2Queue(dev, 8U, kQ0Desc, kQ0Avail, kQ0Used, 0U);
    WriteVirtqDesc(bus, kQ0Desc, 0U, kBuf0, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ0Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ0Avail + 2ULL, 1U);

    // Saturate the 1-worker, 1-slot pool and arm `pending_redrain_[0]` at `gen0`.
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    std::promise<void> blocker_finished;
    std::promise<void> watcher1_finished;
    std::promise<void> release_queued_item;

    ASSERT_TRUE(pool.TrySubmit([&]() {
      blocker_started.set_value();
      release_blocker.get_future().wait();
      blocker_finished.set_value();
    }));
    ASSERT_EQ(blocker_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    ASSERT_TRUE(pool.TrySubmit([&]() {
      // Runs strictly after watcher #1 returns and before watcher #2 fires.
      watcher1_finished.set_value();
      release_queued_item.get_future().wait();
    }));
    EXPECT_FALSE(pool.TryReserve());

    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    EXPECT_EQ(prepare_calls.load(std::memory_order_acquire), 0U);

    // Hold `VirtioTransport::mu_` while releasing the blocker so watcher #1
    // captures `gen0`, sees `pending_redrain_[0] == true`, and blocks on `mu_`.
    std::promise<void> transport_locked;
    std::promise<void> allow_reset_and_unlock;
    std::thread lock_holder([&]() {
      dev.Transport().WithLockedAccess([&](VirtioTransportAccess& access) {
        transport_locked.set_value();
        allow_reset_and_unlock.get_future().wait();

        // Advance `reset_gen_` to `gen1`, re-arm `pending_redrain_[0]` under
        // temporary backpressure, then free the slot before unlocking `mu_`.
        backend->OnReset();
        ASSERT_TRUE(pool.TryReserve());
        backend->OnQueueNotify(0U, access);
        pool.CancelReservation();
      });
    });

    ASSERT_EQ(transport_locked.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    release_blocker.set_value();
    ASSERT_EQ(blocker_finished.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    prism::test::SleepMs(50);

    allow_reset_and_unlock.set_value();
    lock_holder.join();

    ASSERT_EQ(watcher1_finished.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_EQ(prepare_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ReadDramU16(bus, kQ0Used + 2ULL), 0U);

    // Releasing the parked task lets the fresh `gen1` watcher #2 drain cleanly.
    release_queued_item.set_value();
    ASSERT_TRUE(prism::test::WaitUntil(
        [&]() { return prepare_calls.load(std::memory_order_acquire) == 1U; },
        std::chrono::seconds(5)));

    backend->Attach(nullptr, nullptr);
    pool.Shutdown();
  }
}

TEST(AsyncIoPoolTest, AsyncTaskInlineSboAndHeapOverflowMoveLifecycle) {
  int live_inline = 0;
  int live_heap = 0;

  struct Tracked {
    int* counter = nullptr;
    Tracked(int* c) noexcept : counter(c) { ++(*counter); }
    Tracked(Tracked&& other) noexcept : counter(other.counter) { other.counter = nullptr; }
    Tracked& operator=(Tracked&&) = delete;
    ~Tracked() {
      if (counter != nullptr) {
        --(*counter);
      }
    }
  };

  int sum = 0;
  {
    auto small_fn = [&sum, t = Tracked(&live_inline), v = 42]() mutable { sum += v; };
    static_assert(prism::AsyncTask::FitsInline<decltype(small_fn)>());
    prism::AsyncTask t1(std::move(small_fn));
    prism::AsyncTask t2(std::move(t1));
    EXPECT_FALSE(static_cast<bool>(t1));
    EXPECT_TRUE(static_cast<bool>(t2));
    t2();

    std::array<uint64_t, 48> big_payload{};
    big_payload[47] = 100ULL;
    auto big_fn = [&sum, t = Tracked(&live_heap), big_payload]() mutable {
      sum += static_cast<int>(big_payload[47]);
    };
    static_assert(!prism::AsyncTask::FitsInline<decltype(big_fn)>());
    prism::AsyncTask h1(std::move(big_fn));
    prism::AsyncTask h2;
    h2 = std::move(h1);
    EXPECT_FALSE(static_cast<bool>(h1));
    EXPECT_TRUE(static_cast<bool>(h2));
    h2();
  }

  EXPECT_EQ(sum, 142);
  EXPECT_EQ(live_inline, 0);
  EXPECT_EQ(live_heap, 0);
}

}  // namespace
