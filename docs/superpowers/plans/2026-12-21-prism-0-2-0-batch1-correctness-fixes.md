# `prism` `0.2.0` Batch 1 — Concurrency & Edge-Case Correctness Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate all three audited correctness and concurrency bugs (`AsyncIoPool`/`VirtioAsyncDispatcher` backpressure wakeup & watcher teardown races, `X86Mmu::CheckWatchpoint` duplication & hit-address/RMW mismatch, and `ArmVirtBoard::HasPendingWfiIrq` powered-off CPU wake-mask bug) with targeted regression tests before beginning `0.2.0` interface refactors.

**Architecture:** Each fix addresses the root architectural invariant rather than a local workaround: (1) Dekker store-before-recheck backpressure signaling + `reset_gen_` validation + per-watcher in-flight reference counting in `AsyncIoPool`/`VirtioAsyncDispatcher`; (2) unifying `X86Mmu` host GDB watchpoint matching onto the shared `MatchWatchpoint()` helper with explicit `(is_read, is_write)` flags matching RV64 and AArch64; (3) introducing a named `kA64WfiWakeIrq` wake-mask bit shared between `Aarch64Cpu` and `ArmVirtBoard` matching the `VirtBoard`/`X86Q35Board` `wake_mask` contract.

**Tech Stack:** C++20, CMake/Ninja, GoogleTest (`ctest --preset default`), `scripts/check_include_dag.py`, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-21-prism-0-2-0-architecture-cleanup-design.md` (§3.1, §4 Stage 1, §5)

---

## Global Constraints

- **Target branch:** Direct commits on `main` (no feature branch; never push).
- **Commit style:** Grouped semantic Conventional Commits (`fix(hw): ...`, `fix(x86): ...`, `fix(aarch64): ...`); never use `phase*` or `batch*` prefixes.
- **Code style:** Strict `.clang-format` (Google C++20, 100-column limit), `// ===...===` file banners, logical blank lines, detailed comments documenting concurrency invariants and lock ordering.
- **Layering gate:** `python3 scripts/check_include_dag.py --verbose` must report 0 violations after every task.
- **Verification gate:** Full `ctest --preset default --output-on-failure -j 8` and `clang-format --dry-run --Werror` on all touched files must pass with 0 failures/diffs.
- **Lock hierarchy (`VirtioAsyncDispatcher`):** Strict `VirtioTransport::mu_` → `VirtioAsyncDispatcher::mu_`, and `AsyncIoPool::mu_` is strictly a leaf lock (never held while invoking callbacks or acquiring `VirtioTransport::mu_`).

## Review Focus

1. **Backpressure wakeup right between failed `TryReserve()` and `pending_redrain_` arming:** A worker popping the last queued item between the first `TryReserve() == false` and `pending_redrain_[q].store(true)` must never leave the queue stranded (pinned by Task 1 Dekker stress test).
2. **Stale pre-reset capacity watcher acquiring `VirtioTransport::mu_` after `BeginReset()`:** A watcher that observed `pending_redrain_` before a guest reset must not re-drain after `reset_gen_` advances (pinned by Task 1 reset-race test).
3. **Unregistering watcher B while sibling watcher A is blocked inside its callback:** `UnregisterCapacityWatcher(id_B)` must return immediately without deadlocking or stalling on unrelated watcher A, while still blocking if `id_B` itself is currently executing (pinned by Task 1 per-watcher unregister test).
4. **Watchpoint hit address & RMW read-watchpoint parity on x86_64:** A byte access starting *inside* a multi-byte watchpoint (`vaddr > wp.addr`) must report `max(vaddr, wp.addr) == vaddr`, a wide access starting *before* a watchpoint (`vaddr < wp.addr`) must report `wp.addr`, and `AtomicRmw`/`AtomicCmpxchg`/`AtomicCmpxchg16b` must trigger `WatchpointType::READ` (`Z3`) watchpoints just like RV64/AArch64 (pinned by Task 2 tests).
5. **Powered-off secondary AArch64 CPU with stale pending GIC wake flag:** When CPU 1 is powered off (`wake_mask == 0ULL`) and has a pending GIC interrupt, `ArmVirtBoard::HasPendingWfiIrq(1, 0ULL, UINT64_MAX)` must return `false` so `SmpCoordinator::HandleWfiIdle()` does not spin forever when CPU 0 halts in `WFI` (pinned by Task 3 tests).

---

### Task 1: Fix `AsyncIoPool` Per-Watcher Tracking & `VirtioAsyncDispatcher` Lost-Wakeup / `reset_gen_` Race

**Files:**
- Modify: `src/hw/virtio/async_io_pool.hpp:190-235`
- Modify: `src/hw/virtio/async_io_pool.cpp:108-190`
- Modify: `src/hw/virtio/virtio_async_dispatcher.hpp:115-135`
- Modify: `src/hw/virtio/virtio_async_dispatcher.cpp:43-70`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Consumes: Existing `AsyncIoPool` (`TryReserve`, `CancelReservation`, `SubmitReserved`, `RegisterCapacityWatcher`, `UnregisterCapacityWatcher`) and `VirtioAsyncDispatcher` (`DrainQueue`, `Attach`, `BeginReset`).
- Produces:
  - `AsyncIoPool::UnregisterCapacityWatcher(uint64_t watcher_id)` waits strictly for invocations of `watcher_id` (not sibling watchers) using per-watcher `{std::function<void()> callback; size_t in_flight; bool removed;}` entries.
  - `VirtioAsyncDispatcher::DrainQueue(...)` performs Dekker store-before-recheck (`pending_redrain_[queue_idx].store(true, std::memory_order_seq_cst)` followed by a second `pool_->TryReserve()` probe, clearing `pending_redrain_[queue_idx]` if the retry succeeds).
  - `VirtioAsyncDispatcher::Attach(...)` capacity watcher captures `const uint64_t gen = reset_gen_.load(std::memory_order_acquire)` before scanning `pending_redrain_` and drops the re-drain inside `WithLockedAccess` if `reset_gen_.load(std::memory_order_acquire) != gen`.

- [ ] **Step 1: Write failing regression tests in `tests/unit/test_devices.cpp`**

Add two focused tests right after `VirtioAsyncDispatcherTest.CapacityWatcherRedrainAndStaleResetGenDrop`:
1. `TEST(AsyncIoPoolTest, UnregisterCapacityWatcherDoesNotBlockOnSiblingWatcher)`:
   - Create a 2-worker, 1-slot `AsyncIoPool`.
   - Register watcher A (`watcher_a`) that signals `watcher_a_entered` and blocks on `release_watcher_a`.
   - Register watcher B (`watcher_b`) that returns immediately.
   - Trigger backpressure (`TrySubmit` blocker + queued item + failing `TryReserve`), then release the blocker so a worker invokes `watcher_a`.
   - Wait until `watcher_a_entered` is ready, then on a helper thread call `pool.UnregisterCapacityWatcher(watcher_b)` and assert it completes within 500 ms *while `watcher_a` is still blocked* (`EXPECT_EQ(unreg_b_done.wait_for(500ms), std::future_status::ready)`).
   - Also verify calling `UnregisterCapacityWatcher(watcher_a)` *does* block until `release_watcher_a` is signaled, then returns cleanly.
2. `TEST(VirtioAsyncDispatcherTest, BackpressureDekkerRecheckAndStaleResetWatcherDrop)`:
   - **Subtest A (Dekker high-contention stress):** Using a 2-worker, 1-slot `AsyncIoPool` and `DispatcherTestBackend`, repeatedly push batches of chains from a producer thread while workers rapidly complete and free the single slot across 200 iterations, asserting every single posted chain reaches `used.idx` within a 5 s timeout (zero lost wakeups).
   - **Subtest B (Stale watcher vs `BeginReset()`):** Register a `VirtioAsyncDispatcher` on a 1-worker, 1-slot pool, arm backpressure on queue 0, pause a competing transport lock holder while a worker frees a slot (so the capacity watcher captures `gen0`, sees `pending_redrain_[0] == true`, and blocks on `VirtioTransport::mu_`), then invoke `OnReset()` (incrementing `reset_gen_` to `gen1`) before releasing `VirtioTransport::mu_`. Assert the stale watcher performs 0 re-drains (`prepare_calls == 0`).

- [ ] **Step 2: Run the new tests to verify failure**

Run:
```bash
cmake --build --preset default --target prism_unit_tests -j 8 && \
./build/tests/prism_unit_tests --gtest_filter="AsyncIoPoolTest.UnregisterCapacityWatcherDoesNotBlockOnSiblingWatcher:VirtioAsyncDispatcherTest.BackpressureDekkerRecheckAndStaleResetWatcherDrop"
```
Expected: `AsyncIoPoolTest.UnregisterCapacityWatcherDoesNotBlockOnSiblingWatcher` FAILS (times out because global `active_watcher_calls_ > 0` blocks `watcher_b` unregistration).

- [ ] **Step 3: Implement per-watcher tracking in `src/hw/virtio/async_io_pool.{hpp,cpp}`**

In `src/hw/virtio/async_io_pool.hpp`:
- Replace `std::unordered_map<uint64_t, std::function<void()>> capacity_watchers_;` and `size_t active_watcher_calls_ = 0U;` with:
  ```cpp
  struct CapacityWatcherEntry {
    std::function<void()> callback;
    size_t in_flight = 0U;
    bool removed = false;
  };
  std::unordered_map<uint64_t, CapacityWatcherEntry> capacity_watchers_;
  ```

In `src/hw/virtio/async_io_pool.cpp`:
- `RegisterCapacityWatcher`: emplace `CapacityWatcherEntry{.callback = std::move(on_capacity)}`.
- `UnregisterCapacityWatcher(uint64_t watcher_id)`:
  - Under `mu_`, look up `watcher_id`. If absent, return.
  - Set `it->second.removed = true;` and `it->second.callback = {};`.
  - If `it->second.in_flight == 0U`, erase `it` and return immediately.
  - Otherwise wait on `watcher_cv_` until `capacity_watchers_.find(watcher_id) == capacity_watchers_.end()`.
- `NotifyCapacityWatchers()`:
  - Snapshot active `(uint64_t id, std::function<void()> cb)` pairs where `!entry.removed`, incrementing `entry.in_flight` for each snapshotted entry while holding `mu_`.
  - Invoke each callback outside `mu_`.
  - Under `mu_`, decrement `entry.in_flight` for each snapshotted `id`; if `entry.in_flight == 0U && entry.removed`, erase `it` and mark `notify_removed = true`; call `watcher_cv_.notify_all()` if `notify_removed`.

- [ ] **Step 4: Implement Dekker store-before-recheck and `reset_gen_` watcher guard in `src/hw/virtio/virtio_async_dispatcher.{hpp,cpp}`**

In `src/hw/virtio/virtio_async_dispatcher.hpp` (`DrainQueue`, lines 121-124):
- On initial `!pool_->TryReserve()`:
  ```cpp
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
  ```

In `src/hw/virtio/virtio_async_dispatcher.cpp` (`Attach` capacity watcher, lines 46-68):
- Capture `const uint64_t gen = reset_gen_.load(std::memory_order_acquire);` BEFORE scanning `pending_redrain_[0..num_queues_ - 1]`.
- Inside `transport_->WithLockedAccess(...)`, return early if `!redrain_queue_fn_ || reset_gen_.load(std::memory_order_acquire) != gen`.

- [ ] **Step 5: Build, run tests, check DAG & formatting**

Run:
```bash
cmake --build --preset default --target prism_unit_tests -j 8 && \
./build/tests/prism_unit_tests --gtest_filter="AsyncIoPoolTest.*:VirtioAsyncDispatcherTest.*" && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror src/hw/virtio/async_io_pool.hpp src/hw/virtio/async_io_pool.cpp src/hw/virtio/virtio_async_dispatcher.hpp src/hw/virtio/virtio_async_dispatcher.cpp tests/unit/test_devices.cpp
```
Expected: All tests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 6: Commit Task 1**

```bash
git add src/hw/virtio/async_io_pool.hpp src/hw/virtio/async_io_pool.cpp \
        src/hw/virtio/virtio_async_dispatcher.hpp src/hw/virtio/virtio_async_dispatcher.cpp \
        tests/unit/test_devices.cpp
git commit -m "fix(hw): eliminate AsyncIoPool watcher blocking and VirtioAsyncDispatcher wakeup race"
```

---

### Task 2: Unify `X86Mmu::CheckWatchpoint` onto `MatchWatchpoint()` with RMW Read+Write Support

**Files:**
- Modify: `src/core/arch/x86_64/x86_mmu.hpp:244-255`
- Modify: `src/core/arch/x86_64/x86_mmu.cpp:393-460, 750-756, 813-819, 870-876, 979-985, 1155-1161, 1347-1353, 1551-1557`
- Test: `tests/unit/test_x86_mmu.cpp:881-947`

**Interfaces:**
- Consumes: `prism::MatchWatchpoint(std::span<const Watchpoint>, Addr vaddr, uint64_t access_len, bool is_read, bool is_write, WatchpointHit& out)` in `src/core/cpu/watchpoint.hpp`.
- Produces:
  - `bool X86Mmu::CheckWatchpoint(Addr vaddr, uint64_t len, bool is_read, bool is_write, WatchpointHit* wp_out) noexcept`
  - `bool X86Mmu::CheckWatchpointValidated(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, size_t len, bool is_read, bool is_write, bool is_ss_seg, WatchpointHit* wp_out) noexcept`
  - Loads pass `(is_read=true, is_write=false)`, stores pass `(is_read=false, is_write=true)`, and `AtomicRmw`/`AtomicCmpxchg`/`AtomicCmpxchg16b` pass `(is_read=true, is_write=true)`.

- [ ] **Step 1: Update & add failing watchpoint tests in `tests/unit/test_x86_mmu.cpp`**

1. In `TEST(X86MmuTest, WatchpointBoundsDoNotWrapAtUint64Max)` (line 931): update the previously buggy assertion `EXPECT_EQ(hit.addr, kMax - 7ULL)` to `EXPECT_EQ(hit.addr, kMax)` (canonical `std::max(vaddr, wp.addr)` matching RV64 and AArch64).
2. Add `TEST(X86MmuTest, WatchpointReportsFirstOverlappedAddressAndMatchesRmwReads)`:
   - Map a writable page at `va = 0x2000ULL`.
   - Install `Watchpoint{va + 0x10, 8U, WatchpointType::READ}` and `Watchpoint{va + 0x24, 4U, WatchpointType::WRITE}`.
   - Case A (`vaddr > wp.addr`): 1-byte load at `va + 0x14` hits with `hit.addr == va + 0x14` (`max(va + 0x14, va + 0x10)`).
   - Case B (`vaddr < wp.addr`): 8-byte store at `va + 0x20` hits with `hit.addr == va + 0x24` (`max(va + 0x20, va + 0x24)`).
   - Case C (RMW `Z3` read watchpoint): `AtomicRmw` (`ADD`), `AtomicCmpxchg`, and `AtomicCmpxchg16b` targeting `va + 0x10` all trigger the `WatchpointType::READ` watchpoint (`cpu.debug_exit_pending == true`, `hit.type == WatchpointType::READ`, `hit.addr == va + 0x10`) without mutating guest memory.

- [ ] **Step 2: Run the test to verify failure**

Run:
```bash
cmake --build --preset default --target prism_unit_tests -j 8 && \
./build/tests/prism_unit_tests --gtest_filter="X86MmuTest.Watchpoint*"
```
Expected: Both tests FAIL (`hit.addr` is `wp.addr` instead of `max(vaddr, wp.addr)`, and RMW ignores `WatchpointType::READ`).

- [ ] **Step 3: Delegate `X86Mmu::CheckWatchpoint` to `MatchWatchpoint()` and thread `is_read` through `CheckWatchpointValidated`**

In `src/core/arch/x86_64/x86_mmu.hpp` & `src/core/arch/x86_64/x86_mmu.cpp`:
- Update `CheckWatchpoint(Addr vaddr, uint64_t len, bool is_read, bool is_write, WatchpointHit* wp_out) noexcept`:
  ```cpp
  if (len == 0U || watchpoints_ == nullptr || watchpoints_->empty() || suppress_watchpoints_once_) {
    return false;
  }
  WatchpointHit hit{};
  if (!MatchWatchpoint(std::span<const Watchpoint>(*watchpoints_), vaddr, len, is_read, is_write,
                       hit)) {
    return false;
  }
  if (wp_out != nullptr) {
    *wp_out = hit;
  }
  return true;
  ```
- Update `CheckWatchpointValidated` to accept `(cpu, sysregs, vaddr, len, is_read, is_write, is_ss_seg, wp_out)`:
  - Pass `is_read, is_write` to `CheckWatchpoint`.
  - Keep `sysregs.DebugUnit().MatchData(vaddr, len, is_write)` (per Intel SDM Vol. 3B DR7, RMW writes satisfy both `RW=01` write-only and `RW=11` read/write).
  - Keep page-fault pre-validation using `is_write ? X86AccessType::WRITE : X86AccessType::READ` (an RMW needs write permission, which implies read permission in x86 paging).
- Update all 7 call sites in `src/core/arch/x86_64/x86_mmu.cpp`:
  - `Load` / `LoadBytes`: `is_read = true, is_write = false`
  - `Store` / `StoreBytes`: `is_read = false, is_write = true`
  - `AtomicRmw` / `AtomicCmpxchg` / `AtomicCmpxchg16b`: `is_read = true, is_write = true`

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run:
```bash
cmake --build --preset default --target prism_unit_tests -j 8 && \
./build/tests/prism_unit_tests --gtest_filter="X86MmuTest.*:GdbX86MachineTest.*" && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror src/core/arch/x86_64/x86_mmu.hpp src/core/arch/x86_64/x86_mmu.cpp tests/unit/test_x86_mmu.cpp
```
Expected: All tests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/core/arch/x86_64/x86_mmu.hpp src/core/arch/x86_64/x86_mmu.cpp tests/unit/test_x86_mmu.cpp
git commit -m "fix(x86): unify X86Mmu watchpoint matching with MatchWatchpoint and RMW reads"
```

---

### Task 3: Gate `ArmVirtBoard::HasPendingWfiIrq` on `kA64WfiWakeIrq` (`wake_mask`)

**Files:**
- Modify: `src/core/arch/aarch64/a64_defs.hpp`
- Modify: `src/machine/arch/aarch64/aarch64_cpu.cpp:324-328`
- Modify: `src/machine/boards/arm_virt/arm_virt_board.cpp:346-356`
- Test: `tests/unit/test_arm_virt_machine.cpp`

**Interfaces:**
- Consumes: `SmpCoordinator::HandleWfiIdle()` contract (`cpu_wfi_wake_mask_[i] == 0ULL` for powered-off/non-sleeping CPUs, `SnapshotWfiWakeMask()` bitmask for active WFI CPUs).
- Produces:
  - `inline constexpr uint64_t kA64WfiWakeIrq = uint64_t{1} << 0;` in `src/core/arch/aarch64/a64_defs.hpp` (in `namespace prism`).
  - `Aarch64Cpu::SnapshotWfiWakeMask(...)` returns `kA64WfiWakeIrq`.
  - `ArmVirtBoard::HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask, uint64_t cpu_timer_deadline)` gates `gic_.HasPendingWake(cpu_id)` on `(wake_mask & kA64WfiWakeIrq) != 0ULL` (and returns `false` when `wake_mask == 0ULL` and `cpu_timer_deadline == UINT64_MAX`).

- [ ] **Step 1: Write failing regression test in `tests/unit/test_arm_virt_machine.cpp`**

Add `TEST(ArmVirtMachineTest, HasPendingWfiIrqHonorsZeroWakeMaskForPoweredOffCpu)`:
- Construct a 2-CPU `ArmVirtBoard` (`num_cpus = 2`, `ram_mb = 16`).
- Assert a GICv3 PPI pending wakeup on CPU 1 via `board->GicDev()` (enable Group 1 + `SetPpi(1U, vmap::kIntidVtimer, true)` so `board->GicDev().HasPendingWake(1U)` is `true`).
- Verify `EXPECT_TRUE(board->HasPendingWfiIrq(1U, prism::kA64WfiWakeIrq, std::numeric_limits<uint64_t>::max()))`.
- Verify `EXPECT_FALSE(board->HasPendingWfiIrq(1U, 0ULL, std::numeric_limits<uint64_t>::max()))` (powered-off CPU must NOT report a pending WFI wake even with a stale pending GIC bit).
- Also verify expired `cpu_timer_deadline` (`0ULL`) with `kA64WfiWakeIrq` returns `true` while `wake_mask == 0ULL` returns `false`.

- [ ] **Step 2: Run the new test to verify failure**

Run:
```bash
cmake --build --preset default --target prism_unit_tests -j 8 && \
./build/tests/prism_unit_tests --gtest_filter="ArmVirtMachineTest.HasPendingWfiIrqHonorsZeroWakeMaskForPoweredOffCpu"
```
Expected: FAIL (compile error on missing `kA64WfiWakeIrq` or runtime failure because `wake_mask == 0ULL` returns `true`).

- [ ] **Step 3: Define `kA64WfiWakeIrq` and gate `ArmVirtBoard::HasPendingWfiIrq`**

In `src/core/arch/aarch64/a64_defs.hpp`:
- Add `inline constexpr uint64_t kA64WfiWakeIrq = uint64_t{1} << 0;` (matching `kX86WfiWakeMaskable` in `core/arch/x86_64/x86_apic_interface.hpp`).

In `src/machine/arch/aarch64/aarch64_cpu.cpp`:
- Return `kA64WfiWakeIrq` in `Aarch64Cpu::SnapshotWfiWakeMask(...)` instead of raw `1ULL`.

In `src/machine/boards/arm_virt/arm_virt_board.cpp`:
- Update `ArmVirtBoard::HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask, uint64_t cpu_timer_deadline)`:
  ```cpp
  if (wake_mask == 0ULL) {
    return false;
  }
  if ((wake_mask & kA64WfiWakeIrq) != 0ULL && gic_.HasPendingWake(cpu_id)) {
    return true;
  }
  if (cpu_timer_deadline != std::numeric_limits<uint64_t>::max() &&
      counter_.Now() >= cpu_timer_deadline) {
    return true;
  }
  return false;
  ```

- [ ] **Step 4: Build, run full verification gate (CTest + DAG + scripts + clang-format)**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
python3 -m unittest discover -s tests/scripts && \
clang-format --dry-run --Werror src/core/arch/aarch64/a64_defs.hpp src/machine/arch/aarch64/aarch64_cpu.cpp src/machine/boards/arm_virt/arm_virt_board.cpp tests/unit/test_arm_virt_machine.cpp
```
Expected: All 620+ CTests PASS (only Linux KVM tests skipped on macOS), 0 DAG violations, all script tests PASS, 0 formatting diffs.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/core/arch/aarch64/a64_defs.hpp src/machine/arch/aarch64/aarch64_cpu.cpp \
        src/machine/boards/arm_virt/arm_virt_board.cpp tests/unit/test_arm_virt_machine.cpp
git commit -m "fix(aarch64): gate ArmVirtBoard WFI wakeup polling on wake_mask"
```
