#pragma once

// =============================================================================
// machine/accel/accel_execution_engine.hpp — Hardware-Accelerated ExecutionEngine
// =============================================================================
//
// Implements `ExecutionEngine` on top of the platform-neutral `HypervisorVm` /
// `HypervisorVcpu` contracts (`src/host/virt/hypervisor.hpp`), bridging native
// guest execution to `AddressSpace` MMIO, `ArchCpu` hypercalls (PSCI 1.1),
// `SmpCoordinator` safepoints, and all-stop multi-CPU GDB debugging.
//
// HEADER HYGIENE: strictly arch-neutral — keeps `core/arch/aarch64/*` and
// `machine/arch/aarch64/*` private to `accel_execution_engine.cpp`.
// =============================================================================

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

#include "core/status.hpp"
#include "host/virt/hypervisor.hpp"
#include "machine/execution_engine.hpp"

namespace prism {

class AddressSpace;

// Abort-safe N-thread startup barrier ensuring all hardware vCPUs are created
// and initialized before finalizing the in-kernel interrupt controller (KVM
// `VGIC_V3`/`VGIC_ITS` `CTRL_INIT`) and entering guest execution or initial
// GDB pause.
class AccelStartupBarrier final {
 public:
  explicit AccelStartupBarrier(uint32_t expected_threads = 1U) noexcept
      : expected_(expected_threads) {}

  // Resets the barrier for a new boot pass (called while all workers are joined).
  void Reset(uint32_t expected_threads) noexcept;

  // Blocks until all `expected_` threads arrive or `Abort()` is signaled.
  // The final arriving thread executes optional `on_all_arrived` once before
  // releasing all waiting threads and propagating its `Status` to every caller.
  Status ArriveAndWait(const std::function<Status()>& on_all_arrived = {});

  // Aborts the barrier so sibling threads wake immediately on vCPU creation error.
  void Abort() noexcept;

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  uint32_t expected_ = 1U;
  uint32_t arrived_ = 0U;
  bool completed_ = false;
  bool aborted_ = false;
  Status finalize_status_ = Status::Ok();
};

// Creates a hardware-accelerated per-CPU `ExecutionEngine` bound to `vm`.
std::unique_ptr<ExecutionEngine> CreateAccelExecutionEngine(
    HypervisorVm& vm, AddressSpace& bus, std::shared_ptr<AccelStartupBarrier> startup_barrier,
    ExecutionOptions opts, ExecutionCallbacks callbacks, bool gdb_enabled);

}  // namespace prism
