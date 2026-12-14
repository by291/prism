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
#include <memory>
#include <mutex>

#include "host/virt/hypervisor.hpp"
#include "machine/execution_engine.hpp"

namespace prism {

class AddressSpace;

// Abort-safe N-thread startup barrier ensuring all hardware vCPUs are created
// and have their `MPIDR_EL1` affinity configured before any vCPU enters guest
// execution or initial GDB pause (required by Apple Silicon `hv_gic`).
class AccelStartupBarrier final {
 public:
  explicit AccelStartupBarrier(uint32_t expected_threads = 1U) noexcept
      : expected_(expected_threads) {}

  // Resets the barrier for a new boot pass (called while all workers are joined).
  void Reset(uint32_t expected_threads) noexcept;

  // Blocks until all `expected_` threads arrive or `Abort()` is signaled.
  // Returns `true` iff all threads arrived without error.
  bool ArriveAndWait() noexcept;

  // Aborts the barrier so sibling threads wake immediately on vCPU creation error.
  void Abort() noexcept;

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  uint32_t expected_ = 1U;
  uint32_t arrived_ = 0U;
  bool aborted_ = false;
};

// Creates a hardware-accelerated per-CPU `ExecutionEngine` bound to `vm`.
std::unique_ptr<ExecutionEngine> CreateAccelExecutionEngine(
    HypervisorVm& vm, AddressSpace& bus, std::shared_ptr<AccelStartupBarrier> startup_barrier,
    ExecutionOptions opts, ExecutionCallbacks callbacks, bool gdb_enabled);

}  // namespace prism
