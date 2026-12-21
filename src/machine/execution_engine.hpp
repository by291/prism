#pragma once

// =============================================================================
// machine/execution_engine.hpp — Arch-Neutral CPU Execution Engine (`JIT`/`IR`/`HVF`/`KVM`)
// =============================================================================
//
// Extracts all guest instruction execution, TB resolution, host-agnostic JIT
// slice dispatch, `edge_hot` chaining heuristics, and IR-interpreter stepping
// out of `Machine` behind a clean virtual `ExecutionEngine` boundary:
//   - `CreateJitExecutionEngine(...)`: host JIT engine sharing the process-wide
//     `JitTrampoline` while owning per-CPU `CodeCache`, `JitBackend`, `TbCache`,
//     and `edge_hot` (or sharing `SharedTbStore` under SMP).
//   - `CreateIrInterpExecutionEngine(...)`: reference flat-IR interpreter loop.
//
// HEADER HYGIENE: strictly arch-neutral — keeps `JitBackend`, `JitTrampoline`,
// `CodeCache`, `TbCache`, and all host/guest ISA headers out of callers.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_set>

#include "core/cpu/jit_helpers.hpp"
#include "core/status.hpp"
#include "core/types.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class AddressSpace;
struct CpuContext;
class SharedTbStore;

// Configuration options shared by JIT and IR-interpreter execution engines.
struct ExecutionOptions {
  bool dump_ir = false;
  bool dump_asm = false;
  bool trace_tb = false;
  bool trace_trap = false;
  bool enable_inline_stats = false;
  // Board-assigned per-CPU ISA profile ID packed into `TbKey::flags` so
  // heterogeneous CPUs (e.g., FU540 E51 vs. U54) share `SharedTbStore` safely.
  uint8_t isa_profile = 0U;
  size_t code_cache_bytes = 0;  // 0 selects `CodeCache::kDefaultCapacityBytes`.
  std::shared_ptr<spdlog::logger> logger;
};

// Host callbacks bridging `ExecutionEngine` to `SmpCoordinator` without
// coupling the execution engine directly to board or SMP internals.
struct ExecutionCallbacks {
  std::function<bool()> should_stop;
  std::function<bool()> safepoint_requested;
  std::function<void(CpuContext&)> drain_pending_smc;
  std::function<void(CpuContext&, Addr)> mark_code_page;
  std::function<void(CpuContext&)> clear_all_code_pages;
  std::function<void(CpuContext&)> request_shared_flush;
  // Optional system power-control callbacks invoked by hardware backends whose
  // PSCI runs in-kernel (e.g., Linux ARM64 KVM `KVM_EXIT_SYSTEM_EVENT`).
  std::function<void(int)> on_poweroff;
  std::function<void()> on_reset;
};

// Summary returned after executing one slice on a CPU.
struct SliceOutcome {
  bool hit_breakpoint = false;
  bool hit_watchpoint = false;
  uint64_t max_expected_insns = 0;  // Upper bound for retired-insn timer accounting.
};

// Abstract per-CPU execution engine (`JIT` or `IR_INTERP`).
class ExecutionEngine {
 public:
  virtual ~ExecutionEngine() = default;

  // Executes one bounded slice of up to `slice_budget` guest instructions.
  virtual Result<SliceOutcome> RunSlice(CpuContext& ctx, uint64_t slice_budget,
                                        const std::unordered_set<Addr>* breakpoints) = 0;

  // Retires exactly one guest instruction via the shared frontend IR without
  // inserting a throwaway 1-insn TB into the JIT cache (used by GDB step).
  // Returns `true` iff a pre-access host GDB watchpoint aborted execution.
  virtual bool StepOne(CpuContext& ctx, const std::unordered_set<Addr>* breakpoints) = 0;

  // Optional JIT cache invalidation and dense privilege-bank (`0..2`) sync
  // hooks (default architectural no-ops for `ir-interp`, `hvf`, and `kvm`).
  virtual void InvalidatePhysPage(CpuContext& /*ctx*/, Addr /*page_base*/) {}
  virtual void FlushAll(CpuContext& /*ctx*/) {}
  virtual void FlushVaddr(CpuContext& /*ctx*/) {}
  virtual void FlushNonGlobalVaddr(CpuContext& /*ctx*/) {}
  virtual void FlushLowHalfNonGlobalVaddr(CpuContext& /*ctx*/) {}
  virtual void FlushSpecVaddr(CpuContext& /*ctx*/, bool /*user_only*/, bool /*fp_only*/ = false) {}
  virtual void FlushVaddrPage(CpuContext& /*ctx*/, Addr /*vaddr*/, uint8_t /*inv_page_shift*/,
                              bool /*asid_scoped*/) {}
  virtual void SyncPriv(CpuContext& /*ctx*/, uint8_t /*priv_bank*/) {}

  // Optional lifecycle & register-sync hooks for hardware-accelerated backends
  // (`HVF` / `KVM`) whose vCPU handles are thread-affine.
  virtual Status OnThreadStart(CpuContext& /*ctx*/) { return Status::Ok(); }
  virtual void OnThreadStop(CpuContext& /*ctx*/) {}
  virtual void SyncStateToContext(CpuContext& /*ctx*/) {}
  virtual void SyncStateFromContext(CpuContext& /*ctx*/) {}
  // Marks `CpuContext` registers dirty (e.g., after a GDB `WriteReg`) so the
  // next `RunSlice()` / `StepOne()` flushes userspace edits into the hardware vCPU.
  virtual void MarkContextDirty() noexcept {}
  virtual void OnCpuPoweredOn(CpuContext& /*ctx*/) {}
  virtual bool IsHardwareAccelerated() const noexcept { return false; }
};

// Creates a machine-wide thread-safe `SharedTbStore` (used when `--smp > 1`).
// `capacity_bytes == 0` selects `SharedTbStore::kDefaultCapacityBytes` (`64 MiB`).
Result<std::unique_ptr<SharedTbStore>> CreateSharedTbStore(size_t capacity_bytes, AddressSpace& bus,
                                                           const JitSlowPathHelpers& helpers,
                                                           bool enable_inline_stats = false);

// Creates a per-CPU host JIT execution engine and binds `ctx.cpu.jump_cache_ptr`.
// When `shared_store != nullptr` (`--smp > 1`), shares `CodeCache` and physical
// TBs across all CPUs while keeping each CPU's 3-bank `LocalVaddrCache` lock-free.
Result<std::unique_ptr<ExecutionEngine>> CreateJitExecutionEngine(
    CpuContext& ctx, AddressSpace& bus, ExecutionOptions opts, ExecutionCallbacks callbacks,
    SharedTbStore* shared_store = nullptr);

// Creates a per-CPU reference flat-IR interpreter execution engine.
std::unique_ptr<ExecutionEngine> CreateIrInterpExecutionEngine(ExecutionOptions opts);

}  // namespace prism
