#pragma once

// =============================================================================
// machine/cpu_context.hpp — Per-CPU Isolated Architectural & Execution State
// =============================================================================
//
// Defines `CpuContext`, the arch-neutral per-CPU execution bundle shared by
// `Machine`, `ExecutionEngine`, `SmpCoordinator`, `MachineGdbAdapter`, and
// `GdbSessionController`.
//
// CONCURRENCY & LIFETIME INVARIANTS:
// 1. Each `CpuContext` is heap-allocated individually (`std::unique_ptr`) with
//    `alignas(64) CpuState cpu` at offset 0 to eliminate cross-core false
//    sharing under SMP execution.
// 2. Declaration order (`cpu`, `cpu_id`, `tlb`, `stats`, `arch`, `engine`)
//    guarantees reverse destruction tears down `engine` first, then `arch`
//    (whose MMU references `tlb`), then `tlb` and `cpu`.
// 3. Remote CPUs NEVER mutate `cpu.exec_budget` or `engine` directly; cross-CPU
//    SMC invalidations are pushed onto `pending_smc_pages` under `smc_mu` and
//    drained exclusively on this CPU's own thread.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "core/cpu/cpu_state.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "core/stats.hpp"
#include "core/types.hpp"

namespace prism {

class ArchCpu;
class ExecutionEngine;

// Arch-neutral power-on / boot ABI parameters applied uniformly on cold boot
// and warm reboot (e.g., RV64 `a0=hartid, a1=dtb, a2=fw_dynamic_info`;
// AArch64 `x0=dtb, pc=entry_pc`; x86_64 `boot_params_addr`, `boot_cr3`,
// `boot_gdt_addr`, `boot_flags` in `arch_boot_args`).
struct CpuBootParams {
  Addr entry_pc = 0;
  Addr dtb_addr = 0;
  Addr fw_dynamic_info_addr = 0;
  // When true (ARM64 PSCI direct boot), secondary CPUs (`cpu_id > 0`) start in
  // powered-off state waiting for `PSCI CPU_ON` rather than executing at `entry_pc`.
  bool secondary_start_off = false;
  // Arch-neutral boot handoff words copied from `PlatformBootInfo::arch_boot_args`.
  std::array<uint64_t, 4> arch_boot_args{};
};

// Per-CPU isolated execution context owned by `Machine`.
struct CpuContext {
  alignas(64) CpuState cpu{};
  uint32_t cpu_id = 0;

  SoftTlb tlb;
  ExecStats stats{};

  // Per-architecture cold-path plugin (`RiscvCpu`, future `Aarch64Cpu`).
  // Destroyed strictly before `tlb` (which `arch` may bind by reference).
  std::unique_ptr<ArchCpu> arch;

  // Pluggable execution engine (`JitExecutionEngine` or `IrInterpExecutionEngine`).
  // Destroyed strictly before `arch` and `tlb`.
  std::unique_ptr<ExecutionEngine> engine;

  // Cross-CPU SMC invalidation queue populated by remote writers and drained
  // exclusively on this CPU's own thread at slice boundaries and `fence.i`.
  std::mutex smc_mu;
  std::vector<uint64_t> pending_smc_pages;
  std::atomic<bool> has_pending_smc{false};

  uint64_t last_instret = 0;
  uint64_t tick_remainder = 0;

  // Out-of-line constructor and destructor keep `ArchCpu` and `ExecutionEngine`
  // forward-declared here so callers do not need full definitions.
  explicit CpuContext(uint32_t id);
  ~CpuContext();

  // Resets generic per-CPU bookkeeping (draining `pending_smc_pages` and
  // zeroing `cpu` while preserving inline JIT counters and `jump_cache_ptr` on
  // warm reboot) and delegates architectural boot ABI initialization to `arch`.
  void ResetToBoot(const CpuBootParams& boot, bool is_warm_reboot);

  CpuContext(const CpuContext&) = delete;
  CpuContext& operator=(const CpuContext&) = delete;
};

}  // namespace prism
