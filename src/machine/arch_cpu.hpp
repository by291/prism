#pragma once

// =============================================================================
// machine/arch_cpu.hpp — Arch-Neutral Cold-Path Guest CPU Plugin Interface
// =============================================================================
//
// Defines `ArchCpu`, the per-architecture cold-path plugin owned by each
// `CpuContext`. Hot JIT execution (SoftTLB fast path, TB chaining, `JumpCache`,
// register reads/writes inside compiled code) operates directly on the shared
// POD `CpuState` with zero virtual dispatch; `ArchCpu` encapsulates all
// guest-ISA-specific cold-path logic:
//   - Instruction-fetch translation & TB specialization (`PrepareTbFetch`)
//   - Frontend IR translation (`TranslateBlock`, `MaxTbInsns`)
//   - Synchronous trap, debug trigger, and IRQ delivery
//   - WFI idle state, lock-free wake mask snapshotting, and CPU-local timers
//   - Cold boot / warm reboot ABI reset and TLB/watchpoint management
//   - GDB Target XML, register serialization, and virtual memory inspection
//
// HEADER HYGIENE: strictly arch-neutral — never includes `core/arch/*` or
// `jit/frontend/*`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/cpu/cpu_state.hpp"
#include "core/cpu/jit_helpers.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/types.hpp"
#include "jit/backend/tb_types.hpp"
#include "jit/ir/ir_block.hpp"
#include "jit/ir/ir_interpreter.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class AddressSpace;
struct CpuBootParams;
struct CpuContext;
class CsrBank;

// Arch-neutral runtime callbacks wired from `Machine` and `SmpCoordinator` into
// a concrete `ArchCpu` implementation.
struct CpuRuntimeHooks {
  AddressSpace* bus = nullptr;
  std::mutex* mmio_amo_mutex = nullptr;
  const std::atomic<bool>* stop_requested = nullptr;
  std::function<void()> on_flush_vaddr_cache;
  std::function<void()> on_flush_non_global_vaddr;
  std::function<void()> on_flush_low_half_vaddr;
  std::function<void(bool user_only, bool fp_only)> on_flush_spec_vaddr;
  std::function<void(uint64_t vaddr, uint8_t inv_page_shift, bool asid_scoped)> on_flush_vaddr_page;
  std::function<void(uint8_t priv_bank)> on_priv_change;
  std::function<void(uint64_t paddr)> on_code_page_write;
  std::function<void()> on_drain_smc;
  // Cross-CPU inner-shareable broadcast hooks (used by AArch64 SMP `TLBI *IS`
  // and `IC IALLUIS` via `SmpCoordinator::RunAtSafepoint()`).
  std::function<void(uint8_t scope, uint64_t vaddr, bool asid_scoped)> on_broadcast_tlb_flush;
  std::function<void()> on_broadcast_icache_flush;
};

// Result of arch-specific instruction-fetch translation and TB specialization
// produced on a JIT virtual-address cache miss.
struct TbFetchResult {
  enum class Outcome : uint8_t {
    READY = 0,                   // Physical address(es) and specialization flags ready.
    TRAP_DELIVERED = 1,          // Alignment or fetch fault already delivered to `CpuContext`.
    NON_CACHEABLE_FALLBACK = 2,  // Sub-page PMP or non-DRAM fetch; single-step via IR.
  };

  Outcome outcome = Outcome::TRAP_DELIVERED;
  Addr phys_pc = 0;
  Addr phys_page1 = kInvalidPhysPage;
  uint32_t spec_flags = 0;
  bool is_straddle = false;
  bool is_global = false;
  bool is_superpage = false;
  uint8_t superpage_shift = 0U;  // Exact block shift (`21`, `30`, etc.), or `0` if 4 KiB/unknown.
  bool allow_pcrel = false;
};

// Abstract per-CPU guest architecture plugin implemented per guest ISA
// (`RiscvCpu` for RV64; future `Aarch64Cpu` for ARM64).
class ArchCpu {
 public:
  virtual ~ArchCpu() = default;

  ArchCpu(const ArchCpu&) = delete;
  ArchCpu& operator=(const ArchCpu&) = delete;

  // Architecture identity, dense privilege bank (`0..2`), trace label, and TB size.
  virtual GuestArch Arch() const noexcept = 0;
  virtual uint8_t ActivePrivBank(const CpuState& cpu) const noexcept = 0;
  virtual std::string_view PrivModeLabel(const CpuState& cpu) const noexcept = 0;
  virtual uint32_t MaxTbInsns() const noexcept = 0;

  // Execution & JIT slow-path contracts.
  virtual JitSlowPathHelpers SlowPathHelpers() const noexcept = 0;
  virtual const IrRuntimeHooks& IrHooks() const noexcept = 0;
  virtual void BindRuntimeHooks(CpuContext& ctx, const CpuRuntimeHooks& hooks) = 0;

  // Architectural debug trigger checks, fetch translation, IR block translation,
  // and trap/IRQ delivery.
  //
  // `HasExecTriggerOnPage(cpu, pc)` signals that `pc` must execute one
  // instruction at a time via `RunIrInterpBlock(..., max_insns_override = 1U)`
  // and suppresses direct TB chaining / `JumpCache` installation into `pc`
  // (covering RV64 `Sdtrig`, x86_64 `DR0..DR3` exec / `RFLAGS.TF` / `RFLAGS.RF`
  // / `MOV SS` shadow, and AArch64 `DBGBVR` / `MDSCR_EL1.SS`).
  virtual bool HasExecTriggerOnPage(const CpuState& cpu, Addr pc) const noexcept = 0;
  virtual bool CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap,
                                          spdlog::logger* logger) = 0;

  // Optional hook called right before `RunIrBlock` executes inside a
  // single-instruction `RunIrInterpBlock(..., max_insns_override = 1U)` step,
  // allowing the architecture to mark single-step debug context (e.g., x86_64
  // `in_guest_debug_step_` so data watchpoints latch post-access instead of
  // requesting deferred replay). Default is a no-op.
  virtual void SetGuestDebugSingleStep(bool /*active*/) noexcept {}

  // Invoked in `RunIrInterpBlock` immediately after `RunIrBlock` finishes
  // (when `!cpu.debug_exit_pending`) to deliver post-instruction guest debug
  // exceptions or state transitions (e.g., x86_64 `RFLAGS.TF` / `DR0..DR3`
  // data `#DB` / `RFLAGS.RF` clear / `MOV SS` shadow, or AArch64 Software
  // Step `Active-not-pending` -> `Active-pending` transition).
  // `retired_without_trap` is `!cpu.trap_pending` (never inferred from
  // `instret` alone because `SVC`/`INT` increment `instret` on trap).
  // Returns `true` if a guest debug exception was delivered (in which case
  // the caller must break out of the current slice loop cleanly).
  virtual bool CheckAndDeliverPostInsnDebug(CpuContext& /*ctx*/, bool /*retired_without_trap*/,
                                            bool /*trace_trap*/, spdlog::logger* /*logger*/) {
    return false;
  }

  // Returns `true` when `cpu.trap_pending` holds a deferred post-access guest
  // debug trap raised mid-TB before mutating memory (e.g., x86_64 `DR0..DR3`
  // data watchpoint inside a multi-instruction JIT or IR-interp TB), asking
  // `ExecutionEngine` to clear `trap_pending` and replay that 1 instruction
  // via `RunIrInterpBlock(..., max_insns_override = 1U)` with single-step
  // context active so memory commits before the post-access trap fires.
  virtual bool NeedsPostAccessDebugReplay(const CpuState& /*cpu*/) const noexcept { return false; }

  virtual TbFetchResult PrepareTbFetch(CpuContext& ctx, Addr pc, bool has_breakpoints,
                                       uint8_t isa_profile, bool mark_before_lookup,
                                       const std::function<void(CpuContext&, Addr)>& mark_code_page,
                                       bool trace_trap, spdlog::logger* logger) = 0;
  virtual IrBlock TranslateBlock(CpuContext& ctx, Addr pc,
                                 const std::unordered_set<Addr>* breakpoints,
                                 uint32_t max_insns_override, uint32_t spec_flags) = 0;
  virtual void DeliverPendingTrap(CpuContext& ctx, const TrapCause& trap, bool trace_trap,
                                  spdlog::logger* logger) = 0;
  virtual bool DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) = 0;

  // WFI idle & timer deadline queries for `SmpCoordinator`.
  virtual bool IsWfiRequested() const noexcept = 0;
  virtual void ClearWfiRequested() noexcept = 0;
  virtual bool HasWfiWakeEvent() const noexcept = 0;

  // Captures an opaque architecture-defined bitmask of interrupt lines currently
  // enabled to wake this CPU from WFI, plus an optional CPU-local timer deadline
  // (`UINT64_MAX` if none, e.g., RV64 `Sstc` `stimecmp` or ARM64 `CNTV_CVAL_EL0`).
  //
  // CONCURRENCY CONTRACT: Invoked strictly BEFORE entering `WfiSafepointGuard`
  // so `PlatformBoard::HasPendingWfiIrq()` inside `wake_cv_.wait_for()` only
  // reads lock-free board atomics and never races with concurrent GDB safepoints
  // inspecting or mutating `ArchCpu`.
  virtual uint64_t SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept = 0;

  // Computes the earliest enabled timer deadline (`next_deadline_out`) from the
  // optional board timer comparator (`board_timer_cmp`) and any CPU-local timer.
  // Returns `true` iff a timer deadline is already `<= timer_now` (immediate wake).
  virtual bool ComputeNextTimerDeadline(uint64_t timer_now, uint64_t board_timer_cmp,
                                        bool board_timer_cmp_valid,
                                        uint64_t& next_deadline_out) const noexcept = 0;

  // Cold boot, warm reboot, secondary CPU power state (PSCI), and TLB/watchpoint lifecycle.
  virtual void ResetToBoot(CpuContext& ctx, const CpuBootParams& boot, bool is_warm_reboot) = 0;
  virtual bool IsPoweredOff() const noexcept { return false; }
  // Mirrors live power-off state from an in-kernel PSCI hypervisor (e.g., KVM
  // `KVM_GET_MP_STATE == KVM_MP_STATE_STOPPED`) so GDB displays `(OFF)` and
  // refuses to step offline secondary CPUs.
  virtual void SetPoweredOff(bool /*powered_off*/) noexcept {}
  virtual bool HasPendingPowerOn() const noexcept { return false; }
  virtual bool ConsumePendingPowerOn(CpuContext& /*ctx*/) { return false; }
  virtual void FlushAllTlb(CpuContext& ctx) = 0;
  // Scoped local TLB + virtual-address cache invalidation invoked safely at a
  // global safepoint during cross-CPU `TLBI *IS` broadcasts (`scope`: 0=all
  // paged, 1=non-global/ASID, 2=single VA).
  virtual void FlushTlbLocal(CpuContext& ctx, uint8_t /*scope*/, Addr /*vaddr*/,
                             bool /*asid_scoped*/) {
    FlushAllTlb(ctx);
  }
  virtual void SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) = 0;
  virtual void SetSuppressWatchpointsOnce(bool suppress) noexcept = 0;
  virtual bool IsSuppressWatchpointsOnce() const noexcept { return false; }
  // Returns `true` when GNU GDB treats hardware watchpoints on this ISA as
  // post-access / continuable (e.g., x86_64 `DR0..DR3`, where the watched store
  // has already committed to memory and `$rip` points to the following
  // instruction), or `false` for pre-access / non-steppable architectures
  // (RISC-V, AArch64).
  virtual bool GdbWatchpointPostAccess() const noexcept { return false; }
  virtual WatchpointHit LastWatchpointHit() const noexcept = 0;

  // Dispatches a guest hypercall (`HVC` / `SMC`) trapped by a hardware
  // virtualization backend (e.g., ARM64 PSCI 1.1). Returns `true` if handled.
  virtual bool HandleHypercall(CpuState& /*cpu*/, uint32_t /*imm16*/, bool /*is_smc*/) {
    return false;
  }

  // GDB Target XML, core register sizing, register/memory inspection, and
  // thread summary hooks. `ConfigureGdbSchema()` aligns heterogeneous CPUs
  // (e.g., FU540 E51 vs. U54) with the shared primary target schema.
  virtual void ConfigureGdbSchema(const ArchCpu& /*primary_cpu*/) {}
  virtual std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap() const = 0;
  virtual uint32_t GdbCoreRegCount() const noexcept = 0;
  virtual size_t GdbCoreRegByteSize(uint32_t regnum) const noexcept = 0;
  virtual uint32_t GdbPcRegNum() const noexcept { return 32U; }
  virtual bool ReadGdbReg(const CpuContext& ctx, uint32_t regnum,
                          std::vector<uint8_t>& out) const = 0;
  virtual bool WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) = 0;
  virtual bool DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                               std::vector<uint8_t>& out) const = 0;
  virtual bool DebugWriteMemory(const CpuContext& ctx, Addr vaddr,
                                std::span<const uint8_t> data) = 0;
  virtual std::string FormatThreadExtraInfo(const CpuContext& ctx) const = 0;

 protected:
  ArchCpu() = default;
};

// Bridge helper for RISC-V unit tests inspecting `Machine::Csrs(cpu_id)` while
// keeping `machine.cpp` strictly free of `core/arch/riscv/*` headers.
// Implemented in `src/machine/arch/riscv/riscv_cpu.cpp`.
const CsrBank& RiscvCsrsFromArchCpu(const ArchCpu& arch) noexcept;

}  // namespace prism
