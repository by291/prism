// =============================================================================
// machine/arch/aarch64/aarch64_cpu.cpp — AArch64 (ARMv8-A) `ArchCpu` Plugin
// =============================================================================

#include "machine/arch/aarch64/aarch64_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include <fmt/format.h>
#include <spdlog/logger.h>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/mmu/address_space.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism {

namespace {

const IrRuntimeHooks& SharedA64IrHooks() {
  static const IrRuntimeHooks kHooks = []() {
    IrRuntimeHooks h{};
    h.guest_load = [](CpuState& cpu, Addr vaddr, MemWidth width, uint8_t mem_flags, Addr pc,
                      uint16_t insns, uint64_t& out) -> bool {
      out = HelperA64LoadSlow(&cpu, vaddr, PackMemArg(width, insns, mem_flags), pc, 0ULL);
      return !cpu.HasPendingExit();
    };
    h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, uint8_t mem_flags,
                       Addr pc, uint16_t insns) -> bool {
      (void)HelperA64StoreSlow(&cpu, vaddr, val, PackMemArg(width, insns, mem_flags), pc);
      return !cpu.HasPendingExit();
    };
    h.cache_zero_64 = [](CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc) -> bool {
      (void)HelperA64DcZva(&cpu, vaddr, insns, pc, 0ULL);
      return !cpu.HasPendingExit();
    };
    return h;
  }();
  return kHooks;
}

}  // namespace

Aarch64Cpu::Aarch64Cpu(AddressSpace& bus, SoftTlb& tlb, uint32_t cpu_id,
                       std::function<void(uint64_t)> on_code_page_write, bool smp_mode,
                       std::function<uint64_t()> counter_source, A64GicSysRegTarget* gic_target,
                       std::function<bool(CpuState&, uint32_t imm16, bool is_smc)> psci_handler)
    : helpers_(MakeDefaultA64Helpers()),
      bus_(bus),
      sysregs_(cpu_id),
      translator_(helpers_),
      mmu_(bus_, tlb, std::move(on_code_page_write), smp_mode) {
  if (counter_source) {
    sysregs_.SetCounterSource(std::move(counter_source));
  }
  if (gic_target != nullptr) {
    sysregs_.SetGicTarget(gic_target);
  }
  env_.sysregs = &sysregs_;
  env_.mmu = &mmu_;
  env_.tlb = &tlb;
  env_.bus = &bus_;
  env_.psci_handler = std::move(psci_handler);
}

uint8_t Aarch64Cpu::ActivePrivBank(const CpuState& cpu) const noexcept {
  return (a64::CurrentEl(A64Pstate(cpu)) == 0U) ? 0U : 1U;
}

std::string_view Aarch64Cpu::PrivModeLabel(const CpuState& cpu) const noexcept {
  return (a64::CurrentEl(A64Pstate(cpu)) == 0U) ? "EL0" : "EL1";
}

const IrRuntimeHooks& Aarch64Cpu::IrHooks() const noexcept {
  return SharedA64IrHooks();
}

void Aarch64Cpu::BindRuntimeHooks(CpuContext& ctx, const CpuRuntimeHooks& hooks) {
  env_.sysregs = &sysregs_;
  env_.mmu = &mmu_;
  env_.tlb = &ctx.tlb;
  env_.bus = hooks.bus != nullptr ? hooks.bus : &bus_;
  env_.mmio_amo_mutex = hooks.mmio_amo_mutex;
  env_.stats = &ctx.stats;
  env_.stop_requested = hooks.stop_requested;
  env_.on_flush_vaddr_cache = hooks.on_flush_vaddr_cache;
  env_.on_flush_non_global_vaddr = hooks.on_flush_non_global_vaddr;
  env_.on_flush_low_half_vaddr = hooks.on_flush_low_half_vaddr;
  env_.on_flush_spec_vaddr = hooks.on_flush_spec_vaddr;
  env_.on_flush_vaddr_page = hooks.on_flush_vaddr_page;
  env_.on_priv_change = hooks.on_priv_change;
  env_.on_code_page_write = hooks.on_code_page_write;
  env_.on_drain_smc = hooks.on_drain_smc;
  env_.on_broadcast_tlb_flush = hooks.on_broadcast_tlb_flush;
  env_.on_broadcast_icache_flush = hooks.on_broadcast_icache_flush;
  ctx.cpu.machine_ptr = &env_;
}

bool Aarch64Cpu::HasExecTriggerOnPage(const CpuState& cpu, Addr pc) const noexcept {
  return sysregs_.DebugUnit().NeedsSingleStepOnPage(pc, A64Pstate(cpu), sysregs_.TcrEl1());
}

bool Aarch64Cpu::CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap,
                                            spdlog::logger* logger) {
  // Unconditionally reset transient per-step debug state BEFORE any early
  // return so stale flags from an earlier step, trap, or JIT TB exit can never
  // leak into `CheckAndDeliverPostInsnDebug`.
  pre_step_ss_active_not_pending_ = false;
  env_.retired_eret = false;

  const uint64_t pstate = A64Pstate(ctx.cpu);
  const uint8_t el = a64::CurrentEl(pstate);
  const A64DebugUnit& dbg = sysregs_.DebugUnit();
  if (!dbg.DebugExceptionsEnabled(el, pstate)) {
    return false;
  }

  // 1. ARMv8-A Table D2-7 / §D2.12: Software Step (`Active-pending`,
  //    `PSTATE.SS == 0`) takes priority over `DBGBVR/BCR` hardware breakpoints.
  if (dbg.SoftStepEnabled()) {
    if ((pstate & a64::kPstateSs) == 0ULL) {
      // Fetch faults (`PC_ALIGN` / `INSN_ABORT`) still take priority over
      // Software Step exceptions on an unaligned or unmapped PC.
      if (!mmu_.ValidateFetchAccess(ctx.cpu, sysregs_, ctx.cpu.pc)) {
        return false;
      }
      const A64Ec ec = (el == 0U) ? A64Ec::SOFT_STEP_LOWER : A64Ec::SOFT_STEP_SAME;
      DeliverPendingTrap(ctx, MakeA64SyncTrap(ec, kA64DebugIssFsc), trace_trap, logger);
      ctx.cpu.exec_budget = 0;
      return true;
    }
    // `PSTATE.SS == 1` (`Active-not-pending`): mark so
    // `CheckAndDeliverPostInsnDebug` clears `PSTATE.SS = 0` after 1 non-`ERET`
    // instruction retires cleanly.
    pre_step_ss_active_not_pending_ = true;
  }

  // 2. `DBGBVR0..3_EL1` / `DBGBCR0..3_EL1` execution breakpoints.
  if (dbg.MatchExec(ctx.cpu.pc, el, pstate, sysregs_.TcrEl1())) {
    if (!mmu_.ValidateFetchAccess(ctx.cpu, sysregs_, ctx.cpu.pc)) {
      return false;
    }
    const A64Ec ec = (el == 0U) ? A64Ec::BREAKPOINT_LOWER : A64Ec::BREAKPOINT_SAME;
    DeliverPendingTrap(ctx, MakeA64SyncTrap(ec, kA64DebugIssFsc), trace_trap, logger);
    ctx.cpu.exec_budget = 0;
    return true;
  }

  return false;
}

bool Aarch64Cpu::CheckAndDeliverPostInsnDebug(CpuContext& ctx, bool retired_without_trap,
                                              bool /*trace_trap*/, spdlog::logger* /*logger*/) {
  const bool retired_eret = env_.retired_eret;
  const bool was_ss_active_not_pending = pre_step_ss_active_not_pending_;
  env_.retired_eret = false;
  pre_step_ss_active_not_pending_ = false;

  // ARMv8-A §D2.12: Transition `Active-not-pending` (`PSTATE.SS == 1`) ->
  // `Active-pending` (`PSTATE.SS == 0`) after 1 non-`ERET` instruction retires
  // without trapping, provided `MDSCR_EL1.SS` is still enabled. Deliberately
  // NOT suppressed by `suppress_watchpoints_once_` (used by GDB step-over).
  if (retired_without_trap && was_ss_active_not_pending && !retired_eret &&
      sysregs_.DebugUnit().SoftStepEnabled()) {
    A64Pstate(ctx.cpu) &= ~a64::kPstateSs;
  }
  return false;
}

TbFetchResult Aarch64Cpu::PrepareTbFetch(
    CpuContext& ctx, Addr pc, bool has_breakpoints, uint8_t isa_profile, bool mark_before_lookup,
    const std::function<void(CpuContext&, Addr)>& mark_code_page, bool trace_trap,
    spdlog::logger* logger) {
  // Canonicalize tagged fetch PC when TBI applies (`TBIx == 1 && TBIDx == 0`).
  const Addr canon_pc = a64::CanonicalizeA64Pc(pc, sysregs_.TcrEl1());
  if ((canon_pc & 3ULL) != 0ULL) {
    DeliverPendingTrap(ctx, MakeA64SyncTrap(A64Ec::PC_ALIGN, 0U, pc), trace_trap, logger);
    return {};
  }

  const A64FetchTranslation tr = mmu_.TranslateFetch(ctx.cpu, sysregs_, canon_pc);
  if (!tr.ok) {
    DeliverPendingTrap(ctx, tr.trap, trace_trap, logger);
    return {};
  }

  if (!bus_.IsPhysMapped(tr.paddr, 4U)) {
    const bool from_el0 = (a64::CurrentEl(A64Pstate(ctx.cpu)) == 0U);
    DeliverPendingTrap(ctx,
                       MakeA64SyncTrap(from_el0 ? A64Ec::INSN_ABORT_LOWER : A64Ec::INSN_ABORT_SAME,
                                       static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), pc),
                       trace_trap, logger);
    return {};
  }

  if (mark_before_lookup && mark_code_page) {
    mark_code_page(ctx, tr.paddr);
  }

  // Non-DRAM execute-in-place (e.g., ROM/MMIO): single-step via IR interpreter.
  if (bus_.DramHostPtr(tr.paddr, 4U) == nullptr) {
    TbFetchResult fallback{};
    fallback.outcome = TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK;
    fallback.phys_pc = tr.paddr;
    return fallback;
  }

  // Enable VA-page-independent `pcrel` TBs in paged EL0 user mode (mirroring
  // RV64 `RiscvCpu::PrepareTbFetch`) so shared PIE executables & `musl` pages
  // reuse compiled TBs in `PhysTbIndex` across `fork`/`exec` ASLR addresses.
  const bool allow_pcrel = !has_breakpoints && (a64::CurrentEl(A64Pstate(ctx.cpu)) == 0U) &&
                           sysregs_.SctlrEl1MmuEnabled();
  A64TbSpecFlags spec = sysregs_.CaptureTbSpecFlags(ctx.cpu, isa_profile, allow_pcrel);
  TbFetchResult ready{};
  ready.outcome = TbFetchResult::Outcome::READY;
  ready.phys_pc = tr.paddr;
  ready.phys_page1 = kInvalidPhysPage;
  ready.spec_flags = spec.Pack();
  ready.is_straddle = false;
  ready.is_global = tr.is_global;
  ready.is_superpage = tr.is_superpage;
  ready.superpage_shift = tr.superpage_shift;
  ready.allow_pcrel = spec.pcrel;
  return ready;
}

IrBlock Aarch64Cpu::TranslateBlock(CpuContext& ctx, Addr pc,
                                   const std::unordered_set<Addr>* breakpoints,
                                   uint32_t max_insns_override, uint32_t spec_flags) {
  // Always capture live `A64TbSpecFlags` from `(ctx.cpu, sysregs_)`, taking only
  // `pcrel` from `spec_flags` so `RunIrInterpBlock` (which passes `0U`) matches
  // JIT specialization identically!
  const A64TbSpecFlags passed = A64TbSpecFlags::Unpack(spec_flags);
  const A64TbSpecFlags live =
      sysregs_.CaptureTbSpecFlags(ctx.cpu, passed.isa_profile, passed.pcrel);
  return translator_.TranslateBlock(ctx.cpu, sysregs_, mmu_, pc, breakpoints, max_insns_override,
                                    live);
}

void Aarch64Cpu::DeliverPendingTrap(CpuContext& ctx, const TrapCause& trap, bool trace_trap,
                                    spdlog::logger* logger) {
  const uint8_t old_el = a64::CurrentEl(A64Pstate(ctx.cpu));
  const Addr old_pc = ctx.cpu.pc;

  const bool priv_changed = DeliverA64Exception(ctx.cpu, sysregs_, trap);
  ctx.cpu.trap_pending = false;
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
  if (priv_changed && ctx.engine != nullptr) {
    ctx.engine->SyncPriv(ctx, ActivePrivBank(ctx.cpu));
  }

  if (trace_trap && logger != nullptr) {
    logger->info("[cpu{}] A64 trap pc=0x{:x} el={} esr=0x{:x} far=0x{:x} -> pc=0x{:x} el={}",
                 ctx.cpu_id, old_pc, old_el, trap.code, trap.tval, ctx.cpu.pc,
                 a64::CurrentEl(A64Pstate(ctx.cpu)));
  }
}

bool Aarch64Cpu::DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) {
  const bool fiq = pending_fiq_.load(std::memory_order_acquire) &&
                   ((A64Pstate(ctx.cpu) & a64::kPstateF) == 0ULL);
  const bool irq = pending_irq_.load(std::memory_order_acquire) &&
                   ((A64Pstate(ctx.cpu) & a64::kPstateI) == 0ULL);
  if (!fiq && !irq) {
    return false;
  }

  const TrapCause trap = MakeA64IrqTrap(/*is_fiq=*/fiq);
  const Addr old_pc = ctx.cpu.pc;
  const bool priv_changed = DeliverA64Exception(ctx.cpu, sysregs_, trap);
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
  if (priv_changed && ctx.engine != nullptr) {
    ctx.engine->SyncPriv(ctx, ActivePrivBank(ctx.cpu));
  }

  if (trace_irq && logger != nullptr) {
    logger->info("[cpu{}] A64 {} pc=0x{:x} -> pc=0x{:x}", ctx.cpu_id, fiq ? "FIQ" : "IRQ", old_pc,
                 ctx.cpu.pc);
  }
  return true;
}

bool Aarch64Cpu::HasWfiWakeEvent() const noexcept {
  return pending_irq_.load(std::memory_order_acquire) ||
         pending_fiq_.load(std::memory_order_acquire) || sysregs_.TimerPendingVirtual() ||
         sysregs_.TimerPendingPhysical();
}

uint64_t Aarch64Cpu::SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept {
  cpu_timer_deadline_out = sysregs_.NextEnabledTimerDeadline();
  // Any pending IRQ/FIQ wakes WFI (even when PSTATE.I is masked, per ARMv8 WFI!).
  return kA64WfiWakeIrq;
}

bool Aarch64Cpu::ComputeNextTimerDeadline(uint64_t timer_now, uint64_t board_timer_cmp,
                                          bool board_timer_cmp_valid,
                                          uint64_t& next_deadline_out) const noexcept {
  uint64_t earliest = sysregs_.NextEnabledTimerDeadline();
  if (board_timer_cmp_valid && board_timer_cmp < earliest) {
    earliest = board_timer_cmp;
  }
  next_deadline_out = earliest;
  return earliest <= timer_now;
}

bool Aarch64Cpu::RequestPowerOn(Addr entry_pc, uint64_t context_id) noexcept {
  if (!powered_off_.load(std::memory_order_acquire) ||
      pending_power_on_.load(std::memory_order_acquire)) {
    return false;
  }
  pending_start_pc_ = entry_pc;
  pending_context_id_ = context_id;
  pending_power_on_.store(true, std::memory_order_release);
  return true;
}

void Aarch64Cpu::RequestPowerOff() noexcept {
  pending_power_on_.store(false, std::memory_order_release);
  powered_off_.store(true, std::memory_order_release);
  env_.wfi_requested = false;
}

bool Aarch64Cpu::ConsumePendingPowerOn(CpuContext& ctx) {
  if (!pending_power_on_.exchange(false, std::memory_order_acq_rel)) {
    return false;
  }

  CpuBootParams start{};
  start.entry_pc = pending_start_pc_;
  start.dtb_addr = pending_context_id_;
  start.secondary_start_off = false;
  ResetToBoot(ctx, start, /*is_warm_reboot=*/true);
  powered_off_.store(false, std::memory_order_release);
  return true;
}

void Aarch64Cpu::ResetToBoot(CpuContext& ctx, const CpuBootParams& boot, bool /*is_warm_reboot*/) {
  sysregs_.Reset();
  mmu_.Reset();
  mmu_.ClearExclusive(ctx.cpu);
  pending_irq_.store(false, std::memory_order_release);
  pending_fiq_.store(false, std::memory_order_release);
  pending_power_on_.store(false, std::memory_order_release);
  powered_off_.store(boot.secondary_start_off && (ctx.cpu_id > 0U), std::memory_order_release);
  env_.wfi_requested = false;
  env_.retired_eret = false;
  env_.gdb_watch_info = {};
  pre_step_ss_active_not_pending_ = false;

  // ARMv8-A Linux / bare-metal EL1h reset ABI:
  //   - `PC = entry_pc`, `X0 = dtb_addr` (or `context_id`), `X1..X3 = 0`
  //   - `PSTATE = EL1h | DAIF masked` (`0x3C5`), `NZCV = 0`
  ctx.cpu.pc = boot.entry_pc;
  ctx.cpu.next_pc = boot.entry_pc;
  A64Pstate(ctx.cpu) = a64::kPstateEl1 | a64::kPstateSpSel | a64::kPstateDaifMask;
  A64Nzcv(ctx.cpu) = 0ULL;
  SetA64Fpcr(ctx.cpu, 0U);
  SetA64Fpsr(ctx.cpu, 0U);
  std::memset(ctx.cpu.gpr, 0, sizeof(ctx.cpu.gpr));
  ctx.cpu.gpr[0] = boot.dtb_addr;
  ctx.cpu.tlb_ptr = ctx.tlb.Data();
  ctx.cpu.machine_ptr = &env_;

  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
  if (ctx.engine != nullptr) {
    ctx.engine->SyncPriv(ctx, ActivePrivBank(ctx.cpu));
  }
}

void Aarch64Cpu::FlushAllTlb(CpuContext& ctx) {
  mmu_.FlushAllTlb();
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
}

void Aarch64Cpu::FlushTlbLocal(CpuContext& ctx, uint8_t scope, Addr vaddr, bool asid_scoped) {
  if (scope == 1U) {
    mmu_.FlushNonGlobalTlb();
    if (ctx.engine != nullptr) {
      ctx.engine->FlushNonGlobalVaddr(ctx);
    }
  } else if (scope == 2U) {
    const bool wide_or_full = mmu_.FlushVaddrTlb(vaddr, sysregs_);
    if (ctx.engine != nullptr) {
      const uint8_t inv_page_shift = wide_or_full ? uint8_t{16U} : static_cast<uint8_t>(kPageShift);
      ctx.engine->FlushVaddrPage(ctx, vaddr, inv_page_shift, asid_scoped);
    }
  } else {
    mmu_.FlushPagedTlb();
    if (ctx.engine != nullptr) {
      ctx.engine->FlushVaddr(ctx);
    }
  }
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
}

void Aarch64Cpu::SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) {
  gdb_watchpoints_ = watchpoints;
  mmu_.SetWatchpoints(watchpoints);
}

void Aarch64Cpu::SetSuppressWatchpointsOnce(bool suppress) noexcept {
  suppress_watchpoints_once_ = suppress;
  mmu_.SetSuppressWatchpointsOnce(suppress);
}

std::unordered_map<std::string, std::string> Aarch64Cpu::BuildGdbTargetXmlMap() const {
  return BuildA64GdbTargetXmlMap();
}

bool Aarch64Cpu::ReadGdbReg(const CpuContext& ctx, uint32_t regnum,
                            std::vector<uint8_t>& out) const {
  return ReadA64GdbReg(ctx, sysregs_, regnum, out);
}

bool Aarch64Cpu::WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) {
  return WriteA64GdbReg(ctx, sysregs_, mmu_, regnum, data);
}

bool Aarch64Cpu::DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                                 std::vector<uint8_t>& out) const {
  out.resize(len);
  return mmu_.DebugRead(ctx.cpu, sysregs_, vaddr, out.data(), len);
}

bool Aarch64Cpu::DebugWriteMemory(const CpuContext& ctx, Addr vaddr,
                                  std::span<const uint8_t> data) {
  return mmu_.DebugWrite(ctx.cpu, sysregs_, vaddr, data.data(), data.size());
}

std::string Aarch64Cpu::FormatThreadExtraInfo(const CpuContext& ctx) const {
  if (IsPoweredOff()) {
    return fmt::format("CPU {} (OFF)", ctx.cpu_id);
  }
  return fmt::format("CPU {} (EL{})", ctx.cpu_id, a64::CurrentEl(A64Pstate(ctx.cpu)));
}

}  // namespace prism
