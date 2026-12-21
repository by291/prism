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

void StoreLe64(uint64_t val, std::vector<uint8_t>& out) {
  out.resize(8U);
  for (size_t i = 0; i < 8U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

void StoreLe32(uint32_t val, std::vector<uint8_t>& out) {
  out.resize(4U);
  for (size_t i = 0; i < 4U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFU);
  }
}

uint64_t LoadLe64(std::span<const uint8_t> data) noexcept {
  uint64_t val = 0ULL;
  for (size_t i = 0; i < 8U; ++i) {
    val |= static_cast<uint64_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint32_t LoadLe32(std::span<const uint8_t> data) noexcept {
  uint32_t val = 0U;
  for (size_t i = 0; i < 4U; ++i) {
    val |= static_cast<uint32_t>(data[i]) << (i * 8U);
  }
  return val;
}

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
  // Full AArch64 GDB Target XML covering core (`X0..X30`, `SP`, `PC`, 32-bit
  // `CPSR`), FPU/NEON (`V0..V31` using standard `aarch64v` union types, `FPSR`,
  // `FPCR`), and included `aarch64-sysregs.xml` (EL1/EL0 debugging sysregs).
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>aarch64</architecture>\n"
      "  <feature name=\"org.gnu.gdb.aarch64.core\">\n";
  for (uint32_t i = 0; i <= 30U; ++i) {
    target_xml += fmt::format("    <reg name=\"x{}\" bitsize=\"64\" regnum=\"{}\"/>\n", i, i);
  }
  target_xml +=
      "    <reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\" regnum=\"31\"/>\n"
      "    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\" regnum=\"32\"/>\n"
      "    <reg name=\"cpsr\" bitsize=\"32\" regnum=\"33\"/>\n"
      "  </feature>\n"
      "  <feature name=\"org.gnu.gdb.aarch64.fpu\">\n"
      "    <vector id=\"v2d\" type=\"ieee_double\" count=\"2\"/>\n"
      "    <vector id=\"v2u\" type=\"uint64\" count=\"2\"/>\n"
      "    <vector id=\"v2i\" type=\"int64\" count=\"2\"/>\n"
      "    <vector id=\"v4f\" type=\"ieee_single\" count=\"4\"/>\n"
      "    <vector id=\"v4u\" type=\"uint32\" count=\"4\"/>\n"
      "    <vector id=\"v4i\" type=\"int32\" count=\"4\"/>\n"
      "    <vector id=\"v8u\" type=\"uint16\" count=\"8\"/>\n"
      "    <vector id=\"v8i\" type=\"int16\" count=\"8\"/>\n"
      "    <vector id=\"v16u\" type=\"uint8\" count=\"16\"/>\n"
      "    <vector id=\"v16i\" type=\"int8\" count=\"16\"/>\n"
      "    <vector id=\"v1u\" type=\"uint128\" count=\"1\"/>\n"
      "    <vector id=\"v1i\" type=\"int128\" count=\"1\"/>\n"
      "    <union id=\"vnd\">\n"
      "      <field name=\"f\" type=\"v2d\"/>\n"
      "      <field name=\"u\" type=\"v2u\"/>\n"
      "      <field name=\"s\" type=\"v2i\"/>\n"
      "    </union>\n"
      "    <union id=\"vns\">\n"
      "      <field name=\"f\" type=\"v4f\"/>\n"
      "      <field name=\"u\" type=\"v4u\"/>\n"
      "      <field name=\"s\" type=\"v4i\"/>\n"
      "    </union>\n"
      "    <union id=\"vnh\">\n"
      "      <field name=\"u\" type=\"v8u\"/>\n"
      "      <field name=\"s\" type=\"v8i\"/>\n"
      "    </union>\n"
      "    <union id=\"vnb\">\n"
      "      <field name=\"u\" type=\"v16u\"/>\n"
      "      <field name=\"s\" type=\"v16i\"/>\n"
      "    </union>\n"
      "    <union id=\"vnq\">\n"
      "      <field name=\"u\" type=\"v1u\"/>\n"
      "      <field name=\"s\" type=\"v1i\"/>\n"
      "    </union>\n"
      "    <union id=\"aarch64v\">\n"
      "      <field name=\"d\" type=\"vnd\"/>\n"
      "      <field name=\"s\" type=\"vns\"/>\n"
      "      <field name=\"h\" type=\"vnh\"/>\n"
      "      <field name=\"b\" type=\"vnb\"/>\n"
      "      <field name=\"q\" type=\"vnq\"/>\n"
      "    </union>\n";
  for (uint32_t i = 0; i < 32U; ++i) {
    target_xml +=
        fmt::format("    <reg name=\"v{}\" bitsize=\"128\" type=\"aarch64v\" regnum=\"{}\"/>\n", i,
                    kGdbRegV0 + i);
  }
  target_xml +=
      "    <reg name=\"fpsr\" bitsize=\"32\" regnum=\"66\"/>\n"
      "    <reg name=\"fpcr\" bitsize=\"32\" regnum=\"67\"/>\n"
      "  </feature>\n"
      "  <xi:include href=\"aarch64-sysregs.xml\"/>\n"
      "</target>\n";

  static constexpr std::array<std::string_view, kGdbRegSysCount> kSysRegNames = {
      "sctlr_el1", "ttbr0_el1",  "ttbr1_el1",    "tcr_el1",       "mair_el1",
      "vbar_el1",  "elr_el1",    "spsr_el1",     "esr_el1",       "far_el1",
      "sp_el0",    "sp_el1",     "tpidr_el0",    "tpidr_el1",     "mpidr_el1",
      "currentel", "cntvct_el0", "cntv_ctl_el0", "cntv_cval_el0",
  };
  std::string sysregs_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.prism.aarch64.sysregs\">\n";
  for (uint32_t i = 0U; i < kSysRegNames.size(); ++i) {
    sysregs_xml +=
        fmt::format("  <reg name=\"{}\" bitsize=\"64\" group=\"system\" regnum=\"{}\"/>\n",
                    kSysRegNames[i], kGdbRegSysBase + i);
  }
  sysregs_xml += "</feature>\n";

  return {
      {"target.xml", std::move(target_xml)},
      {"aarch64-sysregs.xml", std::move(sysregs_xml)},
  };
}

bool Aarch64Cpu::ReadGdbReg(const CpuContext& ctx, uint32_t regnum,
                            std::vector<uint8_t>& out) const {
  if (regnum <= 31U) {
    StoreLe64(ctx.cpu.gpr[regnum], out);
    return true;
  }
  if (regnum == kGdbRegPc) {
    StoreLe64(ctx.cpu.pc, out);
    return true;
  }
  if (regnum == kGdbRegCpsr) {
    const uint32_t cpsr = static_cast<uint32_t>((A64Pstate(ctx.cpu) & ~a64::kPstateNzcvMask) |
                                                (A64Nzcv(ctx.cpu) & a64::kPstateNzcvMask));
    StoreLe32(cpsr, out);
    return true;
  }
  if (regnum >= kGdbRegV0 && regnum < kGdbRegV0 + 32U) {
    const uint32_t v = regnum - kGdbRegV0;
    out.resize(16U);
    std::memcpy(out.data(), &ctx.cpu.vreg_lo[v], 8U);
    std::memcpy(out.data() + 8U, &ctx.cpu.vreg_hi[v], 8U);
    return true;
  }
  if (regnum == kGdbRegFpsr) {
    StoreLe32(A64Fpsr(ctx.cpu), out);
    return true;
  }
  if (regnum == kGdbRegFpcr) {
    StoreLe32(A64Fpcr(ctx.cpu), out);
    return true;
  }
  if (regnum >= kGdbRegSysBase && regnum < kGdbRegSysBase + kGdbRegSysCount) {
    const bool uses_sp_el1 = a64::UsesSpElx(A64Pstate(ctx.cpu));
    uint64_t val = 0ULL;
    switch (regnum - kGdbRegSysBase) {
      case 0U:  // sctlr_el1
        val = sysregs_.SctlrEl1();
        break;
      case 1U:  // ttbr0_el1
        val = sysregs_.Ttbr0El1();
        break;
      case 2U:  // ttbr1_el1
        val = sysregs_.Ttbr1El1();
        break;
      case 3U:  // tcr_el1
        val = sysregs_.TcrEl1();
        break;
      case 4U:  // mair_el1
        val = sysregs_.MairEl1();
        break;
      case 5U:  // vbar_el1
        val = sysregs_.VbarEl1();
        break;
      case 6U:  // elr_el1
        val = sysregs_.ElrEl1();
        break;
      case 7U:  // spsr_el1
        val = sysregs_.SpsrEl1();
        break;
      case 8U:  // esr_el1
        val = sysregs_.EsrEl1();
        break;
      case 9U:  // far_el1
        val = sysregs_.FarEl1();
        break;
      case 10U:  // sp_el0 (active in `gpr[31]` when EL0 or EL1t)
        val = uses_sp_el1 ? A64SpEl0(ctx.cpu) : ctx.cpu.gpr[31];
        break;
      case 11U:  // sp_el1 (active in `gpr[31]` when EL1h)
        val = uses_sp_el1 ? ctx.cpu.gpr[31] : sysregs_.SpEl1Shadow();
        break;
      case 12U:  // tpidr_el0
        val = A64TpidrEl0(ctx.cpu);
        break;
      case 13U:  // tpidr_el1
        val = A64TpidrEl1(ctx.cpu);
        break;
      case 14U:  // mpidr_el1
        val = sysregs_.MpidrEl1();
        break;
      case 15U:  // currentel
        val = static_cast<uint64_t>(a64::CurrentEl(A64Pstate(ctx.cpu))) << 2;
        break;
      case 16U:  // cntvct_el0
        val = sysregs_.CounterNow();
        break;
      case 17U:  // cntv_ctl_el0
        val = sysregs_.CntvCtlEl0();
        break;
      case 18U:  // cntv_cval_el0
        val = sysregs_.CntvCvalEl0();
        break;
      default:
        return false;
    }
    StoreLe64(val, out);
    return true;
  }
  return false;
}

bool Aarch64Cpu::WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) {
  if (regnum <= 31U) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.gpr[regnum] = LoadLe64(data);
    return true;
  }
  if (regnum == kGdbRegPc) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.pc = LoadLe64(data);
    ctx.cpu.next_pc = ctx.cpu.pc;
    return true;
  }
  if (regnum == kGdbRegCpsr) {
    if (data.size() != 4U) {
      return false;
    }
    const uint64_t raw = LoadLe32(data);
    uint64_t& pstate = A64Pstate(ctx.cpu);
    const uint64_t old_pstate = pstate;
    const uint64_t new_el =
        ((raw & a64::kPstateElMask) == a64::kPstateEl0) ? a64::kPstateEl0 : a64::kPstateEl1;
    const uint64_t new_spsel = (new_el == a64::kPstateEl0) ? 0ULL : (raw & a64::kPstateSpSel);
    const uint64_t new_pstate =
        new_el | new_spsel | (raw & (a64::kPstateDaifMask | a64::kPstatePan | a64::kPstateSs));

    sysregs_.SwapSpForTransition(ctx.cpu, a64::CurrentEl(old_pstate), a64::UsesSpElx(old_pstate),
                                 a64::CurrentEl(new_pstate), a64::UsesSpElx(new_pstate));
    pstate = new_pstate;
    A64Nzcv(ctx.cpu) = raw & a64::kPstateNzcvMask;
    if (((old_pstate ^ new_pstate) & (a64::kPstateSs | a64::kPstateD)) != 0ULL) {
      ctx.cpu.exec_budget = 0;
    }
    mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
    if (ctx.engine != nullptr) {
      ctx.engine->SyncPriv(ctx, ActivePrivBank(ctx.cpu));
    }
    return true;
  }
  if (regnum >= kGdbRegV0 && regnum < kGdbRegV0 + 32U) {
    if (data.size() != 16U) {
      return false;
    }
    const uint32_t v = regnum - kGdbRegV0;
    std::memcpy(&ctx.cpu.vreg_lo[v], data.data(), 8U);
    std::memcpy(&ctx.cpu.vreg_hi[v], data.data() + 8U, 8U);
    return true;
  }
  if (regnum == kGdbRegFpsr) {
    if (data.size() != 4U) {
      return false;
    }
    SetA64Fpsr(ctx.cpu, LoadLe32(data));
    return true;
  }
  if (regnum == kGdbRegFpcr) {
    if (data.size() != 4U) {
      return false;
    }
    SetA64Fpcr(ctx.cpu, LoadLe32(data));
    return true;
  }
  if (regnum >= kGdbRegSysBase && regnum < kGdbRegSysBase + kGdbRegSysCount) {
    if (data.size() != 8U) {
      return false;
    }
    const uint64_t val = LoadLe64(data);
    const bool uses_sp_el1 = a64::UsesSpElx(A64Pstate(ctx.cpu));
    switch (regnum - kGdbRegSysBase) {
      case 5U:  // vbar_el1
        sysregs_.SetVbarEl1(val);
        return true;
      case 6U:  // elr_el1
        sysregs_.SetElrEl1(val);
        return true;
      case 7U:  // spsr_el1
        sysregs_.SetSpsrEl1(val);
        return true;
      case 10U:  // sp_el0
        if (uses_sp_el1) {
          A64SpEl0(ctx.cpu) = val;
        } else {
          ctx.cpu.gpr[31] = val;
        }
        return true;
      case 11U:  // sp_el1
        if (uses_sp_el1) {
          ctx.cpu.gpr[31] = val;
        } else {
          sysregs_.SetSpEl1Shadow(val);
        }
        return true;
      case 12U:  // tpidr_el0
        A64TpidrEl0(ctx.cpu) = val;
        return true;
      case 13U:  // tpidr_el1
        A64TpidrEl1(ctx.cpu) = val;
        return true;
      default:
        // Read-only / MMU-structural sysregs are ignored safely rather than
        // returning an RSP error on bulk register restore.
        return true;
    }
  }
  return false;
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
