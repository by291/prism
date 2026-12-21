// =============================================================================
// machine/arch/x86_64/x86_cpu.cpp — x86_64 (IA-32e) `ArchCpu` Plugin
// =============================================================================

#include "machine/arch/x86_64/x86_cpu.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include <fmt/format.h>
#include <spdlog/logger.h>

#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/mmu/address_space.hpp"
#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism {
namespace {

const IrRuntimeHooks& SharedX86IrHooks() {
  static const IrRuntimeHooks kHooks = []() {
    IrRuntimeHooks h{};
    h.guest_load = [](CpuState& cpu, Addr vaddr, MemWidth width, Addr pc, uint16_t insns,
                      uint64_t& out) -> bool {
      out = HelperX86LoadSlow(&cpu, vaddr, PackMemArg(width, insns), pc, 0ULL);
      return !cpu.HasPendingExit();
    };
    h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, Addr pc,
                       uint16_t insns) -> bool {
      (void)HelperX86StoreSlow(&cpu, vaddr, val, PackMemArg(width, insns), pc);
      return !cpu.HasPendingExit();
    };
    h.guest_load_flags = [](CpuState& cpu, Addr vaddr, MemWidth width, uint8_t mem_flags, Addr pc,
                            uint16_t insns, uint64_t& out) -> bool {
      out = HelperX86LoadSlow(&cpu, vaddr, PackMemArg(width, insns, mem_flags), pc, 0ULL);
      return !cpu.HasPendingExit();
    };
    h.guest_store_flags = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width,
                             uint8_t mem_flags, Addr pc, uint16_t insns) -> bool {
      (void)HelperX86StoreSlow(&cpu, vaddr, val, PackMemArg(width, insns, mem_flags), pc);
      return !cpu.HasPendingExit();
    };
    h.unbound_load_fault_code = PackX86TrapCode(static_cast<uint8_t>(X86Exception::PF), true, 0U);
    h.unbound_store_fault_code = PackX86TrapCode(static_cast<uint8_t>(X86Exception::PF), true, 2U);
    return h;
  }();
  return kHooks;
}

const char* ExecModeLabel(X86ExecMode mode) noexcept {
  switch (mode) {
    case X86ExecMode::LONG_64:
      return "LM";
    case X86ExecMode::PROT_32:
      return "PM";
    case X86ExecMode::REAL_16:
      return "RM";
  }
  return "??";
}

}  // namespace

X86Cpu::X86Cpu(AddressSpace& bus, SoftTlb& tlb, uint32_t cpu_id, IoPortSpace* io_ports,
               std::function<void(uint64_t)> on_code_page_write, bool smp_mode,
               std::function<uint64_t()> tsc_source, X86ApicTarget* apic_target, uint32_t num_cpus)
    : helpers_(MakeDefaultX86Helpers()),
      bus_(bus),
      sysregs_(cpu_id, X86CpuFeatures::X86_64V2(), num_cpus),
      translator_(helpers_),
      mmu_(bus_, tlb, on_code_page_write, smp_mode),
      apic_target_(apic_target) {
  sysregs_.SetApicTarget(apic_target_);
  env_.sysregs = &sysregs_;
  env_.mmu = &mmu_;
  env_.tlb = &tlb;
  env_.bus = &bus_;
  env_.io_ports = io_ports;
  env_.tsc_source = std::move(tsc_source);
  env_.on_code_page_write = std::move(on_code_page_write);
}

void X86Cpu::RequestInit() noexcept {
  // Never touch non-atomic `CpuState` fields from the sender thread: mark
  // running or unconsumed-SIPI CPUs `kPowerInitPending` so the owning AP thread
  // performs the Real Mode reset cleanly before parking in `kPowerOff`.
  uint32_t expected = power_state_.load(std::memory_order_acquire);
  while (expected != kPowerOff && expected != kPowerInitPending) {
    if (power_state_.compare_exchange_weak(expected, kPowerInitPending, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
      return;
    }
  }
}

bool X86Cpu::RequestSipi(uint8_t vector) noexcept {
  // Atomically transition `kPowerOff` or `kPowerInitPending` to
  // `(kPowerSipiPending | vector)` so a concurrent `ConsumePendingPowerOn` or
  // duplicate `RequestSipi` cannot tear the vector or leave a stale SIPI, and a
  // SIPI racing immediately behind INIT before the AP finishes its slice is
  // never dropped.
  uint32_t expected = power_state_.load(std::memory_order_acquire);
  const uint32_t desired = kPowerSipiPending | static_cast<uint32_t>(vector);
  while (expected == kPowerOff || expected == kPowerInitPending) {
    if (power_state_.compare_exchange_weak(expected, desired, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

uint8_t X86Cpu::ActivePrivBank(const CpuState& /*cpu*/) const noexcept {
  if ((sysregs_.Cr0() & kX86Cr0Pg) == 0ULL) {
    return kPrivBankMachine;
  }
  return (sysregs_.Cpl() == 3U) ? kPrivBankUser : kPrivBankSupervisor;
}

std::string_view X86Cpu::PrivModeLabel(const CpuState& /*cpu*/) const noexcept {
  switch (sysregs_.Cpl()) {
    case 0U:
      return "CPL0";
    case 1U:
      return "CPL1";
    case 2U:
      return "CPL2";
    default:
      return "CPL3";
  }
}

const IrRuntimeHooks& X86Cpu::IrHooks() const noexcept {
  return SharedX86IrHooks();
}

void X86Cpu::BindRuntimeHooks(CpuContext& ctx, const CpuRuntimeHooks& hooks) {
  env_.sysregs = &sysregs_;
  env_.mmu = &mmu_;
  env_.tlb = &ctx.tlb;
  env_.bus = (hooks.bus != nullptr) ? hooks.bus : &bus_;
  env_.mmio_amo_mutex = hooks.mmio_amo_mutex;
  env_.stats = &ctx.stats;
  env_.stop_requested = hooks.stop_requested;
  env_.on_flush_vaddr_cache = hooks.on_flush_vaddr_cache;
  env_.on_flush_non_global_vaddr = hooks.on_flush_non_global_vaddr;
  env_.on_flush_spec_vaddr = hooks.on_flush_spec_vaddr;
  env_.on_flush_vaddr_page = hooks.on_flush_vaddr_page;
  env_.on_priv_change = hooks.on_priv_change;
  env_.on_code_page_write = hooks.on_code_page_write;
  env_.on_drain_smc = hooks.on_drain_smc;
  env_.on_broadcast_tlb_flush = hooks.on_broadcast_tlb_flush;
  env_.on_broadcast_icache_flush = hooks.on_broadcast_icache_flush;
  ctx.cpu.machine_ptr = &env_;
}

bool X86Cpu::HasExecTriggerOnPage(const CpuState& cpu, Addr pc) const noexcept {
  return sysregs_.DebugUnit().HasExecBreakpointOnPage(pc) ||
         ((X86Rflags(cpu) & (kX86RflagsTf | kX86RflagsRf)) != 0ULL) || env_.mov_ss_shadow_active ||
         env_.mov_ss_shadow_pending;
}

void X86Cpu::SetGuestDebugSingleStep(bool active) noexcept {
  mmu_.SetInGuestDebugStep(active);
}

bool X86Cpu::NeedsPostAccessDebugReplay(const CpuState& cpu) const noexcept {
  return cpu.trap_pending && !cpu.pending_trap.is_interrupt &&
         UnpackX86TrapIsDeferredDataDb(cpu.pending_trap.code);
}

bool X86Cpu::CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap, spdlog::logger* logger) {
  // Unconditionally refresh all per-step snapshots and drain transient runtime
  // flags BEFORE any early return so stale state from a previous step, trap, or
  // JIT TB exit can never leak into `CheckAndDeliverPostInsnDebug`.
  if (env_.mov_ss_shadow_pending) {
    // Promote a `MOV SS` / `POP SS` shadow armed at the end of a JIT TB (which
    // bypassed `CheckAndDeliverPostInsnDebug`).
    env_.mov_ss_shadow_active = true;
    env_.mov_ss_shadow_pending = false;
  }

  const uint64_t rflags = X86Rflags(ctx.cpu);
  pre_step_tf_ = (rflags & kX86RflagsTf) != 0ULL;
  pre_step_rf_ = (rflags & kX86RflagsRf) != 0ULL;
  pre_step_mov_ss_shadow_ = env_.mov_ss_shadow_active;
  env_.pre_step_tf = pre_step_tf_;
  env_.retired_iret = false;
  env_.syscall_cleared_tf = false;
  env_.pending_io_db_mask = 0U;
  (void)mmu_.ConsumePendingDataDbMask();

  // Suppress pre-instruction exec breakpoints while `RFLAGS.RF == 1`, inside a
  // `MOV SS` / `POP SS` 1-instruction debug shadow, or while Host GDB is
  // finalizing a post-access watchpoint step-over.
  if (pre_step_rf_ || pre_step_mov_ss_shadow_ || suppress_watchpoints_once_) {
    return false;
  }

  const uint8_t exec_mask = sysregs_.DebugUnit().MatchExec(ctx.cpu.pc);
  if (exec_mask == 0U) {
    return false;
  }

  // Intel SDM Vol. 3A Table 6-2 / Vol. 3B §17.3.1.4: instruction-fetch faults
  // (`#PF` / `#GP`) take priority over `DR0..DR3` execution breakpoints.
  if (!mmu_.ValidateFetchAccess(ctx.cpu, sysregs_, ctx.cpu.pc)) {
    return false;
  }

  sysregs_.LatchDr6Bits(exec_mask);
  const TrapCause db_trap = TrapCause::RawException(
      PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), /*has_error_code=*/false, 0U) |
          kX86TrapSetRfBit,
      0ULL);
  DeliverPendingTrap(ctx, db_trap, trace_trap, logger);
  ctx.cpu.exec_budget = 0;
  return true;
}

bool X86Cpu::CheckAndDeliverPostInsnDebug(CpuContext& ctx, bool retired_without_trap,
                                          bool trace_trap, spdlog::logger* logger) {
  const bool retired_iret = env_.retired_iret;
  const bool syscall_cleared_tf = env_.syscall_cleared_tf;
  const bool mov_ss_pending = env_.mov_ss_shadow_pending;
  const uint8_t pending_data_db = mmu_.ConsumePendingDataDbMask();
  const uint8_t pending_io_db = env_.pending_io_db_mask;

  env_.retired_iret = false;
  env_.syscall_cleared_tf = false;
  env_.mov_ss_shadow_pending = false;
  env_.pending_io_db_mask = 0U;
  env_.pre_step_tf = false;

  if (!retired_without_trap) {
    // Synchronous fault/trap inhibits post-instruction `#DB` (Intel SDM Vol. 3B
    // §17.3.1.4) and terminates any active `MOV SS` / `POP SS` shadow.
    env_.mov_ss_shadow_active = false;
    return false;
  }

  // Intel SDM Vol. 3B §17.3.1.1: clear `RFLAGS.RF` after every successfully
  // completed instruction except `IRET`, which explicitly restores `RF` from
  // the interrupted stack frame.
  if (pre_step_rf_ && !retired_iret) {
    X86Rflags(ctx.cpu) &= ~kX86RflagsRf;
  }

  // Intel SDM Vol. 3B §17.3.1.4: `MOV SS` / `POP SS` suppresses `#DB` on its
  // own retirement boundary and arms a 1-instruction debug shadow covering the
  // immediately following instruction (typically `MOV RSP, ...`).
  if (mov_ss_pending) {
    env_.mov_ss_shadow_active = true;
    return false;
  }
  env_.mov_ss_shadow_active = false;

  uint64_t db_bits = static_cast<uint64_t>(pending_data_db | pending_io_db);
  if (pre_step_tf_ && !syscall_cleared_tf) {
    db_bits |= kX86Dr6Bs;
  }

  // During Host GDB `finalize_watch_stop`, suppress guest `#DB` trap delivery
  // after draining transient state and advancing `RF`/`MOV SS` shadow so GDB
  // stops cleanly at `next_pc`.
  if (suppress_watchpoints_once_ || db_bits == 0ULL) {
    return false;
  }

  // Clear any `HLT` sleep request raised by a single-stepped `HLT` so the vCPU
  // enters the `#DB` handler immediately instead of hanging in WFI sleep.
  env_.hlt_requested = false;
  env_.hlt_if_enabled = true;

  sysregs_.LatchDr6Bits(db_bits);
  const TrapCause db_trap = TrapCause::RawException(
      PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), /*has_error_code=*/false, 0U), 0ULL);
  DeliverPendingTrap(ctx, db_trap, trace_trap, logger);
  ctx.cpu.exec_budget = 0;
  return true;
}

TbFetchResult X86Cpu::PrepareTbFetch(CpuContext& ctx, Addr pc, bool has_breakpoints,
                                     uint8_t isa_profile, bool mark_before_lookup,
                                     const std::function<void(CpuContext&, Addr)>& mark_code_page,
                                     bool trace_trap, spdlog::logger* logger) {
  const X86FetchTranslation fetch0 = mmu_.TranslateFetch(ctx.cpu, sysregs_, pc);
  if (!fetch0.ok) {
    DeliverPendingTrap(ctx, fetch0.trap, trace_trap, logger);
    return {};
  }

  if (!bus_.IsPhysMapped(fetch0.paddr, 1U)) {
    DeliverPendingTrap(ctx, MakeX86Exception(X86Exception::GP, true, 0U), trace_trap, logger);
    return {};
  }

  if (bus_.DramHostPtr(fetch0.paddr, 1U) == nullptr) {
    TbFetchResult fallback{};
    fallback.outcome = TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK;
    fallback.phys_pc = fetch0.paddr;
    return fallback;
  }

  const uint64_t page_off = pc & kPageMask;
  const bool at_straddle_offset = page_off > (kPageSize - kX86MaxInsnLen);

  // SMP ORDERING INVARIANT: mark page 0 before peeking bytes at `0xFF1..0xFFF`
  // (and whenever `mark_before_lookup` is set) so a sibling CPU cannot race
  // to lengthen a page-0 instruction across the boundary without shooting down
  // our cached TB.
  if ((mark_before_lookup || at_straddle_offset) && mark_code_page) {
    mark_code_page(ctx, fetch0.paddr);
  }

  bool is_straddle = false;
  Addr phys_page1 = kInvalidPhysPage;
  bool is_global1 = true;
  bool is_superpage1 = false;
  uint8_t superpage_shift1 = 0U;

  if (at_straddle_offset) {
    const size_t avail0 = static_cast<size_t>(kPageSize - page_off);
    const uint8_t* const host0 = bus_.DramHostPtr(fetch0.paddr, avail0);
    if (host0 == nullptr) {
      TbFetchResult fallback{};
      fallback.outcome = TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK;
      fallback.phys_pc = fetch0.paddr;
      return fallback;
    }

    std::array<uint8_t, kX86MaxInsnLen> peek_buf{};
    std::memcpy(peek_buf.data(), host0, avail0);
    const X86DecodedInsn decoded = DecodeX86Insn(peek_buf.data(), avail0, sysregs_.ExecMode());

    // Only translate and track page 1 when the instruction truly crosses the
    // 4 KiB boundary (`NEED_MORE_BYTES`); instructions ending cleanly at `0xFFF`
    // must never trigger a spurious page-1 fetch fault.
    if (decoded.status == X86DecodeStatus::NEED_MORE_BYTES) {
      const Addr next_page_va = (pc & ~kPageMask) + kPageSize;
      const X86FetchTranslation fetch1 = mmu_.TranslateFetch(ctx.cpu, sysregs_, next_page_va);
      if (!fetch1.ok) {
        DeliverPendingTrap(ctx, fetch1.trap, trace_trap, logger);
        return {};
      }
      if (!bus_.IsPhysMapped(fetch1.paddr, 1U)) {
        DeliverPendingTrap(ctx, MakeX86Exception(X86Exception::GP, true, 0U), trace_trap, logger);
        return {};
      }
      if (bus_.DramHostPtr(fetch1.paddr, 1U) == nullptr) {
        TbFetchResult fallback{};
        fallback.outcome = TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK;
        fallback.phys_pc = fetch0.paddr;
        return fallback;
      }

      is_straddle = true;
      phys_page1 = fetch1.paddr & ~kPageMask;
      is_global1 = fetch1.is_global;
      is_superpage1 = fetch1.is_superpage;
      superpage_shift1 = fetch1.superpage_shift;
      if (mark_code_page) {
        mark_code_page(ctx, fetch1.paddr);
      }
    }
  }

  // Enable VA-page-independent `pcrel` TBs only for non-straddling paged Ring 3
  // Long Mode code without active breakpoints (non-64 modes may carry non-zero `CS.base`).
  const bool allow_pcrel = !has_breakpoints && !is_straddle &&
                           (sysregs_.ExecMode() == X86ExecMode::LONG_64) &&
                           (sysregs_.Cpl() == 3U) && ((sysregs_.Cr0() & kX86Cr0Pg) != 0ULL);
  const X86TbSpecFlags spec =
      sysregs_.CaptureSpecFlags(ctx.cpu, is_straddle, allow_pcrel, isa_profile);

  const bool any_superpage = fetch0.is_superpage || is_superpage1;
  uint8_t combined_shift = 0U;
  if (fetch0.is_superpage && !is_superpage1) {
    combined_shift = fetch0.superpage_shift;
  } else if (!fetch0.is_superpage && is_superpage1) {
    combined_shift = superpage_shift1;
  } else if (fetch0.is_superpage && is_superpage1 && fetch0.superpage_shift == superpage_shift1) {
    combined_shift = fetch0.superpage_shift;
  }

  return TbFetchResult{
      .outcome = TbFetchResult::Outcome::READY,
      .phys_pc = fetch0.paddr,
      .phys_page1 = phys_page1,
      .spec_flags = spec.Pack(),
      .is_straddle = is_straddle,
      .is_global = fetch0.is_global && is_global1,
      .is_superpage = any_superpage,
      .superpage_shift = combined_shift,
      .allow_pcrel = spec.pcrel,
  };
}

IrBlock X86Cpu::TranslateBlock(CpuContext& ctx, Addr pc,
                               const std::unordered_set<Addr>* breakpoints,
                               uint32_t max_insns_override, uint32_t spec_flags) {
  // Always capture live architectural spec flags from `(ctx.cpu, sysregs_)`,
  // preserving `straddle`, `pcrel`, and `isa_profile` from `spec_flags` so
  // `RunIrInterpBlock` (which passes `0U`) matches live CPU state identically.
  const X86TbSpecFlags passed = X86TbSpecFlags::Unpack(spec_flags);
  const X86TbSpecFlags live =
      sysregs_.CaptureSpecFlags(ctx.cpu, passed.straddle, passed.pcrel, passed.isa_profile);
  return translator_.TranslateBlock(ctx.cpu, sysregs_, mmu_, pc, breakpoints, max_insns_override,
                                    live);
}

void X86Cpu::DeliverPendingTrap(CpuContext& ctx, const TrapCause& trap, bool trace_trap,
                                spdlog::logger* logger) {
  const uint8_t old_bank = ActivePrivBank(ctx.cpu);
  const Addr old_pc = ctx.cpu.pc;

  const bool delivered = DeliverX86Trap(ctx.cpu, sysregs_, mmu_, trap);
  ctx.cpu.trap_pending = false;
  ctx.cpu.pending_trap = {};
  env_.sti_shadow_active = false;
  env_.mov_ss_shadow_active = false;
  env_.mov_ss_shadow_pending = false;
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);

  if (!delivered) {
    // Triple fault enters shutdown state until reset; distinct from `HLT` so
    // pending IRQs, NMIs, and timers cannot wake the halted vCPU.
    triple_faulted_ = true;
    env_.hlt_requested = true;
    env_.hlt_if_enabled = false;
    if (trace_trap && logger != nullptr) {
      logger->warn("[cpu{}] x86_64 triple fault at pc=0x{:x} vec={} err=0x{:x}", ctx.cpu_id, old_pc,
                   UnpackX86TrapVector(trap.code), UnpackX86TrapErrorCode(trap.code));
    }
    return;
  }

  const uint8_t new_bank = ActivePrivBank(ctx.cpu);
  if (new_bank != old_bank) {
    if (env_.on_priv_change) {
      env_.on_priv_change(new_bank);
    } else if (ctx.engine != nullptr) {
      ctx.engine->SyncPriv(ctx, new_bank);
    }
  }

  if (trace_trap && logger != nullptr) {
    logger->info(
        "[cpu{}] x86_64 trap pc=0x{:x} vec={} has_err={} err=0x{:x} tval=0x{:x} -> "
        "pc=0x{:x} cpl={}",
        ctx.cpu_id, old_pc, UnpackX86TrapVector(trap.code), UnpackX86TrapHasErrorCode(trap.code),
        UnpackX86TrapErrorCode(trap.code), trap.tval, ctx.cpu.pc, sysregs_.Cpl());
  }
}

bool X86Cpu::DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) {
  if (triple_faulted_ || apic_target_ == nullptr) {
    return false;
  }
  if (env_.mov_ss_shadow_active || env_.mov_ss_shadow_pending) {
    return false;
  }

  if (apic_target_->HasPendingNmi()) {
    apic_target_->ConsumePendingNmi();
    // Clear `hlt_requested` before delivery so consuming the sole pending NMI
    // wakes the vCPU rather than re-entering `HLT` sleep in the run loop (while
    // still letting a triple fault during delivery re-arm shutdown).
    env_.hlt_requested = false;
    env_.hlt_if_enabled = true;
    const TrapCause nmi = TrapCause::RawInterrupt(
        PackX86TrapCode(static_cast<uint8_t>(X86Exception::NMI), false, 0U));
    const Addr old_pc = ctx.cpu.pc;
    DeliverPendingTrap(ctx, nmi, trace_irq, logger);
    if (trace_irq && logger != nullptr) {
      logger->info("[cpu{}] x86_64 NMI pc=0x{:x} -> pc=0x{:x}", ctx.cpu_id, old_pc, ctx.cpu.pc);
    }
    return true;
  }

  const bool inhibit_maskable = env_.sti_shadow_active && (ctx.cpu.pc == env_.sti_shadow_pc);
  env_.sti_shadow_active = false;
  if (inhibit_maskable) {
    return false;
  }

  const bool if_enabled = (ReadMaterializedRflags(ctx.cpu) & kX86RflagsIf) != 0ULL;
  if (!if_enabled) {
    return false;
  }

  uint8_t vector = 0U;
  if (!apic_target_->AcknowledgePendingVector(vector)) {
    return false;
  }

  env_.hlt_requested = false;
  env_.hlt_if_enabled = true;
  const TrapCause irq = TrapCause::RawInterrupt(PackX86TrapCode(vector, false, 0U));
  const Addr old_pc = ctx.cpu.pc;
  DeliverPendingTrap(ctx, irq, trace_irq, logger);
  if (trace_irq && logger != nullptr) {
    logger->info("[cpu{}] x86_64 IRQ vec={} pc=0x{:x} -> pc=0x{:x}", ctx.cpu_id, vector, old_pc,
                 ctx.cpu.pc);
  }
  return true;
}

bool X86Cpu::HasWfiWakeEvent() const noexcept {
  if (triple_faulted_ || apic_target_ == nullptr) {
    return false;
  }
  return apic_target_->HasPendingNmi() || apic_target_->HasPendingInterrupt(env_.hlt_if_enabled);
}

uint64_t X86Cpu::SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept {
  if (triple_faulted_ || apic_target_ == nullptr) {
    cpu_timer_deadline_out = std::numeric_limits<uint64_t>::max();
    return 0ULL;
  }
  if (!env_.hlt_if_enabled) {
    cpu_timer_deadline_out = std::numeric_limits<uint64_t>::max();
    return kX86WfiWakeNmi;
  }
  cpu_timer_deadline_out = apic_target_->TimerDeadline();
  return kX86WfiWakeNmi | kX86WfiWakeMaskable;
}

bool X86Cpu::ComputeNextTimerDeadline(uint64_t timer_now, uint64_t board_timer_cmp,
                                      bool board_timer_cmp_valid,
                                      uint64_t& next_deadline_out) const noexcept {
  if (triple_faulted_ || !env_.hlt_if_enabled) {
    next_deadline_out = std::numeric_limits<uint64_t>::max();
    return false;
  }
  uint64_t earliest = (apic_target_ != nullptr) ? apic_target_->TimerDeadline()
                                                : std::numeric_limits<uint64_t>::max();
  if (board_timer_cmp_valid && board_timer_cmp < earliest) {
    earliest = board_timer_cmp;
  }
  next_deadline_out = earliest;
  return earliest <= timer_now;
}

void X86Cpu::ResetToBoot(CpuContext& ctx, const CpuBootParams& boot, bool /*is_warm_reboot*/) {
  // x86_64 `arch_boot_args` convention:
  //   [0] = `boot_params_addr` (written to `RSI` if non-zero)
  //   [1] = `boot_cr3` (`0` = flat bare-metal Long Mode with `CR0.PG = 0`)
  //   [2] = `boot_gdt_base`
  //   [3] = `boot_flags` (reserved for Phase 4 boot ABI options)
  const uint64_t boot_params_addr = boot.arch_boot_args[0];
  const uint64_t boot_cr3 = boot.arch_boot_args[1];
  const uint64_t boot_gdt_base = boot.arch_boot_args[2];
  const uint64_t boot_flags = boot.arch_boot_args[3];
  (void)boot_flags;

  sysregs_.SetCpuId(ctx.cpu_id);
  mmu_.FlushAllTlb();
  const bool start_powered_off = boot.secondary_start_off && (ctx.cpu_id != 0U);
  power_state_.store(start_powered_off ? kPowerOff : kPowerRunning, std::memory_order_release);
  triple_faulted_ = false;
  env_.hlt_requested = false;
  env_.hlt_if_enabled = true;
  env_.sti_shadow_active = false;
  env_.sti_shadow_pc = 0ULL;
  env_.gdb_watch_info = {};
  ResetTransientDebugState();

  std::memset(ctx.cpu.gpr, 0, sizeof(ctx.cpu.gpr));
  std::memset(ctx.cpu.vreg_lo, 0, sizeof(ctx.cpu.vreg_lo));
  std::memset(ctx.cpu.vreg_hi, 0, sizeof(ctx.cpu.vreg_hi));

  if (start_powered_off) {
    // Secondary AP starts powered off in `WAIT_FOR_SIPI` (16-bit Real Mode).
    sysregs_.ResetToRealMode(ctx.cpu, 0U);
  } else {
    sysregs_.ResetToLongMode(ctx.cpu, boot.entry_pc, boot_cr3, boot_gdt_base);
    if (boot_params_addr != 0ULL) {
      // Linux 64-bit `bzImage` direct boot protocol (`startup_64`):
      // match the 4-entry boot GDT (`0x10` = `__BOOT_CS`, `0x18` = `__BOOT_DS`,
      // limit `0x1F`), provide an initial stack below `boot_params`, and pass
      // the zero-page address in `RSI`.
      const X86SegDesc boot_cs{
          0x10U,
          0ULL,
          0xFFFF'FFFFU,
          x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG | x86_seg_flag::kL |
              x86_seg_flag::kTypeCodeReadExec,
      };
      const X86SegDesc boot_ds{
          0x18U,
          0ULL,
          0xFFFF'FFFFU,
          x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG | x86_seg_flag::kDb |
              x86_seg_flag::kTypeDataReadWrite,
      };
      sysregs_.SetSeg(X86Seg::CS, boot_cs);
      sysregs_.SetSeg(X86Seg::DS, boot_ds);
      sysregs_.SetSeg(X86Seg::ES, boot_ds);
      sysregs_.SetSeg(X86Seg::SS, boot_ds);
      sysregs_.SetSeg(X86Seg::FS, boot_ds);
      sysregs_.SetSeg(X86Seg::GS, boot_ds);
      sysregs_.SetGdtr(X86DescTable{boot_gdt_base, 0x1FU});
      ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = 0x0000'FF00ULL;
      ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSI)] = boot_params_addr;
    }
  }

  ctx.cpu.next_pc = ctx.cpu.pc;
  ctx.cpu.tlb_ptr = ctx.tlb.Data();
  ctx.cpu.machine_ptr = &env_;
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
  if (ctx.engine != nullptr) {
    ctx.engine->SyncPriv(ctx, ActivePrivBank(ctx.cpu));
  }
}

void X86Cpu::ResetToRealModeLocal(CpuContext& ctx, uint16_t cs_selector) {
  sysregs_.SetCpuId(ctx.cpu_id);
  mmu_.FlushAllTlb();
  triple_faulted_ = false;
  env_.hlt_requested = false;
  env_.hlt_if_enabled = true;
  env_.sti_shadow_active = false;
  env_.sti_shadow_pc = 0ULL;
  env_.gdb_watch_info = {};
  ResetTransientDebugState();

  std::memset(ctx.cpu.gpr, 0, sizeof(ctx.cpu.gpr));
  std::memset(ctx.cpu.vreg_lo, 0, sizeof(ctx.cpu.vreg_lo));
  std::memset(ctx.cpu.vreg_hi, 0, sizeof(ctx.cpu.vreg_hi));

  sysregs_.ResetToRealMode(ctx.cpu, cs_selector);
  ctx.cpu.next_pc = ctx.cpu.pc;
  ctx.cpu.tlb_ptr = ctx.tlb.Data();
  ctx.cpu.machine_ptr = &env_;
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
  if (ctx.engine != nullptr) {
    ctx.engine->SyncPriv(ctx, ActivePrivBank(ctx.cpu));
  }
}

void X86Cpu::ResetTransientDebugState() noexcept {
  mmu_.ResetDebugState();
  env_.mov_ss_shadow_pending = false;
  env_.mov_ss_shadow_active = false;
  env_.retired_iret = false;
  env_.syscall_cleared_tf = false;
  env_.pre_step_tf = false;
  env_.pending_io_db_mask = 0U;
  pre_step_tf_ = false;
  pre_step_rf_ = false;
  pre_step_mov_ss_shadow_ = false;
}

bool X86Cpu::ConsumePendingPowerOn(CpuContext& ctx) {
  uint32_t state = power_state_.load(std::memory_order_acquire);
  for (;;) {
    if (state == kPowerInitPending) {
      // Transition `kPowerInitPending -> kPowerOff` on the owning AP thread and
      // reset local architectural state. If a concurrent `RequestSipi` wins the
      // CAS first (`kPowerInitPending -> kPowerSipiPending | vec`), loop around
      // and consume the winning SIPI immediately without dropping it.
      if (power_state_.compare_exchange_weak(state, kPowerOff, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
        ResetToRealModeLocal(ctx, 0U);
        return false;
      }
      continue;
    }
    if ((state & kPowerSipiPending) != 0U) {
      // Atomically consume `(kPowerSipiPending | vector) -> kPowerRunning`
      // while reading `vector` from the observed word so no concurrent
      // `RequestSipi` can tear the vector or leave a stale pending flag.
      if (power_state_.compare_exchange_weak(state, kPowerRunning, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
        const uint8_t vector = static_cast<uint8_t>(state & kPowerSipiVectorMask);
        ResetToRealModeLocal(ctx, static_cast<uint16_t>(static_cast<uint16_t>(vector) << 8));
        return true;
      }
      continue;
    }
    return false;
  }
}

void X86Cpu::FlushAllTlb(CpuContext& ctx) {
  mmu_.FlushAllTlb();
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
}

void X86Cpu::FlushTlbLocal(CpuContext& ctx, uint8_t scope, Addr vaddr, bool asid_scoped) {
  if (scope == 1U) {
    mmu_.FlushNonGlobalTlb();
    if (ctx.engine != nullptr) {
      ctx.engine->FlushNonGlobalVaddr(ctx);
    }
  } else if (scope == 2U) {
    mmu_.Invlpg(vaddr);
    if (ctx.engine != nullptr) {
      ctx.engine->FlushVaddrPage(ctx, vaddr, /*napot_active=*/false, asid_scoped);
    }
  } else {
    mmu_.FlushPagedTlb();
    if (ctx.engine != nullptr) {
      ctx.engine->FlushVaddr(ctx);
    }
  }
  mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
}

void X86Cpu::SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) {
  gdb_watchpoints_ = watchpoints;
  mmu_.SetWatchpoints(watchpoints);
}

void X86Cpu::SetSuppressWatchpointsOnce(bool suppress) noexcept {
  suppress_watchpoints_once_ = suppress;
  mmu_.SetSuppressWatchpointsOnce(suppress);
}

std::unordered_map<std::string, std::string> X86Cpu::BuildGdbTargetXmlMap() const {
  return BuildX86GdbTargetXmlMap();
}

bool X86Cpu::ReadGdbReg(const CpuContext& ctx, uint32_t regnum, std::vector<uint8_t>& out) const {
  return ReadX86GdbReg(ctx, sysregs_, env_, regnum, out);
}

bool X86Cpu::WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) {
  return WriteX86GdbReg(ctx, sysregs_, mmu_, regnum, data);
}

bool X86Cpu::DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                             std::vector<uint8_t>& out) const {
  out.resize(len);
  return mmu_.DebugRead(ctx.cpu, sysregs_, vaddr, out.data(), len);
}

bool X86Cpu::DebugWriteMemory(const CpuContext& ctx, Addr vaddr, std::span<const uint8_t> data) {
  return mmu_.DebugWrite(ctx.cpu, sysregs_, vaddr, data.data(), data.size());
}

std::string X86Cpu::FormatThreadExtraInfo(const CpuContext& ctx) const {
  if (IsPoweredOff()) {
    return fmt::format("CPU {} (OFF)", ctx.cpu_id);
  }
  return fmt::format("CPU {} ({} CPL{})", ctx.cpu_id, ExecModeLabel(sysregs_.ExecMode()),
                     sysregs_.Cpl());
}

}  // namespace prism
