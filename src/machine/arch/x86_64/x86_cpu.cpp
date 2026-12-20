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

void StoreLe64(uint64_t val, std::vector<uint8_t>& out) {
  out.resize(8U);
  for (size_t i = 0U; i < 8U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

void StoreLe32(uint32_t val, std::vector<uint8_t>& out) {
  out.resize(4U);
  for (size_t i = 0U; i < 4U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFU);
  }
}

uint64_t LoadLe64(std::span<const uint8_t> data) noexcept {
  uint64_t val = 0ULL;
  for (size_t i = 0U; i < 8U; ++i) {
    val |= static_cast<uint64_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint32_t LoadLe32(std::span<const uint8_t> data) noexcept {
  uint32_t val = 0U;
  for (size_t i = 0U; i < 4U; ++i) {
    val |= static_cast<uint32_t>(data[i]) << (i * 8U);
  }
  return val;
}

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

  std::memset(ctx.cpu.gpr, 0, sizeof(ctx.cpu.gpr));
  std::memset(ctx.cpu.fpr, 0, sizeof(ctx.cpu.fpr));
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

  std::memset(ctx.cpu.gpr, 0, sizeof(ctx.cpu.gpr));
  std::memset(ctx.cpu.fpr, 0, sizeof(ctx.cpu.fpr));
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
  // Minimal x86_64 core Target XML stub; Phase 5 extends this with segment,
  // x87/FPU, SSE/XMM, MXCSR, and system register features.
  static constexpr std::array<std::string_view, 16> kGprNames = {
      "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
      "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15",
  };
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>i386:x86-64</architecture>\n"
      "  <feature name=\"org.gnu.gdb.i386.core\">\n";
  for (uint32_t i = 0U; i < 16U; ++i) {
    const char* type_attr = (i == 4U || i == 5U) ? " type=\"data_ptr\"" : "";
    target_xml += fmt::format("    <reg name=\"{}\" bitsize=\"64\"{} regnum=\"{}\"/>\n",
                              kGprNames[i], type_attr, i);
  }
  target_xml +=
      "    <reg name=\"rip\" bitsize=\"64\" type=\"code_ptr\" regnum=\"16\"/>\n"
      "    <reg name=\"eflags\" bitsize=\"32\" regnum=\"17\"/>\n"
      "  </feature>\n"
      "</target>\n";

  return {
      {"target.xml", std::move(target_xml)},
  };
}

bool X86Cpu::ReadGdbReg(const CpuContext& ctx, uint32_t regnum, std::vector<uint8_t>& out) const {
  if (regnum < 16U) {
    StoreLe64(ctx.cpu.gpr[regnum], out);
    return true;
  }
  if (regnum == kGdbRegRip) {
    StoreLe64(ctx.cpu.pc, out);
    return true;
  }
  if (regnum == kGdbRegEflags) {
    StoreLe32(static_cast<uint32_t>(ReadMaterializedRflags(ctx.cpu)), out);
    return true;
  }
  return false;
}

bool X86Cpu::WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) {
  if (regnum < 16U) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.gpr[regnum] = LoadLe64(data);
    return true;
  }
  if (regnum == kGdbRegRip) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.pc = LoadLe64(data);
    ctx.cpu.next_pc = ctx.cpu.pc;
    return true;
  }
  if (regnum == kGdbRegEflags) {
    if (data.size() != 4U) {
      return false;
    }
    const uint64_t next_low = static_cast<uint64_t>(LoadLe32(data));
    X86Rflags(ctx.cpu) = ((X86Rflags(ctx.cpu) & ~0xFFFF'FFFFULL) | next_low) | kX86RflagsReserved1;
    X86CcOpSlot(ctx.cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
    mmu_.SyncActiveTlb(ctx.cpu, sysregs_);
    return true;
  }
  return false;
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
