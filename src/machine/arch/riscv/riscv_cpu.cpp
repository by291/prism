// =============================================================================
// machine/arch/riscv/riscv_cpu.cpp — RISC-V RV64 `ArchCpu` Implementation
// =============================================================================

#include "machine/arch/riscv/riscv_cpu.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include <fmt/format.h>
#include <spdlog/logger.h>

#include "core/arch/riscv/rv_defs.hpp"
#include "core/arch/riscv/tb_spec_flags.hpp"
#include "core/arch/riscv/trap.hpp"
#include "core/mmu/address_space.hpp"
#include "jit/backend/tb_types.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism {

static_assert(RvPrivBankIndex(PrivMode::USER) == kPrivBankUser &&
                  RvPrivBankIndex(PrivMode::SUPERVISOR) == kPrivBankSupervisor &&
                  RvPrivBankIndex(PrivMode::MACHINE) == kPrivBankMachine,
              "RvPrivBankIndex must match jit/backend/tb_types.hpp kPrivBank* indices");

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
  uint64_t val = 0;
  for (size_t i = 0; i < 8U; ++i) {
    val |= static_cast<uint64_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint32_t LoadLe32(std::span<const uint8_t> data) noexcept {
  uint32_t val = 0;
  for (size_t i = 0; i < 4U; ++i) {
    val |= static_cast<uint32_t>(data[i]) << (i * 8U);
  }
  return val;
}

const IrRuntimeHooks& SharedRiscvIrHooks() {
  static const IrRuntimeHooks kHooks = []() {
    IrRuntimeHooks h{};
    h.guest_load = [](CpuState& cpu, Addr vaddr, MemWidth width, uint8_t mem_flags, Addr pc,
                      uint16_t insns, uint64_t& out) -> bool {
      out = HelperLoadSlow(&cpu, vaddr, PackMemArg(width, insns, mem_flags), pc, 0);
      return !cpu.HasPendingExit();
    };
    h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, uint8_t mem_flags,
                       Addr pc, uint16_t insns) -> bool {
      (void)HelperStoreSlow(&cpu, vaddr, val, PackMemArg(width, insns, mem_flags), pc);
      return !cpu.HasPendingExit();
    };
    h.cache_zero_64 = [](CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc) -> bool {
      (void)HelperCboZero(&cpu, vaddr, insns, pc, 0);
      return !cpu.HasPendingExit();
    };
    h.unbound_load_fault_code = static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT);
    h.unbound_store_fault_code = static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT);
    return h;
  }();
  return kHooks;
}

}  // namespace

RiscvCpu::RiscvCpu(const IsaConfig& isa, AddressSpace& bus, SoftTlb& tlb,
                   std::function<void(uint64_t)> on_code_page_write, bool smp_mode,
                   std::function<uint64_t()> mtime_source, ImsicCsrTarget* imsic_target)
    : isa_(isa),
      helpers_(MakeDefaultRuntimeHelpers()),
      bus_(bus),
      csrs_(isa_),
      translator_(isa_, helpers_),
      mmu_(bus_, tlb, std::move(on_code_page_write), smp_mode),
      gdb_schema_isa_(isa_) {
  if (mtime_source) {
    csrs_.SetMtimeSource(std::move(mtime_source));
  }
  if (imsic_target != nullptr) {
    csrs_.SetImsicTarget(imsic_target);
  }
  RebuildGdbCsrList(csrs_);
}

uint8_t RiscvCpu::ActivePrivBank(const CpuState&) const noexcept {
  return RvPrivBankIndex(csrs_.Priv());
}

std::string_view RiscvCpu::PrivModeLabel(const CpuState&) const noexcept {
  return PrivModeName(csrs_.Priv());
}

const IrRuntimeHooks& RiscvCpu::IrHooks() const noexcept {
  return SharedRiscvIrHooks();
}

void RiscvCpu::BindRuntimeHooks(CpuContext& ctx, const CpuRuntimeHooks& hooks) {
  env_.csrs = &csrs_;
  env_.mmu = &mmu_;
  env_.tlb = &ctx.tlb;
  env_.bus = hooks.bus;
  env_.mmio_amo_mutex = hooks.mmio_amo_mutex;
  env_.stats = &ctx.stats;
  env_.stop_requested = hooks.stop_requested;
  env_.on_flush_vaddr_cache = hooks.on_flush_vaddr_cache;
  env_.on_flush_non_global_vaddr = hooks.on_flush_non_global_vaddr;
  env_.on_flush_spec_vaddr = hooks.on_flush_spec_vaddr;
  env_.on_flush_vaddr_page = hooks.on_flush_vaddr_page;
  if (hooks.on_priv_change) {
    env_.on_priv_change = [cb = hooks.on_priv_change](PrivMode priv) { cb(RvPrivBankIndex(priv)); };
  } else {
    env_.on_priv_change = {};
  }
  env_.on_code_page_write = hooks.on_code_page_write;
  env_.on_drain_smc = hooks.on_drain_smc;
  ctx.cpu.machine_ptr = &env_;
}

bool RiscvCpu::HasExecTriggerOnPage(const CpuState&, Addr pc) const noexcept {
  return csrs_.HasExecTriggerOnPage(pc, csrs_.Priv());
}

bool RiscvCpu::CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap,
                                          spdlog::logger* logger) {
  Addr trigger_tval = 0;
  if (!csrs_.MatchExecTrigger(ctx.cpu.pc, csrs_.Priv(), trigger_tval)) {
    return false;
  }

  DeliverPendingTrap(ctx, TrapCause::Exception(ExceptionCode::BREAKPOINT, trigger_tval), trace_trap,
                     logger);
  return true;
}

TbFetchResult RiscvCpu::PrepareTbFetch(CpuContext& ctx, Addr pc, bool has_breakpoints,
                                       uint8_t isa_profile, bool mark_before_lookup,
                                       const std::function<void(CpuContext&, Addr)>& mark_code_page,
                                       bool trace_trap, spdlog::logger* logger) {
  if ((pc & ~isa_.IalignMask()) != 0ULL) {
    DeliverPendingTrap(ctx, TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc),
                       trace_trap, logger);
    return {};
  }

  Addr paddr1 = 0;
  bool is_global1 = false;
  bool is_superpage1 = false;
  uint8_t superpage_shift1 = 0U;
  bool pmp_uniform1 = false;
  bool dram_backed1 = false;
  TranslateResult tr1{};

  if (mmu_.TryFastTranslateExec(ctx.cpu, csrs_, pc, paddr1, is_global1, is_superpage1,
                                &superpage_shift1)) {
    // A SoftTLB `exec_tag` hit guarantees a valid DRAM mapping and uniform 4 KiB
    // execute PMP permission without repeating a multi-level page-table walk.
    pmp_uniform1 = true;
    dram_backed1 = true;
  } else {
    tr1 = mmu_.Translate(ctx.cpu, csrs_, pc, AccessType::FETCH, 2U);
    if (!tr1.ok) {
      DeliverPendingTrap(ctx, tr1.fault, trace_trap, logger);
      return {};
    }

    if (!bus_.IsPhysMapped(tr1.paddr, 2)) {
      DeliverPendingTrap(ctx, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                         trace_trap, logger);
      return {};
    }

    paddr1 = tr1.paddr;
    is_global1 = tr1.is_global;
    is_superpage1 = tr1.is_superpage;
    superpage_shift1 = tr1.superpage_shift;
    dram_backed1 = (bus_.DramHostPtr(paddr1, 2) != nullptr);
    pmp_uniform1 = csrs_.CheckPmpPageUniform(paddr1, csrs_.Priv(), csr::kPmpX);
    if (pmp_uniform1 && dram_backed1) {
      mmu_.InstallExecTlb(ctx.cpu, csrs_, pc, tr1);
    }
  }

  const bool at_straddle_offset = TbSpecFlags::IsStraddlePc(pc);

  // CRITICAL SMP ORDERING:
  // - For `0x...FFE` starts, mark `paddr1` (and shoot down remote
  //   `write_tag`s) BEFORE reading `lo16` so a remote CPU cannot concurrently
  //   turn a 16-bit RVC at `0x...FFE` into a 32-bit straddling instruction whose
  //   second page escapes SMC tracking.
  // - When `mark_before_lookup` is true (`SharedTbPolicy` and post-flush
  //   re-resolution), mark `paddr1` unconditionally BEFORE probing
  //   `SharedTbStore::LookupPhys` or snapshotting `(FlushGen, SmcWriteSeq)` so
  //   even a shared physical-cache hit records this CPU's bit in
  //   `CodePageHartMask()`.
  if ((mark_before_lookup || at_straddle_offset) && mark_code_page) {
    mark_code_page(ctx, paddr1);
  }

  std::optional<Addr> straddle_paddr2;
  bool is_global2 = true;
  bool is_superpage2 = false;
  uint8_t superpage_shift2 = 0U;
  bool pmp_uniform2 = true;
  bool dram_backed2 = true;

  if (at_straddle_offset) {
    uint64_t lo16 = 0;
    if (!bus_.ReadPhys(paddr1, 2, lo16)) {
      DeliverPendingTrap(ctx, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                         trace_trap, logger);
      return {};
    }

    if ((lo16 & 0x3ULL) == 0x3ULL) {
      Addr paddr2 = 0;
      if (mmu_.TryFastTranslateExec(ctx.cpu, csrs_, pc + 2ULL, paddr2, is_global2, is_superpage2,
                                    &superpage_shift2)) {
        pmp_uniform2 = true;
        dram_backed2 = true;
      } else {
        const TranslateResult tr2 =
            mmu_.Translate(ctx.cpu, csrs_, pc + 2ULL, AccessType::FETCH, 2U);
        if (!tr2.ok) {
          DeliverPendingTrap(ctx, tr2.fault, trace_trap, logger);
          return {};
        }
        if (!bus_.IsPhysMapped(tr2.paddr, 2)) {
          DeliverPendingTrap(
              ctx, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc + 2ULL),
              trace_trap, logger);
          return {};
        }
        paddr2 = tr2.paddr;
        is_global2 = tr2.is_global;
        is_superpage2 = tr2.is_superpage;
        superpage_shift2 = tr2.superpage_shift;
        dram_backed2 = (bus_.DramHostPtr(paddr2, 2) != nullptr);
        pmp_uniform2 = csrs_.CheckPmpPageUniform(paddr2, csrs_.Priv(), csr::kPmpX);
        if (pmp_uniform2 && dram_backed2) {
          mmu_.InstallExecTlb(ctx.cpu, csrs_, pc + 2ULL, tr2);
        }
      }

      straddle_paddr2 = paddr2;
      if (mark_code_page) {
        mark_code_page(ctx, *straddle_paddr2);
      }
    }
  }

  // Non-cacheable fetch fallback: if a PMP boundary splits this 4 KiB page OR
  // the fetched bytes lie outside DRAM (e.g., VirtIO-fs PCIe DAX BAR4), execute
  // a single instruction via the IR interpreter without caching or chaining TBs.
  if (!pmp_uniform1 || !pmp_uniform2 || !dram_backed1 || !dram_backed2) {
    return TbFetchResult{.outcome = TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK};
  }

  // Enable VA-page-independent `pcrel` TBs only in paged user mode with no
  // active breakpoints so kernel/supervisor/machine and bare-metal code retain
  // full cross-page direct chaining.
  const bool allow_pcrel = !has_breakpoints && (csrs_.Priv() == PrivMode::USER) &&
                           ((csrs_.Satp() >> csr::kSatpModeShift) != 0ULL);
  const TbSpecFlags spec = TbSpecFlags::Capture(csrs_, ctx.cpu, pc, allow_pcrel, isa_profile);

  const bool any_superpage = is_superpage1 || is_superpage2;
  uint8_t combined_shift = 0U;
  if (is_superpage1 && !is_superpage2) {
    combined_shift = superpage_shift1;
  } else if (!is_superpage1 && is_superpage2) {
    combined_shift = superpage_shift2;
  } else if (is_superpage1 && is_superpage2 && superpage_shift1 == superpage_shift2) {
    combined_shift = superpage_shift1;
  }

  return TbFetchResult{
      .outcome = TbFetchResult::Outcome::READY,
      .phys_pc = paddr1,
      .phys_page1 = straddle_paddr2.value_or(kInvalidPhysPage),
      .spec_flags = spec.ToRaw(),
      .is_straddle = at_straddle_offset,
      .is_global = is_global1 && is_global2,
      .is_superpage = any_superpage,
      .superpage_shift = combined_shift,
      .allow_pcrel = spec.pcrel,
  };
}

IrBlock RiscvCpu::TranslateBlock(CpuContext& ctx, Addr pc,
                                 const std::unordered_set<Addr>* breakpoints,
                                 uint32_t max_insns_override, uint32_t spec_flags) {
  const bool pcrel = TbSpecFlags::FromRaw(spec_flags).pcrel;
  return translator_.TranslateBlock(ctx.cpu, csrs_, mmu_, pc, breakpoints, max_insns_override,
                                    pcrel);
}

void RiscvCpu::DeliverPendingTrap(CpuContext& ctx, const TrapCause& trap, bool trace_trap,
                                  spdlog::logger* logger) {
  if (trace_trap && logger != nullptr && !trap.is_interrupt) {
    logger->info("[trap] hart={} is_irq={} code={} tval=0x{:x} pc=0x{:x} priv={}", ctx.cpu_id,
                 trap.is_interrupt, trap.code, trap.tval, ctx.cpu.pc, PrivModeName(csrs_.Priv()));
  }

  const PrivMode old_priv = csrs_.Priv();
  const uint64_t old_trans = csrs_.Mstatus() & csr::kMstatusTranslationMask;
  TakeTrap(ctx.cpu, csrs_, trap);
  const PrivMode new_priv = csrs_.Priv();
  const uint64_t new_trans = csrs_.Mstatus() & csr::kMstatusTranslationMask;

  if (new_priv != old_priv || new_trans != old_trans) {
    mmu_.SyncActiveTlb(ctx.cpu, csrs_);
    if (new_priv != old_priv && ctx.engine != nullptr) {
      ctx.engine->SyncPriv(ctx, RvPrivBankIndex(new_priv));
    }
  }
}

bool RiscvCpu::DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) {
  const auto irq = CheckPendingInterrupt(ctx.cpu, csrs_);
  if (!irq.has_value()) {
    return false;
  }

  env_.wfi_requested = false;
  if (trace_irq && logger != nullptr) {
    logger->info("[irq] hart={} deliver code={} priv={} pc=0x{:x}", ctx.cpu_id, irq->code,
                 PrivModeName(csrs_.Priv()), ctx.cpu.pc);
  }

  DeliverPendingTrap(ctx, *irq, /*trace_trap=*/false, logger);
  return true;
}

bool RiscvCpu::HasWfiWakeEvent() const noexcept {
  // Per RISC-V Privileged Spec §3.3.3 and AIA (`mvien`/`mvip`), any
  // locally-enabled M-mode or S-mode interrupt wakes WFI even when global
  // `mstatus.MIE` / `sstatus.SIE` is cleared.
  const uint64_t mip = csrs_.EffectiveMip();
  return (mip & csrs_.Mie()) != 0ULL ||
         (csrs_.EffectiveSipFromMip(mip) & csrs_.EffectiveSie()) != 0ULL;
}

uint64_t RiscvCpu::SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept {
  const uint64_t mie = csrs_.Mie();
  const uint64_t effective_sie = csrs_.EffectiveSie();

  uint64_t mask = 0ULL;
  if ((mie & csr::kIrqMsip) != 0ULL) {
    mask |= kRiscvWfiWakeMsip;
  }
  if ((mie & csr::kIrqMtip) != 0ULL) {
    mask |= kRiscvWfiWakeMtip;
  }
  if ((mie & csr::kIrqMeip) != 0ULL) {
    mask |= kRiscvWfiWakeMeip;
  }
  if (((mie | effective_sie) & csr::kIrqSeip) != 0ULL) {
    mask |= kRiscvWfiWakeSeip;
  }

  cpu_timer_deadline_out = std::numeric_limits<uint64_t>::max();
  if (csrs_.Isa().Has(IsaExt::SSTC) && (csrs_.Menvcfg() & csr::kMenvcfgStce) != 0ULL &&
      (mie & csr::kIrqStip) != 0ULL) {
    cpu_timer_deadline_out = csrs_.Stimecmp();
  }

  return mask;
}

bool RiscvCpu::ComputeNextTimerDeadline(uint64_t timer_now, uint64_t board_timer_cmp,
                                        bool board_timer_cmp_valid,
                                        uint64_t& next_deadline_out) const noexcept {
  next_deadline_out = std::numeric_limits<uint64_t>::max();
  const uint64_t mie = csrs_.Mie();

  if (board_timer_cmp_valid && (mie & csr::kIrqMtip) != 0ULL) {
    // In wall-clock mode, `mtime` can cross `mtimecmp` between IRQ sync and
    // this check; signal an immediate wake rather than treating it as absent.
    if (board_timer_cmp <= timer_now) {
      return true;
    }
    next_deadline_out = std::min(next_deadline_out, board_timer_cmp);
  }

  if (csrs_.Isa().Has(IsaExt::SSTC) && (csrs_.Menvcfg() & csr::kMenvcfgStce) != 0ULL &&
      (mie & csr::kIrqStip) != 0ULL) {
    const uint64_t cmp = csrs_.Stimecmp();
    if (cmp <= timer_now) {
      return true;
    }
    next_deadline_out = std::min(next_deadline_out, cmp);
  }

  return false;
}

void RiscvCpu::ResetToBoot(CpuContext& ctx, const CpuBootParams& boot, bool is_warm_reboot) {
  if (is_warm_reboot) {
    // Flush all 4 SoftTLB banks through `Mmu::FlushAllTlb()` rather than
    // `SoftTlb::FlushAll()` directly so `Mmu`'s cached per-bank `(satp, MXR)`
    // contexts and `Svnapot` tracking flag are cleared together with TLB tags.
    mmu_.FlushAllTlb();
    csrs_.Reset();

    env_.wfi_requested = false;
    env_.suppress_gdb_watchpoints_once = false;
    env_.gdb_watch_info = {};
  }

  env_.reservation.Clear(ctx.cpu);

  // Standard RISC-V M-mode boot ABI: `a0 = hartid`, `a1 = dtb_paddr`,
  // `a2 = fw_dynamic_info`.
  ctx.cpu.pc = boot.entry_pc;
  ctx.cpu.cpu_id = ctx.cpu_id;
  ctx.cpu.gpr[10] = ctx.cpu_id;
  ctx.cpu.gpr[11] = boot.dtb_addr;
  ctx.cpu.gpr[12] = boot.fw_dynamic_info_addr;
  ctx.cpu.tlb_ptr = ctx.tlb.Data();
  ctx.cpu.machine_ptr = &env_;

  // Select `TlbBank::BARE`, refresh `cpu.tlb_ptr` to the active bank, and
  // synchronize privilege-keyed execution engine caches.
  mmu_.SyncActiveTlb(ctx.cpu, csrs_);
  if (ctx.engine != nullptr) {
    ctx.engine->SyncPriv(ctx, kPrivBankMachine);
  }
}

void RiscvCpu::FlushAllTlb(CpuContext& /*ctx*/) {
  mmu_.FlushAllTlb();
}

void RiscvCpu::SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) {
  mmu_.SetWatchpoints(watchpoints);
  env_.gdb_watchpoints = watchpoints;
}

void RiscvCpu::SetSuppressWatchpointsOnce(bool suppress) noexcept {
  env_.suppress_gdb_watchpoints_once = suppress;
}

void RiscvCpu::RebuildGdbCsrList(const CsrBank& schema_csrs) {
  // Enumerate CSR metadata directly from static `CsrBank::ImplementedCsrs()`
  // without invoking live `DebugRead` callbacks (zero runtime side effects).
  gdb_csr_list_.clear();
  gdb_csr_addrs_.clear();

  const std::vector<CsrMeta> implemented = schema_csrs.ImplementedCsrs();
  gdb_csr_list_.reserve(implemented.size());
  gdb_csr_addrs_.reserve(implemented.size());
  for (const CsrMeta& meta : implemented) {
    if (meta.name == nullptr || meta.name[0] == '\0') {
      continue;
    }
    gdb_csr_list_.push_back(GdbCsrEntry{meta.addr, meta.name});
    gdb_csr_addrs_.insert(meta.addr);
  }
}

void RiscvCpu::ConfigureGdbSchema(const ArchCpu& primary_cpu) {
  if (primary_cpu.Arch() != GuestArch::RISCV64) {
    return;
  }
  const auto& primary_rv = static_cast<const RiscvCpu&>(primary_cpu);
  gdb_schema_isa_ = primary_rv.isa_;
  RebuildGdbCsrList(primary_rv.csrs_);
}

std::unordered_map<std::string, std::string> RiscvCpu::BuildGdbTargetXmlMap() const {
  return ::prism::BuildGdbTargetXmlMap(gdb_schema_isa_, gdb_csr_list_);
}

bool RiscvCpu::ReadGdbReg(const CpuContext& ctx, uint32_t regnum, std::vector<uint8_t>& out) const {
  if (regnum < kGdbRegCountGpr) {
    StoreLe64(ctx.cpu.gpr[regnum], out);
    return true;
  }

  if (regnum == kGdbRegPc) {
    StoreLe64(ctx.cpu.pc, out);
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!gdb_schema_isa_.Has(IsaExt::F)) {
      return false;
    }
    // On heterogeneous boards (e.g., FU540 E51 Hart 0 without F/D), return 0
    // for Target-XML-advertised FPRs so `info all-registers` never fails.
    const uint64_t raw =
        csrs_.Isa().Has(IsaExt::F) ? ctx.cpu.vreg_lo[regnum - kGdbRegFprBase] : 0ULL;
    if (gdb_schema_isa_.Has(IsaExt::D)) {
      StoreLe64(raw, out);
    } else {
      StoreLe32(static_cast<uint32_t>(raw), out);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    StoreLe64(static_cast<uint64_t>(csrs_.Priv()), out);
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrResult res = csrs_.DebugRead(addr, ctx.cpu);
    if (!res.ok) {
      // Unavailable-as-zero for CSRs advertised in the shared Target XML
      // (e.g., S-mode or FP CSRs queried while focused on Hart 0 E51).
      if (gdb_csr_addrs_.contains(addr)) {
        StoreLe64(0ULL, out);
        return true;
      }
      return false;
    }
    StoreLe64(res.value, out);
    return true;
  }

  return false;
}

bool RiscvCpu::WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) {
  if (regnum == 0U) {
    return data.size() == 8U;  // `x0` is architecturally hardwired to zero.
  }

  if (regnum < kGdbRegCountGpr) {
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
    env_.wfi_requested = false;
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!gdb_schema_isa_.Has(IsaExt::F) || !csrs_.Isa().Has(IsaExt::F)) {
      return false;
    }

    const size_t idx = regnum - kGdbRegFprBase;
    if (gdb_schema_isa_.Has(IsaExt::D)) {
      if (data.size() != 8U) {
        return false;
      }
      ctx.cpu.vreg_lo[idx] = LoadLe64(data);
    } else {
      if (data.size() != 4U) {
        return false;
      }
      // NaN-box single-precision writes into 64-bit FPR storage.
      ctx.cpu.vreg_lo[idx] = 0xFFFF'FFFF'0000'0000ULL | static_cast<uint64_t>(LoadLe32(data));
    }

    if (csrs_.MarkFsDirty() && ctx.engine != nullptr) {
      ctx.engine->FlushVaddr(ctx);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    if (data.size() != 8U) {
      return false;
    }

    const uint64_t val = LoadLe64(data);
    if (val != static_cast<uint64_t>(PrivMode::USER) &&
        val != static_cast<uint64_t>(PrivMode::SUPERVISOR) &&
        val != static_cast<uint64_t>(PrivMode::MACHINE)) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::SUPERVISOR) && !csrs_.Isa().HasSupervisor()) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::USER) && !csrs_.Isa().HasUser()) {
      return false;
    }

    csrs_.SetPriv(static_cast<PrivMode>(val));
    mmu_.SyncActiveTlb(ctx.cpu, csrs_);
    if (ctx.engine != nullptr) {
      ctx.engine->SyncPriv(ctx, RvPrivBankIndex(csrs_.Priv()));
    }
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    if (data.size() != 8U) {
      return false;
    }

    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrWriteResult wr = csrs_.DebugWriteWithChanges(addr, ctx.cpu, LoadLe64(data));
    if (!wr.ok) {
      return false;
    }

    ApplyCsrChanges(wr.changes, ctx.cpu, csrs_, &mmu_, &ctx.tlb, [&ctx]() {
      if (ctx.engine != nullptr) {
        ctx.engine->FlushVaddr(ctx);
      }
    });
    return true;
  }

  return false;
}

bool RiscvCpu::DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                               std::vector<uint8_t>& out) const {
  out.resize(len);
  if (len == 0U) {
    return true;
  }
  return mmu_.DebugRead(ctx.cpu, csrs_, vaddr, len, out.data());
}

bool RiscvCpu::DebugWriteMemory(const CpuContext& ctx, Addr vaddr, std::span<const uint8_t> data) {
  if (data.empty()) {
    return true;
  }
  return mmu_.DebugWrite(ctx.cpu, csrs_, vaddr, data.size(), data.data());
}

std::string RiscvCpu::FormatThreadExtraInfo(const CpuContext& ctx) const {
  return fmt::format("Hart {} ({}{})", ctx.cpu_id, PrivModeName(csrs_.Priv()),
                     env_.wfi_requested ? ", WFI" : "");
}

const CsrBank& RiscvCsrsFromArchCpu(const ArchCpu& arch) noexcept {
  assert(arch.Arch() == GuestArch::RISCV64);
  return static_cast<const RiscvCpu&>(arch).Csrs();
}

}  // namespace prism
