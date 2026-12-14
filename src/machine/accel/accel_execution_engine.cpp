// =============================================================================
// machine/accel/accel_execution_engine.cpp — Hardware-Accelerated ExecutionEngine
// =============================================================================

#include "machine/accel/accel_execution_engine.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/mmu/address_space.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/cpu_context.hpp"

namespace prism {
namespace {

// Encodes `(op0, op1, crn, crm, op2)` into a compact 16-bit sysreg key.
constexpr uint16_t EncodeSysRegKey(uint8_t op0, uint8_t op1, uint8_t crn, uint8_t crm,
                                   uint8_t op2) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(op0) << 14) |
                               (static_cast<uint16_t>(op1) << 11) |
                               (static_cast<uint16_t>(crn) << 7) |
                               (static_cast<uint16_t>(crm) << 3) | static_cast<uint16_t>(op2));
}

// Architectural `OSLSR_EL1` (`op0=2, op1=0, crn=1, crm=1, op2=4`) read value:
// `OSLM = 0b10` (OS Lock implemented), `OSLK = 0` (unlocked).
constexpr uint16_t kSysRegOslsrEl1 = EncodeSysRegKey(2, 0, 1, 1, 4);
constexpr uint64_t kOslsrUnlocked = 0x8ULL;

// Sign-extends the low `size` (`1`, `2`, or `4`) bytes of `val`, then narrows
// to 32 bits when `sf == false` (matching ARMv8 `ESR_EL2` `SSE`/`SF` rules).
uint64_t ApplyMmioSignExtend(uint64_t val, uint8_t size, bool sign_extend, bool sf) noexcept {
  uint64_t res = val;
  if (sign_extend) {
    switch (size) {
      case 1U:
        res = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(val & 0xFFULL)));
        break;
      case 2U:
        res = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(val & 0xFFFFULL)));
        break;
      case 4U:
        res =
            static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(val & 0xFFFF'FFFFULL)));
        break;
      default:
        break;
    }
    if (!sf) {
      res &= 0xFFFF'FFFFULL;
    }
  } else {
    switch (size) {
      case 1U:
        res &= 0xFFULL;
        break;
      case 2U:
        res &= 0xFFFFULL;
        break;
      case 4U:
        res &= 0xFFFF'FFFFULL;
        break;
      default:
        break;
    }
  }
  return res;
}

// Sign-extends a `bits`-wide two's-complement immediate.
int64_t SignExtendImm(uint32_t raw, uint32_t bits) noexcept {
  const uint32_t shift = 64U - bits;
  return static_cast<int64_t>(static_cast<uint64_t>(raw) << shift) >> shift;
}

// Hardware-accelerated `ExecutionEngine` driving one thread-affine `HypervisorVcpu`.
class AccelExecutionEngine final : public ExecutionEngine {
 public:
  AccelExecutionEngine(HypervisorVm& vm, AddressSpace& bus,
                       std::shared_ptr<AccelStartupBarrier> startup_barrier, ExecutionOptions opts,
                       ExecutionCallbacks callbacks, bool gdb_enabled)
      : vm_(vm),
        bus_(bus),
        startup_barrier_(std::move(startup_barrier)),
        opts_(std::move(opts)),
        callbacks_(std::move(callbacks)),
        gdb_enabled_(gdb_enabled) {}

  bool IsHardwareAccelerated() const noexcept override { return true; }
  void MarkContextDirty() noexcept override { ctx_dirty_ = true; }

  Status OnThreadStart(CpuContext& ctx) override {
    auto vcpu_res = vm_.CreateVcpu(ctx.cpu_id);
    if (!vcpu_res.IsOk()) {
      if (startup_barrier_ != nullptr) {
        startup_barrier_->Abort();
      }
      return vcpu_res.GetStatus();
    }

    vcpu_ = std::move(vcpu_res).Value();
    if (const Status reset_st = vcpu_->ResetToBoot(ctx.cpu.pc, ctx.cpu.gpr[0]); !reset_st.IsOk()) {
      vcpu_.reset();
      if (startup_barrier_ != nullptr) {
        startup_barrier_->Abort();
      }
      return reset_st;
    }

    // Mirror the hardware vCPU's boot state (`SCTLR_EL1`, `CPACR_EL1`,
    // `MPIDR_EL1`, and live in-kernel PSCI power state) into `CpuContext` so
    // an initial `--gdb` entry pause observes authentic hardware values.
    // Leave `ctx_dirty_ = false` so normal boot does not redundantly push
    // registers back into KVM/HVF unless GDB explicitly mutates them.
    SyncStateToContext(ctx);
    ctx_dirty_ = false;

    if (startup_barrier_ != nullptr) {
      const Status barrier_st =
          startup_barrier_->ArriveAndWait([this]() { return vm_.FinalizeIrqChip(); });
      if (!barrier_st.IsOk()) {
        vcpu_.reset();
        return barrier_st;
      }
    } else {
      if (const Status fin_st = vm_.FinalizeIrqChip(); !fin_st.IsOk()) {
        vcpu_.reset();
        return fin_st;
      }
    }

    return Status::Ok();
  }

  void OnThreadStop(CpuContext& ctx) override {
    if (vcpu_ != nullptr) {
      (void)vcpu_->FlushPendingMmio();
      SyncStateToContext(ctx);
      vcpu_.reset();
    }
  }

  void OnCpuPoweredOn(CpuContext& ctx) override {
    if (vcpu_ == nullptr) {
      return;
    }
    (void)vcpu_->ResetToBoot(ctx.cpu.pc, ctx.cpu.gpr[0]);
    SyncStateToContext(ctx);
    ctx_dirty_ = false;
  }

  void SyncStateToContext(CpuContext& ctx) override {
    if (vcpu_ == nullptr || ctx.arch == nullptr || ctx.arch->Arch() != GuestArch::AARCH64) {
      return;
    }

    A64VcpuCoreRegs core{};
    A64VcpuSysRegs sys{};
    if (!vcpu_->GetCoreRegs(core).IsOk() || !vcpu_->GetSysRegs(sys).IsOk()) {
      return;
    }

    auto& a64_cpu = static_cast<Aarch64Cpu&>(*ctx.arch);
    A64SysRegBank& bank = a64_cpu.SysRegs();

    for (uint32_t i = 0U; i < 31U; ++i) {
      ctx.cpu.gpr[i] = core.x[i];
    }

    const uint64_t el =
        ((core.cpsr & a64::kPstateElMask) == a64::kPstateEl0) ? a64::kPstateEl0 : a64::kPstateEl1;
    const uint64_t spsel = (el == a64::kPstateEl0) ? 0ULL : (core.cpsr & a64::kPstateSpSel);
    ctx.cpu.pstate = el | spsel | (core.cpsr & (a64::kPstateDaifMask | a64::kPstatePan));
    ctx.cpu.nzcv = core.cpsr & a64::kPstateNzcvMask;
    ctx.cpu.pc = core.pc;
    ctx.cpu.next_pc = core.pc;
    ctx.cpu.fpcr = static_cast<uint32_t>(core.fpcr);
    ctx.cpu.fpsr = static_cast<uint32_t>(core.fpsr);

    // Maintain `Aarch64Cpu`'s active-SP invariant: `gpr[31]` holds `SP_EL1`
    // in EL1h mode and `SP_EL0` in EL0/EL1t mode.
    ctx.cpu.sp_el0 = core.sp_el0;
    bank.SetSpEl1Shadow(core.sp_el1);
    ctx.cpu.gpr[31] = a64::UsesSpElx(ctx.cpu.pstate) ? core.sp_el1 : core.sp_el0;

    for (uint32_t i = 0U; i < 32U; ++i) {
      ctx.cpu.fpr[i] = core.q[i][0];
      ctx.cpu.vreg_hi[i] = core.q[i][1];
    }

    ctx.cpu.tpidr_el0 = sys.tpidr_el0;
    ctx.cpu.tpidrro_el0 = sys.tpidrro_el0;
    ctx.cpu.tpidr_el1 = sys.tpidr_el1;

    bank.SetSctlrEl1Raw(sys.sctlr_el1);
    bank.SetTtbr0El1ForTest(sys.ttbr0_el1);
    bank.SetTtbr1El1ForTest(sys.ttbr1_el1);
    bank.SetTcrEl1ForTest(sys.tcr_el1);
    bank.SetMairEl1ForTest(sys.mair_el1);
    bank.SetVbarEl1(sys.vbar_el1);
    bank.SetElrEl1(sys.elr_el1);
    bank.SetSpsrEl1(sys.spsr_el1);
    bank.SetEsrEl1(sys.esr_el1);
    bank.SetFarEl1(sys.far_el1);
    bank.SetParEl1(sys.par_el1);
    bank.SetCpacrEl1ForTest(sys.cpacr_el1);
    bank.SetCntkctlEl1(sys.cntkctl_el1);
    bank.SetContextidrEl1(sys.contextidr_el1);
    bank.SetCntvCtlEl0(sys.cntv_ctl_el0);
    bank.SetCntvCvalEl0(sys.cntv_cval_el0);
    bank.SetCntpCtlEl0(sys.cntp_ctl_el0);
    bank.SetCntpCvalEl0(sys.cntp_cval_el0);

    // For in-kernel PSCI backends (Linux ARM64 KVM), reflect the live kernel
    // `MP_STATE` (`STOPPED` vs `RUNNABLE`) into `ArchCpu::SetPoweredOff()` so
    // GDB reports accurate `(OFF)` thread labels, refuses to step offline
    // secondary CPUs, and seamlessly steps them once `PSCI CPU_ON` wakes them.
    if (vm_.Capabilities().in_kernel_psci) {
      const auto stopped_res = vcpu_->IsStopped();
      if (stopped_res.IsOk()) {
        ctx.arch->SetPoweredOff(stopped_res.Value());
      }
    }
  }

  void SyncStateFromContext(CpuContext& ctx) override {
    if (vcpu_ == nullptr || ctx.arch == nullptr || ctx.arch->Arch() != GuestArch::AARCH64) {
      return;
    }

    auto& a64_cpu = static_cast<Aarch64Cpu&>(*ctx.arch);
    const A64SysRegBank& bank = a64_cpu.SysRegs();

    A64VcpuCoreRegs core{};
    for (uint32_t i = 0U; i < 31U; ++i) {
      core.x[i] = ctx.cpu.gpr[i];
    }

    const bool uses_sp_el1 = a64::UsesSpElx(ctx.cpu.pstate);
    core.sp_el0 = uses_sp_el1 ? ctx.cpu.sp_el0 : ctx.cpu.gpr[31];
    core.sp_el1 = uses_sp_el1 ? ctx.cpu.gpr[31] : bank.SpEl1Shadow();
    core.pc = ctx.cpu.pc;
    core.cpsr = (ctx.cpu.pstate & ~a64::kPstateNzcvMask) | (ctx.cpu.nzcv & a64::kPstateNzcvMask);
    core.fpcr = ctx.cpu.fpcr;
    core.fpsr = ctx.cpu.fpsr;

    for (uint32_t i = 0U; i < 32U; ++i) {
      core.q[i][0] = ctx.cpu.fpr[i];
      core.q[i][1] = ctx.cpu.vreg_hi[i];
    }

    A64VcpuSysRegs sys{};
    sys.sctlr_el1 = bank.SctlrEl1();
    sys.ttbr0_el1 = bank.Ttbr0El1();
    sys.ttbr1_el1 = bank.Ttbr1El1();
    sys.tcr_el1 = bank.TcrEl1();
    sys.mair_el1 = bank.MairEl1();
    sys.vbar_el1 = bank.VbarEl1();
    sys.elr_el1 = bank.ElrEl1();
    sys.spsr_el1 = bank.SpsrEl1();
    sys.esr_el1 = bank.EsrEl1();
    sys.far_el1 = bank.FarEl1();
    sys.par_el1 = bank.ParEl1();
    sys.tpidr_el0 = ctx.cpu.tpidr_el0;
    sys.tpidrro_el0 = ctx.cpu.tpidrro_el0;
    sys.tpidr_el1 = ctx.cpu.tpidr_el1;
    sys.cpacr_el1 = bank.CpacrEl1();
    sys.cntkctl_el1 = bank.CntkctlEl1();
    sys.contextidr_el1 = bank.ContextidrEl1();
    sys.mpidr_el1 = bank.MpidrEl1();
    sys.cntv_ctl_el0 = bank.CntvCtlEl0();
    sys.cntv_cval_el0 = bank.CntvCvalEl0();
    sys.cntp_ctl_el0 = bank.CntpCtlEl0();
    sys.cntp_cval_el0 = bank.CntpCvalEl0();

    (void)vcpu_->SetCoreRegs(core);
    (void)vcpu_->SetSysRegs(sys);
  }

  Result<SliceOutcome> RunSlice(CpuContext& ctx, uint64_t /*slice_budget*/,
                                const std::unordered_set<Addr>* breakpoints) override {
    if (vcpu_ == nullptr) {
      return Status::Error(ErrorCode::INTERNAL_ERROR,
                           "AccelExecutionEngine::RunSlice called before OnThreadStart");
    }

    // Synchronize `CpuContext -> vcpu_` strictly when GDB (or another host
    // mutator) marked the context dirty via `MarkContextDirty()`. Avoid
    // unconditionally pushing stale `CpuContext` state back into an in-kernel
    // PSCI backend (which could clobber a secondary vCPU woken by `PSCI CPU_ON`).
    if (ctx_dirty_) {
      SyncStateFromContext(ctx);
      ctx_dirty_ = false;
    }

    if (gdb_enabled_) {
      if (const Status dbg_st = ApplyDebugConfig(ctx, breakpoints, /*single_step=*/false,
                                                 /*include_bps=*/true, /*include_wps=*/true);
          !dbg_st.IsOk()) {
        return dbg_st;
      }
    }

    SliceOutcome outcome{};
    for (;;) {
      if ((callbacks_.should_stop && callbacks_.should_stop()) ||
          (callbacks_.safepoint_requested && callbacks_.safepoint_requested())) {
        break;
      }

      auto exit_res = vcpu_->Run();
      if (!exit_res.IsOk()) {
        (void)vcpu_->FlushPendingMmio();
        SyncStateToContext(ctx);
        return exit_res.GetStatus();
      }

      const VmExit& exit = exit_res.Value();
      ++ctx.stats.vm_exits;

      switch (exit.reason) {
        case VmExitReason::CANCELED:
          ++ctx.stats.canceled_exits;
          SyncStateToContext(ctx);
          return outcome;

        case VmExitReason::MMIO: {
          ++ctx.stats.mmio_exits;
          if (const Status mmio_st = HandleMmioExit(ctx, exit); !mmio_st.IsOk()) {
            (void)vcpu_->FlushPendingMmio();
            SyncStateToContext(ctx);
            return mmio_st;
          }
          break;
        }

        case VmExitReason::HYPERCALL: {
          ++ctx.stats.hypercall_exits;
          if (const Status hc_st = HandleHypercallExit(ctx, exit); !hc_st.IsOk()) {
            SyncStateToContext(ctx);
            return hc_st;
          }
          if (ctx.arch->IsPoweredOff() || (callbacks_.should_stop && callbacks_.should_stop())) {
            SyncStateToContext(ctx);
            return outcome;
          }
          break;
        }

        case VmExitReason::SYSREG: {
          ++ctx.stats.sysreg_exits;
          if (const Status sr_st = HandleSysregExit(ctx, exit); !sr_st.IsOk()) {
            SyncStateToContext(ctx);
            return sr_st;
          }
          break;
        }

        case VmExitReason::WFI:
          if (const Status pc_st = vcpu_->AdvancePc(4ULL); !pc_st.IsOk()) {
            SyncStateToContext(ctx);
            return pc_st;
          }
          break;

        case VmExitReason::DEBUG_BREAKPOINT:
          outcome.hit_breakpoint = true;
          SyncStateToContext(ctx);
          return outcome;

        case VmExitReason::DEBUG_WATCHPOINT: {
          RecordWatchpointHit(ctx, exit);
          outcome.hit_watchpoint = true;
          SyncStateToContext(ctx);
          return outcome;
        }

        case VmExitReason::DEBUG_STEP:
          SyncStateToContext(ctx);
          return outcome;

        case VmExitReason::SYSTEM_SHUTDOWN:
          ++ctx.stats.hypercall_exits;
          if (callbacks_.on_poweroff) {
            callbacks_.on_poweroff(0);
          }
          SyncStateToContext(ctx);
          return outcome;

        case VmExitReason::SYSTEM_RESET:
          ++ctx.stats.hypercall_exits;
          if (callbacks_.on_reset) {
            callbacks_.on_reset();
          }
          SyncStateToContext(ctx);
          return outcome;

        case VmExitReason::UNKNOWN: {
          uint64_t pc = 0ULL;
          (void)vcpu_->GetPc(pc);
          SyncStateToContext(ctx);
          return Status::Errorf(ErrorCode::INTERNAL_ERROR,
                                "{}: unhandled VM-exit exception on CPU {} at PC=0x{:016x} "
                                "(ESR/exit=0x{:016x}, FAR=0x{:016x}, IPA=0x{:016x})",
                                HypervisorBackendName(vm_.Backend()), ctx.cpu_id, pc, exit.syndrome,
                                exit.virtual_address, exit.physical_address);
        }
      }
    }

    // Commit any deferred in-kernel MMIO completion (`vcpu->mmio_needed` on KVM)
    // before syncing architectural state to `CpuContext` on safepoint / stop exit.
    (void)vcpu_->FlushPendingMmio();
    SyncStateToContext(ctx);
    return outcome;
  }

  bool StepOne(CpuContext& ctx, const std::unordered_set<Addr>* breakpoints) override {
    if (vcpu_ == nullptr) {
      return false;
    }

    if (ctx_dirty_) {
      SyncStateFromContext(ctx);
      ctx_dirty_ = false;
    }

    const bool suppress_wps = ctx.arch->IsSuppressWatchpointsOnce();
    // Temporarily disable hardware breakpoints during `StepOne` so stepping
    // over an active breakpoint retires the instruction cleanly instead of
    // re-hitting `EC = 0x30` at the same PC forever.
    if (!ApplyDebugConfig(ctx, breakpoints, /*single_step=*/true, /*include_bps=*/false,
                          /*include_wps=*/!suppress_wps)
             .IsOk()) {
      return false;
    }

    bool hit_watchpoint = false;
    for (;;) {
      auto exit_res = vcpu_->Run();
      if (!exit_res.IsOk()) {
        break;
      }

      const VmExit& exit = exit_res.Value();
      ++ctx.stats.vm_exits;

      if (exit.reason == VmExitReason::CANCELED) {
        ++ctx.stats.canceled_exits;
        // `KickAllVcpus()` during `RunAtSafepoint()` may latch a pending cancel
        // on the leader vCPU; keep stepping unless machine shutdown was requested.
        if (callbacks_.should_stop && callbacks_.should_stop()) {
          break;
        }
        continue;
      }

      if (exit.reason == VmExitReason::DEBUG_STEP) {
        break;
      }

      if (exit.reason == VmExitReason::DEBUG_WATCHPOINT) {
        RecordWatchpointHit(ctx, exit);
        hit_watchpoint = true;
        break;
      }

      // Emulating a trapped MMIO, hypercall, sysreg, WFI, or system event
      // retires that single instruction; flush any deferred KVM MMIO commit and
      // finish `StepOne` immediately.
      if (exit.reason == VmExitReason::MMIO) {
        ++ctx.stats.mmio_exits;
        (void)HandleMmioExit(ctx, exit);
        (void)vcpu_->FlushPendingMmio();
        break;
      }
      if (exit.reason == VmExitReason::HYPERCALL) {
        ++ctx.stats.hypercall_exits;
        (void)HandleHypercallExit(ctx, exit);
        break;
      }
      if (exit.reason == VmExitReason::SYSREG) {
        ++ctx.stats.sysreg_exits;
        (void)HandleSysregExit(ctx, exit);
        break;
      }
      if (exit.reason == VmExitReason::WFI) {
        (void)vcpu_->AdvancePc(4ULL);
        break;
      }
      if (exit.reason == VmExitReason::SYSTEM_SHUTDOWN) {
        ++ctx.stats.hypercall_exits;
        if (callbacks_.on_poweroff) {
          callbacks_.on_poweroff(0);
        }
        break;
      }
      if (exit.reason == VmExitReason::SYSTEM_RESET) {
        ++ctx.stats.hypercall_exits;
        if (callbacks_.on_reset) {
          callbacks_.on_reset();
        }
        break;
      }
      break;
    }

    // Always clear hardware single-step before syncing state back to
    // `CpuContext` so GDB sees clean PSTATE.
    (void)ApplyDebugConfig(ctx, breakpoints, /*single_step=*/false, /*include_bps=*/true,
                           /*include_wps=*/true);
    SyncStateToContext(ctx);
    return hit_watchpoint;
  }

  // JIT cache hooks are architectural no-ops under hardware virtualization.
  void InvalidatePhysPage(CpuContext& /*ctx*/, Addr /*page_base*/) override {}
  void FlushAll(CpuContext& /*ctx*/) override {}
  void FlushVaddr(CpuContext& /*ctx*/) override {}
  void FlushNonGlobalVaddr(CpuContext& /*ctx*/) override {}
  void FlushLowHalfNonGlobalVaddr(CpuContext& /*ctx*/) override {}
  void FlushSpecVaddr(CpuContext& /*ctx*/, bool /*user_only*/, bool /*fp_only*/) override {}
  void FlushVaddrPage(CpuContext& /*ctx*/, Addr /*vaddr*/, bool /*napot_active*/,
                      bool /*asid_scoped*/) override {}
  void SyncPriv(CpuContext& /*ctx*/, uint8_t /*priv_bank*/) override {}

 private:
  Status ApplyDebugConfig(CpuContext& ctx, const std::unordered_set<Addr>* breakpoints,
                          bool single_step, bool include_bps, bool include_wps) {
    A64DebugConfig cfg{};
    cfg.trap_debug_reg_accesses = gdb_enabled_;
    cfg.single_step = single_step;

    if (include_bps && breakpoints != nullptr) {
      cfg.breakpoints.reserve(breakpoints->size());
      for (Addr bp : *breakpoints) {
        cfg.breakpoints.push_back(A64HwBreakpoint{.addr = bp, .enabled = true});
      }
    }

    if (include_wps && ctx.arch != nullptr && ctx.arch->Arch() == GuestArch::AARCH64) {
      const auto& a64_cpu = static_cast<const Aarch64Cpu&>(*ctx.arch);
      if (const std::vector<Watchpoint>* wps = a64_cpu.GdbWatchpoints(); wps != nullptr) {
        cfg.watchpoints.reserve(wps->size());
        for (const Watchpoint& wp : *wps) {
          cfg.watchpoints.push_back(A64HwWatchpoint{
              .addr = wp.addr,
              .size = static_cast<uint8_t>(wp.len),
              .read = (wp.type == WatchpointType::READ || wp.type == WatchpointType::ACCESS),
              .write = (wp.type == WatchpointType::WRITE || wp.type == WatchpointType::ACCESS),
              .enabled = true,
          });
        }
      }
    }

    cfg.trap_debug_exceptions = single_step || !cfg.breakpoints.empty() || !cfg.watchpoints.empty();
    return vcpu_->ConfigureDebug(cfg);
  }

  void RecordWatchpointHit(CpuContext& ctx, const VmExit& exit) {
    if (ctx.arch == nullptr || ctx.arch->Arch() != GuestArch::AARCH64) {
      return;
    }
    auto& a64_cpu = static_cast<Aarch64Cpu&>(*ctx.arch);
    a64_cpu.SetLastWatchpointHit(WatchpointHit{
        .type = exit.watchpoint_is_write ? WatchpointType::WRITE : WatchpointType::READ,
        .addr = exit.virtual_address,
    });
  }

  Status HandleMmioExit(CpuContext& ctx, const VmExit& exit) {
    if (exit.mmio_s1ptw) {
      return Status::Errorf(ErrorCode::INTERNAL_ERROR,
                            "{}: Stage-1 page-table walk fault into unmapped IPA 0x{:016x} on "
                            "CPU {}",
                            HypervisorBackendName(vm_.Backend()), exit.physical_address,
                            ctx.cpu_id);
    }

    // Kernel-decoded payload-buffered MMIO path (Linux KVM `KVM_EXIT_MMIO`):
    // the kernel manages `PC += 4`, sign extension, and GPR writeback natively.
    if (exit.mmio_has_data) {
      const uint8_t size = exit.mmio_size;
      if (exit.mmio_is_write) {
        if (!bus_.WritePhys(exit.physical_address, size, exit.mmio_write_data) &&
            opts_.trace_trap && opts_.logger != nullptr) {
          opts_.logger->debug("[{}] unmapped MMIO write ipa=0x{:x} size={} val=0x{:x}",
                              HypervisorBackendName(vm_.Backend()), exit.physical_address, size,
                              exit.mmio_write_data);
        }
        return Status::Ok();
      }

      uint64_t val = 0ULL;
      if (!bus_.ReadPhys(exit.physical_address, size, val)) {
        val = 0ULL;
        if (opts_.trace_trap && opts_.logger != nullptr) {
          opts_.logger->debug("[{}] unmapped MMIO read ipa=0x{:x} size={}",
                              HypervisorBackendName(vm_.Backend()), exit.physical_address, size);
        }
      }
      return vcpu_->CompleteMmioRead(val);
    }

    if (exit.mmio_isv) {
      const uint8_t size = exit.mmio_size;
      const uint8_t reg = exit.mmio_reg;
      if (exit.mmio_is_write) {
        uint64_t val = 0ULL;
        if (reg < 31U) {
          if (const Status st = vcpu_->GetGpr(reg, val); !st.IsOk()) {
            return st;
          }
        }
        if (!bus_.WritePhys(exit.physical_address, size, val) && opts_.trace_trap &&
            opts_.logger != nullptr) {
          opts_.logger->debug("[{}] unmapped MMIO write ipa=0x{:x} size={} val=0x{:x}",
                              HypervisorBackendName(vm_.Backend()), exit.physical_address, size,
                              val);
        }
      } else {
        uint64_t val = 0ULL;
        if (!bus_.ReadPhys(exit.physical_address, size, val)) {
          val = 0ULL;
          if (opts_.trace_trap && opts_.logger != nullptr) {
            opts_.logger->debug("[{}] unmapped MMIO read ipa=0x{:x} size={}",
                                HypervisorBackendName(vm_.Backend()), exit.physical_address, size);
          }
        }
        if (reg < 31U) {
          val = ApplyMmioSignExtend(val, size, exit.mmio_sign_extend, exit.mmio_sf);
          if (const Status st = vcpu_->SetGpr(reg, val); !st.IsOk()) {
            return st;
          }
        }
      }

      return vcpu_->AdvancePc(4ULL);
    }

    // Fallback for `ISV == 0` Data Aborts (e.g., pre/post-index writeback
    // `LDR`/`STR` or `LDP`/`STP` GPR pair accesses targeting MMIO).
    return HandleMmioNonIsvFallback(ctx, exit);
  }

  Status HandleMmioNonIsvFallback(CpuContext& ctx, const VmExit& exit) {
    // Synchronize full architectural state (including `CPSR -> pstate`,
    // `SP_EL0/EL1`, and MMU registers) and bypass stale SoftTLB tags before
    // translating the faulting guest `PC` via `A64Mmu`.
    SyncStateToContext(ctx);
    auto& a64_cpu = static_cast<Aarch64Cpu&>(*ctx.arch);
    a64_cpu.FlushAllTlb(ctx);

    const uint64_t pc = ctx.cpu.pc;
    std::vector<uint8_t> insn_bytes;
    if (!a64_cpu.DebugReadMemory(ctx, pc, 4U, insn_bytes) || insn_bytes.size() != 4U) {
      return Status::Errorf(ErrorCode::INTERNAL_ERROR,
                            "HVF: ISV=0 MMIO fallback failed to fetch instruction at PC=0x{:016x} "
                            "(IPA=0x{:016x})",
                            pc, exit.physical_address);
    }
    uint32_t insn = 0U;
    std::memcpy(&insn, insn_bytes.data(), sizeof(insn));

    auto read_base_or_sp = [&](uint8_t rn) -> uint64_t {
      return (rn == 31U) ? ctx.cpu.gpr[31] : ctx.cpu.gpr[rn];
    };
    auto write_base_or_sp = [&](uint8_t rn, uint64_t val) {
      if (rn == 31U) {
        ctx.cpu.gpr[31] = val;
      } else {
        ctx.cpu.gpr[rn] = val;
      }
    };

    // 1. Scalar Load/Store Register (unscaled, post-index, pre-index, unsigned imm):
    //    bits[29:27] == 0b111, bit[26] == 0 (non-SIMD).
    if (((insn >> 27) & 0x7U) == 0x7U && ((insn >> 26) & 1U) == 0U && ((insn >> 24) & 0x3U) <= 1U) {
      const uint32_t sz_bits = (insn >> 30) & 0x3U;
      const uint32_t opc = (insn >> 22) & 0x3U;
      const uint8_t rt = static_cast<uint8_t>(insn & 0x1FU);
      const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
      const uint8_t size = static_cast<uint8_t>(1U << sz_bits);
      const bool is_write = (opc == 0U);
      const bool sign_ext = (opc >= 2U);
      const bool sf = (sz_bits == 3U) || (opc == 2U);

      const bool is_unsigned_imm = ((insn >> 24) & 1U) != 0U;
      const uint32_t idx_mode = (insn >> 10) & 0x3U;
      const int64_t imm9 = SignExtendImm((insn >> 12) & 0x1FFU, 9U);

      if (is_write) {
        const uint64_t val = (rt < 31U) ? ctx.cpu.gpr[rt] : 0ULL;
        (void)bus_.WritePhys(exit.physical_address, size, val);
      } else {
        uint64_t val = 0ULL;
        if (!bus_.ReadPhys(exit.physical_address, size, val)) {
          val = 0ULL;
        }
        if (rt < 31U) {
          ctx.cpu.gpr[rt] = ApplyMmioSignExtend(val, size, sign_ext, sf);
        }
      }

      if (!is_unsigned_imm && (idx_mode == 1U || idx_mode == 3U)) {
        write_base_or_sp(rn, read_base_or_sp(rn) + static_cast<uint64_t>(imm9));
      }

      ctx.cpu.pc = pc + 4ULL;
      ctx.cpu.next_pc = ctx.cpu.pc;
      SyncStateFromContext(ctx);
      return Status::Ok();
    }

    // 2. Scalar Load/Store Pair (`LDP`/`STP` non-SIMD, bits[29:26] == 0b1010):
    if (((insn >> 26) & 0xFU) == 0xAU) {
      const uint32_t opc = (insn >> 30) & 0x3U;
      const bool is_load = ((insn >> 22) & 1U) != 0U;
      const uint8_t rt1 = static_cast<uint8_t>(insn & 0x1FU);
      const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
      const uint8_t rt2 = static_cast<uint8_t>((insn >> 10) & 0x1FU);
      const uint8_t size = (opc == 2U) ? 8U : 4U;
      const bool sign_ext_32 = (opc == 1U);
      const uint32_t mode = (insn >> 23) & 0x7U;  // 1=post, 2=signed, 3=pre
      const int64_t imm7 = SignExtendImm((insn >> 15) & 0x7FU, 7U) * static_cast<int64_t>(size);

      if (is_load) {
        uint64_t v1 = 0ULL;
        uint64_t v2 = 0ULL;
        if (!bus_.ReadPhys(exit.physical_address, size, v1)) {
          v1 = 0ULL;
        }
        if (!bus_.ReadPhys(exit.physical_address + size, size, v2)) {
          v2 = 0ULL;
        }
        if (rt1 < 31U) {
          ctx.cpu.gpr[rt1] = ApplyMmioSignExtend(v1, size, sign_ext_32, /*sf=*/true);
        }
        if (rt2 < 31U) {
          ctx.cpu.gpr[rt2] = ApplyMmioSignExtend(v2, size, sign_ext_32, /*sf=*/true);
        }
      } else {
        const uint64_t v1 = (rt1 < 31U) ? ctx.cpu.gpr[rt1] : 0ULL;
        const uint64_t v2 = (rt2 < 31U) ? ctx.cpu.gpr[rt2] : 0ULL;
        (void)bus_.WritePhys(exit.physical_address, size, v1);
        (void)bus_.WritePhys(exit.physical_address + size, size, v2);
      }

      if (mode == 1U || mode == 3U) {
        write_base_or_sp(rn, read_base_or_sp(rn) + static_cast<uint64_t>(imm7));
      }

      ctx.cpu.pc = pc + 4ULL;
      ctx.cpu.next_pc = ctx.cpu.pc;
      SyncStateFromContext(ctx);
      return Status::Ok();
    }

    return Status::Errorf(ErrorCode::INTERNAL_ERROR,
                          "HVF: unsupported ISV=0 MMIO instruction 0x{:08x} at PC=0x{:016x} "
                          "(IPA=0x{:016x}, ESR=0x{:016x})",
                          insn, pc, exit.physical_address, exit.syndrome);
  }

  Status HandleHypercallExit(CpuContext& ctx, const VmExit& exit) {
    // Pull SMCCC/PSCI argument registers `X0..X7` into `CpuState`.
    for (uint8_t r = 0U; r < 8U; ++r) {
      if (const Status st = vcpu_->GetGpr(r, ctx.cpu.gpr[r]); !st.IsOk()) {
        return st;
      }
    }

    const bool handled =
        ctx.arch->HandleHypercall(ctx.cpu, exit.hypercall_imm16, exit.hypercall_is_smc);
    if (!handled) {
      ctx.cpu.gpr[0] = static_cast<uint64_t>(int64_t{-1});  // `SMCCC_NOT_SUPPORTED`
    }

    // Under `hv_gic`, `PSCI CPU_SUSPEND` must NOT park in userspace
    // `SmpCoordinator::HandleWfiIdle()` (which polls unused userspace `Gicv3`);
    // treat it as an immediate shallow-standby return.
    ctx.arch->ClearWfiRequested();

    for (uint8_t r = 0U; r < 4U; ++r) {
      if (const Status st = vcpu_->SetGpr(r, ctx.cpu.gpr[r]); !st.IsOk()) {
        return st;
      }
    }

    // CRITICAL ARM64 SEMANTICS: `HVC` (`EC = 0x16`) already saves `HVC_PC + 4`
    // in `ELR_EL2`, whereas trapped `SMC` (`EC = 0x17`) saves `SMC_PC` itself.
    if (exit.hypercall_is_smc) {
      return vcpu_->AdvancePc(4ULL);
    }

    return Status::Ok();
  }

  Status HandleSysregExit(CpuContext& ctx, const VmExit& exit) {
    const uint16_t key = EncodeSysRegKey(exit.sysreg_op0, exit.sysreg_op1, exit.sysreg_crn,
                                         exit.sysreg_crm, exit.sysreg_op2);
    if (exit.sysreg_is_read) {
      uint64_t val = 0ULL;
      if (key == kSysRegOslsrEl1) {
        val = kOslsrUnlocked;
      }
      if (exit.sysreg_rt < 31U) {
        if (const Status st = vcpu_->SetGpr(exit.sysreg_rt, val); !st.IsOk()) {
          return st;
        }
      }
    }

    if (opts_.trace_trap && opts_.logger != nullptr) {
      opts_.logger->debug("[hvf] cpu={} trapped {} S{}_{}_C{}_C{}_{} rt=x{}", ctx.cpu_id,
                          exit.sysreg_is_read ? "MRS" : "MSR", exit.sysreg_op0, exit.sysreg_op1,
                          exit.sysreg_crn, exit.sysreg_crm, exit.sysreg_op2, exit.sysreg_rt);
    }

    return vcpu_->AdvancePc(4ULL);
  }

  HypervisorVm& vm_;
  AddressSpace& bus_;
  std::shared_ptr<AccelStartupBarrier> startup_barrier_;
  ExecutionOptions opts_{};
  ExecutionCallbacks callbacks_{};
  bool gdb_enabled_ = false;
  bool ctx_dirty_ = true;
  std::unique_ptr<HypervisorVcpu> vcpu_;
};

}  // namespace

void AccelStartupBarrier::Reset(uint32_t expected_threads) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  expected_ = expected_threads;
  arrived_ = 0U;
  completed_ = false;
  aborted_ = false;
  finalize_status_ = Status::Ok();
}

Status AccelStartupBarrier::ArriveAndWait(const std::function<Status()>& on_all_arrived) {
  std::unique_lock<std::mutex> lock(mu_);
  if (aborted_) {
    return Status::Error(ErrorCode::IO_ERROR,
                         "AccelStartupBarrier: sibling vCPU initialization failed");
  }

  ++arrived_;
  if (arrived_ >= expected_) {
    // Execute the single post-arrival finalizer (e.g., KVM `VGIC_V3`/`VGIC_ITS`
    // `CTRL_INIT`) on the last arriving thread while siblings remain blocked.
    if (on_all_arrived) {
      finalize_status_ = on_all_arrived();
    }
    completed_ = true;
    cv_.notify_all();
    return finalize_status_;
  }

  cv_.wait(lock, [this]() { return completed_ || aborted_; });
  if (aborted_) {
    return Status::Error(ErrorCode::IO_ERROR,
                         "AccelStartupBarrier: sibling vCPU initialization failed");
  }
  return finalize_status_;
}

void AccelStartupBarrier::Abort() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    aborted_ = true;
  }
  cv_.notify_all();
}

std::unique_ptr<ExecutionEngine> CreateAccelExecutionEngine(
    HypervisorVm& vm, AddressSpace& bus, std::shared_ptr<AccelStartupBarrier> startup_barrier,
    ExecutionOptions opts, ExecutionCallbacks callbacks, bool gdb_enabled) {
  return std::make_unique<AccelExecutionEngine>(vm, bus, std::move(startup_barrier),
                                                std::move(opts), std::move(callbacks), gdb_enabled);
}

}  // namespace prism
