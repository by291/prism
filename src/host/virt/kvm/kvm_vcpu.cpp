// =============================================================================
// host/virt/kvm/kvm_vcpu.cpp — Linux ARM64 `/dev/kvm` Hardware vCPU
// =============================================================================
//
// Implements thread-affine `HypervisorVcpu` on top of Linux ARM64 KVM:
//   - `KVM_CREATE_VCPU` + `mmap(kvm_run)` + `KVM_ARM_PREFERRED_TARGET` +
//     `KVM_ARM_VCPU_INIT` with `KVM_ARM_VCPU_PSCI_0_2` (plus secondary
//     `KVM_ARM_VCPU_POWER_OFF` for CPUs `1..N-1`).
//   - Race-free `KVM_RUN` loop coordinated with `KvmVcpuSlot::kick_pending`
//     and `kvm_run->immediate_exit`, decoding `KVM_EXIT_INTR`, `KVM_EXIT_MMIO`,
//     `KVM_EXIT_ARM_NISV`, `KVM_EXIT_SYSTEM_EVENT`, `KVM_EXIT_DEBUG`, and
//     `KVM_EXIT_SHUTDOWN`.
//   - Deferred in-kernel MMIO commit (`FlushPendingMmio`) ensuring `PC += 4`
//     and read writebacks complete before GDB / safepoint register inspection.
//   - Full architectural register sync (`KVM_GET_ONE_REG` / `KVM_SET_ONE_REG`)
//     with exact `U64` / `U128` / `U32` register-size encodings.
//   - Hardware breakpoints, watchpoints, and single-step (`KVM_SET_GUEST_DEBUG`).
// =============================================================================

#include "host/virt/kvm/kvm_vm.hpp"

#include <asm/kvm.h>
#include <linux/kvm.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string_view>

#include <fmt/format.h>

namespace prism {
namespace {

// AArch64 `CPSR` / `PSTATE` boot value: `EL1h` (`M[3:0] = 0b0101`) with `DAIF` masked.
constexpr uint64_t kCpsrBootEl1h = 0x3C5ULL;

// `SCTLR_EL1` bits cleared on architectural EL1h boot reset while preserving
// kernel RES1 bits: M(0), A(1), C(2), SA(3), SA0(4), I(12), WXN(19), E0E(24), EE(25).
constexpr uint64_t kSctlrResetClearMask = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) | (1ULL << 3) |
                                          (1ULL << 4) | (1ULL << 12) | (1ULL << 19) | (1ULL << 24) |
                                          (1ULL << 25);

// `CPACR_EL1.FPEN = 0b11` (untrapped FP/SIMD at EL0/EL1).
constexpr uint64_t kCpacrFpenAll = 3ULL << 20;

// Maximum architectural hardware breakpoint and watchpoint slots in `kvm_guest_debug_arch`.
constexpr uint32_t kMaxArchDebugSlots = KVM_ARM_MAX_DBG_REGS;

// Formats a Linux `errno` failure from a KVM vCPU `ioctl`.
Status MakeKvmVcpuError(std::string_view op, int err_num) {
  return Status::Errorf(ErrorCode::IO_ERROR, "KVM: {} failed (errno={}: {})", op, err_num,
                        std::strerror(err_num));
}

// Encodes a 64-bit `KVM_REG_ARM_CORE` register ID from `struct kvm_regs` word offset.
constexpr uint64_t CoreReg64(uint64_t core_offset) noexcept {
  return KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE | core_offset;
}

// Encodes a 32-bit `KVM_REG_ARM_CORE` register ID (`fpcr`, `fpsr`).
constexpr uint64_t CoreReg32(uint64_t core_offset) noexcept {
  return KVM_REG_ARM64 | KVM_REG_SIZE_U32 | KVM_REG_ARM_CORE | core_offset;
}

// Encodes a 128-bit `KVM_REG_ARM_CORE` SIMD register ID (`fp_regs.vregs[i]`).
constexpr uint64_t CoreReg128(uint64_t core_offset) noexcept {
  return KVM_REG_ARM64 | KVM_REG_SIZE_U128 | KVM_REG_ARM_CORE | core_offset;
}

// Encodes a 64-bit `KVM_REG_ARM64_SYSREG` register ID from `(op0, op1, crn, crm, op2)`.
constexpr uint64_t SysReg64(uint64_t op0, uint64_t op1, uint64_t crn, uint64_t crm,
                            uint64_t op2) noexcept {
  return KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM64_SYSREG |
         ((op0 << KVM_REG_ARM64_SYSREG_OP0_SHIFT) & KVM_REG_ARM64_SYSREG_OP0_MASK) |
         ((op1 << KVM_REG_ARM64_SYSREG_OP1_SHIFT) & KVM_REG_ARM64_SYSREG_OP1_MASK) |
         ((crn << KVM_REG_ARM64_SYSREG_CRN_SHIFT) & KVM_REG_ARM64_SYSREG_CRN_MASK) |
         ((crm << KVM_REG_ARM64_SYSREG_CRM_SHIFT) & KVM_REG_ARM64_SYSREG_CRM_MASK) |
         ((op2 << KVM_REG_ARM64_SYSREG_OP2_SHIFT) & KVM_REG_ARM64_SYSREG_OP2_MASK);
}

// Precomputed `KVM_REG_ARM64_SYSREG` IDs for EL1/EL0 architectural registers.
constexpr uint64_t kRegSctlrEl1 = SysReg64(3, 0, 1, 0, 0);
constexpr uint64_t kRegTtbr0El1 = SysReg64(3, 0, 2, 0, 0);
constexpr uint64_t kRegTtbr1El1 = SysReg64(3, 0, 2, 0, 1);
constexpr uint64_t kRegTcrEl1 = SysReg64(3, 0, 2, 0, 2);
constexpr uint64_t kRegMairEl1 = SysReg64(3, 0, 10, 2, 0);
constexpr uint64_t kRegVbarEl1 = SysReg64(3, 0, 12, 0, 0);
constexpr uint64_t kRegEsrEl1 = SysReg64(3, 0, 5, 2, 0);
constexpr uint64_t kRegFarEl1 = SysReg64(3, 0, 6, 0, 0);
constexpr uint64_t kRegParEl1 = SysReg64(3, 0, 7, 4, 0);
constexpr uint64_t kRegTpidrEl0 = SysReg64(3, 3, 13, 0, 2);
constexpr uint64_t kRegTpidrroEl0 = SysReg64(3, 3, 13, 0, 3);
constexpr uint64_t kRegTpidrEl1 = SysReg64(3, 0, 13, 0, 4);
constexpr uint64_t kRegCpacrEl1 = SysReg64(3, 0, 1, 0, 2);
constexpr uint64_t kRegCntkctlEl1 = SysReg64(3, 0, 14, 1, 0);
constexpr uint64_t kRegContextidrEl1 = SysReg64(3, 0, 13, 0, 1);
constexpr uint64_t kRegMpidrEl1 = SysReg64(3, 0, 0, 0, 5);
constexpr uint64_t kRegCntvCtlEl0 = SysReg64(3, 3, 14, 3, 1);
constexpr uint64_t kRegCntvCvalEl0 = SysReg64(3, 3, 14, 3, 2);
constexpr uint64_t kRegCntpCtlEl0 = SysReg64(3, 3, 14, 2, 1);
constexpr uint64_t kRegCntpCvalEl0 = SysReg64(3, 3, 14, 2, 2);

// Concrete thread-affine Linux ARM64 `HypervisorVcpu`.
class KvmVcpu final : public HypervisorVcpu {
 public:
  KvmVcpu(KvmVcpuRegistry& registry, KvmVcpuSlot* slot, uint32_t cpu_id, int vcpu_fd,
          struct kvm_run* run, size_t mmap_size, uint32_t hw_breakpoints, uint32_t hw_watchpoints,
          uint64_t default_sctlr_el1)
      : registry_(registry),
        slot_(slot),
        cpu_id_(cpu_id),
        vcpu_fd_(vcpu_fd),
        run_(run),
        mmap_size_(mmap_size),
        hw_breakpoints_(std::min<uint32_t>(hw_breakpoints, kMaxArchDebugSlots)),
        hw_watchpoints_(std::min<uint32_t>(hw_watchpoints, kMaxArchDebugSlots)),
        default_sctlr_el1_(default_sctlr_el1) {}

  ~KvmVcpu() override {
    // Deregister before unmapping `kvm_run*` and closing `vcpu_fd_` so no
    // concurrent `KickVcpu` / `KickAllVcpus` can observe dangling state.
    registry_.DeregisterVcpuSlot(cpu_id_, vcpu_fd_);
    if (run_ != nullptr && run_ != MAP_FAILED) {
      (void)::munmap(run_, mmap_size_);
      run_ = nullptr;
    }
    if (vcpu_fd_ >= 0) {
      (void)::close(vcpu_fd_);
      vcpu_fd_ = -1;
    }
  }

  uint32_t CpuId() const noexcept override { return cpu_id_; }

  Result<VmExit> Run() override {
    // If an asynchronous kick arrived before entering `KVM_RUN`, return
    // `CANCELED` immediately — unless an MMIO completion is still pending in
    // the kernel, in which case we let `FlushPendingMmio()` or `KVM_RUN` with
    // `immediate_exit = 1` commit `vcpu->mmio_needed` first.
    if (slot_->kick_pending.exchange(false, std::memory_order_seq_cst)) {
      if (mmio_pending_) {
        if (const Status st = FlushPendingMmio(); !st.IsOk()) {
          return st;
        }
      }
      run_->immediate_exit = 0U;
      return VmExit{.reason = VmExitReason::CANCELED};
    }

    const int rc = ::ioctl(vcpu_fd_, KVM_RUN, 0);
    const int saved_errno = errno;

    // Entering `KVM_RUN` always executes `kvm_handle_mmio_return()` first,
    // clearing any previously pending MMIO state in-kernel.
    mmio_pending_ = false;
    last_mmio_read_len_ = 0U;
    run_->immediate_exit = 0U;
    slot_->kick_pending.store(false, std::memory_order_release);

    if (rc < 0) {
      if (saved_errno == EINTR || saved_errno == EAGAIN) {
        return VmExit{.reason = VmExitReason::CANCELED};
      }
      return MakeKvmVcpuError("KVM_RUN", saved_errno);
    }

    return DecodeKvmExit(*run_);
  }

  Status CompleteMmioRead(uint64_t val) override {
    if (!mmio_pending_ || last_mmio_read_len_ == 0U || last_mmio_read_len_ > 8U) {
      return Status::Ok();
    }

    std::memcpy(run_->mmio.data, &val, last_mmio_read_len_);
    return Status::Ok();
  }

  Status FlushPendingMmio() override {
    if (!mmio_pending_) {
      return Status::Ok();
    }

    // Linux ARM64 KVM commits `vcpu->mmio_needed` (read writeback and `PC += 4`
    // for both reads and writes) inside `kvm_handle_mmio_return()` at the start
    // of the next `KVM_RUN`. Setting `immediate_exit = 1` executes that commit
    // and returns `-EINTR` immediately without re-entering guest execution.
    // Critically, do NOT clear `slot_->kick_pending` so any concurrent async
    // kick remains latched for the next `Run()`.
    run_->immediate_exit = 1U;
    const int rc = ::ioctl(vcpu_fd_, KVM_RUN, 0);
    const int saved_errno = errno;
    run_->immediate_exit = 0U;
    mmio_pending_ = false;
    last_mmio_read_len_ = 0U;

    if (rc < 0 && saved_errno != EINTR && saved_errno != EAGAIN) {
      return MakeKvmVcpuError("KVM_RUN(FlushPendingMmio)", saved_errno);
    }
    return Status::Ok();
  }

  Result<bool> IsStopped() const override {
    struct kvm_mp_state mp{};
    if (::ioctl(vcpu_fd_, KVM_GET_MP_STATE, &mp) < 0) {
      return MakeKvmVcpuError("KVM_GET_MP_STATE", errno);
    }
    return mp.mp_state == KVM_MP_STATE_STOPPED;
  }

  Status GetGpr(uint8_t reg, uint64_t& val_out) const override {
    if (reg >= 31U) {
      val_out = 0ULL;
      return Status::Ok();
    }
    const uint64_t reg_id = CoreReg64(KVM_REG_ARM_CORE_REG(regs.regs[0]) + (2ULL * reg));
    return GetOneReg64(reg_id, val_out, "GetGpr");
  }

  Status SetGpr(uint8_t reg, uint64_t val) override {
    if (reg >= 31U) {
      return Status::Ok();
    }
    const uint64_t reg_id = CoreReg64(KVM_REG_ARM_CORE_REG(regs.regs[0]) + (2ULL * reg));
    return SetOneReg64(reg_id, val, "SetGpr");
  }

  Status GetPc(uint64_t& pc_out) const override {
    return GetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(regs.pc)), pc_out, "GetPc");
  }

  Status SetPc(uint64_t pc) override {
    return SetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(regs.pc)), pc, "SetPc");
  }

  Status AdvancePc(uint64_t delta) override {
    uint64_t pc = 0ULL;
    if (const Status st = GetPc(pc); !st.IsOk()) {
      return st;
    }
    return SetPc(pc + delta);
  }

  Status GetCoreRegs(A64VcpuCoreRegs& out) const override {
    for (uint8_t i = 0U; i < 31U; ++i) {
      if (const Status st = GetGpr(i, out.x[i]); !st.IsOk()) {
        return st;
      }
    }

    if (const Status st = GetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(regs.sp)), out.sp_el0,
                                      "GetCoreRegs(SP_EL0)");
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            GetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(sp_el1)), out.sp_el1, "GetCoreRegs(SP_EL1)");
        !st.IsOk()) {
      return st;
    }
    if (const Status st = GetPc(out.pc); !st.IsOk()) {
      return st;
    }
    if (const Status st = GetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(regs.pstate)), out.cpsr,
                                      "GetCoreRegs(PSTATE)");
        !st.IsOk()) {
      return st;
    }

    uint32_t fpcr = 0U;
    uint32_t fpsr = 0U;
    if (const Status st =
            GetOneReg32(CoreReg32(KVM_REG_ARM_CORE_REG(fp_regs.fpcr)), fpcr, "GetCoreRegs(FPCR)");
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            GetOneReg32(CoreReg32(KVM_REG_ARM_CORE_REG(fp_regs.fpsr)), fpsr, "GetCoreRegs(FPSR)");
        !st.IsOk()) {
      return st;
    }
    out.fpcr = fpcr;
    out.fpsr = fpsr;

    for (uint32_t i = 0U; i < 32U; ++i) {
      const uint64_t q_id = CoreReg128(KVM_REG_ARM_CORE_REG(fp_regs.vregs[0]) + (4ULL * i));
      if (const Status st = GetOneReg128(q_id, out.q[i], "GetCoreRegs(Q)"); !st.IsOk()) {
        return st;
      }
    }

    return Status::Ok();
  }

  Status SetCoreRegs(const A64VcpuCoreRegs& regs) override {
    for (uint8_t i = 0U; i < 31U; ++i) {
      if (const Status st = SetGpr(i, regs.x[i]); !st.IsOk()) {
        return st;
      }
    }

    if (const Status st = SetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(regs.sp)), regs.sp_el0,
                                      "SetCoreRegs(SP_EL0)");
        !st.IsOk()) {
      return st;
    }
    if (const Status st = SetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(sp_el1)), regs.sp_el1,
                                      "SetCoreRegs(SP_EL1)");
        !st.IsOk()) {
      return st;
    }
    if (const Status st = SetPc(regs.pc); !st.IsOk()) {
      return st;
    }
    if (const Status st = SetOneReg64(CoreReg64(KVM_REG_ARM_CORE_REG(regs.pstate)), regs.cpsr,
                                      "SetCoreRegs(PSTATE)");
        !st.IsOk()) {
      return st;
    }

    if (const Status st = SetOneReg32(CoreReg32(KVM_REG_ARM_CORE_REG(fp_regs.fpcr)),
                                      static_cast<uint32_t>(regs.fpcr), "SetCoreRegs(FPCR)");
        !st.IsOk()) {
      return st;
    }
    if (const Status st = SetOneReg32(CoreReg32(KVM_REG_ARM_CORE_REG(fp_regs.fpsr)),
                                      static_cast<uint32_t>(regs.fpsr), "SetCoreRegs(FPSR)");
        !st.IsOk()) {
      return st;
    }

    for (uint32_t i = 0U; i < 32U; ++i) {
      const uint64_t q_id = CoreReg128(KVM_REG_ARM_CORE_REG(fp_regs.vregs[0]) + (4ULL * i));
      if (const Status st = SetOneReg128(q_id, regs.q[i], "SetCoreRegs(Q)"); !st.IsOk()) {
        return st;
      }
    }

    return Status::Ok();
  }

  Status GetSysRegs(A64VcpuSysRegs& out) const override {
    const std::array<std::pair<uint64_t, uint64_t*>, 18> required_regs = {{
        {kRegSctlrEl1, &out.sctlr_el1},
        {kRegTtbr0El1, &out.ttbr0_el1},
        {kRegTtbr1El1, &out.ttbr1_el1},
        {kRegTcrEl1, &out.tcr_el1},
        {kRegMairEl1, &out.mair_el1},
        {kRegVbarEl1, &out.vbar_el1},
        {CoreReg64(KVM_REG_ARM_CORE_REG(elr_el1)), &out.elr_el1},
        {CoreReg64(KVM_REG_ARM_CORE_REG(spsr[KVM_SPSR_EL1])), &out.spsr_el1},
        {kRegEsrEl1, &out.esr_el1},
        {kRegFarEl1, &out.far_el1},
        {kRegParEl1, &out.par_el1},
        {kRegTpidrEl0, &out.tpidr_el0},
        {kRegTpidrroEl0, &out.tpidrro_el0},
        {kRegTpidrEl1, &out.tpidr_el1},
        {kRegCpacrEl1, &out.cpacr_el1},
        {kRegCntkctlEl1, &out.cntkctl_el1},
        {kRegContextidrEl1, &out.contextidr_el1},
        {kRegMpidrEl1, &out.mpidr_el1},
    }};

    for (const auto& [reg_id, dst] : required_regs) {
      if (const Status st = GetOneReg64(reg_id, *dst, "GetSysRegs"); !st.IsOk()) {
        return st;
      }
    }

    // Generic Timer registers are exposed on all modern ARM64 KVM kernels;
    // tolerate `ENOENT` defensively on older kernels.
    (void)GetOneReg64Optional(kRegCntvCtlEl0, out.cntv_ctl_el0);
    (void)GetOneReg64Optional(kRegCntvCvalEl0, out.cntv_cval_el0);
    (void)GetOneReg64Optional(kRegCntpCtlEl0, out.cntp_ctl_el0);
    (void)GetOneReg64Optional(kRegCntpCvalEl0, out.cntp_cval_el0);
    return Status::Ok();
  }

  Status SetSysRegs(const A64VcpuSysRegs& regs) override {
    // Note: `MPIDR_EL1` is managed by KVM from `vcpu_id` and is read-only once
    // vGICv3 is initialized, so it is intentionally omitted here.
    const std::array<std::pair<uint64_t, uint64_t>, 17> writable_regs = {{
        {kRegSctlrEl1, regs.sctlr_el1},
        {kRegTtbr0El1, regs.ttbr0_el1},
        {kRegTtbr1El1, regs.ttbr1_el1},
        {kRegTcrEl1, regs.tcr_el1},
        {kRegMairEl1, regs.mair_el1},
        {kRegVbarEl1, regs.vbar_el1},
        {CoreReg64(KVM_REG_ARM_CORE_REG(elr_el1)), regs.elr_el1},
        {CoreReg64(KVM_REG_ARM_CORE_REG(spsr[KVM_SPSR_EL1])), regs.spsr_el1},
        {kRegEsrEl1, regs.esr_el1},
        {kRegFarEl1, regs.far_el1},
        {kRegParEl1, regs.par_el1},
        {kRegTpidrEl0, regs.tpidr_el0},
        {kRegTpidrroEl0, regs.tpidrro_el0},
        {kRegTpidrEl1, regs.tpidr_el1},
        {kRegCpacrEl1, regs.cpacr_el1},
        {kRegCntkctlEl1, regs.cntkctl_el1},
        {kRegContextidrEl1, regs.contextidr_el1},
    }};

    for (const auto& [reg_id, val] : writable_regs) {
      if (const Status st = SetOneReg64(reg_id, val, "SetSysRegs"); !st.IsOk()) {
        return st;
      }
    }

    (void)SetOneReg64Optional(kRegCntvCtlEl0, regs.cntv_ctl_el0);
    (void)SetOneReg64Optional(kRegCntvCvalEl0, regs.cntv_cval_el0);
    (void)SetOneReg64Optional(kRegCntpCtlEl0, regs.cntp_ctl_el0);
    (void)SetOneReg64Optional(kRegCntpCvalEl0, regs.cntp_cval_el0);
    return Status::Ok();
  }

  Status ConfigureDebug(const A64DebugConfig& cfg) override {
    struct kvm_guest_debug dbg{};

    uint32_t active_bps = 0U;
    for (const A64HwBreakpoint& bp : cfg.breakpoints) {
      if (!bp.enabled) {
        continue;
      }
      if (active_bps >= hw_breakpoints_) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "KVM: hardware breakpoint capacity ({}) exceeded", hw_breakpoints_);
      }
      // `DBGBCR`: `BAS = 0b1111` (4-byte A64 instruction), `PMC = 0b11`
      // (EL0 + EL1), `E = 1`.
      dbg.arch.dbg_bvr[active_bps] = bp.addr & ~uint64_t{3};
      dbg.arch.dbg_bcr[active_bps] = (0xFULL << 5) | (0x3ULL << 1) | 1ULL;
      ++active_bps;
    }

    uint32_t active_wps = 0U;
    for (const A64HwWatchpoint& wp : cfg.watchpoints) {
      if (!wp.enabled) {
        continue;
      }
      if (active_wps >= hw_watchpoints_) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "KVM: hardware watchpoint capacity ({}) exceeded", hw_watchpoints_);
      }
      if (wp.size != 1U && wp.size != 2U && wp.size != 4U && wp.size != 8U) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "KVM: unsupported hardware watchpoint size {}", wp.size);
      }
      const uint32_t byte_off = static_cast<uint32_t>(wp.addr & 7ULL);
      if (byte_off + wp.size > 8U) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "KVM: hardware watchpoint 0x{:x}+{} crosses 8-byte boundary", wp.addr,
                              wp.size);
      }
      const uint64_t lsc = (wp.write ? 2ULL : 0ULL) | (wp.read ? 1ULL : 0ULL);
      if (lsc == 0ULL) {
        continue;
      }

      const uint64_t bas = ((1ULL << wp.size) - 1ULL) << byte_off;
      // `DBGWCR`: `BAS` byte mask within 8-byte `DBGWVR`, `LSC[1:0]` load/store
      // control, `PAC = 0b11` (EL0 + EL1), `E = 1`.
      dbg.arch.dbg_wvr[active_wps] = wp.addr & ~uint64_t{7};
      dbg.arch.dbg_wcr[active_wps] = (bas << 5) | (lsc << 3) | (0x3ULL << 1) | 1ULL;
      ++active_wps;
    }

    if (cfg.single_step || active_bps > 0U || active_wps > 0U) {
      dbg.control = KVM_GUESTDBG_ENABLE;
      if (cfg.single_step) {
        dbg.control |= KVM_GUESTDBG_SINGLESTEP;
      }
      if (active_bps > 0U || active_wps > 0U) {
        dbg.control |= KVM_GUESTDBG_USE_HW;
      }
    }

    if (::ioctl(vcpu_fd_, KVM_SET_GUEST_DEBUG, &dbg) < 0) {
      return MakeKvmVcpuError("KVM_SET_GUEST_DEBUG", errno);
    }
    return Status::Ok();
  }

  Status ResetToBoot(uint64_t entry_pc, uint64_t x0_arg) override {
    A64VcpuCoreRegs core{};
    core.x[0] = x0_arg;
    core.pc = entry_pc;
    core.cpsr = kCpsrBootEl1h;
    if (const Status st = SetCoreRegs(core); !st.IsOk()) {
      return st;
    }

    A64VcpuSysRegs sys{};
    sys.sctlr_el1 = default_sctlr_el1_ & ~kSctlrResetClearMask;
    sys.cpacr_el1 = kCpacrFpenAll;
    if (const Status st = SetSysRegs(sys); !st.IsOk()) {
      return st;
    }

    // CPU 0 starts `RUNNABLE`; secondary CPUs `1..N-1` start `STOPPED` so KVM's
    // in-kernel PSCI 0.2/1.x wakes them natively on `PSCI CPU_ON`.
    struct kvm_mp_state mp{};
    mp.mp_state = (cpu_id_ == 0U) ? KVM_MP_STATE_RUNNABLE : KVM_MP_STATE_STOPPED;
    if (::ioctl(vcpu_fd_, KVM_SET_MP_STATE, &mp) < 0) {
      return MakeKvmVcpuError("KVM_SET_MP_STATE", errno);
    }

    mmio_pending_ = false;
    last_mmio_read_len_ = 0U;
    return Status::Ok();
  }

 private:
  VmExit DecodeKvmExit(const struct kvm_run& raw) noexcept {
    VmExit out{};
    switch (raw.exit_reason) {
      case KVM_EXIT_INTR:
        out.reason = VmExitReason::CANCELED;
        return out;

      case KVM_EXIT_MMIO: {
        out.reason = VmExitReason::MMIO;
        out.mmio_has_data = true;
        out.physical_address = raw.mmio.phys_addr;
        out.mmio_is_write = (raw.mmio.is_write != 0U);
        out.mmio_size = static_cast<uint8_t>(std::min<uint32_t>(raw.mmio.len, 8U));
        if (out.mmio_is_write && out.mmio_size > 0U) {
          uint64_t write_val = 0ULL;
          std::memcpy(&write_val, raw.mmio.data, out.mmio_size);
          out.mmio_write_data = write_val;
        } else {
          last_mmio_read_len_ = out.mmio_size;
        }
        mmio_pending_ = true;
        return out;
      }

#ifdef KVM_EXIT_ARM_NISV
      case KVM_EXIT_ARM_NISV:
        // Non-ISV MMIO fault forwarded by `KVM_CAP_ARM_NISV_TO_USER`: route into
        // `AccelExecutionEngine::HandleMmioNonIsvFallback` (`mmio_has_data=false`).
        out.reason = VmExitReason::MMIO;
        out.mmio_has_data = false;
        out.mmio_isv = false;
        out.syndrome = raw.arm_nisv.esr_iss;
        out.physical_address = raw.arm_nisv.fault_ipa;
        return out;
#endif

      case KVM_EXIT_SYSTEM_EVENT:
        if (raw.system_event.type == KVM_SYSTEM_EVENT_SHUTDOWN) {
          out.reason = VmExitReason::SYSTEM_SHUTDOWN;
          return out;
        }
        if (raw.system_event.type == KVM_SYSTEM_EVENT_RESET) {
          out.reason = VmExitReason::SYSTEM_RESET;
          return out;
        }
        out.reason = VmExitReason::UNKNOWN;
        out.syndrome = raw.system_event.type;
        return out;

      case KVM_EXIT_SHUTDOWN:
        out.reason = VmExitReason::SYSTEM_SHUTDOWN;
        return out;

      case KVM_EXIT_DEBUG: {
        const uint64_t esr = static_cast<uint64_t>(raw.debug.arch.hsr);
        const uint32_t ec = static_cast<uint32_t>((esr >> 26) & 0x3FULL);
        const uint32_t iss = static_cast<uint32_t>(esr & 0x01FF'FFFFULL);
        out.syndrome = esr;
        out.virtual_address = raw.debug.arch.far;

        switch (ec) {
          case 0x30U:  // Breakpoint from lower EL
          case 0x31U:  // Breakpoint from same EL
          case 0x3CU:  // Software `BRK`
            out.reason = VmExitReason::DEBUG_BREAKPOINT;
            return out;

          case 0x32U:  // Software Step from lower EL
          case 0x33U:  // Software Step from same EL
            out.reason = VmExitReason::DEBUG_STEP;
            return out;

          case 0x34U:  // Watchpoint from lower EL
          case 0x35U:  // Watchpoint from same EL
            out.reason = VmExitReason::DEBUG_WATCHPOINT;
            out.watchpoint_is_write = ((iss >> 6) & 1U) != 0U;
            return out;

          default:
            out.reason = VmExitReason::UNKNOWN;
            return out;
        }
      }

      default:
        out.reason = VmExitReason::UNKNOWN;
        out.syndrome = raw.exit_reason;
        return out;
    }
  }

  Status GetOneReg64(uint64_t reg_id, uint64_t& val_out, std::string_view op) const {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(&val_out);
    if (::ioctl(vcpu_fd_, KVM_GET_ONE_REG, &reg) < 0) {
      return MakeKvmVcpuError(op, errno);
    }
    return Status::Ok();
  }

  Status SetOneReg64(uint64_t reg_id, uint64_t val, std::string_view op) {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(&val);
    if (::ioctl(vcpu_fd_, KVM_SET_ONE_REG, &reg) < 0) {
      return MakeKvmVcpuError(op, errno);
    }
    return Status::Ok();
  }

  bool GetOneReg64Optional(uint64_t reg_id, uint64_t& val_out) const noexcept {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(&val_out);
    if (::ioctl(vcpu_fd_, KVM_GET_ONE_REG, &reg) < 0) {
      val_out = 0ULL;
      return false;
    }
    return true;
  }

  bool SetOneReg64Optional(uint64_t reg_id, uint64_t val) noexcept {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(&val);
    return ::ioctl(vcpu_fd_, KVM_SET_ONE_REG, &reg) == 0;
  }

  Status GetOneReg32(uint64_t reg_id, uint32_t& val_out, std::string_view op) const {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(&val_out);
    if (::ioctl(vcpu_fd_, KVM_GET_ONE_REG, &reg) < 0) {
      return MakeKvmVcpuError(op, errno);
    }
    return Status::Ok();
  }

  Status SetOneReg32(uint64_t reg_id, uint32_t val, std::string_view op) {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(&val);
    if (::ioctl(vcpu_fd_, KVM_SET_ONE_REG, &reg) < 0) {
      return MakeKvmVcpuError(op, errno);
    }
    return Status::Ok();
  }

  Status GetOneReg128(uint64_t reg_id, std::array<uint64_t, 2>& val_out,
                      std::string_view op) const {
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(val_out.data());
    if (::ioctl(vcpu_fd_, KVM_GET_ONE_REG, &reg) < 0) {
      return MakeKvmVcpuError(op, errno);
    }
    return Status::Ok();
  }

  Status SetOneReg128(uint64_t reg_id, const std::array<uint64_t, 2>& val, std::string_view op) {
    std::array<uint64_t, 2> tmp = val;
    struct kvm_one_reg reg{};
    reg.id = reg_id;
    reg.addr = reinterpret_cast<uint64_t>(tmp.data());
    if (::ioctl(vcpu_fd_, KVM_SET_ONE_REG, &reg) < 0) {
      return MakeKvmVcpuError(op, errno);
    }
    return Status::Ok();
  }

  KvmVcpuRegistry& registry_;
  KvmVcpuSlot* slot_ = nullptr;
  uint32_t cpu_id_ = 0U;
  int vcpu_fd_ = -1;
  struct kvm_run* run_ = nullptr;
  size_t mmap_size_ = 0U;
  uint32_t hw_breakpoints_ = 0U;
  uint32_t hw_watchpoints_ = 0U;
  uint64_t default_sctlr_el1_ = 0ULL;
  bool mmio_pending_ = false;
  uint8_t last_mmio_read_len_ = 0U;
};

}  // namespace

Result<std::unique_ptr<HypervisorVcpu>> CreateKvmVcpu(KvmVcpuRegistry& registry, int vm_fd,
                                                      size_t vcpu_mmap_size, uint32_t cpu_id,
                                                      const HypervisorCapabilities& caps) {
  const int vcpu_fd = ::ioctl(vm_fd, KVM_CREATE_VCPU, static_cast<unsigned long>(cpu_id));
  if (vcpu_fd < 0) {
    return MakeKvmVcpuError("KVM_CREATE_VCPU", errno);
  }

  void* const mapped =
      ::mmap(nullptr, vcpu_mmap_size, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu_fd, 0);
  if (mapped == MAP_FAILED) {
    const int err = errno;
    (void)::close(vcpu_fd);
    return MakeKvmVcpuError("mmap(kvm_run)", err);
  }

  struct kvm_vcpu_init init{};
  if (::ioctl(vm_fd, KVM_ARM_PREFERRED_TARGET, &init) < 0) {
    const int err = errno;
    (void)::munmap(mapped, vcpu_mmap_size);
    (void)::close(vcpu_fd);
    return MakeKvmVcpuError("KVM_ARM_PREFERRED_TARGET", err);
  }

  init.features[0] |= (1U << KVM_ARM_VCPU_PSCI_0_2);
  if (cpu_id > 0U) {
    init.features[0] |= (1U << KVM_ARM_VCPU_POWER_OFF);
  }

  if (::ioctl(vcpu_fd, KVM_ARM_VCPU_INIT, &init) < 0) {
    const int err = errno;
    (void)::munmap(mapped, vcpu_mmap_size);
    (void)::close(vcpu_fd);
    return MakeKvmVcpuError("KVM_ARM_VCPU_INIT", err);
  }

  // Capture hardware default `SCTLR_EL1` so `ResetToBoot()` preserves all
  // kernel/CPU RES1 bits cleanly.
  uint64_t default_sctlr = 0ULL;
  struct kvm_one_reg sctlr_reg{};
  sctlr_reg.id = kRegSctlrEl1;
  sctlr_reg.addr = reinterpret_cast<uint64_t>(&default_sctlr);
  (void)::ioctl(vcpu_fd, KVM_GET_ONE_REG, &sctlr_reg);

  KvmVcpuSlot* const slot = registry.RegisterVcpuSlot(cpu_id, vcpu_fd, mapped);
  return std::unique_ptr<HypervisorVcpu>(
      new KvmVcpu(registry, slot, cpu_id, vcpu_fd, static_cast<struct kvm_run*>(mapped),
                  vcpu_mmap_size, caps.hw_breakpoints, caps.hw_watchpoints, default_sctlr));
}

}  // namespace prism
