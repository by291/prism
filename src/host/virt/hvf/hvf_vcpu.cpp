// =============================================================================
// host/virt/hvf/hvf_vcpu.cpp — Apple Silicon `Hypervisor.framework` vCPU
// =============================================================================

#include "host/virt/hvf/hvf_vm.hpp"

#include <Hypervisor/Hypervisor.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string_view>

#include <fmt/format.h>

namespace prism {
namespace {

// AArch64 `CPSR` / `PSTATE` bit definitions used for boot reset & single-step.
constexpr uint64_t kCpsrEl1h = 0x5ULL;        // M[3:0] = EL1h
constexpr uint64_t kCpsrDaifMask = 0x3C0ULL;  // D | A | I | F masked
constexpr uint64_t kCpsrBootEl1h = kCpsrDaifMask | kCpsrEl1h;
constexpr uint64_t kCpsrSsBit = 1ULL << 21;   // Software Step (`PSTATE.SS`)

// AArch64 `MDSCR_EL1` debug control bits.
constexpr uint64_t kMdscrSsBit = 1ULL << 0;    // Software Step enable
constexpr uint64_t kMdscrKdeBit = 1ULL << 13;  // Kernel Debug Enable
constexpr uint64_t kMdscrMdeBit = 1ULL << 15;  // Monitor Debug Events enable

// AArch64 `SCTLR_EL1` bits cleared on architectural EL1h boot reset while
// preserving Apple Silicon hardware RES1 bits read from `hv_vcpu_create()`.
// Clears: M(0), A(1), C(2), SA(3), SA0(4), I(12), WXN(19), E0E(24), EE(25).
constexpr uint64_t kSctlrResetClearMask = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) | (1ULL << 3) |
                                          (1ULL << 4) | (1ULL << 12) | (1ULL << 19) | (1ULL << 24) |
                                          (1ULL << 25);

// `CPACR_EL1.FPEN = 0b11` (no trapping of FP/SIMD instructions at EL0/EL1).
constexpr uint64_t kCpacrFpenAll = 3ULL << 20;

// Maximum architectural hardware breakpoint and watchpoint register slots.
constexpr uint32_t kMaxArchDebugSlots = 16U;

constexpr std::array<hv_sys_reg_t, kMaxArchDebugSlots> kDbgBvrRegs = {
    HV_SYS_REG_DBGBVR0_EL1,  HV_SYS_REG_DBGBVR1_EL1,  HV_SYS_REG_DBGBVR2_EL1,
    HV_SYS_REG_DBGBVR3_EL1,  HV_SYS_REG_DBGBVR4_EL1,  HV_SYS_REG_DBGBVR5_EL1,
    HV_SYS_REG_DBGBVR6_EL1,  HV_SYS_REG_DBGBVR7_EL1,  HV_SYS_REG_DBGBVR8_EL1,
    HV_SYS_REG_DBGBVR9_EL1,  HV_SYS_REG_DBGBVR10_EL1, HV_SYS_REG_DBGBVR11_EL1,
    HV_SYS_REG_DBGBVR12_EL1, HV_SYS_REG_DBGBVR13_EL1, HV_SYS_REG_DBGBVR14_EL1,
    HV_SYS_REG_DBGBVR15_EL1,
};

constexpr std::array<hv_sys_reg_t, kMaxArchDebugSlots> kDbgBcrRegs = {
    HV_SYS_REG_DBGBCR0_EL1,  HV_SYS_REG_DBGBCR1_EL1,  HV_SYS_REG_DBGBCR2_EL1,
    HV_SYS_REG_DBGBCR3_EL1,  HV_SYS_REG_DBGBCR4_EL1,  HV_SYS_REG_DBGBCR5_EL1,
    HV_SYS_REG_DBGBCR6_EL1,  HV_SYS_REG_DBGBCR7_EL1,  HV_SYS_REG_DBGBCR8_EL1,
    HV_SYS_REG_DBGBCR9_EL1,  HV_SYS_REG_DBGBCR10_EL1, HV_SYS_REG_DBGBCR11_EL1,
    HV_SYS_REG_DBGBCR12_EL1, HV_SYS_REG_DBGBCR13_EL1, HV_SYS_REG_DBGBCR14_EL1,
    HV_SYS_REG_DBGBCR15_EL1,
};

constexpr std::array<hv_sys_reg_t, kMaxArchDebugSlots> kDbgWvrRegs = {
    HV_SYS_REG_DBGWVR0_EL1,  HV_SYS_REG_DBGWVR1_EL1,  HV_SYS_REG_DBGWVR2_EL1,
    HV_SYS_REG_DBGWVR3_EL1,  HV_SYS_REG_DBGWVR4_EL1,  HV_SYS_REG_DBGWVR5_EL1,
    HV_SYS_REG_DBGWVR6_EL1,  HV_SYS_REG_DBGWVR7_EL1,  HV_SYS_REG_DBGWVR8_EL1,
    HV_SYS_REG_DBGWVR9_EL1,  HV_SYS_REG_DBGWVR10_EL1, HV_SYS_REG_DBGWVR11_EL1,
    HV_SYS_REG_DBGWVR12_EL1, HV_SYS_REG_DBGWVR13_EL1, HV_SYS_REG_DBGWVR14_EL1,
    HV_SYS_REG_DBGWVR15_EL1,
};

constexpr std::array<hv_sys_reg_t, kMaxArchDebugSlots> kDbgWcrRegs = {
    HV_SYS_REG_DBGWCR0_EL1,  HV_SYS_REG_DBGWCR1_EL1,  HV_SYS_REG_DBGWCR2_EL1,
    HV_SYS_REG_DBGWCR3_EL1,  HV_SYS_REG_DBGWCR4_EL1,  HV_SYS_REG_DBGWCR5_EL1,
    HV_SYS_REG_DBGWCR6_EL1,  HV_SYS_REG_DBGWCR7_EL1,  HV_SYS_REG_DBGWCR8_EL1,
    HV_SYS_REG_DBGWCR9_EL1,  HV_SYS_REG_DBGWCR10_EL1, HV_SYS_REG_DBGWCR11_EL1,
    HV_SYS_REG_DBGWCR12_EL1, HV_SYS_REG_DBGWCR13_EL1, HV_SYS_REG_DBGWCR14_EL1,
    HV_SYS_REG_DBGWCR15_EL1,
};

Status CheckHvf(std::string_view op, hv_return_t rc) {
  if (rc == HV_SUCCESS) {
    return Status::Ok();
  }
  return Status::Errorf(ErrorCode::IO_ERROR, "HVF: {} failed (hv_return_t=0x{:x})", op,
                        static_cast<uint32_t>(rc));
}

// Decodes an HVF `hv_vcpu_exit_t` snapshot into the OS-neutral `VmExit`.
VmExit DecodeHvfExit(const hv_vcpu_exit_t& raw) noexcept {
  VmExit out{};
  switch (raw.reason) {
    case HV_EXIT_REASON_CANCELED:
      out.reason = VmExitReason::CANCELED;
      return out;

    case HV_EXIT_REASON_VTIMER_ACTIVATED:
      // Defensive no-op under `hv_gic` (XNU injects vtimer PPI 27 directly).
      out.reason = VmExitReason::CANCELED;
      return out;

    case HV_EXIT_REASON_EXCEPTION:
      break;

    case HV_EXIT_REASON_UNKNOWN:
    default:
      out.reason = VmExitReason::UNKNOWN;
      return out;
  }

  const uint64_t esr = raw.exception.syndrome;
  const uint32_t ec = static_cast<uint32_t>((esr >> 26) & 0x3FULL);
  const uint32_t iss = static_cast<uint32_t>(esr & 0x01FF'FFFFULL);

  out.syndrome = esr;
  out.virtual_address = raw.exception.virtual_address;
  out.physical_address = raw.exception.physical_address;

  switch (ec) {
    case 0x01U:  // Trapped WF* (`WFI` / `WFE`)
      out.reason = VmExitReason::WFI;
      return out;

    case 0x16U:  // `HVC` executed in AArch64 state
      out.reason = VmExitReason::HYPERCALL;
      out.hypercall_is_smc = false;
      out.hypercall_imm16 = static_cast<uint16_t>(iss & 0xFFFFU);
      return out;

    case 0x17U:  // `SMC` executed in AArch64 state
      out.reason = VmExitReason::HYPERCALL;
      out.hypercall_is_smc = true;
      out.hypercall_imm16 = static_cast<uint16_t>(iss & 0xFFFFU);
      return out;

    case 0x18U:  // Trapped `MSR`, `MRS`, or System instruction in AArch64 state
      out.reason = VmExitReason::SYSREG;
      out.sysreg_is_read = (iss & 1U) != 0U;
      out.sysreg_crm = static_cast<uint8_t>((iss >> 1) & 0xFU);
      out.sysreg_rt = static_cast<uint8_t>((iss >> 5) & 0x1FU);
      out.sysreg_crn = static_cast<uint8_t>((iss >> 10) & 0xFU);
      out.sysreg_op1 = static_cast<uint8_t>((iss >> 14) & 0x7U);
      out.sysreg_op2 = static_cast<uint8_t>((iss >> 17) & 0x7U);
      out.sysreg_op0 = static_cast<uint8_t>((iss >> 20) & 0x3U);
      return out;

    case 0x24U:  // Data Abort from a lower Exception Level (MMIO / unmapped IPA)
      out.reason = VmExitReason::MMIO;
      out.mmio_isv = ((iss >> 24) & 1U) != 0U;
      out.mmio_size = static_cast<uint8_t>(1U << ((iss >> 22) & 3U));
      out.mmio_sign_extend = ((iss >> 21) & 1U) != 0U;
      out.mmio_reg = static_cast<uint8_t>((iss >> 16) & 0x1FU);
      out.mmio_sf = ((iss >> 15) & 1U) != 0U;
      out.mmio_cm = ((iss >> 8) & 1U) != 0U;
      out.mmio_s1ptw = ((iss >> 7) & 1U) != 0U;
      out.mmio_is_write = ((iss >> 6) & 1U) != 0U;
      return out;

    case 0x30U:  // Breakpoint exception from a lower EL
    case 0x31U:  // Breakpoint exception from same EL
    case 0x3CU:  // `BRK` instruction executed in AArch64 state
      out.reason = VmExitReason::DEBUG_BREAKPOINT;
      return out;

    case 0x32U:  // Software Step exception from a lower EL
    case 0x33U:  // Software Step exception from same EL
      out.reason = VmExitReason::DEBUG_STEP;
      return out;

    case 0x34U:  // Watchpoint exception from a lower EL
    case 0x35U:  // Watchpoint exception from same EL
      out.reason = VmExitReason::DEBUG_WATCHPOINT;
      out.watchpoint_is_write = ((iss >> 6) & 1U) != 0U;
      return out;

    default:
      out.reason = VmExitReason::UNKNOWN;
      return out;
  }
}

// Concrete thread-affine Apple Silicon `HypervisorVcpu`.
class HvfVcpu final : public HypervisorVcpu {
 public:
  HvfVcpu(HvfVcpuRegistry& registry, uint32_t cpu_id, hv_vcpu_t handle, hv_vcpu_exit_t* exit_info,
          uint32_t hw_breakpoints, uint32_t hw_watchpoints, bool has_in_kernel_gic,
          uint64_t default_sctlr_el1)
      : registry_(registry),
        cpu_id_(cpu_id),
        vcpu_(handle),
        exit_info_(exit_info),
        hw_breakpoints_(std::min(hw_breakpoints, kMaxArchDebugSlots)),
        hw_watchpoints_(std::min(hw_watchpoints, kMaxArchDebugSlots)),
        has_in_kernel_gic_(has_in_kernel_gic),
        default_sctlr_el1_(default_sctlr_el1) {}

  ~HvfVcpu() override { registry_.DestroyVcpuHandle(cpu_id_, static_cast<uint64_t>(vcpu_)); }

  uint32_t CpuId() const noexcept override { return cpu_id_; }

  Result<VmExit> Run() override {
    const hv_return_t rc = hv_vcpu_run(vcpu_);
    if (rc != HV_SUCCESS) {
      return CheckHvf("hv_vcpu_run", rc);
    }

    return DecodeHvfExit(*exit_info_);
  }

  Status GetGpr(uint8_t reg, uint64_t& val_out) const override {
    if (reg >= 31U) {
      val_out = 0ULL;
      return Status::Ok();
    }
    return CheckHvf("hv_vcpu_get_reg",
                    hv_vcpu_get_reg(vcpu_, static_cast<hv_reg_t>(HV_REG_X0 + reg), &val_out));
  }

  Status SetGpr(uint8_t reg, uint64_t val) override {
    if (reg >= 31U) {
      return Status::Ok();
    }
    return CheckHvf("hv_vcpu_set_reg",
                    hv_vcpu_set_reg(vcpu_, static_cast<hv_reg_t>(HV_REG_X0 + reg), val));
  }

  Status GetPc(uint64_t& pc_out) const override {
    return CheckHvf("hv_vcpu_get_reg(PC)", hv_vcpu_get_reg(vcpu_, HV_REG_PC, &pc_out));
  }

  Status SetPc(uint64_t pc) override {
    return CheckHvf("hv_vcpu_set_reg(PC)", hv_vcpu_set_reg(vcpu_, HV_REG_PC, pc));
  }

  Status AdvancePc(uint64_t delta) override {
    uint64_t pc = 0ULL;
    if (const Status st = GetPc(pc); !st.IsOk()) {
      return st;
    }
    return SetPc(pc + delta);
  }

  Status GetCoreRegs(A64VcpuCoreRegs& out) const override {
    for (uint32_t i = 0U; i < 31U; ++i) {
      const hv_return_t rc =
          hv_vcpu_get_reg(vcpu_, static_cast<hv_reg_t>(HV_REG_X0 + i), &out.x[i]);
      if (rc != HV_SUCCESS) {
        return CheckHvf("hv_vcpu_get_reg(X)", rc);
      }
    }

    if (const Status st = CheckHvf("hv_vcpu_get_sys_reg(SP_EL0)",
                                   hv_vcpu_get_sys_reg(vcpu_, HV_SYS_REG_SP_EL0, &out.sp_el0));
        !st.IsOk()) {
      return st;
    }
    if (const Status st = CheckHvf("hv_vcpu_get_sys_reg(SP_EL1)",
                                   hv_vcpu_get_sys_reg(vcpu_, HV_SYS_REG_SP_EL1, &out.sp_el1));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_get_reg(PC)", hv_vcpu_get_reg(vcpu_, HV_REG_PC, &out.pc));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_get_reg(CPSR)", hv_vcpu_get_reg(vcpu_, HV_REG_CPSR, &out.cpsr));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_get_reg(FPCR)", hv_vcpu_get_reg(vcpu_, HV_REG_FPCR, &out.fpcr));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_get_reg(FPSR)", hv_vcpu_get_reg(vcpu_, HV_REG_FPSR, &out.fpsr));
        !st.IsOk()) {
      return st;
    }

    for (uint32_t i = 0U; i < 32U; ++i) {
      hv_simd_fp_uchar16_t raw{};
      const hv_return_t rc = hv_vcpu_get_simd_fp_reg(
          vcpu_, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), &raw);
      if (rc != HV_SUCCESS) {
        return CheckHvf("hv_vcpu_get_simd_fp_reg", rc);
      }
      std::memcpy(out.q[i].data(), &raw, sizeof(raw));
    }

    return Status::Ok();
  }

  Status SetCoreRegs(const A64VcpuCoreRegs& regs) override {
    for (uint32_t i = 0U; i < 31U; ++i) {
      const hv_return_t rc =
          hv_vcpu_set_reg(vcpu_, static_cast<hv_reg_t>(HV_REG_X0 + i), regs.x[i]);
      if (rc != HV_SUCCESS) {
        return CheckHvf("hv_vcpu_set_reg(X)", rc);
      }
    }

    if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(SP_EL0)",
                                   hv_vcpu_set_sys_reg(vcpu_, HV_SYS_REG_SP_EL0, regs.sp_el0));
        !st.IsOk()) {
      return st;
    }
    if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(SP_EL1)",
                                   hv_vcpu_set_sys_reg(vcpu_, HV_SYS_REG_SP_EL1, regs.sp_el1));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_set_reg(PC)", hv_vcpu_set_reg(vcpu_, HV_REG_PC, regs.pc));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_set_reg(CPSR)", hv_vcpu_set_reg(vcpu_, HV_REG_CPSR, regs.cpsr));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_set_reg(FPCR)", hv_vcpu_set_reg(vcpu_, HV_REG_FPCR, regs.fpcr));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_set_reg(FPSR)", hv_vcpu_set_reg(vcpu_, HV_REG_FPSR, regs.fpsr));
        !st.IsOk()) {
      return st;
    }

    for (uint32_t i = 0U; i < 32U; ++i) {
      hv_simd_fp_uchar16_t raw{};
      std::memcpy(&raw, regs.q[i].data(), sizeof(raw));
      const hv_return_t rc =
          hv_vcpu_set_simd_fp_reg(vcpu_, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + i), raw);
      if (rc != HV_SUCCESS) {
        return CheckHvf("hv_vcpu_set_simd_fp_reg", rc);
      }
    }

    return Status::Ok();
  }

  Status GetSysRegs(A64VcpuSysRegs& out) const override {
    struct Entry {
      hv_sys_reg_t reg;
      uint64_t* dst;
    };

    const std::array<Entry, 20> entries = {{
        {HV_SYS_REG_SCTLR_EL1, &out.sctlr_el1},
        {HV_SYS_REG_TTBR0_EL1, &out.ttbr0_el1},
        {HV_SYS_REG_TTBR1_EL1, &out.ttbr1_el1},
        {HV_SYS_REG_TCR_EL1, &out.tcr_el1},
        {HV_SYS_REG_MAIR_EL1, &out.mair_el1},
        {HV_SYS_REG_VBAR_EL1, &out.vbar_el1},
        {HV_SYS_REG_ELR_EL1, &out.elr_el1},
        {HV_SYS_REG_SPSR_EL1, &out.spsr_el1},
        {HV_SYS_REG_ESR_EL1, &out.esr_el1},
        {HV_SYS_REG_FAR_EL1, &out.far_el1},
        {HV_SYS_REG_PAR_EL1, &out.par_el1},
        {HV_SYS_REG_TPIDR_EL0, &out.tpidr_el0},
        {HV_SYS_REG_TPIDRRO_EL0, &out.tpidrro_el0},
        {HV_SYS_REG_TPIDR_EL1, &out.tpidr_el1},
        {HV_SYS_REG_CPACR_EL1, &out.cpacr_el1},
        {HV_SYS_REG_CNTKCTL_EL1, &out.cntkctl_el1},
        {HV_SYS_REG_CONTEXTIDR_EL1, &out.contextidr_el1},
        {HV_SYS_REG_MPIDR_EL1, &out.mpidr_el1},
        {HV_SYS_REG_CNTV_CTL_EL0, &out.cntv_ctl_el0},
        {HV_SYS_REG_CNTV_CVAL_EL0, &out.cntv_cval_el0},
    }};

    for (const Entry& e : entries) {
      if (const Status st =
              CheckHvf("hv_vcpu_get_sys_reg", hv_vcpu_get_sys_reg(vcpu_, e.reg, e.dst));
          !st.IsOk()) {
        return st;
      }
    }

    if (has_in_kernel_gic_) {
      if (__builtin_available(macOS 15.0, *)) {
        (void)hv_vcpu_get_sys_reg(vcpu_, HV_SYS_REG_CNTP_CTL_EL0, &out.cntp_ctl_el0);
        (void)hv_vcpu_get_sys_reg(vcpu_, HV_SYS_REG_CNTP_CVAL_EL0, &out.cntp_cval_el0);
      }
    }

    return Status::Ok();
  }

  Status SetSysRegs(const A64VcpuSysRegs& regs) override {
    struct Entry {
      hv_sys_reg_t reg;
      uint64_t val;
    };

    const std::array<Entry, 20> entries = {{
        {HV_SYS_REG_SCTLR_EL1, regs.sctlr_el1},
        {HV_SYS_REG_TTBR0_EL1, regs.ttbr0_el1},
        {HV_SYS_REG_TTBR1_EL1, regs.ttbr1_el1},
        {HV_SYS_REG_TCR_EL1, regs.tcr_el1},
        {HV_SYS_REG_MAIR_EL1, regs.mair_el1},
        {HV_SYS_REG_VBAR_EL1, regs.vbar_el1},
        {HV_SYS_REG_ELR_EL1, regs.elr_el1},
        {HV_SYS_REG_SPSR_EL1, regs.spsr_el1},
        {HV_SYS_REG_ESR_EL1, regs.esr_el1},
        {HV_SYS_REG_FAR_EL1, regs.far_el1},
        {HV_SYS_REG_PAR_EL1, regs.par_el1},
        {HV_SYS_REG_TPIDR_EL0, regs.tpidr_el0},
        {HV_SYS_REG_TPIDRRO_EL0, regs.tpidrro_el0},
        {HV_SYS_REG_TPIDR_EL1, regs.tpidr_el1},
        {HV_SYS_REG_CPACR_EL1, regs.cpacr_el1},
        {HV_SYS_REG_CNTKCTL_EL1, regs.cntkctl_el1},
        {HV_SYS_REG_CONTEXTIDR_EL1, regs.contextidr_el1},
        {HV_SYS_REG_MPIDR_EL1, regs.mpidr_el1},
        {HV_SYS_REG_CNTV_CTL_EL0, regs.cntv_ctl_el0},
        {HV_SYS_REG_CNTV_CVAL_EL0, regs.cntv_cval_el0},
    }};

    for (const Entry& e : entries) {
      if (const Status st =
              CheckHvf("hv_vcpu_set_sys_reg", hv_vcpu_set_sys_reg(vcpu_, e.reg, e.val));
          !st.IsOk()) {
        return st;
      }
    }

    if (has_in_kernel_gic_) {
      if (__builtin_available(macOS 15.0, *)) {
        (void)hv_vcpu_set_sys_reg(vcpu_, HV_SYS_REG_CNTP_CTL_EL0, regs.cntp_ctl_el0);
        (void)hv_vcpu_set_sys_reg(vcpu_, HV_SYS_REG_CNTP_CVAL_EL0, regs.cntp_cval_el0);
      }
    }

    return Status::Ok();
  }

  Status ConfigureDebug(const A64DebugConfig& cfg) override {
    if (cfg.breakpoints.size() > hw_breakpoints_) {
      return Status::Errorf(ErrorCode::OUT_OF_RANGE,
                            "HVF: requested {} breakpoints exceeds hardware limit ({})",
                            cfg.breakpoints.size(), hw_breakpoints_);
    }
    if (cfg.watchpoints.size() > hw_watchpoints_) {
      return Status::Errorf(ErrorCode::OUT_OF_RANGE,
                            "HVF: requested {} watchpoints exceeds hardware limit ({})",
                            cfg.watchpoints.size(), hw_watchpoints_);
    }

    // Program all hardware breakpoint slots (`DBGBVR<n>` / `DBGBCR<n>`).
    bool any_bp_or_wp = false;
    for (uint32_t i = 0U; i < hw_breakpoints_; ++i) {
      uint64_t bvr = 0ULL;
      uint64_t bcr = 0ULL;
      if (i < cfg.breakpoints.size() && cfg.breakpoints[i].enabled) {
        bvr = cfg.breakpoints[i].addr & ~3ULL;
        // `E = 1` (bit 0), `PMC = 0b11` (EL0 + EL1, bits[2:1]),
        // `BAS = 0b1111` (all 4 bytes of A64 instruction, bits[8:5]).
        bcr = (0xFULL << 5) | (0x3ULL << 1) | 1ULL;
        any_bp_or_wp = true;
      }
      if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(DBGBVR)",
                                     hv_vcpu_set_sys_reg(vcpu_, kDbgBvrRegs[i], bvr));
          !st.IsOk()) {
        return st;
      }
      if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(DBGBCR)",
                                     hv_vcpu_set_sys_reg(vcpu_, kDbgBcrRegs[i], bcr));
          !st.IsOk()) {
        return st;
      }
    }

    // Program all hardware watchpoint slots (`DBGWVR<n>` / `DBGWCR<n>`).
    for (uint32_t i = 0U; i < hw_watchpoints_; ++i) {
      uint64_t wvr = 0ULL;
      uint64_t wcr = 0ULL;
      if (i < cfg.watchpoints.size() && cfg.watchpoints[i].enabled) {
        const A64HwWatchpoint& wp = cfg.watchpoints[i];
        const uint32_t byte_off = static_cast<uint32_t>(wp.addr & 7ULL);
        const uint32_t size = std::clamp<uint32_t>(wp.size, 1U, 8U);
        if (byte_off + size > 8U) {
          return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                                "HVF: watchpoint [0x{:x}, +{}) crosses an 8-byte boundary", wp.addr,
                                size);
        }

        const uint64_t bas = (((1ULL << size) - 1ULL) << byte_off) & 0xFFULL;
        const uint64_t lsc = (wp.read ? 1ULL : 0ULL) | (wp.write ? 2ULL : 0ULL);
        if (lsc != 0ULL) {
          wvr = wp.addr & ~7ULL;
          // `BAS` (`bits[12:5]`), `LSC` (`bits[4:3]`), `PAC = 0b11` (`bits[2:1]`), `E = 1`.
          wcr = (bas << 5) | (lsc << 3) | (0x3ULL << 1) | 1ULL;
          any_bp_or_wp = true;
        }
      }
      if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(DBGWVR)",
                                     hv_vcpu_set_sys_reg(vcpu_, kDbgWvrRegs[i], wvr));
          !st.IsOk()) {
        return st;
      }
      if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(DBGWCR)",
                                     hv_vcpu_set_sys_reg(vcpu_, kDbgWcrRegs[i], wcr));
          !st.IsOk()) {
        return st;
      }
    }

    // Update `MDSCR_EL1` (`MDE` / `KDE` / `SS`) and `CPSR.SS` coherently.
    uint64_t mdscr = 0ULL;
    if (const Status st = CheckHvf("hv_vcpu_get_sys_reg(MDSCR_EL1)",
                                   hv_vcpu_get_sys_reg(vcpu_, HV_SYS_REG_MDSCR_EL1, &mdscr));
        !st.IsOk()) {
      return st;
    }

    mdscr &= ~(kMdscrSsBit | kMdscrKdeBit | kMdscrMdeBit);
    if (any_bp_or_wp) {
      mdscr |= kMdscrMdeBit | kMdscrKdeBit;
    }
    if (cfg.single_step) {
      mdscr |= kMdscrSsBit | kMdscrKdeBit;
    }

    if (const Status st = CheckHvf("hv_vcpu_set_sys_reg(MDSCR_EL1)",
                                   hv_vcpu_set_sys_reg(vcpu_, HV_SYS_REG_MDSCR_EL1, mdscr));
        !st.IsOk()) {
      return st;
    }

    uint64_t cpsr = 0ULL;
    if (const Status st =
            CheckHvf("hv_vcpu_get_reg(CPSR)", hv_vcpu_get_reg(vcpu_, HV_REG_CPSR, &cpsr));
        !st.IsOk()) {
      return st;
    }
    if (cfg.single_step) {
      cpsr |= kCpsrSsBit;
    } else {
      cpsr &= ~kCpsrSsBit;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_set_reg(CPSR)", hv_vcpu_set_reg(vcpu_, HV_REG_CPSR, cpsr));
        !st.IsOk()) {
      return st;
    }

    // Only trap debug exceptions when BPs, WPs, or single-step are active so
    // unrelated guest `BRK` instructions deliver normally to guest EL1.
    const bool trap_exc = cfg.trap_debug_exceptions && (any_bp_or_wp || cfg.single_step);
    if (const Status st = CheckHvf("hv_vcpu_set_trap_debug_exceptions",
                                   hv_vcpu_set_trap_debug_exceptions(vcpu_, trap_exc));
        !st.IsOk()) {
      return st;
    }
    if (const Status st =
            CheckHvf("hv_vcpu_set_trap_debug_reg_accesses",
                     hv_vcpu_set_trap_debug_reg_accesses(vcpu_, cfg.trap_debug_reg_accesses));
        !st.IsOk()) {
      return st;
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
    sys.mpidr_el1 = 0x8000'0000ULL | static_cast<uint64_t>(cpu_id_ & 0xFFU);
    if (const Status st = SetSysRegs(sys); !st.IsOk()) {
      return st;
    }

    return Status::Ok();
  }

 private:
  HvfVcpuRegistry& registry_;
  uint32_t cpu_id_ = 0U;
  hv_vcpu_t vcpu_ = 0ULL;
  hv_vcpu_exit_t* exit_info_ = nullptr;
  uint32_t hw_breakpoints_ = 0U;
  uint32_t hw_watchpoints_ = 0U;
  bool has_in_kernel_gic_ = false;
  uint64_t default_sctlr_el1_ = 0ULL;
};

}  // namespace

Result<std::unique_ptr<HypervisorVcpu>> CreateHvfVcpu(HvfVcpuRegistry& registry, uint32_t cpu_id,
                                                      const HypervisorCapabilities& caps,
                                                      bool has_in_kernel_gic) {
  hv_vcpu_t handle = 0ULL;
  hv_vcpu_exit_t* exit_info = nullptr;
  const hv_return_t rc = hv_vcpu_create(&handle, &exit_info, nullptr);
  if (rc != HV_SUCCESS) {
    return CheckHvf("hv_vcpu_create", rc);
  }

  // Program `MPIDR_EL1` immediately after creation so Apple's `hv_gic` binds
  // this vCPU's redistributor affinity before any vCPU begins executing.
  const uint64_t mpidr = 0x8000'0000ULL | static_cast<uint64_t>(cpu_id & 0xFFU);
  const hv_return_t mpidr_rc = hv_vcpu_set_sys_reg(handle, HV_SYS_REG_MPIDR_EL1, mpidr);
  if (mpidr_rc != HV_SUCCESS) {
    (void)hv_vcpu_destroy(handle);
    return CheckHvf("hv_vcpu_set_sys_reg(MPIDR_EL1)", mpidr_rc);
  }

  uint64_t default_sctlr_el1 = 0ULL;
  (void)hv_vcpu_get_sys_reg(handle, HV_SYS_REG_SCTLR_EL1, &default_sctlr_el1);

  registry.RegisterVcpuHandle(cpu_id, static_cast<uint64_t>(handle));
  return std::unique_ptr<HypervisorVcpu>(new HvfVcpu(registry, cpu_id, handle, exit_info,
                                                     caps.hw_breakpoints, caps.hw_watchpoints,
                                                     has_in_kernel_gic, default_sctlr_el1));
}

}  // namespace prism
