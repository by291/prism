#pragma once

// =============================================================================
// host/virt/hypervisor.hpp — Platform-Neutral Host Hypervisor Contracts
// =============================================================================
//
// Defines the OS-independent Layer-1 host virtualization abstraction backed by
// macOS Apple Silicon `Hypervisor.framework` (HVF) and structured so Linux KVM
// (`/dev/kvm`) or alternate accelerators can plug in cleanly without coupling
// `Machine`, `PlatformBoard`, or `SmpCoordinator` to host kernel headers:
//   - `HypervisorCapabilities` / `QueryHostHypervisorCapabilities()`: probes
//     host accelerator availability, page size, IPA bounds, hardware debug
//     register slots, and in-kernel GIC geometry.
//   - `HypervisorVm`: owns the VM instance, host-page-aligned guest memory
//     mappings, in-kernel interrupt controller (`GICD`/`GICR`/GICv2m MSI), and
//     thread-safe asynchronous vCPU kicks (`KickVcpu` / `KickAllVcpus`).
//   - `HypervisorVcpu`: thread-affine virtual CPU handle executing native guest
//     instructions (`Run()`) and exposing register sync and hardware debug hooks.
//
// HEADER HYGIENE: strictly free of `<Hypervisor/...>` and `<linux/kvm.h>` —
// all OS virtualization headers remain private to backend `.cpp` files.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

// Host hardware virtualization backend identifier.
enum class HypervisorBackendKind : uint8_t {
  NONE = 0,
  HVF = 1,  // macOS Apple Silicon Hypervisor.framework
  KVM = 2,  // Linux ARM64 /dev/kvm
};

// In-kernel MSI controller architecture exposed by the host hypervisor.
enum class HypervisorMsiKind : uint8_t {
  NONE = 0,
  GICV2M = 1,  // macOS Apple Silicon `hv_gic` GICv2m frame
  ITS = 2,     // Linux ARM64 KVM `KVM_DEV_TYPE_ARM_VGIC_ITS`
};

// Canonical lowercase name for `kind`.
constexpr std::string_view HypervisorBackendName(HypervisorBackendKind kind) noexcept {
  switch (kind) {
    case HypervisorBackendKind::NONE:
      return "none";
    case HypervisorBackendKind::HVF:
      return "hvf";
    case HypervisorBackendKind::KVM:
      return "kvm";
  }
  return "none";
}

// Host in-kernel GICv3 / GICv2m / ITS geometry and SPI range reported by the kernel.
struct HypervisorGicCaps {
  bool supported = false;
  HypervisorMsiKind msi_kind = HypervisorMsiKind::NONE;
  uint64_t dist_size = 0ULL;
  uint64_t dist_align = 0ULL;
  uint64_t redist_region_size = 0ULL;
  uint64_t redist_single_size = 0ULL;
  uint64_t redist_align = 0ULL;
  uint64_t msi_region_size = 0ULL;
  uint64_t msi_align = 0ULL;
  uint32_t spi_base = 32U;
  uint32_t spi_count = 0U;
};

// Static host hypervisor capabilities probed before VM instantiation.
struct HypervisorCapabilities {
  HypervisorBackendKind backend = HypervisorBackendKind::NONE;
  bool available = false;
  bool in_kernel_psci = false;  // `true` on Linux ARM64 KVM (`KVM_ARM_VCPU_PSCI_0_2`)
  uint32_t max_vcpus = 0U;
  uint32_t max_ipa_bits = 0U;
  uint32_t default_ipa_bits = 0U;
  size_t host_page_size = 4096U;
  uint32_t hw_breakpoints = 0U;
  uint32_t hw_watchpoints = 0U;
  HypervisorGicCaps in_kernel_gic{};
};

// VM creation parameters passed to `CreateHostHypervisorVm()`.
struct HypervisorVmConfig {
  // Requested backend (`NONE` selects the host's native default: HVF on macOS,
  // KVM on Linux ARM64).
  HypervisorBackendKind backend = HypervisorBackendKind::NONE;
  GuestArch arch = GuestArch::AARCH64;
  uint32_t num_cpus = 1U;
  uint32_t ipa_bits = 40U;  // Automatically clamped to host `max_ipa_bits`.
  bool enable_in_kernel_gic = true;
};

// Physical IPA layout passed to `HypervisorVm::CreateIrqChip()`.
struct HypervisorIrqChipConfig {
  HypervisorMsiKind msi_kind = HypervisorMsiKind::GICV2M;
  uint64_t gicd_base = 0ULL;
  uint64_t gicr_base = 0ULL;
  uint64_t gicr_size = 0ULL;
  uint64_t msi_base = 0ULL;     // GICv2m base (HVF) or GITS base (KVM)
  uint32_t msi_spi_base = 0U;   // Used by GICV2M; 0 for ITS
  uint32_t msi_spi_count = 0U;  // Used by GICV2M; 0 for ITS
};

// Pure POD snapshot of AArch64 core, PSTATE, and SIMD&FP registers.
struct A64VcpuCoreRegs {
  std::array<uint64_t, 31> x{};
  uint64_t sp_el0 = 0ULL;
  uint64_t sp_el1 = 0ULL;
  uint64_t pc = 0ULL;
  uint64_t cpsr = 0ULL;
  uint64_t fpcr = 0ULL;
  uint64_t fpsr = 0ULL;
  std::array<std::array<uint64_t, 2>, 32> q{};  // 128-bit Q0..Q31 (lo, hi)
};

// Pure POD snapshot of AArch64 EL1/EL0 architectural system registers.
struct A64VcpuSysRegs {
  uint64_t sctlr_el1 = 0ULL;
  uint64_t ttbr0_el1 = 0ULL;
  uint64_t ttbr1_el1 = 0ULL;
  uint64_t tcr_el1 = 0ULL;
  uint64_t mair_el1 = 0ULL;
  uint64_t vbar_el1 = 0ULL;
  uint64_t elr_el1 = 0ULL;
  uint64_t spsr_el1 = 0ULL;
  uint64_t esr_el1 = 0ULL;
  uint64_t far_el1 = 0ULL;
  uint64_t par_el1 = 0ULL;
  uint64_t tpidr_el0 = 0ULL;
  uint64_t tpidrro_el0 = 0ULL;
  uint64_t tpidr_el1 = 0ULL;
  uint64_t cpacr_el1 = 0ULL;
  uint64_t cntkctl_el1 = 0ULL;
  uint64_t contextidr_el1 = 0ULL;
  uint64_t mpidr_el1 = 0ULL;
  uint64_t cntv_ctl_el0 = 0ULL;
  uint64_t cntv_cval_el0 = 0ULL;
  uint64_t cntp_ctl_el0 = 0ULL;
  uint64_t cntp_cval_el0 = 0ULL;
};

// Hardware execution breakpoint slot programmed into `DBGBVR<n>` / `DBGBCR<n>`.
struct A64HwBreakpoint {
  uint64_t addr = 0ULL;
  bool enabled = false;
};

// Hardware data watchpoint slot programmed into `DBGWVR<n>` / `DBGWCR<n>`.
struct A64HwWatchpoint {
  uint64_t addr = 0ULL;
  uint8_t size = 4U;  // 1, 2, 4, or 8 bytes; must not cross an 8-byte boundary.
  bool read = false;
  bool write = false;
  bool enabled = false;
};

// Complete per-vCPU hardware debug configuration applied on the owning thread.
struct A64DebugConfig {
  // Enabled strictly when breakpoints, watchpoints, or single-step are armed so
  // unrelated guest `BRK` instructions deliver normally to EL1.
  bool trap_debug_exceptions = false;
  // Enabled whenever a GDB stub is attached so guest boot code (e.g., Linux
  // `hw_breakpoint_reset()`) cannot silently wipe armed breakpoints/watchpoints.
  bool trap_debug_reg_accesses = false;
  bool single_step = false;
  std::vector<A64HwBreakpoint> breakpoints;
  std::vector<A64HwWatchpoint> watchpoints;
};

// Coarse classification of a hardware vCPU exit back to the VMM.
enum class VmExitReason : uint8_t {
  CANCELED = 0,          // Asynchronous kick via `KickVcpu` / `KickAllVcpus`
  MMIO = 1,              // Unmapped IPA Data Abort (`EC = 0x24`) or KVM MMIO/NISV exit
  HYPERCALL = 2,         // `HVC` (`EC = 0x16`) or `SMC` (`EC = 0x17`)
  SYSREG = 3,            // Trapped `MRS` / `MSR` (`EC = 0x18`)
  WFI = 4,               // Trapped `WFI` / `WFE` (`EC = 0x01`, fallback)
  DEBUG_BREAKPOINT = 5,  // Hardware breakpoint (`EC = 0x30`/`0x31`) or `BRK` (`EC = 0x3C`)
  DEBUG_STEP = 6,        // Hardware single-step (`EC = 0x32`/`0x33`)
  DEBUG_WATCHPOINT = 7,  // Hardware watchpoint (`EC = 0x34`/`0x35`)
  SYSTEM_SHUTDOWN = 8,   // In-kernel PSCI `SYSTEM_OFF` (`KVM_EXIT_SYSTEM_EVENT`)
  SYSTEM_RESET = 9,      // In-kernel PSCI `SYSTEM_RESET` (`KVM_EXIT_SYSTEM_EVENT`)
  UNKNOWN = 10,          // Unexpected exception syndrome or exit reason
};

// Decoded payload returned by `HypervisorVcpu::Run()`.
struct VmExit {
  VmExitReason reason = VmExitReason::UNKNOWN;
  uint64_t syndrome = 0ULL;          // Raw ESR_EL2 or KVM exit reason
  uint64_t virtual_address = 0ULL;   // FAR_EL2
  uint64_t physical_address = 0ULL;  // IPA (Data Abort / Watchpoint / MMIO)

  // Populated when `reason == VmExitReason::MMIO`:
  // When `mmio_has_data == true` (Linux KVM `KVM_EXIT_MMIO`), the kernel has
  // already decoded the faulting instruction and handles `PC += 4` / sign-ext:
  //   - For writes, `mmio_write_data` carries the `mmio_size`-byte value.
  //   - For reads, caller invokes `CompleteMmioRead(val)` instead of `SetGpr()`.
  bool mmio_has_data = false;
  uint64_t mmio_write_data = 0ULL;
  bool mmio_is_write = false;
  bool mmio_isv = false;          // True iff hardware decoded access size/reg/sign-ext
  bool mmio_sign_extend = false;  // `SSE` (`ISS[21]`)
  bool mmio_sf = false;           // `SF` (`ISS[15]`, 64-bit destination register)
  bool mmio_cm = false;           // `CM` (`ISS[8]`, cache maintenance e.g. `DC ZVA`)
  bool mmio_s1ptw = false;        // `S1PTW` (`ISS[7]`, Stage-1 table-walk fault)
  uint8_t mmio_size = 0U;         // 1, 2, 4, or 8 bytes when `mmio_isv` or `mmio_has_data`
  uint8_t mmio_reg = 31U;         // `SRT` (`0..30`, or `31` = `XZR`)

  // Populated when `reason == VmExitReason::HYPERCALL`:
  bool hypercall_is_smc = false;
  uint16_t hypercall_imm16 = 0U;

  // Populated when `reason == VmExitReason::SYSREG`:
  bool sysreg_is_read = false;  // `true` = `MRS`, `false` = `MSR`
  uint8_t sysreg_rt = 31U;
  uint8_t sysreg_op0 = 0U;
  uint8_t sysreg_op1 = 0U;
  uint8_t sysreg_crn = 0U;
  uint8_t sysreg_crm = 0U;
  uint8_t sysreg_op2 = 0U;

  // Populated when `reason == VmExitReason::DEBUG_WATCHPOINT`:
  bool watchpoint_is_write = false;  // `WNR` (`ISS[6]`)
};

// Thread-affine hardware virtual CPU created and destroyed on its owning thread.
class HypervisorVcpu {
 public:
  virtual ~HypervisorVcpu() = default;

  HypervisorVcpu(const HypervisorVcpu&) = delete;
  HypervisorVcpu& operator=(const HypervisorVcpu&) = delete;

  virtual uint32_t CpuId() const noexcept = 0;

  // Enters native guest execution on the owning thread until the next VM-exit.
  virtual Result<VmExit> Run() = 0;

  // Completes a kernel-decoded MMIO read (`VmExit::mmio_has_data == true`).
  // Default no-op on backends using register-based MMIO completion (HVF).
  virtual Status CompleteMmioRead(uint64_t /*val*/) { return Status::Ok(); }

  // Commits any deferred in-kernel MMIO completion (`vcpu->mmio_needed` on
  // Linux KVM: read writeback + `PC += 4`) without re-entering guest code,
  // ensuring subsequent register reads / GDB snapshots observe post-MMIO state.
  virtual Status FlushPendingMmio() { return Status::Ok(); }

  // Reports whether this vCPU is currently powered off / stopped inside an
  // in-kernel PSCI hypervisor (`KVM_GET_MP_STATE == KVM_MP_STATE_STOPPED`).
  virtual Result<bool> IsStopped() const { return false; }

  // Fast single-register accessors for hot MMIO, sysreg, and PC updates.
  virtual Status GetGpr(uint8_t reg, uint64_t& val_out) const = 0;
  virtual Status SetGpr(uint8_t reg, uint64_t val) = 0;
  virtual Status GetPc(uint64_t& pc_out) const = 0;
  virtual Status SetPc(uint64_t pc) = 0;
  virtual Status AdvancePc(uint64_t delta = 4ULL) = 0;

  // Full state snapshots synchronized at boot, PSCI CPU_ON, GDB safepoints, and teardown.
  virtual Status GetCoreRegs(A64VcpuCoreRegs& out) const = 0;
  virtual Status SetCoreRegs(const A64VcpuCoreRegs& regs) = 0;
  virtual Status GetSysRegs(A64VcpuSysRegs& out) const = 0;
  virtual Status SetSysRegs(const A64VcpuSysRegs& regs) = 0;

  // Programs hardware debug traps, breakpoints, watchpoints, and single-step.
  virtual Status ConfigureDebug(const A64DebugConfig& cfg) = 0;

  // Resets architectural EL1h boot registers (`PC`, `X0`, `CPSR`, `MPIDR_EL1`,
  // `SCTLR_EL1`, `CPACR_EL1`, `VBAR_EL1`, virtual & physical timers) on the owning thread.
  virtual Status ResetToBoot(uint64_t entry_pc, uint64_t x0_arg) = 0;

 protected:
  HypervisorVcpu() = default;
};

// Process-scoped hardware virtual machine owning guest IPA mappings and in-kernel GIC.
class HypervisorVm {
 public:
  virtual ~HypervisorVm() = default;

  HypervisorVm(const HypervisorVm&) = delete;
  HypervisorVm& operator=(const HypervisorVm&) = delete;

  virtual HypervisorBackendKind Backend() const noexcept = 0;
  virtual const HypervisorCapabilities& Capabilities() const noexcept = 0;
  virtual uint32_t ConfiguredIpaBits() const noexcept = 0;

  // Maps or unmaps host-page-aligned guest physical memory regions.
  virtual Status MapMemory(void* host_ptr, uint64_t guest_ipa, size_t size, bool writable,
                           bool executable) = 0;
  virtual Status UnmapMemory(uint64_t guest_ipa, size_t size) = 0;

  // Configures and drives the in-kernel interrupt controller (must be called
  // strictly before any `CreateVcpu()` call).
  virtual Status CreateIrqChip(const HypervisorIrqChipConfig& cfg) = 0;

  // Finalizes in-kernel interrupt controller topology once all N vCPUs have
  // been created on their worker threads (no-op on HVF; runs `VGIC_V3` and
  // `VGIC_ITS` `CTRL_INIT` on Linux KVM).
  virtual Status FinalizeIrqChip() { return Status::Ok(); }

  virtual Status SetSpi(uint32_t intid, bool level) = 0;
  // Injects a message-signaled interrupt (`dev_id` carries the PCI Requester ID
  // for ITS `KVM_SIGNAL_MSI`; ignored by GICv2m).
  virtual Status SendMsi(uint64_t msi_addr, uint32_t data, uint32_t dev_id = 0U) = 0;
  virtual Status ResetIrqChip() = 0;

  // Creates a hardware vCPU bound permanently to the CURRENT calling OS thread.
  virtual Result<std::unique_ptr<HypervisorVcpu>> CreateVcpu(uint32_t cpu_id) = 0;

  // Thread-safe asynchronous kicks forcing running/WFI vCPU(s) to exit `Run()`.
  virtual void KickVcpu(uint32_t cpu_id) noexcept = 0;
  virtual void KickAllVcpus() noexcept = 0;

  // Tears down and recreates the underlying VM, in-kernel GIC, and all mapped
  // memory regions during warm reboot (requires all vCPUs destroyed first).
  virtual Status ResetVm() = 0;

 protected:
  HypervisorVm() = default;
};

// Probes host hardware virtualization capabilities without mutating VM state.
HypervisorCapabilities QueryHostHypervisorCapabilities();
HypervisorCapabilities QueryHostHypervisorCapabilities(HypervisorBackendKind backend);

// Creates a hardware VM using the requested backend (or host native default
// when `cfg.backend == HypervisorBackendKind::NONE`).
Result<std::unique_ptr<HypervisorVm>> CreateHostHypervisorVm(const HypervisorVmConfig& cfg);

}  // namespace prism
