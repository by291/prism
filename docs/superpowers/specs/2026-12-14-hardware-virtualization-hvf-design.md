# Hardware-Accelerated Virtualization & macOS Apple Silicon HVF Design

**Date:** 2026-12-14
**Status:** Reviewed & Ready for Approval
**Scope:** Platform-neutral host hypervisor abstraction (`src/host/virt/`), hardware-accelerated execution engine & in-kernel IRQ adapter (`src/machine/accel/`), and full macOS Apple Silicon `Hypervisor.framework` (HVF) backend with macOS 15+ `hv_gic` + GICv2m for `arm_virt`.

---

## 1. Goals & Non-Goals

### Goals

1. **Clean, Extensible Host Hypervisor Abstraction (`src/host/virt/`)**:
   - Define a platform-neutral `HypervisorVm` / `HypervisorVcpu` / `VmExit` contract in Layer 1 (`prism_host`) with strict C-header containment so future Linux KVM (`KvmVm` / `KvmVcpu`) or userspace-GIC fallback backends drop in without touching `Machine`, `SmpCoordinator`, or `PlatformBoard`.
2. **First-Class macOS Apple Silicon HVF Backend (`--exec hvf`)**:
   - Native ARM64 execution via Apple `Hypervisor.framework` (`hv_vm_create`, `hv_vm_map`, `hv_vcpu_create`, `hv_vcpu_run`, `hv_vcpus_exit`), achieving near-native guest CPU speed comparable to `qemu-system-aarch64 -accel hvf`.
   - Align with modern QEMU `virt` on macOS 15+: use Apple's in-kernel **`hv_gic`** (GICv3 Distributor + Redistributors + `ICC_*_EL1` + hardware Virtual/Physical Timer + in-kernel `WFI`) paired with **GICv2m (`arm,gic-v2m-frame`)** for PCIe MSI-X interrupts, eliminating `ICC_*_EL1`, IPI, VTimer, and `WFI` VM-exits.
3. **Full `arm_virt` Feature Parity**:
   - Uniprocessor (`--smp 1`) and SMP (`--smp 2..8`) Linux `Image` and bare-metal ELF64 boot via PSCI 1.1 (`HVC` / `SMC`).
   - Complete peripheral parity: PL011 UART, PL031 RTC, PCIe ECAM + MSI-X (via GICv2m), VirtIO-MMIO, and all 8 VirtIO 1.2 device classes (`blk`, `net`, `fs` via DMA virtqueues, `console`, `rng`, `gpu`/VNC, `input`, `snd`).
   - Warm reboot (`PerformWarmReboot`), `Ctrl-A x` / `SIGINT` clean shutdown, and all-stop multi-CPU GDB debugging (hardware breakpoints, hardware watchpoints, owning-thread single-step, register/memory inspection).
4. **Zero Architectural Rot**:
   - Preserve the exact **6 CMake static libraries** (`core`, `debug`, `host`, `jit`, `hw`, `machine`), **0 violations** in `scripts/check_include_dag.py --verbose`, **0 `-Werror` warnings**, and clean `clang-format`.
   - Automate ad-hoc `com.apple.security.hypervisor` entitlement signing in CMake on macOS ARM64 so `cmake --build` always produces an immediately runnable HVF binary.

### Non-Goals (Out of Scope for This Iteration)

- Implementing Linux KVM (`KvmVm` / `KvmVcpu`) or x86_64 HVF — the interfaces are designed for KVM extensibility, but only macOS Apple Silicon ARM64 HVF is implemented and verified locally.
- Nested virtualization (EL2 / `hv_vm_config_set_el2_enabled`) or Apple SME/SVE guest state.
- Userspace-GIC fallback for macOS 11–14 (can be added later behind `HypervisorCapabilities::in_kernel_gic.supported == false` without changing upper layers).
- VirtIO-fs PCI DAX window (`--virtio-fs-dax-mb > 0`) under HVF: Linux maps BAR4 DAX with `MEMREMAP_WB` and issues `DC ZVA` (`CM=1`) and 128-bit NEON `LDP`/`STP` against BAR4, which is properly handled by direct Stage-2 `hv_vm_map` of DAX slots in a dedicated follow-up. Under `--exec hvf`, `virtio_fs_dax_mb` defaults to `0` (standard DMA VirtIO-fs works with full functionality), and an explicit `--virtio-fs-dax-mb > 0` returns a clear `INVALID_ARGUMENT` diagnostic.
- Hardware-accelerated RISC-V (no Apple Silicon host RISC-V virtualization hardware).

---

## 2. Verified Apple Silicon HVF Hardware Parameters

Before finalizing the physical memory map and API contracts, we empirically probed `Hypervisor.framework` on this Apple Silicon macOS host (macOS 27.2.1 SDK):

| Parameter | Observed Value | Design Implication |
| :--- | :--- | :--- |
| Host page size (`_SC_PAGESIZE`) | `16384` (16 KiB) | `AlignedDramBuffer` must align DRAM to `>= 16 KiB` for zero-copy `hv_vm_map`. |
| `hv_vm_get_max_vcpu_count` | `64` | Easily covers `prism::kMaxCpus` (`8`). |
| `hv_vm_config_get_default_ipa_size` | `36` bits (64 GiB) | Covers default `kPcieMmio64DefaultBase` (`0x4'0000'0000`, 16..32 GiB). |
| `hv_vm_config_get_max_ipa_size` | `40` bits (1 TiB) | Configure `min(max_ipa, 40)` via `hv_vm_config_set_ipa_size` and validate `pcie_mmio64_base + pcie_mmio64_size <= (1ULL << configured_ipa_bits)` in `Machine::Create`. |
| `hv_gic_get_distributor_{size,align}` | `0x10000` (64 KiB) / `0x10000` | Matches `kGicdBase = 0x0800'0000` (`64 KiB`). |
| `hv_gic_get_msi_region_{size,align}` | `0x10000` (64 KiB) / `0x10000` | Fits cleanly at QEMU's `VIRT_GIC_V2M` address `0x0802'0000` (`64 KiB`). |
| `hv_gic_get_redistributor_{region,single,align}` | `0x2000000` (32 MiB) / `0x20000` (128 KiB) / `0x10000` | **Critical finding:** Apple reserves a 32 MiB architectural redistributor region. Placing HVF `GICR` at `0x0C00'0000` (`[0x0C00'0000, 0x0E00'0000)`) guarantees zero overlap with `PL011` (`0x0900'0000`), `PL031` (`0x0901'0000`), `VirtIO-MMIO` (`0x0A00'0000`), and `PCIe MMIO32` (`0x1000'0000`). |
| `hv_gic_get_spi_interrupt_range` | `base = 32`, `count = 988` (`32..1019`) | Peripheral SPIs (`33..55`) + GICv2m MSI range (`128..255`, 128 MSI vectors) fit cleanly with huge headroom. |
| `HV_GIC_REG_GICM_TYPER` (for `128, 128`) | `0x80800080` (`spi_base=128`, `num_spis=128`) | Exact ARM GICv2m `MSI_TYPER` format consumed directly by Linux `drivers/irqchip/irq-gic-v2m.c` (`GICM_SET_SPI_NSR = +0x040`). |
| Ad-hoc `codesign --entitlements` | `hv_vm_create` returns `HV_SUCCESS` | Local CMake `POST_BUILD` signing works without an Apple Developer certificate. |

---

## 3. Architectural Placement & 6-Library DAG

All new code fits strictly inside the existing 6 static libraries and 4-layer include DAG:

```mermaid
flowchart TD
    L4["Layer 4: CLI (src/main.cpp)"]
    L3["Layer 3: prism_machine (Machine, ArmVirtBoard, accel/)"]
    L2["Layer 2: prism_hw (PL011, PL031, PCIe, VirtIO, Gicv3)"]
    L1H["Layer 1: prism_host (io/, fs/, net/, display/, audio/, virt/)"]
    L1J["Layer 1: prism_jit (JIT / IR)"]
    L1D["Layer 1: prism_debug (GDB RSP)"]
    L0["Layer 0: prism_core (AddressSpace, CpuState, A64Mmu)"]

    L4 --> L3
    L4 --> L1H
    L4 --> L0
    L3 --> L2
    L3 --> L1H
    L3 --> L1J
    L3 --> L1D
    L3 --> L0
    L2 --> L1H
    L2 --> L0
    L1H --> L0
    L1J --> L0
    L1D --> L0
```

### Module & File Layout

| Library | New / Updated Files | Responsibility |
| :--- | :--- | :--- |
| `prism_core` (Layer 0) | `src/core/mmu/address_space.hpp` (edit)<br>`src/core/stats.hpp` (edit) | Upgrade `AlignedDramBuffer` alignment to `16 KiB` (`kDramPageAlign`); add optional VM-exit counters (`vm_exits`, `mmio_exits`, `hypercall_exits`, `sysreg_exits`, `canceled_exits`) to `ExecStats`. |
| `prism_host` (Layer 1) | `src/host/virt/hypervisor.hpp` (new)<br>`src/host/virt/hypervisor.cpp` (new)<br>`src/host/virt/hvf/hvf_vm.hpp` (new)<br>`src/host/virt/hvf/hvf_vm.cpp` (new)<br>`src/host/virt/hvf/hvf_vcpu.cpp` (new)<br>`src/host/CMakeLists.txt` (edit) | Platform-neutral `HypervisorVm`/`HypervisorVcpu` contracts + factory; Apple Silicon HVF VM, `hv_gic`, and vCPU implementation. Links `Hypervisor.framework` as `PRIVATE`. |
| `prism_machine` (Layer 3) | `src/machine/accel/hypervisor_irq_controller.hpp/.cpp` (new)<br>`src/machine/accel/accel_execution_engine.hpp/.cpp` (new)<br>`src/machine/execution_engine.hpp` (edit)<br>`src/machine/arch_cpu.hpp` (edit)<br>`src/machine/arch/aarch64/aarch64_cpu.hpp/.cpp` (edit)<br>`src/machine/platform_board.hpp` (edit)<br>`src/machine/boards/arm_virt/arm_virt_map.hpp` (edit)<br>`src/machine/boards/arm_virt/arm_virt_fdt.hpp/.cpp` (edit)<br>`src/machine/boards/arm_virt/arm_virt_board.hpp/.cpp` (edit)<br>`src/machine/board_factory.hpp/.cpp` (edit)<br>`src/machine/smp_coordinator.hpp/.cpp` (edit)<br>`src/machine/gdb_adapter.hpp/.cpp` (edit)<br>`src/machine/gdb_session_controller.hpp/.cpp` (edit)<br>`src/machine/machine.hpp/.cpp` (edit)<br>`src/machine/CMakeLists.txt` (edit) | `HypervisorIrqController` (`PlatformIrqController` -> `HypervisorVm`), `AccelExecutionEngine` (`ExecutionEngine` -> `HypervisorVcpu` + MMIO/PSCI/GDB bridge), `ArmVirtBoard` external-IRQ + GICv2m FDT support, board-neutral `BuildHypervisorIrqChipConfig` in `board_factory`, `SmpCoordinator` owning-thread safepoint task & kick hooks, GDB HW BP/WP capacity & alignment, `Machine` HVF orchestration. |
| CLI & Packaging | `src/main.cpp` (edit)<br>`CMakeLists.txt` (edit)<br>`tests/CMakeLists.txt` (edit)<br>`packaging/prism.entitlements` (new)<br>`scripts/check_include_dag.py` (edit)<br>`scripts/linux.py` (edit) | `--exec hvf` CLI option, automatic `codesign` entitlement step on macOS ARM64 (`prism` and HVF unit test target before `gtest_discover_tests`), `"Hypervisor/"` added to `FORBIDDEN_PUBLIC_PREFIXES`, benchmark/run script support. |

### Header Hygiene Guarantees

- **Zero `<Hypervisor/...>` headers in ANY `.hpp` under `src/`**: All Apple `Hypervisor.framework` includes stay strictly inside `src/host/virt/hvf/*.cpp` (even `hvf_vm.hpp` uses `uint64_t` / opaque helpers instead of `hv_vcpu_t`). `scripts/check_include_dag.py` adds `"Hypervisor/"` to `FORBIDDEN_PUBLIC_PREFIXES` (mirroring `"AudioToolbox/"`).
- **Generic `src/machine/*.{hpp,cpp}` stays 100% arch- and board-neutral**:
  - `machine.cpp` never includes `arm_virt_map.hpp`, `core/arch/*`, `hw/intc/*`, or `machine/arch/*`.
  - `board_factory.hpp/.cpp` (the sole composition root exempt in `MACHINE_GENERIC_ARCH_EXEMPT_FILES`) exposes `BuildHypervisorIrqChipConfig(GuestArch, BoardKind)` and `CreateHypervisorIrqController(HypervisorVm&, const HypervisorIrqChipConfig&)` returning `std::unique_ptr<PlatformIrqController>`, while `platform_board.hpp` only forward-declares `class PlatformIrqController;`.
  - Concrete AArch64 headers (`core/arch/aarch64/*`, `machine/arch/aarch64/aarch64_cpu.hpp`) are included only inside `src/machine/accel/accel_execution_engine.cpp`.
- **`src/hw/` stays completely untouched**: `HypervisorIrqController` implements `PlatformIrqController` inside `src/machine/accel/`, so `src/hw/` requires zero new dependencies on `host/virt/`.

---

## 4. Host Hypervisor Abstraction (`src/host/virt/hypervisor.hpp`)

The abstraction models what both **macOS HVF** and **Linux KVM** natively provide, avoiding Apple-specific types in public headers.

### 4.1 Capabilities, Configuration, and Register Snapshots

```cpp
enum class HypervisorBackendKind : uint8_t {
  NONE = 0,
  HVF = 1,   // macOS Apple Silicon Hypervisor.framework
  KVM = 2,   // Reserved for future Linux /dev/kvm backend
};

struct HypervisorGicCaps {
  bool supported = false;
  uint64_t dist_size = 0;
  uint64_t dist_align = 0;
  uint64_t redist_region_size = 0;
  uint64_t redist_single_size = 0;
  uint64_t redist_align = 0;
  uint64_t msi_region_size = 0;
  uint64_t msi_align = 0;
  uint32_t spi_base = 32U;
  uint32_t spi_count = 0U;
};

struct HypervisorCapabilities {
  HypervisorBackendKind backend = HypervisorBackendKind::NONE;
  bool available = false;
  uint32_t max_vcpus = 0U;
  uint32_t max_ipa_bits = 0U;
  uint32_t default_ipa_bits = 0U;
  size_t host_page_size = 4096U;
  uint32_t hw_breakpoints = 0U;
  uint32_t hw_watchpoints = 0U;
  HypervisorGicCaps in_kernel_gic{};
};

struct HypervisorVmConfig {
  GuestArch arch = GuestArch::AARCH64;
  uint32_t num_cpus = 1U;
  uint32_t ipa_bits = 40U;  // Clamped to host `max_ipa_bits`.
  bool enable_in_kernel_gic = true;
};

struct HypervisorIrqChipConfig {
  uint64_t gicd_base = 0ULL;
  uint64_t gicr_base = 0ULL;
  uint64_t gicr_size = 0ULL;
  uint64_t msi_base = 0ULL;
  uint32_t msi_spi_base = 0U;
  uint32_t msi_spi_count = 0U;
};
```

### 4.2 AArch64 vCPU State & Debug Contracts

Pure C++20 POD structs decouple register synchronization from `<Hypervisor/hv_vcpu_types.h>` (and future `<linux/kvm.h>`):

```cpp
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

struct A64HwBreakpoint {
  uint64_t addr = 0ULL;
  bool enabled = false;
};

struct A64HwWatchpoint {
  uint64_t addr = 0ULL;
  uint8_t size = 4U;  // 1, 2, 4, or 8 bytes; must not cross an 8-byte boundary
  bool read = false;
  bool write = false;
  bool enabled = false;
};

struct A64DebugConfig {
  bool trap_debug_exceptions = false;    // Enabled ONLY when BPs, WPs, or single_step are armed
  bool trap_debug_reg_accesses = false;  // Enabled whenever GDB is attached (suppresses Linux resets)
  bool single_step = false;
  std::vector<A64HwBreakpoint> breakpoints;
  std::vector<A64HwWatchpoint> watchpoints;
};
```

### 4.3 `VmExit` Tagged Representation

```cpp
enum class VmExitReason : uint8_t {
  CANCELED = 0,          // Asynchronous kick via `KickVcpu` / `KickAllVcpus`
  MMIO = 1,              // Unmapped IPA Data Abort (`EC = 0x24`)
  HYPERCALL = 2,         // `HVC` (`EC = 0x16`) or `SMC` (`EC = 0x17`)
  SYSREG = 3,            // Trapped `MRS` / `MSR` (`EC = 0x18`)
  WFI = 4,               // Trapped `WFI` / `WFE` (`EC = 0x01`, fallback)
  DEBUG_BREAKPOINT = 5,  // Hardware breakpoint (`EC = 0x30`/`0x31`) or `BRK` (`EC = 0x3C`)
  DEBUG_STEP = 6,        // Hardware single-step (`EC = 0x32`/`0x33`)
  DEBUG_WATCHPOINT = 7,  // Hardware watchpoint (`EC = 0x34`/`0x35`)
  UNKNOWN = 8,           // Unexpected exception syndrome
};

struct VmExit {
  VmExitReason reason = VmExitReason::UNKNOWN;
  uint64_t syndrome = 0ULL;          // Raw ESR_EL2
  uint64_t virtual_address = 0ULL;   // FAR_EL2
  uint64_t physical_address = 0ULL;  // IPA (Data Abort / Watchpoint)

  // Populated for `MMIO`:
  bool mmio_is_write = false;
  bool mmio_isv = false;             // `true` when hardware decoded `size`/`srt`/`sign_extend`
  bool mmio_sign_extend = false;     // `SSE`
  bool mmio_sf = false;              // `SF` (64-bit sign extension target)
  bool mmio_cm = false;              // `CM` (`ISS[8]` cache maintenance, e.g. `DC ZVA`)
  bool mmio_s1ptw = false;           // `S1PTW` (`ISS[7]` Stage-1 table walk fault)
  uint8_t mmio_size = 0U;            // 1, 2, 4, or 8 bytes (when `mmio_isv == true`)
  uint8_t mmio_reg = 31U;            // `SRT` (`0..30`, `31 = XZR`)

  // Populated for `HYPERCALL`:
  bool hypercall_is_smc = false;
  uint16_t hypercall_imm16 = 0U;

  // Populated for `SYSREG`:
  bool sysreg_is_read = false;       // `true` = `MRS`, `false` = `MSR`
  uint8_t sysreg_rt = 31U;
  uint8_t sysreg_op0 = 0U;
  uint8_t sysreg_op1 = 0U;
  uint8_t sysreg_crn = 0U;
  uint8_t sysreg_crm = 0U;
  uint8_t sysreg_op2 = 0U;

  // Populated for `DEBUG_WATCHPOINT`:
  bool watchpoint_is_write = false;  // `WNR` (`ISS[6]`)
};
```

### 4.4 `HypervisorVcpu` and `HypervisorVm` Interfaces

```cpp
class HypervisorVcpu {
 public:
  virtual ~HypervisorVcpu() = default;

  virtual uint32_t CpuId() const noexcept = 0;

  // Enters guest execution on the owning thread until the next VM-exit.
  virtual Result<VmExit> Run() = 0;

  // Fast single-register accessors for hot MMIO / sysreg / PC updates.
  virtual Status GetGpr(uint8_t reg, uint64_t& val_out) const = 0;
  virtual Status SetGpr(uint8_t reg, uint64_t val) = 0;
  virtual Status GetPc(uint64_t& pc_out) const = 0;
  virtual Status SetPc(uint64_t pc) = 0;
  virtual Status AdvancePc(uint64_t delta = 4ULL) = 0;

  // Full state synchronization (boot, PSCI CPU_ON, GDB safepoints, teardown).
  virtual Status GetCoreRegs(A64VcpuCoreRegs& out) const = 0;
  virtual Status SetCoreRegs(const A64VcpuCoreRegs& regs) = 0;
  virtual Status GetSysRegs(A64VcpuSysRegs& out) const = 0;
  virtual Status SetSysRegs(const A64VcpuSysRegs& regs) = 0;

  // Programs hardware debug traps, breakpoints, watchpoints, and single-step.
  virtual Status ConfigureDebug(const A64DebugConfig& cfg) = 0;

  // Resets architectural EL1h boot registers (`PC`, `X0`, `CPSR`, `MPIDR_EL1`,
  // `SCTLR_EL1`, `VBAR_EL1`, virtual & physical timers) on the owning thread.
  virtual Status ResetToBoot(uint64_t entry_pc, uint64_t x0_arg) = 0;
};

class HypervisorVm {
 public:
  virtual ~HypervisorVm() = default;

  virtual HypervisorBackendKind Backend() const noexcept = 0;
  virtual const HypervisorCapabilities& Capabilities() const noexcept = 0;
  virtual uint32_t ConfiguredIpaBits() const noexcept = 0;

  // Maps/unmaps host-page-aligned guest physical memory regions.
  virtual Status MapMemory(void* host_ptr, uint64_t guest_ipa, size_t size,
                           bool writable, bool executable) = 0;
  virtual Status UnmapMemory(uint64_t guest_ipa, size_t size) = 0;

  // Configures the in-kernel interrupt controller (must be called BEFORE any
  // `CreateVcpu` call on macOS HVF).
  virtual Status CreateIrqChip(const HypervisorIrqChipConfig& cfg) = 0;
  virtual Status SetSpi(uint32_t intid, bool level) = 0;
  virtual Status SendMsi(uint64_t msi_addr, uint32_t intid) = 0;
  virtual Status ResetIrqChip() = 0;

  // Creates a vCPU bound to the CURRENT calling OS thread.
  virtual Result<std::unique_ptr<HypervisorVcpu>> CreateVcpu(uint32_t cpu_id) = 0;

  // Thread-safe asynchronous kick forcing vCPU(s) to exit `Run()` with `CANCELED`.
  virtual void KickVcpu(uint32_t cpu_id) noexcept = 0;
  virtual void KickAllVcpus() noexcept = 0;

  // Tears down and recreates the underlying VM + in-kernel GIC + all registered
  // memory mappings during warm reboot (REQUIRES all `HypervisorVcpu` instances
  // to be destroyed first).
  virtual Status ResetVm() = 0;
};

HypervisorCapabilities QueryHostHypervisorCapabilities();
Result<std::unique_ptr<HypervisorVm>> CreateHostHypervisorVm(const HypervisorVmConfig& cfg);
```

> **KVM Future-Proofing Note:** On Linux ARM64 KVM, `KvmVm` maps directly to `KVM_CREATE_VM` + `KVM_SET_USER_MEMORY_REGION` + `KVM_CREATE_DEVICE(KVM_DEV_TYPE_ARM_VGIC_V3)` + `KVM_CREATE_VCPU` + `pthread_kill(SIGUSR1)` for `KickVcpu`, and `KvmVcpu::Run()` translates `KVM_EXIT_MMIO` / `KVM_EXIT_SYSTEM_EVENT` / `KVM_EXIT_DEBUG` into the exact same `VmExit` struct.

---

## 5. Apple Silicon HVF Implementation (`src/host/virt/hvf/`)

### 5.1 Capability Probing & Process-Wide Single-VM Ownership

1. **`QueryHostHypervisorCapabilities()`**:
   - Queries `sysconf(_SC_PAGESIZE)`, `hv_vm_get_max_vcpu_count`, `hv_vm_config_get_default_ipa_size`, `hv_vm_config_get_max_ipa_size`, and `hv_gic_get_*`.
   - Queries hardware debug register counts without creating a VM via `hv_vcpu_config_create()` + `hv_vcpu_config_get_feature_reg(cfg, HV_FEATURE_REG_ID_AA64DFR0_EL1, &dfr0)` + `os_release(cfg)`:
     - `hw_breakpoints = ((dfr0 >> 12) & 0xFU) + 1U`
     - `hw_watchpoints = ((dfr0 >> 20) & 0xFU) + 1U`
   - Releases every OS object (`hv_vm_config_t`, `hv_gic_config_t`, `hv_vcpu_config_t`) via `os_release()` in RAII guards.
   - Maps `HV_DENIED` from `hv_vm_create()` to an explicit, actionable error message stating that the binary requires the `com.apple.security.hypervisor` entitlement (`codesign --entitlements packaging/prism.entitlements --force -s - build/prism`).
2. **Process-Wide Single-VM Guard**:
   - Apple's `Hypervisor.framework` enforces at most one live VM per process (`hv_vm_create` returns `HV_BUSY` otherwise). `HvfVm` guards creation with a process-wide `std::atomic<bool> g_hvf_vm_active`, returning `ErrorCode::BUSY` on accidental concurrent creation and resetting cleanly in `~HvfVm()`.
3. **`ResetVm()` Warm-Reboot Lifecycle**:
   - `HvfVm` records all mapped memory slots (`std::vector<MappedSlot>`) and the active `HypervisorIrqChipConfig`.
   - When `ResetVm()` runs (strictly after all worker threads have joined and destroyed their `HvfVcpu` instances so `active_vcpu_count_ == 0`), it calls `hv_vm_destroy()`, recreates `hv_vm_create(vm_config)` with `ipa_bits = min(requested, max_ipa)`, recreates `hv_gic_create(gic_config)`, and re-applies every `hv_vm_map(...)` slot.
   - Strictly obeys Apple's `hv_gic` contract (*"Once the virtual machine vcpus are running, its topology is considered final. Destroy vcpus only when you are tearing down the virtual machine."*).

### 5.2 Thread-Safe vCPU Registry & `KickAllVcpus()`

`hv_vcpus_exit(hv_vcpu_t* vcpus, uint32_t count)` is safe from any host thread provided no vCPU handle is concurrently destroyed by `hv_vcpu_destroy`:

- `HvfVm` protects its live vCPU table with `std::shared_mutex vcpu_mu_`:
  - `CreateVcpu(cpu_id)` acquires an exclusive lock, registers `{cpu_id -> hv_vcpu_t}`, and increments `active_vcpu_count_`.
  - `~HvfVcpu()` acquires an exclusive lock on `vcpu_mu_`, removes `cpu_id`, calls `hv_vcpu_destroy(vcpu_)` on its owning thread, and decrements `active_vcpu_count_`.
  - `KickVcpu(cpu_id)` / `KickAllVcpus()` acquires a shared lock on `vcpu_mu_`, collects active `hv_vcpu_t` handles into a stack `std::array<hv_vcpu_t, kMaxCpus>`, and invokes `hv_vcpus_exit(...)` while holding the shared lock.
- **Zero I/O Exit Storms**: `KickAllVcpus()` is **NOT** wired into `NotifyWakeAll()` (which fires on every async VirtIO-blk/fs completion via `board_cfg.on_irq_wake`!). Under `hv_gic`, `hv_gic_set_spi` / `hv_gic_send_msi` already wakes guest `WFI` directly in hardware. `NotifyWakeAll()` continues waking `wake_cv_` only (for secondary CPUs parked in `WaitWhilePoweredOff` awaiting `PSCI CPU_ON`), while `KickAllVcpus()` is invoked strictly on:
  - `SmpCoordinator::RequestStop()`
  - `SmpCoordinator::RequestReboot()`
  - `SmpCoordinator::RunAtSafepoint()` (strictly **outside** `safepoint_mu_` so `safepoint_mu_` remains a leaf lock!)
  - `SIGINT` and GDB socket readiness wakeups.

### 5.3 `hv_gic` Startup & Abort-Safe Topology Finalization Barrier

Apple's `hv_gic` requires all vCPUs to be created and have `MPIDR_EL1` configured before any vCPU runs (including before an initial `--gdb` pause can single-step CPU 0!):

```mermaid
sequenceDiagram
    participant Main as Machine::Run (CPU 0 thread)
    participant Wk as Worker Threads (CPU 1..N-1)
    participant HVF as HvfVm / hv_gic

    Main->>HVF: CreateHostHypervisorVm + CreateIrqChip + MapMemory(DRAM)
    Main->>Wk: Spawn worker threads (1..N-1)
    par All N CPU threads simultaneously
        Main->>HVF: OnThreadStart(0): hv_vcpu_create + MPIDR_EL1(0) + sync boot regs
        Wk->>HVF: OnThreadStart(k): hv_vcpu_create + MPIDR_EL1(k)
    end
    Main-->>Wk: Abort-safe N-thread StartupBarrier (error wakes all immediately)
    Wk->>Wk: Park in SmpCoordinator::WaitWhilePoweredOff()
    opt --gdb initial pause (boot_idx == 0 && gdb_->WaitOnStart())
        Main->>Main: Serve EnterInitialPause() on CPU 0 (all N vCPUs live & parked!)
    end
    Main->>HVF: CPU 0 enters RunSlice() -> hv_vcpu_run() (boots Linux)
    Main->>Wk: Guest calls PSCI CPU_ON(k, entry, ctx) -> wake_cv_
    Wk->>HVF: ResetToBoot(entry, ctx) on thread k -> hv_vcpu_run()
```

Key architectural register initialization details:
- **`MPIDR_EL1`**: `0x8000'0000ULL | (cpu_id & 0xFFULL)` (bit 31 RES1, `U = 0`, `Aff0 = cpu_id`), matching FDT `/cpus/cpu@<c>/reg = <c>`.
- **`SCTLR_EL1` reset**: Read the host hardware default value returned by `hv_vcpu_create()` (preserving exact M1–M4 RES1 bits!) and clear `M | A | C | SA | SA0 | I | WXN | EE | E0E` (`~0x0308'101FULL` masked safely for architectural EL1h boot with MMU/caches off), plus set `CPACR_EL1.FPEN = 0b11` (`0x30'0000ULL`, enabling FP/SIMD at EL1/EL0).
- **Timers on reset**: Clear both `HV_SYS_REG_CNTV_CTL_EL0 = 0` AND `HV_SYS_REG_CNTP_CTL_EL0 = 0` (physical timer is active under `hv_gic`) on `ResetToBoot`, so PSCI-restarted CPUs never inherit stale timer interrupts.
- **Abort-Safe Barrier**: `AccelStartupBarrier` tracks `arrived_`, `target_`, and `aborted_` under a mutex + `condition_variable`. If any thread fails `CreateVcpu()`, it calls `Abort()` which wakes all sibling threads immediately with an error instead of deadlocking.

### 5.4 VM-Exit Handling Matrix

| HVF Exit | Syndrome (`EC`) | Action in `HvfVcpu` / `AccelExecutionEngine` | PC Advance |
| :--- | :--- | :--- | :--- |
| `HV_EXIT_REASON_CANCELED` | N/A | Return `VmExitReason::CANCELED`; `RunSlice` breaks cleanly so `Machine::RunCpuLoop` checks `StopRequested`, `CheckSafepoint`, or `PollPrimarySocket`. | None |
| `HV_EXIT_REASON_EXCEPTION` | `0x24` (`ISV == 1`) | Fast path: decode `SAS` (`1 << ((iss >> 22) & 3)`), `SSE`, `SRT`, `SF`, `WNR`. Dispatch `bus_.ReadPhys` / `bus_.WritePhys` at `exit.physical_address`. On read, apply `SSE`/`SF` sign-extension if set and write `SRT` (ignore if `SRT == 31`). | `PC += 4` |
| `HV_EXIT_REASON_EXCEPTION` | `0x24` (`ISV == 0`) | Check `S1PTW` (`ISS[7]`) first (reject/report fatal table-walk fault into MMIO). Otherwise sync `CPSR -> pstate`, `TTBR0/1_EL1`, `TCR_EL1`, `SCTLR_EL1`, `MAIR_EL1`, `SP_EL0`/`SP_EL1` into `Aarch64Cpu` (bypassing/flushing `SoftTlb`), translate `PC` -> PA via `A64Mmu`, fetch 32-bit guest insn from DRAM, decode scalar A64 load/store (pre/post-index writeback, unsigned/unscaled, `LDP`/`STP` GPRs), perform MMIO on `bus_`, and apply writeback. | `PC += 4` |
| `HV_EXIT_REASON_EXCEPTION` | `0x16` (`HVC64`) | Sync `X0..X7` -> `CpuState`, call `ctx.arch->HandleHypercall(ctx.cpu, imm16, /*is_smc=*/false)` -> `ArmPsciController::HandleCall`, clear `wfi_requested` (see §7.2), write `X0..X3` back. **ARM64 hardware already sets `ELR_EL2 = HVC_PC + 4` on `HVC` — do NOT advance PC!** | **None (HW advanced)** |
| `HV_EXIT_REASON_EXCEPTION` | `0x17` (`SMC64`) | Same PSCI dispatch with `is_smc = true`. **Trapped `SMC` saves the `SMC` instruction's own PC in `ELR_EL2`, so VMM MUST advance `PC += 4`!** | `PC += 4` |
| `HV_EXIT_REASON_EXCEPTION` | `0x18` (Trapped `MSR`/`MRS`) | Decode `op0/op1/crn/crm/op2/rt/dir`. Handle `OSLAR_EL1` (WI), `OSLSR_EL1` (RO `0x8` = OS lock implemented, unlocked), `OSDLR_EL1` (RAZ/WI), `DBGPRCR_EL1`/`DBGAUTHSTATUS_EL1` (RAZ/WI), guest debug reg traps (`MDSCR_EL1`/`DBGB*`/`DBGW*` when GDB traps debug regs: RAZ/WI so Linux cannot wipe GDB breakpoints!), PMU regs (RAZ/WI), and safe RAZ/WI fallback (logged under `--trace trap`). | `PC += 4` |
| `HV_EXIT_REASON_EXCEPTION` | `0x01` (`WFI`/`WFE`) | Rare fallback under `hv_gic`; advance `PC += 4` and continue. | `PC += 4` |
| `HV_EXIT_REASON_EXCEPTION` | `0x30`/`0x31` (HW BP) or `0x3C` (`BRK`) | Sync full state -> `CpuContext`, return `SliceOutcome{.hit_breakpoint = true}`. | None |
| `HV_EXIT_REASON_EXCEPTION` | `0x32`/`0x33` (SW Step) | Clear `MDSCR_EL1.SS` + `CPSR.SS`, sync full state -> `CpuContext`, return from `StepOne`. | None |
| `HV_EXIT_REASON_EXCEPTION` | `0x34`/`0x35` (HW WP) | Record `WatchpointHit` (`FAR_EL2`, `WNR` -> READ/WRITE) in `Aarch64Cpu`, sync full state -> `CpuContext`, return `SliceOutcome{.hit_watchpoint = true}`. | None |
| `HV_EXIT_REASON_VTIMER_ACTIVATED` | N/A | Defensive no-op under `hv_gic` (XNU routes vtimer directly to GIC PPI 27). | None |

> **Unmapped MMIO Rule:** Matching QEMU `virt` and our JIT `ReadPhys`/`WritePhys`, guest accesses to unmapped MMIO addresses return `0` on read and ignore writes (RAZ/WI) while advancing `PC += 4` (logged under `--trace trap`), so Linux PCIe ECAM probing over empty device slots behaves identically to JIT mode.

---

## 6. Memory, Board, GICv2m, and FDT Changes

### 6.1 16 KiB DRAM Alignment (`src/core/mmu/address_space.hpp`)

- Upgrade `AlignedDramBuffer` alignment from `kPageSize` (`4 KiB`) to `kDramPageAlign = 16384U` (`16 KiB`, an exact multiple of `4 KiB` on all platforms).
- `ram_mb` is always a multiple of `1 MiB` (multiple of `16 KiB`) and `arm_virt_map::kDramBase = 0x4000'0000ULL` is `1 GiB`-aligned — so `AddressSpace::DramHostPtr(kDramBase, dram_size)` maps directly into `hv_vm_map` with **zero copy and zero extra memory allocation**.
- `ReadPhys` / `WritePhys` / VirtIO DMA operate directly on the same coherent host RAM pages.

### 6.2 `arm_virt` Physical Map & GICv2m Layout (`arm_virt_map.hpp`)

Add the QEMU-aligned GICv2m MSI frame and HVF 32 MiB GICR aperture constants to `src/machine/boards/arm_virt/arm_virt_map.hpp`:

```cpp
// GICv2m MSI frame used when running with an in-kernel GIC without ITS
// (matching QEMU `VIRT_GIC_V2M` = `0x0802'0000`, 64 KiB).
inline constexpr uint64_t kGicv2mBase = 0x0802'0000ULL;
inline constexpr uint64_t kGicv2mSize = 0x0001'0000ULL;  // 64 KiB
inline constexpr uint32_t kGicv2mSpiBase = 128U;         // Full GIC SPI INTIDs 128..255
inline constexpr uint32_t kGicv2mSpiCount = 128U;

// Non-overlapping 32 MiB GICR aperture used with Apple `hv_gic`
// (`hv_gic_get_redistributor_region_size() == 0x2000000`), placed cleanly
// between VirtIO-MMIO (`0x0A00'0000`) and PCIe MMIO32 (`0x1000'0000`).
inline constexpr uint64_t kHvfGicrBase = 0x0C00'0000ULL;
inline constexpr uint64_t kHvfGicrSize = 0x0200'0000ULL;  // 32 MiB
```

Compile-time `static_assert` invariants verify zero overlap across the entire map:
- `GICD`: `0x0800'0000 .. 0x0801'0000` (64 KiB)
- `GICv2m`: `0x0802'0000 .. 0x0803'0000` (64 KiB, active under HVF)
- `GITS`: `0x0808'0000 .. 0x080A'0000` (128 KiB, active under JIT/IR)
- `GICR` (JIT/IR): `0x080A'0000 .. 0x080A'0000 + num_cpus * 128 KiB`
- `PL011`: `0x0900'0000 .. 0x0900'1000`
- `PL031`: `0x0901'0000 .. 0x0901'1000`
- `VirtIO-MMIO`: `0x0A00'0000 .. 0x0A00'8000`
- `GICR` (HVF): `0x0C00'0000 .. 0x0E00'0000` (32 MiB — matches `hv_gic_get_redistributor_region_size()`)
- `PCIe MMIO32`: `0x1000'0000 .. 0x3EFF'0000`
- `PCIe ECAM`: `0x3F00'0000 .. 0x4000'0000`
- `DRAM`: `0x4000'0000 ..`
- `PCIe MMIO64`: `0x4'0000'0000 .. 0x8'0000'0000` (above DRAM; validated against `configured_ipa_bits`)

### 6.3 FDT Generation (`arm_virt_fdt.hpp` & `arm_virt_fdt.cpp`)

Extend `ArmVirtFdtConfig`:

```cpp
enum class ArmMsiMode : uint8_t {
  NONE = 0,
  ITS = 1,     // Userspace Gicv3 + Gicv3Its (JIT / IR)
  GICV2M = 2,  // In-kernel hv_gic MSI frame (HVF)
};
```

- `/intc@8000000`:
  - `reg = <kGicdBase, kGicdSize, gicr_base, gicr_size>`. Under HVF, emit `kHvfGicrBase` (`0x0C00'0000`) and the full **`kHvfGicrSize` (`0x0200'0000`, 32 MiB)** matching `hv_gic_get_redistributor_region_size()` and QEMU `virt` (Linux `gic_iterate_rdists()` stops cleanly at `GICR_TYPER.Last == 1` regardless of slot order).
  - When `msi_mode == ITS`: emit existing `its@8080000` child node (`arm,gic-v3-its`) and `/pcie` `msi-map = <0 kPhandleIts 0 0x10000>`.
  - When `msi_mode == GICV2M`: emit `v2m@8020000` child node:
    ```dts
    v2m@8020000 {
        compatible = "arm,gic-v2m-frame";
        msi-controller;
        reg = <0x0 0x08020000 0x0 0x00010000>;
        phandle = <0x8003>;
    };
    ```
    and on `/pcie@3f000000`, emit `msi-parent = <kPhandleV2m>` (no `msi-map`).
- `/cpus/cpu@<c>`:
  - Keep `enable-method = "psci"`, `reg = <c>`.
  - Use `compatible = "arm,armv8"` under HVF (standard QEMU `-cpu host` convention on Apple Silicon so Linux does not apply Cortex-A57 errata workarounds to Apple Silicon).

### 6.4 `HypervisorIrqController` & `ArmVirtBoard` Wiring

`src/machine/accel/hypervisor_irq_controller.hpp` implements `PlatformIrqController`:

- `RegisterMmio(AddressSpace&)` -> returns `Status::Ok()` (in-kernel `hv_gic` handles its own IPA frames).
- `SetIrq(uint32_t spi_intid, bool level)` -> calls `vm_.SetSpi(spi_intid, level)`.
- `WriteMsi(uint64_t addr, uint32_t data, uint32_t /*requester_id*/)` -> validates `addr == cfg_.msi_base + 0x40ULL` and `data >= cfg_.msi_spi_base && data < cfg_.msi_spi_base + cfg_.msi_spi_count`; silently ignores uninitialized/out-of-range MSI-X writes (per `PlatformIrqController::WriteMsi` contract), otherwise calls `vm_.SendMsi(addr, data)`.
- `Reset()` -> calls `vm_.ResetIrqChip()`.
- `SetIrqWakeCallback(...)` -> no-op (`hv_gic` wakes guest `WFI` directly in hardware).

In `PlatformBoardConfig` (`platform_board.hpp`):
- Forward-declare `class PlatformIrqController;` (keeping `platform_board.hpp` free of `hw/intc/*`).
- Add `PlatformIrqController* external_irq_ctrl = nullptr;` and `bool use_in_kernel_gic = false;`.

In `ArmVirtBoard`:
- When `external_irq_ctrl != nullptr`:
  - `uart_`, `rtc_`, and `virtio_host_` bind to `*external_irq_ctrl` instead of internal `gic_`.
  - Internal `gic_` is NOT registered on `bus_` (avoiding IPA conflicts with `hv_gic`).
  - `CreateArchCpu()` passes `gic_target = nullptr` and skips `gic_.SetCpuTimerPoll(...)`.
  - `SyncCpuIrqLines()` is a no-op (in-kernel GIC injects IRQs directly).
  - `ResetDevices()` calls `external_irq_ctrl_->Reset()` instead of internal `gic_.Reset()`.
  - `BuildArmVirtFdt` uses `ArmMsiMode::GICV2M`, `gicr_base = kHvfGicrBase`, `gicr_size = kHvfGicrSize`, and `cpu_compatible = "arm,armv8"`.
- When `external_irq_ctrl == nullptr` (JIT / IR): behavior is **100% unchanged**.

---

## 7. `ExecutionEngine`, SMP, Warm Reboot, and GDB Integration

### 7.1 Minimal Lifecycle Extensions to `ExecutionEngine` & `ArchCpu`

Add default no-op virtual methods to `ExecutionEngine` (`src/machine/execution_engine.hpp`) so JIT and IR engines need zero boilerplate:

```cpp
// Invoked once at the start / end of each CPU's owning worker thread in `Machine::Run()`.
virtual Status OnThreadStart(CpuContext& /*ctx*/) { return Status::Ok(); }
virtual void OnThreadStop(CpuContext& /*ctx*/) {}

// Synchronizes accelerator vCPU state <-> `CpuContext` on the owning thread
// (for GDB safepoints, initial entry pause, and PSCI secondary CPU startup).
virtual void SyncStateToContext(CpuContext& /*ctx*/) {}
virtual void SyncStateFromContext(CpuContext& /*ctx*/) {}
virtual void OnCpuPoweredOn(CpuContext& /*ctx*/) {}
virtual bool IsHardwareAccelerated() const noexcept { return false; }
```

Add two tiny virtual hooks to `ArchCpu` (`src/machine/arch_cpu.hpp`):

```cpp
// Handles an architecture hypercall (`HVC` / `SMC`) invoked from a hardware
// virtualization exit, returning `true` if handled (e.g., ARM64 PSCI 1.1).
virtual bool HandleHypercall(CpuState& /*cpu*/, uint32_t /*imm16*/, bool /*is_smc*/) {
  return false;
}

// Exposes whether single-step watchpoint suppression is currently armed (used
// by HVF `StepOne` to temporarily mask hardware watchpoints).
virtual bool IsSuppressWatchpointsOnce() const noexcept { return false; }
```

And expose `SetLastWatchpointHit(WatchpointHit hit)` on `Aarch64Cpu` so `AccelExecutionEngine` records hardware watchpoint hits into the exact same slot read by `Machine::RunCpuLoop`.

### 7.2 `Machine::Create`, `Machine::Run`, and `PSCI CPU_SUSPEND`

1. **In `Machine::Create(cfg)`** (when `cfg.platform.exec_mode == ExecMode::HVF`):
   - Validate `arch == GuestArch::AARCH64 && board_kind == BoardKind::VIRT` and `virtio_fs_dax_mb == 0` (note: CLI defaults `virtio_fs_dax_mb` to `0` when `--exec hvf` unless explicitly passed, in which case validation returns a clear error).
   - Call `CreateHostHypervisorVm({.arch = AARCH64, .num_cpus = num_cpus, .ipa_bits = 40, .enable_in_kernel_gic = true})`.
   - Call `BuildHypervisorIrqChipConfig(cfg.platform.arch, cfg.platform.board_kind)` (from `board_factory.hpp`) and `hv_vm_->CreateIrqChip(irq_cfg)`.
   - Call `CreateHypervisorIrqController(*hv_vm_, irq_cfg)` (from `board_factory.hpp`) to own `hv_irq_ctrl_`.
   - Pass `board_cfg.external_irq_ctrl = hv_irq_ctrl_.get()` and `board_cfg.use_in_kernel_gic = true` into `CreateBoard(board_cfg)`.
   - Validate `pcie_mmio64_base + pcie_mmio64_size <= (1ULL << hv_vm_->ConfiguredIpaBits())` (or reject oversized `--ram-mb` cleanly on 36-bit-IPA hosts).
   - Map guest DRAM zero-copy into the VM via `hv_vm_->MapMemory(bus.DramHostPtr(dram_base, dram_size), dram_base, dram_size, true, true)`.
   - Wire `smp_->SetKickCpusCallback([this]() { hv_vm_->KickAllVcpus(); })` (invoked ONLY on stop, reboot, safepoint entry outside `safepoint_mu_`, `SIGINT`, and GDB socket readiness — **never** on `NotifyWakeAll()`).
   - Create one `AccelExecutionEngine` per CPU sharing `*hv_vm_`, `bus`, `gdb_` capability limits, and a shared abort-safe `AccelStartupBarrier`.

2. **In `Machine::Run()` & `Machine::RunCpuLoop(ctx, is_primary)`**:
   - **Startup ordering (fixes `EnterInitialPause()` topology bug)**:
     - In JIT/IR mode, `EnterInitialPause()` stays before spawning workers (unchanged).
     - In HVF mode (`is_hw_accel`), spawn all worker threads first; every CPU thread calls `ctx.engine->OnThreadStart(ctx)` (creating `hv_vcpu_t`, setting `MPIDR_EL1`, syncing initial boot registers from `CpuContext`) and synchronizes on the abort-safe N-thread `AccelStartupBarrier`.
     - Secondary threads immediately park in `WaitWhilePoweredOff()` (which participates in `CheckSafepoint()`).
     - On CPU 0, right after the startup barrier and before its first `RunSlice()`, if `boot_idx == 0 && gdb_ != nullptr && gdb_->WaitOnStart()`, serve `gdb_->EnterInitialPause()`! At this moment all N vCPUs exist with finalized `hv_gic` topology and secondary CPUs are cleanly parked, so GDB can inspect registers, set breakpoints, and even `stepi` CPU 0 immediately!
   - **RAII teardown**: `CpuExitGuard` calls `ctx.engine->OnThreadStop(ctx)` strictly before `smp.MarkCpuExited()`, syncing final registers and calling `hv_vcpu_destroy` on the owning thread on every exit path.
   - **Always-consistent state sync (fixes safepoint leader & follower staleness)**:
     - `AccelExecutionEngine::RunSlice()` handles hot exits (MMIO, HVC/SMC, sysregs) internally without returning to `RunCpuLoop()`, returning only on slow control transitions (`CANCELED`, breakpoint, watchpoint, PSCI stop/power-off, safepoint).
     - Therefore `RunSlice()` **always** syncs `CpuContext -> vcpu_` + refreshes `A64DebugConfig` before entering its `hv_vcpu_run()` loop and **always** syncs `vcpu_ -> CpuContext` before returning!
     - This guarantees `ctx.cpu.pc` and all registers are ALWAYS up to date at `machine.cpp:705`, inside `PollPrimarySocket()`, for the safepoint leader in `EnterStop()`, and for followers inside `CheckSafepoint()` / `RunAtSafepoint()`.
   - **`PSCI CPU_SUSPEND` handling (fixes userspace `HandleWfiIdle()` hang)**:
     - `ArmPsciController::HandleCall()` sets `wfi_requested = true` on `PSCI CPU_SUSPEND`. Under HVF, `AccelExecutionEngine` clears `ctx.arch->ClearWfiRequested()` immediately after `HandleHypercall()` (and `RunCpuLoop()` skips `HandleWfiIdle()` when `ctx.engine->IsHardwareAccelerated()`), treating `PSCI CPU_SUSPEND` as an immediate shallow-standby `PSCI_SUCCESS` return while normal guest `WFI` executes natively in XNU's `hv_gic`.
   - **`PSCI CPU_ON`**: When `ctx.arch->ConsumePendingPowerOn(ctx)` returns `true` on a waking secondary CPU, call `ctx.engine->OnCpuPoweredOn(ctx)` which resets the thread's `hv_vcpu_t` (`ResetToBoot(ctx.cpu.pc, ctx.cpu.x[0])`) and clears `CNTV_CTL_EL0` / `CNTP_CTL_EL0`.

3. **In `Machine::PerformWarmReboot()`**:
   - All worker threads have exited `RunCpuLoop` (`OnThreadStop` destroyed all `hv_vcpu_t`, so `active_vcpu_count_ == 0`) and joined.
   - Call `hv_vm_->ResetVm()` (destroys & recreates `hv_vm` + `hv_gic` + re-maps DRAM cleanly).
   - Reset board devices, reload boot images into DRAM, reset `CpuContext`s, and enter the next `Machine::Run()` pass cleanly.

4. **Destruction Order in `Machine` (`machine.hpp`)**:
   - Declare `hv_vm_` and `hv_irq_ctrl_` **before** `board_` and `cpus_` so reverse destruction tears down `gdb_` -> `smp_` -> `cpus_` -> `board_` -> `hv_irq_ctrl_` -> `hv_vm_`.

### 7.3 All-Stop Multi-CPU GDB Support Under HVF

```mermaid
sequenceDiagram
    participant GDB as GDB Client
    participant Ctrl as GdbSessionController (CPU 0)
    participant SMP as SmpCoordinator
    participant Wk as HVF vCPU k (Owner Thread)

    GDB->>Ctrl: Ctrl-C / Breakpoint / Step
    Ctrl->>SMP: RunAtSafepoint() -> KickAllVcpus() (outside safepoint_mu_)
    Wk->>Wk: RunSlice exits (syncs vcpu_ -> CpuContext) -> parks in CheckSafepoint()
    Ctrl->>Ctrl: All CPUs parked; read/write CpuContext & DRAM
    alt Single-step on sibling CPU k
        Ctrl->>SMP: RunOnParkedCpu(k, StepOne)
        SMP->>Wk: Wake parked CPU k (keep all other CPUs parked!)
        Wk->>Wk: SyncStateFromContext -> HW StepOne on owner thread -> SyncStateToContext
        Wk-->>Ctrl: Signal step done & return to parked wait
    else Continue (c)
        Ctrl->>SMP: Release safepoint
        Wk->>Wk: RunSlice entry syncs CpuContext -> vcpu_ + updates HW BPs/WPs -> hv_vcpu_run()
    end
```

All four HVF hardware-debug subtleties are explicitly handled:
1. **Suppress guest debug-register wipes**: Whenever `--gdb` is enabled, set `trap_debug_reg_accesses = true` (`hv_vcpu_set_trap_debug_reg_accesses(vcpu, true)`). Guest writes to `MDSCR_EL1`, `DBGBCR*`, `DBGBVR*`, `DBGWCR*`, `DBGWVR*` (such as Linux `hw_breakpoint_reset()` during boot) trap as `EC = 0x18` and are handled as RAZ/WI so Linux cannot silently clear GDB's breakpoints or watchpoints.
2. **Prevent infinite loops on unexpected guest `BRK`**: Enable `trap_debug_exceptions = true` (`hv_vcpu_set_trap_debug_exceptions`) **only** when at least one breakpoint, watchpoint, or `single_step` is currently armed — so an unrelated guest `BRK` (e.g., Linux `WARN_ON`) when no GDB breakpoints are armed delivers normally to guest EL1 instead of trapping infinitely.
3. **Robust `StepOne()` semantics**:
   - Loop past any latched `HV_EXIT_REASON_CANCELED` (caused by `KickAllVcpus()` during `RunAtSafepoint()`!) unless `should_stop()` is true.
   - Temporarily disable all hardware breakpoints in `ConfigureDebug` during `StepOne()` so `step_over_if_bp_or_watch` advances past the breakpoint PC cleanly without re-hitting `EC = 0x30` forever.
   - Temporarily disable hardware watchpoints during `StepOne()` when `ctx.arch->IsSuppressWatchpointsOnce()` is `true`.
   - If the stepped instruction traps to VMM as an emulated MMIO, `HVC`/`SMC`, or `SYSREG`, emulate that one instruction (which retires it!), clear `MDSCR_EL1.SS` + `CPSR.SS`, sync `vcpu_ -> CpuContext`, and return immediately instead of executing a second instruction!
4. **Owning-thread sibling `StepOne()` & HW capacity validation**:
   - `SmpCoordinator::RunOnParkedCpu(uint32_t target_cpu, std::function<void()> task)` lets `GdbSessionController` run `StepOne` on CPU `k`'s own owning thread while parked in any of the three wait sites (`CheckSafepoint()`, `RunAtSafepoint()` follower wait, or `WaitWhilePoweredOff()` / `LeaveWfiSafepoint()`), executing `task()` strictly outside `safepoint_mu_` while keeping `parked_cpus_` held!
   - `MachineGdbAdapter` enforces `max_hw_breakpoints` / `max_hw_watchpoints` (queried from `HypervisorCapabilities`) and rejects watchpoints that overflow capacity or cross an 8-byte boundary (`(addr & 7) + len > 8`) with `false` (GDB RSP `E01`).
   - Hardware watchpoint encoding aligns `DBGWVR = addr & ~7ULL` and sets `DBGWCR.BAS = ((1U << size) - 1U) << (addr & 7U)` (`bits[12:5]`), `LSC` (`bits[4:3]` = read/write), `PAC = 0b11` (`bits[2:1]`), `E = 1` (`bit 0`).

---

## 8. CLI, Build System, Entitlements, and Tooling

### 8.1 CLI Surface (`src/main.cpp`)

- Extend `--exec` from `{"jit", "ir-interp"}` to `{"jit", "ir-interp", "hvf"}` (default remains `"jit"`).
- Validation rules (fail fast in `ValidateBoardConfig` / `Machine::Create`):
  - `--exec hvf` requires `--arch aarch64` and `--machine virt`.
  - `--exec hvf` on non-macOS-ARM64 hosts or when entitlement/HVF is unavailable returns an actionable error message mentioning `com.apple.security.hypervisor` / macOS 15+.
  - `--exec hvf` defaults `virtio_fs_dax_mb` to `0` unless the user explicitly passes `--virtio-fs-dax-mb > 0`, which is rejected with a clear error explaining DAX is not yet supported under HVF.
  - `--exec hvf` rejects JIT/RV-only flags (`--htif`, `--dump-ir`, `--dump-asm`, `--max-insns > 0`) with explicit diagnostics.

### 8.2 Entitlements & CMake Signing (`CMakeLists.txt`, `tests/CMakeLists.txt`, `packaging/prism.entitlements`)

Create `packaging/prism.entitlements`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.hypervisor</key>
    <true/>
</dict>
</plist>
```

- Detect Apple Silicon macOS in top-level `CMakeLists.txt`:
  ```cmake
  if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(PRISM_ENABLE_HVF ON)
  else()
    set(PRISM_ENABLE_HVF OFF)
  endif()
  ```
- In `src/host/CMakeLists.txt`: when `PRISM_ENABLE_HVF` is `ON`, `find_library(PRISM_HYPERVISOR_FRAMEWORK Hypervisor REQUIRED)`, compile `virt/hvf/hvf_vm.cpp` and `virt/hvf/hvf_vcpu.cpp`, define `PRISM_ENABLE_HVF=1` privately on `prism_host`, and link `${PRISM_HYPERVISOR_FRAMEWORK}` as `PRIVATE`.
- In `CMakeLists.txt`: attach a `POST_BUILD` `codesign --entitlements ${CMAKE_SOURCE_DIR}/packaging/prism.entitlements --force -s - $<TARGET_FILE:prism>` step on Apple Silicon.
- In `tests/CMakeLists.txt`: attach the same `POST_BUILD` `codesign` step inside `prism_add_unit_test_target` (or for HVF test targets) **before** `gtest_discover_tests` so CTest executes signed binaries cleanly, and guard live HVF tests with `GTEST_SKIP()` if `!QueryHostHypervisorCapabilities().available`.

### 8.3 `scripts/linux.py` Support

- Add `--exec hvf` support to `./scripts/linux.py run` and `./scripts/linux.py bench` (comparing `prism --exec jit`, `prism --exec hvf`, and `qemu-system-aarch64 -accel hvf`!).

---

## 9. Verification & Testing Strategy

### 9.1 Unit Tests (`tests/unit/test_hvf.cpp`)

1. **Capabilities & Lifecycle**:
   - `QueryHostHypervisorCapabilities()` reports `backend == HVF`, `available == true`, `in_kernel_gic.supported == true`, `host_page_size == 16384`, `hw_breakpoints > 0`, `hw_watchpoints > 0`.
   - VM create -> `CreateIrqChip` -> `MapMemory` -> `CreateVcpu` -> destroy -> `ResetVm` -> recreate cycle succeeds cleanly.
   - Concurrent second VM in the same process returns `ErrorCode::BUSY`.
2. **Guest Execution & MMIO Decoding**:
   - ARM64 guest code in mapped DRAM performing 1/2/4/8-byte MMIO loads/stores (`ISV = 1`), sign-extending loads (`LDRSB`/`LDRSH`/`LDRSW` into 32-bit and 64-bit regs), `XZR` (`SRT = 31`), and `ISV = 0` post-index `LDR`/`STR` writeback fallback.
3. **Hypercall PC Semantics & PSCI**:
   - Verify `HVC #0` leaves PC at `HVC_PC + 4` while `SMC #0` advances `PC` by 4 without skipping/re-executing instructions.
   - Verify `PSCI_VERSION`, `PSCI_CPU_ON` (2-vCPU SMP shared-memory handshake), `PSCI_CPU_SUSPEND` (no hang), and `PSCI_SYSTEM_OFF`.
4. **In-Kernel `hv_gic` SPI & GICv2m MSI Delivery**:
   - Guest enables GICv3 distributor/redistributor/ICC, sleeps in `WFI`, host thread asserts `SetSpi(33, true)` and `SendMsi(kGicv2mBase + 0x40, 128)`, verify guest IRQ handler observes exact INTIDs `33` and `128`; verify out-of-range `WriteMsi` is safely ignored.
5. **GDB Debug Traps**:
   - Hardware breakpoint (`DBGBVR0`), hardware watchpoint (`DBGWVR0` including sub-8-byte offset `BAS` encoding), `StepOne` over active breakpoint and over emulated MMIO, and guest `MDSCR_EL1` write suppression (`trap_debug_reg_accesses`).
6. **Board & FDT Tests**:
   - Verify `BuildArmVirtFdt` emits `v2m@8020000` (`arm,gic-v2m-frame`), `msi-parent`, `0x0C00'0000` / `0x0200'0000` GICR, and `arm,armv8` CPU compatible when `ArmMsiMode::GICV2M` is selected, and remains unchanged for `ArmMsiMode::ITS`.

### 9.2 Full-System Linux Integration Tests (`tests/system/test_arm64_hvf.py`)

1. **UP Linux Boot (`--arch aarch64 --exec hvf --smp 1`)**: clean boot to shell prompt + `poweroff`.
2. **SMP Linux Boot (`--arch aarch64 --exec hvf --smp 4`)**: verify `nproc == 4`, GICv2m MSI-X active in `/proc/interrupts`, and clean `poweroff`.
3. **VirtIO PCI + MSI-X Stack**: VirtIO-blk read/write, VirtIO-console, VirtIO-rng, VirtIO-net (`--net user`), and VirtIO-fs (`--share`, DMA mode).
4. **Warm Reboot**: guest `reboot` -> full second boot -> `poweroff`.
5. **GDB Remote Debugging**: connect over RSP (including initial pause & `--smp 2`), inspect registers/memory, set breakpoint, single-step, continue to `poweroff`.
6. **Benchmark Comparison**: `./scripts/linux.py bench --arch aarch64` comparing `prism --exec jit`, `prism --exec hvf`, and `qemu-system-aarch64 -accel hvf` across all 5 workloads (`boot1`, `boot3`, `e2fsck`, `sha256`, `200x /bin/true`).

### 9.3 Architectural & Quality Gates

- `python3 scripts/check_include_dag.py --verbose`: **0 violations**, exact 6 static libraries.
- `clang-format --dry-run --Werror`: **0 formatting issues**.
- Full CTest + existing RISC-V & ARM64 JIT/IR system tests: **100% pass, zero regressions**.

---

## 10. Proposed Grouped Implementation Order

1. **Core Alignment & Host Hypervisor Contracts**: `AlignedDramBuffer` 16 KiB alignment, `ExecStats` VM-exit fields, `src/host/virt/hypervisor.{hpp,cpp}`, `packaging/prism.entitlements`, CMake `PRISM_ENABLE_HVF` + `codesign`, DAG `"Hypervisor/"` hygiene rule.
2. **Apple Silicon HVF Backend**: `src/host/virt/hvf/{hvf_vm.hpp,hvf_vm.cpp,hvf_vcpu.cpp}` + standalone HVF unit tests (`tests/unit/test_hvf.cpp`).
3. **Board, FDT GICv2m, & `HypervisorIrqController`**: `arm_virt_map.hpp`, `arm_virt_fdt.{hpp,cpp}`, `arm_virt_board.{hpp,cpp}`, `board_factory.{hpp,cpp}`, `src/machine/accel/hypervisor_irq_controller.{hpp,cpp}` + FDT/board unit tests.
4. **`AccelExecutionEngine`, `SmpCoordinator`, GDB & `Machine` Integration**: `ExecutionEngine`/`ArchCpu` hooks, `SmpCoordinator` kick & owning-thread safepoint step, `MachineGdbAdapter` HW BP/WP capacity & alignment, `src/machine/accel/accel_execution_engine.{hpp,cpp}`, `Machine::Create`/`Run`/`PerformWarmReboot`, CLI `--exec hvf`.
5. **System Tests, `scripts/linux.py` Support & Benchmark Validation**: `tests/system/test_arm64_hvf.py`, `scripts/linux.py` HVF support, full test suite + benchmark comparison report.
