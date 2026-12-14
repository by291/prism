# Linux ARM64 KVM Hardware Virtualization Design (`--exec kvm`)

**Date:** 2026-12-14
**Status:** Reviewed & Ready for Approval
**Scope:** Linux ARM64 `/dev/kvm` hypervisor backend (`src/host/virt/kvm/`) with in-kernel `VGIC_V3 + VGIC_ITS` and in-kernel `PSCI 0.2/1.x`, capability-driven extensions to the platform-neutral `HypervisorVm` / `AccelExecutionEngine` / `ArmVirtBoard` stack, `--exec kvm` CLI & `scripts/linux.py` benchmark support, and full all-stop `--gdb` hardware debugging (`KVM_SET_GUEST_DEBUG`).

---

## 1. Intent, Goals, Non-Goals, & Anti-Goals

### Intent & Why Now

`prism` already ships a clean platform-neutral host hypervisor abstraction (`src/host/virt/hypervisor.hpp`) and hardware-accelerated execution engine (`src/machine/accel/`) proven by Apple Silicon macOS HVF (`--exec hvf`), and we have verified that nested ARM64 KVM (`/dev/kvm`, nVHE, 40-bit IPA, vGICv3 + ITS) is live and bootable inside our Linux ARM64 Lima VM (`prism-linux`). Adding a first-class Linux ARM64 KVM backend lets `prism` run native-speed ARM64 Linux guests on Linux hosts (and inside nested KVM VMs), benchmark directly against Linux `qemu-system-aarch64 -accel kvm`, and prove the portability of the `HypervisorVm` / `HypervisorVcpu` contracts across two distinct host hypervisors.

### Goals

1. **First-Class Linux ARM64 KVM Backend (`src/host/virt/kvm/`, `--exec kvm`)**:
   - Native ARM64 execution via `/dev/kvm` (`KVM_CREATE_VM` with IPA sizing, `KVM_SET_USER_MEMORY_REGION`, `KVM_CREATE_VCPU`, `KVM_ARM_VCPU_INIT`, `KVM_RUN`), targeting near-native guest CPU speed comparable to `qemu-system-aarch64 -M virt,gic-version=3 -accel kvm -cpu host`.
   - **QEMU-Aligned In-Kernel Interrupt & PSCI Path**:
     - In-kernel **`KVM_DEV_TYPE_ARM_VGIC_V3`** (`GICD @ 0x0800'0000`, `GICR @ 0x080A'0000`) + in-kernel **`KVM_DEV_TYPE_ARM_VGIC_ITS`** (`GITS @ 0x0808'0000`), injecting peripheral SPIs via `KVM_IRQ_LINE` and PCIe MSI-X LPIs via `KVM_SIGNAL_MSI` (`KVM_MSI_VALID_DEVID`).
     - In-kernel **PSCI 0.2/1.x** (`KVM_ARM_VCPU_PSCI_0_2` + secondary `KVM_ARM_VCPU_POWER_OFF`), routing `SYSTEM_OFF` / `SYSTEM_RESET` cleanly via `KVM_EXIT_SYSTEM_EVENT`.
2. **Full `arm_virt` Feature & GDB Parity with HVF**:
   - Uniprocessor (`--smp 1`) and SMP (`--smp 2..8`) Linux `Image` and bare-metal ELF64 boot.
   - Full peripheral parity: PL011 UART, PL031 RTC, PCIe ECAM + native ITS MSI-X, VirtIO-MMIO, and all 8 VirtIO 1.2 device classes (`blk`, `net`, `fs` via DMA virtqueues, `console`, `rng`, `gpu`/VNC, `input`, `snd`).
   - Warm reboot (`PerformWarmReboot` via `KvmVm::ResetVm()`), `--no-reboot`, `Ctrl-A x` / `SIGINT` clean shutdown, and all-stop multi-CPU `--gdb` debugging (hardware breakpoints, hardware watchpoints, owning-thread single-step, register & virtual-memory inspection via `KVM_SET_GUEST_DEBUG`).
3. **Capability-Driven Unified Accel Architecture (Zero Architectural Rot)**:
   - Extend `HypervisorCapabilities`, `HypervisorVm`, `HypervisorVcpu`, `VmExit`, `HypervisorIrqController`, and `AccelExecutionEngine` cleanly without duplicating execution loops or leaking `#ifdef __linux__` into `src/machine/`.
   - Preserve the exact **6 CMake static libraries** (`core`, `debug`, `host`, `jit`, `hw`, `machine`), **0 violations** in `scripts/check_include_dag.py --verbose`, **0 `-Werror` warnings** on both macOS AppleClang and Linux GCC 15, and clean `clang-format`.
   - Strictly contain `<linux/kvm.h>` / `<asm/kvm.h>` inside `src/host/virt/kvm/*.cpp` and enforce that rule in `scripts/check_include_dag.py`.

### Non-Goals (Out of Scope for This Iteration)

- `KVM_SET_GSI_ROUTING` + `KVM_IRQFD` / `KVM_IOEVENTFD` async kernel fast-paths (deferred until profiling shows a VirtIO IOPS bottleneck; our `VGIC_ITS` architecture lets `irqfd` layer cleanly inside `KvmVm` later without changing upper layers).
- VirtIO-fs PCI BAR4 DAX window (`--virtio-fs-dax-mb > 0`) under KVM: just like HVF, `virtio_fs_dax_mb` defaults to `0` under `--exec kvm` (standard DMA VirtIO-fs works natively) and explicit `--virtio-fs-dax-mb > 0` returns a clear `INVALID_ARGUMENT` diagnostic.
- Linux x86_64 KVM, RISC-V KVM, nested EL2 guest virtualization, or SVE/SME guest register state.
- Userspace GIC fallback when `/dev/kvm` lacks `VGIC_V3` or `VGIC_ITS`.

### Anti-Goals (What Would Make This a Failure Even If It Boots)

- Duplicating `AccelExecutionEngine` into a separate `KvmExecutionEngine` or scattering `#ifdef __linux__` / `if (backend == KVM)` conditionals through `Machine` or `SmpCoordinator`.
- Leaking `<linux/kvm.h>` into any `.hpp` file or adding new CMake libraries / `src/hw/` dependencies on `host/virt/`.
- Regressing any macOS HVF, JIT, or IR-interpreter behavior or tests.

---

## 2. Approaches Considered

### Approach 1 (Selected): Capability-Driven Unified `HypervisorVm` Extension + Standard KVM ioctls

- Keep a single `HypervisorVm` / `HypervisorVcpu` / `AccelExecutionEngine` / `HypervisorIrqController` stack shared by macOS HVF and Linux KVM, driven by explicit capability fields (`in_kernel_psci`, `in_kernel_gic.msi_kind`) rather than platform `#ifdef`s.
- Use Linux KVM's standard in-kernel **`VGIC_V3 + VGIC_ITS`** (matching QEMU `virt` and our JIT FDT), **`KVM_IRQ_LINE`** for SPIs, **`KVM_SIGNAL_MSI`** (with `KVM_MSI_VALID_DEVID`) for PCIe MSI-X, in-kernel **PSCI 0.2/1.x** (`KVM_EXIT_SYSTEM_EVENT`), and **`KVM_SET_GUEST_DEBUG`** for GDB.
- **Trade-offs**: ~1,000 lines of clean, HVF-symmetric code in `src/host/virt/kvm/`; zero changes to `src/hw/`; rock-solid warm reboot (recreate VM/vGIC/ITS fds with zero stale eventfd state); easy future path to add `irqfd` inside `KvmVm`.

### Approach 2 (Rejected): In-Kernel `VGIC_V3` + Userspace GICv2m Emulation

- Emulate a 64 KiB GICv2m MMIO frame in userspace and pulse SPIs via `KVM_IRQ_LINE`, reusing HVF's `ArmMsiMode::GICV2M` FDT.
- **Why rejected**: Requires extra userspace MMIO emulation, caps MSI vectors at 128 SPIs, and diverges from Linux QEMU `virt`'s standard GICv3 + ITS architecture (skewing Linux KVM benchmarks).

### Approach 3 (Rejected): Immediate `KVM_SET_GSI_ROUTING` + `irqfd` / `ioeventfd` Fast-Path in v1

- Wire Linux `eventfd` handles through `VirtioTransport` / `PcieHost` for doorbell notifications and dynamic MSI-X GSI routing in v1.
- **Why rejected**: Breaks `src/hw/` OS neutrality, adds dynamic MSI-X table -> GSI routing complexity and warm-reboot teardown hazards, while providing negligible benefit on core boot / compute / fork-exec workloads.

---

## 3. Verified Linux ARM64 KVM Environment Parameters

Empirically probed inside `prism-linux` (Ubuntu 26.04 ARM64, Linux `7.0.0-38-generic`, nested KVM on Apple M4 Pro, `/usr/include/linux/kvm.h` + `/usr/include/aarch64-linux-gnu/asm/kvm.h`):

| Parameter | Observed Value | Design Implication |
| :--- | :--- | :--- |
| Host page size (`_SC_PAGESIZE`) | `4096` (4 KiB) | `AlignedDramBuffer`'s existing 16 KiB alignment satisfies 4 KiB and 16 KiB/64 KiB Linux page sizes alike. |
| `KVM_GET_API_VERSION` | `12` (`KVM_API_VERSION`) | Mandatory gate during `QueryKvmCapabilities()`. |
| `KVM_GET_VCPU_MMAP_SIZE` | `8192` | Used for per-vCPU `mmap(..., PROT_READ \| PROT_WRITE, MAP_SHARED, vcpu_fd, 0)`. |
| `KVM_CAP_NR_VCPUS` / `KVM_CAP_MAX_VCPUS` | `4` / `512` | Report `max_vcpus = max(KVM_CAP_MAX_VCPUS, KVM_CAP_NR_VCPUS)` (clamped if needed), easily covering `prism::kMaxCpus` (`8`). |
| `KVM_CAP_ARM_VM_IPA_SIZE` | `40` (1 TiB) | Pass `KVM_VM_TYPE_ARM_IPA_SIZE(configured_ipa_bits)` (`configured = clamp(requested, 32, max_ipa)`) to `KVM_CREATE_VM` (if capability returns `0`, kernel defaults to 40-bit and `machine_type = 0`). |
| `KVM_CAP_SIGNAL_MSI` | `1` | Supports `ioctl(vm_fd, KVM_SIGNAL_MSI, &msi)` with `KVM_MSI_VALID_DEVID`. |
| `KVM_CAP_ARM_PSCI_0_2` | `1` | Supports `KVM_ARM_VCPU_PSCI_0_2` + `KVM_ARM_VCPU_POWER_OFF` + `KVM_EXIT_SYSTEM_EVENT`. |
| `KVM_CAP_GUEST_DEBUG_HW_BPS` / `HW_WPS` | `6` / `4` | Feeds directly into `HypervisorCapabilities::{hw_breakpoints, hw_watchpoints}` and `MachineGdbAdapter`. |
| `KVM_CAP_IMMEDIATE_EXIT` | `1` | Enables race-free async kick via `run->immediate_exit = 1` + `pthread_kill(owner_thread, SIGUSR1)`. |
| `KVM_CAP_ONE_REG` / `KVM_CAP_MP_STATE` | `1` / `1` | Standard ARM64 register sync and `KVM_MP_STATE_RUNNABLE` / `STOPPED` control. |
| `KVM_CAP_ARM_NISV_TO_USER` | `1` | Opportunistically enabled via `KVM_ENABLE_CAP`; routes `ISV=0` MMIO (`KVM_EXIT_ARM_NISV`) directly into `AccelExecutionEngine::HandleMmioNonIsvFallback`. |
| `KVM_DEV_TYPE_ARM_VGIC_V3` & `VGIC_ITS` | Verified live (`ITS@0x08080000`) | Standard QEMU `virt` layout: `GICD=0x0800'0000` (64 KiB), `GITS=0x0808'0000` (128 KiB), `GICR=0x080A'0000` (`128 KiB * num_cpus`), `NR_IRQS=256`. |

---

## 4. Architectural Placement & 6-Library DAG

All new files fit inside the existing 6 static libraries and 4-layer DAG without adding any new library or cross-module edge:

| Library | New / Updated Files | Responsibility |
| :--- | :--- | :--- |
| `prism_host` (Layer 1) | `src/host/virt/hypervisor.hpp` (edit)<br>`src/host/virt/hypervisor.cpp` (edit)<br>`src/host/virt/hvf/hvf_vm.cpp` (edit)<br>`src/host/virt/hvf/hvf_vcpu.cpp` (edit)<br>`src/host/virt/kvm/kvm_vm.hpp` (new)<br>`src/host/virt/kvm/kvm_vm.cpp` (new)<br>`src/host/virt/kvm/kvm_vcpu.cpp` (new)<br>`src/host/CMakeLists.txt` (edit) | Extend platform-neutral contracts (`HypervisorMsiKind`, `in_kernel_psci`, `FinalizeIrqChip`, `SendMsi(..., dev_id)`, `CompleteMmioRead`, `SYSTEM_SHUTDOWN`/`SYSTEM_RESET`); dispatch `QueryHostHypervisorCapabilities` / `CreateHostHypervisorVm` by backend; implement Linux ARM64 KVM VM, vGICv3+ITS, and vCPU backend. |
| `prism_machine` (Layer 3) | `src/machine/execution_engine.hpp` (edit)<br>`src/machine/arch_cpu.hpp` (edit)<br>`src/machine/arch/aarch64/aarch64_cpu.hpp/.cpp` (edit)<br>`src/machine/gdb_adapter.cpp` (edit)<br>`src/machine/accel/hypervisor_irq_controller.hpp/.cpp` (edit)<br>`src/machine/accel/accel_execution_engine.hpp/.cpp` (edit)<br>`src/machine/platform_board.hpp` (edit)<br>`src/machine/boards/arm_virt/arm_virt_board.hpp/.cpp` (edit)<br>`src/machine/board_factory.hpp/.cpp` (edit)<br>`src/machine/machine.hpp/.cpp` (edit) | Support `ExecMode::KVM`, capability-driven ITS vs GICv2m FDT/MSI routing, `AccelStartupBarrier` post-arrival `FinalizeIrqChip()` hook, payload-buffered MMIO completion & deferred-MMIO flushing, live `MP_STATE` sync into `ArchCpu::SetPoweredOff`, GDB write-dirty tracking (`MarkContextDirty`), `SYSTEM_SHUTDOWN` / `SYSTEM_RESET` handling, and in-kernel PSCI secondary CPU run-loop integration. |
| CLI, Build & Scripts | `CMakeLists.txt` (edit)<br>`src/main.cpp` (edit)<br>`scripts/check_include_dag.py` (edit)<br>`scripts/linux_tools/{env,run,bench}.py` (edit)<br>`tests/CMakeLists.txt` (edit)<br>`tests/unit/test_kvm.cpp` (new)<br>`tests/unit/test_arm_virt_machine.cpp` (edit)<br>`tests/system/test_arm64_kvm.py` (new) | Auto-enable `PRISM_ENABLE_KVM` on Linux `aarch64`, add `--exec kvm`, forbid `linux/kvm.h` and `asm/kvm.h` in `.hpp` files, add `linux.py {run,bench} --exec kvm`, and add unit + end-to-end Linux KVM system tests. |

### Header Hygiene & Build Gating

- **`CMakeLists.txt`**:
  ```cmake
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(PRISM_ENABLE_KVM ON)
  else()
    set(PRISM_ENABLE_KVM OFF)
  endif()
  ```
- **`src/host/CMakeLists.txt`**: When `PRISM_ENABLE_KVM` is `ON`, append `virt/kvm/kvm_vm.cpp` and `virt/kvm/kvm_vcpu.cpp` to `PRISM_HOST_EXTRA_SOURCES` and `PRISM_ENABLE_KVM=1` to `PRISM_HOST_EXTRA_DEFS`. No external libraries are needed (standard Linux `ioctl`/`mmap`/`pthread`).
- **`scripts/check_include_dag.py`**: Add `"linux/kvm.h"` and `"asm/kvm.h"` to `FORBIDDEN_PUBLIC_HEADERS` so no `.hpp` under `src/` can ever include KVM UAPI headers. `src/host/virt/kvm/kvm_vm.hpp` exposes only opaque `int` fds / `uint64_t` / `HypervisorVm` interfaces.
- **`src/hw/`**: Strictly untouched (`0` edits).

---

## 5. Platform-Neutral Contract Extensions (`src/host/virt/hypervisor.hpp`)

All extensions remain strictly backward-compatible with HVF and keep `src/machine/` completely OS-agnostic:

### 5.1 Capabilities & IRQ Chip Configuration

```cpp
enum class HypervisorMsiKind : uint8_t {
  NONE = 0,
  GICV2M = 1,  // macOS Apple Silicon `hv_gic` GICv2m frame
  ITS = 2,     // Linux ARM64 KVM `KVM_DEV_TYPE_ARM_VGIC_ITS`
};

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

struct HypervisorCapabilities {
  // ... existing fields ...
  bool in_kernel_psci = false;  // false on HVF, true on Linux ARM64 KVM
  HypervisorGicCaps in_kernel_gic{};
};

struct HypervisorIrqChipConfig {
  HypervisorMsiKind msi_kind = HypervisorMsiKind::GICV2M;
  uint64_t gicd_base = 0ULL;
  uint64_t gicr_base = 0ULL;
  uint64_t gicr_size = 0ULL;
  uint64_t msi_base = 0ULL;  // GICv2m base (HVF) or GITS base (KVM)
  uint32_t msi_spi_base = 0U;   // Used by GICV2M; 0 for ITS
  uint32_t msi_spi_count = 0U;  // Used by GICV2M; 0 for ITS
};
```

### 5.2 Backend-Explicit Capability Query & VM Creation

```cpp
// Probes capabilities for a specific backend (or the host's native default when
// called with the existing zero-arg overload).
HypervisorCapabilities QueryHostHypervisorCapabilities();
HypervisorCapabilities QueryHostHypervisorCapabilities(HypervisorBackendKind backend);

struct HypervisorVmConfig {
  HypervisorBackendKind backend = HypervisorBackendKind::NONE;  // NONE = host native default
  GuestArch arch = GuestArch::AARCH64;
  uint32_t num_cpus = 1U;
  uint32_t ipa_bits = 40U;
  bool enable_in_kernel_gic = true;
};
```

- When `cfg.backend == HypervisorBackendKind::HVF` on Linux (or `KVM` on macOS), `CreateHostHypervisorVm` returns a clear `UNIMPLEMENTED` error naming the requested backend and required host OS.
- When `cfg.backend == HypervisorBackendKind::NONE`, it dispatches to `HVF` on macOS ARM64 and `KVM` on Linux ARM64 (preserving existing unit tests).

### 5.3 `HypervisorVm` Lifecycle & MSI Updates

```cpp
class HypervisorVm {
 public:
  // Called once after all N vCPUs have been created (inside `AccelStartupBarrier`)
  // and before any vCPU enters guest execution. No-op on HVF; executes
  // `KVM_DEV_ARM_VGIC_CTRL_INIT` on `VGIC_V3` followed by `VGIC_ITS` on KVM.
  virtual Status FinalizeIrqChip() { return Status::Ok(); }

  // Injects a message-signaled interrupt. `dev_id` carries the PCI Requester ID
  // for ITS (`KVM_SIGNAL_MSI` with `KVM_MSI_VALID_DEVID`); ignored on GICv2m.
  virtual Status SendMsi(uint64_t msi_addr, uint32_t data, uint32_t dev_id = 0U) = 0;
};
```

### 5.4 `VmExit` & `HypervisorVcpu` Updates (Payload-Buffered MMIO & System Events)

```cpp
enum class VmExitReason : uint8_t {
  CANCELED = 0,
  MMIO = 1,
  HYPERCALL = 2,
  SYSREG = 3,
  WFI = 4,
  DEBUG_BREAKPOINT = 5,
  DEBUG_STEP = 6,
  DEBUG_WATCHPOINT = 7,
  SYSTEM_SHUTDOWN = 8,  // KVM `KVM_EXIT_SYSTEM_EVENT` (`SHUTDOWN`)
  SYSTEM_RESET = 9,     // KVM `KVM_EXIT_SYSTEM_EVENT` (`RESET`)
  UNKNOWN = 10,
};

struct VmExit {
  // ... existing fields ...
  // When `mmio_has_data == true` (Linux KVM `KVM_EXIT_MMIO`), the kernel has
  // already decoded the faulting instruction and manages PC/writeback:
  //   - For writes, `mmio_write_data` holds the `mmio_size`-byte little-endian value.
  //   - For reads, caller invokes `vcpu->CompleteMmioRead(val)` instead of
  //     `SetGpr()` + `AdvancePc()`.
  bool mmio_has_data = false;
  uint64_t mmio_write_data = 0ULL;
};

class HypervisorVcpu {
 public:
  // Completes a kernel-decoded MMIO read (`VmExit::mmio_has_data == true`).
  // Default no-op for backends using register-based MMIO completion (HVF).
  virtual Status CompleteMmioRead(uint64_t /*val*/) { return Status::Ok(); }

  // Commits any pending in-kernel MMIO completion (`vcpu->mmio_needed`, i.e.,
  // read writeback and `PC += 4` on Linux KVM) before reading/writing vCPU
  // registers or changing debug state (required on GDB `StepOne` and safepoint
  // exits right after `KVM_EXIT_MMIO`). Default no-op on HVF.
  virtual Status FlushPendingMmio() { return Status::Ok(); }

  // Reports whether this vCPU is currently powered off / stopped inside an
  // in-kernel PSCI hypervisor (`KVM_GET_MP_STATE == KVM_MP_STATE_STOPPED`).
  // Default `false` on backends using userspace PSCI (HVF).
  virtual Result<bool> IsStopped() const { return false; }
};
```

---

## 6. Linux ARM64 KVM Backend Design (`src/host/virt/kvm/`)

### 6.1 Capability Probing (`QueryKvmCapabilities`)

1. Open `/dev/kvm` with `O_RDWR | O_CLOEXEC`. On `ENOENT` or `EACCES`/`EPERM`, return `available = false` cleanly (never throw or abort).
2. Verify `ioctl(kvm_fd, KVM_GET_API_VERSION, 0) == KVM_API_VERSION` (`12`).
3. Verify required extensions via `KVM_CHECK_EXTENSION`:
   - `KVM_CAP_ONE_REG > 0`
   - `KVM_CAP_MP_STATE > 0`
   - `KVM_CAP_ARM_PSCI_0_2 > 0`
   - `KVM_CAP_SIGNAL_MSI > 0`
   - `KVM_CAP_IMMEDIATE_EXIT > 0`
4. Query host parameters:
   - `host_page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE))`
   - `max_vcpus = clamp(max(KVM_CAP_MAX_VCPUS, KVM_CAP_NR_VCPUS), 1, 512)`
   - `max_ipa_bits = (ipa_cap > 0) ? ipa_cap : 40U`; `default_ipa_bits = 40U`
   - `hw_breakpoints = min(KVM_CAP_GUEST_DEBUG_HW_BPS, 16U)`
   - `hw_watchpoints = min(KVM_CAP_GUEST_DEBUG_HW_WPS, 16U)`
   - `in_kernel_psci = true`
5. Probe in-kernel `VGIC_V3` + `VGIC_ITS` support without mutating global state:
   - Create a short-lived temporary probe VM (`KVM_CREATE_VM(KVM_VM_TYPE_ARM_IPA_SIZE(min(40, max_ipa_bits)))`).
   - Run `KVM_CREATE_DEVICE` with `KVM_CREATE_DEVICE_TEST` flag for both `KVM_DEV_TYPE_ARM_VGIC_V3` and `KVM_DEV_TYPE_ARM_VGIC_ITS`.
   - Close probe VM fd and `/dev/kvm` fd.
   - Populate `in_kernel_gic`:
     - `supported = vgic_v3_ok && its_ok`
     - `msi_kind = HypervisorMsiKind::ITS`
     - `dist_size = 0x10000`, `dist_align = 0x10000`
     - `redist_single_size = 0x20000` (128 KiB per vCPU), `redist_align = 0x10000`, `redist_region_size = 0x20000 * kMaxCpus`
     - `msi_region_size = 0x20000` (128 KiB ITS), `msi_align = 0x10000`
     - `spi_base = 32`, `spi_count = 224` (SPI INTIDs `32..255`, `NR_IRQS = 256`).
6. Set `available = in_kernel_gic.supported`.

### 6.2 `KvmVm` Lifecycle, Memory Mapping, & Multi-VM Safety

- Unlike macOS HVF (which only allows one VM per process), Linux KVM natively supports multiple concurrent VMs per process via independent `vm_fd_` descriptors (making unit tests completely independent!).
- **Creation (`CreateKvmVm`)**:
  1. Validate `cfg.arch == GuestArch::AARCH64`, `cfg.num_cpus` in `1..caps.max_vcpus`, and `caps.available == true`.
  2. Open `/dev/kvm` (`O_RDWR | O_CLOEXEC`), read `vcpu_mmap_size = ioctl(kvm_fd_, KVM_GET_VCPU_MMAP_SIZE, 0)`.
  3. Compute `configured_ipa_bits = clamp(cfg.ipa_bits, 32U, caps.max_ipa_bits)`.
  4. `vm_fd_ = ioctl(kvm_fd_, KVM_CREATE_VM, ipa_cap > 0 ? KVM_VM_TYPE_ARM_IPA_SIZE(configured_ipa_bits) : 0)`.
  5. Opportunistically enable `KVM_CAP_ARM_NISV_TO_USER` (`KVM_ENABLE_CAP` on `vm_fd_`) when `KVM_CHECK_EXTENSION(KVM_CAP_ARM_NISV_TO_USER) > 0` so `ISV=0` MMIO aborts (`LDR`/`STR` writeback, `LDP`/`STP`) exit as `KVM_EXIT_ARM_NISV` instead of injecting an External Abort into guest EL1.
  6. Install the process-wide `SIGUSR1` kick handler once (`std::call_once`, empty handler, `sa_flags = 0`, **no `SA_RESTART`**).
- **Memory Mapping (`MapMemory` / `UnmapMemory`)**:
  - Enforce `host_page_size` alignment on `host_ptr`, `guest_ipa`, and `size`.
  - Maintain `std::vector<MappedSlot>` under `mu_` (each storing `{slot_id, host_ptr, guest_ipa, size, writable, executable, active}`).
  - `MapMemory` allocates a dense `uint32_t slot` and invokes `KVM_SET_USER_MEMORY_REGION` with `flags = writable ? 0U : KVM_MEM_READONLY`.
  - `UnmapMemory` locates the matching active slot, invokes `KVM_SET_USER_MEMORY_REGION` with `memory_size = 0`, and marks it inactive.
- **In-Kernel GICv3 + ITS (`CreateIrqChip` / `FinalizeIrqChip` / `SetSpi` / `SendMsi` / `ResetIrqChip`)**:
  - `CreateIrqChip(cfg)` (must be called before any `CreateVcpu`):
    1. Reject if `cfg.msi_kind != HypervisorMsiKind::ITS` or if vCPUs already exist.
    2. Create `vgic_fd_` via `KVM_CREATE_DEVICE(KVM_DEV_TYPE_ARM_VGIC_V3)`.
    3. Configure `KVM_DEV_ARM_VGIC_GRP_ADDR`:
       - `KVM_VGIC_V3_ADDR_TYPE_DIST` = `cfg.gicd_base` (`0x0800'0000`)
       - `KVM_VGIC_V3_ADDR_TYPE_REDIST` = `cfg.gicr_base` (`0x080A'0000`)
    4. Configure `KVM_DEV_ARM_VGIC_GRP_NR_IRQS` = `256U` (`uint32_t`).
    5. Create `its_fd_` via `KVM_CREATE_DEVICE(KVM_DEV_TYPE_ARM_VGIC_ITS)`.
    6. Configure `KVM_DEV_ARM_VGIC_GRP_ADDR` -> `KVM_VGIC_ITS_ADDR_TYPE` = `cfg.msi_base` (`0x0808'0000`).
    7. Save `irq_chip_cfg_ = cfg`, `irq_chip_created_ = true`, `irq_chip_finalized_ = false`.
  - `FinalizeIrqChip()` (called once after all vCPUs have completed `KVM_ARM_VCPU_INIT`):
    1. Guard under `mu_`; if already finalized or `!irq_chip_created_`, return `Status::Ok()`.
    2. `KVM_SET_DEVICE_ATTR(vgic_fd_, KVM_DEV_ARM_VGIC_GRP_CTRL, KVM_DEV_ARM_VGIC_CTRL_INIT)`.
    3. `KVM_SET_DEVICE_ATTR(its_fd_, KVM_DEV_ARM_VGIC_GRP_CTRL, KVM_DEV_ARM_VGIC_CTRL_INIT)`.
    4. Set `irq_chip_finalized_ = true`.
  - `SetSpi(uint32_t intid, bool level)`:
    - Reject if `intid < 32U || intid >= 256U` or `!irq_chip_finalized_`.
    - `struct kvm_irq_level lvl{};`
    - `lvl.irq = (KVM_ARM_IRQ_TYPE_SPI << KVM_ARM_IRQ_TYPE_SHIFT) | (intid & KVM_ARM_IRQ_NUM_MASK);`
    - `lvl.level = level ? 1U : 0U;`
    - `ioctl(vm_fd_, KVM_IRQ_LINE, &lvl)`.
  - `SendMsi(uint64_t msi_addr, uint32_t data, uint32_t dev_id)`:
    - Reject if `!irq_chip_finalized_`.
    - `struct kvm_msi msi{};`
    - `msi.address_lo = static_cast<uint32_t>(msi_addr & 0xFFFF'FFFFULL);`
    - `msi.address_hi = static_cast<uint32_t>(msi_addr >> 32);`
    - `msi.data = data;`
    - `msi.flags = KVM_MSI_VALID_DEVID;`
    - `msi.devid = dev_id;`
    - `ioctl(vm_fd_, KVM_SIGNAL_MSI, &msi)` (returns `> 0` on delivery, `0` if ITS table has no mapping yet for `(dev_id, event_id)` — treat `>= 0` as `Status::Ok()`, matching `PlatformIrqController::WriteMsi`'s silent-ignore semantics for unprogrammed MSI-X entries!).
  - `ResetIrqChip()`:
    - If `!irq_chip_finalized_`, return `Status::Ok()` (already cleanly recreated by `ResetVm()`).
    - Otherwise invoke `KVM_DEV_ARM_ITS_CTRL_RESET` on `its_fd_` (ignoring `ENXIO`/`EINVAL` if unsupported on an older kernel) and return `Status::Ok()`.
- **Warm Reboot (`ResetVm`)**:
  1. Require all `HypervisorVcpu` instances to be destroyed first (tracked via active count under `mu_`, matching HVF).
  2. Close `its_fd_`, `vgic_fd_`, `vm_fd_` (keeping `kvm_fd_` open).
  3. Recreate `vm_fd_` with the same `configured_ipa_bits_`.
  4. Replay all active `MappedSlot` entries via `KVM_SET_USER_MEMORY_REGION`.
  5. If `irq_chip_created_`, replay `CreateIrqChip(irq_chip_cfg_)` (leaving `irq_chip_finalized_ = false` so the next boot pass's `AccelStartupBarrier` calls `FinalizeIrqChip()` after creating fresh vCPUs).

### 6.3 `KvmVcpu` Implementation (`src/host/virt/kvm/kvm_vcpu.cpp`)

#### Initialization & In-Kernel PSCI
1. `vcpu_fd_ = ioctl(vm_fd, KVM_CREATE_VCPU, cpu_id)`.
2. `run_ = static_cast<kvm_run*>(mmap(nullptr, vcpu_mmap_size, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu_fd_, 0))`.
3. `KVM_ARM_PREFERRED_TARGET` -> `struct kvm_vcpu_init init{}`:
   - Always set `init.features[0] |= (1U << KVM_ARM_VCPU_PSCI_0_2)`.
   - When `cpu_id > 0U`, also set `init.features[0] |= (1U << KVM_ARM_VCPU_POWER_OFF)` so secondary CPUs start in `KVM_MP_STATE_STOPPED` and wait inside `KVM_RUN` until CPU 0 issues in-kernel `PSCI CPU_ON`.
   - Execute `ioctl(vcpu_fd_, KVM_ARM_VCPU_INIT, &init)`.
4. Read hardware default `SCTLR_EL1` once via `KVM_GET_ONE_REG` and save as `default_sctlr_el1_` (preserving kernel RES1 bits on `ResetToBoot`).
5. Register `{vcpu_fd_, run_, pthread_self(), kick_pending, in_run}` in `KvmVcpuRegistry` (automatically deregistered, `munmap`ed, and `close`d in `~KvmVcpu()`).

#### Race-Free Async Kick & `Run()` Loop
```cpp
// In KickVcpu(cpu_id) / KickAllVcpus() under registry lock:
slot.kick_pending.store(true, std::memory_order_seq_cst);
slot.run->immediate_exit = 1;
std::atomic_thread_fence(std::memory_order_seq_cst);
pthread_kill(slot.owner_thread, SIGUSR1);
```
```cpp
// In KvmVcpu::Run():
if (slot_->kick_pending.exchange(false, std::memory_order_seq_cst)) {
  run_->immediate_exit = 0;
  return VmExit{.reason = VmExitReason::CANCELED};
}
const int rc = ioctl(vcpu_fd_, KVM_RUN, 0);
const int saved_errno = errno;
run_->immediate_exit = 0;
slot_->kick_pending.store(false, std::memory_order_release);
if (rc < 0) {
  if (saved_errno == EINTR || saved_errno == EAGAIN) {
    return VmExit{.reason = VmExitReason::CANCELED};
  }
  return Status::Errorf(ErrorCode::IO_ERROR, "KVM: KVM_RUN failed: {}", std::strerror(saved_errno));
}
return DecodeKvmExit(*run_);
```
- **Why this is race-free**:
  - Case 1: Kick happens *before* `kick_pending.exchange(false)` -> `Run()` sees `true` and returns `CANCELED` without entering the kernel.
  - Case 2: Kick happens *after* `kick_pending.exchange(false)` and *before* kernel enters guest -> `run_->immediate_exit == 1` causes Linux KVM to immediately return `-EINTR` from `KVM_RUN` (verified `KVM_CAP_IMMEDIATE_EXIT == 1`).
  - Case 3: Kick happens *while* inside guest or sleeping in `WFI`/`MP_STATE_STOPPED` -> `SIGUSR1` (registered without `SA_RESTART`) interrupts the vCPU and causes `KVM_RUN` to return `-EINTR` -> `CANCELED`.

#### `DecodeKvmExit` Mapping

| `kvm_run.exit_reason` | Decoded `VmExit` |
| :--- | :--- |
| `KVM_EXIT_INTR` | `VmExitReason::CANCELED` |
| `KVM_EXIT_MMIO` | `VmExitReason::MMIO`, `mmio_has_data = true`, `physical_address = run.mmio.phys_addr`, `mmio_size = run.mmio.len` (clamped/validated `1..8`), `mmio_is_write = (run.mmio.is_write != 0)`, `mmio_write_data` copied from `run.mmio.data[0..len)` (little-endian). Sets `mmio_pending_ = true`. |
| `KVM_EXIT_ARM_NISV` | `VmExitReason::MMIO`, `mmio_has_data = false`, `mmio_isv = false`, `syndrome = run.arm_nisv.esr_iss`, `physical_address = run.arm_nisv.fault_ipa` (routes straight into `AccelExecutionEngine::HandleMmioNonIsvFallback`). Does NOT set `mmio_pending_`. |
| `KVM_EXIT_SYSTEM_EVENT` | `type == KVM_SYSTEM_EVENT_SHUTDOWN` -> `VmExitReason::SYSTEM_SHUTDOWN`; `type == KVM_SYSTEM_EVENT_RESET` -> `VmExitReason::SYSTEM_RESET`; any other type -> `VmExitReason::UNKNOWN`. |
| `KVM_EXIT_DEBUG` | Decode `esr = run.debug.arch.hsr` (`ec = (esr >> 26) & 0x3F`, `iss = esr & 0x01FF'FFFF`): `0x30/0x31/0x3C` -> `DEBUG_BREAKPOINT`; `0x32/0x33` -> `DEBUG_STEP`; `0x34/0x35` -> `DEBUG_WATCHPOINT` (`virtual_address = run.debug.arch.far`, `watchpoint_is_write = (iss >> 6) & 1`). |
| `KVM_EXIT_SHUTDOWN` | `VmExitReason::SYSTEM_SHUTDOWN` |
| Any other | `VmExitReason::UNKNOWN` (`syndrome = run.exit_reason`) |

#### `CompleteMmioRead(uint64_t val)` & `FlushPendingMmio()`
- `CompleteMmioRead(val)` copies the low `last_mmio_read_len_` (`1..8`) bytes of little-endian `val` directly into `run_->mmio.data[]`. On the next `KVM_RUN`, Linux KVM executes `kvm_handle_mmio_return()`, automatically completing sign-extension, destination register writeback, and `PC += 4` in-kernel.
- **Deferred MMIO Commit (`FlushPendingMmio`)**: Because Linux ARM64 KVM leaves `vcpu->mmio_needed = 1` until the *start* of the next `KVM_RUN` (for **both** MMIO reads and MMIO writes), inspecting `PC` or GPRs immediately after `KVM_EXIT_MMIO` (such as after GDB `StepOne` on an MMIO instruction, or when `RunSlice` breaks on a safepoint right after an MMIO exit) would otherwise observe stale pre-MMIO `PC` and destination register values.
  - `KvmVcpu` tracks `bool mmio_pending_ = false;` (set on `KVM_EXIT_MMIO`, cleared on the next `Run()` or inside `FlushPendingMmio()`).
  - When `mmio_pending_` is `true`, `FlushPendingMmio()` sets `run_->immediate_exit = 1`, calls `ioctl(vcpu_fd_, KVM_RUN, 0)` (which executes `kvm_handle_mmio_return()` in-kernel and returns `-EINTR` immediately without re-entering the guest), clears `run_->immediate_exit = 0`, and sets `mmio_pending_ = false` — critically leaving `slot_->kick_pending` untouched so no concurrent async kick is ever swallowed.

#### Live Power-State Query (`IsStopped`)
- Calls `ioctl(vcpu_fd_, KVM_GET_MP_STATE, &mp)` and returns `mp.mp_state == KVM_MP_STATE_STOPPED`.

#### Register Access (`KVM_GET_ONE_REG` / `KVM_SET_ONE_REG`)
Exact ARM64 KVM register encodings verified against `/usr/include/aarch64-linux-gnu/asm/kvm.h` and `asm/ptrace.h`:
- **Core GPRs / PSTATE / Banked EL1 Regs** (`KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE | KVM_REG_ARM_CORE_REG(...)`):
  - `regs.regs[0..30]`, `regs.sp` (`SP_EL0`), `regs.pc`, `regs.pstate`, `sp_el1`, `elr_el1`, `spsr[0]` (`SPSR_EL1` = `KVM_SPSR_EL1`).
- **SIMD & FP Regs** (`KVM_REG_ARM_CORE`):
  - `fp_regs.vregs[0..31]`: **`KVM_REG_SIZE_U128`** (16-byte buffer mapped to `q[i][0]`, `q[i][1]`).
  - `fp_regs.fpcr`, `fp_regs.fpsr`: **`KVM_REG_SIZE_U32`** (4-byte `uint32_t` buffer!).
- **System Registers** (`KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM64_SYSREG | ...`, `EncodeSysReg(op0, op1, crn, crm, op2)`):
  - `SCTLR_EL1` `(3,0,1,0,0)`, `TTBR0_EL1` `(3,0,2,0,0)`, `TTBR1_EL1` `(3,0,2,0,1)`, `TCR_EL1` `(3,0,2,0,2)`, `MAIR_EL1` `(3,0,10,2,0)`, `VBAR_EL1` `(3,0,12,0,0)`, `ESR_EL1` `(3,0,5,2,0)`, `FAR_EL1` `(3,0,6,0,0)`, `PAR_EL1` `(3,0,7,4,0)`, `TPIDR_EL0` `(3,3,13,0,2)`, `TPIDRRO_EL0` `(3,3,13,0,3)`, `TPIDR_EL1` `(3,0,13,0,4)`, `CPACR_EL1` `(3,0,1,0,2)`, `CNTKCTL_EL1` `(3,0,14,1,0)`, `CONTEXTIDR_EL1` `(3,0,13,0,1)`, `MPIDR_EL1` `(3,0,0,0,5)` (**read-only in `GetSysRegs`, never written in `SetSysRegs`**), `CNTV_CTL_EL0` `(3,3,14,3,1)`, `CNTV_CVAL_EL0` `(3,3,14,3,2)`, `CNTP_CTL_EL0` `(3,3,14,2,1)`, `CNTP_CVAL_EL0` `(3,3,14,2,2)`.
  - Note: For `CNTP_CTL_EL0` / `CNTP_CVAL_EL0`, if an older kernel returns `ENOENT` on `GET_ONE_REG`/`SET_ONE_REG`, treat gracefully as `0` / no-op (Linux 7.0 exposes both, verified standard on modern ARM64 KVM).

#### Hardware Debug (`ConfigureDebug`)
- Uses a single `ioctl(vcpu_fd_, KVM_SET_GUEST_DEBUG, &dbg)`:
  - If `!cfg.single_step && cfg.breakpoints.empty() && cfg.watchpoints.empty()`:
    - `dbg.control = 0U` (completely disables debug traps and overhead; guest `BRK` delivers normally to EL1).
  - Otherwise:
    - `dbg.control = KVM_GUESTDBG_ENABLE`
    - If `cfg.single_step`: `dbg.control |= KVM_GUESTDBG_SINGLESTEP`
    - Pack enabled breakpoints into `dbg.arch.dbg_bvr[0..N]` (`addr & ~3ULL`) and `dbg.arch.dbg_bcr[0..N]` (`(0xFU << 5) | (0x3U << 1) | 1U`, matching EL0+EL1 4-byte instruction).
    - Pack enabled watchpoints into `dbg.arch.dbg_wvr[0..M]` (`addr & ~7ULL`) and `dbg.arch.dbg_wcr[0..M]` (same 8-byte-aligned `BAS` + `LSC` + `PAC=0b11` + `E=1` encoding used by HVF; validate `size` in `{1,2,4,8}` and no 8-byte boundary crossing).
    - If any hardware BP or WP is enabled: `dbg.control |= KVM_GUESTDBG_USE_HW`.
    - Validate counts against `hw_breakpoints_` / `hw_watchpoints_`, returning `INVALID_ARGUMENT` on overflow.
- KVM manages `MDSCR_EL1`, `PSTATE.SS`, and guest debug register isolation automatically when `KVM_GUESTDBG_ENABLE` is active.

#### `ResetToBoot(uint64_t entry_pc, uint64_t x0_arg)`
- Zero `X0..X30` (setting `X0 = x0_arg`), `SP_EL0 = 0`, `SP_EL1 = 0`, `PC = entry_pc`, `PSTATE = 0x3C5` (EL1h, DAIF masked), `FPCR = 0`, `FPSR = 0`, `Q0..Q31 = 0`.
- Reset `SCTLR_EL1 = default_sctlr_el1_ & ~kSctlrResetClearMask`, `CPACR_EL1 = 3ULL << 20`, `VBAR_EL1 = 0`, `CNTV_CTL_EL0 = 0`, `CNTP_CTL_EL0 = 0`.
- For `cpu_id_ == 0U`: set `KVM_SET_MP_STATE` to `KVM_MP_STATE_RUNNABLE`.
- For `cpu_id_ > 0U`: set `KVM_SET_MP_STATE` to `KVM_MP_STATE_STOPPED` (CPU 0 wakes it via in-kernel `PSCI CPU_ON`).

---

## 7. Upper-Layer Integration (`src/machine/` & CLI)

### 7.1 `AccelStartupBarrier` Post-Arrival Finalize Hook

- Extend `AccelStartupBarrier::ArriveAndWait(const std::function<Status()>& on_all_arrived = {})` -> returns `Status` (instead of `bool`):
  - The final thread to increment `arrived_ == expected_` executes `on_all_arrived()` **once** while all sibling threads remain blocked on `cv_`, captures its `Status`, and notifies all threads.
  - In `AccelExecutionEngine::OnThreadStart`:
    1. `vcpu_ = vm_.CreateVcpu(ctx.cpu_id)`
    2. `vcpu_->ResetToBoot(ctx.cpu.pc, ctx.cpu.gpr[0])`
    3. `SyncStateToContext(ctx)` and set `ctx_dirty_ = false` (eliminating redundant pre-boot `SetCoreRegs`/`SetSysRegs` ioctls when not modified by GDB!).
    4. Call `startup_barrier_->ArriveAndWait([this]() { return vm_.FinalizeIrqChip(); })`.
- Result: on KVM, `VGIC_V3` and `VGIC_ITS` are finalized **exactly once** after all N vCPUs finish `KVM_ARM_VCPU_INIT` and **before** any vCPU enters `RunSlice` or GDB's initial entry pause. On HVF, `FinalizeIrqChip()` is a no-op returning `Status::Ok()`.

### 7.2 `AccelExecutionEngine` Updates

1. **Payload-Buffered MMIO (`exit.mmio_has_data == true`) & Deferred Commit**:
   - Write: `bus_.WritePhys(exit.physical_address, exit.mmio_size, exit.mmio_write_data)` — return `Status::Ok()`.
   - Read: `bus_.ReadPhys(exit.physical_address, exit.mmio_size, val)` (default `0` if unmapped), then `return vcpu_->CompleteMmioRead(val);`.
   - Before calling `SyncStateToContext` or `ApplyDebugConfig` on exit from `StepOne` (after `MMIO`) or `RunSlice` (whenever breaking out of the run loop after `MMIO` due to `should_stop()` / `safepoint_requested()`), call `vcpu_->FlushPendingMmio()` so `PC += 4` and read writebacks are committed in-kernel before register snapshots or debug re-arming.
   - Existing `exit.mmio_has_data == false` path (HVF `ISV=1` + HVF/KVM `ISV=0` `HandleMmioNonIsvFallback`) stays unified.
2. **Write-Dirty Tracking (`MarkContextDirty`) & Live `MP_STATE` Sync**:
   - Add `virtual void MarkContextDirty() noexcept {}` to `ExecutionEngine` (`src/machine/execution_engine.hpp`) and call `ctx->engine->MarkContextDirty()` inside `MachineGdbAdapter::WriteReg` (`src/machine/gdb_adapter.cpp`) whenever GDB mutates a register.
   - In `AccelExecutionEngine`: initialize `ctx_dirty_ = false` after `OnThreadStart`'s `ResetToBoot` + `SyncStateToContext`, and **never** set `ctx_dirty_ = true` on routine exits (`CANCELED`, `MMIO`, `DEBUG_*`) or `gdb_enabled_`. `RunSlice` and `StepOne` call `SyncStateFromContext(ctx)` **strictly when `ctx_dirty_` is `true`** (clearing it immediately after).
   - **Why this matters**: eliminates stale `KVM_SET_ONE_REG` overwrites of secondary vCPUs woken by in-kernel `PSCI CPU_ON`, while also avoiding ~50 redundant register-write ioctls per slice/safepoint on both KVM and HVF.
   - Add `virtual void SetPoweredOff(bool /*powered_off*/) noexcept {}` to `ArchCpu` (implemented on `Aarch64Cpu`). In `AccelExecutionEngine::SyncStateToContext(ctx)`, when `vm_.Capabilities().in_kernel_psci` is `true`, query `vcpu_->IsStopped()` and call `ctx.arch->SetPoweredOff(stopped)`. This keeps `GdbSessionController`'s `(OFF)` thread labels and offline-CPU step guard (`gdb_session_controller.cpp:357`) 100% accurate before and after in-kernel `PSCI CPU_ON`.
3. **System Events (`SYSTEM_SHUTDOWN` / `SYSTEM_RESET`)**:
   - Add two optional callbacks to `ExecutionCallbacks` (`src/machine/execution_engine.hpp`):
     - `std::function<void(int)> on_poweroff`
     - `std::function<void()> on_reset`
   - Wire them in `Machine::Create` identically to `ArmVirtBoard`'s `on_poweroff` / `on_reset` (calling `smp_->RequestStop(code)` and `no_reboot ? RequestStop(0) : RequestReboot()`).
   - In `AccelExecutionEngine::RunSlice` (and `StepOne`):
     - `VmExitReason::SYSTEM_SHUTDOWN` -> invoke `callbacks_.on_poweroff(0)`, sync state, return `outcome`.
     - `VmExitReason::SYSTEM_RESET` -> invoke `callbacks_.on_reset()`, sync state, return `outcome`.
4. **Diagnostic Prefixes**:
   - Replace hardcoded `"HVF:"` / `"[hvf]"` log strings in `AccelExecutionEngine` and `Machine` stats header (`--- prism stats (hvf|kvm) ---`) with `HypervisorBackendName(vm_.Backend())`.

### 7.3 `Machine` & `SmpCoordinator` In-Kernel PSCI Handling

- `MachineConfig::ExecMode`: add `KVM` alongside `JIT`, `IR_INTERP`, `HVF`.
- Helper `IsAccelExecMode(ExecMode)` (`HVF || KVM`) and `RequestedBackend(ExecMode)` (`HVF -> HypervisorBackendKind::HVF`, `KVM -> HypervisorBackendKind::KVM`).
- **`Machine::Create` (`src/machine/machine.cpp`)**:
  1. Call `CreateHostHypervisorVm` first (with `backend = RequestedBackend(exec_mode)`), so we can read `vm->Capabilities()`!
  2. Call `BuildHypervisorIrqChipConfig(arch, board_kind, vm->Capabilities())`:
     - When `caps.in_kernel_gic.msi_kind == HypervisorMsiKind::ITS` (KVM):
       - `gicd_base = kGicdBase` (`0x0800'0000`), `gicr_base = kGicrBase` (`0x080A'0000`), `gicr_size = num_cpus * kGicrStride`, `msi_kind = ITS`, `msi_base = kGitsBase` (`0x0808'0000`).
     - When `caps.in_kernel_gic.msi_kind == HypervisorMsiKind::GICV2M` (HVF):
       - Unchanged (`kHvfGicrBase`, `kHvfGicrSize`, `kGicv2mBase`, `kGicv2mSpiBase`, `kGicv2mSpiCount`).
  3. Pass `board_cfg.in_kernel_gic_msi_kind` (or `board_cfg.hypervisor_irq_cfg`) to `ArmVirtBoard` so `ArmVirtBoard` emits:
     - **KVM (`ITS`)**: `ArmMsiMode::ITS`, `enable_its = true`, standard `kGicrBase` / `num_cpus * kGicrStride`, `cpu_compatible = "arm,armv8"`.
     - **HVF (`GICV2M`)**: unchanged (`ArmMsiMode::GICV2M`, `kHvfGicrBase`, `kHvfGicrSize`, `cpu_compatible = "arm,armv8"`).
  4. Validate IPA bounds and call `hv_vm_->CreateIrqChip(irq_cfg)`.
- **In-Kernel PSCI Secondary CPU Run-Loop (`Machine::RunCpuLoop`)**:
  - When `hv_vm_ != nullptr && hv_vm_->Capabilities().in_kernel_psci`:
    - Skip the userspace `if (ctx.arch->IsPoweredOff()) { smp_->WaitWhilePoweredOff(ctx); }` park!
    - Also guard the software breakpoint pre-check (`if (gdb_ != nullptr && active_bps != nullptr && !ctx.arch->IsPoweredOff() && active_bps->contains(ctx.cpu.pc))`) so an offline secondary CPU waiting for `PSCI CPU_ON` never triggers a phantom breakpoint stop at `entry_pc`.
    - Secondary CPU threads proceed straight into `RunSlice() -> KVM_RUN`, where KVM parks them in-kernel (`KVM_MP_STATE_STOPPED`) at 0% CPU until CPU 0 issues in-kernel `PSCI CPU_ON`, and wakes them on `KickAllVcpus()` (`SIGUSR1` + `immediate_exit`) for GDB safepoints, shutdown, or warm reboot.
    - Because `SyncStateToContext` updates `ctx.arch->SetPoweredOff(stopped)` from live `KVM_GET_MP_STATE`, `GdbSessionController` safely refuses to step offline secondary CPUs (preventing any `KVM_RUN` deadlock during `ServeSession`) and seamlessly allows stepping once `PSCI CPU_ON` brings them online.

### 7.4 `HypervisorIrqController::WriteMsi`

- Branch cleanly on `cfg_.msi_kind`:
  - **`GICV2M` (HVF)**: unchanged (`addr == cfg_.msi_base + 0x0040ULL`, `data` in `[msi_spi_base, msi_spi_base + msi_spi_count)`, call `vm_.SendMsi(addr, data, 0U)`).
  - **`ITS` (KVM)**: verify `addr == cfg_.msi_base + 0x0001'0040ULL` (`GITS_TRANSLATER`), then call `vm_.SendMsi(addr, data, requester_id)`! Unprogrammed/zero MSI-X table writes fail the address check and are silently ignored cleanly.

### 7.5 CLI (`src/main.cpp`) & Benchmark/Run Scripts (`scripts/linux_tools/`)

- **`src/main.cpp`**:
  - Extend `--exec` to `{"jit", "ir-interp", "hvf", "kvm"}`.
  - Default `virtio_fs_dax_mb = 0` when `--exec kvm` is chosen without explicit `--virtio-fs-dax-mb`.
  - Update `ValidateBoardConfig` in `board_factory.cpp` to apply the exact same hardware-acceleration validation rules (`--arch aarch64 --machine virt`, no `--htif`, no `--dump-ir`/`--dump-asm`, no `--max-insns`, no explicit `--virtio-fs-dax-mb > 0`) to both `HVF` and `KVM`.
- **`scripts/linux_tools/{env,run,bench}.py`**:
  - Add `"kvm"` to `--exec` choices in `run.py` and `bench.py`.
  - In `env.py::build_qemu_cmd`: when `arch == "aarch64"` and `accel == "kvm"`, emit:
    `["qemu-system-aarch64", "-accel", "kvm", "-machine", f"{board},gic-version=3", "-cpu", "host", ...]` (matching native QEMU Linux ARM64 KVM with in-kernel ITS!).
  - In `bench.py`: label baseline header as `qemu-system-aarch64 -accel kvm` when `--exec kvm`.

---

## 8. Testing & Verification Plan

### 8.1 Unit Tests (`tests/unit/test_kvm.cpp` & `tests/unit/test_arm_virt_machine.cpp`)

1. **`KvmTest.*` (`tests/unit/test_kvm.cpp`, linked into `prism_hw_host_tests`; gracefully `GTEST_SKIP()`s when `/dev/kvm` is unavailable such as on macOS)**:
   - `CapabilitiesProbe`: verifies `backend == KVM`, `in_kernel_psci == true`, `in_kernel_gic.msi_kind == ITS`, `max_ipa_bits >= 40`, `hw_breakpoints > 0`, `hw_watchpoints > 0`.
   - `VmLifecycleMemoryAndIrqChip`: creates VM, maps 64 KiB DRAM, calls `CreateIrqChip`, creates vCPU 0, calls `FinalizeIrqChip`, verifies `SetSpi` + `SendMsi`, destroys vCPU, tests `ResetVm()` + recreation.
   - `BareMetalMmioReadWriteAndSystemEvent`: runs AArch64 machine code doing 1/2/4/8-byte `ISV=1` MMIO reads/writes (including sign-extending `LDRSB`/`LDRSH`/`LDRSW` completed in-kernel by KVM) + `FlushPendingMmio()` PC/register commit check + `HVC #0` `PSCI_SYSTEM_OFF` -> verifies `KVM_EXIT_MMIO` payload, `CompleteMmioRead`, `FlushPendingMmio`, and `VmExitReason::SYSTEM_SHUTDOWN`.
   - `AsyncKickBreaksWfi`: boots vCPU executing `WFI`, kicks from a second thread via `KickVcpu(0)`, verifies prompt `VmExitReason::CANCELED` return without hang.
   - `HardwareDebugStepBreakpointWatchpoint`: exercises `KVM_SET_GUEST_DEBUG` single-step (`DEBUG_STEP`, including stepping across an MMIO instruction to verify `FlushPendingMmio`), hardware breakpoint (`DEBUG_BREAKPOINT`), and hardware watchpoint (`DEBUG_WATCHPOINT` with exact `FAR` and `watchpoint_is_write`).
2. **`ArmVirtMachineTest` (`tests/unit/test_arm_virt_machine.cpp`)**:
   - Extend `ValidateBoardConfig` checks to cover `ExecMode::KVM` (rejects `--arch riscv64`, `--htif`, `--dump-ir`, `--max-insns`, `--virtio-fs-dax-mb 64`).
   - Add `KvmValidationAndFullSmp2MachinePsciMmio` (skips cleanly on non-KVM hosts): boots a 2-CPU bare-metal ARM64 image under `ExecMode::KVM`, CPU 0 brings up CPU 1 via in-kernel `PSCI_CPU_ON_64`, CPU 1 writes PL011 UART (including an `ISV=0` post-index `STRB` when `KVM_CAP_ARM_NISV_TO_USER` is supported), CPU 0 triggers `PSCI_SYSTEM_OFF` -> clean exit `0` with expected UART output!

### 8.2 System Tests (`tests/system/test_arm64_kvm.py`)

Runs inside `prism-linux` (skips cleanly on non-Linux or when `/dev/kvm` is inaccessible):
1. `test_arm64_kvm_smp4_its_msix_blk_rng_hvc0_warm_reboot_and_no_reboot`: boots Linux 6.12 under `--exec kvm --smp 4`, verifies `nproc == 4`, `/proc/interrupts` shows `ITS-MSI` PCIe VirtIO interrupts (blk, rng, console), writes/mounts/verifies ext4 persistence across `reboot -f` warm reboot, and verifies `--no-reboot` exits `0`.
2. `test_arm64_kvm_virtio_net_and_virtio_fs_dma`: verifies rootless `libslirp` HTTP download and VirtIO-fs DMA host<->guest file round-trip under `--exec kvm --smp 2`.
3. `test_arm64_kvm_gdb_initial_pause_step_breakpoint_and_boot`: connects GDB RSP to `--exec kvm --smp 2 --gdb`, verifies initial pause, single-step (`s`), hardware breakpoint (`Z1`) hit & removal, and clean boot to shell with `nproc == 2`.

### 8.3 Benchmarks & Cross-Platform Gates

- **macOS host**: `clang-format --dry-run --Werror`, `scripts/check_include_dag.py --verbose` (0 violations, exact 6 libs), full CMake build with `-DPRISM_WARNINGS_AS_ERRORS=ON`, full CTest suite (`467+` passed), and `tests/scripts/` + `tests/system/test_arm64_hvf.py`.
- **Linux ARM64 host (`prism-linux`)**: full CMake build with `-DPRISM_WARNINGS_AS_ERRORS=ON`, full CTest suite (including `KvmTest.*` and `ArmVirtMachineTest.*Kvm*`), `pytest tests/system/test_arm64_kvm.py`, and `./scripts/linux.py bench --arch aarch64 --exec kvm --runs 3` comparing `prism --exec kvm` directly against Linux `qemu-system-aarch64 -accel kvm`!

---

## 9. Decisions Left to the Builder

- Exact internal helper layout inside `src/host/virt/kvm/kvm_vm.cpp` and `kvm_vcpu.cpp` (e.g., RAII `UniqueFd` wrapper, `KvmVcpuRegistry` slot struct layout).
- Exact commit grouping during implementation (recommended: 4–5 focused commits covering contracts/DAG gate, KVM host backend, machine/board/CLI integration, unit tests, and Linux system tests + scripts).
