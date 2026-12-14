# Hardware-Accelerated Virtualization (`HVF` & `KVM`)

This document specifies `prism`'s native ARM64 hardware virtualization architecture: the platform-neutral Layer 1 hypervisor contract (`src/host/virt/`), the shared Layer 3 execution engine and IRQ bridge (`src/machine/accel/`), the **macOS Apple Silicon `Hypervisor.framework` (`--exec hvf`)** backend, and the **Linux ARM64 `/dev/kvm` (`--exec kvm`)** backend.

Both backends run unmodified upstream Linux 6.12 LTS `aarch64` SMP guests with full VirtIO PCIe MSI-X, networking, VirtIO-fs, VNC, audio, warm reboot, and multi-CPU GDB hardware debugging — outperforming upstream QEMU `-accel hvf` (`0.51x–0.97x`) and `-accel kvm` (`0.95x–0.99x`).

---

## 1. Platform-Neutral Abstraction & Header Hygiene

### Layering & Isolation

```mermaid
flowchart LR
    Machine["Layer 3: Machine / ArmVirtBoard"]
    Accel["Layer 3: AccelExecutionEngine<br/>HypervisorIrqController<br/>AccelStartupBarrier"]
    Virt["Layer 1: src/host/virt/hypervisor.hpp<br/>(HypervisorVm / HypervisorVcpu)"]
    HVF["Layer 1: src/host/virt/hvf/<br/>(macOS Hypervisor.framework)"]
    KVM["Layer 1: src/host/virt/kvm/<br/>(Linux /dev/kvm)"]

    Machine --> Accel
    Accel --> Virt
    Virt --> HVF
    Virt --> KVM
```

- **Header Hygiene (`scripts/check_include_dag.py`):** `<Hypervisor/*>`, `<linux/kvm.h>`, and `<asm/kvm.h>` are strictly forbidden in **all** `.hpp` files under `src/`. `src/hw/` has zero dependencies on `src/host/virt/`. Concrete AArch64 headers (`core/arch/aarch64/*`, `machine/arch/aarch64/aarch64_cpu.hpp`) are confined to `src/machine/accel/accel_execution_engine.cpp`, and board address maps are confined to `src/machine/board_factory.cpp`.
- **CLI & Validation (`src/main.cpp`, `src/machine/board_factory.cpp`):** `--exec hvf` and `--exec kvm` require `--arch aarch64 --machine virt`, reject `--htif`, `--dump-ir`, `--dump-asm`, `--max-insns > 0`, and explicit `--virtio-fs-dax-mb > 0` (automatically setting `virtio_fs_dax_mb = 0` when omitted so DMA VirtIO-fs works cleanly).

### Core Layer 1 Contracts (`src/host/virt/hypervisor.{hpp,cpp}`)

- **Enums & Capabilities:**
  - `HypervisorBackendKind { NONE = 0, HVF = 1, KVM = 2 }`, `HypervisorMsiKind { NONE = 0, GICV2M = 1, ITS = 2 }`.
  - `HypervisorCapabilities`: `{ backend, available, in_kernel_psci, max_vcpus, max_ipa_bits, default_ipa_bits, host_page_size, hw_breakpoints, hw_watchpoints, in_kernel_gic }` (`HypervisorGicCaps` reports `supported`, `msi_kind`, distributor/redistributor/MSI aperture sizes & alignments, `spi_base = 32`, `spi_count`).
  - `QueryHostHypervisorCapabilities([backend])` and `CreateHostHypervisorVm(HypervisorVmConfig)` (`NONE` auto-selects `HVF` on macOS ARM64 or `KVM` on Linux ARM64; mismatched requests return `ErrorCode::UNIMPLEMENTED`).
- **Register, Debug & Exit PODs:**
  - `A64VcpuCoreRegs`: `x[31]`, `sp_el0`, `sp_el1`, `pc`, `cpsr`, `fpcr`, `fpsr`, `q[32][2]`.
  - `A64VcpuSysRegs`: 22 EL1/EL0/timer registers (`sctlr_el1`, `ttbr0_el1`, `ttbr1_el1`, `tcr_el1`, `mair_el1`, `vbar_el1`, `elr_el1`, `spsr_el1`, `esr_el1`, `far_el1`, `par_el1`, `tpidr_el0`, `tpidrro_el0`, `tpidr_el1`, `cpacr_el1`, `cntkctl_el1`, `contextidr_el1`, `mpidr_el1`, `cntv_ctl_el0`, `cntv_cval_el0`, `cntp_ctl_el0`, `cntp_cval_el0`).
  - `A64DebugConfig`: `{ trap_debug_exceptions, trap_debug_reg_accesses, single_step, breakpoints, watchpoints }`.
  - `VmExitReason`: `CANCELED`, `MMIO`, `HYPERCALL`, `SYSREG`, `WFI`, `DEBUG_BREAKPOINT`, `DEBUG_STEP`, `DEBUG_WATCHPOINT`, `SYSTEM_SHUTDOWN`, `SYSTEM_RESET`, `UNKNOWN`.
- **`HypervisorVcpu` (strictly thread-affine — created, run, and destroyed on its owning OS thread):**
  - `Run() -> Result<VmExit>`, `CompleteMmioRead(uint64_t)` (default no-op), `FlushPendingMmio()` (default no-op), `IsStopped() -> Result<bool>` (default `false`), hot single-reg `GetGpr`/`SetGpr`/`GetPc`/`SetPc`/`AdvancePc`, bulk `GetCoreRegs`/`SetCoreRegs`/`GetSysRegs`/`SetSysRegs`, `ConfigureDebug`, `ResetToBoot(entry_pc, x0_arg)`.
- **`HypervisorVm`:**
  - `MapMemory` / `UnmapMemory` (zero-copy over `AlignedDramBuffer`: 16 KiB host-page aligned for Apple Silicon, 2 MiB THP `MADV_HUGEPAGE` on Linux), `CreateIrqChip(cfg)` (strictly before any `CreateVcpu`), `FinalizeIrqChip()` (default no-op; executed once after all N vCPUs exist), `SetSpi(intid, level)`, `SendMsi(msi_addr, data, dev_id = 0)`, `ResetIrqChip()`, `CreateVcpu(cpu_id)`, `KickVcpu(cpu_id)`, `KickAllVcpus()`, `ResetVm()` (requires `active_vcpu_count_ == 0`).

---

## 2. Shared Machine Integration (`src/machine/accel/`)

### `HypervisorIrqController` & `InKernelGicLayout`

- **`HypervisorIrqController` (`hypervisor_irq_controller.{hpp,cpp}`):** Implements `PlatformIrqController`:
  - `RegisterMmio()` is a no-op (the host hypervisor owns GIC IPA apertures).
  - `SetIrq(spi_intid, level)` ignores `< 32` and forwards to `vm_.SetSpi(spi_intid, level)`.
  - `SetIrqWakeCallback(...)` is a no-op (in-kernel GIC wakes guest `WFI` directly in hardware).
  - `WriteMsi(addr, data, requester_id)`:
    - `HypervisorMsiKind::ITS`: checks `addr == cfg_.msi_base + 0x1'0040` (`GITS_TRANSLATER`) and calls `vm_.SendMsi(addr, data, requester_id)`.
    - `HypervisorMsiKind::GICV2M`: checks `addr == cfg_.msi_base + 0x0040` (`GICM_SET_SPI_NSR`) and `data ∈ [msi_spi_base, msi_spi_base + msi_spi_count)` and calls `vm_.SendMsi(addr, data, 0)`.
    - Out-of-range or unprogrammed MSI-X writes are silently ignored.
  - `Reset()` delegates to `vm_.ResetIrqChip()`.
- **`PlatformBoardConfig::InKernelGicLayout`:** `{ bool uses_its; uint64_t gicr_base; uint64_t gicr_size; }`, populated by `BuildHypervisorIrqChipConfig()` in `board_factory.cpp` after `ValidateHypervisorIpaBounds()` verifies `ComputePcieMmio64Base(kDramBase, dram_bytes) + kPcieMmio64Size <= (1ULL << ipa_bits)`. When set, `ArmVirtBoard` binds PL011/PL031/VirtIO to `*external_irq_ctrl_`, omits userspace `Gicv3`, emits `cpu_compatible = "arm,armv8"`, and generates either `v2m@8020000` (`HVF`) or `its@8080000` (`KVM`) in the DTB.

### `AccelStartupBarrier` & `AccelExecutionEngine` (`accel_execution_engine.{hpp,cpp}`)

- **`AccelStartupBarrier`:** Synchronizes all N vCPU worker threads after `CreateVcpu` + `ResetToBoot`. The last arriving thread invokes `vm_.FinalizeIrqChip()` once while siblings remain blocked; any creation failure calls `Abort()` to wake siblings immediately with `ErrorCode::IO_ERROR`. `Reset(expected_threads)` prepares the barrier for each warm-reboot pass while workers are joined.
- **Lifecycle Hooks:**
  - `OnThreadStart(ctx)`: `vm_.CreateVcpu(cpu_id)` → `vcpu_->ResetToBoot(pc, gpr[0])` → `SyncStateToContext(ctx)` → `ctx_dirty_ = false` → `startup_barrier_->ArriveAndWait([&]{ return vm_.FinalizeIrqChip(); })`.
  - `OnThreadStop(ctx)` (invoked by `CpuExitGuard` in `Machine::RunCpuLoop` strictly *before* `smp.MarkCpuExited()`): `FlushPendingMmio()` → `SyncStateToContext(ctx)` → `vcpu_.reset()`.
- **Write-Dirty Register Sync (`ctx_dirty_`):** `SyncStateFromContext(ctx)` pushes registers to the vCPU **only** when `ctx_dirty_ == true` (set exclusively by `MachineGdbAdapter::WriteReg` via `MarkContextDirty()`). This avoids ~50 redundant `KVM_SET_ONE_REG` ioctls per slice and prevents stale host state from clobbering secondary CPUs woken by in-kernel `PSCI CPU_ON`.
- **Shared `ISV=0` Non-Syndromed MMIO Fallback (`HandleMmioNonIsvFallback`):** Shared by both HVF (`ESR_EL2.ISV == 0`) and Linux KVM (`KVM_EXIT_ARM_NISV`): calls `SyncStateToContext(ctx)` + `a64_cpu.FlushAllTlb(ctx)`, reads the faulting 32-bit guest instruction via `a64_cpu.DebugReadMemory(ctx, pc, 4, ...)`, decodes scalar non-SIMD load/store (unscaled, pre/post-index with `Rn` writeback, unsigned offset) and scalar `LDP`/`STP`/`LDPSW` (with pre/post-index writeback), performs the `AddressSpace` MMIO access, advances `PC += 4`, and syncs back via `SyncStateFromContext(ctx)`.
- **VM-Exit Telemetry (`ExecStats`):** Tracks `vm_exits`, `mmio_exits`, `hypercall_exits`, `sysreg_exits`, and `canceled_exits` (`--stats` prints `--- prism stats (hvf|kvm) ---`).
- **Kick & Lock Invariants:** `KickAllVcpus()` is **never** wired into `NotifyWakeAll()` (avoiding VirtIO I/O exit storms); it is invoked only on `RequestStop`, `RequestReboot`, `RunAtSafepoint`, `SIGINT`, and GDB socket readiness, strictly *outside* `SmpCoordinator::safepoint_mu_`.

---

## 3. macOS Apple Silicon HVF Backend (`src/host/virt/hvf/`)

Implemented in `hvf_vm.hpp`, `hvf_vm.cpp`, and `hvf_vcpu.cpp`, linking `Hypervisor.framework` `PRIVATE` on `prism_host` when `PRISM_ENABLE_HVF` is `ON` (`APPLE` + `arm64|aarch64`).

### Capability Probe, Single-VM Guard & `hv_gic`

- **Host Capabilities (`QueryHvfCapabilities`):**
  - `host_page_size = 16 KiB`, `max_vcpus` via `hv_vm_get_max_vcpu_count`, IPA size clamped between `hv_vm_config_get_default_ipa_size` (`36`) and `max_ipa_size` (`40`) via `hv_vm_config_set_ipa_size`.
  - Hardware debug counts probed VM-less via `hv_vcpu_config_create()` + `HV_FEATURE_REG_ID_AA64DFR0_EL1` (`hw_breakpoints = ((dfr0 >> 12) & 0xF) + 1`, `hw_watchpoints = ((dfr0 >> 20) & 0xF) + 1`).
  - macOS 15.0+ `hv_gic` (`__builtin_available`): queries `hv_gic_get_*` (`msi_kind = GICV2M`, GICD `64 KiB`, GICv2m `64 KiB`, GICR region `32 MiB` / `128 KiB` per CPU, SPI `32..1019`).
- **Process-Wide Single-VM Guard:** `std::atomic<bool> g_hvf_vm_active` enforces Apple's 1-VM-per-process limit (returning `ErrorCode::IO_ERROR` if a second VM is attempted concurrently, clearing in `~HvfVm()`).
- **`hv_gic` + GICv2m Aperture Layout:**
  - `GICD` at `0x0800'0000` (`64 KiB`), `GICv2m` at `0x0802'0000` (`64 KiB`, SPIs `128..255`), `GICR` at `0x0C00'0000` (`32 MiB`, placed cleanly between VirtIO-MMIO `0x0A00'0000` and PCIe MMIO32 `0x1000'0000`).
  - `CreateHvfVcpu` sets `HV_SYS_REG_MPIDR_EL1 = 0x8000'0000 | (cpu_id & 0xFF)` immediately after `hv_vcpu_create` so `hv_gic` binds redistributor affinity before `AccelStartupBarrier` releases.
  - `SetSpi` → `hv_gic_set_spi`, `SendMsi` → `hv_gic_send_msi`, `ResetIrqChip` → `hv_gic_reset`.
- **vCPU Registry & Kick:** `HvfVm::vcpu_mu_` (`std::shared_mutex`) guards `vcpu_handles_[kMaxCpus]`: `RegisterVcpuHandle` / `DestroyVcpuHandle` take `unique_lock` (`hv_vcpu_destroy` under exclusive lock); `KickVcpu` / `KickAllVcpus` take `shared_lock`, copy handles to a stack array, and call `hv_vcpus_exit`.

### Exit Handling, Userspace PSCI, Timers, Debug & Entitlements

- **MMIO (`EC = 0x24`):** `ISV == 1` fast path decodes `SAS`/`SSE`/`SRT`/`SF`/`WNR`, executes `AddressSpace` read/write (unmapped MMIO is RAZ/WI), applies sign-extension, and advances `PC += 4`. `ISV == 0` delegates to `HandleMmioNonIsvFallback`; `S1PTW == 1` returns `INTERNAL_ERROR`.
- **Userspace `PSCI` (`EC = 0x16` HVC / `EC = 0x17` SMC):** Dispatches `X0..X7` to `ArmPsciController::HandleCall`, writing `X0..X3` back. **Critical PC invariant:** ARM64 hardware sets `ELR_EL2 = HVC_PC + 4` on `HVC` (do *not* advance PC), whereas trapped `SMC` saves `SMC_PC` so VMM *must* call `AdvancePc(4)`. `CPU_SUSPEND` clears `wfi_requested` immediately and `Machine::RunCpuLoop` skips userspace `HandleWfiIdle()` on accelerated runs; secondary CPUs park in `SmpCoordinator::WaitWhilePoweredOff()` until `PSCI CPU_ON` → `OnCpuPoweredOn()` → `vcpu_->ResetToBoot(pc, x0)`.
- **Timers & Reset:** Under `hv_gic`, XNU routes vtimer (PPI 27) and ptimer (PPI 30) directly into `hv_gic` (`HV_EXIT_REASON_VTIMER_ACTIVATED` is treated as a defensive `CANCELED` no-op). `ResetToBoot` preserves hardware RES1 bits in `SCTLR_EL1` (`default_sctlr_el1_ & ~kSctlrResetClearMask`), sets `CPACR_EL1 = 3 << 20`, `CPSR = 0x3C5` (EL1h + DAIF masked), and zeroes `CNTV_*` / `CNTP_*` so PSCI-restarted CPUs never inherit stale timer state.
- **Hardware Debug & Trapped SysRegs (`EC = 0x18`):** Programs `DBGBVR`/`DBGBCR`, `DBGWVR`/`DBGWCR`, `MDSCR_EL1` (`MDE`, `KDE`, `SS`), and `CPSR.SS`. Keeps `hv_vcpu_set_trap_debug_reg_accesses(true)` whenever `--gdb` is active (absorbing Linux `hw_breakpoint_reset()` as RAZ/WI, returning `0x8` unlocked for `OSLSR_EL1` `S2_0_C1_C1_4`), and enables `hv_vcpu_set_trap_debug_exceptions(true)` *only* when breakpoints, watchpoints, or single-step are armed so guest `BRK` delivers normally to EL1.
- **Entitlement Signing:** `packaging/prism.entitlements` grants `com.apple.security.hypervisor = true`. Root `CMakeLists.txt` defines `prism_sign_hypervisor_target(TARGET)` running `POST_BUILD /usr/bin/codesign --entitlements packaging/prism.entitlements --force -s - $<TARGET_FILE:TARGET>` on `prism`, `prism_hw_host_tests`, and `prism_machine_tests` (strictly *before* `gtest_discover_tests`).

---

## 4. Linux ARM64 KVM Backend (`src/host/virt/kvm/`)

Implemented in `kvm_vm.hpp`, `kvm_vm.cpp`, and `kvm_vcpu.cpp`, auto-enabled via `PRISM_ENABLE_KVM` on `Linux` + `arm64|aarch64`. Supports multiple concurrent VMs per process with zero external libraries.

### Capability Probe & In-Kernel `VGIC_V3 + VGIC_ITS`

- **Probe (`QueryKvmCapabilities`):** Opens `/dev/kvm` (`O_RDWR | O_CLOEXEC`), requires `KVM_GET_API_VERSION == 12` and `KVM_CAP_{ONE_REG,MP_STATE,ARM_PSCI_0_2,SIGNAL_MSI,IMMEDIATE_EXIT}`, queries `KVM_CAP_MAX_VCPUS`, `KVM_CAP_ARM_VM_IPA_SIZE`, and `KVM_CAP_GUEST_DEBUG_HW_{BPS,WPS}`, and runs a throwaway `KVM_CREATE_DEVICE_TEST` VM to confirm both `KVM_DEV_TYPE_ARM_VGIC_V3` and `KVM_DEV_TYPE_ARM_VGIC_ITS` (`msi_kind = ITS`, `in_kernel_psci = true`, `NR_IRQS = 256`).
- **Two-Stage IRQ Chip Bring-Up:**
  1. `CreateIrqChip` (before any `CreateVcpu`): creates `KVM_DEV_TYPE_ARM_VGIC_V3` (`GICD = 0x0800'0000`, `GICR = 0x080A'0000`, `NR_IRQS = 256`) and `KVM_DEV_TYPE_ARM_VGIC_ITS` (`GITS = 0x0808'0000`).
  2. `FinalizeIrqChip()` (inside `AccelStartupBarrier` after all N vCPUs finish `KVM_ARM_VCPU_INIT`): invokes `KVM_DEV_ARM_VGIC_CTRL_INIT` on `vgic_fd_` **first**, then on `its_fd_`.
- **Interrupt Injection:**
  - `SetSpi(intid, level)`: `KVM_IRQ_LINE` with `(KVM_ARM_IRQ_TYPE_SPI << KVM_ARM_IRQ_TYPE_SHIFT) | (intid & KVM_ARM_IRQ_NUM_MASK)`.
  - `SendMsi(msi_addr, data, dev_id)`: `KVM_SIGNAL_MSI` with `flags = KVM_MSI_VALID_DEVID` and `devid = dev_id`. Explicitly treats `rc >= 0 || errno == EBUSY` as `Status::Ok()` (`rc == 0` occurs before the ITS ITT entry is mapped; `errno == EBUSY` occurs if a device fires MSI before the guest enables `GITS_CTLR.Enabled`).
- **Warm Reboot (`ResetVm`):** Requires `active_vcpu_count_ == 0`, closes `its_fd_`, `vgic_fd_`, and `vm_fd_` (keeping `kvm_fd_` open), recreates `vm_fd_`, replays all `KVM_SET_USER_MEMORY_REGION` slots (2 MiB THP-aligned DRAM), and recreates unfinalized vGICv3 + ITS.

### In-Kernel `PSCI 0.2/1.x`, Payload MMIO, `NISV` & `SIGUSR1` Kick

- **In-Kernel `PSCI 0.2/1.x` & Live `MP_STATE`:**
  - `CreateKvmVcpu` queries `KVM_ARM_PREFERRED_TARGET`, enables `KVM_ARM_VCPU_PSCI_0_2` (plus `KVM_ARM_VCPU_POWER_OFF` on `cpu_id > 0`), and calls `KVM_ARM_VCPU_INIT`. `ResetToBoot` sets `KVM_MP_STATE_RUNNABLE` on CPU 0 and `KVM_MP_STATE_STOPPED` on `cpu_id > 0`.
  - `KVM_EXIT_SYSTEM_EVENT` dispatches `KVM_SYSTEM_EVENT_SHUTDOWN` → `SYSTEM_SHUTDOWN` (`on_poweroff(0)`) and `KVM_SYSTEM_EVENT_RESET` → `SYSTEM_RESET` (`on_reset()`).
  - Secondary vCPUs stay inside `KVM_RUN` at 0% host CPU until CPU 0 issues in-kernel `PSCI CPU_ON` (`Machine::RunCpuLoop` skips userspace `WaitWhilePoweredOff()` when `in_kernel_psci == true`). `SyncStateToContext` mirrors live `KVM_GET_MP_STATE == KVM_MP_STATE_STOPPED` into `ctx.arch->SetPoweredOff(...)` so GDB sees accurate online/offline state.
- **Payload-Buffered MMIO & Deferred Commit (`FlushPendingMmio`):**
  - `KVM_EXIT_MMIO` sets `mmio_has_data = true` and `mmio_pending_ = true`. `CompleteMmioRead(val)` writes `val` into `run_->mmio.data`; the kernel's `kvm_handle_mmio_return()` performs sign-extension, GPR writeback, and `PC += 4` at the start of the *next* `KVM_RUN`.
  - Because `vcpu->mmio_needed` remains pending across both reads and writes until the next `KVM_RUN`, `FlushPendingMmio()` (when `mmio_pending_` is true) sets `run_->immediate_exit = 1`, executes `ioctl(vcpu_fd_, KVM_RUN, 0)` (committing `kvm_handle_mmio_return()` and returning `-EINTR` without entering the guest), clears `run_->immediate_exit = 0` and `mmio_pending_ = false`, and leaves `slot_->kick_pending` untouched so no concurrent kick is lost. Invoked before early `CANCELED` return, on `RunSlice` break/error, immediately after `MMIO` in `StepOne`, and in `OnThreadStop`.
- **`KVM_CAP_ARM_NISV_TO_USER`:** Opportunistically enabled during `InitUnderlyingVm()`; routes `KVM_EXIT_ARM_NISV` (`mmio_has_data = false`, `mmio_isv = false`) directly to `AccelExecutionEngine::HandleMmioNonIsvFallback` without setting `mmio_pending_`.
- **`KVM_GET_ONE_REG` / `KVM_SET_ONE_REG` & `KVM_SET_GUEST_DEBUG`:**
  - Exact size encodings: `KVM_REG_SIZE_U64` for GPRs/SPs/PC/PSTATE/ELR/SPSR/sysregs, **`KVM_REG_SIZE_U128`** for `fp_regs.vregs[0..31]`, and **`KVM_REG_SIZE_U32`** for `fp_regs.fpcr`/`fpsr`. `MPIDR_EL1` is read-only after vGICv3 init (never written in `SetSysRegs`).
  - `ConfigureDebug` uses `KVM_SET_GUEST_DEBUG` (`KVM_GUESTDBG_ENABLE | KVM_GUESTDBG_SINGLESTEP | KVM_GUESTDBG_USE_HW`) with packed `dbg_bvr`/`dbg_bcr` and `dbg_wvr`/`dbg_wcr`.
- **Race-Free `SIGUSR1` Async Kick:** Installs an empty `SIGUSR1` handler once (`std::call_once`) with `sa_flags = 0` (no `SA_RESTART`). Under `vcpu_mu_` shared lock, `KickSlotLocked(cpu_id)` executes `slot.kick_pending.store(true, seq_cst)` → `run->immediate_exit = 1` → `fence(seq_cst)` → `pthread_kill(thread, SIGUSR1)`. `KvmVcpu::Run()` exchanges `kick_pending` before `KVM_RUN` and maps `EINTR`/`EAGAIN` → `CANCELED`.
- **2 MiB THP Stage-2 Impact:** Backing guest DRAM (`>= 2 MiB`) with 2 MiB-aligned `MAP_PRIVATE | MAP_ANONYMOUS` + `MADV_HUGEPAGE` (see [docs/architecture.md](architecture.md)) eliminates Stage-2 4 KiB fault cascades and cold-boot `memset` overhead, flipping nested KVM performance from `1.24x–1.47x` slower than QEMU KVM to **`0.95x–0.99x` faster across all 5 workloads**.
