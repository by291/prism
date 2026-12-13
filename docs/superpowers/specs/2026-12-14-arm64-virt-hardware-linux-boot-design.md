# `prism` ARM64 `virt` Core Hardware & Linux 6.12 SMP Boot Design (Project 3 of ARM64 Roadmap)

**Date:** 2026-12-14  
**Status:** Implemented (Verified: 451/451 CTest, 42/42 Python tests, 0 DAG violations, upstream Linux 6.12.120 `aarch64` `--smp 2` boot + shell + `nproc == 2` + `PL031` RTC `date` + `reboot -f` + `poweroff -f` passing on both `--exec jit` and `--exec ir-interp`)

---

## 1. Intent, Roadmap Context, Goals, Non-Goals & Constraints

### Roadmap Context
- **Project 1** ([2026-12-13-multi-arch-foundation-design.md](2026-12-13-multi-arch-foundation-design.md)) decoupled `prism` into 6 cohesive static libraries across 4 layers with arch-neutral `PlatformBoard`, `ArchCpu`, `CpuContext`, `ExecutionEngine`, `SmpCoordinator`, and `Machine`.
- **Project 2** ([2026-12-14-aarch64-cpu-mmu-frontend-design.md](2026-12-14-aarch64-cpu-mmu-frontend-design.md)) implemented the complete ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` AArch64 CPU core (`src/core/arch/aarch64/`), VMSAv8-64 Stage-1 MMU + 4-bank `SoftTlb`, deterministic ARMv8 soft-FP + 128-bit ASIMD/NEON, declarative A64 decoder/translator (`src/jit/frontend/aarch64/`), `Aarch64Cpu` (`src/machine/arch/aarch64/`), and `EM_AARCH64` ELF64 loading.
- **Project 3 (this design)** builds the **QEMU `virt`-compatible ARM64 core hardware platform and Linux 6.12 SMP boot stack**, verified end-to-end by **booting a real unmodified upstream Linux 6.12 LTS `aarch64` `Image` + Alpine initramfs** under `prism --arch aarch64 --machine virt --smp 2` to an interactive BusyBox shell over `PL011` (`ttyAMA0`) with working `uname -a`, `nproc == 2`, `date`, `poweroff -f`, and warm `reboot -f`.
- **Project 4** will subsequently add `GICv3 ITS` + PCIe ECAM/MSI-X, full VirtIO device parity (MMIO & PCI), expanded AArch64 GDB Target XML/watchpoints, and full `scripts/linux.py` / `tests/system/` `--arch aarch64` automation.

### Architectural Baseline (Agreed with User)
- **Scope Boundary (Option 1 — Strictly Core `virt` Hardware):**
  - Core QEMU `virt` peripherals only: **GICv3** (Distributor `GICD` + Redistributor `GICR` + per-CPU `ICC_*_EL1` CPU Interface), **PL011 UART**, **PL031 RTC**, **ARM Generic Timer** (`62.5 MHz` wall-clock + deterministic tick mode), and built-in **PSCI 1.1** (`hvc` conduit).
  - Direct EL1 Linux ARM64 `Image` boot (64-byte `ARM\x64` header, no external UEFI/TF-A firmware needed, `X0 = dtb_addr`, `X1..X3 = 0`) + bare-metal `EM_AARCH64` ELF64 boot.
  - **No VirtIO devices or PCIe ECAM in Project 3** — all VirtIO (MMIO + PCIe) and `GICv3 ITS` stay cleanly in Project 4.
- **Selected Implementation Approach (Approach A):**
  - Cohesive single `Gicv3` controller (`src/hw/intc/gicv3.{hpp,cpp}`) owning `GICD`, per-CPU `GICR`, and per-CPU `A64GicSysRegTarget` CPU interfaces behind a single internal mutex + lock-free atomic per-CPU wake/pending state, implementing `PlatformIrqController` so `PL011`, `PL031`, and Project 4 VirtIO/ITS reuse the exact same IRQ contract.
  - Fixed-thread SMP model preserved in `Machine`/`SmpCoordinator`, extended with minimal arch-neutral power-state hooks (`ArchCpu::IsPoweredOff()`, `ArchCpu::HasPendingPowerOn()`, `ArchCpu::ConsumePendingPowerOn(CpuContext&)`, and `SmpCoordinator::WaitWhilePoweredOff(CpuContext&)`) plus cross-CPU inner-shareable TLB/I-cache broadcast hooks (`TLBI *IS` / `IC IALLUIS` via `SmpCoordinator::RunAtSafepoint()`).
- **Mandatory Acceptance Gate (Option A — Agreed with User):**
  - Project 3 is **not complete** until an unmodified upstream Linux 6.12 LTS `aarch64` `Image` + Alpine initramfs boots under `build/prism --arch aarch64 --machine virt --smp 2` (on both IR interpreter and native JIT) to an interactive multi-CPU shell (`nproc == 2`, `date`, `poweroff -f`, `reboot -f`), fixing any real-kernel CPU/MMU/SysReg/GICv3 gaps uncovered during bring-up.

### Goals
1. **QEMU `virt` Memory Map Fidelity (`arm_virt_map.hpp`):** Exact QEMU `virt` physical addresses and GICv3 INTIDs (capped at existing global `prism::kMaxCpus = 8U`) so unmodified upstream Linux 6.12 LTS `aarch64` kernels probe every driver cleanly from the generated FDT.
2. **AArch64 Core SMP & Linux 6.12 Bring-Up Fixes (`src/core/arch/aarch64/`):**
   - Complete `IsGicIccSysReg()` coverage (adding `ICC_PMR_EL1` `3,0,4,6,0` and `ICC_AP1R0..3_EL1` `3,0,12,9,0..3`).
   - ARMv8-mandated RAZ (read-as-zero) at EL1 for unimplemented `op0=3, op1=0, CRn=0, CRm=4..7` ID registers (`ID_AA64MMFR3/4_EL1`, `ID_AA64PFR2_EL1`, `ID_AA64AFR0/1_EL1`, `ID_AA64ISAR3_EL1`, etc.) probed by Linux 6.12 `cpufeature.c`.
   - Prompt IRQ/timer re-evaluation: zero `cpu->exec_budget` in `HelperA64Msr` on `ICC_*`, `DAIF`, and timer (`kTimerChanged`) writes so unmasked IRQs are delivered immediately instead of waiting for a 4096-instruction slice boundary.
   - Cross-CPU inner-shareable broadcast for `TLBI *IS` (`CRm = 3`) and `IC IALLUIS` (`CRm = 1`) via `SmpCoordinator::RunAtSafepoint()` so `--smp 2+` Linux never observes stale remote PTEs or stale remote JIT blocks.
3. **Linux-Grade `GICv3` (`GICD` + `GICR` + `ICC_*_EL1`):** Supports GICv3 affinity routing (`ARE_NS = 1`, `DS = 1`), Group 1 Non-Secure interrupts, SGI (`0..15`), PPI (`16..31`), SPI (`32..255`), per-interrupt enable/pending/active/priority/config/irouter, priority masking (`ICC_PMR_EL1`), active priority stack & drop (`ICC_RPR_EL1`, `ICC_IAR1_EL1`, `ICC_EOIR1_EL1`, `ICC_DIR_EL1`, `ICC_AP1R0..3_EL1`), `ICC_SGI1R_EL1` unicast & broadcast IPIs, and exact level-sensitive timer PPI synchronization.
4. **Interactive `PL011` Serial Console & `PL031` RTC:** Full Linux `amba-pl011` (`ttyAMA0`) + `earlycon=pl011,0x09000000` console with PrimeCell IDs, RX/TX FIFOs, interrupt mask/clear, and `ConsoleDevice` integration; `arm,pl031` RTC with host UTC seconds, offset writes, match alarm via `IoEventLoop`, and PrimeCell IDs.
5. **Built-In `PSCI 1.1` & SMP Lifecycle:** Supports `SMCCC_VERSION` (`1.1`), `SMCCC_ARCH_FEATURES`, `PSCI_VERSION` (`1.1`), `PSCI_FEATURES`, `CPU_ON` (32/64-bit), `CPU_OFF`, `AFFINITY_INFO`, `CPU_SUSPEND`, `MIGRATE_INFO_TYPE`, `SYSTEM_OFF`, `SYSTEM_RESET`, wired cleanly to `Machine` shutdown and warm reboot (`--no-reboot` respected).
6. **Direct ARM64 Linux `Image` & ELF64 Boot + FDT v17:** `LoadArm64BootImages` + `BuildArmVirtFdt` generating a Linux-compliant FDT (`/cpus`, `/psci`, `/intc`, `/timer`, `/pl011`, `/pl031`, `/apb-pclk`, `/memory`, `/chosen` with `bootargs`, `stdout-path`, `rng-seed`, and `linux,initrd-{start,end}`).
7. **Zero Regression & Hygiene:** Preserve exact **6 CMake static libraries**, **0 include-DAG violations** in `scripts/check_include_dag.py --verbose`, **0 `-Werror` warnings**, `clang-format` clean, and 100% passing RISC-V + AArch64 CTest & Python test suites.

### Non-Goals & Anti-Goals
- **Non-Goals:** GICv3 ITS / LPIs, PCIe ECAM, VirtIO MMIO/PCI devices, UEFI/EDK2 flash (`pflash`), EL2/EL3/Secure Group 0 interrupts, full `scripts/linux.py` / `tests/system/` CI harness automation for VirtIO/GDB (all deferred to Project 4).
- **Anti-Goals:**
  - Never mutate a target CPU's `CpuState` or non-atomic `SoftTlb` directly from another CPU's thread outside `SmpCoordinator::RunAtSafepoint()`.
  - Never allow a powered-off secondary CPU to block `SmpCoordinator::RunAtSafepoint()` or falsely wake on timer/IRQ ticks.
  - Never leak `core/arch/aarch64/*` or `hw/intc/gicv3.hpp` into arch-neutral `src/machine/*.{hpp,cpp}` or `src/machine/boot/*`.
  - Never widen `prism::kMaxCpus` beyond `8U` or touch `AddressSpace::code_page_harts_` (`uint32_t`).

---

## 2. Approaches Considered

### Approach A (Selected): Cohesive `Gicv3` Single Controller + Fixed-Thread `ArchCpu` Power-State & Safepoint Broadcast Hooks
- One `Gicv3` class owns `GICD`, per-CPU `GICR`, and per-CPU `ICC_*_EL1` CPU interfaces behind a single internal mutex + atomic per-CPU pending flags, exposing two thin MMIO `Device` views (`GicdView`, `GicrView`) and implementing `PlatformIrqController`.
- `Machine::Run()` keeps its fixed `N` worker thread topology; secondary CPUs start with `powered_off = true` and sleep in `SmpCoordinator::WaitWhilePoweredOff()` using the same lock-disjoint `WfiSafepointGuard` + `wake_cv_` mechanism as `HandleWfiIdle()`. `PSCI CPU_ON` atomically posts a start request `{entry_pc, context_id}` and notifies `wake_cv_`; the target CPU resets itself cleanly on its own thread.
- Cross-CPU `TLBI *IS` and `IC IALLUIS` execute synchronously via `SmpCoordinator::RunAtSafepoint()`, safely flushing every sibling CPU's non-atomic `SoftTlb` and `LocalVaddrCache` with zero data races and zero `DSB` translator overhead.
- **Why selected:** Zero cross-thread `CpuState`/`SoftTlb` races, zero lock-inversion risk across `GICD`/`GICR`/`ICC`, 100% compatible with GDB all-stop safepoints and `PSCI SYSTEM_RESET` warm reboot, and drops directly into `PlatformIrqController` for Project 4 VirtIO/ITS.

### Approach B (Rejected): Split GICD/GICR/ICC Classes + Dynamic Secondary Thread Spawning
- Separate distributor, redistributor, and CPU-interface classes communicating via callbacks, plus dynamic `std::thread` creation on `PSCI CPU_ON` and join on `CPU_OFF`.
- **Why rejected:** Breaks `SmpCoordinator::total_active_cpus_` fixed-worker invariants, complicates warm reboot and CPU hotplug thread teardown, introduces GDB `qThreadInfo` races, and creates multi-lock ordering hazards between SPI assertion and `ICC_IAR1_EL1` acknowledgement.

---

## 3. Detailed Architecture & Component Design

### 3.1 QEMU `virt` ARM64 Physical Memory & Interrupt Map (`src/machine/boards/arm_virt/arm_virt_map.hpp`)

Exact alignment with QEMU `hw/arm/virt.c` (`VIRT_*` constants), sized cleanly to existing global `prism::kMaxCpus = 8U` (our call — avoids widening Layer-0 `AddressSpace::code_page_harts_` and matches `VirtBoard`):

| Region / Device | Base Address | Size | INTID / Notes |
|---|---|---|---|
| **GICv3 Distributor (`GICD`)** | `0x0800'0000` | `0x0001'0000` (64 KiB) | SPIs `32..255` (`kNumSpis = 224`, total `256` INTIDs) |
| **GICv3 Redistributor (`GICR`)** | `0x080A'0000` | `0x0002'0000 * N` (128 KiB/CPU) | Frame 0 (`+0x00000` RD_base 64K) + Frame 1 (`+0x10000` SGI_base 64K) per CPU; up to `kMaxCpus = 8` (`1 MiB` total, well below `0x0900'0000`) |
| **PL011 UART0 (`ttyAMA0`)** | `0x0900'0000` | `0x0000'1000` (4 KiB) | SPI 1 (`INTID = 33`), `arm,pl011` / `arm,primecell`, 24 MHz `apb-pclk` |
| **PL031 RTC** | `0x0901'0000` | `0x0000'1000` (4 KiB) | SPI 2 (`INTID = 34`), `arm,pl031` / `arm,primecell` |
| **DRAM** | `0x4000'0000` | `ram_mb` MiB (default 128 MiB) | Direct Linux `Image` + initrd + DTB v17 |

**ARM Generic Timer PPIs (exact ARMv8 & QEMU `virt` standard):**
- `kPpiSptimer = 29` (Secure Physical Timer — IRQ index `13` in DTB)
- `kPpiPtimerNs = 30` (Non-Secure Physical Timer `CNTP_*_EL0` — IRQ index `14` in DTB)
- `kPpiVtimer = 27` (Virtual Timer `CNTV_*_EL0` — IRQ index `11` in DTB, primary Linux EL1 clockevent)
- `kPpiHtimer = 26` (Hypervisor Timer — IRQ index `10` in DTB, unused in EL1)
- **System Counter Frequency:** `kTimerFreqHz = 62'500'000ULL` (62.5 MHz, matching `A64SysRegBank::kDefaultCntFrqHz`).

---

### 3.2 Targeted AArch64 Core & SMP Coherency Updates (`src/core/arch/aarch64/`, `src/machine/smp_coordinator.*`)

Before mounting `Gicv3` and booting Linux 6.12 SMP, four targeted fixes/extensions land in the AArch64 core and `SmpCoordinator`:

1. **Complete `IsGicIccSysReg()` (`src/core/arch/aarch64/a64_defs.hpp`):**
   - Recognize ALL GICv3 EL1 CPU-interface system registers:
     - `ICC_PMR_EL1` (`op0=3, op1=0, CRn=4, CRm=6, op2=0`)
     - `ICC_IAR0/EOIR0/HPPIR0/BPR0/AP0R*/AP1R*/DIR/RPR/SGI1R/ASGI1R/SGI0R/IAR1/EOIR1/HPPIR1/BPR1/CTLR/SRE/IGRPEN0/IGRPEN1` (`op0=3, op1=0, CRn=12, CRm=8..12`)
2. **ARMv8 ID-Space RAZ at EL1 (`src/core/arch/aarch64/a64_sysregs.cpp`):**
   - Per ARMv8-A ARM §D13.1.4, any unimplemented system register in the EL1 ID space (`op0=3, op1=0, CRn=0, CRm=1..7`) reads as `0` (RAZ) at EL1 rather than trapping `UNKNOWN` (while still trapping at EL0), matching Linux 6.12 `arch/arm64/kernel/cpufeature.c` probing of `ID_AA64PFR2_EL1`, `ID_AA64MMFR3/4_EL1`, `ID_AA64ISAR2/3_EL1`, `ID_AA64AFR0/1_EL1`, `ID_AA64ZFR0_EL1`, `ID_AA64SMFR0_EL1`, etc.
3. **Immediate IRQ/Timer Slice Exit (`src/core/arch/aarch64/a64_runtime_helpers.cpp`):**
   - In `HelperA64Msr`: set `cpu->exec_budget = 0` whenever `IsGicIccSysReg(key)`, `key == kDaif`, or `(res.change_flags & a64_sysreg_change::kTimerChanged) != 0U`, so newly unmasked IRQs, `ICC_PMR_EL1`/`ICC_IGRPEN1_EL1` changes, `ICC_EOIR1_EL1` deactivations, and immediate timer deadlines are evaluated right at the TB boundary without waiting for a 4096-insn slice.
   - Note: `A64SysRegBank::Write(kDaif)` and `A64SysRegBank::Write(kCnt*_El0)` already return `kTimerChanged` / `kSpecFlagsChanged`; verify `IsGicIccSysReg` writes also exit cleanly.
4. **Cross-CPU Inner-Shareable `TLBI *IS` & `IC IALLUIS` Broadcast (`CpuRuntimeHooks`, `SmpCoordinator`, `ArchCpu`, `A64RuntimeEnv`, `HelperA64Sys`):**
   - Unlike RISC-V Linux (which sends SBI `RFENCE` IPIs), ARM64 Linux SMP relies on hardware-broadcast `TLBI *IS` (`CRm = 3`) and `IC IALLUIS` (`CRm = 1`) without IPIs.
   - Add an arch-neutral `FlushTlbLocal(CpuContext& ctx, uint8_t scope, Addr vaddr)` hook on `ArchCpu` (default: calls `FlushAllTlb(ctx)`) and two arch-neutral callbacks on `CpuRuntimeHooks` / `A64RuntimeEnv`:
     - `on_broadcast_tlb_flush(uint8_t scope, uint64_t vaddr)` (`scope`: `0 = all paged`, `1 = non-global / ASID`, `2 = single VA`)
     - `on_broadcast_icache_flush()`
   - Wired by `Machine` to `SmpCoordinator::BroadcastTlbFlush(origin_cpu_id, scope, vaddr)` and `SmpCoordinator::BroadcastIcacheFlush()`:
     - When `cpus_.size() <= 1`, no-op (caller already flushed its own CPU).
     - When `cpus_.size() > 1`, executes `RunAtSafepoint([&]() { ... })` so while all sibling CPUs are safely parked (zero race on non-atomic `SoftTlb` or `LocalVaddrCache`!), every sibling CPU runs its local `FlushTlbLocal` + matching `engine->FlushVaddr*` (or `FlushAllCpuJit` + `DrainPendingSmc` for `IC IALLUIS`).
   - In `HelperA64Sys`:
     - For `TLBI` with `CRm == 3` (`VMALLE1IS`, `VAE1IS`, `ASIDE1IS`, `VAAE1IS`, `VALE1IS`, `VAALE1IS`): perform local flush, then invoke `env->on_broadcast_tlb_flush(scope, va)`!
     - For `IC IALLUIS` (`op1=0, CRn=7, CRm=1, op2=0`): perform local flush, then invoke `env->on_broadcast_icache_flush()`!

---

### 3.3 Arch-Neutral `PlatformIrqController` Cleanup (`src/hw/intc/irq_controller.hpp`)
- Replace `#include "core/arch/riscv/aia_interface.hpp"` with a forward declaration `class ImsicCsrTarget;` so `irq_controller.hpp` has **zero** `core/arch/*` dependencies and cleanly serves both RISC-V (`Plic`, `AiaController`) and AArch64 (`Gicv3`).
- `Gicv3` implements `PlatformIrqController`:
  - **Explicit INTID Contract (our call):** `Gicv3::SetIrq(uint32_t spi_intid, bool level)` accepts **full GIC INTID (`32..255`)** so `Pl011` uses `kIrqUart = 33U`, `Pl031` uses `kIrqRtc = 34U`, and Project 4 VirtIO devices use `32 + 16 + slot`, eliminating off-by-32 ambiguity.
  - `MeipPending` / `SeipPending` return `false` (RISC-V only); AArch64-specific methods (`IrqPending(cpu_id)`, `FiqPending(cpu_id)`, `HasPendingWake(cpu_id)`, `SetPpi(cpu_id, ppi_intid, level)`, `CpuGicTarget(cpu_id)`, `SetCpuTimerPoll(cpu_id, cb)`) live on `Gicv3`.

---

### 3.4 `Gicv3` Interrupt Controller (`src/hw/intc/gicv3.{hpp,cpp}`)

Implements ARM GICv3 architecture (`IHI 0069`) for EL1 Non-Secure Group 1 operation (`GICD_CTLR.ARE_NS = 1`, `DS = 1` single security state — matching QEMU `virt` EL1 Linux boot without EL3):

#### 3.4.1 Data Model, Concurrency & Timer PPI Freshness
- **Supported INTIDs:** `kNumIntids = 256` (`0..15` SGI, `16..31` PPI per-CPU; `32..255` shared SPIs).
- **Single Mutex + Lock-Free Fast Poll:**
  - All MMIO and `ICC_*_EL1` reads/writes lock `mutable std::mutex mu_`.
  - After every state update, `RecomputeCpuLocked(cpu_id)` computes the highest-priority pending-and-not-active enabled Group 1 interrupt (`hppi_intid`, `hppi_prio`) and compares against `icc_pmr` and the active running priority (`running_prio`).
  - Publishes two `std::atomic<bool>` arrays per CPU:
    - `irq_pending_[cpu_id]`: `gicd_enable_grp1 && icc_igrpen1 && hppi_intid != 1023 && hppi_prio < min(icc_pmr, running_prio)`
    - `wake_pending_[cpu_id]`: any pending enabled Group 1 interrupt (for ARMv8 WFI wakeup).
  - Invokes `irq_wake_cb_` strictly **outside** `mu_` whenever any CPU transitions from not-pending to pending (never nesting `Gicv3::mu_` with `SmpCoordinator::wake_mu_`).
- **Exact Level-Sensitive Timer PPI Freshness (Zero Spurious Timer Storms):**
  - Each CPU binds a per-CPU `timer_poll_cb(bool& vtimer_pending, bool& ptimer_pending)` on `Gicv3` (reading `a64_cpu.SysRegs().TimerPendingVirtual()` / `TimerPendingPhysical()`).
  - Whenever `cpu_id` executes `ICC_IAR1_EL1`, `ICC_EOIR1_EL1`, or `ICC_HPPIR1_EL1` (always on `cpu_id`'s own thread!), `Gicv3` polls `timer_poll_cb` **outside** `mu_`, updates PPI 27 & PPI 30 level states inside `mu_`, and then acknowledges/deactivates and recomputes `irq_pending_[cpu_id]`.
  - Guarantees zero spurious double-timer-interrupts when Linux reprograms `CNTV_CVAL_EL0` / `CNTV_CTL_EL0` right before writing `ICC_EOIR1_EL1`.

#### 3.4.2 Distributor (`GICD`, `0x0800'0000`, 64 KiB)
- `0x0000` `GICD_CTLR`: supports `EnableGrp1NS` (bit 1) / `EnableGrp1` (bit 0/1 under `DS = 1`), `ARE_NS` (bit 4, RAO/WI = 1), `DS` (bit 6, RAO/WI = 1), `RWP` (bit 31, always 0).
- `0x0004` `GICD_TYPER`: `ITLinesNumber = (256 / 32) - 1 = 7`, `IDbits = 15` (16-bit INTIDs), `SecurityExtn = 0`, `MBIS = 0`, `LPIS = 0` (Project 4 enables `LPIS` with ITS).
- `0x0008` `GICD_IIDR`: `0x0001'043B` (ARM Ltd GIC-500 compatible).
- `0x0080..0x009F` `GICD_IGROUPR<n>`: RW (Group 1 under `DS = 1`).
- `0x0100..0x011F` `GICD_ISENABLER<n>`, `0x0180..0x019F` `GICD_ICENABLER<n>`: SPI enable bits (`32..255`).
- `0x0200..0x021F` `GICD_ISPENDR<n>`, `0x0280..0x029F` `GICD_ICPENDR<n>`: SPI software pending state (ORed with hardware `level_high` for level-triggered SPIs).
- `0x0300..0x031F` `GICD_ISACTIVER<n>`, `0x0380..0x039F` `GICD_ICACTIVER<n>`: SPI active state.
- `0x0400..0x04FF` `GICD_IPRIORITYR<n>`: byte/half/word accessible (`size = 1, 2, 4`) per-SPI priority (`bits [7:4]` implemented).
- `0x0C00..0x0C3F` `GICD_ICFGR<n>`: 2 bits per SPI (`bit 1`: `0 = level`, `1 = edge`).
- `0x6100..0x67F8` `GICD_IROUTER<32..255>`: 64-bit (`size = 4` or `8`) affinity routing (`Aff0 = bits [7:0]` selects target `cpu_id`; bit 31 `IRM = 1` routes to CPU 0).
- `0xFFE8` `GICD_PIDR2`: `(0x3 << 4) | 0xB` (`ArchRev = 3` — mandatory for Linux `irq-gic-v3.c`).

#### 3.4.3 Redistributor (`GICR`, `0x080A'0000`, `num_cpus * 128 KiB`)
Each CPU `c` owns a 128 KiB stride at `c * 0x20000`:
- **RD_base frame (`+0x00000..+0x0FFFF`):**
  - `0x0000` `GICR_CTLR`: RWP = 0.
  - `0x0004` `GICR_IIDR`: `0x0001'043B`.
  - `0x0008` `GICR_TYPER` (64-bit, supports 32-bit lo/hi or 64-bit read): `Aff0 = c` in `[39:32]`, `ProcessorNumber = c` in `[23:8]`, `Last` (bit 4) = `1` iff `c == num_cpus - 1`, `VLPIS = 0`, `PLPIS = 0`.
  - `0x0014` `GICR_WAKER`: `ProcessorSleep` (bit 1) RW; `ChildrenAsleep` (bit 2) mirrors `ProcessorSleep` immediately.
  - `0xFFE8` `GICR_PIDR2`: `(0x3 << 4) | 0xB` (`ArchRev = 3`).
- **SGI_base frame (`+0x10000..+0x1FFFF`):**
  - `0x0080` `GICR_IGROUPR0`, `0x0100`/`0x0180` `GICR_IS/ICENABLER0`, `0x0200`/`0x0280` `GICR_IS/ICPENDR0`, `0x0300`/`0x0380` `GICR_IS/ICACTIVER0`, `0x0400..0x041F` `GICR_IPRIORITYR0..7` (byte/half/word accessible), `0x0C00` `GICR_ICFGR0` (SGIs fixed edge-triggered `0xAAAA'AAAA`), `0x0C04` `GICR_ICFGR1` (PPIs `16..31`, default level-sensitive).

#### 3.4.4 Per-CPU `ICC_*_EL1` System Registers (`A64GicSysRegTarget`)
- `ICC_SRE_EL1` (`3,0,12,12,5`): returns `0x7` (`SRE=1 | DFB=1 | DIB=1`).
- `ICC_PMR_EL1` (`3,0,4,6,0`): 8-bit priority mask (`val & 0xFF`).
- `ICC_BPR1_EL1` (`3,0,12,12,3`) & `ICC_BPR0_EL1` (`3,0,12,8,3`): binary point (default `3`, RW).
- `ICC_CTLR_EL1` (`3,0,12,12,4`): `EOImode` (bit 1) RW; read returns `(7 << 8) | (7 << 11) | eoi_mode`.
- `ICC_IGRPEN1_EL1` (`3,0,12,12,7`): bit 0 enables Group 1 IRQ delivery to CPU `c`.
- `ICC_IGRPEN0_EL1` (`3,0,12,12,6`): RAZ/WI.
- `ICC_IAR1_EL1` (`3,0,12,12,0`): refreshes timer PPIs, claims highest-priority pending enabled Group 1 INTID (`< min(PMR, running_prio)`), marks Active, clears pending (for edge/SGI), pushes priority onto `active_prio_stack_`, updates `irq_pending_`, returns `INTID` (or `1023`).
- `ICC_EOIR1_EL1` (`3,0,12,12,1`): refreshes timer PPIs, drops highest active priority, and if `EOImode == 0` deactivates `INTID`; updates `irq_pending_`.
- `ICC_DIR_EL1` (`3,0,12,11,1`): deactivates `INTID` (used when `EOImode == 1`), updates `irq_pending_`.
- `ICC_HPPIR1_EL1` (`3,0,12,12,2`): returns current highest-priority pending INTID (or `1023`) without claiming.
- `ICC_RPR_EL1` (`3,0,12,11,3`): returns current running priority (`0xFF` when idle).
- `ICC_AP1R0..3_EL1` (`3,0,12,9,0..3`): active priority bitmask read/write.
- `ICC_SGI1R_EL1` (`3,0,12,11,5`, WO): `INTID = (val >> 24) & 0xF`, `IRM = (val >> 40) & 1`, `Aff1 = (val >> 16) & 0xFF`, `TargetList = val & 0xFFFF`; asserts SGI on all other CPUs (`IRM == 1`) or matching `TargetList` CPUs (`IRM == 0 && Aff1 == 0`) and wakes targets via `irq_wake_cb_` outside `mu_`.

---

### 3.5 `PL011` UART (`src/hw/misc/pl011.{hpp,cpp}`) & `PL031` RTC (`src/hw/misc/pl031.{hpp,cpp}`)

#### 3.5.1 `Pl011` (`0x0900'0000`, 4 KiB, SPI 33)
Implements `Device` and `ConsoleDevice`:
- `0x000` `UARTDR` (Read pops RX FIFO; `Peek` side-effect-free; Write emits via `tx_cb_` strictly outside `mu_`), `0x004` `UARTRSR/ECR`, `0x018` `UARTFR` (`TXFE=1`, `RXFE=rx_fifo.empty()`, `RXFF=rx_fifo.size()>=16`, `BUSY=0`), `0x024` `IBRD`, `0x028` `FBRD`, `0x02C` `LCR_H`, `0x030` `CR` (reset `0x0300`), `0x034` `IFLS` (reset `0x12`), `0x038` `IMSC`, `0x03C` `RIS` (`TXRIS` high when TX ready; `RXRIS`/`RTRIS` high when RX non-empty), `0x040` `MIS = RIS & IMSC` (drives SPI 33), `0x044` `ICR` (W1C), and `0xFE0..0xFFC` PrimeCell IDs (`PID = {0x11, 0x10, 0x14, 0x00}`, `CID = {0x0D, 0xF0, 0x05, 0xB1}`).
- Bounded RX FIFO (`kFifoCapacity = 256`); `PushRxByte` pushes under `mu_`, refreshes `MIS`, and asserts SPI 33.

#### 3.5.2 `Pl031` (`0x0901'0000`, 4 KiB, SPI 34)
Implements `Device` (mirroring `GoldfishRtc`'s out-of-lock alarm scheduler drain discipline):
- `0x000` `RTCDR` (`now_sec_fn_() + offset_sec_`), `0x004` `RTCMR` (alarm match via `IoEventLoop`, clamped to `kMaxTimerDelayMs`), `0x008` `RTCLR` (`offset_sec_ = value - now_sec_fn_()`), `0x00C` `RTCCR` (reset 1), `0x010` `RTCIMSC`, `0x014` `RTCRIS`, `0x018` `RTCMIS`, `0x01C` `RTCICR` (W1C), and `0xFE0..0xFFC` PrimeCell IDs (`PID = {0x31, 0x10, 0x04, 0x00}`, `CID = {0x0D, 0xF0, 0x05, 0xB1}`).

---

### 3.6 ARM Generic Timer Counter, Built-In `PSCI 1.1` & Secondary CPU Power-State Hooks

#### 3.6.1 `ArmSystemCounter` (inside `ArmVirtBoard`)
- Thread-safe 64-bit monotonic counter at `62.5 MHz` (`kTimerFreqHz`), supporting wall-clock `steady_clock` mode (enabled automatically for Linux `Image` boot) and deterministic `AdvanceTicks` / `AdvanceTo` mode (for bare-metal ELF64 unit tests).

#### 3.6.2 Built-In `PSCI 1.1` (`src/machine/boards/arm_virt/arm_psci.{hpp,cpp}`)
Wired as each `Aarch64Cpu`'s `psci_handler(CpuState&, uint32_t imm16, bool is_smc)`:
- Accepts `HVC #0` (and tolerates `SMC #0` for bare-metal convenience; rejects `imm16 != 0`).
- Function IDs (`X0`/`W0`):
  - `0x8000'0000` `SMCCC_VERSION` → `0x0001'0001` (SMCCC 1.1)
  - `0x8000'0001` `SMCCC_ARCH_FEATURES` → `0` for `SMCCC_VERSION`, else `-1`
  - `0x8400'0000` `PSCI_VERSION` → `0x0001'0001` (PSCI 1.1)
  - `0x8400'000A` `PSCI_FEATURES(fid)` → `0` for implemented PSCI FIDs, else `-1`
  - `0x8400'0003` / `0xC400'0003` `CPU_ON(mpidr, entry, ctx)`: validates `target_cpu = mpidr & 0xFF < num_cpus` (upper affinity bits 0, else `-2` `INVALID_PARAMETERS`), transitions `OFF` → `PENDING_ON` (else `-4` `ALREADY_ON`), delivers `{entry, ctx}` to target `Aarch64Cpu`'s atomic start slot, calls `on_irq_wake_()`, returns `0`.
  - `0x8400'0002` `CPU_OFF`: marks calling CPU `OFF`, sets `powered_off_ = true` and `cpu.exec_budget = 0`, returns `0`.
  - `0x8400'0004` / `0xC400'0004` `AFFINITY_INFO(mpidr, level)`: returns `0` (`ON` / `PENDING_ON`), `1` (`OFF`), or `-2`.
  - `0x8400'0001` / `0xC400'0001` `CPU_SUSPEND`: shallow standby (`wfi_requested = true`, returns `0`).
  - `0x8400'0006` `MIGRATE_INFO_TYPE` → `2` (TOS not present).
  - `0x8400'0008` `SYSTEM_OFF` → invokes `on_poweroff_(0)` + `cpu.exec_budget = 0`, returns `0`.
  - `0x8400'0009` `SYSTEM_RESET` → invokes `on_reset_()` + `cpu.exec_budget = 0`, returns `0`.
  - Unrecognized FID → returns `-1` (`NOT_SUPPORTED`) cleanly without trapping.

#### 3.6.3 Arch-Neutral Secondary CPU Power-State Hooks (`ArchCpu`, `CpuBootParams`, `SmpCoordinator`, `Machine`)
- **`CpuBootParams` (`src/machine/cpu_context.hpp`):** add `bool secondary_start_off = false;`.
- **`PlatformBootInfo` (`src/machine/platform_board.hpp`):** add `bool secondary_start_off = false;` (`ArmVirtBoard` sets `true` uniformly for ALL boots — both Linux `Image` and `EM_AARCH64` ELF64 — matching QEMU `-M virt`! Our call; direct low-level `Aarch64Cpu` unit tests keep default `false`).
- **`ArchCpu` (`src/machine/arch_cpu.hpp`):** add 3 minimal default-implemented virtual hooks (zero impact on `RiscvCpu`):
  ```cpp
  virtual bool IsPoweredOff() const noexcept { return false; }
  virtual bool HasPendingPowerOn() const noexcept { return false; }
  virtual bool ConsumePendingPowerOn(CpuContext& /*ctx*/) { return false; }
  virtual void FlushTlbLocal(CpuContext& ctx, uint8_t /*scope*/, Addr /*vaddr*/) {
    FlushAllTlb(ctx);
  }
  ```
- **`SmpCoordinator::WaitWhilePoweredOff(CpuContext& ctx)`:** parks inside `WfiSafepointGuard` + `wake_mu_` (incrementing `sleeping_cpus_`, `cpu_next_timer_[id] = UINT64_MAX`) waiting on `wake_cv_` until `ShouldStop() || SafepointRequested() || ctx.arch->HasPendingPowerOn()`. Deadlock-free with GDB all-stop safepoints, `SharedTbStore` flushes, and CPU 0 WFI timer advancement.
- **`Machine::RunCpuLoop`:** before IRQ sync/execution, if `ctx.arch->IsPoweredOff()`, attempts `ConsumePendingPowerOn(ctx)` (flushing that CPU's local JIT cache on wake) or waits in `smp_->WaitWhilePoweredOff(ctx)`.

---

### 3.7 ARM64 Linux `Image` Boot Loader, `ArmVirtFdt` & `ArmVirtBoard`

#### 3.7.1 `LoadArm64BootImages` (`src/machine/boot/boot_loader.{hpp,cpp}`)
- **ELF64 path (`IsElfFile(kernel_path)`):** calls `LoadElf64(kernel_path, bus, GuestArch::AARCH64)` and places generated FDT in DRAM (passing `dtb_addr` in `X0`) with strict non-overlap against `[min_paddr, max_paddr)`.
- **ARM64 Linux `Image` path (`Documentation/arch/arm64/booting.rst`):**
  - Parses 64-byte header: validates `magic` at `+0x38` == `0x644D5241` (`"ARM\x64"` LE), reads `text_offset` (`+0x08`, defaults to `0x80000` if `image_size == 0`) and `image_size` (`+0x10`, fallback to file size).
  - Loads kernel at `dram_base + text_offset` and zero-fills `.bss` tail `[file_size, max(file_size, image_size))`.
  - Places DTB v17 at a **2 MiB-aligned** address near top of DRAM (strictly within first 512 MiB of DRAM and non-overlapping with kernel), places optional `--initrd` 4 KiB-aligned immediately below DTB, re-synthesizes DTB with final `[initrd_start, initrd_end)`, and writes `--dtb-dump` if requested.

#### 3.7.2 `BuildArmVirtFdt` (`src/machine/boards/arm_virt/arm_virt_fdt.{hpp,cpp}`)
Generates a `libfdt`-validated DTB v17 matching QEMU `virt`:
- Root: `compatible = "linux,dummy-virt"`, `#address-cells = <2>`, `#size-cells = <2>`, `interrupt-parent = <&intc>`.
- `/chosen`: `bootargs` (default `"console=ttyAMA0 earlycon=pl011,0x09000000"`), `stdout-path = "/pl011@9000000"`, 32-byte `rng-seed` from `FillHostEntropy`, and 64-bit `linux,initrd-start`/`linux,initrd-end` when initrd is provided.
- `/memory@40000000`: `device_type = "memory"`, `reg = <0x0 0x40000000 size_hi size_lo>`.
- `/cpus`: `cpu@0..cpu@(N-1)` with `device_type = "cpu"`, `compatible = "arm,cortex-a57"`, `reg = <id>`, `enable-method = "psci"`.
- `/psci`: `compatible = "arm,psci-1.0", "arm,psci-0.2"`, `method = "hvc"`.
- `/apb-pclk`: `fixed-clock`, `24 MHz`, `phandle = <kPhandleApbPclk>`.
- `/intc@8000000`: `arm,gic-v3`, `#interrupt-cells = <3>`, `interrupt-controller`, `reg = <GICD  GICR>`.
- `/timer`: `arm,armv8-timer`, `always-on`, `interrupts = <1 13 4  1 14 4  1 11 4  1 10 4>`.
- `/pl011@9000000`: `arm,pl011`, `arm,primecell`, `reg`, `interrupts = <0 1 4>`, `clocks = <&apb_pclk &apb_pclk>`, `clock-names = "uartclk", "apb_pclk"`.
- `/pl031@9010000`: `arm,pl031`, `arm,primecell`, `reg`, `interrupts = <0 2 4>`, `clocks = <&apb_pclk>`, `clock-names = "apb_pclk"`.

#### 3.7.3 `ArmVirtBoard` & `board_factory.cpp`
- `ArmVirtBoard` (`src/machine/boards/arm_virt/arm_virt_board.{hpp,cpp}`) owns `AddressSpace`, `ArmSystemCounter`, `Gicv3`, `Pl011`, `Pl031`, and `ArmPsciController`.
- `ValidateBoardConfig` (`src/machine/board_factory.cpp`, following the exact `sifive_u` pattern — our call):
  - Accepts `GuestArch::AARCH64` + `BoardKind::VIRT` with `1 <= num_cpus <= kMaxCpus` (`8`).
  - Ignores default `enable_virtio_rng` (`true` by default with no CLI flag) and default RV64 `isa_str` cleanly.
  - Rejects unsupported Project-4-only flags explicitly with clear diagnostics: `--bios`, `--aia`, `--drive` (`!disk_path.empty()`), `--net` (`net_mode != NONE`), `--vnc`, `--audio` (non-empty and `!= "none"`), `--share`, `--console virtio` (`console_mode == VIRTIO || console_virtio_explicit`), and `--virtio-transport` (`virtio_transport_explicit`).

---

### 3.8 CMake, DAG Hygiene & Verification Matrix

- **CMake (exact 6 static libraries preserved):**
  - `src/hw/CMakeLists.txt`: add `intc/gicv3.cpp`, `misc/pl011.cpp`, `misc/pl031.cpp`.
  - `src/machine/CMakeLists.txt`: add `boards/arm_virt/arm_psci.cpp`, `boards/arm_virt/arm_virt_board.cpp`, `boards/arm_virt/arm_virt_fdt.cpp`.
  - `tests/CMakeLists.txt`: add `unit/test_arm_hw.cpp` (in `prism_hw_host_tests`) and `unit/test_arm_virt_machine.cpp` (in `prism_machine_tests`).
- **Verification Matrix (All Mandatory Before Completion):**
  1. `tests/unit/test_arm_hw.cpp`: `Gicv3` (`GICD`/`GICR`/`ICC_*_EL1`/SGI/PPI/SPI/priority/EOImode), `Pl011`, and `Pl031`.
  2. `tests/unit/test_arm_virt_machine.cpp`: `BuildArmVirtFdt`, `LoadArm64BootImages`, and full `Machine` `--smp 2` end-to-end tests (both IR & JIT) exercising `Gicv3`, `PL011`, `PL031`, Generic Timer PPI 27, `PSCI CPU_ON`, `ICC_SGI1R_EL1`, cross-CPU `TLBI *IS`, `PSCI SYSTEM_RESET` warm reboot (and `--no-reboot`), and `PSCI SYSTEM_OFF`.
  3. **Real Upstream Linux 6.12 LTS `aarch64` SMP Boot Gate (Mandatory):**
     - Acquire/prepare an upstream Alpine `aarch64` Linux 6.12 LTS `Image` + BusyBox `initramfs` locally (outside git-tracked source, e.g., under `linux/`), boot `build/prism --arch aarch64 --machine virt --smp 2 --kernel ... --initrd ...` under both `--backend jit` and `--backend ir`, and verify interactive shell prompt over `PL011` (`ttyAMA0`), `uname -m == aarch64`, `nproc == 2`, `date` (from `PL031`), `reboot -f` warm reboot, and `poweroff -f` clean exit!
     - Any AArch64 CPU/MMU/SysReg/GICv3 bugs uncovered by real Linux 6.12 are fixed cleanly with regression unit tests added.
  4. Full repository hygiene: `-DPRISM_WARNINGS_AS_ERRORS=ON` 0 warnings, full CTest 100% pass, `tests/scripts` 100% pass, `scripts/check_include_dag.py --verbose` 0 violations, `clang-format --dry-run --Werror` 0 diffs.

---

## 4. What Is Left to the Builder

- **Thematic commit slicing (no `phase*` messages):**
  1. `fix(core,machine): complete AArch64 GICv3 ICC/ID-RAZ sysregs and add SMP TLBI/IC broadcast & CPU power-state hooks`
  2. `feat(hw): implement GICv3 (GICD/GICR/ICC), PL011 UART, and PL031 RTC with unit tests`
  3. `feat(machine,boot): add ARM64 Linux Image boot loader, ArmVirtFdt, and built-in PSCI 1.1`
  4. `feat(machine): implement ArmVirtBoard, wire aarch64 virt in board_factory, and add SMP Machine tests`
  5. *(As needed during real Linux 6.12 bring-up)* targeted bug-fix commits with regression tests + `docs: mark Project 3 ARM64 virt hardware and Linux 6.12 SMP boot complete`.
- Exact internal helper decomposition inside `gicv3.cpp` and `arm_virt_board.cpp` is left to the builder.
