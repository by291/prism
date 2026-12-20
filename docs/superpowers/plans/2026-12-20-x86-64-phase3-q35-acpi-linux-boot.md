# `x86_64` Phase 3 — Single-CPU `q35` Platform, ACPI, `LAPIC`/`IOAPIC` & Linux 6.12 Direct Boot Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a complete, QEMU `q35`-compatible `x86_64` platform (`--arch x86_64 -M q35`) with zero-global SMP-ready per-CPU xAPIC + 24-pin IOAPIC + MSI/TSC-Deadline, Q35 I/O port peripherals (`COM1`, `CMOS/RTC`, `ACPI PM` + `PIT ch2` stub, `PCI IO` + `0x0CF9` reset), a zero-dependency arch-neutral `AcpiBuilder` + AML encoder, Q35 static ACPI v2/v6 tables (`RSDP`, `XSDT`, `FADT`, `MADT`, `MCFG`, `DSDT`), 64-bit Linux `bzImage` & `EM_X86_64` ELF64 direct loader, and `X86Q35Board` composing `VirtioBoardHost` — verified by unit/machine tests and live unmodified upstream Alpine Linux 6.12 LTS `--smp 1` boot to interactive `ttyS0` shell, ACPI S5 poweroff, and `0x0CF9` warm reboot.

**Architecture:** Extends Layer 0 `X86ApicTarget` with per-CPU `ReadMmio`/`PeekMmio`/`WriteMmio` routed directly in `X86Mmu` (zero `thread_local` globals, SMP-ready for Phase 4 and relocation-safe); adds cohesive single-lock `X86ApicController` (`src/hw/intc/x86_apic.{hpp,cpp}`) implementing both `PlatformIrqController` and per-CPU `X86ApicTarget`; adds Q35 `IoPortDevice` peripherals (`src/hw/x86/`) reusing `Uart16550` and `PciHostBridge`; adds zero-dependency arch-neutral `AcpiBuilder`/`AmlBuilder` (`src/machine/boot/acpi_builder.{hpp,cpp}`, counterpart to `FdtBuilder` reusable by future AArch64 SBSA ACPI); and assembles `X86Q35Board` (`src/machine/boards/x86_q35/`) composing multi-segment `AddressSpace`, `IoPortSpace`, `X86SystemCounter`, `X86ApicController`, `VirtioBoardHost` (PCIe-only), and Q35 boot/ACPI subsystems wired into `board_factory.cpp`. Strictly obeys `scripts/check_include_dag.py` with zero new third-party dependencies.

**Tech Stack:** C++20, CMake + Ninja (`default` preset), GoogleTest (`prism_core_tests`, `prism_mmu_tests`, `prism_hw_host_tests`, `prism_machine_tests`, `prism_diff_tests`), `clang-format`, `scripts/check_include_dag.py`.

**Design Spec Reference:** `docs/superpowers/specs/2026-12-20-x86-64-support-design.md` (§2, §3, §5.1, §5.2, §5.4, §6 Phase 3).

**User Execution & Style Contract:**
- Commit directly on `main` (no feature branch; never push unless asked).
- Group commits semantically by module/feature using Conventional Commits (`feat(...)`, `fix(...)`, `test(...)`) — never use meaningless `phase3:` prefixes.
- Follow `.clang-format` (Google C++20, 100-column limit) and `.clang-tidy`; include `prism`-style `// ===...===` file banner headers, logical blank lines separating phases/blocks, and detailed comments explaining architectural invariants, lock hierarchy, and design intent.

---

## Architectural Design Overview & Long-Term Invariants

### 1. Zero-Global Per-CPU xAPIC MMIO Dispatch (`X86ApicTarget` + `X86Mmu`)
- On `x86_64` xAPIC, every CPU accesses its **own** Local APIC at the **same** physical page (`IA32_APIC_BASE & ~0xFFF`, default `0xFEE0'0000`).
- Instead of using fragile `thread_local` globals inside a shared `Device`, extend Layer 0 `X86ApicTarget` (`src/core/arch/x86_64/x86_apic_interface.hpp`) with:
  - `virtual uint64_t ReadMmio(uint64_t offset, uint8_t size) noexcept { ... }`
  - `virtual uint64_t PeekMmio(uint64_t offset, uint8_t size) const noexcept { ... }`
  - `virtual void WriteMmio(uint64_t offset, uint8_t size, uint64_t val) noexcept { ... }`
  - `virtual void PollTimer(uint64_t now_ticks) noexcept { ... }`
- Inside `X86Mmu` (`Load`, `Store`, `LoadBytes`, `StoreBytes`, `AtomicRmw`, `AtomicCmpxchg`, `Peek`), whenever `sysregs.ApicTarget() != nullptr`, `(sysregs.ApicBase() & kApicBaseEnable) != 0`, and `(paddr & ~kPageMask) == (sysregs.ApicBase() & ~kPageMask & kMaxPhysAddrMask)`, route the access directly to `sysregs.ApicTarget()->ReadMmio/PeekMmio/WriteMmio(paddr & kPageMask, size, ...)`.
- **Long-term wins:** Works identically for `--smp 1` (Phase 3) and `--smp 1..8` (Phase 4) with zero globals, supports guest `IA32_APIC_BASE` relocation/disable cleanly, makes per-CPU GDB `Peek` exact, and requires zero changes to `AddressSpace` or `Device`.
- **System register & boot handoff readiness:**
  - `X86SysRegBank`: accept optional `uint32_t num_cpus = 1U` (publishing `CPUID.01H:EBX[23:16]` + `EDX[28]` HTT when `num_cpus > 1`, `CPUID.0BH` subleaf 1 `EBX = num_cpus`), advertise `CPUID.01H:EDX[3]` (`PSE`, 2 MiB pages, matching `WalkX86PageTable` + `CR4.PSE`), and implement standard Linux-boot MSRs (`IA32_SYSENTER_CS/ESP/EIP` `0x174..0x176`, `IA32_MTRRCAP` `0xFE` = 0 variable ranges, `IA32_MTRR_DEF_TYPE` `0x2FF`) cleanly.
  - `X86Cpu::ResetToBoot`: when `arch_boot_args[0]` (`boot_params_addr`) is non-zero (Linux 64-bit `bzImage` boot protocol), configure `CS.selector = 0x10` (`__BOOT_CS`), `DS/ES/SS.selector = 0x18` (`__BOOT_DS`), `GDTR = {boot_gdt_base, 0x1F}`, `RSP = 0x0000'FF00`, and `RSI = boot_params_addr` (leaving bare-metal ELF64 `boot_params_addr == 0` behavior 100% unchanged).

### 2. Cohesive Single-Lock `X86ApicController` (`src/hw/intc/x86_apic.{hpp,cpp}`)
- Implements BOTH `PlatformIrqController` (consumed by `Uart16550`, `X86CmosRtc`, `PciHostBridge`, `VirtioBoardHost`) AND per-CPU `X86ApicTarget` (`CpuApicTarget(cpu_id)`).
- **Concurrency & Lock Hierarchy (acyclic, mirroring `Gicv3`):**
  - Single internal `mutable std::mutex mu_` protects all 24 IOAPIC redirection entries (`0xFEC0'0000`, `IOREGSEL`/`IOWIN`, GSIs `0..23`) and all per-CPU LAPIC banks (`0..num_cpus - 1`).
  - Lock-free `std::atomic<bool> wake_pending_[kMaxCpus]` and `std::atomic<uint64_t> timer_deadline_[kMaxCpus]` allow `X86Q35Board::HasPendingWfiIrq()` to stay strictly lock-free inside `SmpCoordinator`'s `wake_cv_.wait_for()` loop.
  - External callbacks (`irq_wake_cb_` and Phase 4 SMP `on_sipi_cb_(target_cpu, vector)`) are ALWAYS invoked strictly **outside** `mu_`.
  - Lock order: peripheral mutex (`Uart16550::mu_`, `X86CmosRtc::mu_`, `PciHostBridge::irq_mu_`) → `X86ApicController::mu_` (leaf).
- **IOAPIC (`0xFEC0'0000`, 4 KiB):**
  - `0x00` `IOREGSEL`, `0x10` `IOWIN`; registers `0x00` `IOAPICID`, `0x01` `IOAPICVER` (`0x0017'0011`: 24 redirection entries, v0x11), `0x02` `IOAPICARB`, `0x10..0x3F` `IOREDTBL[0..23]` (64-bit lo/hi).
  - Exact edge-triggered (`0 -> 1` rising edge delivery) AND level-triggered (`Remote IRR` latch, cleared on matching LAPIC `EOI`, re-triggered if line remains asserted; also triggers immediately when unmasking an already-asserted level line).
- **Per-CPU LAPIC (xAPIC MMIO `0x000..0x3F0` + MSR `IA32_APIC_BASE` + `IA32_TSC_DEADLINE`):**
  - Registers: `ID` (`cpu_id << 24`), `VERSION` (`0x0005'0014`), `TPR`, `PPR` (`max(TPR[7:4], highest_ISR[7:4]) << 4`), `EOI` (clears highest `ISR` bit and notifies IOAPIC to clear `Remote IRR` on matching level-triggered GSIs), `LDR`, `DFR` (`0xFFFF'FFFF`), `SVR` (bit 8 software enable, reset `0xFF`), `ISR[0..7]`, `TMR[0..7]`, `IRR[0..7]`, `ESR`, `ICR_LO`/`ICR_HI` (Fixed, Lowest-Priority, NMI, INIT, SIPI with self/all-incl/all-excl shorthands), `LVT_TIMER` (One-Shot `00`, Periodic `01`, TSC-Deadline `10`), `LVT_{THERMAL,PERF,LINT0,LINT1,ERROR}`, `TIMER_ICR`, `TIMER_CCR` (computed dynamically from `counter_now_fn_()`), `TIMER_DCR` (divisors `1, 2, 4, 8, 16, 32, 64, 128`).
  - **PCIe MSI / MSI-X (`WriteMsi(addr, data, requester_id)`):** Decodes Intel `0xFEE0'0000..0xFEEF'FFFF` MSI address (`dest_id = (addr >> 12) & 0xFF`, `dm = (addr >> 2) & 1`) and data (`vector = data & 0xFF`, `delivery_mode = (data >> 8) & 7`), silently dropping writes outside `0xFEE0'0000..0xFEEF'FFFF`.

### 3. Q35 I/O Port Peripherals (`src/hw/x86/` — Layer 2 `prism_hw`)
- All port ranges in `IoPortSpace` are strictly **pairwise disjoint**:
  - `0x0040..0x0043` & `0x0061`: `X86AcpiPm` minimal PIT ch2 calibration stub (`GATE2` bit 0, `OUT2` bit 5 driven monotonically from `X86SystemCounter` at `1,193,182 Hz`, refresh toggle bit 4) so Linux PIT/TSC calibration never stalls.
  - `0x0070..0x0071`: `X86CmosRtc` (MC146818 UTC wall clock, BCD/binary mode, `UIP = 0`, `VRT = 1`, century `0x32`, IOAPIC GSI 8, deadlock-free `IoEventLoop` alarm drain barrier mirroring `Pl031`).
  - `0x03F8..0x03FF`: `X86UartPort` thin `IoPortDevice` adapter wrapping existing `Uart16550` (IOAPIC GSI 4, `ConsoleDevice*` primary console).
  - `0x0600..0x060F`: `X86AcpiPm` (`+0x00` `PM1a_EVT` W1C status + enable, `+0x04` `PM1a_CNT` `SLP_EN | SLP_TYP=5` → out-of-lock `on_poweroff(0)`, `+0x08` 32-bit `3.579545 MHz` monotonic `PM_TMR` derived from `X86SystemCounter`).
  - `0x0CF8..0x0CFF`: `X86PciIo` single disjoint 8-byte `IoPortDevice`:
    - `0x0CF8` (32-bit): PCI Type 1 `CONFIG_ADDRESS` (`bit 31` enable, Bus `0..255`, Dev `0..31`, Func `0..7`, Reg `0..63`).
    - `0x0CF9` (8-bit): ICH9 Reset Control (`bit 2 = RST_CPU` → out-of-lock `on_reset()`).
    - `0x0CFC..0x0CFF` (1/2/4-byte): forwards to `PciHostBridge::EcamDevice()` when `CONFIG_ADDRESS[31] == 1` (else floating bus `0xFF..` / drop).

### 4. Arch-Neutral `AcpiBuilder` (`src/machine/boot/`) & Q35 Static ACPI (`src/machine/boards/x86_q35/`)
- **`AcpiBuilder` + `AmlBuilder` (`src/machine/boot/acpi_builder.{hpp,cpp}`):**
  - Strictly arch-neutral (zero `core/arch/*`, `hw/intc/*`, `machine/boards/*` includes; passes `check_include_dag.py`), zero third-party deps.
  - Serializes 36-byte `AcpiSdtHeader`, finalizes `length` & 1-byte checksum (`sum % 256 == 0`), builds `RSDP` v2 (36 B with v1 20B + v2 36B checksums) and `XSDT`, and provides deterministic AML bytecode builders (`EncodePkgLength` 1–4B, `NameSeg`/`NameString`, `Integer`, `String`, `EisaId`, `Name`, `Package`, `Buffer`, `Scope`, `Device`, `Method`, `Return`, ACPI Resource Templates with automatic End Tag `0x79 0x00`, and standard PCIe `_OSC`).
- **Q35 Static Tables (`src/machine/boards/x86_q35/x86_acpi.{hpp,cpp}`):**
  - Placed in ACPI-reclaimable RAM `0x000E'0000..0x000F'FFFF` (16-byte aligned): `RSDP` v2, `XSDT`, `FADT` v6 (276 B, `SCI_INT = 9`, `PM1a_EVT = 0x600`, `PM1a_CNT = 0x604`, `PM_TMR = 0x608`, `TMR_VAL_EXT`, `RESET_REG = 0x0CF9` / `0x06`, `CENTURY = 0x32`, `IAPC_BOOT_ARCH = 0`), `MADT` (`LAPIC = 0xFEE0'0000`, `FLAGS = 0` no 8259 PIC, `num_cpus` Local APIC entries, IOAPIC `0xFEC0'0000` GSI 0, SCI ISO override), `MCFG` (`0xB000'0000` Bus `0..255`), and `DSDT` (`\_S5 = {5, 5, 0, 0}`, `\_SB.PCI0` `PNP0A08`/`PNP0A03` with `_CRS` Bus+IO+MMIO32+MMIO64 + `_PRT` Bus 0 `INTA..INTD` → GSIs `16..19` + `_OSC`, `\_SB.COM1` `PNP0501` `0x3F8`/IRQ 4, `\_SB.RTC0` `PNP0B00` `0x70`/IRQ 8).

### 5. Q35 Physical Memory Map, `X86BootLoader` & `X86Q35Board`
- **Physical Map (`src/machine/boards/x86_q35/x86_q35_map.hpp`):**
  - Low DRAM: `0x0000'0000 .. min(ram, 2 GiB)` (Boot GDT `0x1000`, Identity PTs `0x2000..0x7FFF`, Stack top `0xFF00`, `boot_params` `0x1'0000`, Cmdline `0x2'0000`, ACPI `0xE'0000..0xF'FFFF`, Kernel `0x100'0000+`, Initrd near top of low DRAM).
  - PCIe ECAM: `0xB000'0000 .. 0xBFFF'FFFF` (`256 MiB`).
  - PCIe MMIO32: `0xC000'0000 .. 0xEFEF'FFFF` (`~767 MiB`).
  - IOAPIC: `0xFEC0'0000 .. 0xFEC0'0FFF` (`4 KiB`).
  - LAPIC: `0xFEE0'0000 .. 0xFEE0'0FFF` (`4 KiB`; MSI aperture `0xFEE0'0000..0xFEEF'FFFF`).
  - High DRAM (when `ram > 2 GiB`): `0x1'0000'0000 .. 0x1'0000'0000 + (ram - 2 GiB)` (second `AddressSpace` `DramSegment`).
  - PCIe MMIO64: `align_up(max(4 GiB, high_ram_end), 1 GiB)`, `16 GiB`.
- **`X86Q35Board` (`src/machine/boards/x86_q35/x86_q35_board.{hpp,cpp}`):**
  - Composes multi-segment `AddressSpace`, `IoPortSpace`, `X86SystemCounter` (`1,000 MHz` invariant TSC, wall-clock for `bzImage`, deterministic ticks for bare-metal ELF64), `X86ApicController`, `X86UartPort` (`Uart16550`), `X86CmosRtc`, `X86AcpiPm`, `VirtioBoardHost` (PCIe-only, `virtio_mmio_slot_count = 0`, `irq_base = 16`), and `X86PciIo` (`0xCF8..0xCFF`).
  - Wired into `CreateBoard()` in `src/machine/board_factory.cpp`!

### 6. Review Focus (Critical Invariants to Verify Across Every Task)
1. **Per-CPU xAPIC Routing & Lock Ordering:** Zero `thread_local` globals; `X86Mmu` routes active `IA32_APIC_BASE` page to `sysregs.ApicTarget()`; single `X86ApicController::mu_`; all external callbacks (`irq_wake_cb_`, `on_sipi_cb_`, `on_poweroff`, `on_reset`, `IoEventLoop` alarm actions) invoked strictly outside internal mutexes; lock-free `HasPendingWfiIrq()`.
2. **IOAPIC Edge/Level & LAPIC Timer Exactness:** Rising-edge delivery for ISA IRQ 4/8, `Remote IRR` latch/clear/re-trigger on `EOI` for level-triggered PCI INTx GSIs `16..19`, One-Shot/Periodic/TSC-Deadline timers without drift or lost periodic ticks, Intel MSI address/data decoding.
3. **ACPI Byte-Level & AML Conformance:** Exact `PkgLength` 1–4B encoding, `EISAID` compression, zero-sum SDT & RSDP v1/v2 checksums, 276B FADT v6 fields, MADT `FLAGS = 0` (no 8259 PIC), DSDT `\_S5`, `_CRS` non-overlapping windows, `_PRT` matching `PciHostBridge` swizzle `((slot + pin) & 3) + 16`.
4. **`bzImage` Boot Protocol & Split-DRAM Safety:** Exact `boot_params` offsets (`acpi_rsdp_addr` `0x070`, `ext_ramdisk_*` `0x0C0`/`0x0C4`, `e820_entries` `0x1E8`, `setup_header` `0x1F1`, `e820_table` `0x2D0`), `KEEP_SEGMENTS`, `__BOOT_CS = 0x10`/`__BOOT_DS = 0x18`, overflow-safe non-overlap checks across kernel/`init_size`/initrd/ACPI/tables, warm-reboot clean reload.
5. **DAG, Dependency & Code Style Discipline:** Zero new deps in `vcpkg.json`, 0 violations in `check_include_dag.py`, `clang-format --dry-run --Werror` clean, semantic conventional commits directly on `main`.

---

## Task Breakdown

### Task 1: Per-CPU xAPIC MMIO Routing (`X86ApicTarget` + `X86Mmu`), `X86SysRegBank` CPUID/MSRs & Linux Boot Handoff

**Files:**
- Modify: `src/core/arch/x86_64/x86_apic_interface.hpp` (add `ReadMmio`, `PeekMmio`, `WriteMmio`, `PollTimer` with safe defaults)
- Modify: `src/core/arch/x86_64/x86_defs.hpp` (add `kX86MsrMtrrCap`, `kX86MsrSysenterCs/Esp/Eip`, `kX86MsrMtrrDefType`)
- Modify: `src/core/arch/x86_64/x86_sysregs.{hpp,cpp}` (optional `num_cpus` topology for `CPUID.01H`/`0BH`, `CPUID.01H:EDX[3]` `PSE`, Linux boot MSRs `0xFE`/`0x174..0x176`/`0x2FF`)
- Modify: `src/core/arch/x86_64/x86_mmu.cpp` (route active `IA32_APIC_BASE` page directly to `sysregs.ApicTarget()` on `Load`/`Store`/`LoadBytes`/`StoreBytes`/`Atomic*`/`Peek`)
- Modify: `src/machine/arch/x86_64/x86_cpu.{hpp,cpp}` (accept optional `num_cpus`, Linux `bzImage` `boot_params_addr != 0` `__BOOT_CS=0x10`/`__BOOT_DS=0x18`/`GDTR`/`RSP=0xFF00`/`RSI` setup in `ResetToBoot`)
- Modify: `tests/unit/test_x86_core.cpp`, `tests/unit/test_x86_mmu.cpp`, `tests/unit/test_x86_baremetal.cpp`

**Interfaces:**
- Produces per-CPU MMIO routing in `X86Mmu` + `X86ApicTarget` with zero global state, Linux-ready `CPUID`/`MSR` surface, and Linux 64-bit `startup_64` boot-segment handoff in `X86Cpu::ResetToBoot`.

- [ ] **Step 1: Extend `X86ApicTarget`, `x86_defs.hpp`, `X86SysRegBank`, `X86Mmu`, and `X86Cpu`**
- [ ] **Step 2: Add unit tests covering per-CPU LAPIC MMIO dispatch (including relocation & disable), `CPUID` `PSE`/topology, new MSRs, and Linux `boot_params_addr != 0` reset handoff**
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --target prism_core_tests prism_mmu_tests prism_machine_tests --parallel && ctest --preset default -R "X86" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `feat(core,machine): add per-CPU xAPIC MMIO routing, PSE/topology CPUID, and Linux boot handoff`

---

### Task 2: Cohesive Single-Lock `X86ApicController` (`LAPIC` + `IOAPIC` + `MSI` + `TSC-Deadline`)

**Files:**
- Create: `src/hw/intc/x86_apic.hpp`, `src/hw/intc/x86_apic.cpp`
- Modify: `src/hw/CMakeLists.txt` (add `intc/x86_apic.cpp`)
- Create: `tests/unit/test_x86_hw.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_hw.cpp` to `prism_hw_host_tests`)

**Interfaces:**
- Consumes: `PlatformIrqController`, `X86ApicTarget`, `AddressSpace`, `Device`.
- Produces:
  - `X86ApicController final : public PlatformIrqController` owning 24-pin IOAPIC (`0xFEC0'0000`) + `num_cpus` xAPIC banks (`0xFEE0'0000` fallback `Device` view + `CpuApicTarget(cpu_id)`).
  - Lock-free `HasPendingWake(cpu_id)` & `TimerDeadline(cpu_id)`, `PollTimers(cpu_id, now)` / `SyncCpuTimer(cpu_id)`, `SetSipiCallback(std::function<void(uint32_t, uint8_t)>)`, `WriteMsi(addr, data, requester_id)`.

- [ ] **Step 1: Implement `src/hw/intc/x86_apic.{hpp,cpp}` and register in `src/hw/CMakeLists.txt`**
- [ ] **Step 2: Create `tests/unit/test_x86_hw.cpp` (register in `tests/CMakeLists.txt`) testing IOAPIC edge/level + `Remote IRR` + `EOI` re-trigger, LAPIC priority (`TPR`/`PPR`/`IRR`/`ISR`/`EOI`/`SVR`), One-Shot/Periodic/TSC-Deadline timers, ICR IPI/NMI/SIPI callbacks, PCIe MSI delivery, and `Reset()`**
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --target prism_hw_host_tests --parallel && ctest --preset default -R "X86Apic" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `feat(hw): add cohesive x86_64 LAPIC, IOAPIC, TSC-Deadline, and MSI controller`

---

### Task 3: Q35 I/O Port Peripherals (`X86UartPort`, `X86CmosRtc`, `X86AcpiPm` + PIT Stub, `X86PciIo` + `0x0CF9` Reset)

**Files:**
- Create: `src/hw/x86/x86_uart_port.hpp`, `src/hw/x86/x86_uart_port.cpp`
- Create: `src/hw/x86/x86_cmos_rtc.hpp`, `src/hw/x86/x86_cmos_rtc.cpp`
- Create: `src/hw/x86/x86_acpi_pm.hpp`, `src/hw/x86/x86_acpi_pm.cpp`
- Create: `src/hw/x86/x86_pci_io.hpp`, `src/hw/x86/x86_pci_io.cpp`
- Modify: `src/hw/CMakeLists.txt` (add all 4 `x86/*.cpp` sources)
- Modify: `tests/unit/test_x86_hw.cpp`

**Interfaces:**
- Consumes: `IoPortDevice`, `IoPortSpace`, `PlatformIrqController`, `Uart16550`, `PciHostBridge`.
- Produces:
  - `X86UartPort` (`0x03F8..0x03FF`, GSI 4, wraps `Uart16550`, exposes `ConsoleDevice*`).
  - `X86CmosRtc` (`0x0070..0x0071`, GSI 8, MC146818 UTC/BCD/binary/century `0x32`, deadlock-free `IoEventLoop` alarm scheduling).
  - `X86AcpiPm` (`0x0600..0x060F` `PM1a_EVT`/`PM1a_CNT` S5 poweroff/`PM_TMR` `3.579545 MHz` + separate `IoPortDevice` views for PIT ch2 `0x0040..0x0043` & Port B `0x0061`).
  - `X86PciIo` (`0x0CF8..0x0CFF` single disjoint range: `0x0CF8` `CONFIG_ADDRESS`, `0x0CF9` 8-bit reset control → `on_reset()`, `0x0CFC..0x0CFF` forwarding to `PciHostBridge::EcamDevice()`).

- [ ] **Step 1: Implement `src/hw/x86/{x86_uart_port,x86_cmos_rtc,x86_acpi_pm,x86_pci_io}.{hpp,cpp}` and register in `src/hw/CMakeLists.txt`**
- [ ] **Step 2: Expand `tests/unit/test_x86_hw.cpp` testing all 4 devices through `IoPortSpace` (COM1 TX/RX + GSI 4, CMOS UTC/BCD/century/alarm + GSI 8, ACPI `PM_TMR` frequency/S5 poweroff/PIT ch2 `OUT2` gate, PCI `0xCF8`/`0xCFC` config read/write + `0x0CF9` reset + disjoint port registration)**
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --target prism_hw_host_tests --parallel && ctest --preset default -R "X86Apic|X86Hw" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `feat(hw): add x86_64 Q35 I/O port peripherals (COM1, CMOS RTC, ACPI PM/PIT, PCI IO)`

---

### Task 4: Arch-Neutral `AcpiBuilder` + Minimal AML Encoder & Q35 Static ACPI Tables

**Files:**
- Create: `src/machine/boot/acpi_builder.hpp`, `src/machine/boot/acpi_builder.cpp`
- Create: `src/machine/boards/x86_q35/x86_q35_map.hpp`
- Create: `src/machine/boards/x86_q35/x86_acpi.hpp`, `src/machine/boards/x86_q35/x86_acpi.cpp`
- Modify: `src/machine/CMakeLists.txt` (add `boot/acpi_builder.cpp`, `boards/x86_q35/x86_acpi.cpp`)
- Create: `tests/unit/test_x86_q35.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_q35.cpp` to `prism_machine_tests`)

**Interfaces:**
- Produces:
  - Arch-neutral `AcpiBuilder` / `AmlBuilder` in `src/machine/boot/` (zero arch/board includes, zero external dependencies).
  - `x86_q35_map.hpp` (canonical Q35 physical memory, I/O port, GSI, and `ComputePcieMmio64Base` map).
  - `BuildX86Q35AcpiTables(const X86Q35AcpiConfig&, AddressSpace& bus)` writing validated `RSDP` v2, `XSDT`, `FADT` v6, `MADT`, `MCFG`, and `DSDT` AML into `0x000E'0000..0x000F'FFFF` and returning `rsdp_addr`.

- [ ] **Step 1: Implement arch-neutral `src/machine/boot/acpi_builder.{hpp,cpp}`**
- [ ] **Step 2: Create `src/machine/boards/x86_q35/x86_q35_map.hpp` and `x86_acpi.{hpp,cpp}`, and register in `src/machine/CMakeLists.txt`**
- [ ] **Step 3: Create `tests/unit/test_x86_q35.cpp` (register in `tests/CMakeLists.txt`) validating `AcpiBuilder` (`PkgLength` 1/2/3/4B boundaries, `EisaId`, `RSDP` v1/v2 checksums, `XSDT`) and full Q35 ACPI tables (`FADT` v6 276B fields/checksum, `MADT` `FLAGS=0` + N CPUs + IOAPIC, `MCFG` ECAM range, `DSDT` AML `\_S5`/`PCI0`/`_CRS`/`_PRT`/`_OSC`/`COM1`/`RTC0`, plus optional `iasl -d` check if installed)**
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default --target prism_machine_tests --parallel && ctest --preset default -R "AcpiBuilder|X86Acpi" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5: Commit**
  - `feat(machine): add arch-neutral AcpiBuilder/AML encoder and Q35 static ACPI tables`

---

### Task 5: 64-bit Linux `bzImage` & Bare-Metal `EM_X86_64` Direct Boot Loader

**Files:**
- Create: `src/machine/boards/x86_q35/x86_boot_loader.hpp`, `src/machine/boards/x86_q35/x86_boot_loader.cpp`
- Modify: `src/machine/CMakeLists.txt` (add `boards/x86_q35/x86_boot_loader.cpp`)
- Modify: `tests/unit/test_x86_q35.cpp`

**Interfaces:**
- Consumes: `AddressSpace` (multi-segment `DramSegments()`), `LoadElf64`, `BuildX86Q35AcpiTables`, `x86_q35_map.hpp`.
- Produces:
  - `LoadX86BootImages(const X86BootLoadRequest&, AddressSpace& bus)` auto-detecting `EM_X86_64` ELF64 vs. 64-bit Linux `bzImage` (`"HdrS"`, protocol `>= 2.08`, `XLF_KERNEL_64`), writing 64-bit boot GDT (`0x0000'1000`), 4-level identity page tables (`0x0000'2000..0x0000'7FFF`, 2 MiB pages covering `[0, 4 GiB)` + 1 GiB pages for high DRAM > 4 GiB), Q35 ACPI tables (`0x000E'0000`), protected-mode kernel payload, optional initrd (overflow-safe non-overlap against `kernel_load_addr + init_size`), cmdline, and 4 KiB `boot_params` zero page (`0x0001'0000`) with exact `e820` map (including split high DRAM when `ram > 2 GiB`).

- [ ] **Step 1: Implement `src/machine/boards/x86_q35/x86_boot_loader.{hpp,cpp}` and register in `src/machine/CMakeLists.txt`**
- [ ] **Step 2: Expand `tests/unit/test_x86_q35.cpp` with `X86BootLoaderTest` verifying synthetic `bzImage` parsing, `boot_params` offsets, `e820` table (both <= 2 GiB and split > 2 GiB), 4-level identity page table walk via `WalkX86PageTable`, GDT descriptors `0x10`/`0x18`, initrd overlap rejection, invalid magic/protocol/non-64-bit rejection, and `EM_X86_64` ELF64 auto-detection**
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --target prism_machine_tests --parallel && ctest --preset default -R "X86BootLoader|AcpiBuilder|X86Acpi" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `feat(machine): add x86_64 64-bit Linux bzImage and bare-metal ELF64 boot loader`

---

### Task 6: `X86Q35Board`, `X86SystemCounter`, `board_factory.cpp` Wiring & Full-Machine Integration Tests

**Files:**
- Create: `src/machine/boards/x86_q35/x86_q35_board.hpp`, `src/machine/boards/x86_q35/x86_q35_board.cpp`
- Modify: `src/machine/board_factory.cpp` (wire `BoardKind::Q35` -> `X86Q35Board::Create(cfg)`)
- Modify: `src/machine/CMakeLists.txt` (add `boards/x86_q35/x86_q35_board.cpp`)
- Modify: `tests/unit/test_x86_q35.cpp`, `tests/unit/test_machine_components.cpp` (update any test that previously asserted `CreateBoard(Q35)` returns `UNIMPLEMENTED`!)

**Interfaces:**
- Produces:
  - `X86SystemCounter` (`1,000 MHz` invariant TSC, wall-clock for `bzImage`, deterministic ticks for bare-metal ELF64).
  - `X86Q35Board final : public PlatformBoard`: composes multi-segment `AddressSpace` (Low DRAM `0..min(ram, 2 GiB)` + optional High DRAM `0x1'0000'0000+`), `IoPortSpace`, `X86SystemCounter`, `X86ApicController`, `X86UartPort` (`Uart16550` as `PrimaryConsole()`), `X86CmosRtc` (wired in `AttachEventLoop`/`DetachEventLoop`), `X86AcpiPm`, `VirtioBoardHost` (PCIe-only, `irq_base = 16`, MSI-X wired to `X86ApicController`), and `X86PciIo` (`0xCF8..0xCFF`).
  - `SyncCpuIrqLines` polls LAPIC timers + syncs pending vector state; lock-free `HasPendingWfiIrq`; full `ResetDevices` + `ReloadBootImages` warm-reboot support.

- [ ] **Step 1: Implement `src/machine/boards/x86_q35/x86_q35_board.{hpp,cpp}`, wire `board_factory.cpp`, and update `src/machine/CMakeLists.txt`**
- [ ] **Step 2: Expand `tests/unit/test_x86_q35.cpp` with `X86Q35MachineTest` running full `Machine` instances under BOTH `ir-interp` and `jit`:**
  1. Synthetic 64-bit `bzImage` booting from `startup_64` with `RSI = boot_params`, reading ACPI `RSDP`/`FADT`/`MADT`/`MCFG`, printing banner on COM1 (`0x3F8`) + receiving RX IRQ on GSI 4, reading CMOS RTC (`0x70`/`0x71`) and `PM_TMR` (`0x608`), arming LAPIC TSC-Deadline timer and waking from `HLT`, probing PCI `00:00.0` via both `0xCF8`/`0xCFC` and ECAM `0xB000'0000`, and triggering ACPI S5 poweroff (`OUT 0x604, 0x3400`).
  2. `0x0CF9` warm reboot reloading guest DRAM and re-running from `startup_64` cleanly (both `--no-reboot` exit and full warm-reboot cycle).
  3. Split-DRAM (`ram_mb > 2048`, e.g. `2560 MiB` or synthetic split-threshold test) verifying both low and high DRAM segments and `e820` entries.
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --parallel && ctest --preset default -R "X86|AcpiBuilder|MachineComponents" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `feat(machine): add X86Q35Board platform, X86SystemCounter, and Machine integration tests`

---

### Task 7: Live Upstream Alpine Linux 6.12 LTS `x86_64` Boot Verification & Full Phase 3 Quality Gate

**Files:**
- Any targeted bug fixes + regression unit tests uncovered while booting unmodified upstream Alpine Linux 6.12 LTS `x86_64` (`vmlinuz-lts` + initramfs) on `./build/prism --arch x86_64 -M q35 --smp 1 --exec jit` (and `--exec ir-interp`).

**Verification Gate:**
- [ ] **Step 1: Obtain/boot unmodified upstream Alpine Linux 6.12 LTS `x86_64` `vmlinuz-lts` + initramfs on `--arch x86_64 -M q35 --smp 1`**
  - Verify full boot from `startup_64` → kernel decompression → ACPI RSDP/XSDT/FADT/MADT/MCFG/DSDT parsing with zero ACPICA fatal errors → LAPIC + TSC-Deadline + IOAPIC + `serial8250` `ttyS0` → interactive shell prompt!
  - Verify interactive shell command execution (`uname -a`, `cat /proc/cpuinfo`, `cat /proc/interrupts`, `dmesg`), clean ACPI S5 `poweroff`, and `0x0CF9` `reboot`!
- [ ] **Step 2: Fix any real-kernel instruction, MSR, CPUID, ACPI, or peripheral quirk discovered during live boot (each with a dedicated semantic `fix(...)` commit and unit test)**
- [ ] **Step 3: Run full Phase 3 verification gate**
  - `cmake --build --preset default --parallel`
  - `ctest --preset default --output-on-failure -j 8` (100% pass, 6 Linux KVM skipped)
  - `python3 scripts/check_include_dag.py --verbose` (0 violations)
  - `python3 -m unittest discover -s tests/scripts` (45/45 pass)
  - `clang-format --dry-run --Werror` on all new/modified `.hpp`/`.cpp` files (0 diffs)
