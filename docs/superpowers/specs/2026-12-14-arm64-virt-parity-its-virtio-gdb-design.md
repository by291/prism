# `prism` ARM64 `virt` Full Parity: GICv3 ITS, PCIe MSI-X, VirtIO, GDB & System Tests (Project 4 of ARM64 Roadmap)

**Date:** 2026-12-14  
**Status:** Implemented (Verified: 454/454 CTest, 44/44 Python script tests, 7/7 AArch64 Linux 6.12 + `aarch64-elf-gdb` system tests, 15/15 RISC-V Linux 6.12 regression tests, 0 include-DAG violations, `clang-format` clean)

---

## 1. Intent, Roadmap Context, Goals, Non-Goals & Constraints

### Roadmap Context
- **Project 1** ([2026-12-13-multi-arch-foundation-design.md](2026-12-13-multi-arch-foundation-design.md)) decoupled `prism` into 6 cohesive static libraries across 4 layers with arch-neutral `PlatformBoard`, `ArchCpu`, `CpuContext`, `ExecutionEngine`, `SmpCoordinator`, and `Machine`.
- **Project 2** ([2026-12-14-aarch64-cpu-mmu-frontend-design.md](2026-12-14-aarch64-cpu-mmu-frontend-design.md)) implemented the AArch64 CPU core (`src/core/arch/aarch64/`), VMSAv8-64 Stage-1 MMU + 4-bank `SoftTlb`, ARMv8 soft-FP + 128-bit ASIMD/NEON, declarative A64 decoder/translator (`src/jit/frontend/aarch64/`), and `Aarch64Cpu`.
- **Project 3** ([2026-12-14-arm64-virt-hardware-linux-boot-design.md](2026-12-14-arm64-virt-hardware-linux-boot-design.md)) implemented `Gicv3` (`GICD` + `GICR` + `ICC_*_EL1`), `Pl011` UART, `Pl031` RTC, `62.5 MHz` Generic Timer, built-in `PSCI 1.1`, `BuildArmVirtFdt`, `LoadArm64BootImages`, and `ArmVirtBoard`, verified by booting upstream Alpine Linux `6.12.120-0-virt` `aarch64` `--smp 2` on both JIT and IR interpreter.
- **Project 4 (this design)** completes the 4-project ARM64 roadmap by bringing `--arch aarch64 --machine virt` to **full feature parity with `--arch riscv64 --machine virt`**: `GICv3 ITS` + PCIe ECAM/MSI-X, all 8 VirtIO 1.2 device classes across both `PCI` and `MMIO` transports, full AArch64 GDB remote debugging (`aarch64-elf-gdb`), and `--arch aarch64` support across `scripts/linux.py` and `tests/system/`.

### Architectural Baseline (Agreed with User — Approach A)
- **Complete `GICv3 ITS` (`arm,gic-v3-its`) + LPI `>= 8192` Delivery:** Models the QEMU `aarch64 -M virt,gic-version=3` ITS at `0x0808'0000` (128 KiB) with its DRAM command queue, Device/Collection/ITT translation tables, Redistributor LPI configuration/pending tables (`GICR_PROPBASER`/`GICR_PENDBASER`/`GICR_CTLR.EnableLPIs`), and PCIe Requester-ID (`BDF`) MSI-X plumbing through `PciHostBridge`, alongside legacy PCI INTx (SPI `3..6`) and VirtIO-MMIO (SPI `16..23`) support.
- **Shared `VirtioBoardHost` Component:** Extracts the ~200 lines of arch-neutral `AsyncIoPool` + `PciHostBridge` + 8-slot `VirtioMmioDevice` + 8 VirtIO backend assembly, `BindHostBackends`, async drainage, and reset lifecycle from `VirtBoard` into `src/machine/boards/virtio_board_host.{hpp,cpp}` (living directly under `src/machine/boards/` so it satisfies `scripts/check_include_dag.py`'s strict cross-board isolation rule with zero script exceptions), reused identically by both RISC-V `VirtBoard` and ARM64 `ArmVirtBoard` with zero code duplication.
- **Full AArch64 GDB Parity:** Expands `Aarch64Cpu` Target XML with key EL1/EL0 debugging system registers and verifies software/hardware breakpoints, watchpoints, `stepi`, multi-CPU threads, and `Ctrl-C` using real `aarch64-elf-gdb`.
- **Full `scripts/linux.py` & `tests/system/` Parity:** Extends `scripts/linux.py` (`fetch`, `run`, `bench`) with `--arch {riscv64,aarch64}` (defaulting to `riscv64` for 100% backwards compatibility) and adds comprehensive real Linux 6.12 `aarch64` & `aarch64-elf-gdb` system tests under `tests/system/`.

### Goals
1. **QEMU `aarch64 -M virt` Memory Map & DTB Parity (`arm_virt_map.hpp`, `arm_virt_fdt.cpp`):** Exact alignment with upstream QEMU `virt` (`gic-version=3`) for `GITS`, `PCIe ECAM`/`MMIO32`/`MMIO64`/`msi-map`/`interrupt-map`, and `VirtIO-MMIO` slots, verified against real Linux 6.12 `irq-gic-v3-its.c` and `pci-host-ecam-generic.c`.
2. **Real `ITS-MSI` PCIe Interrupts:** Unmodified upstream Linux 6.12 `aarch64` probes `arm,gic-v3-its`, allocates LPIs (`>= 8192`) for all VirtIO-PCI devices, and delivers MSI-X interrupts cleanly across SMP CPUs (`/proc/interrupts` shows live `ITS-MSI` counts for VirtIO devices).
3. **Zero-Duplication Multi-Arch VirtIO Assembly (`VirtioBoardHost`):** Both `VirtBoard` (RISC-V) and `ArmVirtBoard` (ARM64) support `--drive`, `--net`/`--hostfwd`, `--share` (including PCI DAX cache window), `--console auto|uart|virtio`, `--vnc`/`--display`, `--audio`, `rng`, and `--virtio-transport pci|mmio` through one shared implementation.
4. **Full AArch64 GDB Stub Verification:** Real `aarch64-elf-gdb` attaches cleanly to `prism --arch aarch64 --smp 2 --gdb`, reads/writes core/FPU/sysregs, hits breakpoints and watchpoints, steps instructions, switches CPU threads, interrupts `WFI` via `Ctrl-C`, and detaches cleanly.
5. **End-to-End `scripts/linux.py` & `tests/system/` Coverage:** Automated real Linux 6.12 `aarch64` tests covering PCIe MSI-X (`ITS`), `MMIO` transport, ext4 `blk`, `rng`, `hvc0` console (`SIGWINCH` + `Ctrl+C`), `net` (`libslirp` DHCP + `hostfwd`), `fs` (+ PCI DAX), `gpu`/`input` (VNC), `snd` (WAV capture), warm reboot / `--no-reboot`, and `aarch64-elf-gdb`.
6. **Architectural Hygiene:** Preserve exact **6 CMake static libraries**, **0 include-DAG violations** in `scripts/check_include_dag.py --verbose`, **0 `-Werror` warnings**, `clang-format` clean, and 100% passing RISC-V + AArch64 CTest, Python unit, and system test suites.

### Non-Goals & Anti-Goals
- **Non-Goals:** GICv4 virtual LPIs (`VLPIS`), SMMU / IOMMU translation, multi-root PCIe domains / PCI-to-PCI bridges (Bus > 0), UEFI/EDK2 `pflash` firmware, or ARMv8.2+ architectural extensions beyond Project 2's baseline.
- **Anti-Goals:**
  - Never introduce a new lock-order cycle between `Gicv3::mu_`, `Gicv3Its`, `PciHostBridge`, and `VirtioTransport::mu_`.
  - Never perform guest DRAM reads or `irq_wake_cb_` notifications in a way that can re-enter `Gicv3::mu_` or deadlock `SmpCoordinator`.
  - Never break existing RISC-V `VirtBoard`, `scripts/linux.py` defaults, or any existing CTest/Python/system tests.
  - Never leak `core/arch/riscv/*` or `core/arch/aarch64/*` into `src/machine/boards/virtio_board_host.{hpp,cpp}` or `src/hw/pci/*`.

---

## 2. Physical Memory Map & DTB Topology (`arm_virt_map.hpp` & `arm_virt_fdt.cpp`)

### 2.1 QEMU `aarch64 -M virt` Physical Address Map (40-bit PA Safe)

All apertures fit cleanly inside `prism`'s advertised 40-bit `PARange` (`1 TiB`) without overlapping DRAM (`0x4000'0000+`):

| Region | Physical Base | Size | GICv3 INTID / Routing | Notes |
| --- | --- | --- | --- | --- |
| `GICD` | `0x0800'0000` | `64 KiB` | — | Distributor (`LPIS=1`, `IDbits=15`) |
| `GITS` | `0x0808'0000` | `128 KiB` | LPIs `>= 8192` | `control` (`+0x00000`) + `translation` (`+0x10000`, `GITS_TRANSLATER` at `+0x10040`) |
| `GICR` | `0x080A'0000` | `N * 128 KiB` | SGI `0..15`, PPI `16..31`, LPI `>= 8192` | `N <= 8`, ends `<= 0x081A'0000` |
| `PL011` UART | `0x0900'0000` | `4 KiB` | SPI `1` (INTID `33`) | `ttyAMA0` |
| `PL031` RTC | `0x0901'0000` | `4 KiB` | SPI `2` (INTID `34`) | `rtc0` |
| `VirtIO-MMIO` Slots `0..7` | `0x0A00'0000` + `slot * 0x1000` | `8 * 4 KiB` | SPI `16..23` (INTID `48..55`) | Used under `--virtio-transport mmio` |
| `PCIe MMIO32` | `0x1000'0000` | `0x2EFF'0000` (~751 MiB) | — | Matches QEMU `VIRT_PCIE_MMIO` |
| `PCIe ECAM` | `0x3F00'0000` | `0x0100'0000` (`16 MiB`) | `bus-range = <0x00 0x0f>` | Matches QEMU low ECAM (`VIRT_PCIE_ECAM`); sits directly below DRAM |
| `DRAM` | `0x4000'0000` | `ram_mb` MiB | — | Main RAM |
| `PCIe MMIO64` | `0x4'0000'0000` (default) | `16 GiB` (`0x4'0000'0000`) | — | Slides up 1 GiB-aligned above `dram_base + dram_size` (same `ComputePcieMmio64Base` formula as RV64 `virt`); hosts 64-bit VirtIO & DAX BARs |
| `PCIe INTx` | — | — | SPI `3..6` (INTID `35..38`) | Legacy swizzle `(slot + pin - 1) & 3` matching QEMU `VIRT_PCIE` |

> **Why low ECAM `0x3F00'0000` (16 MiB) + MMIO64 `0x4'0000'0000` (16 GiB)?**  
> `A64SysRegBank` advertises `ID_AA64MMFR0_EL1.PARange = 2` (40-bit PA, `1 TiB` max), whereas QEMU's optional high MMIO64 (`0x80'0000'0000`, size `512 GiB`) reaches the exact 40-bit boundary. Placing ECAM at `0x3F00'0000` (`16 MiB`, buses `0..15`, matching QEMU's low-ECAM map) and MMIO64 at `0x4'0000'0000` (`16 GiB`, sliding above DRAM) matches `PciHostBridge`'s single-bus model while keeping every BAR and ECAM address comfortably inside 40-bit PA.

### 2.2 Devicetree (`arm_virt_fdt.cpp`) Updates (Verified Against `qemu-system-aarch64 -M virt,gic-version=3`)

1. **`/intc@8000000` & Child `/intc@8000000/its@8080000`:**
   - `/intc@8000000` adds `#address-cells = <2>`, `#size-cells = <2>`, `ranges;` (empty), `#redistributor-regions = <1>`.
   - Child node `its@8080000`:
     - `compatible = "arm,gic-v3-its"`
     - `msi-controller;`
     - `#msi-cells = <1>`
     - `reg = <0x0 0x08080000 0x0 0x00020000>`
     - `phandle = <kPhandleIts>`
2. **Active `VirtIO-MMIO` Nodes (`--virtio-transport mmio`):**
   - For each populated slot in `cfg.virtio_mmio_slots`:
     - Node `virtio_mmio@<hex_base>`: `compatible = "virtio,mmio"`, `dma-coherent;`, `reg = <0x0 base 0x0 0x1000>`, `interrupts = <0 spi 4>` (`spi = slot.irq - 32`, level-high).
3. **PCIe Root Complex (`/pcie@3f000000`):**
   - `compatible = "pci-host-ecam-generic"`, `device_type = "pci"`, `#address-cells = <3>`, `#size-cells = <2>`, `#interrupt-cells = <1>`, `linux,pci-domain = <0>`, `bus-range = <0x00 0x0f>`, `dma-coherent;`.
   - `reg = <0x0 0x3f000000 0x0 0x01000000>` (node unit-address matches ECAM `reg` base, mirroring RV64 `virt_fdt.cpp`).
   - `msi-map = <0x00 kPhandleIts 0x00 0x10000>` (1:1 PCI BDF → ITS DeviceID).
   - `ranges`: 32-bit non-prefetchable MMIO (`0x0200'0000`, `0x1000'0000`, size `0x2EFF'0000`) + 64-bit prefetchable/general MMIO (`0x0300'0000`, `mmio64_base`, size `0x4'0000'0000`).
   - `interrupt-map-mask = <0x1800 0 0 0x07>`.
   - `interrupt-map`: 16 entries (4 `slot_mod` × 4 `pin`). **Critical Devicetree rule (verified from QEMU's DTB):** because `/intc@8000000` has `#address-cells = <2>` and `#interrupt-cells = <3>`, every `interrupt-map` row has **10 u32 cells**:
     `<phys_hi  0  0  pin  kPhandleIntc  0  0  0  (3 + ((slot_mod + pin - 1) & 3))  4>`.

---

## 3. Component Design

### 3.1 `Gicv3` LPI Support & `Gicv3Its` (`src/hw/intc/gicv3.{hpp,cpp}`, `src/hw/intc/gicv3_its.{hpp,cpp}`)

#### 3.1.1 Concurrency & Single-Lock Invariant
To guarantee zero multi-lock deadlocks between `Gicv3`, `Gicv3Its`, `PciHostBridge`, and `VirtioTransport`:
- `Gicv3Its` is owned inside `Gicv3` (or holds a reference to `Gicv3` + `AddressSpace*` set in `RegisterMmio(AddressSpace& bus)`) and **uses `Gicv3`'s single `mu_`** for all ITS register, table, and LPI state mutations.
- **Guest DRAM access is lock-free:** `Gicv3Its` reads ITS command-queue entries and `GICR_PROPBASER` LPI config bytes via `AddressSpace::DramHostPtr(paddr, len)` (immutable DRAM vector pointer) — zero `AddressSpace` locks exist, so reading DRAM cannot deadlock.
- **Out-of-lock wakeups:** `NotifyWake(wake)` is ALWAYS invoked strictly after releasing `mu_`.

#### 3.1.2 `Gicv3` LPI Extensions (`src/hw/intc/gicv3.{hpp,cpp}`)
- **Constants:** `kFirstLpi = 8192U`, `kMaxIntidExclusive = 65536U` (supports the full 16-bit LPI range `8192..65535` advertised by `GICD_TYPER.IDbits = 15` and `GITS_TYPER.ID_bits = 15`, bounded at runtime by `1U << propbaser_id_bits`).
- **`GICD_TYPER` (`0x0004`):** Add `LPIS` (bit 17 = `1`), keeping `ITLinesNumber = 7`, `IDbits = 15`.
- **`GICR` RD_base registers (per CPU `c`, supporting both 64-bit and split 32-bit accesses):**
  - `0x0000` `GICR_CTLR`: bit 0 = `EnableLPIs` (R/W, `RWP` bit 3 = 0).
  - `0x0008` `GICR_TYPER` (64-bit): bit 0 = `PLPIS = 1`, bit 4 = `Last` (for `c == num_cpus - 1`), bits `[23:8]` = `Processor_Number = c`, bits `[39:32]` = `Aff0 = c`.
  - `0x0070` `GICR_PROPBASER` (64-bit, R/W): stores guest physical base of the shared LPI Configuration Table (`addr = val & 0x000F'FFFF'FFFF'F000ULL`, `id_bits = (val & 0x1F) + 1`), preserving written Shareability/InnerCacheability/OuterCacheability bits on readback.
  - `0x0078` `GICR_PENDBASER` (64-bit, R/W): stores guest physical base of per-CPU LPI Pending Table (`addr = val & 0x000F'FFFF'FFFF'0000ULL`), preserving Shareability/Cacheability bits while clearing bit 62 (`PTZ`) on readback.
  - `0x0040` `GICR_SETLPIR`, `0x0048` `GICR_CLRLPIR`, `0x00A0` `GICR_INVLPIR`, `0x00B0` `GICR_INVALLR`: handle direct LPI set/clear/invalidate cleanly.
- **Per-CPU LPI state inside `CpuGicState`:**
  - `bool lpis_enabled = false;`
  - `uint64_t propbaser = 0ULL;`, `uint64_t pendbaser = 0ULL;`
  - `std::unordered_map<uint32_t, LpiEntry> lpis;` where `struct LpiEntry { bool pending = false; bool enabled = false; uint8_t prio = 0xA0U; };` (lightweight sparse map keyed by `intid >= 8192`, typically 4–64 entries total — `O(1)` lookup and negligible scan cost!).
  - Helper `RefreshLpiConfigLocked(uint32_t cpu_id, uint32_t intid)` reads 1 byte from guest DRAM at `(propbaser & kPropAddrMask) + (intid - kFirstLpi)`: `enabled = (byte & 1) != 0`, `prio = byte & 0xFC`.
- **LPI Interrupt Lifecycle (ARM GICv3 Spec §5.1):**
  - `FindHighestPendingLocked(cpu_id, prio_out)`: after checking SGI/PPI and SPI, if `cs.lpis_enabled`, scans `cs.lpis` for entries with `pending && enabled && prio < best_prio`.
  - `ICC_IAR1_EL1` claim: check `intid >= kFirstLpi` **before** `SetBit(spi_active_, intid)` (avoiding any SPI bitset OOB access); for LPIs, **clear `entry.pending = false` immediately and do NOT mark Active** (architecturally LPIs are edge-triggered and have no Active state; priority is still pushed onto `active_prio_stack_` and dropped by `ICC_EOIR1_EL1`).
  - `ICC_EOIR1_EL1` / `ICC_DIR_EL1`: for `intid >= kFirstLpi`, `EOIR1` pops `active_prio_stack_` as usual and `DIR` is a clean no-op.
  - `Gicv3::Reset()`: resets `Gicv3Its` and every CPU's `lpis_enabled`, `propbaser`, `pendbaser`, and `lpis` map so warm reboots always present clean reset state (`EnableLPIs == 0`).
- **`WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id)`:**
  - Checks `its_ != nullptr && addr == gits_base_ + Gicv3Its::kTranslaterOffset` (`0x0809'0040`).
  - Delegates `(requester_id, data)` into `its_->TranslateMsiLocked(...)`, refreshes LPI config if uncached, sets `pending = true`, recomputes target CPU IRQ state, and invokes `NotifyWake(wake)` strictly outside `mu_`.

#### 3.1.3 `Gicv3Its` (`src/hw/intc/gicv3_its.{hpp,cpp}`)
- **MMIO aperture:** `0x0808'0000`, `128 KiB` (`control` frame `0x00000..0x0FFFF`, `translation` frame `0x10000..0x1FFFF`), registered automatically by `Gicv3::RegisterMmio(AddressSpace& bus)` when `gits_base != 0`.
- **Registers (supporting both 64-bit and split 32-bit accesses on all 64-bit registers):**
  - `0x0000` `GITS_CTLR`: bit 0 = `Enabled` (R/W), bit 31 = `Quiescent` (RO = `(!enabled || creadr == cwriter)` so Linux's `its_force_quiescent()` never hangs when disabling with queued commands). Transitioning `Enabled` `0 -> 1` drains any pending queued commands immediately if `CBASER.Valid == 1`.
  - `0x0004` `GITS_IIDR`: `kGicv3Iidr`.
  - `0x0008` `GITS_TYPER` (64-bit RO):
    - bit 0 `Physical = 1`
    - bits `[7:4]` `ITT_entry_size = 7` (`8` bytes per ITT entry)
    - bits `[12:8]` `ID_bits = 15` (16-bit EventIDs / LPIs)
    - bits `[17:13]` `Devbits = 15` (16-bit PCI BDF DeviceIDs)
    - bit 19 `PTA = 0` (**Target Address is `Processor_Number = cpu_id`**, matching `GICR_TYPER.Processor_Number` — Linux `irq-gic-v3-its.c` supports `PTA=0` natively and passes `cpu_id` directly in `MAPC`!)
    - bits `[31:24]` `HCC = 0` (all collections mapped via DRAM `BASER1`).
  - `0x0080` `GITS_CBASER` (64-bit R/W): command queue base (`bits[51:12]`), size in 4 KiB pages (`(bits[7:0] + 1) * 4096`), valid (`bit 63`), preserving Shareability/Cacheability bits on readback. Writing `CBASER` resets `creadr_ = 0`.
  - `0x0088` `GITS_CWRITER` (64-bit R/W): queue write offset (`bits[19:5] << 5`); writing drains all pending 32-byte commands synchronously when `Enabled && CBASER.Valid` (bounded at `kMaxCmdsPerDrain = 4096` to prevent infinite loops on corrupted guest queues).
  - `0x0090` `GITS_CREADR` (64-bit RO): current read offset (bit 0 `Stalled` = 0; equals `cwriter_` after synchronous drain).
  - `0x0100..0x0138` `GITS_BASER0..7` (64-bit R/W):
    - `BASER0`: Type = `1` (Devices, bits `[58:56] = 1`), Entry Size = `7` (`8` bytes, bits `[52:48] = 7`), preserving writable Page Size, Shareability, Inner/Outer Cacheability, Indirect (bit 62), and Valid (bit 63) fields on readback.
    - `BASER1`: Type = `4` (Collections, bits `[58:56] = 4`), Entry Size = `7` (`8` bytes), preserving writable fields on readback.
    - `BASER2..7`: Type = `0` (Unimplemented, RAZ/WI).
  - `0xFFE8` `GITS_PIDR2`: `0x3B` (`ArchRev = 3`).
  - `0x10040` `GITS_TRANSLATER` (WO): MMIO fallback write (with `device_id = 0`) for direct software testing; PCIe MSI-X writes arrive via `WriteMsi(addr, data, requester_id)`.
- **ITS Command Decoder (`32` bytes = 4 × `uint64_t` `dw0..dw3`):**
  - `cmd = dw0 & 0xFF`:
    - `0x08` `MAPD`: `dev_id = dw0 >> 32`, `valid = (dw2 >> 63) & 1`. Registers or removes `dev_id` (clearing its ITT entries on unmap).
    - `0x09` `MAPC`: `icid = dw2 & 0xFFFF`, `target_cpu = (dw2 >> 16) & 0xFFFF` (since `PTA = 0`, `RDbase` is `Processor_Number`), `valid = (dw2 >> 63) & 1`. Maps or unmaps `icid -> target_cpu`.
    - `0x0A` `MAPTI`: `dev_id = dw0 >> 32`, `event_id = dw1 & 0xFFFF'FFFF`, `pintid = dw1 >> 32`, `icid = dw2 & 0xFFFF`. Inserts `(dev_id, event_id) -> {pintid, icid}` and ensures `pintid` config is cached on target CPU.
    - `0x0B` `MAPI`: `dev_id = dw0 >> 32`, `event_id = dw1 & 0xFFFF'FFFF`, `icid = dw2 & 0xFFFF`. Same as `MAPTI` with `pintid = event_id`.
    - `0x0C` `INV`: `dev_id = dw0 >> 32`, `event_id = dw1 & 0xFFFF'FFFF`. Refreshes cached `PROPBASER` `{enabled, prio}` for mapped `(pintid, target_cpu)`.
    - `0x0D` `INVALL`: `icid = dw2 & 0xFFFF`. Refreshes cached `PROPBASER` `{enabled, prio}` for all LPIs targeting `collections_[icid]`.
    - `0x0F` `DISCARD`: removes `(dev_id, event_id)` from ITT and clears pending on target CPU.
    - `0x04` `CLEAR`: clears pending for mapped `(dev_id, event_id)`.
    - `0x03` `INT`: triggers mapped `(dev_id, event_id)` LPI on target CPU.
    - `0x01` `MOVI`: moves `(dev_id, event_id)` to new `icid` (migrating pending state if set).
    - `0x0E` `MOVALL`: migrates all LPIs from `rd1 = (dw2 >> 16) & 0xFFFF` to `rd2 = (dw3 >> 16) & 0xFFFF`.
    - `0x05` `SYNC`: architectural synchronization barrier (no-op since commands drain synchronously).

---

### 3.2 `PlatformIrqController`, `PciHostBridge` & Shared `VirtioBoardHost`

#### 3.2.1 `PlatformIrqController::WriteMsi` & `PciHostBridge` Requester ID
- `src/hw/intc/irq_controller.hpp`:
  ```cpp
  virtual void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) {
    (void)addr;
    (void)data;
    (void)requester_id;
  }
  ```
  - Existing `AiaController::WriteMsi(uint64_t addr, uint32_t data, uint32_t /*requester_id*/)` ignores `requester_id` cleanly.
  - `Gicv3::WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id)` forwards `requester_id` to `Gicv3Its`.
- `src/hw/pci/pci_host.{hpp,cpp}`:
  - Keep existing `PciHostBridge(..., std::function<void(uint64_t, uint32_t)> msi_write_sink, ...)` constructor for backwards compatibility with unit tests, and add `SetMsiWriteWithIdSink(std::function<void(uint64_t addr, uint32_t data, uint32_t requester_id)> sink)` (declared **before** `slots_` so reverse destruction tears down endpoints while the sink remains valid).
  - Inside `AttachDevice()`, bind `dev->BindHostCallbacks(..., [this, slot](uint64_t addr, uint32_t data) { ... })` dispatching dynamically to `msi_write_with_id_sink_` with `requester_id = static_cast<uint32_t>(slot) << 3U` (`Bus 0, Dev = slot, Func = 0`) when installed, else `msi_write_sink_`. `PciDevice` itself requires zero changes!

#### 3.2.2 Shared `VirtioBoardHost` (`src/machine/boards/virtio_board_host.{hpp,cpp}`)
- Lives directly under `src/machine/boards/` in `prism_machine` (`src/machine/CMakeLists.txt`), strictly arch-neutral (includes only `core/`, `host/`, `hw/`, `machine/platform_board.hpp`, `machine/host_console.hpp` — zero `core/arch/*`, and avoids cross-board DAG violations in `scripts/check_include_dag.py`).
- Defines arch-neutral `VirtioMmioSlotDesc` and `PcieHostFdtDesc` (re-exported via `using` in `src/machine/boards/virt/virt_map.hpp` so all existing `VirtBoard` / `BuildVirtFdt` callers remain 100% source-compatible).
- Configured by `struct VirtioBoardTopology`:
  - `uint64_t pcie_ecam_base, pcie_ecam_size, pcie_mmio32_base, pcie_mmio32_size, pcie_mmio64_base, pcie_mmio64_size;`
  - `uint32_t pcie_irq_base;` (`32` on RV64 PLIC/AIA; `35` on ARM64 GICv3 SPI 3..6)
  - `uint64_t virtio_mmio_base, virtio_mmio_stride;` (`0x1000'1000` / `0x1000` on RV64; `0x0A00'0000` / `0x1000` on ARM64)
  - `uint32_t virtio_mmio_irq_base;` (`1` on RV64; `48` on ARM64 SPI 16..23)
  - `uint32_t virtio_mmio_slot_count = 8U;`
  - `VirtioTransportMode transport_mode;`
- Owns `AsyncIoPool`, `PciHostBridge`, `std::array<std::unique_ptr<VirtioMmioDevice>, 8>`, `virtio_transports_`, and typed non-owning backend pointers (`blk`, `rng`, `console`, `net`, `gpu`, `kbd`, `tablet`, `snd`).
- Provides `CreateAndMount(AddressSpace& bus, PlatformIrqController& irq_ctrl, const VirtioBoardTopology& topo, const PlatformBoardConfig& cfg, std::function<void(uint8_t)> tx_sink)`:
  - Registers PCIe ECAM, MMIO32, and MMIO64 windows on `bus` (wiring `cfg.on_dma_code_page_write` and `irq_ctrl.WriteMsi(addr, data, requester_id)`).
  - Mounts all configured VirtIO devices (`blk`, `rng`, `console`, `net`, `gpu`+`kbd`+`tablet`, `snd`, `fs` with PCI DAX validation).
  - Exposes `BindHostBackends`, `Reset`, `HasInFlightAsyncIo`, `DrainAsyncIo`, `ShutdownAsyncIo`, `AttachVirtioBackend`, `AttachVirtioMmioSlot`, `ActiveVirtioSlots`, and `PcieHostDesc`.
- Both `VirtBoard` (RISC-V) and `ArmVirtBoard` (ARM64) own `std::unique_ptr<VirtioBoardHost>` (declared **after** `irq_ctrl_` / `gic_` with out-of-line destructors so reverse member destruction drains all VirtIO backends and joins `AsyncIoPool` before `irq_ctrl_` and `bus_` tear down). `ArmVirtBoard` overrides all VirtIO/async `PlatformBoard` hooks (`BindHostBackends`, `VirtioConsoleDev`, `VirtioConsole`, `HasInFlightAsyncIo`, `DrainAsyncIo`, `ShutdownAsyncIo`) and resets `virtio_host_` **before** `gic_.Reset()` in `ResetDevices()`.

#### 3.2.3 `board_factory.cpp` Unlocking for `aarch64 virt`
- In `ValidateBoardConfig`: remove the Project-3 rejections for `--drive`, `--net`, `--vnc`, `--audio`, `--share`, `--console virtio`, and `--virtio-transport` on `(GuestArch::AARCH64, BoardKind::VIRT)`.
- Keep explicit rejections ONLY for truly RV64-only flags: `--bios` (ARM64 `virt` uses built-in PSCI 1.1) and `--aia` (ARM64 `virt` uses GICv3 + ITS).

---

### 3.3 Full AArch64 GDB Parity (`src/machine/arch/aarch64/aarch64_cpu.{hpp,cpp}`, `a64_mmu.cpp`, `gdb_session_controller.cpp`)

- **Expanded Target XML (`BuildGdbTargetXmlMap`):**
  - Keep `org.gnu.gdb.aarch64.core` (`x0..x30`, `sp`, `pc`, `cpsr`: regnums `0..33`) and `org.gnu.gdb.aarch64.fpu` (`v0..v31` with standard `aarch64v` union/vector type so `aarch64-elf-gdb` exposes `$d0`/`$s0`/`$v0.d` cleanly, `fpsr`, `fpcr`: regnums `34..67`).
  - Add `<xi:include href="aarch64-sysregs.xml"/>` (feature `org.prism.aarch64.sysregs`, regnums `68..86`) exposing key EL1/EL0 debugging system registers (`sctlr_el1`, `ttbr0_el1`, `ttbr1_el1`, `tcr_el1`, `mair_el1`, `vbar_el1`, `elr_el1`, `spsr_el1`, `esr_el1`, `far_el1`, `sp_el0`, `sp_el1`, `tpidr_el0`, `tpidr_el1`, `mpidr_el1`, `currentel`, `cntvct_el0`, `cntv_ctl_el0`, `cntv_cval_el0`) — read/written via privilege-free debug accessors on `A64SysRegBank` (never via EL-checked `sysregs_.Read()`, which would fail when stopped in EL0!).
  - **Active vs. shadow `sp_el0`/`sp_el1`:** Route the currently active SP through `ctx.cpu.gpr[31]` and the inactive SP through `sysregs_.SpEl{0,1}Shadow()` according to `a64::UsesSpElx(ctx.cpu.pstate)`.
- **Builder-Check Bug Fixes & Hardening:**
  1. **MMU-OFF watchpoint fix (`src/core/arch/aarch64/a64_mmu.cpp`):** Add `&& (watchpoints_ == nullptr || watchpoints_->empty())` to `TranslateDataBytePage`'s MMU-OFF `SoftTlb::InstallTags` guard (matching the MMU-ON path) so bare-metal / early-boot GDB watchpoints never get bypassed by cached `SoftTlb` tags.
  2. **Powered-off CPU `stepi` guard (`src/machine/gdb_session_controller.cpp`):** Guard `GdbAction::STEP` when `target.arch->IsPoweredOff()` is true (returning a clean no-op `TRAP` instead of executing instructions on a powered-off secondary CPU before `PSCI CPU_ON`).
  3. Verify software (`Z0`/`z0`) & hardware (`Z1`/`z1`) breakpoints, write/read/access watchpoints (`Z2`/`Z3`/`Z4`), `stepi`, multi-CPU `info threads` / `thread 2`, `Ctrl-C` interrupting `WFI`, and `detach` / `kill` with real `/opt/homebrew/bin/aarch64-elf-gdb`.

---

### 3.4 `scripts/linux.py` & `tests/system/` `--arch aarch64` Parity

#### 3.4.1 `scripts/linux_tools/{env,fetch,run,bench}.py`
- Add `--arch {riscv64,aarch64}` (default `riscv64`) across `fetch`, `run`, and `bench`.
- **`env.py`:**
  - Add `DEFAULT_ARM64_CMDLINE = "console=ttyAMA0 earlycon=pl011,0x09000000"`.
  - Add `default_linux_dir(arch="riscv64")` resolving `tmp/linux` for `riscv64` and `tmp/linux-arm64` for `aarch64` (honoring `LINUX_ARM64_WORKLOAD_DIR` / `LINUX_WORKLOAD_DIR`).
  - Update `build_prism_cmd` and `build_qemu_cmd` to support `arch="aarch64"` (`--arch aarch64`, omitting `--bios`, launching `qemu-system-aarch64 -M virt,gic-version=3 -cpu cortex-a57` under `--qemu`).
- **`fetch.py` & `scripts/linux_assets/initramfs/init`:**
  - Fix `scripts/linux_assets/initramfs/init` console fallback to detect `/dev/ttyAMA0` (`elif [ -c /dev/ttyAMA0 ]; then CONSOLE_DEV="ttyAMA0"`) so `--console uart` spawns `/bin/sh` cleanly on ARM64 PL011 instead of nonexistent `ttyS0`.
  - Resolve `--out-dir` (`fetch.py`) and `--linux-dir` (`bench.py`) lazily from `args.arch` (default `None` in `argparse`) so `--arch aarch64` targets `tmp/linux-arm64/` and never overwrites `tmp/linux/`.
  - Extend `_decompress_or_copy()` in `fetch.py` to detect and unpack Linux ARM64 EFI zboot (`"zimg"` at offset 4) images in addition to raw gzip, validating the unpacked `ARM\x64` magic at `+0x38`.
  - Gate OpenSBI `bios` resolution and `qemu-system-riscv64` invocations on `arch == "riscv64"` across `fetch.py`, `run.py`, and `bench.py`.
  - Under `--arch aarch64`: download Alpine v3.21 `aarch64` **`linux-lts`** (Linux 6.12 LTS — chosen over `linux-virt` because Alpine `linux-lts` enables `CONFIG_SND_VIRTIO` / `virtio_snd` alongside `virtio_gpu`, `virtio_input`, `evdev`, `virtiofs`, `virtio_net`, `virtio_blk`, `virtio_console`, `virtio_rng`), `busybox-static`, `musl`, `e2fsprogs` + all `ROOT_KERNEL_MODULES`, and build:
    - `tmp/linux-arm64/Image`
    - `tmp/linux-arm64/initramfs.cpio.gz` (with `hvc0` / `ttyAMA0` fallback, `modalias` coldplug, `/etc/inittab` controlling TTY, and `udhcpc` networking)
    - `tmp/linux-arm64/disk.ext4`
    - Optional `--rootfs` (`tmp/linux-arm64/rootfs.ext4`) and `--desktop` (`tmp/linux-arm64/desktop.ext4`)
- **`run.py` & `bench.py`:** Support `--arch aarch64` seamlessly with all flags (`--smp`, `--ram-mb`, `--net`/`--hostfwd`, `--share`, `--console`, `--vnc`/`--display`, `--audio`, `--gdb`, `--rootfs`, `--desktop`, `--qemu`, `--stats`).

#### 3.4.2 `tests/system/` ARM64 Test Suites
- **`tests/system/conftest.py`:** Add `arm64_linux_dir` fixture resolving `tmp/linux-arm64`.
- **`tests/system/test_arm64_linux_boot.py`:** End-to-end real upstream Linux 6.12 `aarch64` system tests covering:
  1. `--smp 2` PCIe MSI-X (`GICv3 ITS` verified via `/proc/interrupts` `ITS-MSI`), `blk` ext4 read/write, `rng` (`/dev/hwrng`), `console` (`hvc0` + `SIGWINCH` resize + `Ctrl+C`), `PL031` RTC `date`, warm `reboot -f`, `--no-reboot`, and `poweroff -f`.
  2. `--virtio-transport mmio` (`blk`, `rng`, `net`, `fs`).
  3. VirtIO-net (`--net user` DHCP `10.0.2.15`, `ping 10.0.2.2`, outbound HTTP / inbound `--hostfwd` TCP forwarding).
  4. VirtIO-fs (`--share` with PCI DAX window read/write & integrity check).
  5. VirtIO-GPU/Input (`--vnc` RFB 3.8 handshake & framebuffer readback) and VirtIO-snd (`--audio wav:<path>` RIFF WAV capture check).
- **`tests/system/test_gdb_stub.py`:** Add `test_gdb_stub_aarch64_breakpoints_sysregs_watchpoints_smp_and_detach` driving real `/opt/homebrew/bin/aarch64-elf-gdb` against `prism --arch aarch64 --smp 2 --gdb`!

---

## 4. CMake, DAG Hygiene & Verification Plan

### 4.1 CMake (Exact 6 Static Libraries Preserved)
- `src/hw/CMakeLists.txt`: add `intc/gicv3_its.cpp`.
- `src/machine/CMakeLists.txt`: add `boards/virtio_board_host.cpp`.
- `tests/CMakeLists.txt`:
  - Expand `unit/test_arm_hw.cpp` (in `prism_hw_host_tests`) with comprehensive `Gicv3Its` + LPI unit tests (`MAPD`/`MAPC`/`MAPTI`/`MAPI`/`INV`/`INVALL`/`MOVI`/`MOVALL`/`DISCARD`/`INT`/`SYNC`, `PROPBASER` enable/priority masking, `EOImode=0/1`, `WriteMsi` with requester ID).
  - Expand `unit/test_arm_virt_machine.cpp` (in `prism_machine_tests`) with `ArmVirtBoard` PCIe/ITS/VirtIO-MMIO FDT tests, `board_factory` unlocked flag tests, and `Aarch64Cpu` GDB sysreg XML / read-write / breakpoint / watchpoint tests.
  - Expand `tests/scripts/test_linux_tools.py` for `--arch aarch64` CLI & command-builder coverage.

### 4.2 Thematic Commit Plan (No `phase*` Messages)
1. `docs: add builder-checked ARM64 virt full parity (ITS, VirtIO, GDB, system tests) design spec`
2. `feat(hw): implement GICv3 ITS and LPI support with PCIe requester-ID MSI-X plumbing`
3. `refactor(machine): extract shared VirtioBoardHost for multi-arch VirtBoard and ArmVirtBoard`
4. `feat(machine): enable PCIe ITS/MSI-X and full VirtIO parity on ArmVirtBoard and ArmVirtFdt`
5. `feat(machine,debug): expand AArch64 GDB system registers XML and multi-CPU debug verification`
6. `feat(scripts,tests): add aarch64 support to scripts/linux.py and full Linux 6.12 and GDB system tests`
7. *(As needed during live Linux 6.12 PCIe/ITS/VirtIO/GDB verification)* targeted bug-fix commits with regression tests + `docs: mark Project 4 ARM64 virt parity complete`.

### 4.3 Mandatory Acceptance Gates
- `cmake --build --preset default --parallel` (`-DPRISM_WARNINGS_AS_ERRORS=ON`): **0 warnings**, exact **6 static libraries**.
- `ctest --preset default --output-on-failure -j 8`: **100% pass** (all RV64 + AArch64 unit, differential, and SMP tests).
- `python3 scripts/check_include_dag.py --verbose`: **0 violations**.
- `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`: **100% pass**.
- `find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -exec clang-format --dry-run --Werror {} +`: **0 diffs**.
- `scripts/linux.py fetch --arch aarch64` + `pytest tests/system/test_arm64_linux_boot.py tests/system/test_gdb_stub.py -v`: **100% pass** on real upstream Linux 6.12 `aarch64` (verifying real `ITS-MSI`, VirtIO PCI & MMIO, ext4, `hvc0`, `net`/`hostfwd`, `fs`+DAX, VNC/GPU, WAV audio, warm reboot, and real `aarch64-elf-gdb`!).
- Existing RISC-V regression check: `pytest tests/system/test_linux_boot.py -k "not desktop" -v` (or full RISC-V system suite) remains **100% pass** after `VirtioBoardHost` refactor.
