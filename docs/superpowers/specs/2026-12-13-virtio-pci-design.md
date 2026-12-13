# VirtIO-PCI Modern 1.2 & PCIe ECAM Bus Design

**Date:** 2026-12-13
**Status:** Implemented
**Scope:** Phase 1 — PCIe ECAM Host Bridge (`src/pci/`), Unified `VirtioTransport` Core, `VirtioPciDevice` (VirtIO 1.2 §4.1 Modern + INTx), `VirtBoard` / DTB / CLI / Linux initramfs migration.

---

## 1. Intent & Why

`prism-rv` currently implements all five VirtIO peripherals (`blk`, `rng`, `console`, `net`, `fs`) solely over VirtIO-MMIO v2 slots (`0x1000_1000..0x1000_8000`, PLIC IRQs `1..8`). Adding a QEMU `virt`-compatible PCIe ECAM bus and VirtIO-PCI Modern 1.2 transport:

1. **Closes the PCIe ECAM / `virtio-pci` gap vs. `qemu-system-riscv64 -M virt`** (`docs/qemu-gaps.md` §3).
2. **Removes the 8-slot MMIO ceiling** (unlocking > 4 VirtIO-fs `--share` mounts and future devices without running out of fixed MMIO slots).
3. **Establishes the PCIe 64-bit BAR infrastructure** required for future VirtIO-fs DAX windows (`FUSE_SETUPMAPPING` SHM BAR) and additional PCI peripherals.
4. **Refactors VirtIO internals cleanly** so MMIO and PCI share a single transport engine, a single async dispatcher, a single backend contract, and a single board lifecycle — rather than duplicating mechanisms in parallel.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Introduce a standalone Layer 1 PCIe bus library (`src/pci/`, CMake target `prism_pci`, depending only on `core`) implementing QEMU `virt`-compatible ECAM configuration space, dynamic BAR routing inside `PciHostBridge`, Type 0 PCI device config headers, capability chains, and shared INTx swizzle + aggregation.
- Extract a single, transport-agnostic `VirtioTransport` core from `VirtioMmioDevice` owning split virtqueues, indirect descriptors, DMA + SMC code-page notifications, `WithLockedAccess`, two-phase `ResetAndDrain`, and IRQ signaling via a lightweight callback.
- Keep both standard VirtIO 1.2 transports (`VirtioMmioDevice` §4.2 and `VirtioPciDevice` §4.1 Modern) as thin register-adapter shells (~150–250 LOC each) over `VirtioTransport`.
- Migrate `VirtioAsyncDispatcher`, all five VirtIO backends, `VirtBoard`, and `Machine` to program exclusively against `VirtioTransport`.
- Match QEMU `virt` default behavior: expose `--virtio-transport pci|mmio` defaulting to **`pci`**, with `xv6` tests explicitly passing `--virtio-transport mmio` (mirroring QEMU's explicit `-device virtio-blk-device,bus=virtio-mmio-bus.0`).
- Emit a QEMU `virt`-identical `/soc/pci@30000000` Devicetree node (`pci-host-ecam-generic`) alongside any active `virtio_mmio` slots.
- Enable `virtio_pci` modules in the Alpine Linux initramfs and verify all five VirtIO peripherals end-to-end over PCI under `--smp 1` and `--smp 3`, including warm reboot (`reboot -f`), SIGWINCH, `hostfwd`, `virtio-fs`, and `switch_root`.

### Non-Goals (Phase 1)
- **MSI / MSI-X & RISC-V AIA (APLIC / IMSIC / `Smaia` / `Ssaia`):** Deferred to a separate phase. Phase 1 uses standard PCI INTx mapped to PLIC IRQs `32..35`.
- **VirtIO-PCI Legacy / Transitional mode & PCI I/O Port (PIO) BARs:** Modern 1.2 non-transitional (`0x1040 + DeviceId`) with MMIO BARs only.
- **`VIRTIO_PCI_CAP_PCI_CFG` (`cfg_type = 5`):** Not used by Linux `virtio_pci_modern_dev`; omitted in Phase 1.
- **PCI-to-PCI bridges, multi-bus topologies (`bus > 0`), hot-plug, SR-IOV, IOMMU (`VIRTIO_F_ACCESS_PLATFORM`):** Bus 0 single-domain root complex only (`dma-coherent`).
- **VirtIO-fs DAX windows (`VIRTIO_PCI_CAP_SHARED_MEMORY_CFG`):** Out of scope for Phase 1, though the 64-bit PCI MMIO window and BAR allocator are laid out to accommodate it cleanly later.

### Anti-Goals (Failure Conditions)
- **No duplicated VirtIO queue/DMA/reset logic:** `VirtioPciDevice` must never duplicate split-virtqueue traversal, indirect table expansion, SMC notifications, or two-phase reset drain.
- **No transport branching in backends or `Machine`:** Backends, `VirtioAsyncDispatcher`, and `Machine` callbacks must have zero `if (is_pci) ... else ...` branches.
- **No duplicated board lifecycle loops:** `VirtBoard` must not maintain parallel reset/drain/lookup code paths for MMIO vs. PCI transports.
- **No runtime locking or dynamic mutation added to `AddressSpace`:** `AddressSpace::mmio_regions_` stays static and lock-free after `VirtBoard::Create()`; dynamic PCI BAR remapping lives strictly inside `PciHostBridge`.
- **No DAG / header-hygiene / sanitizer regressions:** `scripts/check_include_dag.py`, ASan/UBSan, and TSan must stay 100% green.

---

## 3. Architectural Constraints

1. **Strict Module DAG (`scripts/check_include_dag.py`):**
   - `pci` is registered as Layer 1: `pci -> {core}`. It must NOT include `devices/`, `mmu/`, `fs/`, or `plic.hpp`.
   - `devices` (Layer 2): `devices -> {core, fs, mmu, pci}`.
   - `machine` (Layer 4): adds `pci` to its allowed set.
   - All third-party header hygiene rules remain enforced.
2. **GDB Side-Effect-Free `Peek()`:**
   - Reading VirtIO-PCI `ISR_CFG` normally clears `interrupt_status_` and deasserts INTx (read-to-clear per VirtIO 1.2 §4.1.4.5). `Peek()` MUST return the current ISR bits without clearing them or touching INTx.
3. **Warm Reboot Cleanliness (`reboot -f`):**
   - `VirtBoard::ResetDevices()` must reset `PciHostBridge` (clearing all BAR addresses, `Command` registers, active BAR table, and INTx masks) and all attached VirtIO transports before resetting `Plic` and `Clint`, so the rebooted Linux kernel enumerates PCI from a clean power-on state.
4. **Destruction Order Safety:**
   - Inside `VirtBoard`, `pci_host_` and any `virtio_mmio_slots_` MUST be declared *after* `io_pool_` (and after `bus_` / `plic_`), so reverse member destruction drains all async VirtIO backends via `~VirtioTransport()` before `AsyncIoPool` joins workers and before `Plic` / `AddressSpace` are destroyed.
5. **DRAM Overlap Safety:**
   - The 64-bit PCI MMIO window (`kPcieMmio64DefaultBase = 0x4'0000'0000`, size `16 GiB`) must automatically slide upward above `dram_base + dram_size` (aligned to `1 GiB`) whenever guest RAM exceeds `14 GiB`, preventing `AddressSpace::RegisterMmio` overlap errors.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. Linux PCI-only, delete 8-slot MMIO** | Drop MMIO slots from `VirtBoard`/`FdtBuilder`, keep only one hardcoded MMIO blk for bare-metal `xv6`. | Removes legitimate MMIO transport capability for minimal Linux kernels and diverges from QEMU `virt`. | Rejected |
| **2. Dual transport (`--virtio-transport auto\|pci\|mmio`)** | Keep both transports over a unified `VirtioTransport`; `auto` infers PCI with `--bios` and MMIO without `--bios`. | Zero breakage for `xv6` CLI, but introduces implicit mode-inference magic that differs from QEMU's explicit model. | Rejected |
| **3. Unified `VirtioTransport` + standalone `src/pci/` + explicit `--virtio-transport pci\|mmio` (default `pci`)** | Keep both standard VirtIO transports as thin shells over one `VirtioTransport`; default to `pci` matching QEMU `virt`; `xv6` passes `--virtio-transport mmio`. | Zero duplicated core/lifecycle code, clean Layer 1 `src/pci/`, explicit predictable CLI matching QEMU, preserves both MMIO and PCI. | **Selected** |

---

## 5. Detailed Design

### 5.1 Module Layering & Build Targets

```
Layer 0: core      (virt_map.hpp: PCIe map constants, PcieHostFdtDesc, VirtioTransportMode)
Layer 1: pci       (NEW: prism_pci -> core)
           ├── pci_device.hpp      (PciBarDesc, PciDevice base w/ Type 0 config & cap builder)
           ├── pci_device.cpp
           ├── pci_host.hpp        (PciHostBridge: ECAM, MMIO32/MMIO64 BAR router, INTx aggregator)
           └── pci_host.cpp
Layer 2: devices   (prism_devices -> core, fs, mmu, pci)
           ├── virtio_transport.{hpp,cpp}  (NEW: extracted VirtqChain, VirtioTransportAccess, VirtioDeviceBackend, VirtioTransport)
           ├── virtio_mmio.{hpp,cpp}       (REFACTORED: thin §4.2 MMIO shell over VirtioTransport)
           ├── virtio_pci.{hpp,cpp}        (NEW: thin §4.1 Modern PCI shell over VirtioTransport + PciDevice)
           ├── virtio_async_dispatcher.{hpp,cpp}  (UPDATED: binds VirtioTransport*)
           └── virtio_{blk,rng,console,net,fs}.{hpp,cpp} (UPDATED: include virtio_transport.hpp)
Layer 2: loader    (prism_loader -> core, mmu)
           ├── fdt_builder.{hpp,cpp}       (UPDATED: emits /soc/pci@30000000 from PcieHostFdtDesc)
           └── boot_loader.{hpp,cpp}       (UPDATED: forwards PcieHostFdtDesc)
Layer 4: machine   (prism_machine -> ..., pci)
           ├── virt_board.{hpp,cpp}        (UPDATED: owns PciHostBridge + unified VirtioTransport attachment)
           └── machine.{hpp,cpp}           (UPDATED: VirtioTransport* callbacks + VirtioTransportMode)
Layer 5: main.cpp  (--virtio-transport pci|mmio, default pci)
```

**Header hygiene / build notes:**
- `prism_pci` links `PUBLIC prism_core`, `PRIVATE prism_warnings`.
- `prism_devices` links `PUBLIC prism_core prism_fs prism_mmu prism_pci`.
- `scripts/check_include_dag.py` adds `"pci": {"core"}`, adds `"pci"` to `"devices"` and `"machine"`.

---

### 5.2 Physical Memory Map & Layer 0 Contracts (`src/core/virt_map.hpp`)

All QEMU `virt` PCIe physical constants live in `prism::virt_map`:

| Constant | Value | Notes |
|---|---|---|
| `kPcieEcamBase` | `0x3000'0000ULL` | 256 MiB ECAM window (`bus 0..255`, matching QEMU `virt`) |
| `kPcieEcamSize` | `0x1000'0000ULL` | 256 MiB |
| `kPcieMmio32Base` | `0x4000'0000ULL` | 1 GiB 32-bit PCI MMIO window (`0x4000_0000..0x7FFF_FFFF`) |
| `kPcieMmio32Size` | `0x4000'0000ULL` | 1 GiB (directly below `kDramBase = 0x8000'0000`) |
| `kPcieMmio64DefaultBase` | `0x4'0000'0000ULL` | 16 GiB 64-bit PCI MMIO window (matching QEMU `virt`) |
| `kPcieMmio64Size` | `0x4'0000'0000ULL` | 16 GiB |
| `kPcieMmio64Align` | `0x4000'0000ULL` | 1 GiB alignment when sliding above large DRAM |
| `kPcieIrqBase` | `32U` | PLIC IRQs `32..35` (`kPcieIrqCount = 4U`, well within `kPlicNumSources = 95`) |
| `kVirtioFsMaxSharesMmio` | `4U` | MMIO slots `4..7` |
| `kVirtioFsMaxSharesPci` | `16U` | PCI device slots allow up to 16 shares cleanly (slots `1..31` = 31 total) |

Helper functions & structs in `virt_map`:
- `ComputePcieMmio64Base(uint64_t dram_base, uint64_t dram_size)`: overflow-safe `max(kPcieMmio64DefaultBase, AlignUp(dram_base + dram_size, kPcieMmio64Align))`.
- `PcieSwizzleIrq(uint8_t slot, uint8_t pin)`: returns `kPcieIrqBase + ((slot + pin - 1U) & 3U)` for `pin` in `1..4`.
- `struct PcieHostFdtDesc`: header-only descriptor (`ecam_base`, `ecam_size`, `mmio32_base`, `mmio32_size`, `mmio64_base`, `mmio64_size`, `irq_base`) passed from `VirtBoard` → `BootLoadRequest` → `VirtFdtConfig` → `BuildVirtFdt` without coupling `prism_loader` to `prism_pci`.
- `enum class VirtioTransportMode : uint8_t { PCI, MMIO };` (defined in `core/virt_map.hpp` or `machine/machine.hpp` — putting it in `core/virt_map.hpp` lets `VirtBoard`, `Machine`, `main.cpp`, and `fs/share_config.hpp` share one enum cleanly).

---

### 5.3 Layer 1 PCIe Subsystem (`src/pci/`)

#### `PciDevice` (`src/pci/pci_device.{hpp,cpp}`)
A reusable Type 0 PCI function base class owning standard 256-byte (zero-extended to 4 KiB ECAM) PCI configuration space mechanics so concrete devices like `VirtioPciDevice` only define identity, BARs, capabilities, and BAR access handlers:

- **Identity struct (`PciDeviceId`):** `vendor_id`, `device_id`, `revision_id`, `class_code` (24-bit `[class:8][subclass:8][prog_if:8]`), `subsystem_vendor_id`, `subsystem_id`, `interrupt_pin` (`0` = none, `1..4` = INTA..INTD).
- **BAR registration (`RegisterBar(uint8_t idx, uint64_t size, bool is_64bit, bool prefetchable)`):**
  - Validates `size` is power-of-two `>= 4096`, `idx <= 5` (and `idx <= 4` + next slot free when `is_64bit`).
  - Type bits in low nibble: `0x0` (32-bit non-prefetch), `0x4` (64-bit non-prefetch), `0x8` (32-bit prefetch), `0xC` (64-bit prefetch).
  - Implements standard PCI BAR sizing protocol: writes to BAR register mask off alignment bits (`~(size - 1)`), preserving immutable type bits; reading back after writing `0xFFFF_FFFF` returns `(~(size - 1) & 0xFFFF_FFF0) | type_bits` (and upper 32 bits `~(size - 1) >> 32` for 64-bit BARs).
- **Capability builder (`AddCapability(uint8_t cap_id, std::span<const uint8_t> payload)`):**
  - Appends capability entries starting at config offset `0x40` (4-byte aligned, up to `0xFC`), automatically maintaining the `Capabilities Pointer` (`0x34`), `next` pointer chain, and `Status.CAP_LIST` (bit 4).
- **Command & Status registers (`0x04`, `0x06`):**
  - Writable `Command` bits: `MSE` (bit 1, Memory Space Enable), `BME` (bit 2, Bus Master Enable), `INTX_DISABLE` (bit 10).
  - Read-only `Status` bits: `INTX_STATUS` (bit 3, dynamically reflects atomic `raw_intx_asserted_` per PCIe spec!), `CAP_LIST` (bit 4, set if capabilities exist).
  - Writable `Interrupt Line` (`0x3C`, 8-bit scratchpad used by firmware/OS).
- **Host callbacks wired by `PciHostBridge::AttachDevice()`:**
  - `on_bar_change_`: notified whenever a BAR register or `Command.MSE` changes so `PciHostBridge` updates its active BAR routing table.
  - `on_intx_change_`: notified by subclass (`SetIntxLevel(bool asserted)`) or by `Command.INTX_DISABLE` toggling.
- **Virtual methods overridden by subclasses:**
  - `uint64_t BarRead(uint8_t bar_idx, uint64_t offset, uint8_t size) = 0;`
  - `uint64_t BarPeek(uint8_t bar_idx, uint64_t offset, uint8_t size) = 0;`
  - `void BarWrite(uint8_t bar_idx, uint64_t offset, uint8_t size, uint64_t value) = 0;`
  - `void OnReset() {}` (called by `PciDevice::Reset()` which also zeroes `Command`, all BAR addresses, `Interrupt Line`, and lowers INTx).

#### `PciHostBridge` (`src/pci/pci_host.{hpp,cpp}`)
Owns Bus 0 (`slots_[0..31]`), ECAM decoding, dynamic BAR dispatch, and shared INTx aggregation:

- **Constructor:** `PciHostBridge(uint64_t mmio32_base, uint64_t mmio32_size, uint64_t mmio64_base, uint64_t mmio64_size, std::function<void(uint32_t irq, bool level)> irq_sink)`.
  - Automatically populates Slot 0 (`00:00.0`) with an internal minimal `RootBridgeDevice` (`Vendor 0x1B36`, `Device 0x0008`, `Class 0x060000`, `Header Type 0x00`, no BARs, `interrupt_pin = 0`), matching QEMU `gpex-root`.
- **Device attachment:** `Result<uint8_t> AttachDevice(std::unique_ptr<PciDevice> dev)` assigns the next free slot in `1..31` (or returns `RESOURCE_EXHAUSTED` if all 31 slots are full), binds its `on_bar_change_` and `on_intx_change_` hooks, and records it in `slots_[slot]`. Must be called during board assembly before guest execution begins.
- **Three `Device` MMIO views registered into `AddressSpace`:**
  1. `EcamDevice()` at `[kPcieEcamBase, +kPcieEcamSize)`:
     - Decodes `bus = (off >> 20) & 0xFF`, `slot = (off >> 15) & 0x1F`, `fn = (off >> 12) & 0x07`, `reg = off & 0xFFF`.
     - If `bus != 0`, `fn != 0`, or `slots_[slot] == nullptr`: reads return all-1s (`WidthMask(size)` — e.g. `0xFF`, `0xFFFF`, `0xFFFF_FFFF`), writes are ignored.
     - Otherwise dispatches to `slots_[slot]->ConfigRead/Peek/Write(reg, size, val)` under `config_mu_`.
     - If a guest issues an 8-byte ECAM access, splits cleanly into two 4-byte little-endian accesses.
  2. `Mmio32Device()` at `[mmio32_base, +mmio32_size)` → forwards `paddr = mmio32_base + off` to `DispatchBarAccess`.
  3. `Mmio64Device()` at `[mmio64_base, +mmio64_size)` → forwards `paddr = mmio64_base + off` to `DispatchBarAccess`.
  - Unmapped addresses inside MMIO32/MMIO64 windows return all-1s on read and ignore writes.
- **Active BAR Routing Table (`bar_mu_`):**
  - Flat `std::vector<ActiveBar>` (at most ~32–64 entries) rebuilt when a device's BAR register or `Command.MSE` changes:
    - Entry: `{uint64_t base, uint64_t size, PciDevice* dev, uint8_t bar_idx}`.
    - Only includes BARs with `Command.MSE == 1`, `base != 0`, and `[base, base + size)` fully contained inside either the MMIO32 or MMIO64 window (rejecting BAR probing writes like `0xFFFF_FFFF_FFFF_C000` from ever matching as active BARs!).
  - `DispatchBarAccess(paddr, size, ...)`:
    1. Acquires `bar_mu_`, finds the matching `ActiveBar` using overflow-safe `offset <= bar.size - size`, copies `{dev, bar_idx, offset}`, and **releases `bar_mu_` immediately**.
    2. Calls `dev->BarRead/Peek/Write(bar_idx, offset, size, val)` completely outside `bar_mu_`.
- **Shared INTx Aggregation (`irq_mu_`):**
  - Tracks per-slot `raw_intx_[32]` (`std::atomic<bool>`), per-slot `intx_disabled_[32]` (guarded by `irq_mu_`), and 4 line bitmasks `line_mask_[4]` (`uint32_t`, bit `slot` = effective INTx asserted by `slot` on PLIC line `kPcieIrqBase + line`).
  - When `UpdateSlotIntx(slot, pin, raw_asserted, disabled_opt)` runs under `irq_mu_`:
    - Updates `raw_intx_[slot]` (atomic release) and optional `intx_disabled_[slot]`.
    - Effective assertion = `raw_asserted && !intx_disabled_[slot]`.
    - Sets or clears bit `slot` in `line_mask_[(slot + pin - 1) & 3]`.
    - Invokes `irq_sink_(kPcieIrqBase + line, line_mask_[line] != 0U)`.
- **Reset:** `PciHostBridge::Reset()` resets every device in `slots_[1..31]` (which drains async VirtIO backends, resets PCI config state, and lowers INTx), clears `active_bars_` under `bar_mu_`, and verifies all 4 INTx lines are deasserted.

#### Global Lock Hierarchy (Verified Acyclic for TSan)

```
PciHostBridge::config_mu_  ──▶  PciHostBridge::bar_mu_   (leaf)
                           ──▶  PciHostBridge::irq_mu_   ──▶  Plic::mu_ (leaf)

VirtioTransport::mu_       ──▶  PciHostBridge::irq_mu_   ──▶  Plic::mu_ (leaf)
                           ──▶  VirtioAsyncDispatcher::mu_ (leaf)
                           ──▶  HartContext::smc_mu        (leaf)
                           ──▶  VirtioBlkBackend::flush_mu_ (leaf)
                           ──▶  UserNetBackend::tx_mu_     ──▶  IoEventLoop::task_mu_ (leaf)
```

Key invariant: `bar_mu_` is NEVER held while invoking `PciDevice::BarRead/Peek/Write`, and `config_mu_` is NEVER acquired by `VirtioTransport` or async workers. Therefore `config_mu_` and `VirtioTransport::mu_` never nest in either direction.

---

### 5.4 Layer 2 Unified `VirtioTransport` & Thin Transport Shells (`src/devices/`)

#### `VirtioTransport` (`src/devices/virtio_transport.{hpp,cpp}`)
Moves the existing transport-independent engine out of `virtio_mmio.{hpp,cpp}` verbatim:
- Data types: `VirtqueueConfig`, `VirtqDesc`, `VirtqDescriptorPartition`, `VirtqChain`, `VirtioTransportAccess`, `VirtioDeviceBackend`.
- `VirtioTransport` class:
  - Constructor: `VirtioTransport(AddressSpace& bus, std::function<void(bool)> set_irq, std::unique_ptr<VirtioDeviceBackend> backend, std::function<void(uint64_t paddr)> on_code_page_write = {}, bool init_queue_size_to_max = false)`.
    - Note `init_queue_size_to_max`: in VirtIO-MMIO (§4.2), `QueueNumMax` is a separate read-only register and `QueueNum` resets to `0`; in VirtIO-PCI Modern (§4.1.4.3.1), `queue_size` resets to `max_size` so the driver reads `queue_size` to discover the maximum ring size before optionally writing a smaller power of two. Parameterizing this one reset default handles both specs cleanly in a single `QueueState::Reset()`.
  - Public API used by `VirtioAsyncDispatcher`, `VirtBoard`, `Machine`:
    - `uint32_t DeviceId() const noexcept`
    - `uint16_t NumQueues() const noexcept`
    - `bool IsDriverOkAndQueueReady(uint32_t queue_idx) const noexcept`
    - `VirtioDeviceBackend* Backend() noexcept` / `const`
    - `template <typename Fn> void WithLockedAccess(Fn&& fn)`
    - `void Reset()` (two-phase `ResetAndDrain` preserving all existing SMP/TSan invariants)
  - Transport-register methods (all locking `mu_` internally, respecting the `resetting_` gate where guest status reads `1` and non-reset writes are ignored during async drain):
    - `ReadDeviceFeatures(uint32_t sel)`, `WriteDriverFeatures(uint32_t sel, uint32_t val)`
    - `ReadDeviceFeaturesSel()`, `WriteDeviceFeaturesSel(uint32_t sel)`
    - `ReadDriverFeaturesSel()`, `WriteDriverFeaturesSel(uint32_t sel)`
    - `ReadStatus()`, `WriteStatus(uint8_t val)` (triggers `ResetAndDrain` when `val == 0`)
    - `ReadConfigGeneration()`
    - `ReadQueueSel()`, `WriteQueueSel(uint32_t sel)`
    - `ReadQueueNumMax()`, `ReadQueueSize()`, `WriteQueueSize(uint32_t num)`
    - `ReadQueueReady()`, `WriteQueueReady(bool ready)`
    - `ReadQueueDesc()`, `WriteQueueDescLow/High/Full(...)`
    - `ReadQueueDriver()`, `WriteQueueDriverLow/High/Full(...)`
    - `ReadQueueDevice()`, `WriteQueueDeviceLow/High/Full(...)`
    - `NotifyQueue(uint32_t queue_idx)`
    - `ReadInterruptStatus()`, `AckInterruptStatus(uint32_t mask)` (MMIO), `ConsumeInterruptStatus()` (PCI ISR read-to-clear: returns `interrupt_status_`, sets `interrupt_status_ = 0`, calls `set_irq_(false)`)
    - `ReadDeviceConfig(uint64_t offset, uint8_t size)`, `WriteDeviceConfig(uint64_t offset, uint8_t size, uint64_t value)`

#### `VirtioMmioDevice` (`src/devices/virtio_mmio.{hpp,cpp}`)
- Refactored into a thin `Device` (~150 LOC) owning `VirtioTransport transport_`, wiring `set_irq` to `[&plic, irq](bool level) { plic.SetIrq(irq, level); }`.
- Exposes `VirtioTransport& Transport()` (and keeps forwarding helpers `DeviceId()`, `IsDriverOkAndQueueReady()`, `Backend()`, `WithLockedAccess()`, `Irq()`, plus existing `kReg*` constants) so all existing `VirtioMmioDevice` unit tests in `test_devices.cpp` continue compiling and passing cleanly!

#### `VirtioPciDevice` (`src/devices/virtio_pci.{hpp,cpp}`)
- Thin `PciDevice` (~220 LOC) owning `VirtioTransport transport_`, wiring `set_irq` to `[this](bool level) { SetIntxLevel(level); }` and `init_queue_size_to_max = true`.
- **PCI Identity (VirtIO 1.2 §4.1.2.1 Modern Non-Transitional):**
  - `vendor_id = 0x1AF4`
  - `device_id = 0x1040 + backend->DeviceId()` (blk `0x1042`, net `0x1041`, console `0x1043`, rng `0x1044`, fs `0x105A`)
  - `revision_id = 0x01`
  - `subsystem_vendor_id = 0x1AF4`, `subsystem_id = backend->DeviceId()`
  - `class_code`: mapped from `DeviceId()` (net `0x020000`, blk `0x010000`, console `0x078000`, rng `0x00FF00`, fs `0x018000`, default `0x00FF00`)
  - `interrupt_pin = 1` (INTA)
- **BAR0 Layout (single 64-bit non-prefetchable MMIO BAR, `16 KiB = 0x4000`, occupying BAR0+BAR1):**

| Offset Range | Size | VirtIO Cap Type | Semantics |
|---|---:|---|---|
| `0x0000..0x0FFF` | 4 KiB | `VIRTIO_PCI_CAP_COMMON_CFG` (1) | VirtIO 1.2 §4.1.4.3 56-byte common cfg (`0x00..0x37`), mixed 1/2/4/8-byte LE access |
| `0x1000..0x1FFF` | 4 KiB | `VIRTIO_PCI_CAP_NOTIFY_CFG` (2) | Doorbell writes (`notify_off_multiplier = 4`); `queue_idx = offset / 4` (2-byte or 4-byte write) |
| `0x2000..0x2FFF` | 4 KiB | `VIRTIO_PCI_CAP_ISR_CFG` (3) | Offset `0`: `BarRead` → `ConsumeInterruptStatus()` (read-to-clear); `BarPeek` → `ReadInterruptStatus()` (no side effect) |
| `0x3000..0x3FFF` | 4 KiB | `VIRTIO_PCI_CAP_DEVICE_CFG` (4) | Directly forwards `ReadDeviceConfig`/`WriteDeviceConfig` (1/2/4/8-byte) |

- **`COMMON_CFG` Register Map (`0x00..0x37`, VirtIO 1.2 §4.1.4.3):**
  - `0x00` (u32 RW): `device_feature_select`
  - `0x04` (u32 RO): `device_feature`
  - `0x08` (u32 RW): `driver_feature_select`
  - `0x0C` (u32 RW): `driver_feature`
  - `0x10` (u16 RW): `config_msix_vector` (no MSI-X: reads `0xFFFF`, writes ignored)
  - `0x12` (u16 RO): `num_queues` (`transport_.NumQueues()`)
  - `0x14` (u8 RW): `device_status` (write `0` triggers two-phase `ResetAndDrain`)
  - `0x15` (u8 RO): `config_generation`
  - `0x16` (u16 RW): `queue_select`
  - `0x18` (u16 RW): `queue_size` (resets to `max_size`; writes validate power-of-two `<= max_size` and `<= 32768`)
  - `0x1A` (u16 RW): `queue_msix_vector` (no MSI-X: reads `0xFFFF`, writes ignored)
  - `0x1C` (u16 RW): `queue_enable` (`0`/`1`)
  - `0x1E` (u16 RO): `queue_notify_off` (returns `queue_select` when `< num_queues`, else `0`)
  - `0x20` (u64 RW, supports 4-byte lo/hi and 8-byte): `queue_desc`
  - `0x28` (u64 RW, supports 4-byte lo/hi and 8-byte): `queue_driver`
  - `0x30` (u64 RW, supports 4-byte lo/hi and 8-byte): `queue_device`
- **PCI Capabilities (chaining from config offset `0x40`):**
  - Four `cap_id = 0x09` (Vendor-Specific) capabilities describing the four regions above (`bar = 0`, `offset = 0x0000/0x1000/0x2000/0x3000`, `length = 0x1000`, plus `notify_off_multiplier = 4` on `NOTIFY_CFG`).
- **`OnReset()`:** calls `transport_.Reset()`.

#### `VirtioAsyncDispatcher` & Backends
- `VirtioAsyncDispatcher::Attach(AsyncIoPool* pool, VirtioTransport* transport, ...)` replaces `VirtioMmioDevice*`.
- `VirtioBlkBackend::AttachAsyncIo` and `VirtioFsBackend::AttachAsyncIo` accept `VirtioTransport*`.
- All 5 backends include `"devices/virtio_transport.hpp"` (replacing `VirtioMmioDevice::kDescFlagWrite` references with `VirtqDesc::kFlagWrite`).

---

### 5.5 Devicetree Generation (`src/loader/fdt_builder.{hpp,cpp}`)

`VirtFdtConfig` and `BootLoadRequest` add:
```cpp
std::optional<virt_map::PcieHostFdtDesc> pcie_host;
```

When `cfg.pcie_host.has_value()`, `BuildVirtFdt` emits `/soc/pci@<ecam_base>` matching upstream `qemu-system-riscv64 -M virt`:
- `compatible = "pci-host-ecam-generic"`
- `device_type = "pci"`
- `#address-cells = <3>`, `#size-cells = <2>`, `#interrupt-cells = <1>`
- `linux,pci-domain = <0>`
- `bus-range = <0x00 0xFF>`
- `dma-coherent` (empty property)
- `reg = <ecam_base, ecam_size>` (2× u64)
- `ranges` (14× u32, two 7-cell entries matching QEMU `virt`):
  1. 32-bit MMIO: `0x02000000, hi(mmio32_base), lo(mmio32_base), hi(mmio32_base), lo(mmio32_base), hi(mmio32_size), lo(mmio32_size)`
  2. 64-bit MMIO: `0x03000000, hi(mmio64_base), lo(mmio64_base), hi(mmio64_base), lo(mmio64_base), hi(mmio64_size), lo(mmio64_size)`
- `interrupt-map-mask = <0x1800, 0x00, 0x00, 0x07>`
- `interrupt-map` (16 entries × 6 u32 cells = 96 u32 cells):
  - For `slot_mod` in `0..3` (`phys_hi = slot_mod << 11`) and `pin` in `1..4`:
    `{phys_hi, 0, 0, pin, kPlicPhandle, PcieSwizzleIrq(slot_mod, pin)}`

Active `virtio_mmio_slots` continue to be emitted as `virtio_mmio@<base>` nodes (0 entries in `PCI` mode, populated entries in `MMIO` mode).

---

### 5.6 `VirtBoard`, `Machine` & CLI Migration (`src/machine/`, `src/main.cpp`)

1. **CLI & Config:**
   - `MachineConfig::PlatformConfig::virtio_transport = virt_map::VirtioTransportMode::PCI;`
   - `VirtBoardConfig::virtio_transport = virt_map::VirtioTransportMode::PCI;`
   - `main.cpp` adds `--virtio-transport` accepting `pci` or `mmio` (default `pci`).
   - `ValidateShareConfigs(shares, max_shares)` enforces `max_shares = (mode == PCI) ? kVirtioFsMaxSharesPci : kVirtioFsMaxSharesMmio`.
2. **`VirtBoard` Unified Assembly & Lifecycle:**
   - Always constructs `pci_host_` (`PciHostBridge`) and registers its 3 static `Device` windows (`ECAM`, `MMIO32`, `MMIO64`) on `AddressSpace` (with `mmio64_base = ComputePcieMmio64Base(kDramBase, dram_bytes)`), matching QEMU `virt` hardware topology.
   - Single helper `AttachVirtioBackend(std::unique_ptr<VirtioDeviceBackend> backend, std::optional<uint32_t> mmio_slot)` returns `Result<VirtioTransport*>`:
     - If `virtio_transport_ == PCI`: wraps in `VirtioPciDevice`, calls `pci_host_->AttachDevice(...)`, appends `VirtioTransport*` to `virtio_transports_`.
     - If `virtio_transport_ == MMIO`: wraps in `VirtioMmioDevice`, registers on `bus_` at `VirtioSlotBase(*mmio_slot)` / `VirtioSlotIrq(*mmio_slot)`, stores in `virtio_mmio_slots_[*mmio_slot]`, appends `VirtioTransport*` to `virtio_transports_`.
   - **Block device mounting rule (unified across PCI and MMIO, matching QEMU `virt`):**
     - Regardless of transport mode (`PCI` or `MMIO`), `VirtioBlkBackend` is mounted **only when `!cfg.disk_path.empty()`** (removing the legacy implicit empty-image Slot 0 `VirtioBlkBackend` hack). Unit tests that need a memory-backed block device attach it explicitly via `AttachVirtioBackend(...)` or pass a backing file via `disk_path`.
   - **Accessors unified on `VirtioTransport*`:**
     - `VirtioBlkDev()` → `VirtioTransport*` (non-null when mounted)
     - `VirtioBlk()` → `VirtioBlkBackend*`
     - `VirtioConsoleDev()` → `VirtioTransport*`
     - `VirtioNetDev()` → `VirtioTransport*`
     - `VirtioMmioSlot(slot)` → `VirtioMmioDevice*` (for MMIO tests / explicit inspection)
     - `PciHost()` → `PciHostBridge&`
   - **Unified Reset & Drain:**
     - `ResetDevices()`: calls `pci_host_->Reset()` + resets any populated `virtio_mmio_slots_` → `rtc_` → `uart_` → `sifive_test_` → `plic_` → `clint_`.
     - `DrainAsyncIo()`: iterates the single `virtio_transports_` vector and calls `t->Backend()->DrainAsync()`.
   - **`Machine` callbacks:** `VirtioNet` RX callback and `VirtioConsole` RX/SIGWINCH callbacks hold `VirtioTransport*` and call `WithLockedAccess(...)` / `IsDriverOkAndQueueReady(...)` with zero transport awareness.

---

### 5.7 Linux Initramfs, Scripts & Verification Matrix

1. **Linux Initramfs (`scripts/linux_tools/fetch.py` & `scripts/linux_assets/initramfs/init`):**
   - Add `"virtio_pci_modern_dev"`, `"virtio_pci_legacy_dev"`, `"virtio_pci"` to `VIRTIO_MODULES` (alongside existing `"virtio_mmio"`).
   - `init` runs `insmod` for `virtio_pci_modern_dev.ko`, `virtio_pci_legacy_dev.ko`, `virtio_pci.ko` (`2>/dev/null || true`) alongside `virtio_mmio.ko`.
   - Rebuild `tmp/linux/initramfs.cpio.gz` offline via `./scripts/linux.py fetch --rebuild-initramfs`.
2. **Benchmark & `xv6` Alignment:**
   - `scripts/linux_tools/env.py`: update `build_qemu_cmd` to use `virtio-blk-pci` and `virtio-net-pci` by default (matching `prism-rv`'s PCI default).
   - `tests/system/test_xv6.py` & `tests/system/test_xv6_smp.py`: pass `--virtio-transport mmio`.
3. **Test Matrix:**
   - **New `tests/unit/test_pci.cpp`** (in `prism_devices_fs_net_tests`):
     - ECAM BDF decoding, unmapped BDF/bus/fn returning all-1s, 1/2/4/8-byte config accesses.
     - Type 0 header fields, `Capabilities` chain traversal, `Command` (`MSE`/`BME`/`INTX_DISABLE`), `Status` (`CAP_LIST`, live `INTX_STATUS`).
     - 32-bit & 64-bit BAR sizing protocol (`0xFFFF_FFFF` probe), dynamic remapping inside MMIO32/MMIO64 windows, `MSE = 0` gating, out-of-window probe rejection.
     - Shared INTx swizzle `(slot + pin - 1) & 3` across multiple slots sharing the same PLIC line + `INTX_DISABLE` masking + reset deassertion.
     - `VirtioPciDevice`: identity (`0x1AF4`, `0x1040 + dev_id`), 4 capabilities, `COMMON_CFG` mixed-width access, `queue_size` initial `max_size` & power-of-two validation, `NOTIFY_CFG` doorbell, `ISR_CFG` read-to-clear vs. side-effect-free `Peek()`, `DEVICE_CFG`, two-phase `ResetAndDrain`, async `VirtioBlk` & `VirtioFs` completions over PCI.
   - **Updated `tests/unit/test_fdt_boot.cpp`**: verify `/soc/pci@30000000` properties (`compatible`, `reg`, `bus-range`, `ranges`, `dma-coherent`, `interrupt-map-mask`, 16-entry `interrupt-map`), MMIO64 sliding above >14 GiB DRAM, and clean coexistence with `virtio_mmio` nodes.
   - **Updated `tests/unit/test_machine_components.cpp` & `test_devices.cpp`**: verify `VirtBoard` in both `PCI` (default) and `MMIO` modes (including explicit `AttachVirtioBackend` mounting when no `disk_path` is provided), warm reboot PCI state reset, and >4 `virtio-fs` shares under PCI.
   - **System tests (`tests/system/`):**
     - All existing `test_linux_boot.py` tests run over **VirtIO-PCI by default** (adding explicit assertion checking `/sys/bus/pci/devices/` and `virtio-pci` driver binding).
     - Add one Linux `--virtio-transport mmio` regression smoke test.
     - Run `test_xv6.py` and `test_xv6_smp.py` with `--virtio-transport mmio`.
   - **CI gates:** `scripts/check_include_dag.py --verbose`, `clang-format`, `default`, `asan-ubsan`, and `tsan` presets.

---

## 6. Left to the Builder

- Exact internal file/helper decomposition inside `src/pci/pci_device.cpp` and `src/pci/pci_host.cpp`.
- Exact error message strings and `spdlog` trace formatting for PCI ECAM/BAR events (if hooked into `--trace`).
- Whether `VirtioPciDevice` handles unaligned sub-register accesses in `COMMON_CFG` via byte-wise read-modify-write over the 56-byte register view or aligned dispatch (either is fine as long as standard 1/2/4/8-byte aligned VirtIO driver accesses and 1/2/4-byte `DEVICE_CFG` accesses work per VirtIO 1.2 §4.1.4).
- Updating `docs/architecture.md`, `docs/devices-and-networking.md`, and `docs/qemu-gaps.md` after implementation completes.
