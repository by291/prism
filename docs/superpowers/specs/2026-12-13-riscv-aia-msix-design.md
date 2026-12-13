# RISC-V AIA (`Smaia`/`Ssaia`, `APLIC`, `IMSIC`) & PCIe/VirtIO-PCI MSI-X Design

**Date:** 2026-12-13  
**Status:** Implemented

---

## 1. Goals, Non-Goals & Scope

### Goals
1. **QEMU `virt` Parity for RISC-V AIA:** Support both upstream QEMU `virt` AIA modes via `--aia <none|aplic|aplic-imsic>` (default `none`, matching `qemu-system-riscv64 -M virt`):
   - `--aia none`: Existing traditional `PLIC` (`0x0C00_0000`), unchanged default behavior.
   - `--aia aplic`: Dual-domain **APLIC Direct Delivery** (`M-APLIC` at `0x0C00_0000`, `S-APLIC` at `0x0D00_0000`, M→S delegation, per-hart IDC `claimi`/`topi`), replacing `PLIC`.
   - `--aia aplic-imsic`: Dual-domain **APLIC MSI Mode** (`M-APLIC` + `S-APLIC`) + per-hart **IMSIC** (`M-IMSIC` at `0x2400_0000`, `S-IMSIC` at `0x2800_0000`, 255 interrupt identities per file) + CPU **`Smaia` / `Ssaia`** extensions + full **PCIe / VirtIO-PCI MSI-X** per-queue interrupts.
2. **Board-Internal Interrupt Controller Decoupling (Approach A):** Replace `VirtBoard`'s hardcoded `Plic plic_` value member with a clean Layer 2 `PlatformIrqController` interface implemented by `Plic` and `AiaController` (`Aplic` + optional `Imsic`), so UART, Goldfish RTC, VirtIO-MMIO, `PciHostBridge`, and `SmpCoordinator` stay 100% agnostic to PLIC vs. AIA.
3. **Upstream OpenSBI + Linux 6.12 SMP Compatibility:** Boot our existing Alpine Linux 6.12 LTS kernel and OpenSBI firmware out-of-the-box (both already ship `riscv,aplic` and `riscv,imsics` drivers) across `--smp 1..8`, warm reboot (`reboot -f`), and live VirtIO-PCI per-queue MSI-X interrupts.
4. **Zero New External Dependencies & Strict 6-Layer Include DAG:** Pure C++20 across Layers 0, 1, 2, 4, and 5; zero new `vcpkg` packages; `scripts/check_include_dag.py --verbose` passes with 0 violations.

### Non-Goals
- **Hypervisor (`H` extension) AIA Features:** `hvien`/`hvip`/`vsiselect`/`vsireg`/`vstopi`/`vstopei` and IMSIC guest interrupt files (`geilen > 0`) are excluded because `prism-rv` does not yet implement the `H` extension.
- **Full `PlatformBoard` Refactor across `Machine`/`SmpCoordinator`:** Deferred until a second distinct SoC/board target is planned; this work cleanly isolates the interrupt controller boundary inside `VirtBoard`.
- **Legacy PCI MSI (`cap_id = 0x05`):** VirtIO-PCI Modern 1.2 exclusively uses **MSI-X (`cap_id = 0x11`)**; legacy MSI is unnecessary for our PCI devices.

---

## 2. Physical Memory Map, FDT Layout & CLI (`--aia`)

All physical addresses and FDT properties below were verified directly against `qemu-system-riscv64 -M virt,aia=aplic` and `-M virt,aia=aplic-imsic` DTB dumps.

### 2.1 Physical MMIO Map Additions (`src/core/virt_map.hpp`)

| Component | Base Address | Size | Notes |
|---|---|---|---|
| `M-APLIC` | `0x0C00_0000` | `0x8000` (32 KiB) | Root domain (replaces `PLIC` when `aia != none`); IDC base `+0x4000` |
| `S-APLIC` | `0x0D00_0000` | `0x8000` (32 KiB) | Child domain delegated from `M-APLIC` (`riscv,num-sources = 96`) |
| `M-IMSIC` | `0x2400_0000` | `num_harts * 0x1000` | 4 KiB per hart (`seteipnum_le` at `+0x00`, `seteipnum_be` at `+0x04`) |
| `S-IMSIC` | `0x2800_0000` | `num_harts * 0x1000` | 4 KiB per hart (`riscv,num-ids = 255`) |

None of these regions overlap any existing `prism-rv` MMIO window (`CLINT 0x0200_0000`, `UART 0x1000_0000`, `VirtIO-MMIO 0x1000_1000..8FFF`, `PCIe ECAM 0x3000_0000`, `PCIe MMIO32 0x4000_0000`, `DRAM 0x8000_0000`).

### 2.2 FDT Differences (`src/loader/fdt_builder.{hpp,cpp}`, `src/loader/boot_loader.hpp`)

`BootLoadRequest` and `VirtFdtConfig` gain `virt_map::AiaMode aia_mode = virt_map::AiaMode::NONE`.

1. **`AiaMode::NONE` (unchanged):** Single `interrupt-controller@c000000` (`sifive,plic-1.0.0`), `#interrupt-cells = <1>`, peripherals emit `interrupts = <irq>`, `pci@30000000` emits 6-cell `interrupt-map`, no `msi-parent`.
2. **`AiaMode::APLIC` (Direct Mode):**
   - Omit `plic@c000000`; emit `M-APLIC` (`interrupt-controller@c000000`) and `S-APLIC` (`interrupt-controller@d000000`):
     - `compatible = "qemu,aplic", "riscv,aplic"`, `#address-cells = <0>`, `#interrupt-cells = <2>`, `interrupt-controller`, `riscv,num-sources = <96>`.
     - `M-APLIC` has `interrupts-extended = <cpu0_intc 11 ...>`, `riscv,children = <s_aplic>`, `riscv,delegation = <s_aplic 1 96>`.
     - `S-APLIC` has `interrupts-extended = <cpu0_intc 9 ...>`.
   - All wired peripherals (`serial@10000000`, `rtc@101000`, `virtio_mmio@...`) set `interrupt-parent = <s_aplic>` and 2-cell `interrupts = <irq 4>` (`IRQ_TYPE_LEVEL_HIGH = 4`).
   - `pci@30000000` emits 7-cell `interrupt-map` entries ending in `<s_aplic irq 4>` (no `msi-parent`).
3. **`AiaMode::APLIC_IMSIC` (MSI + MSI-X Mode):**
   - CPU nodes advertise `"smaia"`, `"ssaia"` in `riscv,isa-extensions` and `_smaia_ssaia` in `riscv,isa` (in canonical `S*` alphabetical order: `smaia`, `ssaia`, `sstc`, `svnapot`, `svpbmt`).
   - Emit `M-IMSIC` (`interrupt-controller@24000000`) and `S-IMSIC` (`interrupt-controller@28000000`):
     - `compatible = "qemu,imsics", "riscv,imsics"`, `#interrupt-cells = <0>`, `interrupt-controller`, `msi-controller`, `riscv,num-ids = <255>`.
     - `M-IMSIC` `interrupts-extended = <cpu0_intc 11 ...>`; `S-IMSIC` `interrupts-extended = <cpu0_intc 9 ...>`.
   - `M-APLIC` replaces `interrupts-extended` with `msi-parent = <m_imsic>` (retaining `riscv,children` + `riscv,delegation`).
   - `S-APLIC` replaces `interrupts-extended` with `msi-parent = <s_imsic>`.
   - `pci@30000000` adds `msi-parent = <s_imsic>` while retaining the 7-cell `interrupt-map` pointing to `<s_aplic irq 4>` for legacy INTx fallback.

### 2.3 CLI & ISA Interaction
- `prism-rv` adds `--aia <none|aplic|aplic-imsic>` (default `none`), stored as `virt_map::AiaMode` in `MachineConfig::PlatformConfig` and `VirtBoardConfig`.
- `scripts/linux.py run` adds `--aia <none|aplic|aplic-imsic>` passthrough.
- When `--aia aplic-imsic` is selected, `Machine::Create()` automatically enables `IsaExt::SMAIA` and `IsaExt::SSAIA` on `IsaConfig` (matching QEMU `-M virt,aia=aplic-imsic`). Both `smaia` and `ssaia` are also parseable directly in `--isa` for unit tests and custom configurations.
- Per RISC-V AIA Spec §3.8, if `Smaia`/`Ssaia` is enabled without an attached `Imsic` (e.g., `--aia aplic --isa ..._smaia_ssaia`), `miselect`/`mireg`/`mtopi`/`mvien`/`mvip`/`siselect`/`sireg`/`stopi` remain legal while `mtopei`/`stopei` and indirect selectors `0x70..0xFF` trap cleanly with `IllegalInstruction`.

---

## 3. Layer 0 CPU Extensions (`Smaia` / `Ssaia`)

### 3.1 `IsaConfig` (`src/core/isa_config.{hpp,cpp}`)
- Add `IsaExt::SMAIA` and `IsaExt::SSAIA` to `IsaExt` and `ImplementedMask()`.
- Parse `"smaia"` and `"ssaia"` in `IsaConfig::Parse()`, preserving canonical `S*` ordering (`smaia`, `ssaia`, `sstc`, `svnapot`, `svpbmt`).

### 3.2 `ImsicCsrTarget` Contract (`src/core/aia_interface.hpp`)
To preserve strict Layer 0 → Layer 2 isolation (`src/core/` must never include `src/devices/`), Layer 0 defines a thin abstract interface consumed by `CsrBank` and implemented per hart by Layer 2 `Imsic`:

```cpp
class ImsicCsrTarget {
 public:
  virtual ~ImsicCsrTarget() = default;
  // Returns `true` iff `isel` (`0x70..0xFF`) is legal on RV64 (even `0x80..0xBE`
  // / `0xC0..0xFE`, plus `0x70` `eidelivery` and `0x72` `eithreshold`).
  virtual bool IsValidSelector(uint32_t isel) const noexcept = 0;
  // Indirect IMSIC register access for a validated `isel` in `0x70..0xFF`.
  // Even `eip`/`eie` indices beyond `num_ids` (`0x88..0xBE`, `0xC8..0xFE`) are
  // read-only zero (ignoring writes), never trapping `IllegalInstruction`.
  virtual uint64_t ReadIndirect(bool is_machine, uint32_t isel) const = 0;
  virtual void WriteIndirect(bool is_machine, uint32_t isel, uint64_t val) = 0;
  // Non-destructive peek of `(top_eiid << 16) | top_eiid` (0 if none deliverable).
  virtual uint64_t ReadTopei(bool is_machine) const = 0;
  // Atomic read-and-clear of the highest-priority deliverable external interrupt.
  virtual uint64_t ClaimTopei(bool is_machine) = 0;
  // Lock-free external interrupt pending flags queried live inside `EffectiveMip()`
  // so `mip`/`sip`/`mtopi`/`stopi` are instantaneously coherent after `stopei`
  // claims and self-MSI MMIO writes within the same JIT slice.
  virtual bool MeipPending() const noexcept = 0;
  virtual bool SeipPending() const noexcept = 0;
};
```

### 3.3 `CsrBank`, `Trap` & `HelperCsr` (`src/core/csr.{hpp,cpp}`, `src/core/trap.{hpp,cpp}`, `src/runtime/runtime_helpers.cpp`)

New built-in CSRs added to `CsrStaticTable` (raising `kBuiltinCount` from `62U` to `72U`, well within `int8_t` index limit `127U`, gated by `IsaExt::SMAIA` / `IsaExt::SSAIA`):

| Address | Name | Priv | Ext | Behavior |
|---:|---|---|---|---|
| `0x308` | `mvien` | M | `SMAIA` | Writable virtual interrupt enables for S-mode (`SSIP` bit 1, `SEIP` bit 9) |
| `0x309` | `mvip` | M | `SMAIA` | Writable virtual interrupt pending bits (`SSIP` bit 1, `STIP` bit 5, `SEIP` bit 9; aliases `mip_` when `mvien[i]=0`, independent when `mvien[i]=1 && mideleg[i]=0`) |
| `0x350` | `miselect` | M | `SMAIA` | 64-bit M-mode indirect CSR selector |
| `0x351` | `mireg` | M | `SMAIA` | Indirect alias: `0x30..0x3E` (even) → RO-0 `iprio`, `0x70..0xFF` → `imsic_target_` (`is_machine=true`), else `IllegalInstruction` via `CanAccessFn` |
| `0x35C` | `mtopei` | M | `SMAIA` | Gated on `imsic_target_ != nullptr` via `CanAccessFn`; read = peek, write/swap = atomic claim |
| `0xFB0` | `mtopi` | M (RO) | `SMAIA` | Read-only `(iid << 16) | 1` for highest-priority enabled+pending M-mode interrupt (`0` if none) |
| `0x150` | `siselect` | S | `SSAIA` | 64-bit S-mode indirect CSR selector |
| `0x151` | `sireg` | S | `SSAIA` | Indirect alias: `0x30..0x3E` (even) → RO-0 `iprio`, `0x70..0xFF` → `imsic_target_` (`is_machine=false`), else `IllegalInstruction` via `CanAccessFn` |
| `0x15C` | `stopei` | S | `SSAIA` | Gated on `imsic_target_ != nullptr` via `CanAccessFn`; read = peek, write/swap = atomic claim |
| `0xDB0` | `stopi` | S (RO) | `SSAIA` | Read-only `(iid << 16) | 1` for highest-priority enabled+pending S-mode interrupt (`0` if none) |

**Architectural & Concurrency Invariants:**
1. **RO-0 `iprio` & Spec-Compliant `mtopi`/`stopi` (AIA Spec §5.1, §5.4.1–5.4.2):**
   - Even selectors `0x30..0x3E` (`iprio0..14`) are legal and read-only zero (writes ignored); odd selectors `0x31..0x3F` trap `IllegalInstruction` on RV64.
   - Because all `iprio` bytes are read-only zero, per AIA Spec §5.4.2 `mtopi` and `stopi` strictly use the architectural default priority order (`MEI > MSI > MTI > SEI > SSI > STI`) and encode `IPRIO = 1` whenever `IID != 0` (matching Linux 6.12 expectations with zero priority inconsistency).
2. **Atomic `mtopei` / `stopei` Claim & Slice Coherence:**
   - Linux's `imsic_handle_irq()` loops on `csr_swap(CSR_STOPEI, 0)` (`csrrw rd, stopei, x0`). `HelperCsr` intercepts `addr == csr::kMtopei || addr == csr::kStopei` and calls `CsrBank::AccessTopei(addr, *cpu, /*perform_claim=*/should_write)`.
   - When `perform_claim == true`, `Imsic::ClaimTopei()` atomically computes, returns, and clears the winning `eiid` under one lock acquisition (zero lost interrupts on SMP), and `HelperCsr` runs `ApplyCsrChanges(csr_change::kInterruptOrTrapCtrl, ...)` so the JIT slice re-syncs immediately.
   - `CsrBank::EffectiveMip()` dynamically ORs `imsic_target_->MeipPending()` / `SeipPending()` when `imsic_target_ != nullptr`, guaranteeing instantaneous visibility after both `stopei` claims and self-MSI MMIO writes within a JIT slice.
3. **Complete `mvien` / `mvip` Virtual S-Mode Interrupt Support (AIA Spec §5.3):**
   - `CsrBank` stores `mvien_`, `mvip_`, and independent virtual-interrupt enable bits `vsie_mask_` (used when `mvien[i] == 1 && mideleg[i] == 0` for `i ∈ {SSIP, SEIP}`).
   - `EffectiveSip()` and `EffectiveSie()` merge real delegated bits (`mideleg_ & kSupervisorIrqMask`) from `EffectiveMip()`/`mie_` with virtual bits (`~mideleg_ & mvien_ & (kIrqSsip | kIrqSeip)`) from `mvip_`/`vsie_mask_`.
   - `SoftwareSip()` supplies the exact RMW base to `HelperCsr` for `CSRRS`/`CSRRC` on `sip`, preventing `mip_.SSIP` from clobbering `mvip_.SSIP` when `mvien[SSIP] == 1 && mideleg[SSIP] == 0`.
   - `CheckPendingInterrupt()` evaluates M-mode interrupts from `EffectiveMip() & mie_ & ~mideleg_` and S-mode interrupts from `EffectiveSip() & EffectiveSie()`. `TakeTrap()` delegates an interrupt to S-mode when `cpu.priv != PrivMode::MACHINE` and either `mideleg[code] == 1` OR (virtual S-mode interrupt) `mvien[code] == 1 && EffectiveSip()[code] == 1 && EffectiveSie()[code] == 1` while `!(EffectiveMip()[code] && mie_[code])`.
   - `SmpCoordinator::HandleWfiIdle()` checks `(EffectiveMip() & Mie()) != 0 || (EffectiveSip() & EffectiveSie()) != 0` so virtual S-mode interrupts also wake `WFI`.
4. **GDB `DebugRead` / `DebugWrite` Safety:**
   - Dynamic trapping (`isel` invalid/odd, `imsic_target_ == nullptr`) lives in `CanAccessFn`.
   - Because `DebugRead`/`DebugWriteWithChanges` bypass `CanAccessFn`, `ReadMireg`/`WriteMireg`/`ReadTopei`/`WriteTopei` explicitly null-check `imsic_target_` and validate `isel` (returning `0` / no-op on invalid state), and `DebugWrite` on `mtopei`/`stopei` is strictly non-destructive (never claims an interrupt).

---

## 4. Layer 2 Interrupt Controller Subsystem (`src/devices/`)

### 4.1 `PlatformIrqController` Interface (`src/devices/irq_controller.hpp`)
```cpp
class PlatformIrqController {
 public:
  virtual ~PlatformIrqController() = default;
  virtual void SetIrq(uint32_t irq, bool level) = 0;
  virtual bool MeipPending(uint32_t hart_id) const noexcept = 0;
  virtual bool SeipPending(uint32_t hart_id) const noexcept = 0;
  virtual void SetIrqWakeCallback(std::function<void()> cb) = 0;
  virtual void Reset() = 0;
};
```
`Plic` inherits `PlatformIrqController` directly without changing any existing register behavior or tests.

### 4.2 `Imsic` (`src/devices/imsic.{hpp,cpp}`)
Owns `num_harts` M-mode interrupt files (`0x2400_0000`, `4 KiB` stride) and `num_harts` S-mode interrupt files (`0x2800_0000`, `4 KiB` stride):
- Exposes two `Device` MMIO views (`MFileDevice()`, `SFileDevice()`) registered into `AddressSpace`, plus a dedicated **`WriteMsi(uint64_t addr, uint32_t data)`** entrypoint (used by `Aplic` and `PciHostBridge`) that accepts ONLY writes targeting the M-IMSIC or S-IMSIC apertures and silently drops all other addresses.
- MMIO file offsets per hart (`hart * 0x1000`):
  - `+0x00` `seteipnum_le` (32-bit write): if `1 <= val <= 255`, sets bit `val` in `eip`.
  - `+0x04` `seteipnum_be` (32-bit write): byte-swaps `val` and sets bit `eiid` in `eip`.
  - Reads return `0` (AIA Spec §3.5).
- Per-file state (protected by per-file leaf `std::mutex mu_`, plus lock-free `std::atomic<bool> irq_pending_{false}`):
  - `uint32_t eidelivery` (`0x70`, WARL `{0, 1}`)
  - `uint32_t eithreshold` (`0x72`, WARL `val & 0xFFU`; `0` = all IDs `1..255` deliverable; `T > 0` = IDs `1..T-1` deliverable)
  - `std::array<uint64_t, 4> eip` (`0x80, 0x82, 0x84, 0x86`; bit 0 of `eip[0]` hardwired `0`; even `0x88..0xBE` RO-0)
  - `std::array<uint64_t, 4> eie` (`0xC0, 0xC2, 0xC4, 0xC6`; bit 0 of `eie[0]` hardwired `0`; even `0xC8..0xFE` RO-0)
- `ComputeTopEiidLocked()` scans `eip[w] & eie[w]` from lowest bit (`std::countr_zero`, smallest minor ID = highest priority); returns `0` if `eidelivery != 1` or no bit `< threshold` is set.
- Whenever `irq_pending_` transitions `false → true`, invokes `on_irq_wake_()` strictly **outside** `mu_`.
- Exposes per-hart `ImsicCsrTarget* HartCsrTarget(uint32_t hart_id)` wired into each hart's `CsrBank`.

### 4.3 `Aplic` (`src/devices/aplic.{hpp,cpp}`)
Models one RISC-V AIA APLIC domain (`Device`, `32 KiB`, 32-bit little-endian MMIO, `kAplicNumSources = 96`):
- **Registers implemented (AIA Spec §4.5):**
  - `0x0000` `domaincfg`: read-only top byte `0x80`, writable `IE` (bit 8) and `DM` (bit 2; forced `0` if `!msi_supported`), `BE` (bit 0) RO `0`.
  - `0x0004..0x0180` `sourcecfg[1..96]`:
    - On root domain with child attached: bit 10 (`D`, delegate) delegates source `i` to child 0 (`child_idx = 0`). Setting `D: 0→1` clears parent pending/enabled and forwards current `raw_input[i]` to child; clearing `D: 1→0` clears child state for source `i`.
    - On child (`!is_root`): `D` is RO-0, and any source NOT currently delegated by parent is RO-0 across `sourcecfg`, `target`, `setip`, `setie`, `in_clrip`.
    - `SM` (`bits[2:0]` when `D=0`): `0` (`INACTIVE`), `1` (`DETACHED`), `4` (`EDGE1`), `5` (`EDGE0`), `6` (`LEVEL1`), `7` (`LEVEL0`); reserved `2`/`3` WARL-legalize to `0` (`INACTIVE`). Changing `SM` to `INACTIVE` clears `pending[i]` and `enabled[i]`. Changing `SM` to `LEVEL1`/`LEVEL0` immediately re-evaluates rectified input and sets `pending[i] = rect`!
  - `0x1BC0..0x1BCC` `mmsiaddrcfg`, `mmsiaddrcfgh`, `smsiaddrcfg`, `smsiaddrcfgh` (root domain only):
    - Full AIA §4.5.4 / §4.9.1 encoding: 44-bit `Base PPN` (`low[31:0]` + `high[11:0]`), `LHXW[15:12]`, `HHXW[18:16]`, `LHXS[22:20]`, `HHXS[28:24]` in `mmsiaddrcfgh`, `LHXS[22:20]` + `High Base PPN[11:0]` in `smsiaddrcfgh`, and lock bit `L = bit 31` of `mmsiaddrcfgh`.
    - Reset defaults: `M-Base = kImsicMBase >> 12`, `S-Base = kImsicSBase >> 12`, `LHXW = ceil(log2(max(num_harts, 1)))`, `LHXS = 0`, `HHXW = 0`, `HHXS = 0`, `L = 0`.
    - Once `L = 1` is written, all four registers lock (`mmsiaddrcfgh` reads `0x8000_0000`, the other three read `0`, writes ignored) while the internal effective config remains active; `Reset()` clears `L = 0` for warm reboot.
    - Effective MSI address formula (AIA §4.9.1):  
      `g = (hhxw ? ((hart >> lhxw) & ((1U << hhxw) - 1U)) : 0U)`,  
      `h = (lhxw ? (hart & ((1U << lhxw) - 1U)) : 0U)`,  
      `ppn = base_ppn | (uint64_t{g} << (hhxs + 12U)) | (uint64_t{h} << lhxs) | guest_idx`,  
      `addr = ppn << 12`.
    - Effective S-MSI config is published atomically (`std::atomic<uint64_t>`) by M-APLIC so child S-APLIC reads it lock-free with `acquire` (zero child→parent lock dependency!).
  - `0x1C00..0x1C0C` `setip[0..3]`, `0x1CDC` `setipnum`, `0x1D00..0x1D0C` `in_clrip[0..3]`, `0x1DDC` `clripnum`, `0x1E00..0x1E0C` `setie[0..3]`, `0x1EDC` `setienum`, `0x1F00..0x1F0C` `clrie[0..3]`, `0x1FDC` `clrienum`, `0x2000` `setipnum_le`, `0x2004` `setipnum_be`.
  - `0x3000` `genmsi` (MSI mode only; RO-0 when `DM=0`): `hart_idx = bits[31:18]`, `busy = bit 12` (RO `0`), `eiid = bits[10:0]`, `guest_idx = 0`; emits MSI immediately and reads back `(hart_idx << 18) | eiid`.
  - `0x3004..0x3180` `target[1..96]` (RO-0 if `INACTIVE` or delegated): Direct mode `(hart_idx << 18) | iprio` (`iprio == 0` legalized to `1`); MSI mode `(hart_idx << 18) | (guest_idx << 12) | eiid`.
  - `0x4000 + 0x20 * h` per-hart IDC (active when `DM=0`; reads `0` / ignores writes when `DM=1`):
    - `+0x00` `idelivery` (`0`/`1`), `+0x04` `iforce` (`0`/`1`), `+0x08` `ithreshold` (`0..255`), `+0x18` `topi` (`(top_src << 16) | top_prio` filtering strictly `iprio < ithreshold` when `ithreshold > 0`, ties broken by lowest source ID; `0` when `IE == 0`), `+0x1C` `claimi` (returns `topi`; if `top_src != 0`, clears `pending[top_src]` for edge/detached modes; if `top_src == 0`, clears `iforce`; `Peek()` is strictly side-effect-free!).
    - Direct-mode per-hart IRQ line: `DM == 0 && idelivery == 1 && (iforce == 1 || (domaincfg.IE == 1 && topi != 0))`.
- **Exact Rectified Input & Pending Semantics (AIA Spec §4.5.3, §4.5.6, §4.7, §4.9.2):**
  - `RectifiedInput(i)`: `false` for `INACTIVE`, `DETACHED`, or delegated (`D=1`); `raw_input[i]` for `EDGE1`/`LEVEL1`; `!raw_input[i]` for `EDGE0`/`LEVEL0`. `in_clrip` reads always return `RectifiedInput(i)`.
  - **Direct mode (`DM=0`):** For `LEVEL1`/`LEVEL0`, `pending[i]` is continuously equal to `RectifiedInput(i)` (`setip*`, `clrip*`, and `claimi` do not alter it). For `EDGE1`/`EDGE0`, rising edge of `RectifiedInput(i)` sets `pending[i] = true`; `claimi` / `clrip*` clears it.
  - **MSI mode (`DM=1`):** Rising edge of `RectifiedInput(i)` sets `pending[i] = true`; falling edge for `LEVEL1`/`LEVEL0` clears `pending[i] = false`. Writing `setip*` sets `pending[i] = true` for `EDGE`/`DETACHED`, and for `LEVEL1`/`LEVEL0` **only if** `RectifiedInput(i) == true` (Linux `aplic_msi_irq_eoi` re-trigger protocol).
  - **MSI Forwarding Triggers:** Any mutation of `SetIrq`, `domaincfg` (`IE`/`DM`), `sourcecfg`, `setip*`, `setie*`, or `target` scans newly deliverable sources (`DM == 1 && domaincfg.IE && enabled[i] && pending[i]`), clears `pending[i] = false`, collects `{addr, eiid}` into a local vector under `mu_`, releases `mu_`, and invokes `msi_write_sink_(addr, eiid)` outside all locks!

### 4.4 `AiaController` (`src/devices/aia_controller.{hpp,cpp}`)
Composite `PlatformIrqController` owning `M-APLIC`, `S-APLIC`, and (when `AiaMode::APLIC_IMSIC`) `Imsic`:
- Registers `M-APLIC` (`0x0C00_0000`), `S-APLIC` (`0x0D00_0000`), and optional `M-IMSIC` (`0x2400_0000`) / `S-IMSIC` (`0x2800_0000`) into `AddressSpace`.
- `SetIrq(irq, level)` feeds `M-APLIC`, which forwards delegated sources directly to `S-APLIC` under strict `parent.mu_ → child.mu_` ordering (preventing reordering races) and dispatches any collected MSIs / wakeups strictly outside both locks.
- Exposes `WriteMsi(uint64_t addr, uint32_t data)` (delegating strictly to `Imsic::WriteMsi`) for `PciHostBridge` and `Aplic`.
- `MeipPending(h)` / `SeipPending(h)` query `M-APLIC`/`S-APLIC` in `APLIC` mode, or `Imsic` in `APLIC_IMSIC` mode.

---

## 5. Layer 1 & 2 PCIe / VirtIO-PCI MSI-X

### 5.1 Generic PCIe MSI-X in `PciDevice` & `PciHostBridge` (`src/pci/pci_{device,host}.{hpp,cpp}`)
- `PciDevice::EnableMsix(uint16_t num_vectors, uint8_t table_bar, uint32_t table_offset, uint8_t pba_bar, uint32_t pba_offset)`:
  - Appends standard 12-byte PCI MSI-X Capability (`cap_id = 0x11`):
    - `+0x02` `Message Control` (`16-bit`): bits `[10:0] = num_vectors - 1` (RO), bit `14` `Function Mask` (RW), bit `15` `MSI-X Enable` (RW). Supports 1/2/4-byte ECAM reads/writes at `msix_cap_off + 2`.
    - `+0x04` `Table Offset / BIR`: `(table_offset & ~7U) | (table_bar & 7U)`.
    - `+0x08` `PBA Offset / BIR`: `(pba_offset & ~7U) | (pba_bar & 7U)`.
  - Stores vector table (`num_vectors` entries of `{uint32_t addr_lo, addr_hi, data, ctrl}`, `addr_lo` masked `& ~3U`, `ctrl` masked `& 1U` and reset to `1` = masked per PCIe Spec §6.8.2.9) and RO PBA bitmap protected by leaf mutex `msix_mu_`.
  - Exposes `ReadMsixTable` / `WriteMsixTable` / `ReadMsixPba` supporting both 4-byte and 8-byte aligned accesses, `MsixEnabled()`, and `TriggerMsix(uint16_t vector)`.
  - **INTx Suppression (PCIe Spec §6.8.3.3):** Whenever `MSI-X Enable == 1`, `PciDevice` forces its effective INTx output to `false` (and deasserts any previously asserted INTx line immediately on `0→1` transition).
  - **Mask/PBA Unmask Delivery (PCIe Spec §6.8.3.5):** `TriggerMsix(v)` sets PBA bit `v` when `Function Mask == 1` or `entry[v].ctrl & 1 == 1`. Clearing `Function Mask` or `entry[v].ctrl & 1` while `MSI-X Enable == 1` collects pending unmasked `{addr, data}` entries under `msix_mu_`, clears their PBA bits, releases `msix_mu_`, and invokes `on_msi_write_(addr, data)`.
  - `PciDevice::ResetConfigState()` resets MSI-X `Message Control` (`0`), table entries (`ctrl = 1`), and PBA (`0`).
  - `PciHostBridge` accepts an optional `std::function<void(uint64_t addr, uint32_t data)> msi_write_sink` (wired by `VirtBoard` directly to `AiaController::WriteMsi` — **never** generic `AddressSpace::WritePhys`!) and binds it into every attached `PciDevice`.

### 5.2 Per-Queue MSI-X in `VirtioTransport` & `VirtioPciDevice` (`src/devices/virtio_{transport,pci}.{hpp,cpp}`)
- Extend `VirtioTransport` with per-queue dirty tracking and optional MSI-X interrupt hooks (preserving existing `set_irq(bool)` 100% intact for `VirtioMmioDevice` and INTx fallback):
  - `PushUsedLocked(queue_idx, ...)` records `queue_idx` in `dirty_used_queues_` (`uint64_t` bitmask, supporting up to 64 queues).
  - `RaiseUsedIrqLocked()` clears `dirty_used_queues_` and, if an `on_used_irq(uint64_t queue_mask)` hook is bound and returns `true` (MSI-X active), skips latching `interrupt_status_ |= kIrqUsedRing` and skips `set_irq_(true)`.
  - `NotifyConfigChangeLocked()` similarly invokes `on_config_irq()`, skipping `interrupt_status_ |= kIrqConfigChange` and `set_irq_(true)` when MSI-X is active.
  - `ResetLocked()` invokes an optional `on_transport_reset()` hook so guest `Status = 0` (`WriteCommonCfg(kCommonDeviceStatus, 0)`) resets `VirtioPciDevice`'s MSI-X vector assignments to `0xFFFF` cleanly!
- In `VirtioPciDevice`:
  - Registers **BAR2** (`8 KiB`, 64-bit non-prefetchable MMIO: `[0x0000..0x0FFF]` = MSI-X Table, `[0x1000..0x1FFF]` = MSI-X PBA) and enables MSI-X with `num_vectors = 1 + NumQueues()` (e.g., 2 for `virtio-blk`, 3 for `virtio-net`, 5 for `virtio-snd`).
  - Routes `bar_idx == 2` in `BarRead` / `BarPeek` / `BarWrite` to `ReadMsixTable` / `WriteMsixTable` / `ReadMsixPba` (while keeping `bar_idx == 0` unchanged).
  - Stores `config_msix_vector_` and `queue_msix_vectors_` as `std::atomic<uint16_t>` (TSan-clean across vCPU `ReadCommonCfg`/`WriteCommonCfg` and async worker `on_used_irq`), reset to `kMsixNoVector = 0xFFFF` on power-on, PCI reset, and VirtIO `Status = 0`.
  - Per VirtIO 1.2 §4.1.4.3.1: when `!MsixEnabled()`, writes to `kCommonConfigMsixVector`/`kCommonQueueMsixVector` are rejected and reads return `0xFFFF`; when `MsixEnabled()`, writes `< num_msix_vectors` are stored and out-of-range values store `0xFFFF`.
  - In `on_used_irq(queue_mask)` / `on_config_irq()`: when `MsixEnabled()` is `true`, iterates set bits in `queue_mask` (or `config_msix_vector_`), calls `TriggerMsix(vec)` if `vec != 0xFFFF` (delivering nothing if `0xFFFF`), and returns `true` so INTx/`ISR_CFG` are never touched.

---

## 6. Concurrency, Lock Ordering & Warm-Reboot Invariants

Global lock order across the entire AIA + MSI-X stack is **strictly acyclic** (TSan-verified):

```
VirtioTransport::mu_ ──▶ PciDevice::msix_mu_ (leaf; released before WriteMsi)
VirtioTransport::mu_ ──▶ Imsic::File::mu_ (leaf; via dedicated AiaController::WriteMsi)
VirtioTransport::mu_ ──▶ PciHostBridge::irq_mu_ ──▶ M-Aplic::mu_ ──▶ S-Aplic::mu_ (both released before WriteMsi / wake)
PciHostBridge::config_mu_ ──▶ PciDevice::msix_mu_ (leaf; released before WriteMsi)
PciHostBridge::config_mu_ ──▶ Imsic::File::mu_ (leaf; PBA unmask delivery)
Uart16550::mu_ / GoldfishRtc::mu_ ──▶ M-Aplic::mu_ ──▶ S-Aplic::mu_ (both released before WriteMsi / wake)
M-Aplic::mu_ / S-Aplic::mu_ / Imsic::File::mu_ ──(released before)──▶ on_irq_wake_() (SmpCoordinator::wake_mu_)
```

Key lifetime & destruction invariants:
1. **No Guest-Controlled Re-entrancy:** `msi_write_sink` goes exclusively to `AiaController::WriteMsi()` → `Imsic::WriteMsi()`, never generic `AddressSpace::WritePhys()`.
2. **One-Way APLIC Hierarchy:** `S-APLIC` reads `smsiaddrcfg` from `M-APLIC` via lock-free `std::atomic`s (`release`/`acquire`), so locks only ever nest `M-Aplic::mu_ → S-Aplic::mu_` (zero AB-BA inversion and zero `SetIrq` delegation reordering races).
3. **Destruction Order:** `VirtBoard` declares `std::unique_ptr<PlatformIrqController> irq_ctrl_` **before** `rtc_`, `uart_`, `io_pool_`, `pci_host_`, `virtio_mmio_slots_` so every device tears down before `irq_ctrl_`. `Machine` destroys `harts_` before `board_`, keeping `CsrBank::imsic_target_` valid for the full lifetime of every hart.
4. **Warm Reboot (`reboot -f`):** `VirtBoard::ResetDevices()` resets PCIe/VirtIO devices first (clearing MSI-X tables & vectors), then resets `irq_ctrl_` (clearing APLIC domains, unlocking `mmsiaddrcfgh.L = 0`, and clearing IMSIC files), and `HartContext::ResetToBoot()` resets `CsrBank` AIA CSRs while preserving `imsic_target_`.

---

## 7. Verification & Testing Plan

1. **Layer 0 Unit Tests (`tests/unit/test_csr_trap.cpp` / `tests/unit/test_aia_core.cpp`, in `prism_core_tests`):**
   - `IsaConfig`: parses `smaia`/`ssaia`, canonical ordering, `ImplementedMask()`.
   - `CsrBank` (`kBuiltinCount = 72U`) & `Trap`: `miselect`/`mireg` & `siselect`/`sireg` (even `iprio` RO-0, odd traps `IllegalInstruction`, `0x70..0xFF` delegated to mock `ImsicCsrTarget`), `mvien`/`mvip` virtual S-mode interrupt delivery & `CSRRS`/`CSRRC` `sip` RMW preservation, `mtopi`/`stopi`, `mtopei`/`stopei` illegal without IMSIC vs. peek & atomic claim with IMSIC, `DebugRead`/`DebugWrite` non-destructive safety.
2. **Layer 1 & 2 Unit Tests (`tests/unit/test_aia.cpp` & `tests/unit/test_pci.cpp`, in `prism_devices_fs_net_tests`):**
   - `ImsicTest`: `seteipnum_le`/`seteipnum_be`, `eidelivery`/`eithreshold` WARL, even `eip8..62`/`eie8..62` RO-0, odd traps, smallest-ID priority, atomic `ClaimTopei`, concurrent SMP delivery + claim stress.
   - `AplicTest`: Direct mode (`LEVEL1`/`LEVEL0`/`EDGE1`/`EDGE0`, `sourcecfg` pre-asserted level latch, IDC `idelivery`/`iforce`/`ithreshold`/`topi`/`claimi`, side-effect-free `Peek()`), M→S delegation & un-delegation, full `mmsiaddrcfg/h`/`smsiaddrcfg/h` formula + `L=1` lock + warm-reboot unlock, `genmsi`, MSI-mode level EOI via `setipnum_le`.
   - `PciMsixTest`: MSI-X Cap `0x11` (updating `test_pci.cpp` cap discovery for `0x11`), BAR2 4B/8B Table & RO PBA, Function Mask + per-vector Mask PBA latching & unmask delivery, INTx suppression on MSI-X enable, `VirtioPciDevice` per-queue MSI-X into `Imsic`, `Status=0` vector reset, and INTx fallback when MSI-X disabled.
3. **Layer 4 Board & FDT Tests (`tests/unit/test_fdt_boot.cpp`, `tests/unit/test_machine_components.cpp`):**
   - `libfdt` structural validation of `AiaMode::NONE`, `AiaMode::APLIC`, and `AiaMode::APLIC_IMSIC` DTBs.
   - `VirtBoardTest`: mounts PLIC vs. APLIC vs. APLIC+IMSIC cleanly per `AiaMode`.
4. **End-to-End Alpine Linux 6.12 SMP System Tests (`tests/system/test_linux_boot.py`):**
   - `test_linux_aia_aplic_direct_smp_and_warm_reboot`: Boots Linux 6.12 (`--smp 2 --aia aplic`), verifies `/proc/interrupts` shows `riscv-aplic-direct` servicing UART + VirtIO PCI INTx, tests VirtIO-blk + warm reboot + `poweroff -f`.
   - `test_linux_aia_aplic_imsic_msix_smp_and_warm_reboot`: Boots Linux 6.12 (`--smp 2 --aia aplic-imsic`), verifies `/proc/cpuinfo` reports `smaia`/`ssaia`, `/proc/interrupts` reports `RISC-V IMSIC` + **real per-queue PCIe MSI-X interrupts** (`virtio0-config`, `virtio0-req.0`, etc.), tests VirtIO-blk + VirtIO-net + warm reboot + `poweroff -f`.
5. **Sanitizer & Static Gates:**
   - Release CTest (100% pass), `build-asan` (ASan/UBSan), `build-tsan` (TSan concurrent IMSIC/APLIC/MSI-X stress), `scripts/check_include_dag.py --verbose` (0 violations), `clang-format --dry-run --Werror`.

---

## 8. Semantic Grouped Commit Plan

1. `feat(core): add Smaia/Ssaia ISA extensions, AIA CSRs, atomic topei claim, and ImsicCsrTarget`
2. `feat(devices): add PlatformIrqController, Imsic, Aplic (Direct/MSI), and AiaController`
3. `feat(pci,devices): add PCIe MSI-X capability/table and per-queue VirtIO-PCI MSI-X delivery`
4. `feat(loader,machine): wire --aia none|aplic|aplic-imsic into FdtBuilder, VirtBoard, Machine, and CLI`
5. `test(system,scripts): add --aia launcher option and Linux 6.12 SMP APLIC/IMSIC MSI-X tests`
6. `docs: document RISC-V AIA (Smaia/Ssaia, APLIC, IMSIC) and VirtIO-PCI MSI-X`
