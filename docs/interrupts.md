# Interrupt Controllers & MSI Routing (`CLINT`, `PLIC`, RISC-V AIA, `GICv3` & `ITS`)

This document specifies `prism`'s Layer 2 interrupt-controller abstraction (`src/hw/intc/`) and its six concrete implementations spanning both `riscv64` and `aarch64`: `Clint`, `Plic`, RISC-V AIA (`Aplic`, `Imsic`, `AiaController`), ARM `Gicv3` with `Gicv3Its` (LPIs & PCIe MSI-X), and Layer 3's `HypervisorIrqController` bridging peripherals onto in-kernel `hv_gic` (GICv2m) and KVM (`VGIC_V3 + VGIC_ITS`).

---

## 1. Unified `PlatformIrqController` Contract (`src/hw/intc/irq_controller.hpp`)

All platform peripherals (`Uart16550`, `Pl011`, `SifiveUart`, `GoldfishRtc`, `Pl031`, `CadenceGem`, `SifiveQspi`, `SifiveGpio`, `SifivePwm`, `SifivePdma`, `VirtioMmioDevice`, and `PciHostBridge`) depend strictly on `PlatformIrqController`:

- **`RegisterMmio(AddressSpace& bus)`:** Mounts controller MMIO apertures (no-op on `HypervisorIrqController`, where the host hypervisor owns GIC IPA windows).
- **`SetIrq(uint32_t irq, bool level)`:** Asserts or deasserts a wired interrupt line (`1..95` on RV64 `virt`, `1..53` on `sifive_u`, full SPI INTID `32..255` on ARM64 `virt`).
- **`WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0)`:** Posted MSI/MSI-X sink wired into `PciHostBridge::SetMsiWriteWithIdSink` (`requester_id = slot << 3`). Default no-op on non-MSI controllers (`Plic`, Direct-mode `Aplic`); routes to `Imsic::WriteMsi`, `Gicv3::WriteMsi` → `Gicv3Its`, or `HypervisorIrqController::WriteMsi`.
- **`SetIrqWakeCallback(std::function<void()>)`:** Fires strictly **outside** controller mutexes on `false → true` pending transitions to wake WFI CPUs (default no-op on `HypervisorIrqController`).
- **`Reset()`:** Clears all pending/active/enable state cleanly on warm reboot.

---

## 2. RISC-V `Clint` & `Plic`

### `Clint` (`src/hw/intc/clint.{hpp,cpp}`)

- **Base & Size:** `0x0200'0000`, `64 KiB` (`10 MHz` on QEMU `virt`, `1 MHz` `rtcclk` on `sifive_u`).
- **Registers:** `msip[h]` (`+0x0000 + 4*h`, bit 0 only), `mtimecmp[h]` (`+0x4000 + 8*h`, resets to `UINT64_MAX`), and `mtime` (`+0xBFF8`). Supports 1/2/4/8-byte aligned and unaligned little-endian slicing.
- **Dual Timing Modes:**
  - *Instruction-driven* (bare-metal / `xv6`): `AdvanceTicks` / `AdvanceTo` advance `mtime_`.
  - *Wall-clock* (OpenSBI / Linux): `Mtime()` returns `mtime_.load(acquire) + WallClockTicks()` using overflow-safe 64-bit arithmetic (no `__int128`).
- **Concurrency:** `Mtime`, `Mtimecmp`, `MtipPending` (short-circuiting on `UINT64_MAX`), and `MsipPending` are lock-free `acquire` loads. `wall_clock_epoch_ns_` is immutable once configured; `Reset()` and guest `mtime` writes rebase wall-clock time via a single atomic `mtime_.store(target - WallClockTicks(), release)` (zero two-field torn reads). `on_ipi_wake_(h)` fires strictly outside `Clint::mu_`.

### `Plic` (`src/hw/intc/plic.{hpp,cpp}`)

- **Registers (32-bit aligned):** Priority (`+0x000000`), pending bitmap (`+0x001000`), per-context enable (`+0x002000 + ctx*0x80`), priority threshold (`+0x200000 + ctx*0x1000`), and claim/complete (`+0x200004 + ctx*0x1000`).
- **Level-Triggered Gateway:** `SetIrq(irq, true)` sets `level_words_` and latches `pending_words_` iff unclaimed; `Claim` picks highest priority (`> threshold`, lowest ID tie-break), clears pending, and marks claimed; `Complete` (ignored if disabled for `ctx` per PLIC Spec §8) clears claimed and re-latches pending if `level_words_` remains asserted. `Peek()` returns the highest pending IRQ without mutating state.
- **Configurable Layouts (`PlicContextLayout`):**
  - `SYMMETRIC_MS` (QEMU `virt`, `0x0C00'0000`, `6 MiB`, `95` sources): CPU `h` → `M = 2*h`, `S = 2*h + 1` (`2 * N` contexts).
  - `HART0_M_ONLY` (SiFive FU540, `0x0C00'0000`, `64 MiB`, `53` sources): CPU `0` (E51) → `M = 0` only; CPU `h >= 1` (U54) → `M = 2*h - 1`, `S = 2*h` (`2 * N - 1` contexts).
- **Concurrency:** `Plic::mu_` is a leaf lock; `MeipPending` / `SeipPending` read lock-free atomic flags; `on_irq_wake_` fires outside `Plic::mu_` on `false → true` transitions.

---

## 3. RISC-V AIA (`Smaia`/`Ssaia`, `Aplic`, `Imsic`, `AiaController`)

Enabled on RV64 `virt` via `--aia aplic` (Direct Delivery mode) or `--aia aplic-imsic` (MSI Delivery mode + PCIe MSI-X).

### CPU Interface (`src/core/arch/riscv/aia_interface.hpp`, `csr.{hpp,cpp}`)

- `--aia aplic-imsic` auto-enables `IsaExt::SMAIA` and `IsaExt::SSAIA` and projects `"smaia"`, `"ssaia"` into `/cpus/cpu@h`.
- `CsrBank` implements all 10 AIA CSRs (`mvien`, `mvip`, `miselect`, `mireg`, `mtopei`, `mtopi`, `siselect`, `sireg`, `stopei`, `stopi`). Even `iprio` selectors `0x30..0x3E` return RO-0 (odd selectors trap `IllegalInstruction`); selectors `0x70..0xFF` delegate to Layer 0 `ImsicCsrTarget` (trapping if detached).
- `mtopei`/`stopei` perform atomic `ClaimTopei()` on writes (`csrrw`), non-claiming peek on read-only accesses (`rs1 == x0`), and strictly side-effect-free `DebugRead`/`DebugWrite`.

### `Imsic` (`src/hw/intc/imsic.{hpp,cpp}`)

- **Apertures:** `M-IMSIC` (`0x2400'0000`) and `S-IMSIC` (`0x2800'0000`), `4 KiB` per CPU (`kImsicHartStride = 0x1000`), `kNumIds = 255` (`1..255`, bit 0 hardwired `0`, backed by `4 × uint64_t` `eip`/`eie`).
- **MMIO Doorbells:** `+0x00` `seteipnum_le`, `+0x04` `seteipnum_be` (reads return `0`). `WriteMsi(addr, data)` checks aperture bounds and silently drops out-of-range writes.
- **Indirect CSR Selectors:** `0x70` `eidelivery` (`{0, 1}`), `0x72` `eithreshold` (`& 0xFF`), `0x80..0x86` `eip0,2,4,6` (even `0x88..0xBE` RO-0), `0xC0..0xC6` `eie0,2,4,6` (even `0xC8..0xFE` RO-0). Lowest pending enabled `eiid` (`std::countr_zero`) has highest priority.
- **Concurrency:** Per-file leaf `std::mutex mu` + lock-free `std::atomic<bool> irq_pending`; `on_irq_wake_` runs outside locks.

### `Aplic` & `AiaController` (`src/hw/intc/aplic.{hpp,cpp}`, `aia_controller.{hpp,cpp}`)

- **Dual-Domain Hierarchy:** Root `M-APLIC` (`0x0C00'0000`, `32 KiB`, `96` sources) delegates sources `1..96` to child `S-APLIC` (`0x0D00'0000`, `32 KiB`).
- **Registers:** `domaincfg` (`0x0000`: top byte `0x80`, `IE` bit 8, `DM` bit 2), `sourcecfg[1..96]` (`0x0004..0x0180`: `D` bit 10 delegation, `SM ∈ {0=INACTIVE, 1=DETACHED, 4=EDGE1, 5=EDGE0, 6=LEVEL1, 7=LEVEL0}`), `mmsiaddrcfg/h` & `smsiaddrcfg/h` (`0x1BC0..0x1BCC`: 44-bit Base PPN, `LHXW`/`HHXW`/`LHXS`/`HHXS`, lock bit `L=1`), `setip*`/`in_clrip*`/`setie*`/`clrie*`/`setipnum_{le,be}` (`0x1C00..0x2004`), `genmsi` (`0x3000`), `target[1..96]` (`0x3004..0x3180`), and per-CPU IDC (`0x4000 + 0x20*h`: `idelivery`, `iforce`, `ithreshold`, `topi`, `claimi` with side-effect-free `Peek()`).
- **Direct vs. MSI Delivery:**
  - `--aia aplic` (`DM = 0`): delivers through IDC (`topi`/`claimi`) to CPU `MEIP`/`SEIP`.
  - `--aia aplic-imsic` (`DM = 1`): routes wired IRQs and `genmsi` via `msiaddrcfg` onto `Imsic::WriteMsi`, supporting level-triggered EOI re-delivery via `setipnum_le`. `M-APLIC` publishes S-mode MSI address config via a lock-free `std::atomic<uint64_t>` so `S-APLIC` never locks `M-APLIC`.
- **Lock Order:** Strict one-way `M-Aplic::mu_ → S-Aplic::mu_`, both released **before** invoking `msi_write_sink_` (`Imsic::WriteMsi`) and `on_irq_wake_`.

---

## 4. ARM `GICv3` & `GICv3 ITS` (`src/hw/intc/gicv3.{hpp,cpp}`, `gicv3_its.{hpp,cpp}`)

### `Gicv3` (`GICD`, `GICR`, `ICC_*_EL1` & LPIs)

Single-lock (`mutable std::mutex mu_`) Non-Secure Group 1 controller (`DS = 1`, `ARE_NS = 1`) implementing `PlatformIrqController` and exposing `GicdView`, `GicrView`, `GitsView`, and per-CPU `A64GicSysRegTarget`:

- **INTID Space:** `0..15` SGI, `16..31` PPI (per-CPU), `32..255` SPI (shared), `8192..65535` Physical LPI (`kFirstLpi = 8192`, `kSpuriousIntid = 1023`).
- **`GICD` (`0x0800'0000`, `64 KiB`):** `GICD_CTLR` (`EnableGrp1`, `ARE_NS=1`, `DS=1`, `RWP=0`), `GICD_TYPER` (`ITLinesNumber=7`, `IDbits=15`, `LPIS=1` bit 17, `SecurityExtn=0`), `GICD_IIDR = 0x0001'043B`, `IGROUPR`, `IS/ICENABLER`, `IS/ICPENDR`, `IS/ICACTIVER`, `IPRIORITYR` (1/2/4-byte, `[7:4]`), `ICFGR`, `IROUTER<32..255>` (64-bit, `Aff0[7:0]`, `IRM` bit 31 → CPU 0), `PIDR2 = 0x3B` (`ArchRev = 3`).
- **`GICR` (`0x080A'0000`, `128 KiB/CPU`):**
  - *RD_base (`+0x00000`):* `GICR_CTLR` (bit 0 `EnableLPIs`), `GICR_IIDR`, `GICR_TYPER` (`PLPIS=1`, `Last` bit 4, `Processor_Number = c` `[23:8]`, `Aff0 = c` `[39:32]`), `GICR_WAKER` (`ProcessorSleep` → `ChildrenAsleep`), `SETLPIR`/`CLRLPIR`, `PROPBASER` (`id_bits = (val & 0x1F) + 1`), `PENDBASER` (clears `PTZ` bit 62 on readback), `INVLPIR`, `INVALLR`, `PIDR2 = 0x3B`.
  - *SGI_base (`+0x10000`):* `IGROUPR0`, `IS/ICENABLER0`, `IS/ICPENDR0`, `IS/ICACTIVER0`, `IPRIORITYR0..7`, `ICFGR0` (`0xAAAA'AAAA` edge), `ICFGR1` (PPIs, default level).
- **Per-CPU `ICC_*_EL1` System Registers:** `ICC_SRE_EL1` (`0x7`), `ICC_PMR_EL1`, `ICC_BPR0/1_EL1` (default `3`), `ICC_CTLR_EL1` (`EOImode` bit 1; `(7<<8)|(7<<11)|eoi_mode`), `ICC_IGRPEN1_EL1` (bit 0), `ICC_IGRPEN0_EL1` (RAZ/WI), `ICC_IAR1_EL1`, `ICC_EOIR1_EL1`, `ICC_DIR_EL1`, `ICC_HPPIR1_EL1`, `ICC_RPR_EL1`, `ICC_AP1R0..3_EL1`, and `ICC_SGI1R_EL1` (`INTID[27:24]`, `IRM[40]`, `Aff1[23:16]`, `TargetList[15:0]`).
- **Live Timer PPI Sync & Lock-Free Poll:** `irq_pending_[kMaxCpus]` and `wake_pending_[kMaxCpus]` are `std::atomic<bool>`. Before `ICC_IAR1_EL1`, `ICC_EOIR1_EL1`, and `ICC_HPPIR1_EL1`, `Gicv3` invokes per-CPU `timer_poll_cb_` **outside** `mu_` to refresh PPI `27` (vtimer) and PPI `30` (ptimer), preventing stale timer IRQ storms.
- **Physical LPI Lifecycle:** Sparse `std::unordered_map<uint32_t, LpiEntry>{pending, enabled, prio=0xA0}` per CPU. Config bytes are read lock-free via `AddressSpace::DramHostPtr()` at `(propbaser & kPropAddrMask) + (intid - 8192)` (`enabled = byte & 1`, `prio = byte & 0xFC`). On `ICC_IAR1_EL1`, LPIs (`>= 8192`) clear `pending` immediately with **no Active state** (still pushing priority onto `active_prio_stack_[32]`, dropped by `EOIR1`; `DIR` is a no-op).

### `Gicv3Its` (`src/hw/intc/gicv3_its.{hpp,cpp}`)

Owned by `Gicv3` at `0x0808'0000` (`128 KiB`, `GITS_TRANSLATER` at `+0x10040`). Holds **no mutex** of its own — all `*Locked` methods execute under `Gicv3::mu_`, reading the guest DRAM command queue lock-free via `DramHostPtr()`.

- **Registers (64-bit & split 32-bit safe):**
  - `0x0000` `GITS_CTLR`: bit 0 `Enabled`, bit 31 `Quiescent = (!enabled || creadr == cwriter)`; `0 → 1` drains queued commands.
  - `0x0004` `GITS_IIDR = 0x0001'043B`; `0xFFE8` `GITS_PIDR2 = 0x3B`.
  - `0x0008` `GITS_TYPER`: `Physical = 1` (bit 0), `ITT_entry_size = 7` (`[7:4]`, 8 B), `ID_bits = 15` (`[12:8]`), `Devbits = 15` (`[17:13]`), `PTA = 0` (bit 19: target = `Processor_Number`), `CIDbits = 15` (`[35:32]`), `CIL = 1` (bit 36, 16-bit Collection IDs).
  - `0x0080` `GITS_CBASER`: base `bits[51:12]`, size `(bits[7:0] + 1) * 4096`, `Valid` (bit 63); writes reset `creadr_ = 0`.
  - `0x0088` `GITS_CWRITER` (`bits[19:5] << 5`, drains synchronously up to `kMaxCommandsPerDrain = 4096` on low-word/64-bit write when enabled); `0x0090` `GITS_CREADR` (`Stalled = 0`).
  - `0x0100..0x0138` `GITS_BASER0..7`: `BASER0` = Devices (Type `1`, 8 B), `BASER1` = Collections (Type `4`, 8 B), `BASER2..7` = RAZ/WI.
  - `0x10040` `GITS_TRANSLATER` (WO; PCIe MSI-X arrives via `Gicv3::WriteMsi(addr, data, requester_id)` where `requester_id = slot << 3`).
- **All 12 Supported 32-Byte ITS Commands (`dw0 & 0xFF`):**

| Opcode | Command | Behavior |
|---:|---|---|
| `0x01` | `MOVI` | Migrate `(dev_id, event_id)` to a new `icid`, transferring pending state |
| `0x03` | `INT` | Assert mapped `(dev_id, event_id)` physical LPI |
| `0x04` | `CLEAR` | Clear pending bit for mapped `(dev_id, event_id)` |
| `0x05` | `SYNC` | Synchronization barrier (no-op; command queue drain is synchronous) |
| `0x08` | `MAPD` | Map or unmap `dev_id = dw0 >> 32` (`valid = dw2 >> 63`; unmap clears ITT entries) |
| `0x09` | `MAPC` | Map or unmap `icid = dw2 & 0xFFFF` → `target_cpu = (dw2 >> 16) & 0xFFFF` (`PTA = 0`) |
| `0x0A` | `MAPTI` | Map `(dev_id, event_id)` → `{pintid = dw1 >> 32, icid = dw2 & 0xFFFF}` & cache `PROPBASER` config |
| `0x0B` | `MAPI` | Same as `MAPTI` with `pintid = event_id` |
| `0x0C` | `INV` | Refresh `PROPBASER` `{enabled, prio}` for `(dev_id, event_id)` |
| `0x0D` | `INVALL` | Refresh `PROPBASER` for all LPIs targeting `collections_[icid]` |
| `0x0E` | `MOVALL` | Migrate all LPIs from `rd1 = (dw2 >> 16) & 0xFFFF` to `rd2 = (dw3 >> 16) & 0xFFFF` |
| `0x0F` | `DISCARD` | Remove `(dev_id, event_id)` from ITT and clear pending |

---

## 5. In-Kernel Hypervisor GIC Bridge (`HypervisorIrqController`)

Under `--exec hvf` and `--exec kvm`, `ArmVirtBoard` binds all platform peripherals and `VirtioBoardHost` onto `HypervisorIrqController` (`src/machine/accel/hypervisor_irq_controller.{hpp,cpp}`) instead of userspace `Gicv3`:

- **Apple Silicon HVF (`HypervisorMsiKind::GICV2M`):** `GICD` `0x0800'0000` (`64 KiB`), `GICv2m` `0x0802'0000` (`64 KiB`, SPIs `128..255`), `GICR` `0x0C00'0000` (`32 MiB`). `SetIrq` → `hv_gic_set_spi`; `WriteMsi` validates `addr == 0x0802'0040` (`GICM_SET_SPI_NSR`) and calls `hv_gic_send_msi`.
- **Linux ARM64 KVM (`HypervisorMsiKind::ITS`):** `GICD` `0x0800'0000` (`64 KiB`), `GITS` `0x0808'0000` (`128 KiB`), `GICR` `0x080A'0000` (`num_cpus * 128 KiB`). `SetIrq` → `KVM_IRQ_LINE`; `WriteMsi` validates `addr == 0x0809'0040` (`GITS_TRANSLATER`) and calls `KVM_SIGNAL_MSI` (`KVM_MSI_VALID_DEVID`, silently ignoring `EBUSY` before `GITS_CTLR.Enabled`).

See [docs/virtualization.md](virtualization.md) for full HVF and KVM lifecycle details.
