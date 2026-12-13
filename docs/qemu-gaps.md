# Gaps vs. QEMU (`qemu-system-riscv64`)

Living gap tracker comparing `prism-rv` against `qemu-system-riscv64` across performance, ISA/architecture, devices/platform, and host verification. Updated in place as gaps are closed.

---

## 1. Performance Gaps

**Reference Snapshot:** `c2d315f` (2026-12-13, macOS Apple Silicon ARM64, `Release` `-O2`, default `--isa rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt` with `Sv57` + 16-region `PMP` + async `VirtIO-blk`/`VirtIO-fs`, `--virtio-transport pci --console uart --net none`) vs. `qemu-system-riscv64 11.1.4` (TCG / MTTCG) on OpenSBI + Linux 6.12.120 LTS + Alpine/BusyBox + ext4 `VirtIO-blk` (`256 MiB` RAM, 5-run median via `scripts/linux.py bench --runs 5`).

### Open Minor Performance Gaps (Apple Silicon ARM64 vs. QEMU 11.1.4)

- None currently tracked — all 5 Linux benchmark workloads are at parity with or faster than `qemu-system-riscv64 11.1.4` (`0.71×`–`1.05×`).

### Recently Closed Performance Gaps

- **P2 (`10× e2fsck + mount + umount`, `1.17×` → `1.05×`, Closed in `ede34ec`..`c2d315f`):**
  - Replaced per-request `std::function` / `std::vector` heap allocations in `AsyncIoPool`, `VirtioAsyncDispatcher`, and `VirtioBlkBackend` with a zero-dependency move-only `AsyncTask` (256-byte inline SBO + heap overflow) and a compact union `AsyncBlkJob` (4 inline scatter-gather segments + reused `VirtqChain` scratch buffer), eliminating heap churn on every async 4 KiB block request (`c2d315f`).
  - Short-circuited armed-disabled `Clint::MtipPending()` (`mtimecmp == UINT64_MAX`) / `CsrFile::EffectiveMip()` (`stimecmp == UINT64_MAX`) and deduplicated double `EffectiveMip()` reads in `CheckPendingInterrupt` / `HandleWfiIdle`, avoiding redundant `steady_clock::now()` calls on timer-idle harts (`c2d315f`).
  - Combined with the MMU/JIT fast paths below, `10× e2fsck + mount + umount` dropped from `0.414 s` (`1.17×`) to **`0.378 s`** vs. QEMU's `0.361 s` (**`1.05×`**, within `17 ms`).
- **P3 (`200× /bin/true` `1.16×` → `1.01×` & `--smp 3` Linux cold boot `1.10×` → `0.96×`, Closed in `ede34ec`..`e61c810`):**
  - **SoftTLB `PTE.G` preservation, multi-tag install & fetch/atomic fast paths (`ede34ec`):** Tracked per-slot global (`PTE.G`, including non-leaf propagation per Priv Spec §4.3.1.1) and superpage bitsets in `SoftTlb` (preserving 32-byte `SoftTlbEntry`), hoisted `HasActivePmp()` out of the 5-level `Sv57` walker loop with relaxed DRAM PTE loads, installed all ready `R|W|X` tags on a single walk (with `MPRV` privilege guards and Dekker code-page checks), and wired `ResolveTbFrontend` and `HelperAmo`/`HelperLr`/`HelperSc` through `SoftTlb` fast translation.
  - **Surgical `LocalVaddrCache` invalidation & per-privilege unchaining (`e61c810`):** Split same-mode `csrw satp` (`csr_change::kSatpSwitch`) from mode transitions so global kernel mappings survive context switches, added a per-bank 4096-bit 2-hash executable-page Bloom filter plus ASID-scoped (`rs2 != 0`) `sfence.vma` filtering (`FlushVaddrPage`), and partitioned `PhysTbIndex` cross-page links by privilege bank (`UnchainCrossPagePriv`) so user-mode context switches never unchain supervisor kernel TBs.
  - `200× /bin/true` dropped from `0.416 s` (`1.16×`) to **`0.381 s`** vs. QEMU's `0.379 s` (**`1.01×`**, parity within `2 ms`), and `--smp 3` Linux cold boot dropped from `0.772 s` (`1.10×`) to **`0.702 s`** vs. QEMU's `0.734 s` (**`0.96×`**, faster than QEMU).
- **P1 (`--smp 3` Linux cold boot, `1.25×` → `1.01×` on `Sv39`, Closed):**
  - `SmpCoordinator::HandleWfiIdle` honors each hart's own pending `MTIP`/`Sstc` `STIP` deadline instead of sleeping a flat `2 ms` when sibling harts are active (`f23e767`).
  - `--smp > 1` shares a `64 MiB` `CodeCache` and physical TB pool (`SharedTbStore`) with lock-free parallel `CompileToBuffer`, hart-private 3-bank `LocalVaddrCache`, atomic `SAME_PAGE` direct chaining (ARM64 `B` & 4-byte-aligned `x86_64` `jmp+1` `disp32`), lock-free unchainable-edge filtering, and a deadlock-free safepoint flush barrier (`6471c5c`..`af6f1ce`). `boot3 --stats` dropped `tbs_compiled` from `139,439` → **`71,443`** (**−48.8%**, matching `--smp 1`'s `71,334`).

### Current Benchmark Snapshot (Regression Guardrails)

| Workload | `prism-rv` | `QEMU 11.1.4` | Ratio (`prism/qemu`) |
|---|---:|---:|---:|
| `compute_bench` (4.16B insns, `af6f1ce`) | **1.000 s** (4,161 MIPS) | 1.483 s (2,805 MIPS) | **0.67×** (1.48× faster) |
| `xv6` `usertests -q` (`--smp 1`, `af6f1ce`) | **14.740 s** (1,994 MIPS) | 43.805 s | **0.34×** (2.97× faster) |
| `xv6` `usertests -q` (`--smp 3`, `af6f1ce`) | **13.879 s** (2,287 MIPS) | 42.881 s | **0.32×** (3.09× faster) |
| `sha256sum 64 MiB` (`--smp 1`) | **0.777 s** (0.773–0.824 s) | 1.094 s (1.086–1.116 s) | **0.71×** (1.41× faster) |
| Linux cold boot (`--smp 1`) | **0.651 s** (0.645–0.657 s) | 0.720 s (0.715–0.740 s) | **0.90×** (1.11× faster) |
| Linux cold boot (`--smp 3`) | **0.702 s** (0.693–0.708 s) | 0.734 s (0.724–0.739 s) | **0.96×** (1.05× faster) |
| `200× /bin/true` (`--smp 1`) | **0.381 s** (0.369–0.398 s) | 0.379 s (0.355–0.398 s) | **1.01×** (Parity) |
| `10× e2fsck + mount + umount` (`--smp 1`) | **0.378 s** (0.365–0.400 s) | 0.361 s (0.352–0.378 s) | **1.05×** (Near-parity) |

---

## 2. ISA & Architectural Gaps

- [x] **MMU modes & extensions beyond Sv39 (`Sv48` / `Sv57` / `Svpbmt` / `Svnapot`):** 4-level `Sv48` (512 GiB superpages) and 5-level `Sv57` (256 TiB superpages) virtual memory with canonical VA checks, hardware `A`/`D` updates, `satp.MODE` WARL support, `Svpbmt` (`menvcfg.PBMTE` + leaf `PTE[62:61]`), `Svnapot` (64 KiB contiguous level-0 leaf `PTE[63]` + 16-slot `sfence.vma` invalidation), and FDT `mmu-type = "riscv,sv57"`.
- [x] **Hardware Physical Memory Protection (PMP):** 16-region RV64 PMP enforcement (`pmpcfg0`/`pmpcfg2`, `pmpaddr0..15`, `OFF`/`TOR`/`NA4`/`NAPOT`, `L`-bit locking, `R=0 && W=1` WARL legalization, QEMU 0-rule passthrough with strict default-deny once active) with `TlbBank::MACHINE` isolation, zero-overhead 4 KiB page-uniformity `SoftTlb` gating, sub-page data & executable PMP slow-path fallback, and implicit PTE read/write PMP validation.
- [x] **Bit-manipulation extensions:** `Zba` / `Zbb` / `Zbc` / `Zbs` (all 43 ratified RV64 instructions, `B` shorthand / `misa.B`, and native ARM64 / `x86_64` lowering with shifted-add fusion, hardware `pmull`/`pclmulqdq`/`bmi1`/`lzcnt`/`popcnt` probing, and inline fallbacks).
- [x] **Conditional & Cache-Block extensions (`Zicond` / `Zicboz` / `Zicbom`):** `czero.eqz`/`czero.nez` (native ARM64 `cmp+csel` & `x86_64` `test+cmov`), `cbo.zero` (64B cache block, `TbSpecFlags` Bit 6 specialization, inline SoftTLB fast path with 4× `stp xzr, xzr` / 4× `movups xmm0` + `MemSlowStub` fallback), `cbo.clean`/`flush`/`inval`, `menvcfg`/`senvcfg` `CBZE`/`CBCFE`/`CBIE` privilege gating, and FDT 64B block-size properties (default `--isa rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`).
- [x] **Debug Triggers (`Sdtrig`):** 4 per-hart `mcontrol6` (`type=6`) hardware triggers (`tselect`/`tdata1`/`tdata2`/`tdata3`/`tinfo`) supporting exact (`match=0`) and NAPOT (`match=1`) address ranges, `m`/`s`/`u` privilege filtering (`MPRV`/`MPP` for data triggers), `execute`/`load`/`store`, `timing=0`/`action=0` Breakpoint Exception (`cause=3`) with `MIE`/`SIE` trap-handler re-entrancy gating, `hit0` latching, page-gated zero-overhead `SoftTlb` + slow-path interception (`LOAD`/`STORE`/`LR`/`SC`/`AMO`/`cbo.zero`), and SMP per-hart isolation across JIT and IR.

---

## 3. Devices, VirtIO & Debugging Gaps

- [x] **Core Linux VM Peripherals:** `goldfish-rtc`, `virtio-rng`, `virtio-console` (+ `SIGWINCH` resize), `virtio-net` (rootless `libslirp` user-mode NAT + `hostfwd`), and `virtio-fs` (embedded sandboxed FUSE v7.31 server, up to 4 `--share` mounts in Slots `4..7`).
- [x] **Async `VirtIO-blk` / `VirtIO-fs` I/O Worker Pool:** Shared bounded multi-worker `AsyncIoPool` (`2..4` workers, `2048`-slot FIFO queue with two-step `TryReserve`/`SubmitReserved` backpressure and capacity watchers) backs both `VirtioBlkBackend` (stateless POSIX `pread`/`pwrite`/`fsync` + `VIRTIO_BLK_T_FLUSH` write-sequence barrier) and `VirtioFsBackend` (internally thread-safe `FuseServer` with lock-free concurrent `READ`/`WRITE`/`FSYNC` via `std::shared_ptr<OwnedFd>`), paired with a deadlock-free VirtIO 1.2 §4.2.2.1 two-phase reset/drain gate (`VirtioMmioDevice::ResetAndDrain`), headless `WFI` in-flight wake tracking, and safe `Machine` drain/shutdown teardown.
- [ ] **Advanced `VirtIO-fs` features:** DAX windows (`FUSE_SETUPMAPPING`) and multi-queue `virtio-fs` sharding (`num_request_queues > 1`).
- [x] **PCIe ECAM Bus & VirtIO-PCI Modern 1.2:** Standalone Layer 1 `src/pci/` (`PciDevice` Type 0 config/BAR/capability engine + `PciHostBridge` ECAM `0x3000_0000`, 32-bit/64-bit dynamic BAR routing, shared INTx swizzle onto PLIC IRQs `32..35`), unified transport-agnostic `VirtioTransport` core, thin `VirtioPciDevice` (§4.1 Modern) and `VirtioMmioDevice` (§4.2) adapters, QEMU-compatible `/soc/pci@30000000` FDT node, and `--virtio-transport pci|mmio` (default `pci`, lifting VirtIO-fs shares up to 16).
- [x] **Graphical Display & Interactive Input (`VirtIO-GPU 2D` + `VirtIO-Input` + Built-in VNC):** VirtIO 1.2 §5.7 2D GPU (`DeviceID 16`, `/dev/dri/card0` + `/dev/fb0` DRM fbdev console, all 8 32-bpp pixel formats, scatter-gather backing DMA), VirtIO 1.2 §5.8 Input (`DeviceID 18`, keyboard + absolute `0..32767` tablet), and a zero-external-dependency Layer 3 RFC 6143 (RFB 3.8) `VncServer` running on `IoEventLoop` (`--vnc <port|host:port>[,password=<pwd>]`, `--display <WxH>`, `VncAuth` DES + Hextile compression), verified end-to-end with Alpine Linux 6.12 DRM KMS Xorg/JWM desktop & evdev.
- [x] **Audio Playback (`VirtIO-snd` + Native CoreAudio / Paced Null / WAV):** VirtIO 1.2 §5.14 Sound Device (`DeviceID 25`, PCI `0x1AF4:0x1059` class `0x040100`, stereo playback `S16_LE`/`S32_LE`/`FLOAT_LE` at `8–48 kHz`) and zero-external-dependency Layer 3 `HostAudioBackend` (macOS `AudioToolbox` `AudioQueue`, `IoEventLoop`-paced `null`, and `wav:<path>` RIFF capture, `--audio`), verified end-to-end with Alpine Linux 6.12 ALSA `virtio_snd` + `speaker-test` 440 Hz sine playback and warm reboot.
- [x] **MSI-X & RISC-V AIA (`Smaia`/`Ssaia`, `APLIC`, `IMSIC`):** QEMU `virt`-compatible `--aia <none|aplic|aplic-imsic>` (default `none`) behind `PlatformIrqController` (`Plic` vs. composite `AiaController` owning M/S `Aplic` Direct & MSI modes and per-hart M/S `Imsic` with 255 interrupt identities), `Smaia`/`Ssaia` CPU CSRs (`mvien`/`mvip`/`miselect`/`mireg`/`mtopi`/`mtopei`/`siselect`/`sireg`/`stopi`/`stopei` with atomic claim), generic PCIe MSI-X (`cap_id = 0x11`) with Table/PBA masking, and per-queue `VirtioPciDevice` BAR2 MSI-X delivery verified end-to-end on Alpine Linux 6.12 SMP (`APLIC-MSI-`, `PCI-MSIX-`, per-queue `virtio*-req.0`, and warm reboot).
- [x] **Multi-hart GDB debugging & Hardware Watchpoints:** QEMU-compatible all-stop multi-hart RSP (`qfThreadInfo`/`qsThreadInfo`, `qC`, `T<tid>`, `qThreadExtraInfo`, `Hg`/`Hc`, multi-clause `vCont`, thread-tagged stop replies) plus host hardware watchpoints (`Z2` write / `Z3` read / `Z4` access with `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;` pre-access stops, `lr`/`sc` reservation preservation, watchpoint step-over IRQ suppression, and co-located breakpoint/watchpoint handoff) unified with `SmpCoordinator::RunAtSafepoint`, zero-overhead page-gated `SoftTlb` interception, and race-free abrupt-disconnect safepoint cleanup across JIT (`SharedTbStore`) and IR interpreter.
- [x] **Multi-Board `PlatformBoard` Architecture & SiFive HiFive Unleashed (`--machine virt|sifive_u`):** Decoupled Layer 0 `platform_config`/`virt_map`/`sifive_u_map`, board-agnostic `BootLoader` + per-board `BuildVirtFdt`/`BuildSifiveUFdt`, polymorphic `PlatformBoard` + `BoardFactory`, heterogeneous per-hart ISA/GDB/`SharedTbStore` (`TbSpecFlags::isa_profile`, `IsaConfig::MaxSatpMode`), and complete FU540-C000 SoC parity (`SifiveUart` UART0/1, `SifivePrci`, `SifiveGpio` active-low pin 10 reset / pin 11 poweroff, `SifiveOtp`, `SifiveCCache`, `SifiveLimSram` 1.875 MiB L2 LIM, `SifivePwm` PWM0/1, `SifivePdma` 4-channel DMA, `SifiveQspi` QSPI0 + 32 MiB JEDEC/SFDP `SpiNorFlash` `/proc/mtd` & QSPI2 + `SdSpiCard` `/dev/mmcblk0`, `CadenceGem` + Clause-22 Gigabit PHY + `SifiveGemGxl` `eth0` via `libslirp`, asymmetric 53-source `Plic`, 1 MHz `Clint`), verified end-to-end across 14/14 Linux 6.12 system tests (Alpine `virt` + Debian `sifive_u`).
