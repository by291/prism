# `prism` System Architecture, Lifecycle & Build Infrastructure

This document describes the module layering, machine lifecycle, host I/O integration, firmware boot ABI, warm reboot flow, and build infrastructure of `prism`.

---

## 1. Strict 6-Module / 4-Layer Architecture & Header Hygiene

`prism` organizes `src/` into **6 cohesive domain modules** (mapped 1:1 to 6 CMake static libraries across 4 library layers + the thin CLI entrypoint) so lower layers remain independently testable, fast to compile, easy to navigate, and free of circular dependencies or leaking third-party headers.

```mermaid
flowchart TD
    L4["Layer 4 (CLI): src/main.cpp -> prism (--arch riscv64|aarch64 --exec jit|ir-interp|hvf|kvm)"]
    L3["Layer 3: machine -> prism_machine<br/>(Machine, PlatformBoard, BoardFactory, ArchCpu, CpuContext, ExecutionEngine, SmpCoordinator, HostConsole, GdbSessionController, accel/, boot/, arch/{riscv,aarch64}/, boards/{virt,sifive_u,arm_virt}/)"]
    L2["Layer 2: hw -> prism_hw<br/>(intc/{clint,plic,aplic,imsic,gicv3*}, pci/, virtio/, sifive/, misc/{uart,pl011,goldfish,pl031})"]
    L1J["Layer 1: jit -> prism_jit<br/>(ir/, frontend/{riscv,aarch64}/, backend/{arm64,x86_64}/)"]
    L1H["Layer 1: host -> prism_host<br/>(io/, fs/, net/, display/, audio/, virt/{hvf,kvm}/)"]
    L1D["Layer 1: debug -> prism_debug<br/>(Capstone disassembler, arch-neutral GDB RSP stub & RV64/AArch64 XML)"]
    L0["Layer 0: core -> prism_core<br/>(GuestArch & base contracts, cpu/, mmu/ + THP DRAM, arch/{riscv,aarch64}/)"]

    L4 --> L3
    L4 --> L1H
    L3 --> L2
    L3 --> L1J
    L3 --> L1H
    L3 --> L1D
    L3 --> L0
    L2 --> L1H
    L2 --> L0
    L1J --> L0
    L1H --> L0
    L1D --> L0
```

### Automated Enforcement (`scripts/check_include_dag.py`)

Run `python3 scripts/check_include_dag.py --verbose` locally to verify architectural invariants. The script strips comments and raw string literals, resolves both `"<dir>/..."` and relative `"../<dir>/..."` includes, and enforces four invariants:

1. **Explicit Top-Level Module Allowlist (`ALLOWED_EDGES`):** Every top-level directory under `src/` must be registered; unregistered directories fail the gate.
   - **Layer 0:** `core -> {}` (root base contracts `GuestArch`, `AiaMode`, `kMaxCpus`, `Status`, `MmioDevice`, `host_entropy`, `stats.hpp`; arch-neutral `cpu/` `CpuState`, `TrapCause`, `Watchpoint`, `JitSlowPathHelpers`; arch-neutral `mmu/` `AddressSpace`/`SoftTlb`; isolated `arch/<arch>/` plugins such as `arch/riscv/`).
   - **Layer 1:** `debug -> {core}`, `host -> {core}`, `jit -> {core}`.
   - **Layer 2:** `hw -> {core, host}`.
   - **Layer 3:** `machine -> {core, debug, host, hw, jit}`.
   - **Layer 4:** `. (src/main.cpp) -> {core, host, machine}`.
2. **Intra-Module Layering & Multi-Arch Isolation Gates (prevents internal rot inside consolidated libraries):**
   - **`core/`:** root base -> `cpu/` -> `mmu/` -> `arch/<arch>/` (strictly one-way); generic `core/` never includes `core/arch/*`, and sibling `core/arch/<arch>/` trees never include each other.
   - **`jit/`:** `ir/` <- `frontend/<arch>/` and `ir/` <- `backend/` (`frontend/` and `backend/` stay disjoint); `jit/ir/` and `jit/backend/` never include `core/arch/*`, and sibling `jit/frontend/<arch>/` trees stay isolated.
   - **`debug/`:** arch-neutral `disassembler.*`, `gdb_rsp.*`, `gdb_stub.*`, and `gdb_target.hpp` never include `core/arch/*` (only `gdb_target_xml.*` may).
   - **`hw/` -> `host/` contract boundary:** `hw/` may only include `host/fs/*` and the three pure abstract contracts (`host/audio/audio_backend.hpp`, `host/display/display_backend.hpp`, `host/net/net_backend.hpp`); concrete host implementations (`host/io/*`, `user_net_backend.hpp`, `vnc_*.hpp`, `host_audio_backend.hpp`) are forbidden.
   - **`machine/` multi-arch & board isolation:** generic `machine/*.{hpp,cpp}` (excluding `board_factory.cpp`) and `machine/boot/*` never include `core/arch/*`, `jit/frontend/*`, `hw/intc/*`, `machine/arch/*`, or `machine/boards/*`; sibling `machine/arch/<arch>/` and `machine/boards/<board>/` trees never include each other.
3. **Kahn's Topological Sort Acyclicity Gate:** Verifies both the declared policy and the live include graph are strictly acyclic.
4. **Third-Party & OS Header Hygiene:**
   - **Forbidden in all `src/**/*.hpp` headers:** `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`, `linux/kvm.h`, `asm/kvm.h`, and any `spdlog/*`, `AudioToolbox/*`, or `Hypervisor/*` header. C/OS/logging/hypervisor libraries stay strictly inside `.cpp` translation units behind pImpl or opaque contracts.
   - **`asmjit` containment:** Forbidden outside `src/jit/backend/`; inside `src/jit/backend/`, permitted only in `.cpp` files and four internal emitter/trampoline headers (`jit/backend/jit_abi_offsets.hpp`, `jit/backend/trampoline_common.hpp`, `jit/backend/arm64/arm64_emitter.hpp`, `jit/backend/x86_64/x86_64_emitter.hpp`).

### CMake Visibility Discipline

- `prism_core` exports `PUBLIC fmt::fmt` and `Threads::Threads` only (`berkeley-softfloat-riscv::softfloat` is `PRIVATE` on `prism_core`; `spdlog::spdlog` is `PRIVATE` solely on `prism_debug` and `prism_machine`).
- `asmjit::asmjit` is linked `PRIVATE` on `prism_jit` (and explicitly only on `prism_jit_tests`).
- `prism_host` keeps `prism_libuv`, `PkgConfig::SLIRP`, macOS `AudioToolbox`, and macOS `Hypervisor.framework` (`PRISM_ENABLE_HVF`) strictly `PRIVATE`; Linux `/dev/kvm` (`PRISM_ENABLE_KVM`) requires no extra external libraries.
- `prism_machine` exports a minimal `PUBLIC` link surface (`prism_core`, `prism_host`) while encapsulating `prism_jit`, `prism_hw`, `prism_debug`, `elfio::elfio`, `prism_libfdt`, and `spdlog::spdlog` privately.
- Pure architectural `csr_change::*` flags live in `core/arch/riscv/csr.hpp` and are translated into micro-architectural SoftTLB/TB actions in `ApplyCsrChanges()` (`src/core/arch/riscv/runtime_helpers.cpp`).

---

## 2. `Machine` Orchestration, Configuration & Teardown

### Component Decomposition (`src/machine/`)

`Machine` (`src/machine/machine.{hpp,cpp}`) is a thin, arch-neutral top-level orchestrator (`kDramBase = 0x8000'0000`, `kMaxCpus = 8`, `kSmpCodeCacheBytes = 64 MiB`) that forward-declares all internal subsystems in `machine.hpp` so `src/main.cpp` incurs zero transitive header dependencies on peripherals or JIT backends. It composes:

- **`PlatformBoard` & `BoardFactory`** (`platform_board.hpp`, `board_factory.{hpp,cpp}`): Arch-neutral polymorphic hardware board contract, `(GuestArch, BoardKind)` factory routing, centralized CPU defaults (`DefaultCpuCountForBoard`), and early CLI validation (`ValidateBoardConfig` runs before creating host sockets/VNC/audio backends). Exposes `Arch()`, `CpuCount()`, `CpuIsaProfile(cpu_id)` (packed into `TbKey::flags` so heterogeneous SMP CPUs share `SharedTbStore` safely), `PrimaryAppCpuId()`, `PrimaryConsole()` (`ConsoleDevice*`), `CreateArchCpu(...)`, `SyncCpuIrqLines(...)`, board timer/lock-free WFI wake contracts (`TimerNow`, `TimerFreqHz`, `TimerIsWallClock`, `AdvanceTimerTicks`, `AdvanceTimerTo`, `CpuTimerCompare`, `HasPendingWfiIrq`), `AttachEventLoop`/`DetachEventLoop`, and `BindHostBackends(NetBackend*, DisplaySink*)`.
- **`VirtBoard`** (`boards/virt/virt_board.{hpp,cpp}`, `boards/virt/virt_map.hpp`, `boards/virt/virt_fdt.{hpp,cpp}`): Self-contained `PlatformBoard` for QEMU `virt` (`--arch riscv64 --machine virt`). Owns `AddressSpace`, `Clint` (10 MHz), a polymorphic `PlatformIrqController` (`Plic` for `--aia none`, or `AiaController` owning dual-domain M/S `Aplic` + optional M/S `Imsic` for `--aia aplic|aplic-imsic`), `SifiveTest`, `GoldfishRtc`, `Uart16550`, `std::unique_ptr<AsyncIoPool>`, `std::unique_ptr<PciHostBridge>` (with both legacy INTx and posted MSI-X sinks), optional `VirtioMmioDevice` slots, and a unified non-owning `VirtioTransport*` registry (out-of-line `~VirtBoard()` keeps VirtIO/PCI headers out of `virt_board.hpp`).
- **`SifiveUBoard`** (`boards/sifive_u/sifive_u_board.{hpp,cpp}`, `boards/sifive_u/sifive_u_map.hpp`, `boards/sifive_u/sifive_u_fdt.{hpp,cpp}`): Self-contained `PlatformBoard` for SiFive HiFive Unleashed / FU540-C000 (`--arch riscv64 --machine sifive_u`, `2..5` CPUs). Owns heterogeneous `e51_isa_` (`rv64imac`, M-only, `MaxSatpMode = 0`, `isa_profile = 0`) and `u54_isa_` (`Sv39` ceiling `8`, `isa_profile = 1`), 1 MHz `Clint`, 53-source asymmetric `Plic` (`HART0_M_ONLY`), `SifiveCCache`, 1.875 MiB `SifiveLimSram`, `SifivePrci`, `SifiveUart` UART0/UART1, `SifivePwm` PWM0/PWM1, `SifivePdma`, `SifiveQspi` QSPI0 (`SpiNorFlash`) & QSPI2 (`SdSpiCard` wired to `--drive`), `CadenceGem` + `SifiveGemGxl` (wired to `NetBackend` / `--net user` & `--hostfwd`), `SifiveGpio` (pin 10 reset + pin 11 poweroff with external pull-ups), and `SifiveOtp`. Pins OpenSBI `FwDynamicInfo::boot_hart = 1` and synthesizes its DTB via `BuildSifiveUFdt`.
- **`ArmVirtBoard`** (`boards/arm_virt/arm_virt_board.{hpp,cpp}`, `boards/arm_virt/arm_virt_map.hpp`, `boards/arm_virt/arm_virt_fdt.{hpp,cpp}`, `boards/arm_virt/arm_psci.{hpp,cpp}`): Self-contained `PlatformBoard` for QEMU `virt` ARM64 (`--arch aarch64 --machine virt`, `1..8` CPUs). Owns `AddressSpace` (`kDramBase = 0x4000'0000`), `ArmSystemCounter` (62.5 MHz), `Gicv3` + `Gicv3Its` (or binds to an external `HypervisorIrqController` for in-kernel HVF `hv_gic` GICv2m or KVM `VGIC_V3 + VGIC_ITS`), `Pl011` (`ttyAMA0`), `Pl031` RTC, `ArmPsciController` (PSCI 1.1 / SMCCC 1.1), and the shared `VirtioBoardHost`.
- **`AccelExecutionEngine` & `HypervisorIrqController`** (`src/machine/accel/`, backed by `src/host/virt/{hvf,kvm}/`): Unified hardware-accelerated `ExecutionEngine` and `PlatformIrqController` bridging native macOS HVF and Linux ARM64 KVM vCPUs cleanly to `AddressSpace` MMIO, `SmpCoordinator` safepoints, in-kernel or userspace PSCI, warm reboot (`ResetVm()`), and all-stop multi-CPU GDB hardware debugging.
- **`ArchCpu` & `CpuContext`** (`arch_cpu.hpp`, `cpu_context.{hpp,cpp}`, `arch/{riscv,aarch64}/`): One individually heap-allocated, cache-line-aligned (`alignas(64) CpuState cpu`) `CpuContext` per guest CPU owning private `SoftTlb`, `ExecStats`, an arch plugin (`RiscvCpu` or `Aarch64Cpu`), `ExecutionEngine`, and cross-CPU `pending_smc_pages` queue. Declaration order (`tlb`, `stats`, `arch`, `engine`) guarantees reverse destruction tears down `engine` → `arch` → `tlb`.
- **`ExecutionEngine`** (`execution_engine.{hpp,cpp}`, `accel/accel_execution_engine.{hpp,cpp}`): Arch-neutral pluggable per-CPU `JitExecutionEngine<StorePolicy>`, `IrInterpExecutionEngine`, or hardware-accelerated `AccelExecutionEngine` (`HVF` / `KVM`).
- **`SmpCoordinator`** (`smp_coordinator.{hpp,cpp}`): Arch-neutral cross-CPU SMC broadcast, unified lock-free WFI idle wakeup (`SnapshotWfiWakeMask` + `PlatformBoard::HasPendingWfiIrq`), safepoint barriers, and shutdown/reboot coordination.
- **`HostConsole`** (`host_console.{hpp,cpp}`): Interactive POSIX raw TTY session, `Ctrl-A` escape state machine, and `libuv` signal/stdin integration.
- **`GdbSessionController`** (`gdb_session_controller.{hpp,cpp}`) + **`MachineGdbAdapter`** (`gdb_adapter.{hpp,cpp}`): Arch-neutral multi-CPU all-stop GDB RSP session and watchpoint lifecycle delegating XML/register/memory operations to `ArchCpu`.
- **`IoEventLoop`** (`src/host/io/io_event_loop.{hpp,cpp}`), optional **`HostAudioBackend`** (`src/host/audio/host_audio_backend.{hpp,cpp}`), optional **`VncServer`** (`src/host/display/vnc_server.{hpp,cpp}`), optional **`UserNetBackend`** (`src/host/net/user_net_backend.{hpp,cpp}`), and **`SharedTbStore`** (`src/jit/backend/shared_tb_store.{hpp,cpp}`).

### Grouped `MachineConfig`

`MachineConfig` (`src/machine/machine.hpp`) groups configuration into four semantic sub-structs:

| Sub-Struct | Key Fields & Defaults |
|---|---|
| `boot` (`BootConfig`) | `bios_path`, `kernel_path`, `initrd_path`, `cmdline` (board default: `"console=ttyS0 earlycon=sbi"` on `virt`, `"console=ttySIF0 earlycon=sbi"` on `sifive_u`), `dtb_dump_path`, `disk_path` |
| `platform` (`PlatformConfig`) | `arch = RISCV64` (`--arch riscv64\|aarch64`), `board_kind = VIRT` (`-M`/`--machine virt\|sifive_u`), `isa_str` (`rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`), `ram_mb = 128`, `num_cpus = 1` (`virt`: `1..8` default `1`; `sifive_u`: `2..5` default `2`), `exec_mode = JIT`, `virtio_transport = PCI` (`--virtio-transport pci\|mmio`), `aia_mode = NONE` (`--aia none\|aplic\|aplic-imsic`), `console_mode = AUTO`, `net_mode = NONE`, `hostfwd_rules`, `shares` (max 16 PCI / 4 MMIO), `vnc_listen`, `display_width = 1024`, `display_height = 768`, `audio_spec = "none"`, `enable_virtio_rng = true`, `no_reboot = false` |
| `debug` (`DebugConfig`) | `gdb_listen`, `gdb_wait = true`, `dump_ir`, `dump_asm`, `print_stats`, `enable_inline_stats`, `trace_channels` (strictly validated comma-separated `tb,trap,irq,all`) |
| `runtime` (`RuntimeConfig`) | `enable_htif`, `max_insns = 0`, `enable_stdin = true`, `insns_per_tick = 1`, `shared_code_cache_bytes = 0` (`0` → `64 MiB`), `uart_tx_callback` |

### `CpuContext::ResetToBoot()` & Warm Reboot

`CpuContext::ResetToBoot(const CpuBootParams& boot, bool is_warm_reboot)` unifies cold boot (`Machine::Create`) and warm reboot (`Machine::PerformWarmReboot`):

- On `is_warm_reboot == true`: drains `pending_smc_pages` under `smc_mu`, resets `cpu = CpuState{}` while preserving `tlb_hits`, `indirect_cache_hits`, and engine-owned `jump_cache_ptr`, and delegates architectural reset to `arch->ResetToBoot(*this, boot, true)`.
- On `RiscvCpu`, flushes all 4 SoftTLB banks, cached `(satp, MXR)` contexts, and `Svnapot` state, resets `CsrBank` and `RuntimeEnv`, applies the RISC-V M-mode boot ABI (`pc = boot.entry_pc`, `priv = MACHINE`, `cpu_id = cpu_id`, `a0 = cpu_id`, `a1 = boot.dtb_addr`, `a2 = boot.fw_dynamic_info_addr`, `tlb_ptr = tlb.Data()`, `machine_ptr = &env`), synchronizes `Mmu` to `TlbBank::MACHINE`, and calls `engine->SyncPriv(*this, priv_bank)`.

**Warm Reboot Flow (`SifiveTest` `0x7777`):**
1. Guest writes `0x7777` (`kFinisherReset`) to `SifiveTest` (e.g., Linux `reboot -f` via OpenSBI SRST). If `--no-reboot` is set, `Machine` treats reset as clean exit `0`; otherwise `SmpCoordinator::RequestReboot()` halts all harts.
2. In `Machine::Run()`'s outer reboot loop, all secondary hart threads join and `detach_io_and_stop()` detaches GDB watch, `VncServer`, `UserNetBackend`, RTC alarm hooks, and `HostConsole`, stops `IoEventLoop`, and drains `VirtBoard::DrainAsyncIo()`.
3. With all worker threads and I/O stopped, `PerformWarmReboot()` resets peripherals in leaf-first order (`VirtBoard::ResetDevices()`: PCIe host & VirtIO slots → RTC → UART → SiFive Test → PLIC → CLINT), resets `UserNetBackend` (recreating `libslirp` while preserving bound `hostfwd` listeners) and `VncServer` (blanking the framebuffer while preserving the bound VNC listener), clears DRAM and reloads boot images + fresh DTB (`VirtBoard::ReloadBootImages()`), flushes `SharedTbStore` and per-hart JIT caches, invokes `ResetToBoot(..., /*is_warm_reboot=*/true)` on every hart, preserves active GDB connections/breakpoints (`gdb_->ResetForWarmReboot()`), and calls `smp_->PrepareForReboot()` (preserving cumulative `total_guest_insns_` for `--max-insns` and `--stats`).
4. `attach_io_and_start()` re-attaches I/O backends, re-seeds `VirtioConsole` terminal dimensions, restarts `IoEventLoop`, and resumes execution.

### Teardown & Destruction Ordering

Both `~Machine()` and `Machine`'s member declaration order are explicitly engineered so teardown is race-free even if `Machine::Create()` fails mid-way or `Run()` was never invoked:

- **`~Machine()` body:**
  1. `board_->ShutdownAsyncIo()` (resets VirtIO devices and joins `AsyncIoPool` workers before `smp_`/`harts_`/`shared_tb_store_` are destroyed so workers cannot invoke callbacks on destroyed objects) and `board_->Rtc().SetAlarmScheduler({}, {})` (prevents live timers from touching `board_`).
  2. Detach all `IoEventLoop` watchers: `gdb_->SyncWatch(false)` → `console_->DetachFromEventLoop()` → `user_net_->DetachFromEventLoop()` → `vnc_server_->DetachFromEventLoop()`.
  3. `io_loop_->Stop()` (joins the background `libuv` thread).
- **Reverse member destruction order (`machine.hpp`):**
  `gdb_` → `smp_` → `harts_` → `shared_tb_store_` → `board_` → `vnc_server_` → `user_net_` → `console_` → **`io_loop_` (destroyed last)**.
- Inside `VirtBoard`, `pci_host_` and `virtio_mmio_slots_` are declared *after* `io_pool_` so all VirtIO backends (PCI and MMIO) detach and drain before `AsyncIoPool` joins workers, and strictly before `plic_` and `bus_` destroy.

---

## 3. Host I/O (`libuv`), Interactive TTY, Devicetree (`libfdt`) & Boot ABI

### `IoEventLoop` (`src/host/io/io_event_loop.{hpp,cpp}`)

A cross-platform `libuv`-backed (`kqueue` on macOS, `epoll` on Linux) background event loop behind pImpl (keeping `<uv.h>` strictly private to `.cpp`). Shared by `HostConsole`, `GdbSessionController`, `UserNetBackend` (`libslirp`), `VncServer`, and `GoldfishRtc`.

- **Single-thread loop ownership:** All handle mutations (`AddFd`, `UpdateFd`, `RemoveFd`, `AddTimer`, `RemoveTimer`, `AddSignal`, `RemoveSignal`) marshal onto the I/O thread via `RunOnLoopSync()` when running, or execute inline when stopped or called re-entrantly from the loop thread.
- **Lock hierarchy:** `lifecycle_mu_` → `task_mu_` → `SyncOp::mu`. Neither `lifecycle_mu_` nor `task_mu_` is ever held across user callbacks or `io_thread_.join()`.
- **Non-blocking `Post(TaskCallback)`:** Takes only `task_mu_` and calls lock-free `uv_async_send()`, avoiding ABBA deadlocks when invoked while holding a device mutex such as `VirtioMmioDevice::mu_`.
- **Synchronous removal barrier:** `RemoveFd`/`RemoveTimer`/`RemoveSignal` wait until `uv_close` has detached the OS descriptor and any active callback has returned, allowing callers to immediately `::close(fd)` or destroy objects.
- **Oneshot & WFI wake continuity:** Oneshot fd watches call `uv_poll_stop` before running the callback while keeping `HasActiveFdWatches()` non-zero until the callback returns, closing any race with WFI idle detection.
- **Deterministic testing:** `PollOnce(timeout_ms)` drives a single loop tick synchronously when `!IsRunning()`.

### `HostConsole` & `--console` Routing (`src/machine/host_console.{hpp,cpp}`)

- **RAII `Session`:** Snapshots and restores `fcntl(stdin_fd, F_GETFL, 0)` on any fd so `uv_poll_init`'s `O_NONBLOCK` never leaks to the parent shell. On interactive TTYs (`isatty(fd)`), clears `ICANON | ECHO | ISIG` and `IXON` (preserving `OPOST`), passing `Ctrl+C`/`Ctrl+Z`/`Ctrl+\` straight to guest foreground jobs (matching QEMU `-nographic`).
- **`Ctrl-A` escape state machine (TTY only):** `Ctrl-A x` exits cleanly (`RequestStop(0)`), `Ctrl-A a` forwards literal `0x01`, `Ctrl-A h`/`?` prints help to stderr, and `Ctrl-A <other>` forwards both bytes. Piped/non-TTY input passes verbatim.
- **Zero process-global signal state:** Uses `IoEventLoop::AddSignal(SIGINT, ...)` (external `kill -INT` handling) and `IoEventLoop::AddSignal(SIGWINCH, ...)` (`TIOCGWINSZ` → `VirtioConsoleBackend::SetSize` + config-change IRQ). Regular files or non-pollable fds (`/dev/null`) fall back to posted 64-byte chunk-drain tasks guarded by a shared `attach_active_` token.
- **Console routing (`--console`):**
  - `auto` (default): Mounts `VirtioConsole` (Slot 2, IRQ 3); routes stdin to `UART16550` until `VirtioConsole`'s RX queue becomes ready, then switches stdin to `hvc0`.
  - `uart`: Omits `VirtioConsole`; 100% of stdin/stdout uses `UART16550`.
  - `virtio`: Mounts `VirtioConsole` and routes all stdin unconditionally to `hvc0` (buffering up to 4 KiB until ready) while keeping `UART16550` TX visible.

### `FdtBuilder` (`libfdt`) & `BootLoader` (`src/machine/boot/`)

- **`FdtBuilder` (`src/machine/boot/fdt_builder.{hpp,cpp}`):** Wraps `libfdt`'s O(N) Sequential Write API (`fdt_create` → `fdt_begin_node`/`fdt_property`/`fdt_end_node` → `fdt_finish` → `fdt_check_full`), starting at `4 KiB` and doubling up to `16 MiB` via `fdt_resize`. Tracks node nesting depth and root uniqueness explicitly, uses a non-null sentinel for 0-length properties (UBSan-clean), and finalizes idempotently on a buffer copy in `Finish() const`.
- **Generated QEMU `virt` DTB v17 (`BuildVirtFdt` in `src/machine/boards/virt/virt_fdt.cpp`):** Emits `/` (`riscv-virtio,qemu`), `/poweroff` (`0x5555`), `/reboot` (`0x7777`), `/memory@80000000`, `/cpus` (`10 MHz`, `cpu@0..N-1` with `riscv,sv57`, canonical `riscv,isa` & `riscv,isa-extensions` including `smaia`/`ssaia` when `--aia aplic-imsic`, 64 B `cboz`/`cbom` block sizes, `riscv,cpu-intc`, `cpu-map`), `/aliases`, `/chosen` (`stdout-path`, `bootargs`, `linux,initrd-start`/`end`, 32 B `rng-seed`), and `/soc` (`clint`, `plic` or M/S `aplic` + optional M/S `imsics`, `uart0`, `sifive_test`, `goldfish-rtc`, `pci@30000000` `pci-host-ecam-generic` with optional `msi-parent`, and any active `virtio_mmio` slots).
- **Two Boot Modes (`src/machine/boot/boot_loader.{hpp,cpp}`):**
  1. **Bare-metal ELF64 (no `--bios`):** `LoadElf64` (`elfio`) loads `PT_LOAD` segments + `.bss` zero-fill into DRAM and extracts `entry_pc` + optional `.symtab` `tohost`. Harts enter M-mode with `a0 = hart_id`, `a1 = 0`, `a2 = 0`; CLINT uses retired-instruction ticks.
  2. **OpenSBI + Linux firmware mode (`--bios` provided):** Auto-detects ELF64 (`\x7fELF`) vs flat binary for both `--bios` (default `0x8000_0000`, `<= 2 MiB`) and `--kernel` (default `0x8020_0000`, verified non-overlapping). Performs two-pass DTB placement near top of DRAM (`2 MiB`-aligned when `ram >= 4 MiB` for Linux early fixmap), places optional `--initrd` immediately below the DTB (`4 KiB`-aligned), writes the 48-byte OpenSBI v2 `FwDynamicInfo` (`magic = "OSBI"`, `version = 2`, `next_addr = kernel_entry`, `next_mode = S`, `boot_hart = ~0ULL`) immediately above the DTB, hands off `a0 = hart_id`, `a1 = dtb_addr`, `a2 = fw_dynamic_info_addr`, and activates CLINT 10 MHz wall-clock timing.

---

## 4. Build System, Dependencies & Testing

### Pinned Dependencies (`vcpkg.json`)

All 12 dependencies are pinned via `vcpkg.json`'s `builtin-baseline`:
- **Runtime & Platform:** `asmjit` (JIT emitter), `berkeley-softfloat-riscv` (local overlay port at `cmake/vcpkg-ports/berkeley-softfloat-riscv/` compiled with RISC-V `specialize.h`), `capstone` (`arm64`, `riscv`, `x86`), `cli11`, `dtc` (`libfdt`), `elfio`, `fmt`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`.
- **Testing:** `gtest`.

### Modular CMake Targets & Test Matrix (`CMakeLists.txt`, `src/*/CMakeLists.txt`, `tests/CMakeLists.txt`)

The build system is decomposed into a concise root `CMakeLists.txt`, `src/CMakeLists.txt`, 6 per-module `src/<module>/CMakeLists.txt` files (`prism_core`, `prism_jit`, `prism_host`, `prism_debug`, `prism_hw`, `prism_machine`; `C++20`, `-Wall -Wextra -Wpedantic`, optional `-Werror` via `-DPRISM_WARNINGS_AS_ERRORS=ON`; `-fno-strict-aliasing` scoped strictly to libraries/TUs using `std::atomic_ref` over byte-backed DRAM/SHM/JIT buffers), and `tests/CMakeLists.txt` registering 6 layered test executables:

| Test Executable | Test Files | Architectural Layer Scope |
|---|---|---|
| `prism_core_tests` | `test_core`, `test_csr_trap`, `test_fp_helpers`, `test_a64_core` | Layer 0–1: RV64 & AArch64 CPU, CSR/sysregs, PMP, Sdtrig, traps, SoftFloat/ASIMD, disassembler |
| `prism_mmu_tests` | `test_mmu_tlb`, `test_a64_mmu` | Layer 0–2: RV64 Sv39/48/57 & ARMv8 VMSAv8-64 walkers, SoftTLB, MMIO bus routing |
| `prism_jit_tests` | `test_ir`, `test_decoder`, `test_translators`, `test_translator_tb`, `test_a64_frontend`, `test_reg_alloc`, `test_jit_runtime`, `test_chaining`, `test_shared_tb_store` | Layer 1: Flat SSA IR, generated RV64/A64 decoders & translators, linear-scan RegAlloc, ARM64/`x86_64` backends, TB chaining, SMP store |
| `prism_hw_host_tests` | `test_aia`, `test_arm_hw`, `test_audio`, `test_devices`, `test_display`, `test_hvf`, `test_kvm`, `test_net`, `test_pci`, `test_sifive_u`, `test_virtio_fs` | Layer 1–2: AIA, GICv3/ITS/PL011/PL031, PCIe/VirtIO, SiFive FU540, VNC, audio, FUSE/DAX, `libslirp`, macOS HVF, Linux ARM64 KVM |
| `prism_machine_tests` | `test_fdt_boot`, `test_gdb_stub`, `test_machine_components`, `test_machine_elf`, `test_smp` | Layer 3: Boot/FDT, GDB RSP & watchpoints, `Machine`, `VirtBoard`, `SifiveUBoard`, SMP |
| `prism_diff_tests` | `tests/diff/test_ir_vs_jit.cpp` | Differential IR interpreter vs native JIT parity |

### Presets & Local Verification

- **4 CMake presets (`CMakePresets.json`):** `default` (`RelWithDebInfo`), `debug` (`Debug`), `asan-ubsan` (ASan + UBSan with `-D__SANITIZER_DISABLE_CONTAINER_OVERFLOW__`), `tsan` (ThreadSanitizer).
- **Static & format checks:** `clang-format --dry-run --Werror`, `scripts/check_include_dag.py --verbose`, `scripts/gen_decoder.py --input src/jit/frontend/riscv/rv64_isa.def --validate-only`, and `tests/scripts` unit tests.
