# `prism` Engineering Roadmap

> **Current Architecture Baseline ✅:** `prism` is a multi-architecture C++20 full-system emulator and hardware-accelerated VMM (`--arch riscv64|aarch64`, `--exec jit|ir-interp|hvf|kvm`, 6 cohesive static libraries across 4 layers enforced by `scripts/check_include_dag.py`) with native ARM64 and SysV `x86_64` JIT backends, Apple Silicon HVF (`hv_gic` + GICv2m), and Linux ARM64 KVM (`VGIC_V3 + VGIC_ITS` + in-kernel PSCI + 2 MiB THP DRAM). Both architectures share a unified `VirtioBoardHost` (all 8 VirtIO 1.2 PCI/MMIO device classes), all-stop multi-CPU GDB remote stub (`riscv64-elf-gdb` & `aarch64-elf-gdb`), and upstream Linux 6.12 LTS boot — outperforming QEMU across all 5 execution/host matrices (macOS HVF, macOS JIT, Linux ARM64 JIT, Linux RISC-V JIT, and Linux ARM64 KVM).

---

## Multi-Architecture & ARM64 (`aarch64` QEMU `virt`) Roadmap

To bring `aarch64` QEMU `virt` to full feature parity with `riscv64` QEMU `virt` (booting upstream Alpine Linux 6.12 LTS `aarch64` with SMP, PCIe MSI-X, VirtIO-net/fs/blk/console/GPU/VNC/snd, and GDB), the multi-architecture expansion is organized into 4 sequential projects:

```mermaid
flowchart LR
    M1["Project 1 ✅<br/>Multi-Architecture<br/>Foundation"]
    M2["Project 2 ✅<br/>AArch64 CPU Core, Decoder,<br/>Translator & ARMv8 MMU"]
    M3["Project 3 ✅<br/>ARM64 virt Core Hardware &<br/>Linux 6.12 SMP Boot"]
    M4["Project 4 ✅<br/>VirtIO/MSI-X Parity,<br/>AArch64 GDB & System Tests"]

    M1 --> M2
    M2 --> M3
    M3 --> M4
```

1. **Project 1 — Multi-Architecture Foundation *(Completed ✅)***
   - Added `GuestArch` (`RISCV64`, `AARCH64`), `--arch riscv64|aarch64`, arch-neutral `CpuState`/`TrapCause`/`JitSlowPathHelpers`/`TbKey`, and generalized `Hart` → `Cpu` naming across all shared layers (`CpuContext`, `ArchCpu`, `kMaxCpus`, `num_cpus`, `DefaultCpuCountForBoard`).
   - Isolated RISC-V implementations under `src/core/arch/riscv/`, `src/jit/frontend/riscv/`, and `src/machine/arch/riscv/riscv_cpu.{hpp,cpp}` while keeping `src/jit/{ir,backend}/`, `src/debug/gdb_stub.*`, `src/machine/{machine,execution_engine,smp_coordinator,gdb_adapter,platform_board}.*` 100% arch-neutral and enforced by `scripts/check_include_dag.py`.
   - Verified: 6-module CMake build with `-Werror` clean, **420/420** CTest unit & IR-vs-JIT differential tests passing, **37/37** Python script tests passing, and `check_include_dag.py` 0 violations.
2. **Project 2 — AArch64 CPU Core, Declarative Decoder/Translator & ARMv8 MMU *(Completed ✅)***
   - Extended flat SSA IR (`IrBlock::gpr0_is_zero`, `CpuState::nzcv`, 12 arch-neutral IR ops for `vreg_hi`, `nzcv`, `rev16`/`rev32`/`rbit`, and `nzcv.add/sub`) across both ARM64 and SysV `x86_64` JIT backends.
   - Implemented `src/core/arch/aarch64/` (EL1/EL0 system registers, exception & `ERET` model, VMSAv8-64 Stage-1 4K/16K/64K MMU + 4-bank `SoftTlb` + `PAN`/`TBI`/`AT`/`TLBI`, exclusive monitor & `FEAT_LSE` atomics, deterministic pure-C++20 ARMv8 soft-FP, 128-bit ASIMD/NEON, `FEAT_CRC32`, and C-ABI runtime helpers).
   - Implemented declarative A64 decoder codegen (`scripts/gen_a64_decoder.py` + `src/jit/frontend/aarch64/a64_isa.def`, 149 validated encodings), modular A64 → Flat IR translators (`src/jit/frontend/aarch64/`), `Aarch64Cpu` (`src/machine/arch/aarch64/`), and `EM_AARCH64` ELF64 loading (`LoadElf64`).
   - Verified: 6-module CMake build with `-Werror` clean, **441/441** CTest unit, IR-vs-JIT differential, and bare-metal `EM_AARCH64` ELF64 tests passing, **42/42** Python script tests passing, and `check_include_dag.py` 0 violations.
3. **Project 3 — ARM64 `virt` Core Hardware & Linux 6.12 SMP Boot *(Completed ✅)***
   - Completed AArch64 EL1 GICv3 `ICC_*_EL1` / ID-space RAZ sysreg handling, immediate IRQ/timer slice wakeup, arch-neutral secondary CPU power-state hooks (`IsPoweredOff`/`HasPendingPowerOn`/`ConsumePendingPowerOn`/`WaitWhilePoweredOff`), and safepoint-synchronized cross-CPU `TLBI *IS` / `IC IALLUIS` broadcast.
   - Implemented cohesive `Gicv3` (`GICD` + per-CPU `GICR` + `ICC_*_EL1` including `ICC_AP0R0..3_EL1` / `ICC_AP1R0..3_EL1` / `ICC_SGI1R_EL1` / `EOImode` / live timer PPI 27 & 30 sync), `Pl011` UART (`ttyAMA0`), `Pl031` UTC/alarm RTC, `ArmSystemCounter` (`62.5 MHz` wall-clock & deterministic tick modes), built-in `PSCI 1.1` / `SMCCC 1.1` (`hvc`), `BuildArmVirtFdt` (DTB v17), `LoadArm64BootImages` (`ARM\x64` Linux `Image` + `EM_AARCH64` ELF64), and `ArmVirtBoard` wired in `board_factory.cpp`.
   - Verified: 6-module CMake build with `-Werror` clean, **451/451** CTest unit/differential/SMP tests passing, **42/42** Python tests passing, `check_include_dag.py` 0 violations, `clang-format` clean, and unmodified upstream Alpine Linux `6.12.120-0-virt` `aarch64` `--smp 2` full boot (`2.77 s` on JIT; also passing on `ir-interp`) with interactive `PL011` BusyBox shell, `uname -a`, `nproc == 2`, `PL031` UTC `date`, warm `reboot -f`, and clean `poweroff -f` (exit code `0`, zero panics/oops).
4. **Project 4 — VirtIO/MSI-X Parity, AArch64 GDB & System Test Suite *(Completed ✅)***
   - Implemented complete `GICv3 ITS` (`src/hw/intc/gicv3_its.{hpp,cpp}`, `0x0808'0000`, 128 KiB, DRAM command queue with all 12 ITS commands, Device/Collection/ITT tables) and physical LPI `8192..65535` delivery in `Gicv3`, plus PCIe Requester-ID (`slot << 3`) MSI-X routing through `PciHostBridge`.
   - Extracted arch-neutral `VirtioBoardHost` (`src/machine/boards/virtio_board_host.{hpp,cpp}`) reused identically by both RISC-V `VirtBoard` and ARM64 `ArmVirtBoard`, unlocking all 8 VirtIO 1.2 device classes (`blk`, `rng`, `console`, `net`, `fs`+DAX, `gpu`/VNC, `input`, `snd`) across both `PCI` (`ITS-PCI-MSIX`) and `MMIO` transports, plus `ArmVirtFdt` `its@8080000` / `pcie@3f000000` (`msi-map` + 10-cell `interrupt-map`) / `virtio_mmio@*`.
   - Expanded AArch64 GDB support with `aarch64-sysregs.xml` (19 EL1/EL0 sysregs with active/shadow `sp_el0`/`sp_el1`), standard `aarch64v` FPU XML, MMU-OFF watchpoint checking (`A64Mmu`), and powered-off CPU `stepi` guard (`GdbSessionController`); fixed AArch64 `FEAT_CRC32` Castagnoli bit-packing bug uncovered by live ext4 superblock verification.
   - Added `--arch {riscv64,aarch64}` parity across `scripts/linux.py` (`fetch`/`run`/`bench`, including EFI zboot `zimg` unpacking and `/dev/ttyAMA0` fallback) and `tests/system/` (`test_arm64_linux_boot.py` + `aarch64-elf-gdb` suites in `test_gdb_stub.py`).
   - Verified: 6-module CMake build with `-Werror` clean, **454/454** CTest unit/differential/SMP tests passing, **44/44** Python script tests passing, **7/7** live AArch64 Linux 6.12 & `aarch64-elf-gdb` system tests passing, **15/15** RISC-V Linux 6.12 regression tests passing, `check_include_dag.py` 0 violations, and `clang-format` clean.

5. **Project 5 — Multi-Arch JIT Performance Tuning & Hardware Virtualization (`HVF` + `KVM`) *(Completed ✅)***
   - **JIT Optimization (`aarch64` & `riscv64`)**: Inline `CpuState` sysregs (`TPIDR_EL0/EL1/RO`, `SP_EL0`, `PSTATE`), inline `NZCV` + host-flag reuse, superpage/ASID-aware SoftTLB, and 128-bit ASIMD fast paths — outperforming QEMU 10.2.1 TCG on Linux ARM64 across all **10/10** workloads (`aarch64` `0.60x–0.93x`, `riscv64` `0.58x–0.93x`).
   - **macOS Apple Silicon HVF (`--exec hvf`)**: Platform-neutral `HypervisorVm`/`HypervisorVcpu` (`src/host/virt/`) + `AccelExecutionEngine`/`HypervisorIrqController` (`src/machine/accel/`) backed by `Hypervisor.framework`, macOS 15+ `hv_gic` + GICv2m MSI-X, `ISV=0` fallback, hardware debug, and automatic ad-hoc CMake entitlement signing — outperforming `qemu-system-aarch64 -accel hvf` across all **5/5** workloads (`0.51x–0.97x`, `boot1` `0.173s`).
   - **Linux ARM64 KVM (`--exec kvm`) & 2 MiB THP DRAM**: Implemented `src/host/virt/kvm/` with in-kernel `VGIC_V3 + VGIC_ITS` (`KVM_SIGNAL_MSI`), in-kernel `PSCI 0.2/1.x` (`KVM_EXIT_SYSTEM_EVENT` + live `KVM_GET_MP_STATE`), `KVM_CAP_ARM_NISV_TO_USER`, deferred MMIO commit (`FlushPendingMmio`), `KVM_SET_GUEST_DEBUG`, and 2 MiB-aligned `MADV_HUGEPAGE` guest DRAM — outperforming `qemu-system-aarch64 -accel kvm` across all **5/5** nested KVM workloads (`0.95x–0.99x`).
   - Verified: **473/473** CTest passing on both macOS ARM64 and Linux ARM64, **3/3** `test_arm64_hvf.py` + **3/3** `test_arm64_kvm.py` + **44/44** `tests/scripts/` passing, `check_include_dag.py` 0 violations, `clang-format` clean.
6. **Zero-Dependency Shared Pure-C++20 SoftFP & AArch64 HardFloat Fast Path *(Completed ✅)***
   - Replaced the custom `cmake/vcpkg-ports/berkeley-softfloat-riscv/` vcpkg overlay with a single zero-dependency Layer 0 pure-C++20 IEEE 754-2008 SoftFP engine (`src/core/cpu/softfp.{hpp,cpp}`) parameterized by `softfp::Policy` (`BEFORE_ROUNDING` vs `AFTER_ROUNDING` tininess, `NanToIntPolicy`, `default_nan`, `flush_to_zero`, explicit stack-local `flags` output with zero `thread_local` global state), shared by both `riscv64` and `aarch64`.
   - Upgraded `FpDiv` and `FpSqrt` from 55-iteration loops to O(1) bit-exact algorithms (`5.66×` and `4.87×` cold-path speedup on Apple Silicon), added QEMU-style HardFloat fast paths (`FPCR.RMode == RN && FPCR.FZ == 0 && FPSR.IXC == 1`, `~1.3–1.5 ns/op`) to `a64_fp_helpers.cpp`, and tightened `MUL`/`DIV`/`FMA` underflow guards to `IsStrictlyAboveMinNormal(res)` across both architectures.
   - Verified: **478/478** CTest passing across `default`, `asan-ubsan`, and `tsan`, `check_include_dag.py` 0 violations, `clang-format` clean, and zero custom vcpkg overlay ports remaining.

---

## Historical RISC-V Platform Milestones (Phases 7–10)

```mermaid
flowchart LR
    P7["Phase 7 ✅<br/>Device, VirtIO-MMIO &<br/>Async I/O Architecture"]
    P8["Phase 8 ✅<br/>Interactive TTY, Goldfish RTC<br/>& VirtIO-RNG"]
    P9["Phase 9 ✅<br/>User-Mode Networking &<br/>Port Forwarding (VirtIO-net)"]
    P10["Phase 10 ✅<br/>Host Shared Directory<br/>(VirtIO-fs) & Persistent Rootfs"]

    P7 --> P8
    P8 --> P9
    P9 --> P10
```

---

## Phase 7 — Device, VirtIO-MMIO & Async I/O Architecture Upgrade *(Completed ✅)*

**Why first:** Upgraded the device subsystem from five hard-coded synchronous peripherals into an extensible multi-device, async-I/O-capable platform — migrating **all existing devices in-place** (no parallel legacy paths) and proving 100% regression parity before adding new peripherals.

- **Delivered:**
  1. **Unified `VirtioMmioDevice` Transport + Multi-Queue `Virtqueue` (`src/devices/virtio_mmio.{hpp,cpp}`)**
     - Extracted the VirtIO-MMIO v2 (VirtIO 1.2 §4.2) register state machine, multi-queue support (`QueueSel` `0..N-1`, configurable `QueueNumMax`), split-virtqueue descriptor chain traversal (including `VIRTQ_DESC_F_INDIRECT` expansion and malformed/nested/cyclic rejection), acquire/release ring atomics with unaligned fallback, DMA helpers with automatic 4 KiB SMC code-page notification, `ConfigGeneration` + config-change IRQ, and thread-safe async `WithLockedAccess` RX push.
     - **In-place migration:** Replaced monolithic `VirtioBlk` with `VirtioBlkBackend final : public VirtioDeviceBackend` (`kQueueNumMax = 128`), deleting all duplicated transport/virtqueue logic.
  2. **Unified Host Async I/O Event Loop & Single/Multi-Hart WFI Wakeup (`src/io/io_event_loop.{hpp,cpp}`)**
     - Implemented `IoEventLoop` (now backed by `libuv`: `uv_loop_t`, `uv_poll_t`, `uv_timer_t`, `uv_async_t`, `uv_signal_t`) running on a dedicated background host I/O thread with `PollOnce()` for deterministic unit tests, one-shot/repeating timers, re-entrant-safe removal, and cross-thread synchronous `RemoveFd` barriers.
     - **In-place migration:** Migrated `HostConsole` onto `IoEventLoop` (removing `PollStdin`/`PollWithExtraFd` and Hart 0's periodic stdin polling), wired `on_irq_wake` unconditionally for both `--smp 1` and `--smp N`, unified single-hart and multi-hart WFI into one `SmpCoordinator::HandleWfiIdle`, and integrated one-shot `GdbStub` wakeups safely around `ServeUntilResume`.
  3. **Uniform `MmioDevice::Reset()`, 8-Slot VirtIO-MMIO Board Registry & Single-Source DTB Generation**
     - Added `Reset()` across `Clint`, `Plic`, `Uart16550`, `SifiveTest`, and `VirtioMmioDevice` plus `VirtBoard::ResetDevices()`.
     - Defined QEMU `virt`'s 8-slot VirtIO-MMIO bus (`0x1000_1000..0x1000_8000`, PLIC IRQs `1..8`, Slot 0 = `VirtioBlkBackend`) and header-only `src/core/virt_map.hpp` (`VirtioMmioSlotDesc`) driving both `AddressSpace::RegisterMmio` and `libfdt`-backed `BuildVirtFdt` without coupling `prism_loader` to `prism_devices`.
- **Verified Results (Apple Silicon ARM64):**
  - Zero parallel legacy paths remaining (`clang-format` clean across entire repo, zero compiler warnings).
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **232 / 232 pass** across **Release** (`1.07 s`), **Debug** (plus 20× GDB WFI `Ctrl-C` stress pass), and **ASan/UBSan** (`5.06 s`, zero leaks/UAF/UB).
  - Fast system test suite (`riscv-tests` 427 + `riscv64-elf-gdb` stub + Linux 6.12 `--smp 1`/`--smp 3` ext4): **430 / 430 pass** in **3.83 s**.
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **65.69 s**.

---

## Phase 8 — Interactive Terminal UX, Goldfish RTC, VirtIO-RNG & Warm Reboot *(Completed ✅)*

**Why here:** Delivered a full interactive Linux terminal experience (controlling TTY + job control, raw signal passthrough, live terminal resize), accurate host UTC time, hardware CSPRNG entropy, and true warm reboot on top of Phase 7's `VirtioMmioDevice` transport and `IoEventLoop`.

- **Delivered:**
  1. **Interactive Controlling TTY, Raw Signal Passthrough & `VirtioConsole` Resize (`src/devices/virtio_console.{hpp,cpp}`, `src/machine/host_console.{hpp,cpp}`, `scripts/linux.py`)**
     - Upgraded Linux initramfs `/init` to install BusyBox `/sbin/init`, `/sbin/reboot`, `/sbin/poweroff`, and `/etc/inittab` (`respawn:-/bin/sh` on `/dev/hvc0` with `/dev/ttyS0` fallback), eliminating `/bin/sh: can't access tty; job control turned off` and enabling full shell job control.
     - Cleared host `ISIG` in interactive raw TTY mode (matching QEMU `-nographic`) so `Ctrl+C`, `Ctrl+Z`, and `Ctrl+\` pass directly to guest foreground jobs, while preserving `Ctrl-A x` (exit), `Ctrl-A a` (literal `0x01`), and `Ctrl-A h`/`?` (help).
     - Implemented single-port `VirtioConsoleBackend` (Slot 2, `0x1000_3000`, IRQ 3, DeviceID `3`, `VIRTIO_CONSOLE_F_SIZE`), async-signal-safe `SIGWINCH` self-pipe + `TIOCGWINSZ` resize propagation via VirtIO config-change IRQ, and `--console <auto|uart|virtio>` input routing.
  2. **Goldfish RTC (`src/devices/goldfish_rtc.{hpp,cpp}`, `src/loader/fdt_builder.cpp`)**
     - Implemented QEMU `virt`-compatible Goldfish RTC at `0x0010_1000` (4 KiB, PLIC IRQ 11, `/soc/rtc@101000` `google,goldfish-rtc`) with atomic 64-bit host UTC nanosecond latch (`TIME_LOW`/`TIME_HIGH`), side-effect-free `Peek()`, guest time offset writes, and lock-safe `IoEventLoop` alarm callbacks, activating Alpine's built-in `CONFIG_RTC_DRV_GOLDFISH=y` + `CONFIG_RTC_HCTOSYS=y`.
  3. **Shared Host CSPRNG & `VirtioRngBackend` (`src/core/host_entropy.{hpp,cpp}`, `src/devices/virtio_rng.{hpp,cpp}`)**
     - Extracted portable host CSPRNG (`arc4random_buf` / `getrandom` / `/dev/urandom`) shared by FDT `/chosen/rng-seed` and single-queue `VirtioRngBackend` (Slot 1, `0x1000_2000`, IRQ 2, DeviceID `4`, `virtio-rng.ko` -> `/dev/hwrng`).
  4. **True Warm Reboot (`SifiveTest` `0x7777` + `--no-reboot`)**
     - Added `CsrBank::Reset()`, `AddressSpace::ClearDram()`, `SifiveTest` distinct `ResetCallback`, `VirtBoard::ReloadBootImages()`, `SmpCoordinator::RequestReboot()` / `PrepareForReboot()`, and `Machine::PerformWarmReboot()`, reloading DRAM/DTB/peripherals/harts cleanly on guest `reboot -f` while preserving `--stats`/`--max-insns` accounting and `--gdb` sessions (or exiting cleanly with `--no-reboot`).
- **Verified Results (Apple Silicon ARM64):**
  - `clang-format --dry-run --Werror` clean across entire repo; zero compiler warnings.
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **238 / 238 pass** across **Release** (`1.13 s`), **Debug** (`4.85 s`), and **ASan/UBSan** (`4.19 s`, zero leaks/UAF/UB).
  - Fast system test suite (`riscv-tests` 427 + `riscv64-elf-gdb` stub + Linux 6.12 `--smp 1`/`--smp 3` ext4/RTC/RNG/`hvc0` + interactive `Ctrl+C`/`SIGWINCH` resize/warm reboot/`--no-reboot`/`--console uart`): **431 / 431 pass** (`4.29 s` + `0.35 s`).
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **61.67 s**.

---

## Phase 9 — User-Mode Networking & Port Forwarding (`VirtIO-net`) *(Completed ✅)*

**Why here:** Turned `prism` into a connected headless Linux VM capable of outbound IPv4 TCP/UDP/DNS/ICMP and exposing guest TCP services to the host with zero `sudo`/root privileges on macOS and Linux.

- **Delivered:**
  1. **`IoEventLoop::Post`, `NetBackend` Interface & `VirtioNetBackend` (`src/io/io_event_loop.{hpp,cpp}`, `src/devices/net_backend.hpp`, `src/devices/virtio_net.{hpp,cpp}`)**
     - Split `IoEventLoop` into `prism_io` static library and added thread-safe `IoEventLoop::Post(TaskCallback)` so CPU hart threads safely dispatch guest TX frames to the single I/O loop thread.
     - Implemented `VirtioNetBackend` (Slot 3, `0x1000_4000`, PLIC IRQ 4, DeviceID `1`, RX queue `0` + TX queue `1`, `VIRTIO_NET_F_MAC`, `VIRTIO_NET_F_STATUS`, 12-byte `virtio_net_hdr_v1`, bounded `rx_pending_` tail-drop queue, SMC code-page notification, and NIC-only `OnReset()`).
  2. **Rootless `libslirp` `UserNetBackend` (`src/net/{net_config,user_net_backend}.{hpp,cpp}`)**
     - Implemented `prism_net` on upstream `libslirp` (replacing the initial vendored `lwIP` overlay): QEMU-compatible `--net user[,hostfwd=...]` and repeatable `--hostfwd tcp:[hostaddr]:<hostport>-[guestaddr]:<guestport>` parser (`net_config`), IPv4 DHCP (`10.0.2.15/24`, gateway `10.0.2.2`, DNS `10.0.2.3`), ARP/ICMP/UDP/TCP NAT, and eager `hostfwd` listeners preserved across warm reboot.
  3. **Machine Integration, CLI & Linux Guest Bring-Up (`src/machine/virt_board.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`, `src/main.cpp`, `scripts/linux.py`)**
     - Wired `VirtioNetBackend` into Slot 3, `--net <none|user[,hostfwd=...]>` / `--hostfwd <spec>` CLI options (default `--net none` for `prism`, default `--net user` for `scripts/linux.py run` with `--no-net` and `--hostfwd`), and warm-reboot `user_net_->Reset()` teardown.
     - Bundled Alpine `af_packet.ko`, `failover.ko`, `net_failover.ko`, and `virtio_net.ko`, `/tmp`, and `/etc/udhcpc.script` in `initramfs.cpio.gz` so Linux guests automatically bring up `eth0` via DHCP at boot.
- **Verified Results (Apple Silicon ARM64):**
  - `clang-format --dry-run --Werror` clean across entire repo; zero compiler warnings.
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **245 / 245 pass** across **Release** (`1.62 s`), **Debug** (`5.85 s`), and **ASan/UBSan** (`5.24 s`, zero leaks/UAF/UB).
  - Fast system test suite (**433 / 433 pass**): `riscv-tests` (**427 / 427**, `1.93 s`), `riscv64-elf-gdb` stub (**1 / 1**, `0.34 s`), and Linux 6.12 tests (**5 / 5**, `9.24 s`) including fully offline `--smp 1` & `--smp 3` VirtIO-net DHCP (`10.0.2.15/24`, `/etc/resolv.conf` `10.0.2.3`), `ping 10.0.2.2`, 68 KiB outbound HTTP `wget` SHA-256 verification, inbound `hostfwd` TCP forwarding, and warm-reboot network recovery.
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **64.10 s**.

---

## Phase 10 — Host Shared Directory (`VirtIO-fs`) & Persistent Rootfs *(Completed ✅)*

**Why here:** Completed the practical headless Linux VM workflow by adding native host-guest directory sharing compatible with upstream Alpine `linux-lts` (`CONFIG_VIRTIO_FS=m`; `CONFIG_9P_FS` is disabled) and an optional persistent Alpine ext4 rootfs mode.

- **Delivered:**
  1. **Embedded Cross-Platform Sandboxed FUSE v7.31 Server (`prism_fs`: `src/fs/{fuse_protocol.hpp,fuse_abi_translate.hpp,fuse_limits.hpp,fuse_codec.{hpp,cpp},sandbox_inode_table.{hpp,cpp},fuse_handle_table.{hpp,cpp},share_config.{hpp,cpp},fuse_server.{hpp,cpp}}`)**
     - Pure C++20 + POSIX `openat`/`fstatat`/`readdir`/`unlinkat`/`renameat`/`mkdirat`/`symlinkat`/`linkat` FUSE v7.31 server with zero external dependencies (no `libfuse` or `macFUSE`).
     - Strict root-fd & `dir_fd` + `O_NOFOLLOW` confinement preventing `..`, `/`, and host-symlink escapes, O(1) `(parent, name)` inode indexing (`unordered-dense`), lock-split `FuseHandleTable` for concurrent `READ`/`WRITE`/`FSYNC`/`OPENDIR` execution, deterministic `OPENDIR`/`READDIR`/`READDIRPLUS` snapshot pagination, open-then-unlink POSIX semantics, read-only (`:ro`) `-EROFS` enforcement, and full Linux RISC-V ↔ host `errno`/`O_*` ABI translation (including macOS `O_APPEND` stripping).
     - Repeatable `--share <host_dir>[:<tag>][:ro|:rw]` parser and validator (up to 4 concurrent shares, unique tags `<= 36` bytes).
  2. **`VirtioFsBackend` & VirtIO-MMIO Slots `4..7` (`src/devices/virtio_fs.{hpp,cpp}`, `src/devices/virtio_async_dispatcher.{hpp,cpp}`, `src/core/virt_map.hpp`, `src/machine/virt_board.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`, `src/main.cpp`)**
     - Implemented VirtIO 1.2 §5.11 filesystem backend (`DeviceID = 26`, 40-byte config space, hiprio queue `0` + request queue `1`, bounded `VirtqChain` scatter-gather DMA with automatic SMC code-page notification, zero-writable-descriptor `FORGET` completion, and warm-reboot `OnReset()` cleanup).
     - Backed asynchronously by the shared `AsyncIoPool` + `VirtioAsyncDispatcher` (also shared by `VirtioBlkBackend`) with two-phase `ResetAndDrain` teardown.
  3. **Linux `virtiofs` Bring-Up & Persistent Alpine Rootfs Mode (`scripts/linux.py`, `scripts/linux_tools/`, `scripts/linux_assets/`)**
     - Bundled Alpine `fuse.ko` and `virtiofs.ko` into `initramfs.cpio.gz` and added `root=<dev>` → `switch_root` support in `/init` while preserving fast ephemeral initramfs boot by default.
     - Added `scripts/linux.py fetch --rootfs` (official `alpine-minirootfs` + `apk-tools` + kernel modules -> `tmp/linux/rootfs.ext4`, with zero-host-dependency `prism` + `VirtIO-fs` self-bootstrap fallback when host `mke2fs` is absent) and `scripts/linux.py run --rootfs` / `--share`.
- **Verified Results (Apple Silicon ARM64):**
  - `clang-format --dry-run --Werror` clean across entire repo; zero compiler warnings.
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **251 / 251 pass** across **Release** (`1.66 s`), **Debug** (`5.73 s`), and **ASan/UBSan** (`5.07 s`, zero leaks/UAF/UB).
  - Fast system test suite (**436 / 436 pass**): `riscv-tests` + `riscv64-elf-gdb` stub (**428 / 428**, `1.77 s`) and Linux 6.12 tests (**8 / 8**, `15.18 s`) including fully offline `--smp 1` & `--smp 3` multi-share `VirtIO-fs` (`rw` + `:ro`, 192 KiB SHA-256, host-symlink confinement, warm-reboot remount) and offline `switch_root` persistent ext4 rootfs survival across warm reboot.
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **61.99 s**.
