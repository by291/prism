# `prism` `0.2.0` Batch 4 — `host/`, `hw/` & `machine/` Infrastructure Consolidation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consolidate duplicated POSIX socket, hardware timer/RTC/UART, interrupt-controller, board-config, host-I/O teardown, and RAII guard infrastructure across `core/`, `host/`, `hw/`, and `machine/`, while purging all remaining RV64 leftovers from `PlatformIrqController` and `Machine`.

**Architecture:** Four cohesive, independently buildable and reviewable tasks directly on `main`: (1) extract Layer-0 `core/posix_socket.{hpp,cpp}` (zero POSIX headers in `.hpp`, shared by `debug/gdb_stub`, `host/display/vnc_server`, `host/net/user_net_backend`) and split RV64-only methods off `PlatformIrqController` into `RiscvIrqController`; (2) extract shared `SystemCounter`, `RtcAlarmTimer`, and `SerialFifoCore` in `src/hw/misc/` and compose them across `Clint`/`ArmVirtBoard`/`X86Q35Board`, `GoldfishRtc`/`Pl031`/`X86CmosRtc`, and `Uart16550`/`Pl011`/`SifiveUart`; (3) split `MachineConfig` into `src/machine/machine_config.hpp` with `std::optional` & pre-parsed typed `VncConfig`/`AudioConfig`, replace `board_factory.cpp` switches with a declarative `BoardDescriptor` registry (including `0.2.0` `--htif` validation), centralize `ComputeDramBytes`, and deduplicate DTB/initrd placement helpers in `boot_loader.cpp`; (4) extract `HostIoSession` RAII eliminating 3x teardown in `machine.cpp`, remove `Machine::kDramBase`/`Machine::Csrs()`/`RiscvCsrsFromArchCpu`, move HTIF polling behind `PlatformBoard::PollHostExit`, and unify `WatchpointSuppressGuard` + `IdleSafepointGuard`.

**Design Refinements vs Spec §3.4 (grounded in codebase layout & DAG):**
- **`core/posix_socket.{hpp,cpp}` instead of `host/io/socket_utils`:** `scripts/check_include_dag.py` enforces `debug -> core` (forbidding `debug -> host`). Placing pure-C++-header `posix_socket.{hpp,cpp}` in `src/core/` (all `<sys/socket.h>`/`<fcntl.h>` strictly inside `.cpp`, matching `address_space.cpp`) lets `gdb_stub.cpp`, `vnc_server.cpp`, and `user_net_backend.cpp` share one verified implementation with 0 DAG exemptions.
- **Hardware primitive placement (`src/hw/misc/`):** Existing timers/RTCs/UARTs already reside under `src/hw/misc/` (`console_device.hpp`, `goldfish_rtc.*`, `pl011.*`, `pl031.*`, `uart16550.*`), so `system_counter.{hpp,cpp}`, `rtc_alarm_timer.{hpp,cpp}`, and `serial_fifo_core.hpp` live directly in `src/hw/misc/` without adding unnecessary empty subdirectories.

**Tech Stack:** C++20, CMake/Ninja, GoogleTest (`ctest --preset default`), `scripts/check_include_dag.py`, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-21-prism-0-2-0-architecture-cleanup-design.md` (§3.4, §4 Stage 4, §5)

---

## Global Constraints

- **Target branch:** Direct commits on `main` (no feature branch; never push).
- **Commit style:** Grouped semantic Conventional Commits (`refactor(core,hw): ...`, `refactor(hw): ...`, `refactor(machine): ...`); never use `phase*` or `batch*` prefixes.
- **Code style:** Strict `.clang-format` (Google C++20, 100-column limit), `// ===...===` file banners, logical blank lines, detailed comments explaining lock ordering and lifetime invariants.
- **Layering & Header Hygiene gate:** `python3 scripts/check_include_dag.py --verbose` must report **0 violations** after every task (no OS/C/third-party headers in `.hpp` files, `debug -> core`, `hw -> core, host` abstract contracts only, generic `machine/*.{hpp,cpp}` arch-neutral except `board_factory.cpp`).
- **Verification gate:** Full `ctest --preset default --output-on-failure -j 8`, `python3 -m unittest discover -s tests/scripts`, and `clang-format --dry-run --Werror` on all touched files must pass with 0 failures/diffs.
- **Lock hierarchy preservation:**
  - `RtcAlarmTimer` MUST execute all `schedule_cb` / `cancel_cb` callbacks strictly OUTSIDE device `mu_` with the `pending_timer_ops_` + `timer_op_cv_` drain barrier preserved identically across `GoldfishRtc`, `Pl031`, and `X86CmosRtc`.
  - `HostIoSession` MUST preserve exact teardown ordering: `board_->ShutdownAsyncIo()` + `board_->DetachEventLoop()` -> detach `gdb_` / `audio_` / `vnc_` / `user_net_` / `console_` -> `io_loop_->Stop()` -> `board_->DrainAsyncIo()`.

## Review Focus

1. **`OpenTcpListenSocket` resource safety on failure:** If `setsockopt`, `bind`, `listen`, `fcntl`, or `getsockname` fails, the socket fd must always be closed without leaking, and `FD_CLOEXEC`, `SO_REUSEADDR`, `SO_NOSIGPIPE` (macOS/BSD), and `O_NONBLOCK` must be configured consistently across GDB stub and VNC server (pinned by Task 1 tests).
2. **`RtcAlarmTimer` concurrent `SetScheduler({}, {})` & destructor drain barrier:** Detaching or destroying an RTC while a host timer schedule/cancel action or `on_fire` callback is in flight must never deadlock with `IoEventLoop::RemoveTimer()` or leak a freshly-scheduled timer whose generation has already been superseded (pinned by Task 2 tests).
3. **`SystemCounter` monotonic wall-clock vs deterministic tick semantics:** In deterministic mode `AdvanceTicks`/`AdvanceTo`/`SetTicks` must advance/set ticks atomically; in wall-clock mode `AdvanceTicks`/`AdvanceTo` are no-ops, `Now()` derives ticks monotonically from `steady_clock`, and `Reset()` cleanly rebases without tearing down the wall-clock epoch (pinned by Task 2 tests).
4. **`BoardDescriptor` single-point validation & `0.2.0` `--htif` / `sifive_u` / HVF-DAX rules:** Passing `--htif` on `aarch64` or `x86_64` (or under `hvf`/`kvm`), passing explicit `--virtio-transport` or `--console virtio` on `sifive_u`, or passing explicit `--virtio-fs-dax-mb > 0` under `hvf`/`kvm` must fail cleanly, while omitting `--virtio-fs-dax-mb` under `hvf`/`kvm` resolves cleanly to `0` in one single place (pinned by Task 3 tests).
5. **`HostIoSession` partial-start rollback & `Machine` warm-reboot teardown parity:** If `io_loop_->Start()` fails mid-startup, every already-attached watcher (`console`, `user_net`, `vnc`, `audio`, `board`) must be detached in reverse order; during `~Machine()` and warm reboot, the exact drain/detach sequence must run without use-after-free on `io_loop_` or `board_` (pinned by Task 4 tests).

---

### Task 1: Extract `core/posix_socket.{hpp,cpp}` & Split `RiscvIrqController` off `PlatformIrqController`

**Files:**
- Create: `src/core/posix_socket.hpp`, `src/core/posix_socket.cpp`
- Modify: `src/core/CMakeLists.txt`
- Modify: `src/debug/gdb_stub.cpp`, `src/host/display/vnc_server.cpp`, `src/host/net/user_net_backend.cpp`
- Create: `src/hw/intc/riscv_irq_controller.hpp`
- Modify: `src/hw/intc/irq_controller.hpp`, `src/hw/intc/plic.hpp`, `src/hw/intc/aia_controller.hpp`
- Modify: `src/machine/boards/virt/virt_board.{hpp,cpp}`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_devices.cpp`, `tests/unit/test_aia.cpp`

**Interfaces:**
- Produces in `src/core/posix_socket.hpp` (`namespace prism`, zero POSIX headers in `.hpp`):
  ```cpp
  struct TcpListenSocket {
    int fd = -1;
    uint16_t bound_port = 0U;
  };

  bool SetSocketNonBlocking(int fd) noexcept;
  void DisableSocketSigPipe(int fd) noexcept;
  int SendFlagsNoSigPipe() noexcept;
  Result<TcpListenSocket> OpenTcpListenSocket(std::string_view bind_host, uint16_t port,
                                              int backlog, std::string_view component);
  ```
- Modifies `PlatformIrqController` (`src/hw/intc/irq_controller.hpp`):
  - Keeps ONLY arch-neutral methods: `RegisterMmio`, `SetIrq`, `SetIrqWakeCallback`, `WriteMsi`, `Reset`.
  - Removes forward decls of `ImsicCsrTarget` / `Plic` and removes `MeipPending`, `SeipPending`, `HartImsicTarget`, `AsPlic`.
- Produces `RiscvIrqController : public PlatformIrqController` in `src/hw/intc/riscv_irq_controller.hpp`:
  - Declares `MeipPending(uint32_t)`, `SeipPending(uint32_t)`, `HartImsicTarget(uint32_t)`, `AsPlic()` (`const` & non-`const`).
  - Inherited by `Plic` and `AiaController`; held by `VirtBoard` as `std::unique_ptr<RiscvIrqController>`.

- [ ] **Step 1: Write failing tests in `tests/unit/test_core.cpp`**

Add `TEST(CoreTest, PosixSocketOpenTcpListenEphemeralAndInvalidHost)`:
- Calls `OpenTcpListenSocket("127.0.0.1", 0U, 4, "Test")` and asserts `IsOk()`, `fd >= 0`, `bound_port > 0`, and closes `fd` cleanly (use RAII fd guard).
- Calls `OpenTcpListenSocket("not-an-ip-address", 0U, 1, "Test")` and asserts `!IsOk()` (`ErrorCode::INVALID_ARGUMENT`).
- Verifies `SetSocketNonBlocking(-1)` returns `false`.

- [ ] **Step 2: Run targeted test to verify RED**

Run `cmake --build --preset default --target prism_core_tests -j 8`
Expected: FAIL (missing `core/posix_socket.hpp`).

- [ ] **Step 3: Implement `core/posix_socket.{hpp,cpp}`, refactor socket callers, and split `RiscvIrqController`**

- Implement `src/core/posix_socket.{hpp,cpp}` (add `posix_socket.cpp` to `src/core/CMakeLists.txt`). Ensure `OpenTcpListenSocket` resolves IPv4 literal/wildcard (`""` or `"0.0.0.0"` → `INADDR_ANY`, `"localhost"` → `127.0.0.1`, `inet_pton`), sets `FD_CLOEXEC`, `SO_REUSEADDR`, `DisableSocketSigPipe`, `SetSocketNonBlocking`, `bind()`, `listen()`, and `getsockname()`, closing `fd` on every error path.
- Refactor `src/debug/gdb_stub.cpp`, `src/host/display/vnc_server.cpp`, and `src/host/net/user_net_backend.cpp` (`DisableSocketSigPipe`) to delegate to `core/posix_socket.hpp` (preserving exact `GdbStub` / `VncServer` error handling and IPv4/host semantics).
- Create `src/hw/intc/riscv_irq_controller.hpp`, strip the 4 RV64-only methods from `src/hw/intc/irq_controller.hpp`, derive `Plic` and `AiaController` from `RiscvIrqController`, and update `VirtBoard` (`MakeIrqController` / `irq_ctrl_`) to `std::unique_ptr<RiscvIrqController>`.

- [ ] **Step 4: Build, run full CTest + DAG + clang-format checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 1**

```bash
git add <touched files>
git commit -m "refactor(core,hw): extract POSIX socket helpers and split RiscvIrqController"
```

---

### Task 2: Consolidate Shared Hardware Primitives (`SystemCounter`, `RtcAlarmTimer`, `SerialFifoCore`)

**Files:**
- Create: `src/hw/misc/system_counter.hpp`, `src/hw/misc/system_counter.cpp`
- Create: `src/hw/misc/rtc_alarm_timer.hpp`, `src/hw/misc/rtc_alarm_timer.cpp`
- Create: `src/hw/misc/serial_fifo_core.hpp`
- Modify: `src/hw/CMakeLists.txt`
- Modify: `src/hw/intc/clint.{hpp,cpp}`, `src/machine/boards/arm_virt/arm_virt_board.{hpp,cpp}`, `src/machine/boards/x86_q35/x86_q35_board.{hpp,cpp}`
- Modify: `src/hw/misc/goldfish_rtc.{hpp,cpp}`, `src/hw/misc/pl031.{hpp,cpp}`, `src/hw/x86/x86_cmos_rtc.{hpp,cpp}`
- Modify: `src/hw/misc/uart16550.{hpp,cpp}`, `src/hw/misc/pl011.{hpp,cpp}`, `src/hw/sifive/sifive_uart.{hpp,cpp}`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces `SystemCounter` (`src/hw/misc/system_counter.{hpp,cpp}`):
  ```cpp
  class SystemCounter {
   public:
    explicit SystemCounter(uint64_t freq_hz = 10'000'000ULL) noexcept;
    void EnableWallClock(uint64_t freq_hz) noexcept;
    void Reset() noexcept;
    uint64_t Now() const noexcept;
    uint64_t FreqHz() const noexcept;
    bool WallClockEnabled() const noexcept;
    void AdvanceTicks(uint64_t ticks) noexcept;
    void AdvanceTo(uint64_t target) noexcept;
    void SetTicks(uint64_t value) noexcept;  // Used by CLINT MMIO writes to `mtime`.
  };
  ```
  - Composed by `Clint`, `ArmVirtBoard`, and `X86Q35Board` (removing duplicated `ArmSystemCounter` and `X86SystemCounter` classes).
- Produces `RtcAlarmTimer` (`src/hw/misc/rtc_alarm_timer.{hpp,cpp}`):
  - Encapsulates `ScheduleTimerFn`, `CancelTimerFn`, `kMaxTimerDelayMs` (`24h`), `PendingAction` struct, `SetScheduler(mu, schedule_cb, cancel_cb, rearm_action_fn)`, `ArmAfterMsLocked(delay_ms, on_fire_cb)`, `CancelLocked()`, `BeginActionLocked()`, `FinishActionLocked()`, `ExecuteAction(mu, action)`, and `ResetLocked()` (exact lock-free out-of-lock execution + `pending_timer_ops_` drain barrier shared by `GoldfishRtc`, `Pl031`, and `X86CmosRtc`).
  - Note: Pass `std::mutex& owner_mu` explicitly (or let `RtcAlarmTimer` own its own `timer_op_cv_` waiting on the caller's `std::unique_lock<std::mutex>`) so each RTC keeps ONE single `mu_` with the exact existing lock hierarchy (`Rtc::mu_` -> leaf `PlatformIrqController`, timer callbacks always outside `Rtc::mu_`)!
- Produces `SerialFifoCore` (`src/hw/misc/serial_fifo_core.hpp`):
  - Lightweight value helper owning `std::deque<uint8_t> rx_fifo_`, `size_t capacity_`, and `std::function<void(uint8_t)> tx_cb_` with `PushRx(uint8_t)` (returns `bool` pushed / drops when full), `PopRx(uint8_t&)`, `PeekRx(uint8_t&) const`, `ClearRx()`, `RxEmpty()`, `RxFull()`, `RxSize()`, `SetTxCallback(...)`, and `CopyTxCallback()` (caller invokes copied callback strictly outside `mu_`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_devices.cpp`**

Add:
- `TEST(HwPrimitivesTest, SystemCounterDeterministicAndWallClockModes)`:
  - Tests `AdvanceTicks`, `AdvanceTo` (no backwards jump), `SetTicks`, `Reset()`, and `EnableWallClock(1'000'000ULL)` monotonic `Now()` progression + no-op `AdvanceTicks` + `Reset()` rebasing.
- `TEST(HwPrimitivesTest, RtcAlarmTimerScheduleCancelGenerationAndDrainBarrier)`:
  - Tests `ArmAfterMsLocked` + `ExecuteAction` scheduling clamped to `kMaxTimerDelayMs`, stale generation rejection when superseded before firing, and concurrent `SetScheduler({}, {})` waiting until an in-flight out-of-lock `schedule_cb` finishes and cancelling the newly returned timer ID without leaking.
- `TEST(HwPrimitivesTest, SerialFifoCoreBoundedRxAndTxCopy)`:
  - Tests bounded capacity enforcement (excess pushes dropped), `PeekRx` non-destructive vs `PopRx` FIFO order, `ClearRx`, and `SetTxCallback` / `CopyTxCallback`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_hw_host_tests -j 8`
Expected: FAIL (missing `system_counter.hpp`, `rtc_alarm_timer.hpp`, `serial_fifo_core.hpp`).

- [ ] **Step 3: Implement `SystemCounter`, `RtcAlarmTimer`, `SerialFifoCore`, and migrate all 9 hardware/board callers**

- Implement `src/hw/misc/system_counter.{hpp,cpp}`, `src/hw/misc/rtc_alarm_timer.{hpp,cpp}`, and `src/hw/misc/serial_fifo_core.hpp`; register the `.cpp` files in `src/hw/CMakeLists.txt`.
- Replace `ArmSystemCounter` (`arm_virt_board.{hpp,cpp}`), `X86SystemCounter` (`x86_q35_board.{hpp,cpp}`), and `Clint`'s timer fields/methods (`clint.{hpp,cpp}`) with `SystemCounter` (note: preserve `Clint::WallClockHz()` returning `0ULL` before `EnableWallClock()` or `counter_.WallClockEnabled() ? counter_.FreqHz() : 0ULL` so existing CLINT tests stay 100% green!).
- Migrate `GoldfishRtc`, `Pl031`, and `X86CmosRtc` to compose `RtcAlarmTimer` (preserving every register/IRQ/alarm/drain invariant).
- Migrate `Uart16550`, `Pl011`, and `SifiveUart` to compose `SerialFifoCore` (preserving exact FIFO capacities `4096`/`256`/`4096` and out-of-lock TX invocation).

- [ ] **Step 4: Build, run full CTest + DAG + clang-format checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 2**

```bash
git add <touched files>
git commit -m "refactor(hw): consolidate SystemCounter, RtcAlarmTimer, and SerialFifoCore"
```

---

### Task 3: Split `machine_config.hpp`, Add Declarative `BoardDescriptor` Registry, `ComputeDramBytes`, and Shared Boot Helpers

**Files:**
- Create: `src/machine/machine_config.hpp`
- Modify: `src/machine/platform_config.hpp` (`ComputeDramBytes`)
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp`
- Modify: `src/machine/board_factory.{hpp,cpp}`
- Modify: `src/machine/boot/boot_loader.cpp`
- Modify: `src/machine/boards/virt/virt_board.cpp`, `src/machine/boards/sifive_u/sifive_u_board.cpp`, `src/machine/boards/arm_virt/arm_virt_board.cpp`, `src/machine/boards/x86_q35/x86_q35_board.cpp`
- Modify: `src/main.cpp`
- Test: `tests/unit/test_machine_components.cpp`, `tests/unit/test_arm_virt_machine.cpp`, `tests/unit/test_x86_q35.cpp`, `tests/unit/test_fdt_boot.cpp`

**Interfaces:**
- Produces in `src/machine/platform_config.hpp`:
  - `Result<size_t> ComputeDramBytes(size_t ram_mb, uint64_t max_dram_bytes, std::string_view board_name)` (inline helper replacing 4 identical copies across all 4 boards).
- Produces `src/machine/machine_config.hpp` (included by `machine.hpp`):
  - `MachineConfig` with:
    - `std::optional<VirtioTransportMode> virtio_transport;` (replaces `virtio_transport` + `virtio_transport_explicit`)
    - `std::optional<uint32_t> virtio_fs_dax_mb;` (replaces `virtio_fs_dax_mb` + `virtio_fs_dax_explicit`)
    - `ConsoleMode console_mode = ConsoleMode::AUTO;` (removes redundant `console_virtio_explicit`)
    - `std::optional<VncConfig> vnc;` (replaces raw `std::string vnc_listen` + `display_width`/`display_height` split — `VncConfig` already holds `width` and `height`!)
    - `AudioConfig audio{};` (replaces raw `std::string audio_spec`, default `AudioBackendKind::NONE`)
    - Single-point resolution helpers on `MachineConfig::PlatformConfig`:
      - `VirtioTransportMode EffectiveVirtioTransport() const noexcept` (`virtio_transport.value_or(VirtioTransportMode::PCI)`)
      - `uint32_t EffectiveVirtioFsDaxMb() const noexcept` (`virtio_fs_dax_mb.value_or((exec_mode == ExecMode::HVF || exec_mode == ExecMode::KVM) ? 0U : kVirtioFsDefaultDaxMb)`)
- Produces in `src/machine/board_factory.hpp`:
  - `struct BoardDescriptor` table (queryable via `const BoardDescriptor* FindBoardDescriptor(GuestArch arch, BoardKind kind) noexcept`) declaring:
    `arch`, `kind`, `name`, `min_cpus`, `max_cpus`, `default_cpus`, `supports_pci_virtio`, `supports_mmio_virtio`, `supports_virtio_console`, `supports_virtio_gpu`, `supports_virtio_fs`, `supports_virtio_snd`, `supports_aia`, `supports_bios`, `supports_dtb`, `supports_htif`, `supports_hvf`, `supports_kvm`, and `create_fn`.
  - `ValidateBoardConfig(const MachineConfig& cfg)` drives ALL capability checks declaratively from `BoardDescriptor`, including:
    - Rejecting `cfg.runtime.enable_htif` whenever `!desc.supports_htif || is_hw_accel` (explicit `0.2.0` CLI/API rule from spec §2/§3.4!).
    - Rejecting `cfg.platform.virtio_transport.has_value()` on boards with `!desc.supports_pci_virtio && !desc.supports_mmio_virtio` (`sifive_u`), or when the requested transport is unsupported (`mmio` on `q35`).
    - Rejecting `ConsoleMode::VIRTIO` when `!desc.supports_virtio_console` (`sifive_u`), while allowing `AUTO`/`UART`.
    - Rejecting `cfg.platform.virtio_fs_dax_mb.has_value() && *cfg.platform.virtio_fs_dax_mb > 0U` under `HVF`/`KVM`.
- Refactors `src/machine/boot/boot_loader.cpp`:
  - Extracts internal shared `PlaceTopDownRegion(...)` and `LoadImageIntoDram(...)` helpers deduplicating DTB/initrd alignment, bounds checks, and file-read logic between RV64 (`LoadFirmwareBootImages`) and ARM64 (`LoadArm64BootImages`).

- [ ] **Step 1: Add & update failing tests in `tests/unit/test_machine_components.cpp` and `tests/unit/test_arm_virt_machine.cpp` / `tests/unit/test_x86_q35.cpp`**

Add tests in `tests/unit/test_machine_components.cpp`:
- `TEST(MachineComponentsTest, BoardDescriptorLookupAndValidationRules)`:
  - Verifies `FindBoardDescriptor` returns valid descriptors for `(RISCV64, VIRT)`, `(RISCV64, SIFIVE_U)`, `(AARCH64, VIRT)`, `(X86_64, Q35)` and `nullptr` for invalid pairs (`(X86_64, VIRT)`, `(AARCH64, Q35)`, `(RISCV64, Q35)`).
  - Verifies `ValidateBoardConfig` rejects `enable_htif = true` on `aarch64 virt` and `x86_64 q35` (new `0.2.0` rule), rejects explicit `virtio_transport = PCI` on `sifive_u`, rejects `ConsoleMode::VIRTIO` on `sifive_u` while allowing `AUTO`, and resolves `EffectiveVirtioFsDaxMb()` to `0` under `HVF`/`KVM` when `std::nullopt` while rejecting explicit `> 0`.
- `TEST(MachineComponentsTest, ComputeDramBytesBoundsAndOverflow)`:
  - Verifies valid MiB conversion, rejection of `0`, and rejection of values exceeding `max_dram_bytes` or overflowing `size_t`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_machine_tests -j 8`
Expected: FAIL (missing `FindBoardDescriptor`, `ComputeDramBytes`, `machine_config.hpp`, `std::optional` config fields).

- [ ] **Step 3: Implement `machine_config.hpp`, `BoardDescriptor`, `ComputeDramBytes`, `boot_loader.cpp` helpers, and update `main.cpp` + tests**

- Add `ComputeDramBytes` to `src/machine/platform_config.hpp` and replace the 4 per-board copies.
- Create `src/machine/machine_config.hpp` (`#include "host/audio/audio_config.hpp"`, `"host/display/vnc_config.hpp"`, `"host/fs/share_config.hpp"`, `"host/net/net_config.hpp"` — verify none of these headers pull forbidden third-party headers!).
- Rewrite `src/machine/board_factory.{hpp,cpp}` around `static constexpr` / static `BoardDescriptor` table + `FindBoardDescriptor` + declarative `ValidateBoardConfig` + table-driven `CreateBoard`.
- Update `src/main.cpp` to populate `cfg.platform.vnc` (merging `--display` width/height directly into `VncConfig`), `cfg.platform.audio`, `std::optional` `virtio_transport` / `virtio_fs_dax_mb` — eliminating duplicate DAX HVF/KVM logic and duplicate string parsing from `main.cpp` and `machine.cpp`!
- Deduplicate DTB/initrd placement helpers in `src/machine/boot/boot_loader.cpp`.
- Update the 4 test files (`test_machine_components.cpp`, `test_arm_virt_machine.cpp`, `test_x86_q35.cpp`, `test_fdt_boot.cpp`) to the new typed `MachineConfig` fields.

- [ ] **Step 4: Build, run full CTest + DAG + clang-format checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 3**

```bash
git add <touched files>
git commit -m "refactor(machine): add BoardDescriptor registry, machine_config.hpp, and shared boot helpers"
```

---

### Task 4: Extract `HostIoSession` RAII, Remove RV64 Leftovers from `Machine`, and Unify Scoped Guards

**Files:**
- Create: `src/machine/host_io_session.hpp`, `src/machine/host_io_session.cpp`
- Modify: `src/machine/CMakeLists.txt`
- Modify: `src/machine/machine.{hpp,cpp}`, `src/machine/platform_board.hpp`, `src/machine/arch_cpu.hpp`
- Modify: `src/machine/arch/riscv/riscv_cpu.cpp`, `src/machine/boards/virt/virt_board.{hpp,cpp}`, `src/machine/boards/sifive_u/sifive_u_board.{hpp,cpp}`
- Modify: `src/machine/gdb_session_controller.cpp`, `src/machine/smp_coordinator.cpp`
- Test: `tests/unit/test_machine_elf.cpp`, `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Produces `HostIoSession` (`src/machine/host_io_session.{hpp,cpp}`):
  - Owns `io_loop_`, `console_`, `user_net_`, `vnc_server_`, `audio_backend_` in strict reverse-destruction order (`audio_` -> `vnc_` -> `user_net_` -> `console_` -> `io_loop_`).
  - `Status InitBackends(const MachineConfig::PlatformConfig& platform, spdlog::logger* logger)`
  - `Status CreateEventLoop()`
  - `Status AttachAndStart(PlatformBoard& board, ConsoleCallbacks... )` (atomically rolls back all already-attached watchers if `io_loop_->Start()` fails!)
  - `void DetachAndStop(PlatformBoard* board, GdbSessionController* gdb, bool drain_async_io, bool shutdown_async_io)` (single source of truth used by `Machine::Run()` cleanup, warm reboot, and `~Machine()`!).
  - Clean accessors (`IoLoop()`, `Console()`, `UserNet()`, `Vnc()`, `Audio()`, `BoundHostFwdPorts()`, `VncBoundPort()`).
- Modifies `PlatformBoard` (`src/machine/platform_board.hpp`):
  - Adds optional arch-neutral host-exit polling hooks:
    - `virtual bool HasHostExitHook(bool /*enable_htif*/) const noexcept { return false; }`
    - `virtual bool PollHostExit(bool /*enable_htif*/, int& /*exit_code_out*/) const noexcept { return false; }`
  - Implemented on `VirtBoard` and `SifiveUBoard` (using `std::atomic_ref<uint64_t>` on `boot_info_.tohost_addr` when `enable_htif` is true), removing HTIF knowledge from `machine.cpp`.
- Modifies `Machine` (`src/machine/machine.{hpp,cpp}`):
  - Removes `Machine::kDramBase`, `Machine::Csrs()`, `class CsrBank;` forward declaration, and `RiscvCsrsFromArchCpu` (from `arch_cpu.hpp` & `riscv_cpu.cpp`).
  - Exposes arch-neutral `const ArchCpu& ArchCpuAt(uint32_t cpu_id = 0U) const noexcept;` (used by the two RV64 unit tests in `tests/unit/test_machine_elf.cpp` via `static_cast<const RiscvCpu&>(machine.ArchCpuAt()).Csrs()`).
- Unifies scoped guards:
  - `WatchpointSuppressGuard` RAII in `src/machine/gdb_session_controller.cpp` (replaces all 3 manual `SetSuppressWatchpointsOnce(true)`/`(false)` pairs).
  - `IdleSafepointGuard` RAII in `src/machine/smp_coordinator.cpp` (replaces duplicate `PoweredOffSafepointGuard` and `WfiSafepointGuard`, updating doc comments in `platform_board.hpp` / `arch_cpu.hpp`).

- [ ] **Step 1: Add & update tests in `tests/unit/test_machine_elf.cpp` and `tests/unit/test_machine_components.cpp`**

- In `tests/unit/test_machine_elf.cpp`: migrate the 2 `machine.Csrs()` call sites (lines 462, 1130-1131) to `static_cast<const prism::RiscvCpu&>(machine.ArchCpuAt()).Csrs()` (including `machine/arch/riscv/riscv_cpu.hpp`), and remove any `Machine::kDramBase` references.
- In `tests/unit/test_machine_components.cpp`: add `TEST(MachineComponentsTest, HostIoSessionLifecycleAndIdempotentStop)` verifying `HostIoSession` creation, `CreateEventLoop()`, `DetachAndStop()` idempotency (calling twice + destructor does not crash or deadlock).

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_machine_tests -j 8`
Expected: FAIL (missing `HostIoSession` and `Machine::ArchCpuAt`).

- [ ] **Step 3: Implement `HostIoSession`, `PlatformBoard::PollHostExit`, remove RV64 leftovers from `Machine`, and unify guards**

- Create `src/machine/host_io_session.{hpp,cpp}` and register in `src/machine/CMakeLists.txt`.
- Refactor `Machine` (`src/machine/machine.{hpp,cpp}`) to own `HostIoSession host_io_` (declared BEFORE `hv_vm_`, `board_`, `shared_tb_store_`, `cpus_`, `smp_`, `gdb_` so destruction order stays 100% identical to before!). Replace the 3 teardown blocks in `~Machine()` and `Machine::Run()` with `host_io_.DetachAndStop(...)`.
- Move HTIF `tohost` polling into a tiny `PollRiscvHtifTohost(const AddressSpace&, std::optional<Addr>, int&)` helper in `src/machine/arch/riscv/riscv_cpu.hpp` (already included by both `virt_board.cpp` and `sifive_u_board.cpp`, avoiding cross-board includes and duplication), called from `VirtBoard::PollHostExit` and `SifiveUBoard::PollHostExit`.
- Remove `Machine::kDramBase`, `Machine::Csrs()`, `RiscvCsrsFromArchCpu`.
- Add `WatchpointSuppressGuard` in `gdb_session_controller.cpp` and merge `PoweredOffSafepointGuard`/`WfiSafepointGuard` → `IdleSafepointGuard` in `smp_coordinator.cpp`.

- [ ] **Step 4: Build, run full verification gate (CTest + DAG + script tests + clang-format)**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
python3 -m unittest discover -s tests/scripts && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS, 0 DAG violations, 51/51 script tests PASS, 0 formatting diffs.

- [ ] **Step 5: Commit Task 4**

```bash
git add <touched files>
git commit -m "refactor(machine): extract HostIoSession, remove RV64 Machine leaks, and unify guards"
```
