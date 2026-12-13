# `prism-rv` Architecture Consolidation & CMake Target Rationalization Design

**Date:** 2026-12-13  
**Status:** Implemented (417/417 CTest unit & diff tests, 32/32 Python script tests, 209 ISA opcodes, 0 DAG/hygiene violations, clang-format clean, `-DPRISM_WARNINGS_AS_ERRORS=ON`)

---

## 1. Intent, Goals, Non-Goals & Constraints

### Why Now
After rapid feature iteration (SMP JIT, Sv39/48/57 MMU, AIA/IMSIC, PCIe ECAM/MSI-X, VirtIO-GPU/Input/VNC, VirtIO-snd, VirtIO-fs DAX/multi-queue, and `sifive_u` SoC parity), `prism-rv`'s module layout and build graph have become difficult to read and reason about:

1. **Fragmented CMake libraries (14 `STATIC` libraries in a 646-line root `CMakeLists.txt`):**
   - 16 top-level `src/` directories map almost 1:1 to 14 static libraries, producing numerous 1–4 file micro-libraries: `prism_io` (1 `.cpp`), `prism_pci` (2 `.cpp`), `prism_runtime` (2 `.cpp`, 0 `.hpp`), `prism_net` (2 `.cpp`), `prism_audio` (2 `.cpp`), `prism_display` (4 `.cpp`), `prism_debug` (4 `.cpp`).
   - `prism_runtime` declares its API in `src/core/runtime_helpers.hpp` while implementing it in `src/runtime/`, forcing 5 downstream targets to manually link `prism_runtime`.
   - `prism_machine` publicly exports 6 libraries (`prism_audio`, `prism_core`, `prism_display`, `prism_fs`, `prism_io`, `prism_net`) merely to expose config structs in `machine.hpp`.
2. **Counter-intuitive 6-layer DAG driven by dependency workarounds rather than domain semantics:**
   - All five host backends (`io`, `fs`, `net`, `display`, `audio`) are split across two unrelated layers: `audio`/`display`/`net` sit at Layer 3 solely because their pure abstract interfaces (`AudioSink`, `DisplaySink`, `NetBackend`) were placed inside `src/devices/` (plus `vnc_server.cpp` pulling Linux evdev constants from `devices/virtio_input.hpp`), while `fs` and `io` sit at Layer 1.
   - `src/core/` has accumulated non-core items (`virt_map.hpp`, `sifive_u_map.hpp`, `platform_config.hpp` with VirtIO-fs queue/DAX limits, and Layer 2's `runtime_helpers.hpp`) solely to keep the include DAG acyclic.
3. **Flat peripheral dump & scattered board definitions:**
   - `src/devices/` holds 72 files (15,341 LOC) in a single flat directory mixing interrupt controllers, VirtIO transports/devices, 13 SiFive FU540 peripherals, generic UART/RTC, and host backend interfaces.
   - Understanding a single board (`virt` or `sifive_u`) requires jumping across 4 top-level directories (`src/core/*_map.hpp`, `src/devices/`, `src/loader/*_fdt.*`, `src/machine/*_board.*`).
4. **Leaky board abstractions & config duplication:**
   - `VirtBoardConfig` duplicates `PlatformBoardConfig` field-for-field.
   - `PlatformBoard::BindHostBackends(UserNetBackend*, VncServer*)` exposes concrete Layer 3 backend classes instead of abstract `NetBackend*` and `DisplaySink*`.
   - `src/main.cpp` includes `sifive_u_map.hpp` and hardcodes `sifive_u` default hart logic instead of letting `BoardFactory` own board defaults.

### Goals
1. **Human-Comprehensible Domain Architecture (6 top-level modules, 6 CMake static libraries, 4 library layers + CLI):**
   - Collapse 16 top-level `src/` directories and 14 static libraries into **6 cohesive domain modules / libraries**: `core`, `jit`, `host`, `debug`, `hw`, `machine`, plus the thin `prism-rv` CLI executable (`src/main.cpp`).
   - Group internal files cleanly into domain subdirectories (`core/{cpu,mmu,runtime}`, `jit/{ir,frontend,backend}`, `host/{io,fs,net,display,audio}`, `hw/{intc,pci,virtio,sifive,misc}`, `machine/{boot,boards/virt,boards/sifive_u}`).
   - Make each board (`virt`, `sifive_u`) self-contained inside `src/machine/boards/<board>/` (`*_map.hpp`, `*_fdt.{hpp,cpp}`, `*_board.{hpp,cpp}`).
2. **Clean Host/Hardware & Board Abstractions:**
   - Move `AudioSink`, `DisplaySink` (+ `prism::evdev` input event constants), and `NetBackend` to `src/host/`, unifying all host backends in Layer 1 (`prism_host`) with zero dependency on `hw/`.
   - Evict board memory maps (`virt_map.hpp`, `sifive_u_map.hpp`), VirtIO-fs limits, and CLI board/transport enums out of `src/core/`.
   - Eliminate `VirtBoardConfig` in favor of `PlatformBoardConfig`, switch `PlatformBoard::BindHostBackends` to abstract `NetBackend*` / `DisplaySink*`, and move board-default hart resolution out of `src/main.cpp` into `BoardFactory`.
3. **Modular, Readable CMake Build:**
   - Split the 646-line root `CMakeLists.txt` into a concise root file, per-module `src/<module>/CMakeLists.txt` files, and `tests/CMakeLists.txt`.
   - Keep `prism_machine`'s public link surface minimal (`PUBLIC prism_core prism_host`) and scope `-fno-strict-aliasing` strictly to the translation units/targets that require `std::atomic_ref` over byte-backed buffers.
4. **Automated Enforcement & Zero Behavioral Regressions:**
   - Upgrade `scripts/check_include_dag.py` to enforce the new 4-layer top-level DAG **plus** targeted intra-module layering rules (preventing internal rot inside the consolidated libraries).
   - Maintain 100% functional, CLI, and performance parity: all CTest unit/diff tests, Python script tests, `clang-format`, and `check_include_dag.py --verbose` pass with `-DPRISM_WARNINGS_AS_ERRORS=ON`.

### Non-Goals
- **No new emulation features or behavioral changes:** ISA semantics, JIT codegen, MMU, peripheral register maps, FDT output, CLI flags, and exit codes remain identical.
- **No refactoring of `Machine::Run()` execution loop or `Machine` member ownership into a DI container:** Keep `Machine`'s proven deterministic teardown order and hot-path logic intact; only clean up the concrete board/config leaks specified in Section 3.
- **No renaming of public C++ namespaces or core class names:** Everything stays in `namespace prism` (and existing sub-namespaces `prism::virt_map`, `prism::sifive_u_map`, etc.) so diffs stay focused on module boundaries rather than symbol churn.
- **No changes to `vcpkg.json` dependencies or `CMakePresets.json` preset names.**

### Anti-Goals
- Do **not** merge everything into a single monolithic `libprism.a` (loses compile/link hygiene and third-party dependency containment for `asmjit`, `capstone`, `libslirp`, `libuv`, `libfdt`, `elfio`, `softfloat`).
- Do **not** allow intra-module spaghetti inside consolidated libraries (e.g., `jit/ir` including `jit/backend`, `hw/` including concrete `VncServer`/`IoEventLoop`, or `boards/virt` including `boards/sifive_u`).
- Do **not** break `scripts/linux_tools/` or `.github/workflows/ci.yml` paths (`src/jit/frontend/rv64_isa.def`, `prism-rv` executable path, preset names).

### Constraints
- **Toolchain & Platforms:** C++20, Apple Clang (macOS arm64), GCC & Clang (Linux arm64/x86_64), `-Wall -Wextra -Wpedantic -Werror` in CI, ASan/UBSan and TSan clean.
- **Third-Party Header Containment:** Preserve strict prohibition of `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`, `spdlog/*`, `AudioToolbox/*` in all `src/**/*.hpp`, and `asmjit/` strictly confined to `src/jit/backend/`.
- **Strict Aliasing Safety:** Preserve `-fno-strict-aliasing` wherever `std::atomic_ref<uint16_t/uint32_t/uint64_t>` aliases `uint8_t`-backed guest DRAM, host mmap DAX buffers, or JIT executable buffers.

---

## 2. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Domain-Driven Consolidation (6 Modules / 6 Static Libs, 4 Library Layers + CLI)** | Reorganize `src/` into `core`, `jit`, `host`, `debug`, `hw`, `machine` (+ `main.cpp`). Unify all host backends + abstract contracts under `host/`. Group `hw/` by hardware family and `machine/boards/<board>/` by board. Clean up `core/`, `PlatformBoard`, `VirtBoardConfig`, and split CMake by module. | Clearest mental model (14 → 6 libs, 16 → 6 top-level dirs, 6 → 4 lib layers); eliminates Layer 1/Layer 3 host split and 4-directory board scatter; keeps all heavy third-party deps isolated in their natural libraries. Larger mechanical file-move diff, fully verified by compiler + `check_include_dag.py` + CTest. | **Selected** |
| **B. Moderate Consolidation (8–9 Modules / Libs)** | Merge host backends (`prism_host`), `pci` into `hw`, and `loader` into `machine`, but keep `core`, `mmu`, `ir`, `frontend`, `jit` as separate top-level dirs and static libs. | Smaller diff (~40% fewer moved files) and keeps `ir`/`frontend`/`jit` as separate CMake link targets, but retains 8–9 top-level modules and forces `runtime_helpers.hpp` to remain split from its implementation. | Rejected |
| **C. Minimal 5 Libs (Absorb `debug` into `core` or `machine`)** | Same as A, except dissolve `prism_debug` by moving Capstone disassembler into `jit`/`core` and GDB RSP into `machine`. | One fewer static library, but couples Capstone (`capstone::capstone`) into `prism_core` or `prism_jit` even though disassembler & GDB RSP are clean, independent diagnostic tooling. | Rejected |

---

## 3. Detailed Architectural Design

### 3.1 Target Layering & Module DAG

```mermaid
flowchart TD
    L4["Layer 4 (CLI): src/main.cpp -> prism-rv"]
    L3["Layer 3: src/machine/ -> prism_machine<br/>(Machine, SMP, Console, GDB ctrl, boot/, boards/virt/, boards/sifive_u/)"]
    L2["Layer 2: src/hw/ -> prism_hw<br/>(intc/, pci/, virtio/, sifive/, misc/)"]
    L1J["Layer 1: src/jit/ -> prism_jit<br/>(ir/, frontend/, backend/{arm64,x86_64}/)"]
    L1H["Layer 1: src/host/ -> prism_host<br/>(io/, fs/, net/, display/, audio/ + backend contracts)"]
    L1D["Layer 1: src/debug/ -> prism_debug<br/>(Capstone disassembler, GDB RSP stub & target XML)"]
    L0["Layer 0: src/core/ -> prism_core<br/>(base types/Status/MmioDevice, cpu/, mmu/, runtime/)"]

    L4 --> L3
    L4 --> L1H
    L4 --> L0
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

**Top-level `ALLOWED_EDGES` (6 modules + CLI `.`):**
- **Layer 0:** `core -> {}`
- **Layer 1:** `debug -> {core}`, `host -> {core}`, `jit -> {core}`
- **Layer 2:** `hw -> {core, host}`
- **Layer 3:** `machine -> {core, debug, host, hw, jit}`
- **Layer 4:** `. (src/main.cpp) -> {core, host, machine}`

### 3.2 Complete File Migration & Directory Layout

#### Module 1: `src/core/` (`prism_core` STATIC)
Consolidates base contracts, RV64 CPU architectural state, physical memory/MMU, and C-ABI runtime helpers (reuniting `runtime_helpers.hpp` with `runtime_helpers.cpp` and `fp_helpers.cpp`).

| New Path | Old Path | Notes |
|---|---|---|
| `src/core/types.hpp` | `src/core/types.hpp` | Absorbs `inline constexpr uint32_t kMaxHarts = 8U;` (evicted from `platform_config.hpp`) |
| `src/core/status.hpp` | `src/core/status.hpp` | Unchanged |
| `src/core/mmio_device.hpp` | `src/core/mmio_device.hpp` | Unchanged |
| `src/core/host_entropy.{hpp,cpp}` | `src/core/host_entropy.{hpp,cpp}` | Unchanged |
| `src/core/stats.hpp` | `src/core/stats.hpp` | Unchanged |
| `src/core/cpu/aia_interface.hpp` | `src/core/aia_interface.hpp` | Absorbs `enum class AiaMode : uint8_t { NONE, APLIC, APLIC_IMSIC };` (pure RISC-V AIA mode enum) |
| `src/core/cpu/cpu_state.hpp` | `src/core/cpu_state.hpp` | Moved to `cpu/` |
| `src/core/cpu/csr.{hpp,cpp}` | `src/core/csr.{hpp,cpp}` | Moved to `cpu/` |
| `src/core/cpu/isa_config.{hpp,cpp}` | `src/core/isa_config.{hpp,cpp}` | Moved to `cpu/` |
| `src/core/cpu/pmp_unit.{hpp,cpp}` | `src/core/pmp_unit.{hpp,cpp}` | Moved to `cpu/` |
| `src/core/cpu/tb_spec_flags.hpp` | `src/core/tb_spec_flags.hpp` | Moved to `cpu/` |
| `src/core/cpu/trap.{hpp,cpp}` | `src/core/trap.{hpp,cpp}` | Moved to `cpu/` |
| `src/core/cpu/trigger_unit.{hpp,cpp}` | `src/core/trigger_unit.{hpp,cpp}` | Moved to `cpu/` |
| `src/core/cpu/watchpoint.hpp` | `src/core/watchpoint.hpp` | Moved to `cpu/` |
| `src/core/mmu/address_space.{hpp,cpp}` | `src/mmu/address_space.{hpp,cpp}` | Merged from `src/mmu/` |
| `src/core/mmu/dram_atomic.hpp` | `src/mmu/dram_atomic.hpp` | Merged from `src/mmu/` |
| `src/core/mmu/guest_memory_inspector.{hpp,cpp}` | `src/mmu/guest_memory_inspector.{hpp,cpp}` | Merged from `src/mmu/` |
| `src/core/mmu/mmu.{hpp,cpp}` | `src/mmu/mmu.{hpp,cpp}` | Merged from `src/mmu/` |
| `src/core/mmu/page_table_walker.{hpp,cpp}` | `src/mmu/page_table_walker.{hpp,cpp}` | Merged from `src/mmu/` |
| `src/core/mmu/soft_tlb.{hpp,cpp}` | `src/mmu/soft_tlb.{hpp,cpp}` | Merged from `src/mmu/` |
| `src/core/runtime/runtime_helpers.{hpp,cpp}` | `src/core/runtime_helpers.hpp`, `src/runtime/runtime_helpers.cpp` | Header & implementation reunited |
| `src/core/runtime/fp_helpers.cpp` | `src/runtime/fp_helpers.cpp` | Merged from `src/runtime/` |

**Evicted from `src/core/`:**
- `src/core/virt_map.hpp` → `src/machine/boards/virt/virt_map.hpp`
- `src/core/sifive_u_map.hpp` → `src/machine/boards/sifive_u/sifive_u_map.hpp`
- `src/core/platform_config.hpp` → split cleanly:
  - `kMaxHarts` → `src/core/types.hpp`
  - `AiaMode` → `src/core/cpu/aia_interface.hpp`
  - `kVirtioFs*` constants → `src/host/fs/share_config.hpp`
  - `BoardKind`, `VirtioTransportMode`, `BoardKindName()`, `ParseBoardKind()` → `src/machine/platform_config.hpp`

#### Module 2: `src/jit/` (`prism_jit` STATIC + `prism_isa_codegen` INTERFACE)
Unifies the three stages of the RV64 translation and execution compiler pipeline into one cohesive library with explicit stage subdirectories:

| New Path | Old Path |
|---|---|
| `src/jit/ir/*` | `src/ir/*` (all 13 files: `ir_block.hpp`, `ir_builder.*`, `ir_interpreter.*`, `ir_op.hpp`, `ir_ops.def`, `ir_optimizer.*`, `ir_printer.*`, `ir_verifier.*`) |
| `src/jit/frontend/*` | `src/frontend/*` (all 18 files: `rv64_isa.def`, `decoded_inst.hpp`, `decode_table.*`, `rvc_decoder.*`, `trans_*`, `translator.*`) |
| `src/jit/backend/*` | `src/jit/*.{hpp,cpp}`, `src/jit/arm64/*`, `src/jit/x86_64/*` (all 44 files, keeping `backend/arm64/` and `backend/x86_64/`) |

**ISA codegen paths (`prism_isa_codegen`):**
- Input: `src/jit/frontend/rv64_isa.def`
- Generated outputs:
  - `${PRISM_GENERATED_DIR}/jit/frontend/rv64_opcodes_gen.hpp`
  - `${PRISM_GENERATED_DIR}/jit/frontend/rv64_decode_table_gen.hpp`
  - `${PRISM_GENERATED_DIR}/tests/rv64_asm_gen.hpp`
- Update `scripts/gen_decoder.py` comments, `tests/scripts/test_gen_decoder.py`, and `.github/workflows/ci.yml` line 60 to point at `src/jit/frontend/rv64_isa.def`.

#### Module 3: `src/host/` (`prism_host` STATIC)
Unifies all five host I/O & platform backends AND their abstract contracts in Layer 1:

| New Path | Old Path | Notes |
|---|---|---|
| `src/host/io/io_event_loop.{hpp,cpp}` | `src/io/io_event_loop.{hpp,cpp}` | `libuv` pImpl event loop |
| `src/host/fs/*` | `src/fs/*` | `share_config.hpp` owns `kVirtioFsMaxSharesMmio` (`4`), `kVirtioFsMaxSharesPci` (`16`), `kVirtioFsMaxRequestQueues` (`16`), `kVirtioFsAutoMaxQueues` (`4`), `kVirtioFsDefaultDaxMb` (`64`), `kVirtioFsMinDaxMb` (`2`), `kVirtioFsMaxDaxMb` (`1024`) — removes `virt_map.hpp` dependency |
| `src/host/net/net_backend.hpp` | `src/devices/net_backend.hpp` | Abstract `NetBackend` contract |
| `src/host/net/net_config.{hpp,cpp}` | `src/net/net_config.{hpp,cpp}` | `libslirp` config & parser |
| `src/host/net/user_net_backend.{hpp,cpp}` | `src/net/user_net_backend.{hpp,cpp}` | Concrete `libslirp` backend |
| `src/host/display/display_backend.hpp` | `src/devices/display_backend.hpp` | Abstract `DisplaySink` + `InputEvent` + `namespace prism::evdev` Linux input constants (`kEvSyn`, `kSynReport`, `kEvKey`, `kEvRel`, `kEvAbs`, `kAbsX`, `kAbsY`, `kRelWheel`, `kBtnLeft`, `kBtnMiddle`, `kBtnRight`, `kTabletAbsMax = 32767U`) |
| `src/host/display/vnc_*.{hpp,cpp}` | `src/display/vnc_*.{hpp,cpp}` | `vnc_server.cpp` uses `prism::evdev::*` instead of `#include "devices/virtio_input.hpp"` — zero dependency on `hw/` |
| `src/host/audio/audio_backend.hpp` | `src/devices/audio_backend.hpp` | Abstract `AudioSink` contract |
| `src/host/audio/audio_config.{hpp,cpp}` | `src/audio/audio_config.{hpp,cpp}` | Audio CLI spec parser |
| `src/host/audio/host_audio_backend.{hpp,cpp}` | `src/audio/host_audio_backend.{hpp,cpp}` | CoreAudio / paced null / WAV backend |

#### Module 4: `src/debug/` (`prism_debug` STATIC)
Unchanged directory location (`disassembler.{hpp,cpp}`, `gdb_rsp.{hpp,cpp}`, `gdb_stub.{hpp,cpp}`, `gdb_target.hpp`, `gdb_target_xml.{hpp,cpp}`), updated `#include` paths to `core/cpu/*`.

#### Module 5: `src/hw/` (`prism_hw` STATIC)
Merges `src/pci/` and `src/devices/` and eliminates the 72-file flat directory by grouping peripherals by hardware domain:

| Subdirectory | Files Moved Here |
|---|---|
| `src/hw/intc/` | `irq_controller.hpp`, `clint.{hpp,cpp}`, `plic.{hpp,cpp}`, `aplic.{hpp,cpp}`, `imsic.{hpp,cpp}`, `aia_controller.{hpp,cpp}` |
| `src/hw/pci/` | `pci_device.{hpp,cpp}`, `pci_host.{hpp,cpp}` |
| `src/hw/virtio/` | `async_io_pool.{hpp,cpp}`, `virtio_async_dispatcher.{hpp,cpp}`, `virtio_transport.{hpp,cpp}`, `virtio_mmio.{hpp,cpp}`, `virtio_pci.{hpp,cpp}`, `virtio_blk.{hpp,cpp}`, `virtio_console.{hpp,cpp}`, `virtio_fs.{hpp,cpp}`, `virtio_gpu.{hpp,cpp}`, `virtio_input.{hpp,cpp}`, `virtio_net.{hpp,cpp}`, `virtio_rng.{hpp,cpp}`, `virtio_snd.{hpp,cpp}` |
| `src/hw/sifive/` | `sifive_ccache.{hpp,cpp}`, `sifive_gpio.{hpp,cpp}`, `sifive_lim_sram.{hpp,cpp}`, `sifive_otp.{hpp,cpp}`, `sifive_pdma.{hpp,cpp}`, `sifive_prci.{hpp,cpp}`, `sifive_pwm.{hpp,cpp}`, `sifive_qspi.{hpp,cpp}`, `sifive_test.{hpp,cpp}`, `sifive_uart.{hpp,cpp}`, `spi_slave.hpp`, `spi_nor_flash.{hpp,cpp}`, `sd_spi_card.{hpp,cpp}`, `cadence_gem.{hpp,cpp}` |
| `src/hw/misc/` | `console_device.hpp`, `uart16550.{hpp,cpp}`, `goldfish_rtc.{hpp,cpp}` |

Note on `hw/virtio/virtio_input.hpp`: retain `VirtioInputBackend::kEvKey`, `kTabletAbsMax`, etc. as `static constexpr` aliases to `prism::evdev::*` so existing device tests compile unchanged.  
Note on `hw/virtio/virtio_fs.hpp`: reference `prism::kVirtioFsMaxRequestQueues` from `host/fs/share_config.hpp` instead of `virt_map.hpp`.

#### Module 6: `src/machine/` (`prism_machine` STATIC)
Merges `src/loader/` into `src/machine/boot/` and groups each hardware board's map + FDT + assembly together:

| New Path | Old Path |
|---|---|
| `src/machine/platform_config.hpp` | Extracted from `src/core/platform_config.hpp` (`BoardKind`, `VirtioTransportMode`, `BoardKindName`, `ParseBoardKind`) |
| `src/machine/platform_board.hpp` | `src/machine/platform_board.hpp` |
| `src/machine/board_factory.{hpp,cpp}` | `src/machine/board_factory.{hpp,cpp}` |
| `src/machine/machine.{hpp,cpp}` | `src/machine/machine.{hpp,cpp}` |
| `src/machine/hart_context.{hpp,cpp}` | `src/machine/hart_context.{hpp,cpp}` |
| `src/machine/execution_engine.{hpp,cpp}` | `src/machine/execution_engine.{hpp,cpp}` |
| `src/machine/smp_coordinator.{hpp,cpp}` | `src/machine/smp_coordinator.{hpp,cpp}` |
| `src/machine/host_console.{hpp,cpp}` | `src/machine/host_console.{hpp,cpp}` |
| `src/machine/gdb_adapter.{hpp,cpp}` | `src/machine/gdb_adapter.{hpp,cpp}` |
| `src/machine/gdb_session_controller.{hpp,cpp}` | `src/machine/gdb_session_controller.{hpp,cpp}` |
| `src/machine/boot/boot_loader.{hpp,cpp}` | `src/loader/boot_loader.{hpp,cpp}` |
| `src/machine/boot/elf_loader.{hpp,cpp}` | `src/loader/elf_loader.{hpp,cpp}` |
| `src/machine/boot/fdt_builder.{hpp,cpp}` | `src/loader/fdt_builder.{hpp,cpp}` |
| `src/machine/boards/virt/virt_map.hpp` | `src/core/virt_map.hpp` |
| `src/machine/boards/virt/virt_fdt.{hpp,cpp}` | `src/loader/virt_fdt.{hpp,cpp}` |
| `src/machine/boards/virt/virt_board.{hpp,cpp}` | `src/machine/virt_board.{hpp,cpp}` |
| `src/machine/boards/sifive_u/sifive_u_map.hpp` | `src/core/sifive_u_map.hpp` |
| `src/machine/boards/sifive_u/sifive_u_fdt.{hpp,cpp}` | `src/loader/sifive_u_fdt.{hpp,cpp}` |
| `src/machine/boards/sifive_u/sifive_u_board.{hpp,cpp}` | `src/machine/sifive_u_board.{hpp,cpp}` |

### 3.3 Abstraction & Interface Cleanups

1. **Eliminate `VirtBoardConfig` duplication (`src/machine/boards/virt/virt_board.{hpp,cpp}`):**
   - Remove `struct VirtBoardConfig` and `VirtBoard::CreateFromPlatformConfig()`.
   - `VirtBoard::Create(const PlatformBoardConfig& cfg)` becomes the single factory method, matching `SifiveUBoard::Create(const PlatformBoardConfig& cfg)`.
   - Update `tests/unit/test_machine_components.cpp` to construct `PlatformBoardConfig` directly (removing `VirtBootInfo` alias or keeping `using VirtBootInfo = PlatformBootInfo;` only if tests use it — builder's call; migrating to `PlatformBootInfo` is cleaner).
2. **Decouple `PlatformBoard` from concrete host backend implementations (`src/machine/platform_board.hpp`):**
   - Change `virtual void BindHostBackends(UserNetBackend*, VncServer*) {}` to `virtual void BindHostBackends(NetBackend* /*net_backend*/, DisplaySink* /*display_sink*/) {}`.
   - `VirtBoard::BindHostBackends` and `SifiveUBoard::BindHostBackends` operate strictly on `NetBackend*` and `DisplaySink*`, removing `#include "host/net/user_net_backend.hpp"` and `#include "host/display/vnc_server.hpp"` from both board `.cpp` files.
   - `Machine::Create` passes `machine->user_net_.get()` and `machine->vnc_server_.get()` (implicit upcast to `NetBackend*` / `DisplaySink*`).
3. **Centralize board default hart counts in `BoardFactory` (`src/machine/board_factory.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`, `src/main.cpp`):**
   - *(Author's call to preserve 100% C++ API & test compatibility:)* Keep `MachineConfig::PlatformConfig::num_harts = 1U` as the struct default, keep `num_harts == 0U` rejected with `ErrorCode::INVALID_ARGUMENT` in `Machine::Create` / `ValidateBoardConfig(const MachineConfig&)` (preserving `SmpTest.ConfigValidationRejectsOutOfRangeHarts` and direct `ValidateBoardConfig` tests unchanged).
   - Expose `uint32_t DefaultHartCountForBoard(BoardKind kind) noexcept` (declared in `src/machine/machine.hpp` or `src/machine/platform_config.hpp`, implemented in `src/machine/board_factory.cpp`, returning `1U` for `BoardKind::VIRT` and `sifive_u_map::kDefaultHarts` (`2U`) for `BoardKind::SIFIVE_U`).
   - In `src/main.cpp`, remove `#include "core/sifive_u_map.hpp"` and the `if (board_kind == SIFIVE_U)` special case; when `smp_opt->count() == 0U`, call `cfg.platform.num_harts = prism::DefaultHartCountForBoard(cfg.platform.board_kind);`.
   - Remove `#include "core/virt_map.hpp"` from `src/machine/machine.hpp` (`Machine::kDramBase = 0x8000'0000ULL` is the standard RISC-V DRAM base shared by both boards, and `virtio_fs_dax_mb` defaults to `kVirtioFsDefaultDaxMb` from `host/fs/share_config.hpp`).
   - Replace `prism::virt_map::VirtioTransportMode` and `prism::virt_map::AiaMode` references in `src/main.cpp` with `prism::VirtioTransportMode` and `prism::AiaMode`.

### 3.4 CMake Modularization & Target Dependency Graph

Split the 646-line root `CMakeLists.txt` into:
- `CMakeLists.txt` (root: project/C++20, `find_package`/pkg-config, `prism_libuv`, `prism_libfdt`, `prism_warnings`, `add_subdirectory(src)`, `prism-rv` executable, `enable_testing()` + `add_subdirectory(tests)`).
- `src/CMakeLists.txt` (adds the 6 module subdirectories in topological order).
- 6 per-module CMake files (`src/core/CMakeLists.txt`, `src/jit/CMakeLists.txt`, `src/host/CMakeLists.txt`, `src/debug/CMakeLists.txt`, `src/hw/CMakeLists.txt`, `src/machine/CMakeLists.txt`).
- `tests/CMakeLists.txt` (helper `prism_add_unit_test_target` + 6 layered test executables).

**Library Link Matrix (6 `STATIC` + 4 `INTERFACE` targets):**

| Target | Kind | `PUBLIC` Links | `PRIVATE` Links | `-fno-strict-aliasing` Scope |
|---|---|---|---|---|
| `prism_core` | `STATIC` | `fmt::fmt`, `Threads::Threads` (`PUBLIC` include dir `${PROJECT_SOURCE_DIR}/src`) | `berkeley-softfloat-riscv::softfloat`, `prism_warnings` | `core/mmu/*.cpp`, `core/runtime/runtime_helpers.cpp` (via `set_source_files_properties` or `prism_core PRIVATE` — see below) |
| `prism_isa_codegen` | `INTERFACE` | Include `${PRISM_GENERATED_DIR}`, depends on `prism_generate_isa` | — | — |
| `prism_jit` | `STATIC` | `prism_core`, `prism_isa_codegen`, `unordered_dense::unordered_dense` (`PUBLIC` compile def `PRISM_HOST_ARM64=1` / `PRISM_HOST_X86_64=1`) | `asmjit::asmjit`, `prism_warnings`, `${PRISM_JIT_EXTRA_LIBS}` | `jit/backend/code_cache.cpp` (or `prism_jit PRIVATE`) |
| `prism_host` | `STATIC` | `prism_core`, `unordered_dense::unordered_dense` | `prism_libuv`, `PkgConfig::SLIRP`, `${PRISM_AUDIO_EXTRA_LIBS}`, `prism_warnings` | `host/fs/dax_window.cpp` |
| `prism_debug` | `STATIC` | `prism_core` | `capstone::capstone`, `spdlog::spdlog`, `prism_warnings` | None |
| `prism_hw` | `STATIC` | `prism_core`, `prism_host` | `prism_warnings` | `prism_hw PRIVATE` (VirtIO rings & DMA use `std::atomic_ref` over `uint8_t` DRAM) |
| `prism_machine` | `STATIC` | `prism_core`, `prism_host` | `prism_jit`, `prism_hw`, `prism_debug`, `elfio::elfio`, `prism_libfdt`, `spdlog::spdlog`, `prism_warnings` | `machine/machine.cpp` (HTIF `tohost` polling) |
| `prism-rv` | `EXEC` | — | `CLI11::CLI11`, `prism_machine`, `prism_warnings` | None |

> **Strict-aliasing note:** Applying `-fno-strict-aliasing` via `set_source_files_properties` on the specific `.cpp` files (or at target level for `prism_core`/`prism_hw`/`prism_jit` where headers like `core/mmu/dram_atomic.hpp` are inlined into `.cpp` TUs) is safe as long as every TU including `dram_atomic.hpp` or performing `std::atomic_ref` over `uint8_t*` receives it. Target-level `PRIVATE -fno-strict-aliasing` on `prism_core`, `prism_jit`, `prism_hw`, and `set_source_files_properties` on `host/fs/dax_window.cpp` and `machine/machine.cpp` guarantees zero missed inlined header instantiations.

**Layered Test Executables (`tests/CMakeLists.txt`):**

| Test Executable | Sources | Links (`PRIVATE`) | Purpose |
|---|---|---|---|
| `prism_core_tests` | `test_core`, `test_csr_trap`, `test_fp_helpers` | `prism_core`, `prism_debug` (`NO_STRICT_ALIASING`) | Pure L0/L1 CPU/CSR/trap/SoftFloat/disassembler |
| `prism_mmu_tests` | `test_mmu_tlb` | `prism_core`, `prism_hw` (`NO_STRICT_ALIASING`) | MMU/SoftTLB + MMIO bus routing |
| `prism_jit_tests` | `test_ir`, `test_decoder`, `test_translators`, `test_translator_tb`, `test_reg_alloc`, `test_jit_runtime`, `test_chaining`, `test_shared_tb_store` | `prism_jit`, `asmjit::asmjit` | Full IR + Frontend + JIT compiler & SMP TB store |
| `prism_hw_host_tests` | `test_aia`, `test_audio`, `test_devices`, `test_display`, `test_net`, `test_pci`, `test_sifive_u`, `test_virtio_fs` | `prism_hw`, `prism_host` (`NO_STRICT_ALIASING`) | All peripherals, PCI, AIA, SiFive, VirtIO, FUSE/DAX, net/display/audio |
| `prism_machine_tests` | `test_fdt_boot`, `test_gdb_stub`, `test_machine_components`, `test_machine_elf`, `test_smp` | `prism_machine`, `prism_jit`, `prism_hw`, `prism_debug`, `prism_isa_codegen`, `elfio::elfio` (`NO_STRICT_ALIASING`) | Full machine, boards, boot/FDT, GDB, SMP |
| `prism_diff_tests` | `tests/diff/test_ir_vs_jit.cpp` | `prism_jit`, `prism_debug` | Differential IR interpreter vs native JIT |

### 3.5 Upgraded Architectural Enforcement (`scripts/check_include_dag.py`)

Consolidating 16 directories into 6 must **not** weaken architectural hygiene. Update `scripts/check_include_dag.py` to enforce four automated gates:

1. **Top-Level 4-Layer Library DAG + CLI (`ALLOWED_EDGES`):**
   - `core -> {}`
   - `debug -> {core}`, `host -> {core}`, `jit -> {core}`
   - `hw -> {core, host}`
   - `machine -> {core, debug, host, hw, jit}`
   - `. -> {core, host, machine}`
   - Every top-level directory under `src/` must be registered.
2. **Intra-Module Layering Gates (prevents internal rot inside consolidated libraries):**
   - **`core/`:** root base files (`core/*.{hpp,cpp}`) cannot include `core/cpu/`, `core/mmu/`, or `core/runtime/`; `core/cpu/` cannot include `core/mmu/` or `core/runtime/`; `core/mmu/` cannot include `core/runtime/`.
   - **`jit/`:** `jit/ir/` cannot include `jit/frontend/` or `jit/backend/`; `jit/frontend/` cannot include `jit/backend/`; `jit/backend/` cannot include `jit/frontend/`.
   - **`hw/` → `host/` contract boundary:** `hw/` may include `host/fs/*` and the three abstract host contracts (`host/net/net_backend.hpp`, `host/display/display_backend.hpp`, `host/audio/audio_backend.hpp`), and is **forbidden** from including concrete host implementations (`host/io/*`, `host/net/user_net_backend.hpp`, `host/display/vnc_*.hpp`, `host/audio/host_audio_backend.hpp`).
   - **`machine/` board isolation:** `machine/boards/virt/` and `machine/boards/sifive_u/` cannot include each other; `machine/boot/` cannot include `machine/boards/`.
3. **Kahn's Topological Sort Acyclicity Gate:** Verifies both top-level policy and observed graphs are acyclic.
4. **Third-Party Header Hygiene:**
   - Unchanged forbidden headers in all `src/**/*.hpp`: `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`, `spdlog/*`, `AudioToolbox/*`.
   - `asmjit/` forbidden outside `src/jit/backend/`; inside `src/jit/backend/`, allowed only in `.cpp` files and the 4 internal headers (`jit/backend/jit_abi_offsets.hpp`, `jit/backend/trampoline_common.hpp`, `jit/backend/arm64/arm64_emitter.hpp`, `jit/backend/x86_64/x86_64_emitter.hpp`).

### 3.6 Documentation & CI Updates
- Update `.github/workflows/ci.yml`: point `gen_decoder.py --input` to `src/jit/frontend/rv64_isa.def`.
- Update `docs/architecture.md` (and any stale paths in `docs/*.md` / `README.md` that reference moved directories or the old 6-layer / 14-lib table) to accurately document the new 6-module / 4-layer architecture.

---

## 4. What Is Left to the Builder

- **Incremental commit / migration strategy:** Whether to execute the refactoring in staged compilable commits (e.g., (1) decouple `evdev`/host contracts & evict board maps from `core/`, (2) move directories + rewrite `#include` paths, (3) split CMakeLists + test targets, (4) clean up `VirtBoardConfig`/`BindHostBackends`/`BoardFactory` defaults, (5) update `check_include_dag.py` + CI + docs) or a tighter sequence, provided the final tree passes all checks cleanly.
- **Mechanical include rewriting & formatting:** Scripting the `#include` path updates across `src/` and `tests/`, updating header banner comments (`// core/cpu/csr.hpp ...`), and running `clang-format` across all modified files so CI's `clang-format --dry-run --Werror` gate passes.
- **Exact internal CMake variable naming and `set_source_files_properties` vs target-level `-fno-strict-aliasing`** (as long as all TUs using `std::atomic_ref` over byte buffers are covered under both GCC and Clang).
- **Verification suite:** Run `check_include_dag.py --verbose`, `gen_decoder.py --validate-only`, `tests/scripts` unit tests, `clang-format --dry-run --Werror`, and `cmake --preset default` + `ctest --preset default` (plus `asan-ubsan` / `tsan` presets if available locally).
