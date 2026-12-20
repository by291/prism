# `prism` System Architecture, Shared Runtime Substrate & Build Infrastructure

This document describes `prism`'s 6-module / 4-layer architecture, automated dependency and header-hygiene enforcement, shared arch-neutral CPU/MMU runtime substrate (`CpuState`, `SoftTlb`, `IoPortSpace`, `AddressSpace` with 2 MiB THP DRAM, `softfp` + `Float80`), `Machine` lifecycle and warm reboot flow, `libuv` host I/O loop, interactive TTY console, `libfdt` / `AcpiBuilder` boot infrastructure, and modular CMake build & test matrix across `riscv64`, `aarch64`, and `x86_64`.

---

## 1. Strict 6-Module / 4-Layer Architecture & Header Hygiene

`prism` organizes `src/` into **6 cohesive domain modules** mapped 1:1 to 6 CMake static libraries across 4 library layers plus a thin CLI entrypoint (`src/main.cpp`), ensuring lower layers remain independently testable, fast to compile, easy to navigate, and structurally free of circular dependencies or leaking third-party/OS headers.

```mermaid
flowchart TD
    L4["Layer 4 (CLI): src/main.cpp -> prism (--arch riscv64|aarch64|x86_64 --exec jit|ir-interp|hvf|kvm)"]
    L3["Layer 3: machine -> prism_machine<br/>(Machine, PlatformBoard, BoardFactory, ArchCpu, CpuContext, ExecutionEngine, SmpCoordinator,<br/>HostConsole, GdbSessionController, accel/, boot/{fdt,acpi,elf}, arch/{riscv,aarch64,x86_64}/, boards/{virt,sifive_u,arm_virt,x86_q35}/)"]
    L2["Layer 2: hw -> prism_hw<br/>(intc/{clint,plic,aplic,imsic,gicv3*,x86_apic}, pci/, virtio/, sifive/, x86/, misc/{uart16550,pl011,goldfish_rtc,pl031})"]
    L1J["Layer 1: jit -> prism_jit<br/>(ir/, frontend/{riscv,aarch64,x86_64}/, backend/{arm64,x86_64}/)"]
    L1H["Layer 1: host -> prism_host<br/>(io/, fs/, net/, display/, audio/, virt/{hvf,kvm}/)"]
    L1D["Layer 1: debug -> prism_debug<br/>(Capstone disassembler, arch-neutral GDB RSP stub & RV64 Target XML)"]
    L0["Layer 0: core -> prism_core<br/>(GuestArch & base contracts, cpu/ + softfp/Float80, mmu/ + IoPortSpace + 2 MiB THP DRAM, arch/{riscv,aarch64,x86_64}/)"]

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

Run `python3 scripts/check_include_dag.py --verbose` locally to verify architectural invariants across all 380+ source files and 2,700+ `#include` directives. The checker strips comments and raw string literals, resolves relative includes, and enforces four gates:

1. **Explicit Top-Level Module Allowlist (`ALLOWED_EDGES`):** Every top-level directory under `src/` must be registered; unregistered directories fail the gate.
   - **Layer 0:** `core -> {}`
   - **Layer 1:** `debug -> {core}`, `host -> {core}`, `jit -> {core}`
   - **Layer 2:** `hw -> {core, host}`
   - **Layer 3:** `machine -> {core, debug, host, hw, jit}`
   - **Layer 4:** `. (src/main.cpp) -> {core, host, machine}`
2. **Intra-Module Layering & Multi-Arch Isolation Gates:**
   - **`core/`:** strictly one-way root base ← `cpu/` ← `mmu/` ← `arch/<arch>/`. Generic `core/` never includes `core/arch/*`, and sibling `core/arch/{riscv,aarch64,x86_64}/` trees never include each other.
   - **`jit/`:** `ir/` ← `frontend/<arch>/` and `ir/` ← `backend/` (`frontend/` and `backend/` stay disjoint). `jit/ir/` and `jit/backend/` never include `core/arch/*`, and sibling `jit/frontend/{riscv,aarch64,x86_64}/` trees stay isolated.
   - **`debug/`:** arch-neutral `disassembler.*`, `gdb_rsp.*`, `gdb_stub.*`, and `gdb_target.hpp` never include `core/arch/*` (only `gdb_target_xml.*` may; AArch64 and `x86_64` XML generators live in `machine/arch/aarch64/` and `machine/arch/x86_64/x86_gdb.*`).
   - **`hw/` → `host/` contract boundary:** `hw/` may only include `host/fs/*` and the three pure abstract contracts (`host/audio/audio_backend.hpp`, `host/display/display_backend.hpp`, `host/net/net_backend.hpp`). Concrete host implementations (`host/io/*`, `host/virt/*`, `user_net_backend.hpp`, `vnc_*.hpp`, `host_audio_backend.hpp`) are forbidden in `hw/`.
   - **`machine/` multi-arch & board isolation:** generic `machine/*.{hpp,cpp}` (excluding `board_factory.cpp`) and `machine/boot/*` never include `core/arch/*`, `jit/frontend/*`, `hw/intc/*`, `machine/arch/*`, or `machine/boards/*`; concrete AArch64 hypervisor bridging is confined to `machine/accel/accel_execution_engine.cpp`; sibling `machine/arch/<arch>/` and `machine/boards/<board>/` trees never include each other (shared PCIe/VirtIO board wiring lives in `machine/boards/virtio_board_host.*`).
3. **Kahn's Topological Sort Acyclicity Gate:** Verifies both the declared policy and the live include graph are strictly acyclic.
4. **Third-Party & OS Header Hygiene:**
   - **Forbidden in all `src/**/*.hpp` headers:** `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`, `linux/kvm.h`, `asm/kvm.h`, and any `spdlog/*`, `AudioToolbox/*`, or `Hypervisor/*` header. OS, C, logging, audio, and hypervisor SDK headers remain strictly inside `.cpp` translation units behind pImpl or opaque contracts.
   - **`asmjit/` containment:** Forbidden outside `src/jit/backend/`; inside `src/jit/backend/`, permitted only in `.cpp` files and four internal emitter/trampoline headers (`jit_abi_offsets.hpp`, `trampoline_common.hpp`, `arm64/arm64_emitter.hpp`, `x86_64/x86_64_emitter.hpp`).

### CMake Visibility & Strict-Aliasing Discipline

- `prism_core` exports `PUBLIC fmt::fmt` and `Threads::Threads` only (the shared IEEE 754-2008 `softfp` engine in `src/core/cpu/softfp.{hpp,cpp}` is pure C++20 with zero external dependencies).
- `prism_jit` links `asmjit::asmjit` `PRIVATE` (tests link it explicitly only on `prism_jit_tests`) and depends on the `prism_isa_codegen` `INTERFACE` target for generated RV64 and AArch64 decode headers.
- `prism_host` links `prism_libuv`, `PkgConfig::SLIRP`, macOS `AudioToolbox.framework`, and macOS `Hypervisor.framework` (`PRISM_ENABLE_HVF`) strictly `PRIVATE`; Linux `/dev/kvm` (`PRISM_ENABLE_KVM`) requires no extra libraries.
- `prism_debug` links `capstone::capstone` and `spdlog::spdlog` `PRIVATE`.
- `prism_machine` exports a minimal `PUBLIC` link surface (`prism_core`, `prism_host`) while encapsulating `prism_jit`, `prism_hw`, `prism_debug`, `elfio::elfio`, `prism_libfdt`, and `spdlog::spdlog` privately.
- `-fno-strict-aliasing` is scoped strictly to targets/TUs that perform C++20 `std::atomic_ref` accesses over `uint8_t`-backed DRAM, DAX SHM, or JIT code buffers.

---

## 2. Shared Arch-Neutral CPU & Memory Substrate (`src/core/`)

### Core Contracts & `CpuState` ABI (`src/core/types.hpp`, `src/core/cpu/`)

- **Global Types (`src/core/types.hpp`):** `GuestArch { RISCV64 = 0, AARCH64 = 1, X86_64 = 2 }`, `kMaxCpus = 8U`, `kPageSize = 4096U`, `kStraddlePageOffset = 0xFFE`, `kTbSpecFlagStraddle = 1U << 31`, `PrivMode { USER = 0, SUPERVISOR = 1, MACHINE = 3 }`, `AiaMode { NONE = 0, APLIC = 1, APLIC_IMSIC = 2 }`.
- **`CpuState` (`src/core/cpu/cpu_state.hpp`):** Standard-layout, trivially copyable POD with `offsetof(gpr) == 0` and `sizeof(CpuState) <= 4096` so every hot JIT field is addressable via a single ARM64 `[x19, #off]` or `x86_64` `[r12 + disp]` access:
  - **Shared fields:** `gpr[32]` (`x0..x31` on RV64; `X0..X30` + active `SP` in `gpr[31]` on AArch64; `RAX..R15` in ModR/M order `0..15` on `x86_64`), `pc`, `priv`, `exec_budget`, `slice_start_budget`, `instret`, `cpu_id`, exclusive reservation state (`reservation_{valid,paddr,value,size}`), exit latches (`trap_pending`, `debug_exit_pending`, `TrapCause pending_trap`), hot pointers (`tlb_ptr`, `jump_cache_ptr`, `machine_ptr`), TB exit handoff (`exit_reason`, `exit_slot_addr`, `next_pc`, `pc_page_base`), inline counters (`tlb_hits`, `indirect_cache_hits`), `fpr[32]` (`f0..f31` on RV64; `V0..V31` / `XMM0..15` low 64 bits on AArch64/`x86_64`), `fcsr`.
  - **Extended SIMD/flag & arch-neutral hot-slot fields (appended after RV64 fields so zero RV64 offsets move):** `vreg_hi[32]` (`V0..V31` / `XMM0..15` high 64 bits), `nzcv` (`[31:28]`), `fpcr`, `fpsr`, `reservation_value_hi` (128-bit `LDXP`/`STXP`), and `arch_u64[16]` (`kNumArchHotU64 = 16`, addressed inline by `IrOp::READ_CPU_U64`/`WRITE_CPU_U64` via `CpuArchU64Offset(slot)` — holding `a64_slot::{PSTATE, TPIDR_EL0, TPIDR_EL1, TPIDRRO_EL0, SP_EL0}` on AArch64 and `x86_slot::{kCcOp, kCcDst, kCcSrc, kCcSrc2, kRflags, kFsBase, kGsBase, kMxcsr}` on `x86_64`).
- **`JitSlowPathHelpers` (`src/core/cpu/jit_helpers.hpp`):** Arch-neutral `{load_slow, store_slow, cbo_zero}` C-ABI callback pointers + `PackMemArg(width, insns_so_far, mem_flags)` / `UnpackMemWidth` / `UnpackMemInsns` / `UnpackMemFlags` (bits `[31:24]`), decoupling `src/jit/backend/` from `core/arch/*`.
- **Shared Pure-C++20 `prism::softfp` (`src/core/cpu/softfp.{hpp,cpp}`, `softfp_f80.{hpp,cpp}`):** Zero-dependency IEEE 754-2008 binary16/binary32/binary64 SoftFP engine (portable `U128` single-rounding FMA, O(1) exact `FpDiv`/`FpSqrt`, `BEFORE_ROUNDING` vs. `AFTER_ROUNDING` tininess, explicit `uint32_t& flags` with zero `thread_local` state) plus an exact 80-bit `softfp::Float80` x87 extended-precision engine (`PC_24`/`PC_53`/`PC_64`, pseudo-denormals, x87 NaN propagation, `FPREM`/`FXTRACT`) shared across `riscv64`, `aarch64`, and `x86_64` alongside HardFloat fast paths (see [docs/softfp.md](softfp.md)).
- **`IoPortSpace` (`src/core/mmu/io_port_space.{hpp,cpp}`):** 16-bit (`0x0000..0xFFFF`) x86 I/O port bus dispatching sorted disjoint `IoPortRange`s in O(log N) for `1`/`2`/`4`-byte `Read`/`Peek`/`Write` with standard floating-bus (`0xFF`/`0xFFFF`/`0xFFFF'FFFF`) unmapped semantics.

### 4-Bank `SoftTlb` & `BlockRangeFilter` (`src/core/mmu/soft_tlb.{hpp,cpp}`, `block_range_filter.hpp`)

- **Geometry:** 4 direct-mapped banks × 1,024 entries × 32 bytes = **128 KiB per CPU**:
  - `TlbBank::USER = 0`, `SUPERVISOR = 1`, `SUPERVISOR_SUM = 2`, `MACHINE = 3`.
  - **RISC-V:** `M-mode → MACHINE`, `U-mode → USER`, `S-mode (SUM=0) → SUPERVISOR`, `S-mode (SUM=1) → SUPERVISOR_SUM`.
  - **AArch64:** `SCTLR_EL1.M == 0 → MACHINE`, `EL0 → USER`, `EL1 (PAN=1) → SUPERVISOR`, `EL1 (PAN=0) → SUPERVISOR_SUM`.
  - **`x86_64` (`X86Mmu`):** `CR0.PG == 0 → MACHINE`, `CPL == 3 → USER`, `CPL < 3 && SMAP && !AC → SUPERVISOR`, `CPL < 3 && (!SMAP || AC) → SUPERVISOR_SUM` (`STAC`/`CLAC` swaps `cpu.tlb_ptr` in O(1)); 4-level paging (`PML4`→`PDPT`→`PD`→`PT`, `4 KiB`/`2 MiB`/`1 GiB`, `NX`/`WP`/`SMEP`/`SMAP`) with a parallel per-bank `(vtag, paddr)` fetch cache for split low/high Q35 DRAM safety and per-CPU xAPIC page interception (`IA32_APIC_BASE`).
- **32-byte `SoftTlbEntry` ABI (`alignas(32)`):** `read_tag` (`+0`), `write_tag` (`+8`), `exec_tag` (`+16`), `host_addend` (`+24`). Invalid sentinel `kInvalidTlbTag = ~0ULL` (bit 0 = 1, impossible for any 4 KiB-aligned page). `host_addend = uintptr_t(page_host_ptr) - uintptr_t(page_vaddr)` (mod $2^{64}$) computes host pointer from guest VA in a single addition even for canonical high-half kernel addresses.
- **Precision flush metadata:** `global_bits_[4][16]`, `superpage_bits_[4][16]`, `superpage_shift_[4][1024]` (`21`/`30`/`25`/`29`), `has_global_[4]`, `has_low_half_[4]`, and `dirty_[4]`:
  - `FlushBank`, `FlushNonGlobalBank`, and `FlushLowHalfBank` issue relaxed invalidation stores followed by one trailing `std::atomic_thread_fence(memory_order_release)` (replacing 1,024 `stlr` barriers with one `dmb ish`).
  - `FlushLowHalf()` invalidates only low-half (`bit[55] == 0`) entries so `TTBR1_EL1` kernel mappings stay warm across `TTBR0_EL1` / KPTI switches.
  - `ClearWriteTagAtomic(vaddr)` and `InvalidateAllWriteTags()` update *only* `write_tag` via `std::atomic_ref<uint64_t>` (`release`) for wait-free remote Dekker SMC shootdowns.
- **`BlockRangeFilter`:** 1,024-bit 2-hash Bloom filter for 2 MiB blocks (`shift == 21`) + 16-entry exact `{base, mask}` list for other block shifts (`16 KiB`..`1 GiB`) + overflow fallback. Prevents 4 KiB `TLBI VAE1IS` / `sfence.vma` invalidations from wiping unrelated 2 MiB/1 GiB kernel linear-map blocks.
- **Caching exclusions:** Pages never receive `write_tag` if `bus.IsCodePage(paddr)`, never cache Device/MMIO pages, and never cache data tags when covered by an active host GDB watchpoint, `Sdtrig` data trigger, or non-uniform PMP region.

### `AddressSpace` & 2 MiB THP `AlignedDramBuffer` (`src/core/mmu/address_space.{hpp,cpp}`, `dram_atomic.hpp`)

- **`AlignedDramBuffer`:** Move-only guest DRAM buffer enforcing `kDramPageAlign = 16 KiB` (Apple Silicon `hv_vm_map`) and `kDramHugePageAlign = 2 MiB`:
  - When `!PRISM_ASAN_ENABLED` (checking both `__SANITIZE_ADDRESS__` and `__has_feature(address_sanitizer)`) and `size >= 2 MiB && (size % 2 MiB) == 0`: over-allocates `size + 2 MiB` via `mmap(MAP_PRIVATE | MAP_ANONYMOUS)`, trims unaligned head/tail pages via `munmap`, and advises `MADV_HUGEPAGE` on Linux before touching any byte. This avoids eager cold-boot `memset` page faults and lets Linux KVM Stage-2 map 2 MiB huge pages directly.
  - `ZeroFill()` (warm reboot) uses `madvise(ptr, size, MADV_DONTNEED)` on Linux `mmap`-backed buffers to discard backing pages without faulting, falling back to `std::memset` elsewhere.
  - Small buffers and ASan builds allocate via `::operator new(size, std::align_val_t{16384U})` + `memset` to preserve ASan redzones.
- **MMIO & relaxed-atomic DRAM:** `RegisterMmio` enforces disjointness and maintains sorted regions for O(log M) `std::upper_bound` dispatch (`PeekPhys` delegates to side-effect-free `MmioDevice::Peek`; `ZeroMmioBlock` supports opt-in `cbo.zero` on VirtIO-fs DAX BAR4 while preserving CMO §2.3 access faults on register MMIO). C++ DRAM accesses use `DramLoadRelaxed` / `DramStoreRelaxed` (`std::atomic_ref` on aligned 1/2/4/8 B, byte-wise fallback on unaligned) for C++20/TSan soundness.
- **Per-4-KiB-page atomic code-page bitmap (`code_page_harts_`):** `std::atomic<uint32_t>` per DRAM page: bits `0..30` (`kMaxHartBits = 31`) track per-CPU TB residency; bit `31` (`kSharedCodePageBit`) tracks `SharedTbStore` residency so `IsCodePage()` never clears prematurely while any shared TB spans the page.

---

## 3. `Machine` Orchestration, Lifecycle, Warm Reboot & Teardown

### Component Decomposition (`src/machine/`)

`Machine` (`src/machine/machine.{hpp,cpp}`) is a thin, arch-neutral top-level orchestrator that forward-declares all internal subsystems in `machine.hpp` so `src/main.cpp` incurs zero transitive header dependencies on peripherals, hypervisors, or JIT backends:

- **`PlatformBoard` & `BoardFactory`** (`platform_board.hpp`, `board_factory.{hpp,cpp}`): Polymorphic board contract, `(GuestArch, BoardKind)` routing, `DefaultCpuCountForBoard`, hypervisor IRQ/IPA configuration helpers (`BuildHypervisorIrqChipConfig`, `ValidateHypervisorIpaBounds`), and early CLI validation (`ValidateBoardConfig`). Implemented by `VirtBoard`, `SifiveUBoard`, `ArmVirtBoard`, and `X86Q35Board` (see [docs/boards.md](boards.md)).
- **`X86Q35Board`, `X86ApicController` & `AcpiBuilder`** (`boards/x86_q35/`, `hw/intc/x86_apic.*`, `hw/x86/`, `boot/acpi_builder.*`):
  - `X86Q35Board`: Split Low DRAM (`[0, min(ram, 2 GiB))`) + optional High DRAM (`[4 GiB, ...)`), `IoPortSpace` hosting COM1 UART (`0x03F8`, GSI 4), MC146818 CMOS RTC (`0x0070`, GSI 8), ACPI PM + PIT ch2 (`0x0040`/`0x0061`/`0x0600`–`0x060F`, `PM1a_CNT` S5 poweroff), and PCI Type 1 + ICH9 `0x0CF9` reset (`0x0CF8`–`0x0CFF`), 1,000 MHz invariant `X86SystemCounter`, PCIe-only `VirtioBoardHost` (ECAM `0xB000'0000`, MMIO32 `0xC000'0000..0xEFEF'FFFF`, 1 GiB-aligned MMIO64 above high RAM), and direct 64-bit `bzImage` / `EM_X86_64` ELF64 loader (`x86_boot_loader.*`).
  - `X86ApicController`: Single-lock 24-pin IOAPIC (`0xFEC0'0000`) + per-CPU xAPIC banks (`0xFEE0'0000`, exposed via `CpuApicTarget(cpu_id)`) + Intel PCIe MSI/MSI-X write sink (`0xFEE0'0000..0xFEEF'FFFF`) + LAPIC One-Shot/Periodic/`IA32_TSC_DEADLINE` timers.
  - `AcpiBuilder` (`machine/boot/acpi_builder.{hpp,cpp}`): Zero-dependency, arch-neutral ACPI 6.4 SDT/RSDP/XSDT serializer and AML bytecode encoder (`AmlBuilder`, `AmlResourceBuilder`), consumed by `BuildX86Q35AcpiTables` (`boards/x86_q35/x86_acpi.{hpp,cpp}`) to synthesize `RSDP`, `XSDT`, `FADT`, `MADT`, `MCFG`, and `DSDT` (`\_S5`, `\_SB.PCI0`, `\_SB.COM1`, `\_SB.RTC0`) at `0x000E'0000..0x000F'FFFF`.
- **`ArchCpu` & `CpuContext`** (`arch_cpu.hpp`, `cpu_context.{hpp,cpp}`, `arch/{riscv,aarch64,x86_64}/`): Individually heap-allocated, cache-line-aligned (`alignas(64) CpuState cpu`) per-CPU container owning `SoftTlb`, `ExecStats`, `ArchCpu` (`RiscvCpu`, `Aarch64Cpu`, or `X86Cpu` + `x86_gdb.*`), `ExecutionEngine`, and `pending_smc_pages`. Declaration order (`tlb`, `stats`, `arch`, `engine`) guarantees reverse destruction tears down `engine` → `arch` → `tlb`.
- **`ExecutionEngine` & `AccelExecutionEngine`** (`execution_engine.{hpp,cpp}`, `accel/`): Pluggable per-CPU `JitExecutionEngine<StorePolicy>`, `IrInterpExecutionEngine`, or hardware-accelerated `AccelExecutionEngine` (`HVF` / `KVM`), paired with `HypervisorIrqController` and `AccelStartupBarrier`.
- **`SmpCoordinator`**, **`HostConsole`**, **`GdbSessionController`** + **`MachineGdbAdapter`**, **`IoEventLoop`**, optional **`UserNetBackend`**, **`VncServer`**, **`HostAudioBackend`**, **`HypervisorVm`**, and **`SharedTbStore`**.

### Staged `Machine::Create()` Pipeline

`Machine::Create(const MachineConfig& cfg)` executes five strictly ordered initialization stages:

1. **`ValidateMachineConfig(cfg)`:** Checks non-empty `kernel_path`, `1 <= num_cpus <= kMaxCpus`, `ValidateBoardConfig(cfg)`, and RV64 `--initrd`/`--dtb-dump` ↔ `--bios` coupling before allocating host resources.
2. **`ConfigureTracing()` & `InitHostBackends()`:** Configures `spdlog` trace channels (`tb,trap,irq,all`) and creates optional `UserNetBackend` (`libslirp` + eager `--hostfwd` bind), `VncServer` (`--vnc`), and `HostAudioBackend` (`--audio`).
3. **`InitPlatform()`:**
   - For `--exec hvf|kvm`: calls `CreateHypervisorPlatform(cfg)` to create `HypervisorVm`, build `HypervisorIrqChipConfig`, validate host IPA bounds, create the in-kernel GIC, and wrap `HypervisorIrqController` + `AccelStartupBarrier` + `PlatformBoardConfig::InKernelGicLayout`.
   - Builds `PlatformBoardConfig`, calls `CreateBoard(board_cfg)`, binds host net/display backends (`BindHostBackends`), maps guest DRAM zero-copy into `hv_vm_` (`MapMemory`), creates `SmpCoordinator` (wiring `hv_vm_->KickAllVcpus()` on accelerated runs), and creates `IoEventLoop`.
4. **`InitCpuEngines()`:** Allocates `CpuContext`s and `ArchCpu`s, creates `SharedTbStore` (for SMP JIT), attaches per-CPU `ExecutionEngine`s and `CpuRuntimeHooks`, and runs `ctx.ResetToBoot(cpu_boot, /*is_warm_reboot=*/false)`.
5. **`InitGdb()`:** Wires `GdbHostHooks` and creates `GdbSessionController` with the board's `PrimaryAppCpuId()` and hypervisor hardware breakpoint/watchpoint capacities.

### Grouped `MachineConfig` (`src/machine/machine.hpp`)

| Sub-Struct | Key Fields & Defaults |
|---|---|
| `boot` (`BootConfig`) | `bios_path` (RV64), `kernel_path` (ELF64 / `Image` / `bzImage`), `initrd_path`, `cmdline` (board default: `ttyS0` / `ttySIF0` / `ttyAMA0` / `ttyS0 earlycon=uart,io,0x3f8`), `dtb_dump_path`, `disk_path` |
| `platform` (`PlatformConfig`) | `arch = RISCV64` (`riscv64\|aarch64\|x86_64`), `board_kind` (default: `virt` on RV64/ARM64, `q35` on `x86_64`), `isa_str` (`kDefaultRiscv64Isa` on RV64), `ram_mb = 128`, `num_cpus` (`virt`/`q35`: `1..8` default `1`; `sifive_u`: `2..5` default `2`), `exec_mode = JIT` (`jit\|ir-interp\|hvf\|kvm`), `virtio_transport = PCI` (`pci\|mmio`; PCI-only on `q35`), `aia_mode = NONE`, `console_mode = AUTO`, `net_mode = NONE`, `hostfwd_rules`, `shares` (max 16 PCI / 4 MMIO), `virtio_fs_queues = 0` (`auto = clamp(num_cpus, 1, 4)`), `virtio_fs_dax_mb = 64` (`0` under HVF/KVM), `vnc_listen`, `display_width = 1024`, `display_height = 768`, `audio_spec = "none"`, `enable_virtio_rng = true`, `no_reboot = false` |
| `debug` (`DebugConfig`) | `gdb_listen`, `gdb_wait = true`, `dump_ir`, `dump_asm`, `print_stats`, `enable_inline_stats`, `trace_channels` (`tb,trap,irq,all`) |
| `runtime` (`RuntimeConfig`) | `enable_htif`, `max_insns = 0`, `enable_stdin = true`, `insns_per_tick = 1`, `shared_code_cache_bytes = 0` (`0` → `64 MiB` SMP default), `uart_tx_callback` |

### `CpuContext::ResetToBoot()` & Unified Warm Reboot

`CpuContext::ResetToBoot(const CpuBootParams& boot, bool is_warm_reboot)` unifies cold boot and warm reboot: on warm reboot it drains `pending_smc_pages`, resets `cpu = CpuState{}` while preserving cumulative `tlb_hits`, `indirect_cache_hits`, and engine-owned `jump_cache_ptr`, and delegates architectural reset to `arch->ResetToBoot(...)`.

**Warm Reboot Sequence (`SifiveTest 0x7777`, `SifiveGpio` pin 10, `PSCI SYSTEM_RESET`, `KVM_EXIT_SYSTEM_EVENT`, or Q35 ICH9 `0x0CF9`):**
1. If `--no-reboot` is set, `Machine` converts reset into clean exit `0`; otherwise `SmpCoordinator::RequestReboot()` halts all CPUs (kicking running HVF/KVM vCPUs).
2. All worker threads exit `RunCpuLoop` (`CpuExitGuard` calls `OnThreadStop()` so HVF/KVM vCPUs destroy on their owning OS threads strictly before `MarkCpuExited()`) and join. `detach_io_and_stop()` detaches GDB, `VncServer`, `UserNetBackend`, `HostAudioBackend`, board timers, and `HostConsole`, stops `IoEventLoop`, and drains `board_->DrainAsyncIo()`.
3. `PerformWarmReboot()` calls `hv_vm_->ResetVm()` (on HVF/KVM, while `active_vcpu_count_ == 0`), runs `board_->ResetDevices()` in leaf-first order, resets host net/VNC/audio backends (preserving bound `hostfwd` and VNC listeners), clears DRAM (`AlignedDramBuffer::ZeroFill()`) and reloads boot images + fresh DTB (`board_->ReloadBootImages()`), flushes `SharedTbStore` and per-CPU JIT caches, resets all `CpuContext`s, preserves active GDB sessions/breakpoints (`gdb_->ResetForWarmReboot()`), and calls `smp_->PrepareForReboot()` (preserving cumulative stats).
4. The next boot pass resets `accel_startup_barrier_`, re-attaches host I/O backends, re-seeds `VirtioConsole` dimensions, restarts `IoEventLoop`, and spawns fresh workers.

### Teardown & Destruction Ordering

- **`~Machine()` body:**
  1. `board_->ShutdownAsyncIo()` and `board_->DetachEventLoop()` (joins `AsyncIoPool` workers and cancels RTC timers strictly before `smp_`, `cpus_`, or `shared_tb_store_` destroy).
  2. Detach all `IoEventLoop` watchers: `gdb_->SyncWatch(false)` → `console_->DetachFromEventLoop()` → `user_net_->DetachFromEventLoop()` → `vnc_server_->DetachFromEventLoop()` → `audio_backend_->DetachFromEventLoop()`.
  3. `io_loop_->Stop()` (joins the background `libuv` thread).
- **Exact reverse member destruction order (`src/machine/machine.hpp`):**
  `gdb_` → `smp_` → `cpus_` → `shared_tb_store_` → `board_` → `accel_startup_barrier_` → `hv_irq_ctrl_` → `hv_vm_` → `audio_backend_` → `vnc_server_` → `user_net_` → `console_` → **`io_loop_` (destroyed last)**.

---

## 4. Host I/O Loop (`libuv`) & Interactive TTY (`HostConsole`)

### `IoEventLoop` (`src/host/io/io_event_loop.{hpp,cpp}`)

Cross-platform `libuv`-backed (`kqueue` on macOS, `epoll` on Linux) background event loop behind pImpl (`<uv.h>` strictly private to `.cpp`), shared by `HostConsole`, `GdbSessionController`, `UserNetBackend`, `VncServer`, `HostAudioBackend`, `GoldfishRtc`, and `Pl031`:

- **Single-thread ownership:** Handle mutations (`AddFd`, `UpdateFd`, `RemoveFd`, `AddTimer`, `RemoveTimer`, `AddSignal`, `RemoveSignal`) marshal onto the I/O thread via `RunOnLoopSync()` when running, or execute inline when stopped or called re-entrantly from the loop thread.
- **Lock hierarchy:** `lifecycle_mu_` → `task_mu_` → `SyncOp::mu`. Neither `lifecycle_mu_` nor `task_mu_` is ever held across user callbacks or `io_thread_.join()`.
- **Non-blocking `Post(TaskCallback)`:** Acquires only `task_mu_` and calls lock-free `uv_async_send()`, avoiding AB-BA deadlocks when invoked under device locks such as `VirtioTransport::mu_`.
- **Synchronous removal barrier:** `RemoveFd`/`RemoveTimer`/`RemoveSignal` wait until `uv_close` detaches the OS descriptor and any active callback returns, allowing immediate `::close(fd)` or destruction.
- **Oneshot & WFI wake continuity:** Oneshot fd watches call `uv_poll_stop` before executing the callback while keeping `HasActiveFdWatches()` non-zero until the callback returns.
- **Deterministic testing:** `PollOnce(timeout_ms)` drives a single loop tick synchronously when `!IsRunning()`.

### `HostConsole` & `--console` Routing (`src/machine/host_console.{hpp,cpp}`)

- **RAII `Session`:** Snapshots and restores `fcntl(stdin_fd, F_GETFL, 0)` so `O_NONBLOCK` never leaks to the parent shell. On interactive TTYs (`isatty(fd)`), clears `ICANON | ECHO | ISIG` and `IXON` (preserving `OPOST`), passing `Ctrl+C`/`Ctrl+Z`/`Ctrl+\` straight to guest foreground jobs (matching QEMU `-nographic`).
- **`Ctrl-A` escape state machine (TTY only):** `Ctrl-A x` exits cleanly (`RequestStop(0)`), `Ctrl-A a` sends literal `0x01`, `Ctrl-A h`/`?` prints help to stderr, and `Ctrl-A <other>` forwards both bytes. Non-TTY piped stdin passes verbatim.
- **Zero process-global signal state:** Uses `IoEventLoop::AddSignal(SIGINT, ...)` and `IoEventLoop::AddSignal(SIGWINCH, ...)` (`TIOCGWINSZ` → `VirtioConsoleBackend::SetSize` + config-change IRQ). Non-pollable fds (regular files, `/dev/null`) fall back to posted 64-byte chunk-drain tasks guarded by a shared `attach_active_` token.
- **`--console` modes:** `auto` (default: routes stdin to primary UART until `VirtioConsole` RX queue is ready, then switches to `hvc0`), `uart` (omits `VirtioConsole`), and `virtio` (routes all stdin unconditionally to `hvc0`, buffering up to 4 KiB until ready).

---

## 5. Build System, Dependencies & Test Matrix

### Pinned Dependencies (`vcpkg.json`)

All 11 dependencies are pinned via `vcpkg.json`'s `builtin-baseline` (zero custom overlay ports): `asmjit`, `capstone` (`arm64`, `riscv`, `x86`), `cli11`, `dtc` (`libfdt`), `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`. Native OS integrations (`AudioToolbox.framework`, `Hypervisor.framework`, Linux `/dev/kvm`) require zero additional `vcpkg` packages.

### Modular CMake Targets & 6 Layered Test Executables

Root `CMakeLists.txt`, `src/CMakeLists.txt`, 6 per-module `src/<module>/CMakeLists.txt` files (`C++20`, `-Wall -Wextra -Wpedantic`, optional `-DPRISM_WARNINGS_AS_ERRORS=ON`), and `tests/CMakeLists.txt` build 6 layered CTest binaries (**600** unit & differential tests):

| Test Executable | Test Files | Architectural Layer Scope |
|---|---|---|
| `prism_core_tests` | `test_core`, `test_csr_trap`, `test_fp_helpers`, `test_a64_core`, `test_x86_core`, `test_x86_fp_simd` | Layer 0–1: RV64, AArch64 & `x86_64` CPU, CSR/sysregs, PMP, Sdtrig, traps, shared SoftFP/HardFloat, 80-bit `Float80` x87 + SSE4.2, ARMv8 ASIMD, disassembler |
| `prism_mmu_tests` | `test_mmu_tlb`, `test_a64_mmu`, `test_x86_mmu` | Layer 0–2: RV64 Sv39/48/57, ARMv8 VMSAv8-64 & `x86_64` 4-level walkers, SoftTLB, `BlockRangeFilter`, `AlignedDramBuffer`, `IoPortSpace`, MMIO routing |
| `prism_jit_tests` | `test_ir`, `test_decoder`, `test_translators`, `test_translator_tb`, `test_a64_frontend`, `test_x86_frontend`, `test_reg_alloc`, `test_jit_runtime`, `test_chaining`, `test_shared_tb_store` | Layer 1: 86-op Flat SSA IR, generated RV64 (209) & A64 (149) decoders, `x86_64` variable-length decoder & flag-liveness frontend, linear-scan RegAlloc, ARM64/`x86_64` backends, TB chaining, SMP store |
| `prism_hw_host_tests` | `test_aia`, `test_arm_hw`, `test_audio`, `test_devices`, `test_display`, `test_hvf`, `test_kvm`, `test_net`, `test_pci`, `test_sifive_u`, `test_virtio_fs`, `test_x86_hw` | Layer 1–2: AIA/IMSIC, GICv3/ITS/PL011/PL031, `X86ApicController` & Q35 I/O port peripherals, PCIe/MSI-X/VirtIO, SiFive FU540, VNC, audio, FUSE/DAX, `libslirp`, macOS HVF, Linux ARM64 KVM |
| `prism_machine_tests` | `test_a64_baremetal`, `test_arm_virt_machine`, `test_fdt_boot`, `test_gdb_stub`, `test_machine_components`, `test_machine_elf`, `test_smp`, `test_x86_baremetal`, `test_x86_q35` | Layer 3: Boot/FDT/ACPI, RV64, AArch64 & `x86_64` GDB RSP/watchpoints, `Machine`, `VirtBoard`, `SifiveUBoard`, `ArmVirtBoard`, `X86Q35Board`, HVF/KVM SMP2 bare-metal, SMP |
| `prism_diff_tests` | `tests/diff/test_ir_vs_jit.cpp`, `tests/diff/test_a64_ir_vs_jit.cpp`, `tests/diff/test_x86_ir_vs_jit.cpp` | Differential IR interpreter vs native JIT parity (RV64, AArch64 & `x86_64`) |

### Presets & Local Verification

- **4 CMake presets (`CMakePresets.json`):** `default` (`RelWithDebInfo`), `debug` (`Debug`), `asan-ubsan` (ASan + UBSan with `-D__SANITIZER_DISABLE_CONTAINER_OVERFLOW__`), `tsan` (ThreadSanitizer).
- **Static & format gates:** `clang-format --dry-run --Werror`, `python3 scripts/check_include_dag.py --verbose`, `scripts/gen_rv64_decoder.py --validate-only`, `scripts/gen_a64_decoder.py --validate-only`, and `python3 -m unittest discover -s tests/scripts`.
