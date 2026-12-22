# `prism` System Architecture, Shared Runtime Substrate & Build Infrastructure

This document describes `prism` `0.2.0`'s 6-module / 4-layer architecture, automated dependency and header-hygiene enforcement, shared arch-neutral CPU/MMU runtime substrate (`CpuState`, `SoftTlb`, `IoPortSpace`, multi-segment `AddressSpace` with 2 MiB THP DRAM, `softfp` + `Float80`), `Machine` lifecycle (`HostIoSession`, decentralized `BoardDescriptor`, warm reboot, and teardown), `libuv` host I/O loop, interactive TTY console, `libfdt` / `AcpiBuilder` boot infrastructure, and modular CMake build & test matrix across `riscv64`, `aarch64`, and `x86_64`.

---

## 1. Strict 6-Module / 4-Layer Architecture & Header Hygiene

`prism` organizes `src/` into **6 cohesive domain modules** mapped 1:1 to 6 CMake static libraries across 4 library layers plus a thin CLI layer (`src/cli.{hpp,cpp}` + `src/main.cpp`), ensuring lower layers remain independently testable, fast to compile, easy to navigate, and structurally free of circular dependencies or leaking third-party/OS headers. Release version metadata (`0.2.0`) is generated at CMake configure time from `src/core/version.hpp.in` into `prism/version.hpp` (`kVersionString`, `kVersionMajor`, `kVersionMinor`, `kVersionPatch`).

```mermaid
flowchart TD
    L4["Layer 4 (CLI): src/cli.{hpp,cpp} + src/main.cpp -> prism (--arch riscv64|aarch64|x86_64 --exec jit|ir-interp|hvf|kvm)"]
    L3["Layer 3: machine -> prism_machine<br/>(Machine, HostIoSession, PlatformBoard, BoardDescriptor/BoardFactory, ArchCpu, CpuContext,<br/>ExecutionEngine, SmpCoordinator, HostConsole, GdbSessionController, accel/, boot/{fdt,acpi,elf},<br/>arch/{riscv,aarch64,x86_64}/{*_cpu,*_gdb}, boards/{virt,sifive_u,arm_virt,x86_q35}/)"]
    L2["Layer 2: hw -> prism_hw<br/>(intc/{riscv_irq_controller,clint,plic,aplic,imsic,aia_controller,gicv3*,x86_apic},<br/>pci/, virtio/, sifive/, x86/, misc/{uart16550,pl011,goldfish_rtc,pl031,system_counter,rtc_alarm_timer,serial_fifo_core})"]
    L1J["Layer 1: jit -> prism_jit<br/>(ir/ [84 ops], frontend/{riscv,aarch64,x86_64}/, backend/{arm64,x86_64}/)"]
    L1H["Layer 1: host -> prism_host<br/>(io/, fs/, net/, display/, audio/, virt/{hvf,kvm}/)"]
    L1D["Layer 1: debug -> prism_debug<br/>(100% arch-neutral: Capstone disassembler & GDB RSP stub/protocol)"]
    L0["Layer 0: core -> prism_core<br/>(GuestArch, endian, posix_socket, cpu/{cpu_state,exclusive_reservation,softfp*},<br/>mmu/{soft_tlb,address_space,dram_atomic,io_port_space}, arch/{riscv,aarch64,x86_64}/)"]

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

Run `python3 scripts/check_include_dag.py --verbose` locally to verify architectural invariants across all **430** source files and **3,043** `#include` directives. The checker strips comments and raw string literals, resolves relative includes, and enforces four gates:

1. **Explicit Top-Level Module Allowlist (`ALLOWED_EDGES`):** Every top-level directory under `src/` must be registered; unregistered directories fail the gate.
   - **Layer 0:** `core -> {}`
   - **Layer 1:** `debug -> {core}`, `host -> {core}`, `jit -> {core}`
   - **Layer 2:** `hw -> {core, host}`
   - **Layer 3:** `machine -> {core, debug, host, hw, jit}`
   - **Layer 4:** `. (src/cli.{hpp,cpp}, src/main.cpp) -> {core, host, machine}`
2. **Intra-Module Layering & Multi-Arch Isolation Gates:**
   - **`core/`:** strictly one-way root base ← `cpu/` ← `mmu/` ← `arch/<arch>/`. Generic `core/` never includes `core/arch/*`, and sibling `core/arch/{riscv,aarch64,x86_64}/` trees never include each other.
   - **`jit/`:** `ir/` ← `frontend/<arch>/` and `ir/` ← `backend/` (`frontend/` and `backend/` stay disjoint). `jit/ir/` and `jit/backend/` never include `core/arch/*`, and sibling `jit/frontend/{riscv,aarch64,x86_64}/` trees stay isolated.
   - **`debug/`:** **100% arch-neutral.** No file under `src/debug/` (`disassembler.*`, `gdb_rsp.*`, `gdb_stub.*`, `gdb_target.hpp`) may include `core/arch/*`. All three per-architecture GDB Target XML and register adapters live in `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`, `src/machine/arch/aarch64/a64_gdb.{hpp,cpp}`, and `src/machine/arch/x86_64/x86_gdb.{hpp,cpp}`.
   - **`hw/` → `host/` contract boundary:** `hw/` may only include `host/fs/*` and the three pure abstract contracts (`host/audio/audio_backend.hpp`, `host/display/display_backend.hpp`, `host/net/net_backend.hpp`). Concrete host implementations (`host/io/*`, `host/virt/*`, `user_net_backend.hpp`, `vnc_*.hpp`, `host_audio_backend.hpp`) are forbidden in `hw/`.
   - **`machine/` multi-arch & board isolation:** generic `machine/*.{hpp,cpp}` (excluding `board_factory.cpp`) and `machine/boot/*` never include `core/arch/*`, `jit/frontend/*`, `hw/intc/*`, `machine/arch/*`, or `machine/boards/*`; sibling `machine/arch/<arch>/` and `machine/boards/<board>/` trees never include each other (shared PCIe/VirtIO board wiring lives in `machine/boards/virtio_board_host.*`).
3. **Kahn's Topological Sort Acyclicity Gate:** Verifies both the declared policy and the live include graph are strictly acyclic.
4. **Third-Party & OS Header Hygiene:**
   - **Forbidden in all `src/**/*.hpp` headers:** `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`, `linux/kvm.h`, `asm/kvm.h`, and any `spdlog/*`, `AudioToolbox/*`, or `Hypervisor/*` header. OS, C, logging, audio, and hypervisor SDK headers remain strictly inside `.cpp` translation units behind pImpl or opaque contracts.
   - **`asmjit/` containment:** Forbidden outside `src/jit/backend/`; inside `src/jit/backend/`, permitted only in `.cpp` files and four internal emitter/trampoline headers (`jit_abi_offsets.hpp`, `trampoline_common.hpp`, `arm64/arm64_emitter.hpp`, `x86_64/x86_64_emitter.hpp`).

### CMake Visibility & Strict-Aliasing Discipline

- `prism_core` exports `PUBLIC fmt::fmt` and `Threads::Threads` only (the shared IEEE 754-2008 `softfp` engine in `src/core/cpu/softfp.{hpp,cpp}` and `src/core/cpu/softfp_f80.{hpp,cpp}` is pure C++20 with zero external dependencies) and attaches generated `prism/version.hpp`.
- `prism_jit` links `asmjit::asmjit` `PRIVATE` (tests link it explicitly only on `prism_jit_tests`) and depends on the `prism_isa_codegen` `INTERFACE` target for generated RV64 and AArch64 decode headers.
- `prism_host` links `prism_libuv`, `PkgConfig::SLIRP`, macOS `AudioToolbox.framework`, and macOS `Hypervisor.framework` (`PRISM_ENABLE_HVF`) strictly `PRIVATE`; Linux `/dev/kvm` (`PRISM_ENABLE_KVM`) requires no extra libraries.
- `prism_debug` links `capstone::capstone` and `spdlog::spdlog` `PRIVATE`.
- `prism_machine` exports a minimal `PUBLIC` link surface (`prism_core`, `prism_host`) while encapsulating `prism_jit`, `prism_hw`, `prism_debug`, `elfio::elfio`, `prism_libfdt`, and `spdlog::spdlog` privately.
- `-fno-strict-aliasing` is scoped strictly to targets/TUs that perform C++20 `std::atomic_ref` accesses over `uint8_t`-backed DRAM, DAX SHM, or JIT code buffers.

---

## 2. Shared Arch-Neutral CPU & Memory Substrate (`src/core/`)

### Core Utilities, Purified `CpuState` & Per-Arch Definitions (`src/core/`)

- **Global Types (`src/core/types.hpp`):** Strictly arch-neutral: `GuestArch { RISCV64 = 0, AARCH64 = 1, X86_64 = 2 }`, `HostArch { ARM64 = 0, X86_64 = 1 }`, `kMaxCpus = 8U`, `kPageSize = 4096U`, `kStraddlePageOffset = 0xFFE`, `kTbSpecFlagStraddle = 1U << 31`, `MemWidth`, `IsValidAccessSize`, `WidthMask`, and overflow-safe `RangesOverlap`.
  - RISC-V `PrivMode { USER = 0, SUPERVISOR = 1, MACHINE = 3 }` and `RvPrivBankIndex` live in `src/core/arch/riscv/rv_defs.hpp`; active privilege lives in `CsrBank::Priv()` (removed from `CpuState`).
  - `RiscvEncodeCause(const TrapCause&)` lives in `src/core/arch/riscv/trap.hpp` (keeping `TrapCause` purely arch-neutral).
  - `AiaMode { NONE = 0, APLIC = 1, APLIC_IMSIC = 2 }` lives in `src/machine/platform_config.hpp` alongside `BoardKind { VIRT, SIFIVE_U, Q35 }`, `VirtioTransportMode { PCI, MMIO }`, and `ComputeDramBytes`.
- **Portable Substrate Helpers:**
  - `src/core/endian.hpp`: `constexpr`, alignment-independent `LoadLe{16,32,64}`, `StoreLe{16,32,64}`, `LoadBe{16,32,64}`, `StoreBe{16,32,64}`, and `Append{Le,Be}{16,32,64}` helpers.
  - `src/core/posix_socket.{hpp,cpp}`: Header-clean POSIX TCP socket utilities (`SetSocketNonBlocking`, `DisableSocketSigPipe`, `SendFlagsNoSigPipe`, `OpenTcpListenSocket`) shared by `GdbStub`, `VncServer`, and `UserNetBackend` with zero OS socket headers in `.hpp`.
  - `src/core/cpu/exclusive_reservation.hpp`: Cold per-CPU LL/SC metadata (`ExclusiveReservation{paddr, value_lo, value_hi, size}` with `Set`/`Matches`/`Clear`) stored in per-arch state (`RuntimeEnv` for RV64, `A64Mmu` for AArch64), leaving only hot `bool reservation_valid` inside `CpuState`.
- **Purified `CpuState` (`src/core/cpu/cpu_state.hpp`):** Standard-layout, trivially copyable POD with `offsetof(gpr) == 0` and `sizeof(CpuState) <= 4096` so every hot JIT field is addressable via a single ARM64 `[x19, #off]` or `x86_64` `[r12 + disp]` access:
  - **Core fields:** `gpr[32]` (`x0..x31` on RV64; `X0..X30` + active `SP` in `gpr[31]` on AArch64; `RAX..R15` in ModR/M order `0..15` on `x86_64`), `pc`, `exec_budget`, `slice_start_budget`, `instret`, `cpu_id`, `reservation_valid`, exit latches (`trap_pending`, `debug_exit_pending`, `TrapCause pending_trap`), hot pointers (`tlb_ptr`, `jump_cache_ptr`, `machine_ptr`), TB exit handoff (`exit_reason`, `exit_slot_addr`, `next_pc`, `pc_page_base`), inline counters (`tlb_hits`, `indirect_cache_hits`).
  - **Split vector/FP & hot-slot banks:** `vreg_lo[32]` (`f0..f31` on RV64; `V0..V31` / `XMM0..15` low 64 bits on AArch64/`x86_64`), `vreg_hi[32]` (high 64 bits of 128-bit vector regs), and `arch_u64[16]` (`kNumArchHotU64 = 16`, addressed inline by `IrOp::READ_CPU_U64`/`WRITE_CPU_U64` via `CpuArchU64Offset(slot)`):
    - **RV64 (`src/core/arch/riscv/rv_defs.hpp`):** `rv_slot::kFcsr` (`0`).
    - **AArch64 (`src/core/arch/aarch64/a64_defs.hpp`):** `a64_slot::{kPstate, kTpidrEl0, kTpidrEl1, kTpidrroEl0, kSpEl0, kNzcv, kFpcr, kFpsr}` (`0..7`).
    - **`x86_64` (`src/core/arch/x86_64/x86_defs.hpp`):** `x86_slot::{kCcOp, kCcDst, kCcSrc, kCcSrc2, kRflags, kFsBase, kGsBase, kMxcsr}` (`0..7`).
- **`JitSlowPathHelpers` (`src/core/cpu/jit_helpers.hpp`):** Arch-neutral `HelperFn` (`uint64_t (*)(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)`), `{load_slow, store_slow, cache_zero_64}` callback table, and `PackMemArg(width, insns_so_far, mem_flags)` / `UnpackMemWidth` / `UnpackMemInsns` / `UnpackMemFlags` (bits `[31:24]`), decoupling `src/jit/backend/` from `core/arch/*`.
- **Shared Pure-C++20 `prism::softfp` (`src/core/cpu/softfp.{hpp,cpp}`, `softfp_f80.{hpp,cpp}`):** Zero-dependency IEEE 754-2008 binary16/binary32/binary64 SoftFP engine (portable `U128` single-rounding FMA, O(1) exact `FpDiv`/`FpSqrt`, `BEFORE_ROUNDING` vs. `AFTER_ROUNDING` tininess, explicit `uint32_t& flags` with zero `thread_local` state) plus an exact 80-bit `softfp::Float80` x87 extended-precision engine (`PC_24`/`PC_53`/`PC_64`, pseudo-denormals, x87 NaN propagation, `FPREM`/`FXTRACT`) shared across `riscv64`, `aarch64`, and `x86_64` alongside HardFloat fast paths (see [docs/softfp.md](softfp.md)).
- **`IoPortSpace` (`src/core/mmu/io_port_space.{hpp,cpp}`):** 16-bit (`0x0000..0xFFFF`) x86 I/O port bus dispatching sorted disjoint `IoPortRange`s in O(log N) for `1`/`2`/`4`-byte `Read`/`Peek`/`Write` with standard floating-bus (`0xFF`/`0xFFFF`/`0xFFFF'FFFF`) unmapped semantics.

### 4-Bank `SoftTlb` & `BlockRangeFilter` (`src/core/mmu/soft_tlb.{hpp,cpp}`, `block_range_filter.hpp`)

- **Geometry:** 4 direct-mapped banks × 1,024 entries × 32 bytes = **128 KiB per CPU**, using arch-neutral bank names:
  - `TlbBank::USER = 0`, `KERNEL = 1`, `KERNEL_USER_ACCESS = 2`, `BARE = 3`.
  - **RISC-V:** `M-mode → BARE`, `U-mode → USER`, `S-mode (SUM=0) → KERNEL`, `S-mode (SUM=1) → KERNEL_USER_ACCESS`.
  - **AArch64:** `SCTLR_EL1.M == 0 → BARE`, `EL0 → USER`, `EL1 (PAN=1) → KERNEL`, `EL1 (PAN=0) → KERNEL_USER_ACCESS`.
  - **`x86_64` (`X86Mmu`):** `CR0.PG == 0 → BARE`, `CPL == 3 → USER`, `CPL < 3 && SMAP && !AC → KERNEL`, `CPL < 3 && (!SMAP || AC) → KERNEL_USER_ACCESS` (`STAC`/`CLAC` swaps `cpu.tlb_ptr` in O(1)); 4-level paging (`PML4`→`PDPT`→`PD`→`PT`, `4 KiB`/`2 MiB`/`1 GiB`, `NX`/`WP`/`SMEP`/`SMAP`) with a parallel per-bank `(vtag, paddr)` fetch cache for split low/high Q35 DRAM safety and per-CPU xAPIC page interception (`IA32_APIC_BASE`).
- **32-byte `SoftTlbEntry` ABI (`alignas(32)`):** `read_tag` (`+0`), `write_tag` (`+8`), `exec_tag` (`+16`), `host_addend` (`+24`). Invalid sentinel `kInvalidTlbTag = ~0ULL` (bit 0 = 1, impossible for any 4 KiB-aligned page). `host_addend = uintptr_t(page_host_ptr) - uintptr_t(page_vaddr)` (mod $2^{64}$) computes host pointer from guest VA in a single addition even for canonical high-half kernel addresses.
- **Precision flush metadata & configurable split bit:** `global_bits_[4][16]`, `superpage_bits_[4][16]`, `superpage_shift_[4][1024]` (`21`/`30`/`25`/`29`), `has_global_[4]`, `has_low_half_[4]`, `dirty_[4]`, and configurable `address_split_bit_` (`SetAddressSplitBit()` / `AddressSplitBit()`, defaulting to `63U` for canonical high/low split; set to `55U` on AArch64 for `TTBR0`/`TTBR1` with TBI):
  - `FlushBank`, `FlushNonGlobalBank`, and `FlushLowHalfBank` issue relaxed invalidation stores followed by one trailing `std::atomic_thread_fence(memory_order_release)` (replacing 1,024 `stlr` barriers with one `dmb ish`).
  - `FlushLowHalf()` invalidates only low-half (`((vaddr >> address_split_bit_) & 1) == 0`) entries so `TTBR1_EL1` kernel mappings stay warm across `TTBR0_EL1` / KPTI switches.
  - `ClearWriteTagAtomic(vaddr)` and `InvalidateAllWriteTags()` update *only* `write_tag` via `std::atomic_ref<uint64_t>` (`release`) for wait-free remote Dekker SMC shootdowns.
- **`BlockRangeFilter`:** 1,024-bit 2-hash Bloom filter for 2 MiB blocks (`shift == 21`) + 16-entry exact `{base, mask}` list for other block shifts (`16 KiB`..`1 GiB`) + overflow fallback. Prevents 4 KiB `TLBI VAE1IS` / `sfence.vma` invalidations from wiping unrelated 2 MiB/1 GiB kernel linear-map blocks.
- **Caching exclusions:** Pages never receive `write_tag` if `bus.IsCodePage(paddr)`, never cache Device/MMIO pages, and never cache data tags when covered by an active host GDB watchpoint, `Sdtrig` data trigger, or non-uniform PMP region.

### Multi-Segment `AddressSpace`, `dram_atomic.hpp` & 2 MiB THP `AlignedDramBuffer` (`src/core/mmu/`)

- **Multi-segment DRAM (`src/core/mmu/address_space.{hpp,cpp}`):** Supports up to `kMaxDramSegments = 4` disjoint host-page-aligned segments via `AddDramSegment(base, size)`, exposed through `DramSegmentCount()`, `DramSegmentAt(index)`, `PrimaryDramSegment()` (`std::optional<DramSegmentView>`), `TotalDramSize()`, and reverse mapping `HostPtrToPhys(const uint8_t*)`.
- **`AlignedDramBuffer`:** Move-only guest DRAM buffer enforcing `kDramPageAlign = 16 KiB` (Apple Silicon `hv_vm_map`) and `kDramHugePageAlign = 2 MiB`:
  - When `!PRISM_ASAN_ENABLED` (checking both `__SANITIZE_ADDRESS__` and `__has_feature(address_sanitizer)`) and `size >= 2 MiB && (size % 2 MiB) == 0`: over-allocates `size + 2 MiB` via `mmap(MAP_PRIVATE | MAP_ANONYMOUS)`, trims unaligned head/tail pages via `munmap`, and advises `MADV_HUGEPAGE` on Linux before touching any byte. This avoids eager cold-boot `memset` page faults and lets Linux KVM Stage-2 map 2 MiB huge pages directly.
  - `ZeroFill()` (warm reboot) uses `madvise(ptr, size, MADV_DONTNEED)` on Linux `mmap`-backed buffers to discard backing pages without faulting, falling back to `std::memset` elsewhere.
  - Small buffers and ASan builds allocate via `::operator new(size, std::align_val_t{16384U})` + `memset` to preserve ASan redzones.
- **Unified relaxed-atomic DRAM & RMW/CAS templates (`src/core/mmu/dram_atomic.hpp`):** `DramLoadRelaxed` / `DramStoreRelaxed` / `DramCopyFromRelaxed` / `DramCopyToRelaxed` (`std::atomic_ref` on aligned 1/2/4/8 B, byte-wise fallback on unaligned) plus lock-free `DramAtomicRmw<T>` and `DramAtomicCas<T>` templates shared across RV64/AArch64/`x86_64` atomics, PTE updates, VirtIO rings, and HTIF polling for C++20/TSan soundness.
- **MMIO & atomic code-page bitmap (`code_page_harts_`):** `RegisterMmio` enforces disjointness and maintains sorted regions for O(log M) `std::upper_bound` dispatch (`PeekPhys` delegates to side-effect-free `MmioDevice::Peek`; `ZeroMmioBlock` supports opt-in `cache_zero_64` on VirtIO-fs DAX BAR4 while preserving access faults on register MMIO). Each segment stores `std::atomic<uint32_t>` per 4 KiB page: bits `0..30` (`kMaxHartBits = 31`) track per-CPU TB residency; bit `31` (`kSharedCodePageBit`) tracks `SharedTbStore` residency so `IsCodePage()` never clears prematurely while any shared TB spans the page.

---

## 3. `Machine` Orchestration, Shared Primitives, Warm Reboot & Teardown

### Component Decomposition (`src/machine/` & shared `src/hw/`)

`Machine` (`src/machine/machine.{hpp,cpp}`) is a thin, arch-neutral top-level orchestrator that forward-declares all internal subsystems in `machine.hpp` so `src/main.cpp` incurs zero transitive header dependencies on peripherals, hypervisors, or JIT backends:

- **Decentralized `BoardDescriptor` & `BoardFactory`** (`platform_board.hpp`, `board_factory.{hpp,cpp}`): Modeled after QEMU's `MachineClass`. Each concrete board (`VirtBoard`, `SifiveUBoard`, `ArmVirtBoard`, `X86Q35Board`) owns its static `Descriptor()` (universal axes: `arch`, `kind`, `name`, `min_cpus`/`max_cpus`/`default_cpus`, `exec_modes` span, `virtio_transports` span, `validate_fn`, `create_fn`) and `ValidateConfig()` hook; `board_factory.cpp` holds only a minimal 4-entry registry (`FindBoardDescriptor`, `DefaultCpuCountForBoard`, `ValidateBoardConfig`, `CreateBoard`) plus hypervisor helpers (`BuildHypervisorIrqChipConfig`, `ValidateHypervisorIpaBounds`). Host-exit polling (RV64 HTIF `tohost`) is decoupled from `Machine` via `PlatformBoard::HasHostExitHook` / `PollHostExit`. See [docs/boards.md](boards.md).
- **`HostIoSession` RAII Owner** (`src/machine/host_io_session.{hpp,cpp}`): Centralizes lifecycle, attachment rollback, warm-reboot reset, and idempotent teardown (`InitBackends`, `CreateEventLoop`, `AttachAndStart`, `DetachAndStop`, `ResetBackends`) for `IoEventLoop`, `HostConsole`, `UserNetBackend`, `VncServer`, and `HostAudioBackend` — eliminating duplicated teardown blocks across `Machine::Run()`, warm reboot, `~Machine()`, and error paths.
- **Shared `hw/` Primitives:**
  - **`SystemCounter` (`src/hw/misc/system_counter.{hpp,cpp}`):** Unified thread-safe 64-bit monotonic counter (deterministic tick mode + wall-clock `steady_clock` mode with immutable epoch rebase) composed by `Clint` (`mtime`), `ArmVirtBoard` (`62.5 MHz`), and `X86Q35Board` (`1,000 MHz` invariant TSC).
  - **`RtcAlarmTimer` (`src/hw/misc/rtc_alarm_timer.{hpp,cpp}`):** Generation-tagged, 24h-clamped, out-of-lock one-shot alarm timer coordinator with `pending_timer_ops_` + `timer_op_cv_` drain barrier, shared by `GoldfishRtc`, `Pl031`, and `X86CmosRtc`.
  - **`SerialFifoCore` (`src/hw/misc/serial_fifo_core.hpp`):** Bounded RX FIFO + TX callback copy helper shared by `Uart16550`, `Pl011`, and `SifiveUart`.
  - **`RiscvIrqController` (`src/hw/intc/riscv_irq_controller.hpp`):** RISC-V specialization split off `PlatformIrqController` (`MeipPending`, `SeipPending`, `HartImsicTarget`, `AsPlic`), implemented by `Plic` and `AiaController` so `Gicv3`, `X86ApicController`, and `HypervisorIrqController` carry zero RISC-V virtual slots. See [docs/interrupts.md](interrupts.md).
- **`X86Q35Board`, `X86ApicController` & `AcpiBuilder`** (`boards/x86_q35/`, `hw/intc/x86_apic.*`, `hw/x86/`, `boot/acpi_builder.*`):
  - `X86Q35Board`: Split Low DRAM (`[0, min(ram, 2 GiB))`) + optional High DRAM (`[4 GiB, ...)`), `IoPortSpace` hosting PIT ch2 + Port B (`0x0040..0x0043`, `0x0061`), MC146818 CMOS RTC (`0x0070..0x0071`, GSI 8), COM1 UART (`0x03F8..0x03FF`, GSI 4), ACPI PM (`0x0600..0x060F`, `PM1a_CNT` S5 poweroff), and PCI Type 1 + ICH9 `0x0CF9` reset (`0x0CF8..0x0CFF`), `1,000 MHz` `SystemCounter`, PCIe-only `VirtioBoardHost` (ECAM `0xB000'0000`, MMIO32 `0xC000'0000..0xEFEF'FFFF`, 1 GiB-aligned MMIO64), and direct 64-bit `bzImage` / `EM_X86_64` ELF64 loader (`x86_boot_loader.*`).
  - `X86ApicController`: Single-lock 24-pin IOAPIC (`0xFEC0'0000`) + per-CPU xAPIC banks (`0xFEE0'0000`, `CpuApicTarget(cpu_id)`) + Intel PCIe MSI/MSI-X sink (`0xFEE0'0000..0xFEEF'FFFF`) + One-Shot/Periodic/`IA32_TSC_DEADLINE` timers.
  - `AcpiBuilder` (`machine/boot/acpi_builder.{hpp,cpp}`): Zero-dependency, arch-neutral ACPI 6.4 SDT/RSDP/XSDT serializer and AML encoder (`AmlBuilder`, `AmlResourceBuilder`), consumed by `BuildX86Q35AcpiTables` (`boards/x86_q35/x86_acpi.{hpp,cpp}`).
- **`ArchCpu` & `CpuContext`** (`arch_cpu.hpp`, `cpu_context.{hpp,cpp}`, `arch/{riscv,aarch64,x86_64}/`): Individually heap-allocated, cache-line-aligned (`alignas(64) CpuState cpu`) per-CPU container owning `SoftTlb`, `ExecStats`, `ArchCpu` (`RiscvCpu` + `riscv_gdb.*`, `Aarch64Cpu` + `a64_gdb.*`, or `X86Cpu` + `x86_gdb.*`), `ExecutionEngine`, and `pending_smc_pages`. Declaration order (`tlb`, `stats`, `arch`, `engine`) guarantees reverse destruction tears down `engine` → `arch` → `tlb`.
- **`ExecutionEngine`, `AccelExecutionEngine`, `SmpCoordinator`, `GdbSessionController` & `SharedTbStore`** (`execution_engine.{hpp,cpp}`, `accel/`, `smp_coordinator.{hpp,cpp}`, `gdb_session_controller.{hpp,cpp}`, `jit/backend/shared_tb_store.hpp`): Pluggable per-CPU `JitExecutionEngine<StorePolicy>`, `IrInterpExecutionEngine`, or `AccelExecutionEngine` (`HVF`/`KVM`), with `SharedTbStore::kDefaultCapacityBytes = 64 MiB` for SMP JIT.

### Staged `Machine::Create()` Pipeline

`Machine::Create(const MachineConfig& cfg)` executes five strictly ordered initialization stages:

1. **`ValidateMachineConfig(cfg)`:** Checks non-empty `boot.kernel_path`, `1 <= num_cpus <= kMaxCpus`, `ValidateBoardConfig(cfg)` (universal axes + per-board `ValidateConfig`), and RV64 `--initrd`/`--dtb-dump` ↔ `--bios` coupling before allocating host resources.
2. **`ConfigureTracing()` & `InitHostBackends()`:** Configures `spdlog` trace channels (`tb,trap,irq,all`) and delegates to `host_io_.InitBackends(cfg_.platform, logger_.get())` to initialize optional `UserNetBackend` (`libslirp` + eager `--hostfwd` bind), `VncServer` (`--vnc`), and `HostAudioBackend` (`--audio`).
3. **`InitPlatform()`:**
   - For `--exec hvf|kvm`: calls `CreateHypervisorPlatform(cfg)` to create `HypervisorVm`, build `HypervisorIrqChipConfig`, validate host IPA bounds, create the in-kernel GIC, and wrap `HypervisorIrqController` + `AccelStartupBarrier` + `PlatformBoardConfig::InKernelGicLayout`.
   - Builds `PlatformBoardConfig`, calls `CreateBoard(board_cfg)`, binds host net/display backends (`BindHostBackends`), maps every guest DRAM segment zero-copy into `hv_vm_` (`MapMemory`), creates `SmpCoordinator` (wiring `hv_vm_->KickAllVcpus()` on accelerated runs), and calls `host_io_.CreateEventLoop()`.
4. **`InitCpuEngines()`:** Allocates `CpuContext`s and `ArchCpu`s, creates `SharedTbStore` (for SMP JIT, default `64 MiB`), attaches per-CPU `ExecutionEngine`s and `CpuRuntimeHooks`, and runs `ctx.ResetToBoot(cpu_boot, /*is_warm_reboot=*/false)`.
5. **`InitGdb()`:** Wires `GdbHostHooks` and creates `GdbSessionController` with the board's `PrimaryAppCpuId()` and hypervisor hardware breakpoint/watchpoint capacities.

### Grouped `MachineConfig` (`src/machine/machine_config.hpp`)

Separated cleanly from `machine.hpp` with `std::optional` single-point defaulting and pre-parsed backend configs (`VncConfig`, `AudioConfig`):

| Sub-Struct | Key Fields & Defaults |
|---|---|
| `boot` (`BootConfig`) | `bios_path` (RV64), `kernel_path` (ELF64 / `Image` / `bzImage`), `initrd_path`, `cmdline` (board default: `ttyS0` / `ttySIF0` / `ttyAMA0` / `ttyS0 earlycon=uart,io,0x3f8`), `dtb_dump_path`, `disk_path` |
| `platform` (`PlatformConfig`) | `arch = RISCV64` (`riscv64\|aarch64\|x86_64`), `board_kind` (default: `virt` on RV64/ARM64, `q35` on `x86_64`), `isa_str` (`kDefaultRiscv64Isa` on RV64), `ram_mb = 128`, `num_cpus` (`virt`/`q35`: `1..8` default `1`; `sifive_u`: `2..5` default `2`), `exec_mode = JIT` (`jit\|ir-interp\|hvf\|kvm`), `std::optional<VirtioTransportMode> virtio_transport` (`EffectiveVirtioTransport()` → `PCI`; PCI-only on `q35`), `aia_mode = NONE`, `console_mode = AUTO`, `net_mode = NONE`, `hostfwd_rules`, `shares` (max 16 PCI / 4 MMIO), `virtio_fs_queues = 0` (`auto = clamp(num_cpus, 1, 4)`), `std::optional<uint32_t> virtio_fs_dax_mb` (`EffectiveVirtioFsDaxMb()` → `0` under HVF/KVM, `kVirtioFsDefaultDaxMb` under JIT/IR), `std::optional<VncConfig> vnc`, `AudioConfig audio{}`, `enable_virtio_rng = true`, `no_reboot = false` |
| `debug` (`DebugConfig`) | `gdb_listen`, `gdb_wait = true`, `dump_ir`, `dump_asm`, `print_stats`, `enable_inline_stats`, `trace_channels` (`tb,trap,irq,all`) |
| `runtime` (`RuntimeConfig`) | `enable_htif`, `max_insns = 0`, `enable_stdin = true`, `insns_per_tick = 1`, `shared_code_cache_bytes = 0` (`0` → `SharedTbStore::kDefaultCapacityBytes = 64 MiB`), `uart_tx_callback` |

### `CpuContext::ResetToBoot()` & Unified Warm Reboot

`CpuContext::ResetToBoot(const CpuBootParams& boot, bool is_warm_reboot)` unifies cold boot and warm reboot: on warm reboot it drains `pending_smc_pages`, resets `cpu = CpuState{}` while preserving cumulative `tlb_hits`, `indirect_cache_hits`, and engine-owned `jump_cache_ptr`, and delegates architectural reset to `arch->ResetToBoot(...)`.

**Warm Reboot Sequence (`SifiveTest 0x7777`, `SifiveGpio` pin 10, `PSCI SYSTEM_RESET`, `KVM_EXIT_SYSTEM_EVENT`, or Q35 ICH9 `0x0CF9`):**
1. If `--no-reboot` is set, `Machine` converts reset into clean exit `0`; otherwise `SmpCoordinator::RequestReboot()` halts all CPUs (kicking running HVF/KVM vCPUs).
2. All worker threads exit `RunCpuLoop` (`CpuExitGuard` calls `OnThreadStop()` so HVF/KVM vCPUs destroy on their owning OS threads strictly before `MarkCpuExited()`) and join. `host_io_.DetachAndStop(board_.get(), gdb_.get(), /*drain_async_io=*/true, /*shutdown_async_io=*/false)` detaches GDB, host backends, board timers, and `HostConsole`, stops `IoEventLoop`, and drains async I/O.
3. `PerformWarmReboot()` calls `hv_vm_->ResetVm()` (on HVF/KVM, while `active_vcpu_count_ == 0`), runs `board_->ResetDevices()` in leaf-first order, calls `host_io_.ResetBackends()` (preserving bound `hostfwd` and VNC listeners), clears DRAM (`AlignedDramBuffer::ZeroFill()`) and reloads boot images + fresh DTB/ACPI (`board_->ReloadBootImages()`), flushes `SharedTbStore` and per-CPU JIT caches, resets all `CpuContext`s, preserves active GDB sessions/breakpoints (`gdb_->ResetForWarmReboot()`), and calls `smp_->PrepareForReboot()` (preserving cumulative stats).
4. The next boot pass resets `accel_startup_barrier_`, re-attaches host I/O backends via `host_io_.AttachAndStart(...)`, re-seeds `VirtioConsole` dimensions, restarts `IoEventLoop`, and spawns fresh workers.

### Teardown & Destruction Ordering

- **`~Machine()` body:** Calls the single idempotent teardown path `host_io_.DetachAndStop(board_.get(), gdb_.get(), /*drain_async_io=*/false, /*shutdown_async_io=*/true)`, which shuts down async VirtIO worker pools and cancels board timers, detaches GDB and all backend/console watchers, and joins the `libuv` thread.
- **Exact reverse member destruction order (`src/machine/machine.hpp`):**
  `gdb_` → `smp_` → `cpus_` → `shared_tb_store_` → `board_` → `accel_startup_barrier_` → `hv_irq_ctrl_` → `hv_vm_` → **`host_io_` (`audio_backend_` → `vnc_server_` → `user_net_` → `console_` → `io_loop_` destroyed strictly last)**.

---

## 4. Host I/O Loop (`libuv`) & Interactive TTY (`HostConsole`)

### `IoEventLoop` (`src/host/io/io_event_loop.{hpp,cpp}`)

Cross-platform `libuv`-backed (`kqueue` on macOS, `epoll` on Linux) background event loop behind pImpl (`<uv.h>` strictly private to `.cpp`), shared by `HostConsole`, `GdbSessionController`, `UserNetBackend`, `VncServer`, `HostAudioBackend`, `GoldfishRtc`, `Pl031`, and `X86CmosRtc`:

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

### Pinned Dependencies (`vcpkg.json`, version `0.2.0`)

All 11 dependencies are pinned via `vcpkg.json`'s `builtin-baseline` (zero custom overlay ports) covering all 3 target architectures (`riscv64`, `aarch64`, and `x86_64`): `asmjit`, `capstone` (`arm64`, `riscv`, `x86`), `cli11`, `dtc` (`libfdt`), `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`. Native OS integrations (`AudioToolbox.framework`, `Hypervisor.framework`, Linux `/dev/kvm`) require zero additional `vcpkg` packages.

### Modular CMake Targets & 6 Layered Test Executables

Root `CMakeLists.txt` (`project(prism VERSION 0.2.0 LANGUAGES CXX)`), `src/CMakeLists.txt`, 6 per-module `src/<module>/CMakeLists.txt` files (`C++20`, `-Wall -Wextra -Wpedantic`, optional `-DPRISM_WARNINGS_AS_ERRORS=ON`), and `tests/CMakeLists.txt` build 6 layered CTest binaries (**641** unit & differential tests):

| Test Executable | Test Files | Architectural Layer Scope |
|---|---|---|
| `prism_core_tests` | `test_a64_core`, `test_core`, `test_csr_trap`, `test_fp_helpers`, `test_x86_core`, `test_x86_fp_simd` | Layer 0–1: RV64, AArch64 & `x86_64` CPU, CSR/sysregs, PMP, Sdtrig, traps, shared SoftFP/HardFloat, 80-bit `Float80` x87 + SSE4.2, ARMv8 ASIMD, disassembler |
| `prism_mmu_tests` | `test_a64_mmu`, `test_mmu_tlb`, `test_x86_mmu` | Layer 0–2: RV64 Sv39/48/57, ARMv8 VMSAv8-64 & `x86_64` 4-level walkers, `SoftTlb`, `BlockRangeFilter`, multi-segment `AlignedDramBuffer`, `IoPortSpace`, MMIO routing |
| `prism_jit_tests` | `test_a64_frontend`, `test_x86_decoder`, `test_x86_trans_int`, `test_x86_trans_fp_simd`, `test_x86_trans_sys`, `test_ir`, `test_decoder`, `test_translators`, `test_translator_tb`, `test_reg_alloc`, `test_jit_runtime`, `test_chaining`, `test_shared_tb_store` | Layer 1: 84-op Flat SSA IR, generated RV64 & A64 decoders, split `x86_64` decoder/int/FP+SIMD/sys frontend & flag-liveness tests, linear-scan RegAlloc, ARM64/`x86_64` backends, TB chaining, SMP store |
| `prism_hw_host_tests` | `test_aia`, `test_arm_hw`, `test_audio`, `test_devices_async_io`, `test_devices_intc_timer`, `test_devices_uart_rtc_bus`, `test_devices_virtio`, `test_display`, `test_hvf`, `test_kvm`, `test_net`, `test_pci`, `test_sifive_u`, `test_virtio_fs_dax_async`, `test_virtio_fs_ops`, `test_x86_hw` | Layer 1–2: AIA/IMSIC, GICv3/ITS/PL011/PL031, `X86ApicController` & Q35 I/O port peripherals, PCIe/MSI-X/VirtIO, SiFive FU540, shared timers/UART/RTC/bus, FUSE/DAX, VNC, audio, `libslirp`, HVF, KVM |
| `prism_machine_tests` | `test_a64_baremetal`, `test_arm_virt_machine`, `test_cli`, `test_fdt_boot`, `test_gdb_aarch64`, `test_gdb_riscv`, `test_gdb_rsp`, `test_gdb_x86`, `test_machine_config_board`, `test_machine_elf`, `test_machine_runtime_smp`, `test_smp`, `test_x86_baremetal_int`, `test_x86_baremetal_sys_fp`, `test_x86_q35_apic_acpi`, `test_x86_q35_platform`, `test_x86_q35_smp_virtio` | Layer 3–4: CLI parsing, Boot/FDT/ACPI, split RV64/AArch64/`x86_64`/RSP GDB tests, `Machine`, `HostIoSession`, `BoardDescriptor`, `VirtBoard`, `SifiveUBoard`, `ArmVirtBoard`, `X86Q35Board`, HVF/KVM SMP2 bare-metal, SMP |
| `prism_diff_tests` | `tests/diff/test_a64_ir_vs_jit.cpp`, `tests/diff/test_ir_vs_jit.cpp`, `tests/diff/test_x86_diff_int.cpp`, `tests/diff/test_x86_diff_fp_simd.cpp`, `tests/diff/test_x86_diff_sys.cpp` | Differential IR interpreter vs native JIT parity (RV64, AArch64 & split `x86_64` int/FP+SIMD/sys) |

### System Tests, Presets & Local Verification

- **System integration harness (`tests/system/`) & unified benchmarks (`scripts/bench.py`):** Shared runner helpers in `tests/system/helpers.py` and `tests/system/gdb_helpers.py` drive marker-tagged pytest suites (`test_riscv_{linux_boot,virtio,sifive_u}.py`, `test_arm64_{linux_boot,accel}.py`, `test_x86_64_linux_boot.py`, `test_gdb_{riscv,aarch64,x86_64}.py`, `test_riscv_tests.py`, `test_xv6.py`, `test_xv6_smp.py`), while `scripts/bench.py` unifies Linux 6.12, freestanding `compute_bench`, `xv6`, and standalone ELF benchmarks with JSON `--save`/`--compare` baselines.
- **4 CMake presets (`CMakePresets.json`):** `default` (`RelWithDebInfo`), `debug` (`Debug`), `asan-ubsan` (ASan + UBSan with `-D__SANITIZER_DISABLE_CONTAINER_OVERFLOW__`), `tsan` (ThreadSanitizer).
- **Static & format gates:** `clang-format --dry-run --Werror`, `python3 scripts/check_include_dag.py --verbose`, `scripts/gen_rv64_decoder.py --validate-only`, `scripts/gen_a64_decoder.py --validate-only`, and `python3 -m unittest discover -s tests/scripts`.
