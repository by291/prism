# `prism` `x86_64` Guest Architecture & QEMU `q35` Platform Design

**Date:** 2026-12-20
**Status:** Approved
**Target CLI:** `prism --arch x86_64 [-M q35] [--exec jit|ir-interp] [--smp 1..8] ...`

---

## 1. Intent & Why

`prism` already emulates `riscv64` (`virt`, `sifive_u`) and `aarch64` (`virt`) at near-QEMU parity, booting unmodified upstream Alpine Linux 6.12 LTS (both CLI and X11/JWM graphical desktop) with SMP 1..8, unified PCIe ECAM + MSI-X VirtIO 1.2 peripherals, multi-CPU GDB debugging, and warm reboot.

This design adds **`x86_64`** as a first-class third guest architecture matching the same standard QEMU platform bar (`q35` direct Linux kernel boot), while preserving `prism`'s strict 6-module / 4-layer architecture, zero circular dependencies, header hygiene, zero-dependency core philosophy, and high-performance native JIT execution on Apple Silicon ARM64, Linux ARM64, and Linux `x86_64` hosts.

Because `x86_64` is a large, long-lived subsystem, the architecture is designed for long-term maintainability and split into six incremental, independently verifiable delivery phases (Phase 0 through Phase 5).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Standard QEMU `q35` Linux Parity (`--arch x86_64 -M q35`):**
  - Direct-boot unmodified upstream `x86_64` Linux 6.12 LTS `bzImage` / `vmlinuz-lts` (Linux 64-bit boot protocol entering `startup_64`) and bare-metal `EM_X86_64` ELF64 test binaries.
  - Boot Alpine Linux 6.12 LTS to both interactive CLI (`ttyS0` / `hvc0`) and graphical X11/JWM desktop (`--vnc`, `--audio`).
  - Support `--smp 1..8` via standard LAPIC `INIT-SIPI-SIPI` secondary CPU bring-up, SMP IPIs, and cross-CPU TLB shootdowns.
  - Reuse all 8 existing VirtIO 1.2 device classes (`blk`, `rng`, `console`, `net`/`libslirp`, `fs` FUSE+DAX, `gpu`/VNC, `input`, `snd`) over Q35 PCIe ECAM + MSI-X.
  - Support `--exec jit` (default) and `--exec ir-interp` with full IR-vs-JIT differential verification (`prism_diff_tests`).
  - Support all-stop multi-CPU GDB RSP debugging (`i386:x86-64` Target XML, breakpoints, watchpoints) and clean warm reboot (`--no-reboot` and guest-initiated reset/poweroff).
- **ISA Baseline:**
  - 64-bit Long Mode targeting **x86-64-v2** (`MMX`, `SSE`, `SSE2`, `SSE3`, `SSSE3`, `SSE4.1`, `SSE4.2`, `POPCNT`, `CMPXCHG16B`, `LAHF`/`SAHF`, `CMOV`, `FXSAVE`/`FXRSTOR`, `SYSCALL`/`SYSRET`, `RDTSC`/`RDTSCP`, `FSGSBASE`, `CLFLUSH`) plus **true 80-bit `x87`** (including x87 transcendentals/reductions required by System V AMD64 `long double` and `musl`/`glibc` `libm`).
  - Minimal 16-bit Real Mode / 32-bit Protected Mode transition subset strictly sufficient for Linux SMP `trampoline_64.S` (`INIT-SIPI-SIPI` → Protected Mode → Long Mode).
- **Architectural Discipline:**
  - Strictly obey `scripts/check_include_dag.py` (6 static libraries across 4 layers, sibling arch/board isolation, third-party header containment).
  - Add **zero** new third-party dependencies to `vcpkg.json` (Capstone `x86` is already enabled).

### Non-Goals (Explicitly Out of Scope for This Project)
- **Full Legacy PC / Firmware Boot:** No SeaBIOS, OVMF/UEFI, GRUB/ISO/MBR boot, VGA text/BIOS interrupts, 8259 PIC, full 8254 PIT, i8042 PS/2 keyboard/mouse, floppy/IDE/AHCI, or ICH9 SMBus/SMM.
- **32-bit Userland & Legacy Modes:** No IA-32 32-bit compatibility mode userland (`CONFIG_IA32_EMULATION`), no Virtual-8086 mode, no general 16-bit Real Mode beyond the SMP AP trampoline subset.
- **Vector Extensions Beyond 128-bit:** No `AVX`, `AVX2`, `FMA3`, `AVX-512`, `XSAVE` extended states beyond `FXSAVE`/SSE (`XMM0..15`), or `AES-NI`/`SHA` (explicitly unadvertised in CPUID).
- **Hardware Virtualization (`--exec kvm` on Linux `x86_64`):** Deferred to a separate follow-up project that refactors `src/host/virt/` for multi-arch hypervisors. `--exec hvf` and `--exec kvm` remain rejected for `--arch x86_64` during early CLI validation.
- **Nested Virtualization & 5-Level Paging:** No VMX/SVM and no `LA57` (5-level paging); CPUID advertises 4-level paging (48-bit canonical VA, 40-bit PA).

### Anti-Goals
- **No Regression to RV64 / AArch64 Hot Paths:** Existing `CpuState` offsets for RV64 and AArch64 must not shift; existing 478 unit/differential tests and Linux boot performance on RV64/AArch64 must remain unaffected.
- **No Layer Violations or Cross-Arch Leakage:** `jit/ir/`, `jit/backend/`, `core/cpu/`, `core/mmu/`, generic `machine/`, and `hw/` (beyond clean `core/arch/x86_64/` interface headers) must never pull in concrete x86_64 internals.
- **No Bloated Eager Flag Lowering:** Never emit full 6-flag (CF/PF/AF/ZF/SF/OF) computation on every ALU instruction.

---

## 3. Architectural Constraints (Grounded in Current Codebase)

1. **6-Module / 4-Layer Include DAG (`scripts/check_include_dag.py`):**
   - `core` (Layer 0) ← `jit` / `host` / `debug` (Layer 1) ← `hw` (Layer 2) ← `machine` (Layer 3) ← `src/main.cpp` (Layer 4).
   - Sibling isolation: `core/arch/x86_64/`, `jit/frontend/x86_64/`, `machine/arch/x86_64/`, and `machine/boards/x86_q35/` must never include sibling RV64/AArch64 trees.
   - `src/jit/` must never include Capstone or third-party disassembly libraries.
2. **`CpuState` ABI (`src/core/cpu/cpu_state.hpp`):**
   - Must stay standard-layout, trivially copyable, `offsetof(gpr) == 0`, and `sizeof(CpuState) <= 4096` for single-instruction ARM64 `[x19, #off]` and `x86_64` `[r12 + disp]` addressing.
   - Currently ~1 KiB used; ~3 KiB headroom remains.
3. **4-Bank `SoftTlb` (`src/core/mmu/soft_tlb.hpp`):**
   - Fixed 4 banks (`USER`, `SUPERVISOR`, `SUPERVISOR_SUM`, `MACHINE`) × 1,024 entries × 32 B.
   - `x86_64` maps directly without changing `SoftTlb` ABI:
     - `CR0.PG == 0` → `MACHINE`
     - `CPL == 3` → `USER`
     - `CPL == 0 && CR4.SMAP && !RFLAGS.AC` → `SUPERVISOR`
     - `CPL == 0 && (!CR4.SMAP || RFLAGS.AC)` → `SUPERVISOR_SUM` (so `STAC`/`CLAC` switches banks in O(1) with zero TB flush).
   - `SoftTlb::FlushNonGlobalSv39()` already preserves `PTE.G == 1` entries for `CR3` switches when `CR4.PGE == 1`.
4. **Variable-Length 1–15 Byte Instructions & TB Caches (`src/jit/backend/tb_types.hpp`):**
   - `JumpCacheEntry` already checks `tb_entry != nullptr` in both ARM64 and `x86_64` stubs (`arm64_stubs.cpp`, `x86_64_stubs.cpp`), so `kInvalidJumpVaddr = ~0ULL` remains safe for 1-byte-aligned PCs.
   - `ClassifyTbChain()` currently detects page-straddling TBs by checking `(start_pc & kPageMask) == 0xFFE`. This **must** be generalized to `from_tb.phys_page1 != kInvalidPhysPage || to_tb.phys_page1 != kInvalidPhysPage` so any `x86_64` instruction crossing a 4 KiB boundary from `0xFF2..0xFFF` is handled safely.
5. **Q35 Physical RAM Split (`src/core/mmu/address_space.hpp`):**
   - Unlike RV64 (`0x8000'0000`) and AArch64 (`0x4000'0000`), Q35 DRAM begins at physical address `0x0000'0000` with a PCI/MMIO hole below 4 GiB (`0x8000'0000..0xFFFF'FFFF`).
   - `AddressSpace` currently supports one contiguous DRAM buffer. To support `--ram-mb > 2048` cleanly on Q35, `AddressSpace` needs an optional second high-DRAM segment at `0x1'0000'0000` (with zero overhead for single-segment RV64/AArch64 boards).
6. **C++20 / Sanitizer & Format Gates:**
   - All DRAM/PTE/atomic memory operations use `std::atomic_ref` (`DramLoadRelaxed` / `DramStoreRelaxed` / atomic CAS) for TSan cleanliness.
   - Passes `default`, `asan-ubsan`, and `tsan` CMake presets, `clang-format --dry-run --Werror`, and `scripts/check_include_dag.py --verbose`.

---

## 4. Approaches Considered & Decision

Three architectural approaches were evaluated before selecting Approach 1:

| Approach | Summary | Trade-offs |
|---|---|---|
| **Approach 1 (Selected): Native Table-Driven Decoder + Lazy RFLAGS + Standard `q35` with Minimal AP Trampoline** | Zero-dependency compact table-driven decoder in `src/jit/frontend/x86_64/` (64-bit Long Mode + ~30-instruction 16/32-bit subset for Linux `trampoline_64.S`), QEMU-style lazy RFLAGS (`cc_op`/`cc_dst`/`cc_src`) on existing Flat SSA IR, static minimal ACPI + LAPIC/IOAPIC + `IoPortSpace` + reused `Uart16550`/`PciHostBridge`/`VirtioBoardHost`. | **Pros:** Zero new dependencies; honors all 4-layer include rules; highest JIT performance on ARM64 hosts (existing IR optimizer DCE eliminates dead flag writes); compatible with *any* standard upstream `x86_64` Linux kernel and bare-metal SMP tests.<br>**Cons:** Requires authoring and maintaining a clean x86_64 decode table and tiny 16/32-bit trampoline switch path. |
| **Approach 2 (Rejected): Third-Party Decoder (Capstone / Zydis) + Eager RFLAGS** | Decode guest instructions via Capstone or new `zydis` dependency; compute all 6 RFLAGS bits eagerly on every ALU instruction. | **Pros:** Faster initial bring-up; straightforward single-step `rflags` inspection.<br>**Cons:** Capstone allocates per instruction and violates `prism_jit` isolation; `zydis` adds a new dependency; eager 6-flag lowering (including `PF`/`AF`) inflates TBs 2–3× and severely degrades Apple Silicon JIT performance. |
| **Approach 3 (Rejected): Native Decoder + Lazy RFLAGS + ACPI 6.4 MADT Wakeup Only (No 16/32-bit Trampoline)** | Same CPU/board as Approach 1, but zero 16/32-bit code — SMP APs wake exclusively via ACPI 6.4 MADT Multiprocessor Wakeup Mailbox in 64-bit mode. | **Pros:** Strictly 64-bit-only CPU frontend.<br>**Cons:** Depends on guest kernel ACPI MADT wakeup support; breaks compatibility with kernels without it and with standard `INIT-SIPI-SIPI` SMP tests, diverging from real QEMU `q35` behavior. |

**Why Approach 1 was chosen:** It aligns with `prism`'s long-term architectural standards (layer isolation, zero extra deps, competitive JIT speed on Apple Silicon) while matching real QEMU `q35` guest compatibility across arbitrary upstream Linux kernels.

---

## 5. High-Level Architecture & Module Layout

### 5.1 Directory & File Map

```text
src/core/
  io_port_device.hpp         # Arch-neutral Layer 0 16-bit I/O port device contract (counterpart to mmio_device.hpp)

src/core/mmu/
  io_port_space.{hpp,cpp}    # Disjoint sorted 16-bit I/O port bus (0x0000..0xFFFF, 1/2/4B Read/Peek/Write, RAZ/WI)

src/core/arch/x86_64/
  x86_defs.hpp               # Arch constants, reg IDs, X86HotSlot (CpuState::arch_u64[0..7]), EFLAGS/CR/MSR/CPUID defs, X86TbSpecFlags, X86CcOp enum
  x86_apic_interface.hpp     # Abstract X86ApicTarget (LAPIC MMIO/MSR/IPI/timer/IRQ ack) used by hw/intc/
  x86_sysregs.{hpp,cpp}      # CR0/2/3/4/8, EFER, GDT/IDT/LDT/TSS, SegmentCache, MSRs, CPUID
  x86_flags.{hpp,cpp}        # Lazy RFLAGS evaluator (ComputeRflags, EvaluateCc, parity/AF/OF/CF tables)
  x86_trap.{hpp,cpp}         # IDT64 vectoring (#DE..#XF, IRQ, NMI, INT n, IST, Ring 3<->0 stack switch)
  x86_page_table_walker.{hpp,cpp}  # 4-level PML4->PDPT->PD->PT walker (4K/2M/1G, NXE/WP/SMEP/SMAP/PGE, A/D)
  x86_mmu.{hpp,cpp}          # SoftTlb fast paths, canonical checks, cross-page safety, LOCK atomics, watchpoints
  x86_fp_helpers.{hpp,cpp}   # prism::softfp IEEE-754 SSE scalar adapter (MXCSR FTZ/DAZ/RM) + HardFloat fast path + 80-bit floatx80 x87 & transcendentals
  x86_simd_helpers.{hpp,cpp} # 64-bit MMX (aliasing ST(0..7)) & 128-bit XMM SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2 & FXSAVE/FXRSTOR helpers
  x86_runtime_helpers.{hpp,cpp}    # C-ABI JIT helpers (slow load/store, IN/OUT, MSR, CPUID, SYSCALL/SYSRET, IRETQ, HLT, INVLPG, LOCK)

src/jit/frontend/x86_64/
  x86_decoder.{hpp,cpp}      # Table-driven 1–15B decoder (Long Mode + minimal 16/32-bit trampoline mode)
  x86_translator.{hpp,cpp}   # TB driver (page-boundary stop, 0xFF2..0xFFF straddle, breakpoint truncation)
  x86_translator_internal.hpp# Shared lowering context, ModR/M EA builder, lazy-CC emitters
  trans_x86_alu.cpp          # Integer ALU, shifts/rotates, bitmanip (BSF/BSR/BT*/POPCNT/BSWAP), MUL/DIV, CMPXCHG/LOCK
  trans_x86_ctrl.cpp         # JMP/Jcc/CALL/RET/LOOP/CMOVcc/SETcc, string ops (MOVS/STOS/CMPS/SCAS + REP)
  trans_x86_sys.cpp          # SYSCALL/SYSRET, SYSENTER/SYSEXIT, INT/IRETQ, CR/DR/MSR, CPUID, IN/OUT, HLT, INVLPG, STAC/CLAC, LGDT/LIDT
  trans_x86_fp_simd.cpp      # MMX, SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2 scalar & packed lowering + 80-bit x87 lowering

src/hw/intc/
  x86_apic.{hpp,cpp}         # Per-CPU LAPIC (xAPIC MMIO 0xFEE0_0000 + Timer/TSC-Deadline + INIT/SIPI/IPI) + IOAPIC (0xFEC0_0000) implementing PlatformIrqController

src/hw/x86/
  x86_cmos_rtc.{hpp,cpp}     # MC146818 CMOS/RTC (ports 0x70/0x71, UTC time, periodic/alarm IRQ -> GSI 8)
  x86_acpi_pm.{hpp,cpp}      # ACPI PM Timer (3.579545 MHz), PM1a_CNT S5 poweroff, 0xCF9 reset control, minimal PIT ch2 timer stub (0x40..0x43, 0x61)
  x86_uart_port.{hpp,cpp}    # Thin IoPortDevice adapter wrapping existing Uart16550 at COM1 0x3F8..0x3FF -> GSI 4
  x86_pci_io.{hpp,cpp}       # Legacy PCI config ports 0x0CF8/0x0CFC forwarding to existing PciHostBridge::EcamDevice()

src/machine/boot/
  acpi_builder.{hpp,cpp}     # Zero-dependency arch-neutral ACPI SDT checksum & minimal deterministic AML byte builder (counterpart to fdt_builder)

src/machine/arch/x86_64/
  x86_cpu.{hpp,cpp}          # ArchCpu implementation, AP power/WAIT-FOR-SIPI state, GDB i386:x86-64 Target XML & reg access

src/machine/boards/x86_q35/
  x86_q35_map.hpp            # Q35 physical memory, I/O port, and GSI/IRQ address maps
  x86_acpi.{hpp,cpp}         # Q35 static ACPI v2/v6 table assembly (RSDP, XSDT, FADT, MADT, MCFG, DSDT) using AcpiBuilder
  x86_boot_loader.{hpp,cpp}  # Linux 64-bit bzImage loader (boot_params, e820, identity page tables, GDT, startup_64) + EM_X86_64 ELF64
  x86_q35_board.{hpp,cpp}    # PlatformBoard implementation composing AddressSpace, IoPortSpace, X86ApicController, VirtioBoardHost, COM1, RTC, ACPI PM
```

### 5.2 Shared Layer Contracts & Minimal Touchpoints

1. **`src/core/types.hpp`:**
   - Add `GuestArch::X86_64 = 2` (`"x86_64"`).
2. **`src/core/cpu/cpu_state.hpp` (Arch-Neutral Hot-Slot Bank):**
   - Reuse `gpr[0..15]` for `RAX..R15` (architectural encoding order `0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8..15=R8..R15`), `fpr[0..15]` + `vreg_hi[0..15]` for `XMM0..XMM15` (128-bit), and `pc` for `RIP`.
   - Replace per-arch named fields (`pstate`, `tpidr_el0`, `tpidr_el1`, `tpidrro_el0`, `sp_el0`) and the arch-specific `CpuFieldId` switch in `ir_interpreter.cpp` with a universal **16-slot arch-neutral `uint64_t arch_u64[kNumArchHotU64]{}`** bank (`kNumArchHotU64 = 16`, 128 B, total `sizeof(CpuState)` ~1.1 KiB << 4 KiB).
   - `IrOp::READ_CPU_U64` / `WRITE_CPU_U64` address `arch_u64[slot]` (`0..15`) uniformly across `ir_interpreter`, `ir_optimizer` (`RegCacheBank`), `arm64_lower`, and `x86_64_lower` with zero arch-specific names or switches in shared Layer 0/1 code:
     - AArch64 maps `PSTATE`, `TPIDR_EL0`, `TPIDR_EL1`, `TPIDRRO_EL0`, `SP_EL0` onto `arch_u64[0..4]` via typed inline accessors in `a64_defs.hpp`.
     - `x86_64` maps `CC_OP`, `CC_DST`, `CC_SRC`, `CC_SRC2`, `RFLAGS`, `FS_BASE`, `GS_BASE`, `MXCSR` onto `arch_u64[0..7]` via typed inline accessors in `x86_defs.hpp`.
3. **`src/core/mmu/address_space.{hpp,cpp}` (Multi-Segment DRAM):**
   - Generalize `AddressSpace` to hold up to `kMaxDramSegments = 4` disjoint DRAM segments (`AddDramSegment(base, size)`, `DramSegments()` span, `TotalDramSize()`), keeping segment 0 checked first so single-segment RV64/AArch64 boards incur zero overhead. Each segment owns its own `AlignedDramBuffer` and atomic code-page bitmap. Hypervisor memory mapping iterates `bus.DramSegments()` cleanly.
4. **`src/core/io_port_device.hpp` & `src/core/mmu/io_port_space.{hpp,cpp}`:**
   - First-class Layer 0 16-bit I/O port bus (`0x0000..0xFFFF`, 1/2/4-byte `Read`/`Peek`/`Write`, RAZ/WI unmapped ports) decoupled from `core/arch/x86_64/` so `hw/x86/*`, `core/arch/x86_64/*`, `machine/boards/x86_q35/*`, and future `x86_64` KVM `KVM_EXIT_IO` share one contract.
5. **`src/core/mmu/soft_tlb.{hpp,cpp}` & `src/jit/backend/tb_types.hpp`:**
   - Rename legacy RISC-V `SoftTlb::FlushSv39()` / `FlushNonGlobalSv39()` / `kSv39BankCount` to arch-neutral `FlushPaged()` / `FlushNonGlobalPaged()` / `kPagedBankCount`.
   - Define universal `kTbSpecFlagStraddle = uint32_t{1} << 31` in Layer 0 `src/core/types.hpp` (shared by `core/arch/riscv/tb_spec_flags.hpp`, `core/arch/x86_64/x86_defs.hpp`, and `jit/backend/tb_types.hpp`) so `ClassifyTbChain()` has zero `GuestArch` branching: it unconditionally masks `~kTbSpecFlagStraddle` and treats any TB with `phys_page1 != kInvalidPhysPage` or `(flags & kTbSpecFlagStraddle) != 0` as a cross-page straddle.
   - `TbKey::priv_bank` maps `CPL == 3` → `kPrivBankUser (0)` and `CPL == 0` → `kPrivBankSupervisor (1)` (plus `CR0.PG == 0` / real-mode trampoline → `kPrivBankMachine (2)`).
   - `X86TbSpecFlags` packs: `cpl` (`[0]`), `mode` (`[2:1]`), `pg` (`[3]`), `sse_en` (`[4]`), `fsgsbase_en` (`[5]`), `pcrel` (`[6]`), `isa_profile` (`[23:16]`), and `straddle` (`[31]` = `kTbSpecFlagStraddle`).
6. **`src/machine/platform_config.hpp`, `platform_board.hpp`, `cpu_context.hpp`, `board_factory.cpp`, `main.cpp`:**
   - Generalize `PlatformBootInfo` & `CpuBootParams` with arch-neutral `boot_args[4]` (alongside typed accessors) so RV64 (`dtb`/`fw_dynamic`), AArch64 (`dtb`), and `x86_64` (`boot_params`/`CR3`/`GDTR`) share one boot & warm-reboot handoff contract.
   - Add `BoardKind::Q35 = 2` (`"q35"`) and centralize `DefaultBoardKindForArch(arch)` / `DefaultIsaForArch(arch)` so `src/main.cpp` has no hardcoded RV64 defaults.
   - Early CLI validation rejects `--bios`, `--aia`, `--exec hvf`, `--exec kvm`, and `--virtio-transport mmio` on `x86_64 q35`.
7. **`scripts/check_include_dag.py`:**
   - Verify `core/arch/x86_64`, `jit/frontend/x86_64`, `machine/arch/x86_64`, `machine/boards/x86_q35`, and `hw/x86` follow all existing isolation rules automatically.

### 5.3 Lazy RFLAGS & Flat SSA IR Strategy

- **Deferred Evaluation (`CcOp`):**
  - ALU instructions write `{x86_cc_op, x86_cc_dst, x86_cc_src [, x86_cc_src2]}` via `WRITE_CPU_U64`.
  - Within a basic block, `x86_translator` tracks in-block dirty lazy-CC temporaries in local SSA registers and only flushes them to `CpuState` at TB exits, traps, or helper calls (eliminating redundant memory stores inside loops!).
  - When a `Jcc`, `SETcc`, or `CMOVcc` immediately follows a known `CcOp` in the same TB (the 90%+ common case: `CMP/TEST/SUB/ADD/DEC` → `Jcc`), the translator **fuses** it directly into `IrOp::BRANCH_COND` / `IrOp::SET_COND` on the SSA operands without ever materializing `RFLAGS`!
  - Cross-TB or rare flag consumers (`LAHF`, `PUSHF`, `ADC`/`SBB` after unknown `CcOp`, parity `JP`/`JNP`, `AF`) call a compact C-ABI helper `HelperX86ComputeRflags(CpuState*)` (and inline fast paths for `ZF`/`SF`/`CF`/`OF`).
- **IR Opcode Discipline:**
  - Phases 1–4 require **zero** mandatory new JIT backend opcodes — existing `IrOp` (`ADD`, `SUB`, `AND`, `OR`, `XOR`, `SHL`, `SHR_U`, `SHR_S`, `ROL`, `ROR`, `SEXT*`, `ZEXT*`, `CLZ`, `CTZ`, `CPOP`, `REV8`, `SET_COND`, `BRANCH_COND`, `READ/WRITE_CPU_U64`, `GUEST_LOAD/STORE`, `CALL_HELPER`, `FENCE`) plus `IrBlock::gpr0_is_zero = false` cover the full ISA.
  - Phase 5 may optionally add tiny general IR ops (e.g. `ZEXT8` or native 32-bit zero-extending ALU folding) backed by benchmark profiling.

### 5.3A `x87` (80-bit `floatx80`) & `MMX` Register Aliasing (Architect's Call)

- **True 80-bit Extended Precision (`floatx80`):** Because Alpine Linux `x86_64` (`musl`) uses 80-bit `long double` (`LDBL_MANT_DIG == 64`, `LDBL_MAX_EXP == 16384`) in `vfprintf`/`strtold`/`libm` (including `src/math/x86_64/*.s` x87 routines), and Apple Silicon ARM64 has only 64-bit `long double`, Phase 2 extends Layer 0 `prism::softfp` (`src/core/cpu/softfp.{hpp,cpp}`) with a pure-C++20 `Float80` engine (`{uint64_t mant, uint16_t sign_exp}`, explicit integer bit, 128-bit intermediate arithmetic, `FCW.PC` 24/53/64-bit rounding precision control, and exact `m80fp` load/store).
- **x87 Transcendentals & Reductions:** `FSIN`, `FCOS`, `FSINCOS`, `FPTAN`, `FPATAN`, `FYL2X`, `FYL2XP1`, `F2XM1`, `FPREM`/`FPREM1`, `FSCALE`, and `FXTRACT` are included in Phase 2 (`FPREM`/`FPREM1`/`FSCALE`/`FXTRACT` exact on `Float80`; trig/log/exp transcendentals implemented cleanly via `x86_fp_helpers.cpp` converting through high-precision/host `double` helpers so `musl` `libm` works without `#UD`).
- **`MMX` Baseline Support & Physical Aliasing:** `MMX` (`CPUID.01H:EDX[23]`) is mandatory in baseline `x86-64-v1`/`v2` (and probed/assumed by X11 `pixman`). `X86SysRegs` stores the 8 x87/MMX slots as raw 80-bit `{uint64_t mant, uint16_t sign_exp}` (`ST(0..7)` indexed via `FSW.TOP`), so `MM0..MM7` physically alias `mant` with proper `FTW` / `EMMS` / `FXSAVE` / `FXRSTOR` semantics, and the ~50 64-bit packed integer `MMX` ops share the underlying vector helpers with `SSE2` low-64-bit lanes.

### 5.4 Q35 Platform Memory, I/O Port, IRQ & Boot Map

#### Physical Memory Map (`src/machine/boards/x86_q35/x86_q35_map.hpp`)
| Region | Physical Range | Size | Notes |
|---|---|---|---|
| Low DRAM | `0x0000'0000 .. min(ram, 2 GiB)` | up to `2 GiB` | Includes zero-page `boot_params`, GDT/PTs, ACPI tables (`0x000E'0000`), kernel (`0x0100'0000` / reloc), initrd |
| PCIe ECAM Config Space | `0xB000'0000 .. 0xBFFF'FFFF` | `256 MiB` | Buses `0..255`, published in ACPI `MCFG`, backed by `PciHostBridge::EcamDevice()` |
| PCIe 32-bit MMIO Window | `0xC000'0000 .. 0xEFEF'FFFF` | `~767 MiB` | Backed by `PciHostBridge::Mmio32Device()`, published in DSDT `_CRS` |
| IOAPIC | `0xFEC0'0000 .. 0xFEC0'0FFF` | `4 KiB` | 24 redirection entries (GSIs `0..23`) |
| LAPIC (xAPIC MMIO) | `0xFEE0'0000 .. 0xFEE0'0FFF` | `4 KiB` | Per-CPU bank (`ctx.cpu_id`), also PCIe MSI target `0xFEE0'0000..0xFEEF'FFFF` |
| High DRAM (if `ram > 2 GiB`) | `0x1'0000'0000 .. 0x1'0000'0000 + (ram - 2 GiB)` | `ram - 2 GiB` | Optional second `AddressSpace` DRAM segment |
| PCIe 64-bit MMIO Window | `align_up(max(4 GiB, high_ram_end), 1 GiB)` | `16 GiB` | Backed by `PciHostBridge::Mmio64Device()` (VirtIO-fs DAX BAR4, 64-bit BARs) |

#### I/O Port Map (`IoPortSpace`)
| Port Range | Device | GSI / Notes |
|---|---|---|
| `0x0040..0x0043`, `0x0061` | Minimal PIT ch2 calibration stub | Lets Linux calibrate TSC / LAPIC cleanly without stalls |
| `0x0070..0x0071` | `X86CmosRtc` (MC146818) | GSI `8` (UTC wall clock + alarm via `IoEventLoop`) |
| `0x03F8..0x03FF` | `X86UartPort` → `Uart16550` (`ttyS0`) | GSI `4`, reuses existing `Uart16550` + `ConsoleDevice` |
| `0x0600..0x060F` | `X86AcpiPm` (`PM1a_EVT`, `PM1a_CNT`, `PM_TMR`) | `3.579545 MHz` wall-clock PM Timer + `SLP_TYP=S5` poweroff |
| `0x0CF8..0x0CFF` | `X86PciIo` + `0x0CF9` Reset Control | `0xCF8/0xCFC` → `PciHostBridge` Bus 0..255 config; `0xCF9` bit 2/3 → warm reboot |

#### ACPI Architecture (`src/machine/boot/acpi_builder.{hpp,cpp}`, `src/machine/boards/x86_q35/x86_acpi.{hpp,cpp}`, `src/hw/x86/x86_acpi_pm.{hpp,cpp}`)
`prism` currently has no ACPI implementation (`riscv64` and `aarch64` use `FdtBuilder` / `libfdt`). For `x86_64` `q35`, ACPI is the platform discovery and power-management backbone, implemented in pure C++20 with **zero new third-party dependencies**:
- **Arch-Neutral `AcpiBuilder` & Minimal AML Encoder (`src/machine/boot/acpi_builder.{hpp,cpp}`):**
  - Counterpart to `FdtBuilder` (lives in `src/machine/boot/` so future `aarch64` SBSA ACPI support can reuse it cleanly without touching `x86_q35`).
  - Handles standard `AcpiSdtHeader` serialization, 1-byte checksum finalization (`sum mod 256 == 0`), `RSDP` v2 extended checksum, and ~12–15 deterministic AML byte constructors (`PkgLength` 1–4B variable-length encoding, `NameSeg`/`NameString`, `Scope`, `Device`, `Name`, `Package`, `Buffer`, `Return`, `DWord`/`QWord` address-space resource descriptors, and a minimal `_OSC` method).
- **Q35 Static Tables (`src/machine/boards/x86_q35/x86_acpi.{hpp,cpp}`):**
  - **`RSDP` (v2) & `XSDT`:** Written into ACPI-reclaimable low RAM (`0x000E'0000`) and referenced via `boot_params.acpi_rsdp_addr`.
  - **`FADT` (v6):** Publishes `DSDT`, `PM1a_EVT`/`PM1a_CNT`/`PM_TMR` I/O ports (`0x0600..0x060F`), `SCI_INT` (GSI 9), `RESET_REG` (`0x0CF9` write `0x06` → warm reboot), and CMOS `CENTURY` index.
  - **`MADT` (APIC):** Publishes LAPIC base (`0xFEE0'0000`), per-CPU Local APIC entries (`0..N-1`), IOAPIC (`0xFEC0'0000`, GSI base 0), and any required ISO overrides.
  - **`MCFG`:** Publishes Q35 PCIe ECAM window (`0xB000'0000`, Buses `0..255`).
  - **`DSDT` (AML):** Declares `\_SB.PCI0` (`_HID = "PNP0A08"`, `_CID = "PNP0A03"`, `_CRS` for Bus 0..255 + I/O + MMIO32 + MMIO64 windows, `_PRT` mapping Bus 0 `INTA..INTD` → IOAPIC GSIs `16..19`, `_OSC` granting native PCIe/MSI-X control), `\_SB.COM1` (`PNP0501`, `0x3F8`, GSI 4), `\_SB.RTC0` (`PNP0B00`, `0x70`, GSI 8), and `\_S5` (`Package { 5, 5, 0, 0 }`).
- **ACPI PM Hardware Device (`src/hw/x86/x86_acpi_pm.{hpp,cpp}`):**
  - Implements `PM1a_EVT` (status/enable), `PM1a_CNT` (`SLP_EN | SLP_TYP=5` → `on_poweroff(0)`), `PM_TMR` (24/32-bit `3.579545 MHz` wall-clock monotonic counter for Linux clocksource & TSC/LAPIC calibration), `0x0CF9` Reset Control (`on_reset()`), and minimal PIT ch2 calibration ports (`0x40..0x43`, `0x61`).
- **Verification:** Strict unit tests validate all table signatures, lengths, checksums, and AML byte encodings (with optional developer-side `iasl -d` decompilation verification — never a build/runtime dependency), followed by live Linux 6.12 ACPICA boot verification.

#### Linux 64-bit Direct Boot (`x86_boot_loader.{hpp,cpp}`)
- Parses `bzImage` setup header at offset `0x1F1` (`"HdrS"` magic at `0x202`, protocol `>= 2.08`, `xloadflags` bit 0 `XLF_KERNEL_64`).
- Populates `struct boot_params` (4 KiB zero page at e.g. `0x0001'0000`) with `hdr` copy, `type_of_loader = 0xFF`, `cmd_line_ptr`, `ramdisk_image`/`ramdisk_size` (and `ext_ramdisk_*`), `acpi_rsdp_addr`, and full `e820_table` (usable low/high RAM, ACPI reclaimable, reserved MMIO hole).
- Writes static boot GDT (null + 64-bit code `0x10` + 64-bit data `0x18`) and identity-mapped 4-level page tables (2 MiB pages covering low DRAM up to 4 GiB) in reserved low RAM (`0x0000'2000..0x0000'9FFF`).
- Loads protected-mode kernel payload at `pref_address` (or `0x0100'0000`, 2 MiB aligned), places initrd below top of low RAM, and starts CPU 0 in **64-bit Long Mode** at `load_addr + 0x200` (`startup_64`) with `RSI = boot_params_addr`, `CR0 = PE|PG|ET|NE|WP`, `CR4 = PAE|OSFXSR|OSXMMEXCPT`, `EFER = LME|LMA|NXE`.
- Starts CPUs `1..N-1` in `WAIT_FOR_SIPI` (powered-off state via `ArchCpu::IsPoweredOff()`, reusing `SmpCoordinator::WaitWhilePoweredOff()`). On `INIT` + `SIPI(vector)`, target AP wakes at `CS = vector << 8, RIP = 0` in minimal 16-bit trampoline mode and transitions through `trampoline_64.S` into 64-bit Long Mode.

#### Timers & `HLT` Wakeup
- **Wall-clock TSC:** Fixed invariant frequency (e.g. `1,000 MHz`, `CPUID.0x15` + `CPUID.0x16` + `IA32_TSC_ADJUST`, `Invariant TSC` in `CPUID.0x80000007`).
- **LAPIC Timer:** Supports One-shot, Periodic, and **TSC-Deadline (`IA32_TSC_DEADLINE`, MSR `0x6E0`)**, hooking directly into `ArchCpu::SnapshotWfiWakeMask` and `ComputeNextTimerDeadline` + `SmpCoordinator` (`HLT` maps identically to RV64/AArch64 `WFI`).

---

## 6. Phased Delivery Plan (分批实施路线)

Each phase ends with a clean, mergeable state where all existing tests + new phase tests pass under `default`, `asan-ubsan`, and `tsan`, plus `clang-format` and `check_include_dag.py`:

| Phase | Milestone Name | Scope & Exit Criteria |
|---|---|---|
| **Phase 0** | **Long-Term Multi-Arch Shared Substrate & Scaffolding** | Refactor `CpuState` to an arch-neutral 16-slot `arch_u64[]` hot bank (migrating AArch64 off arch-specific `CpuFieldId`), generalize `AddressSpace` to multi-segment `DramSegment` (with multi-slot hypervisor mapping), add Layer 0 `IoPortDevice` + `IoPortSpace`, rename `SoftTlb::FlushSv39` → `FlushPaged`, remove arch branching from `ClassifyTbChain` via universal `kTbSpecFlagStraddle`, generalize `PlatformBootInfo`/`CpuBootParams` + per-arch CLI defaults (`GuestArch::X86_64`, `BoardKind::Q35`, `EM_X86_64`), and establish `x86_defs.hpp` + DAG gates. Existing 478 tests stay green. |
| **Phase 1** | **x86_64 Integer Core, MMU & Bare-Metal ELF64** | Table-driven 64-bit integer decoder & translator, lazy RFLAGS + in-block fusion, `X86SysRegs`, `X86Trap` (IDT64), 4-level `X86Mmu` + `SoftTlb` (`SMAP`/`AC` banking), `X86Cpu`, bare-metal `EM_X86_64` ELF64 loader. Unit tests + `test_x86_ir_vs_jit.cpp` differential tests green. |
| **Phase 2** | **Floating-Point & SIMD (`x86-64-v2` + 80-bit `x87` + `MMX`)** | Extend `prism::softfp` with pure-C++20 `Float80`, add SSE scalar adapter (`MXCSR` FTZ/DAZ/RM) + HardFloat fast path, 80-bit `x87` (arithmetic, compare, load/store, control/status, transcendentals), `MMX` aliasing `ST(0..7)` (`EMMS`/`FXSAVE`/`FXRSTOR`), and 128-bit `XMM0..15` (`SSE`..`SSE4.2`). FP/SIMD unit & differential tests green. |
| **Phase 3** | **Single-CPU `q35` Platform, ACPI & Linux 6.12 Boot** | `IoPortSpace`, `X86ApicController` (LAPIC + Timer/TSC-Deadline + IOAPIC + MSI), COM1 `Uart16550`, `X86CmosRtc`, `X86AcpiPm` + PIT ch2 stub, `X86PciIo` (`0xCF8/0xCFC`), arch-neutral `AcpiBuilder` + Q35 `x86_acpi` (RSDP/XSDT/FADT/MADT/MCFG/DSDT), `bzImage` 64-bit loader. Upstream Alpine Linux 6.12 `x86_64` boots cleanly on `--smp 1` to interactive shell (`ttyS0`), ACPI S5 poweroff, and `0x0CF9` warm reboot. |
| **Phase 4** | **SMP (`1..8`), Full VirtIO 1.2 & Alpine Desktop** | Minimal 16/32-bit `trampoline_64.S` mode-switch subset + LAPIC `INIT-SIPI-SIPI` + SMP IPIs & cross-CPU TLB shootdown, `VirtioBoardHost` wiring on `q35` PCIe MSI-X (all 8 VirtIO 1.2 devices: `blk`, `rng`, `console`, `net`, `fs`+DAX, `gpu`/VNC, `input`, `snd`), `scripts/linux.py --arch x86_64` fetch/run/desktop support. Upstream Alpine 6.12 SMP + X11/JWM desktop verified. |
| **Phase 5** | **GDB Stub, System Test Suite & JIT Tuning** | `i386:x86-64` GDB Target XML, register read/write, software/hardware breakpoints & watchpoints across SMP, pytest system suite (`test_x86_64_linux_boot.py`, `test_x86_64_gdb.py`, QEMU benchmark comparison), and hot-path JIT optimizations (lazy-CC fusion polish, `pcrel` TB sharing, profiling-driven IR tuning). |

---

## 7. Decisions Made vs. Left to the Builder

### Decided (Fixed in This Spec)
- Target platform is QEMU `q35` direct Linux kernel boot (`-M q35`, default for `--arch x86_64`) + bare-metal ELF64; no SeaBIOS/OVMF/legacy PC firmware.
- Execution engines in scope: `jit` and `ir-interp` only (`hvf`/`kvm` deferred).
- ISA baseline: 64-bit Long Mode `x86-64-v2` + true 80-bit `floatx80` `x87` (with transcendentals/reductions) + baseline `MMX` aliasing `ST(0..7)` + minimal 16/32-bit SMP `trampoline_64.S` subset; no IA-32 userland compat, no AVX/AVX2.
- Architectural approach: Approach 1 (native table-driven decoder, lazy RFLAGS, zero new dependencies, strict 4-layer include DAG compliance, 6-phase rollout).
- ACPI architecture: Zero-dependency pure-C++20 `AcpiBuilder` + minimal AML encoder in `src/machine/boot/acpi_builder.{hpp,cpp}`, Q35 static table assembly (`RSDP`/`XSDT`/`FADT`/`MADT`/`MCFG`/`DSDT`) in `src/machine/boards/x86_q35/x86_acpi.{hpp,cpp}`, and `X86AcpiPm` hardware ports in `src/hw/x86/x86_acpi_pm.{hpp,cpp}`.
- `q35` VirtIO transport: PCIe-only on `q35` (matching real QEMU `q35`; `--virtio-transport mmio` rejected cleanly in `ValidateBoardConfig`).
- Split DRAM > 2 GiB (`AddressSpace`): Optional second high-DRAM segment at `0x1'0000'0000` when Q35 `--ram-mb > 2048`, leaving the single-segment RV64/AArch64 fast path untouched.

### Left to the Builder (Implementation Discretion)
- Exact internal layout of the decode tables (hand-written C++ constexpr tables vs. Python codegen script like `gen_a64_decoder.py` — both are valid as long as tests validate table integrity).
- Exact `CcOp` enumerator set and which ALU/Jcc patterns fuse inline vs. delegate to helpers, provided differential tests confirm exact architectural flag parity.
- Exact low-RAM address offsets for boot page tables, boot GDT, zero page, and ACPI tables within `0x0000'1000..0x000F'FFFF`, provided `e820` marks them accurately and leaves standard Linux trampoline low memory (`0x0000'8000..0x0009'FFFF`) usable.
- Exact ACPI DSDT AML encoding helpers (hand-encoded deterministic AML byte builder) and `scripts/linux_tools/` mirror URLs for Alpine `x86_64` artifacts.
- Exact micro-optimizations in Phase 5 (driven by profiling benchmarks against `qemu-system-x86_64 -accel tcg`).
