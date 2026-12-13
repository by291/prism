# `prism` Multi-Architecture Foundation Design (Project 1 of ARM64 Roadmap)

**Date:** 2026-12-13  
**Status:** Implemented (Verified: 420/420 CTest, 37/37 Python script tests, 0 include DAG violations, `clang-format` clean)

---

## 1. Intent, Roadmap Context, Goals, Non-Goals & Constraints

### Four-Project ARM64 (`aarch64` QEMU `virt`) Roadmap Context
`prism` is evolving from a RISC-V-only emulator into a single-binary multi-architecture full-system JIT emulator (`build/prism`, `--arch riscv64|aarch64`), targeting full QEMU `aarch64 -M virt` parity (EL1/EL0 + built-in PSCI direct Linux `Image` boot, SMP, GICv3 + ITS, PL011, PL031, ARM Generic Timer, PCIe/MSI-X, full VirtIO ecosystem, and multi-hart GDB):

1. **Project 1 (this design): Multi-Architecture Foundation** — Decouple `core`, `jit`, `debug`, and `machine` into arch-neutral shared runtime infrastructure + cleanly isolated `arch/riscv` plugins so RISC-V maintains 100% behavioral/performance parity and ARM64 plugs in cleanly.
2. **Project 2 (follow-up): AArch64 CPU Core, Declarative Decoder/Translator & ARMv8 MMU** — AArch64 architectural state, declarative instruction table & IR translator (ARMv8 integer/atomics/system/FP+ASIMD), Stage-1 MMU + 4-bank `SoftTlb`, IR-vs-JIT diff tests, bare-metal ELF execution.
3. **Project 3 (follow-up): ARM64 `virt` Core Hardware & Linux 6.12 SMP Boot** — GICv3 (Distributor + Redistributor), PL011 UART, PL031 RTC, ARM Generic Timer, built-in PSCI (`CPU_ON`/`SYSTEM_OFF`/`SYSTEM_RESET`), Linux AArch64 `Image` Boot ABI + FDT, interactive SMP shell/poweroff/reboot.
4. **Project 4 (follow-up): VirtIO/MSI-X Parity, AArch64 GDB & System Test Suite** — GICv3 ITS + PCIe MSI-X, full VirtIO device parity (blk/rng/console/net/fs+DAX/GPU+VNC/snd), AArch64 GDB Target XML & watchpoints, `scripts/linux.py` & `tests/system/` `--arch aarch64` coverage.

### Why Project 1 First
Today, although `src/host/`, `src/hw/{pci,virtio,misc}/`, `src/jit/ir/`, `src/jit/backend/`, and `src/debug/{gdb_rsp,gdb_stub,disassembler}` are largely architecture-neutral, RISC-V assumptions are wired directly into five hot/cold layers:
1. **`src/core/`:** Mixes arch-neutral primitives (`CpuState`, `SoftTlb`, `AddressSpace`) with RISC-V-only types (`CsrBank`, `IsaConfig`, `PmpUnit`, `TriggerUnit`, `Trap`, Sv39/48/57 `Mmu`/`PageTableWalker`, RISC-V `RuntimeHelperTable`/`fp_helpers`).
2. **`src/jit/backend/`:** Takes RISC-V `RuntimeHelperTable` (even though backends only ever call 3 helpers: `load_slow`, `store_slow`, `cbo_zero`) and indexes `TbKey`/`LocalVaddrCache`/`TbCache` with RISC-V `PrivMode` instead of a dense `priv_bank` + `GuestArch`.
3. **`src/debug/gdb_target.hpp` & `gdb_stub.cpp`:** `GdbTarget` exposes RISC-V `const IsaConfig&` and `std::span<const GdbCsrEntry>`, and `GdbStub` hardcodes 33 × 8-byte core registers (`kGdbRegCountCore`).
4. **`src/machine/`:** `HartContext`, `ExecutionEngine`, `SmpCoordinator`, `Machine`, `MachineGdbAdapter`, `GdbSessionController`, and `PlatformBoard` directly access `CsrBank`, `Clint`, `PlatformIrqController`, `IsaConfig`, `Translator`, `Mmu`, and `RuntimeEnv` — and bake RISC-V-specific `hart` terminology (`HartContext`, `kMaxHarts`, `num_harts`, `CpuState::mhartid`, `GdbTarget::HartCount()`) into every arch-neutral layer.
5. **`src/main.cpp` & `BoardFactory`:** No `--arch` selection or `(GuestArch, BoardKind)` routing.

### Goals
1. **Zero-Overhead Shared Hot Path:**
   - Keep `CpuState` as a single standard-layout, trivially copyable `< 4 KiB` POD block with `gpr[32]` at offset 0 and `fpr[32]` at `reg * 8`, adding arch-ready fields (`vreg_hi[32]`, `pstate`, `fpcr`, `fpsr`) so ARM64 & x86_64 JIT backends, `CodeCache`, `SharedTbStore`, `SoftTlb`, and `JumpCache` remain 100% shared with zero extra branches or virtual calls on compiled code execution.
   - Generalize `jit/backend/` to consume a 3-pointer `JitSlowPathHelpers` struct and dense `uint8_t priv_bank` (`0..2`) + `GuestArch` in `TbKey`.
2. **Clean Arch-Neutral vs. Arch-Specific Separation Across All 6 Modules:**
   - Keep the exact **6 top-level modules / 6 CMake static libraries** (`core`, `jit`, `host`, `debug`, `hw`, `machine`).
   - Isolate RISC-V-specific code under `src/core/arch/riscv/`, `src/jit/frontend/riscv/`, and `src/machine/arch/riscv/`.
   - Introduce `ArchCpu` (owned by `CpuContext`, renamed from `HartContext`), arch-neutral `PlatformBoard` timer/IRQ/factory hooks, and arch-neutral `GdbTarget` so `Machine`, `CpuContext`, `ExecutionEngine`, `SmpCoordinator`, `GdbSessionController`, `MachineGdbAdapter`, and `GdbStub` contain **zero** RISC-V-specific types, `#include`s, or `hart` naming (replacing generic `hart`/`Hart` with `cpu`/`Cpu` across all arch-neutral layers while keeping `hart` only inside RISC-V-specific hardware/specs such as CLINT/PLIC/IMSIC/OpenSBI/`sifive_u`).
3. **Single-Binary Multi-Arch CLI (`--arch riscv64|aarch64`):**
   - Add `--arch` (default `riscv64`) to `src/main.cpp`, `MachineConfig::PlatformConfig`, and `PlatformBoardConfig`.
   - Route `(GuestArch, BoardKind)` in `BoardFactory`: `(RISCV64, VIRT)` / `(RISCV64, SIFIVE_U)` work identically to today; `(AARCH64, VIRT)` returns a clear `ErrorCode::UNIMPLEMENTED` message pending Projects 2–3; `(AARCH64, SIFIVE_U)` returns `ErrorCode::INVALID_ARGUMENT`.
4. **Automated Enforcement & 100% RISC-V Parity:**
   - Extend `scripts/check_include_dag.py` to enforce that generic `core`, `jit/ir`, `jit/backend`, `debug` (excluding RISC-V XML helper), and generic `machine/*.{hpp,cpp}` files never include `core/arch/riscv/*`, `jit/frontend/riscv/*`, or `hw/intc/*`.
   - Preserve 100% RISC-V behavioral and performance parity: all 417+ CTest unit/diff tests (plus new multi-arch routing/abstraction tests), all 32 Python script tests, `clang-format`, and `-DPRISM_WARNINGS_AS_ERRORS=ON` pass.

### Non-Goals
- **No AArch64 ISA decoding, translation, MMU, GICv3, PL011, or `ArmVirtBoard` implementation yet** (those are Projects 2–4).
- **No changes to `src/jit/ir/ir_ops.def` opcodes yet** (AArch64-specific IR additions like NZCV/bitfield ops belong in Project 2 once tested against real AArch64 translations).
- **No changes to `src/host/` or `src/hw/{pci,virtio,misc,sifive}/` behavior.**
- **No splitting of `build/prism` into multiple per-architecture binaries.**

### Anti-Goals
- Do **not** duplicate `Machine`, `ExecutionEngine`, `SmpCoordinator`, `GdbSessionController`, or `JitBackend` per architecture.
- Do **not** introduce virtual dispatch on the JIT execution hot path (SoftTLB lookups, TB chaining, JumpCache probing, or instruction execution).
- Do **not** break existing RISC-V unit tests or CLI invocations where `--arch` is omitted.

### Constraints
- C++20, `-Wall -Wextra -Wpedantic -Werror`, Google style (`.clang-format`), logical blank lines and detailed comments.
- Standard-layout, trivially copyable `CpuState` with `offsetof(CpuState, gpr) == 0`, `sizeof(CpuState) <= 4096`, and all JIT-accessed fields 8-byte aligned inside ARM64's 4 KiB immediate offset range.
- Preserve strict `-fno-strict-aliasing` scoping and third-party header containment in `scripts/check_include_dag.py`.

---

## 2. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Unified Hot-Path `CpuState` + Cold-Path `ArchCpu` / `PlatformBoard` / `GdbTarget` Plugins** | Share one `<4 KiB` POD `CpuState` and one `jit/backend/` across all guest architectures; isolate arch-specific cold-path logic (CSR/SysReg, MMU, Translator, Trap/IRQ delivery, GDB reg mapping) behind `ArchCpu` (`RiscvCpu` now, `Aarch64Cpu` in Project 2); decouple `PlatformBoard` & `GdbTarget` from RISC-V types and standardize generic naming on `Cpu` (`CpuContext`, `kMaxCpus`, `num_cpus`, `cpu_id`). | Zero hot-path overhead; single shared implementation of `Machine`, `ExecutionEngine`, `SmpCoordinator`, `GdbSessionController`, and `JitBackend`; clean mechanical directory separation (`core/arch/riscv/`, `jit/frontend/riscv/`, `machine/arch/riscv/`). | **Selected** |
| **B. Parallel Per-Arch `RiscvMachine` + `Aarch64Machine`** | Keep existing RISC-V `Machine`/`HartContext`/`ExecutionEngine`/`SmpCoordinator` untouched and write a second parallel stack for ARM64 sharing only `AddressSpace`, `SoftTlb`, `jit/backend`, `host`, and `hw/virtio`. | Smallest initial change, but duplicates 3,000+ lines of concurrency-critical SMP/Dekker SMC/WFI/safepoint/warm-reboot/GDB orchestration, doubling maintenance and bug surface. | Rejected |

---

## 3. Detailed Architectural Design

### 3.1 `GuestArch` & Arch-Neutral `CpuState` / `JitSlowPathHelpers` (`src/core/`)

1. **`src/core/types.hpp`:**
   - Add guest architecture enum and CLI helpers:
     ```cpp
     enum class GuestArch : uint8_t {
       RISCV64 = 0,
       AARCH64 = 1,
     };
     constexpr std::string_view GuestArchName(GuestArch arch) noexcept;
     constexpr std::optional<GuestArch> ParseGuestArch(std::string_view name) noexcept;
     ```
   - Rename generic `kMaxHarts = 8U` → `inline constexpr uint32_t kMaxCpus = 8U;` in `src/core/types.hpp` (keeping `virt_map::kMaxHarts = kMaxCpus` inside RISC-V board maps where appropriate).
   - Keep `PrivMode` (`USER = 0`, `SUPERVISOR = 1`, `MACHINE = 3`) and `enum class AiaMode : uint8_t { NONE = 0, APLIC = 1, APLIC_IMSIC = 2 }` in `core/types.hpp` *(author's call: keeping the tiny 3-value `AiaMode` enum in Layer 0 `core/types.hpp` keeps `ImsicCsrTarget` isolated in `core/arch/riscv/aia_interface.hpp`, preserves 100% source compatibility for `MachineConfig`/`PlatformBoardConfig`/`AiaController`, and keeps Layer 2 `hw/intc/` and Layer 3 generic `machine/*.{hpp,cpp}` strictly free of `core/arch/riscv/*`)* while arch-neutral interfaces use dense `uint8_t priv_bank` (`0..2`).
   - Add `inline constexpr uint64_t kStraddlePageOffset = kPageSize - 2ULL;` (used by 2-byte-aligned ISAs like RVC in `tb_types.hpp`).

2. **`src/core/cpu/cpu_state.hpp`:**
   - Define arch-neutral POD `TrapCause` directly in `core/cpu/cpu_state.hpp` (breaking `cpu_state.hpp`'s dependency on RISC-V `trap.hpp`):
     ```cpp
     struct TrapCause {
       uint64_t code = 0;
       uint64_t tval = 0;
       bool is_interrupt = false;
     };
     ```
     (RISC-V `TrapCause::Exception(ExceptionCode, ...)` / `TrapCause::Interrupt(InterruptCode)` become clean factory helpers `MakeRiscvException(...)` / `MakeRiscvInterrupt(...)` or static helpers in `core/arch/riscv/trap.hpp` — wait: to avoid touching 80+ call sites in `core/arch/riscv/` and tests, keeping `TrapCause::Exception(uint64_t code, uint64_t tval)` / `TrapCause::Interrupt(uint64_t code)` as generic `uint64_t` factories OR overloaded helpers in `trap.hpp` keeps all call sites clean! Specifically: put `struct TrapCause` with raw `uint64_t code, uint64_t tval, bool is_interrupt` in `core/cpu/cpu_state.hpp`, and add thin inline factories `MakeTrapException` / or keep `ExceptionCode`/`InterruptCode` in `core/arch/riscv/trap.hpp` with `RiscvTrap::Exception(...)` or free helpers `ExceptionTrap(ExceptionCode, Addr)` — even better: keep `struct TrapCause` having `static constexpr TrapCause RawException(uint64_t code, uint64_t tval = 0)` and `static constexpr TrapCause RawInterrupt(uint64_t code)` plus in `core/arch/riscv/trap.hpp` keep `inline constexpr TrapCause ExceptionTrap(...)` or template `template <typename Enum> static constexpr TrapCause Exception(Enum code, uint64_t tval = 0) noexcept`! That way **every single existing `TrapCause::Exception(ExceptionCode::...)` call site compiles untouched** AND AArch64 can call `TrapCause::Exception(Aarch64Ec::...)` identically!!).
   - Extend `CpuState` with ARM64-ready hot-path storage while preserving every existing offset invariant (`offsetof(gpr) == 0`, 8-byte alignment, `sizeof(CpuState) <= 4096`):
     - Rename `CpuState::mhartid` → `CpuState::cpu_id` (holds RISC-V `mhartid` on RV64 and core affinity index / `MPIDR_EL1` on AArch64).
     - Existing fields remain in place (`gpr[32]`, `pc`, `priv`, `exec_budget`, `slice_start_budget`, `instret`, `cpu_id`, `reservation_*`, `trap_pending`, `debug_exit_pending`, `pending_trap`, `tlb_ptr`, `jump_cache_ptr`, `machine_ptr`, `exit_*`, `next_pc`, `pc_page_base`, `tlb_hits`, `indirect_cache_hits`, `fpr[32]`, `fcsr`).
     - Append at the end of `CpuState` (zero offset shift for any existing field!):
       - `uint64_t vreg_hi[kNumFprs]{};` (high 64 bits of AArch64 128-bit `V0..V31`; low 64 bits share `fpr[0..31]` so scalar `S`/`D` ops reuse `READ_FPR`/`WRITE_FPR` directly!)
       - `uint64_t pstate = 0;` (AArch64 NZCV flags + DAIF + current EL + SPSEL)
       - `uint32_t fpcr = 0;` (AArch64 floating-point control register)
       - `uint32_t fpsr = 0;` (AArch64 floating-point status register)
       - Total `sizeof(CpuState)` grows from ~720 B to ~992 B (`<= 4096` static_assert passes with >3 KiB headroom).

3. **New `src/core/cpu/jit_helpers.hpp` (Arch-Neutral JIT Slow-Path Contract):**
   - Defines `HelperFn`, `JitSlowPathHelpers { HelperFn load_slow; HelperFn store_slow; HelperFn cbo_zero; }`, and `PackMemArg` / `UnpackMemWidth` / `UnpackMemInsns`.
   - Consumed directly by `src/jit/backend/` (`JitTarget`, `Arm64Backend`, `X86_64Backend`, `SharedTbStore`) with zero dependency on `src/core/arch/riscv/runtime_helpers.hpp`.
   - `src/core/arch/riscv/runtime_helpers.hpp` includes `core/cpu/jit_helpers.hpp` and adds `constexpr JitSlowPathHelpers SlowPathHelpers() const noexcept` on `RuntimeHelperTable`.

4. **Directory Reorganization Inside `src/core/` (`prism_core`):**
   - **Arch-neutral (stays in `src/core/`, `src/core/cpu/`, `src/core/mmu/`):**
     - `types.hpp`, `status.hpp`, `mmio_device.hpp`, `host_entropy.{hpp,cpp}`, `stats.hpp`
     - `cpu/cpu_state.hpp`, `cpu/jit_helpers.hpp`, `cpu/watchpoint.hpp`
     - `mmu/address_space.{hpp,cpp}`, `mmu/dram_atomic.hpp`, `mmu/soft_tlb.{hpp,cpp}`
   - **RISC-V architectural core (`src/core/arch/riscv/`):**
     - `aia_interface.hpp`, `csr.{hpp,cpp}`, `isa_config.{hpp,cpp}`, `pmp_unit.{hpp,cpp}`, `tb_spec_flags.hpp`, `trap.{hpp,cpp}`, `trigger_unit.{hpp,cpp}`
     - `mmu.{hpp,cpp}`, `page_table_walker.{hpp,cpp}`, `guest_memory_inspector.{hpp,cpp}`
     - `runtime_helpers.{hpp,cpp}`, `fp_helpers.cpp`

### 3.2 `src/jit/` Frontend Isolation & Backend Generalization (`prism_jit`)

1. **Move `src/jit/frontend/*` → `src/jit/frontend/riscv/*`:**
   - Update `src/jit/CMakeLists.txt` (`PRISM_ISA_DEF` → `frontend/riscv/rv64_isa.def`; generated headers → `${PRISM_GENERATED_DIR}/jit/frontend/riscv/rv64_{opcodes,decode_table}_gen.hpp`).
   - Update `scripts/gen_decoder.py` comments and `tests/scripts/test_gen_decoder.py` (`ISA_DEF_PATH`).
2. **Generalize `src/jit/backend/` to be 100% arch-neutral:**
   - Replace `const RuntimeHelperTable&` parameter in `JitTarget::CreateBackend`, `Arm64Backend`, `X86_64Backend`, `Arm64EmitCtx`, `X86_64EmitCtx`, and `SharedTbStore` with `const JitSlowPathHelpers&` (from `core/cpu/jit_helpers.hpp`). Keep an inline convenience overload or `helpers.SlowPathHelpers()` in RISC-V JIT unit tests.
   - Generalize `TbKey` in `src/jit/backend/tb_types.hpp`:
     ```cpp
     struct TbKey {
       uint64_t phys_pc = 0;
       GuestArch arch = GuestArch::RISCV64;
       uint8_t priv_bank = 2U;  // Dense bank 0..2 (`U/S/M` on RV64; `EL0/EL1/EL2` on AArch64).
       uint32_t flags = 0;
       uint64_t phys_page1 = kInvalidPhysPage;

       bool operator==(const TbKey&) const noexcept = default;
     };
     ```
     Update `TbKeyHash` to mix `(static_cast<uint64_t>(key.arch) << 60) | (static_cast<uint64_t>(key.priv_bank) << 56) | key.flags`.
   - Generalize `LocalVaddrCache::SetActivePriv(uint8_t priv_bank)` and `TbCache::SetActivePriv(uint8_t priv_bank)` to accept dense `uint8_t priv_bank` (`0..kNumPrivBanks-1`), keeping `constexpr uint8_t PrivBankIndex(PrivMode priv) noexcept` in `tb_types.hpp` for RISC-V callers and unit tests.
   - Remove `#include "core/cpu/tb_spec_flags.hpp"` from `tb_types.hpp` (uses `kStraddlePageOffset` from `core/types.hpp`).

### 3.3 Arch-Neutral `GdbTarget` & `GdbStub` (`src/debug/`)

1. **`src/debug/gdb_target.hpp`:**
   - Remove `#include "core/arch/riscv/isa_config.hpp"`, `virtual const IsaConfig& Isa() const noexcept = 0`, and `virtual std::span<const GdbCsrEntry> CsrList() const noexcept = 0` from `GdbTarget`.
   - Replace with arch-neutral target metadata methods:
     ```cpp
     // Returns the GDB Target Description XML map (`target.xml` and feature files).
     virtual std::unordered_map<std::string, std::string> BuildTargetXmlMap() const = 0;

     // Number of core registers serialized consecutively in `g`/`G` packets
     // (`33` for RV64 `x0..x31 + pc`; `34` for AArch64 `x0..x30 + sp + pc + cpsr`).
     virtual uint32_t CoreRegCount() const noexcept = 0;

     // Byte width of core register `regnum` (`0 <= regnum < CoreRegCount()`)
     // in `g`/`G` packets (`8` for RV64 GPRs/PC; `8` for AArch64 X/SP/PC and `4` for CPSR).
     virtual size_t CoreRegByteSize(uint32_t regnum) const noexcept = 0;
     ```
   - Rename `GdbTarget::HartCount()` → `CpuCount()` (and `hart_id` parameters → `cpu_id`, `GdbResumeRequest::target_hart` → `target_cpu`) across `gdb_target.hpp` and `gdb_stub.{hpp,cpp}`.
   - Move RISC-V-specific register numbering constants (`kGdbRegCountGpr`, `kGdbRegPc`, `kGdbRegCsrBase`, `GdbCsrEntry`) to `src/debug/gdb_target_xml.hpp` (or keep `GdbCsrEntry` there; `gdb_target.hpp` becomes 100% arch-neutral with zero `core/arch/*` includes!).
2. **`src/debug/gdb_stub.cpp`:**
   - `GdbStub::Start` / initialization populates `xml_docs_ = target_.BuildTargetXmlMap()`.
   - `HandleReadAllRegs` loops `0..target_.CoreRegCount()-1` calling `target_.ReadReg(...)`.
   - `HandleWriteAllRegs` computes expected total byte count by summing `target_.CoreRegByteSize(i)` for `i in [0, CoreRegCount())`, snapshots existing values into `std::vector<std::vector<uint8_t>>`, slices `bytes` by each register's `CoreRegByteSize(i)`, and rolls back on failure.
   - Update mock `GdbTarget` subclasses in `tests/unit/test_gdb_stub.cpp` to implement the 3 new arch-neutral methods.

### 3.4 Arch-Neutral `Machine`, `CpuContext`, `ArchCpu`, `ExecutionEngine`, `SmpCoordinator`, and `PlatformBoard` (`src/machine/`)

#### 3.4.1 `ArchCpu` Interface (`src/machine/arch_cpu.hpp`) & `RiscvCpu` (`src/machine/arch/riscv/riscv_cpu.{hpp,cpp}`)
Rename `src/machine/hart_context.{hpp,cpp}` → `src/machine/cpu_context.{hpp,cpp}` (`HartContext` → `CpuContext`, `HartBootParams` → `CpuBootParams`, `hart_id` → `cpu_id`):
- Owns `alignas(64) CpuState cpu{}`, `uint32_t cpu_id`, `SoftTlb tlb`, `ExecStats stats{}`, `std::unique_ptr<ArchCpu> arch`, `std::unique_ptr<ExecutionEngine> engine`, SMP SMC queue (`smc_mu`, `pending_smc_pages`, `has_pending_smc`), and `last_instret`/`tick_remainder`.
- **No** `CsrBank`, `Mmu`, `Translator`, or `RuntimeEnv` directly on `CpuContext` — all of those live inside `RiscvCpu` (`src/machine/arch/riscv/riscv_cpu.{hpp,cpp}`), implementing `ArchCpu`:

```cpp
// Arch-neutral runtime callbacks wired from `Machine`/`SmpCoordinator` into `ArchCpu`.
struct CpuRuntimeHooks {
  AddressSpace* bus = nullptr;
  std::mutex* mmio_amo_mutex = nullptr;
  const std::atomic<bool>* stop_requested = nullptr;
  std::function<void()> on_flush_vaddr_cache;
  std::function<void()> on_flush_non_global_vaddr;
  std::function<void(uint64_t vaddr, bool napot_active, bool asid_scoped)> on_flush_vaddr_page;
  std::function<void(uint8_t priv_bank)> on_priv_change;
  std::function<void(uint64_t paddr)> on_code_page_write;
  std::function<void()> on_drain_smc;
};

// Result of arch-specific instruction-fetch translation and TB specialization.
struct TbFetchResult {
  bool trapped = false;
  Addr phys_pc = 0;
  Addr phys_page1 = kInvalidPhysPage;
  uint32_t spec_flags = 0;
  bool is_global = false;
  bool is_superpage = false;
  bool pmp_uniform = true;
  bool allow_pcrel = false;
};

class ArchCpu {
 public:
  virtual ~ArchCpu() = default;

  virtual GuestArch Arch() const noexcept = 0;
  virtual uint8_t ActivePrivBank(const CpuState& cpu) const noexcept = 0;
  virtual std::string_view PrivModeLabel(const CpuState& cpu) const noexcept = 0;
  virtual uint32_t MaxTbInsns() const noexcept = 0;

  // Execution & JIT slow-path contracts.
  virtual JitSlowPathHelpers SlowPathHelpers() const noexcept = 0;
  virtual const IrRuntimeHooks& IrHooks() const noexcept = 0;
  virtual void BindRuntimeHooks(CpuContext& ctx, const CpuRuntimeHooks& hooks) = 0;

  // Trigger checks, fetch translation, IR block translation, and trap/IRQ delivery.
  virtual bool HasExecTriggerOnPage(const CpuState& cpu, Addr pc) const noexcept = 0;
  virtual bool CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap,
                                          spdlog::logger* logger) = 0;
  virtual TbFetchResult PrepareTbFetch(CpuContext& ctx, Addr pc, bool has_breakpoints,
                                       uint8_t isa_profile, bool trace_trap,
                                       spdlog::logger* logger) = 0;
  virtual IrBlock TranslateBlock(CpuContext& ctx, Addr pc,
                                 const std::unordered_set<Addr>* breakpoints,
                                 uint32_t max_insns_override, uint32_t spec_flags) = 0;
  virtual void DeliverPendingTrap(CpuContext& ctx, bool trace_trap, spdlog::logger* logger) = 0;
  virtual bool DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) = 0;

  // WFI idle & timer deadline queries for `SmpCoordinator`.
  virtual bool IsWfiRequested() const noexcept = 0;
  virtual void ClearWfiRequested() noexcept = 0;
  virtual bool HasWfiWakeEvent() const noexcept = 0;
  // Captures an opaque bitmask of interrupt lines currently enabled to wake
  // this CPU from WFI, plus an optional CPU-local timer deadline (`~0ULL` if
  // none, e.g., RV64 `Sstc` `stimecmp` or ARM64 `CNTV_CVAL_EL0`). Invoked
  // strictly BEFORE entering `WfiSafepointGuard` so the wait predicate only
  // touches lock-free board atomics and never races with concurrent GDB
  // safepoints inspecting `ArchCpu`.
  virtual uint64_t SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept = 0;
  virtual bool ComputeNextTimerDeadline(uint64_t timer_now,
                                        uint64_t board_timer_cmp,
                                        bool board_timer_cmp_valid,
                                        uint64_t& next_deadline_out) const noexcept = 0;

  // Cold boot, warm reboot, and TLB/watchpoint lifecycle.
  virtual void ResetToBoot(CpuContext& ctx, const CpuBootParams& boot,
                           bool is_warm_reboot) = 0;
  virtual void FlushAllTlb(CpuContext& ctx) = 0;
  virtual void SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) = 0;
  virtual void SetSuppressWatchpointsOnce(bool suppress) noexcept = 0;
  virtual WatchpointHit LastWatchpointHit() const noexcept = 0;

  // GDB register, memory, XML, and thread summary hooks.
  virtual std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap() const = 0;
  virtual uint32_t GdbCoreRegCount() const noexcept = 0;
  virtual size_t GdbCoreRegByteSize(uint32_t regnum) const noexcept = 0;
  virtual bool ReadGdbReg(const CpuContext& ctx, uint32_t regnum,
                          std::vector<uint8_t>& out) const = 0;
  virtual bool WriteGdbReg(CpuContext& ctx, uint32_t regnum,
                           std::span<const uint8_t> data) = 0;
  virtual bool DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                               std::vector<uint8_t>& out) const = 0;
  virtual bool DebugWriteMemory(const CpuContext& ctx, Addr vaddr,
                                std::span<const uint8_t> data) = 0;
  virtual std::string FormatThreadExtraInfo(const CpuContext& ctx) const = 0;
};
```

- `RiscvCpu` exposes `CsrBank& Csrs()`, `const CsrBank& Csrs() const`, `Mmu& MmuDev()`, `Translator& TranslatorDev()`, and `RuntimeEnv& Env()` for RISC-V boards (`VirtBoard`/`SifiveUBoard`) and RISC-V-specific unit tests (`Machine::Csrs(cpu_id)` delegates via a free helper `RiscvCsrsFromArchCpu(const ArchCpu&)`).
- `RiscvCpu::FormatThreadExtraInfo` preserves `"Hart <id> (<priv>)"` formatting for existing RISC-V GDB tests, while future `Aarch64Cpu` will emit `"CPU <id> (EL<n>)"`.

#### 3.4.2 Arch-Neutral `PlatformBoard` & `PlatformBoardConfig` (`src/machine/platform_board.hpp`)
- **`PlatformBoardConfig` fields:**
  - Rename `num_harts` → `num_cpus` (matching `MachineConfig::PlatformConfig::num_cpus`, `Machine::kMaxCpus`, and `Machine::CpuCount()`).
  - Replace `IsaConfig isa;` with `std::string isa_str;` *(author's call)* (empty selects the board's canonical default ISA string, e.g., `rv64gc_...` on `VirtBoard`, E51/U54 on `SifiveUBoard`, and future CPU/ISA profiles on `ArmVirtBoard`). `ValidateBoardConfig` continues to validate `isa_str` upfront before allocating host sockets/VNC/audio backends, while `VirtBoard::Create` parses `cfg.isa_str` and auto-enables `Smaia`/`Ssaia` when `cfg.aia_mode == AiaMode::APLIC_IMSIC`. This removes `#include "core/arch/riscv/isa_config.hpp"` from `platform_board.hpp` completely.
- **Remove all RISC-V-specific methods from `PlatformBoard`** (`ClintDev()`, `IrqCtrl()`, `HartIsa()`, `SyncHartIrqLines(uint32_t, CsrBank&)`) and replace with clean arch-neutral platform contracts (using `Cpu` terminology uniformly):
  - `virtual GuestArch Arch() const noexcept = 0;`
  - `virtual uint32_t CpuCount() const noexcept = 0;`
  - `virtual uint8_t CpuIsaProfile(uint32_t cpu_id) const noexcept = 0;`
  - `virtual uint32_t PrimaryAppCpuId() const noexcept = 0;`
  - `virtual std::unique_ptr<ArchCpu> CreateArchCpu(uint32_t cpu_id, std::function<void(uint64_t)> on_code_page_write, bool smp_mode) = 0;`
    - On `VirtBoard` / `SifiveUBoard`, creates `RiscvCpu` wired to that CPU's `IsaConfig`, `Bus()`, `Clint` mtime source, and `IrqCtrl().HartImsicTarget(cpu_id)`.
  - `virtual void SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept = 0;`
  - Arch-neutral board timer & lock-free WFI hooks consumed by `Machine` and `SmpCoordinator`:
    - `virtual uint64_t TimerNow() const noexcept = 0;`
    - `virtual uint32_t TimerFreqHz() const noexcept = 0;`
    - `virtual bool TimerIsWallClock() const noexcept = 0;`
    - `virtual void AdvanceTimerTicks(uint64_t ticks) = 0;`
    - `virtual void AdvanceTimerTo(uint64_t target) = 0;` *(monotonic CAS advance matching `Clint::AdvanceTo`; no-op in wall-clock mode)*
    - `virtual bool CpuTimerCompare(uint32_t cpu_id, uint64_t& cmp_out) const noexcept = 0;` (returns `true` + `clint_.Mtimecmp(cpu_id)` on RISC-V boards; on ARM64 boards where timer compare lives in per-CPU `CNTV_CVAL_EL0`, returns `false` and `Aarch64Cpu::ComputeNextTimerDeadline` reads its own sysreg!)
    - `virtual bool HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask, uint64_t cpu_timer_deadline) const noexcept = 0;` *(author's call: strictly lock-free per-CPU atomic check matching the opaque `wake_mask` + `cpu_timer_deadline` captured before `WfiSafepointGuard`, preventing both busy-spins on masked/sibling IRQs and TSan races against concurrent GDB safepoints)*
- Concrete `VirtBoard` and `SifiveUBoard` retain their concrete `ClintDev()`, `IrqCtrl()`, `PlicDev()`, `HartIsa()` accessors for RISC-V board unit tests.

#### 3.4.3 Arch-Neutral `ExecutionEngine`, `SmpCoordinator`, `Machine`, `MachineGdbAdapter`, `GdbSessionController`
- **`ExecutionEngine` (`src/machine/execution_engine.{hpp,cpp}`):**
  - `CreateJitExecutionEngine` takes `CpuContext&`, `AddressSpace&`, `ExecutionOptions`, `ExecutionCallbacks`, `SharedTbStore*`; obtains `ctx.arch->SlowPathHelpers()` and delegates fetch/translation/trigger/trap delivery to `ctx.arch->*`.
  - `CreateSharedTbStore` takes `const JitSlowPathHelpers&`.
  - `SyncPriv(CpuContext&, uint8_t priv_bank)` replaces `SyncPriv(HartContext&, PrivMode)`.
  - `DeliverTrapToHart` becomes `ctx.arch->DeliverPendingTrap(...)` (removing `DeliverTrapToHart` from generic `execution_engine.hpp`).
  - `IrInterpExecutionEngine` uses `ctx.arch->IrHooks()` directly (zero `HelperLoadSlow` / `HelperStoreSlow` / `HelperCboZero` symbols in `execution_engine.cpp`!).
  - `execution_engine.cpp` uses `Disassembler::Arch` mapped from `ctx.arch->Arch()` (`RV64` vs `ARM64`) for `--dump-asm`!
- **`SmpCoordinator` (`src/machine/smp_coordinator.cpp`):**
  - Replaces `board_.ClintDev()`, `board_.IrqCtrl()`, and `hart.csrs.*` with `board_.TimerNow()`, `board_.TimerFreqHz()`, `board_.TimerIsWallClock()`, `board_.AdvanceTimerTo()`, `board_.SyncCpuIrqLines(c, *ctx.arch)`, `ctx.arch->IsWfiRequested()`, `ctx.arch->ClearWfiRequested()`, `ctx.arch->HasWfiWakeEvent()`, `ctx.arch->SnapshotWfiWakeMask(cpu_timer_deadline)` (before `WfiSafepointGuard`), `board_.HasPendingWfiIrq(c, wake_mask, cpu_timer_deadline)` (lock-free inside `WfiSafepointGuard`), and `ctx.arch->ComputeNextTimerDeadline(...)`.
  - Renames internal/public `Hart` methods to `Cpu` (`MarkCpuCodePage`, `InvalidateCpuCodePage`, `FlushAllCpuJit`, `MarkCpuExited`).
  - Zero RISC-V includes!
- **`MachineGdbAdapter` & `GdbSessionController`:**
  - `MachineGdbAdapter` drops `const IsaConfig&`, `gdb_csr_list_`, and `gdb_csr_addrs_`; delegates `BuildTargetXmlMap()`, `CoreRegCount()`, `CoreRegByteSize()`, `ReadReg()`, `WriteReg()`, `ReadMemory()`, `WriteMemory()`, and `ThreadExtraInfo()` directly to `cpus_[cpu_id]->arch` (using `primary_app_cpu_id_` for `BuildTargetXmlMap()` / `CoreRegCount()` / `CoreRegByteSize()`, matching heterogeneous E51/U54 behavior!).
  - `GdbSessionController::Create` drops the `const IsaConfig&` parameter!
- **`Machine` (`src/machine/machine.{hpp,cpp}`):**
  - Removes `IsaConfig isa_` and `RuntimeHelperTable helpers_` members (ISA string validation moves into `ValidateBoardConfig` / RISC-V board creation!).
  - Renames `Machine::kMaxHarts` → `Machine::kMaxCpus`, `Machine::HartCount()` → `Machine::CpuCount()`, `MachineConfig::PlatformConfig::num_harts` → `num_cpus`, and `harts_` → `cpus_`.
  - Keeps `const CsrBank& Csrs(uint32_t cpu_id = 0U) const noexcept` as a convenience accessor for existing RISC-V unit tests (declared with forward-declared `class CsrBank;` in `machine.hpp`, delegating to `RiscvCsrsFromArchCpu(*cpus_[cpu_id]->arch)` defined in `src/machine/arch/riscv/riscv_cpu.cpp` so `machine.cpp` has **ZERO** RISC-V includes!).
  - `Machine::Create` delegates ISA validation + board creation to `ValidateBoardConfig(cfg)` + `CreateBoard(board_cfg)`, then calls `board_->CreateArchCpu(c, ...)` for each CPU!

#### 3.4.4 CLI (`--arch`) & `BoardFactory` (`src/machine/platform_config.hpp`, `board_factory.{hpp,cpp}`, `src/main.cpp`)
- Add `GuestArch arch = GuestArch::RISCV64;` to `MachineConfig::PlatformConfig` and `PlatformBoardConfig`.
- Add CLI flag `--arch riscv64|aarch64` (default `riscv64`) in `src/main.cpp` (parsed via `ParseGuestArch`), and update `--smp` help text to say CPUs cleanly.
- Rename `DefaultHartCountForBoard` → `DefaultCpuCountForBoard(GuestArch arch, BoardKind kind)`.
- Update `ValidateBoardConfig(const MachineConfig& cfg)`:
  - For `GuestArch::RISCV64`: validates `isa_str` via `IsaConfig::Parse` (rejecting unimplemented extensions like `V`) + existing `VIRT` / `SIFIVE_U` checks.
  - For `GuestArch::AARCH64`:
    - Rejects `BoardKind::SIFIVE_U` with `ErrorCode::INVALID_ARGUMENT` (`"aarch64: board 'sifive_u' is only supported for --arch riscv64"`).
    - Rejects `BoardKind::VIRT` with `ErrorCode::UNIMPLEMENTED` (`"aarch64: ARM64 virt platform is not yet implemented (planned in Projects 2-3)"`).
- Add unit tests in `tests/unit/test_machine_components.cpp` covering `ParseGuestArch`, `GuestArchName`, `(AARCH64, VIRT)` returning `UNIMPLEMENTED`, `(AARCH64, SIFIVE_U)` returning `INVALID_ARGUMENT`, and arch-neutral `GdbStub` core register sizing!

### 3.5 Updated `scripts/check_include_dag.py` Multi-Arch Enforcement Gates

Keep the exact same 6-module / 4-layer top-level DAG (`core`, `debug`, `host`, `jit`, `hw`, `machine`, `.`), and tighten the intra-module hygiene rules to automatically lock in multi-arch cleanliness:
1. **`core/`:**
   - Arch-neutral `core/*.{hpp,cpp}`, `core/cpu/*`, `core/mmu/*` are **forbidden** from including `core/arch/*`.
   - Inside `core/arch/<arch>/`, different architectures (`riscv` vs future `aarch64`) may never include each other.
2. **`jit/`:**
   - `jit/ir/` and `jit/backend/` are **forbidden** from including `core/arch/*` or `jit/frontend/*`.
   - Inside `jit/frontend/<arch>/`, different architectures may never include each other.
3. **`debug/`:**
   - `debug/disassembler.*`, `debug/gdb_rsp.*`, `debug/gdb_stub.*`, `debug/gdb_target.hpp` are **forbidden** from including `core/arch/*`. (Only `debug/gdb_target_xml.*` includes `core/arch/riscv/*` for RV64 XML generation.)
4. **`machine/`:**
   - Generic `machine/*.{hpp,cpp}` (excluding `machine/board_factory.cpp`) and `machine/boot/*` are **forbidden** from including `core/arch/*`, `jit/frontend/*`, `hw/intc/*`, or `machine/boards/*`!
   - Concrete `machine/arch/<arch>/*` and `machine/boards/<board>/*` stay isolated from sibling architectures/boards.

### 3.6 CMake Impact
- **Zero new CMake libraries** — we keep the exact 6 static libraries (`prism_core`, `prism_jit`, `prism_host`, `prism_debug`, `prism_hw`, `prism_machine`) and 6 layered test executables!
- Update file lists in `src/core/CMakeLists.txt`, `src/jit/CMakeLists.txt`, and `src/machine/CMakeLists.txt` (renaming `hart_context.cpp` → `cpu_context.cpp` and adding `arch/riscv/riscv_cpu.cpp`).

---

## 4. What Is Left to the Builder

- **Thematic commit slicing:** Recommended 5 clean, independently-compilable commits (no `phase*` messages):
  1. `refactor(core): add GuestArch, generalize CpuState/kMaxCpus, and isolate RISC-V core under src/core/arch/riscv`
  2. `refactor(jit): decouple JIT backends via JitSlowPathHelpers/TbKey and move RV64 frontend under riscv/`
  3. `refactor(debug): generalize GdbTarget and GdbStub core register/XML contracts for multi-arch`
  4. `refactor(machine,cli): introduce ArchCpu/RiscvCpu and CpuContext, decouple PlatformBoard/Machine/SMP, and add --arch CLI`
  5. `chore(scripts,docs): enforce multi-arch DAG boundaries and update architecture/roadmap docs`
- **Style & verification:** Follow `.clang-format` with logical blank lines and detailed comments; verify every commit with `cmake --build --preset default --parallel` (`-DPRISM_WARNINGS_AS_ERRORS=ON`), `ctest --preset default --output-on-failure -j 8`, `scripts/check_include_dag.py --verbose`, `scripts/gen_decoder.py --input src/jit/frontend/riscv/rv64_isa.def --validate-only`, `tests/scripts`, and `clang-format --dry-run --Werror`.
