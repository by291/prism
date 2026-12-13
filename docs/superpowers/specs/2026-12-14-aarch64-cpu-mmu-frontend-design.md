# `prism` AArch64 CPU Core, Declarative Decoder/Translator & ARMv8 MMU Design (Project 2 of ARM64 Roadmap)

**Date:** 2026-12-14  
**Status:** Implemented (Verified: 441/441 CTest, 42/42 Python tests, 0 include-DAG violations, 0 `-Werror` warnings)

---

## 1. Intent, Roadmap Context, Goals, Non-Goals & Constraints

### Roadmap Context
Project 1 ([2026-12-13-multi-arch-foundation-design.md](2026-12-13-multi-arch-foundation-design.md)) decoupled `prism`'s 6-module / 4-layer runtime into arch-neutral infrastructure (`GuestArch`, `CpuState`, `TrapCause`, `JitSlowPathHelpers`, `TbKey`, `GdbTarget`/`GdbStub`, `ArchCpu`, `CpuContext`, `PlatformBoard`, `ExecutionEngine`, `SmpCoordinator`) and isolated RISC-V into `arch/riscv` plugins.

**Project 2 (this design)** builds the complete **AArch64 (ARMv8-A EL1/EL0) CPU execution engine** on top of that foundation:
- Architectural state, EL1/EL0 system registers, exception/interrupt model, and ARMv8 IEEE-754 FP + 128-bit ASIMD/NEON helpers (`src/core/arch/aarch64/`).
- `VMSAv8-64` Stage-1 MMU wired directly into the existing 4-bank `SoftTlb` (`src/core/arch/aarch64/`).
- Declarative A64 decoder code generator (`scripts/gen_a64_decoder.py` + `src/jit/frontend/aarch64/a64_isa.def`) and modular A64 → Flat IR translators (`src/jit/frontend/aarch64/`).
- Minimal arch-neutral extensions to `IrBlock` / `IrOp` and both native JIT backends (ARM64 and SysV `x86_64`) for hot A64 integer, NZCV, and bit-manipulation paths.
- Concrete `Aarch64Cpu` (`ArchCpu` plugin in `src/machine/arch/aarch64/`) plus `EM_AARCH64` support in `LoadElf64`, verified via unit tests, IR-vs-JIT differential tests, and bare-metal AArch64 ELF64 execution tests.

Project 3 will then plug in the ARM64 QEMU `virt` board (`GICv3` Distributor/Redistributor, `PL011` UART, `PL031` RTC, ARM Generic Timer, built-in `PSCI`, ARM64 DTB & Linux `Image` boot) without modifying Project 2's core CPU/MMU/JIT design.

### Architectural Baseline (Agreed with User)
- **Privilege levels:** **EL1 / EL0 only** (matching Project 3's built-in HVC/SMC PSCI direct Linux `Image` boot; no EL2 virtualization or EL3 TrustZone).
- **ISA baseline:**
  - **ARMv8.0-A full A64:** Integer ALU/logical/shift/bitfield/multiply/divide, PC-relative (`ADR`/`ADRP`), conditional select/compare, all branches (`B`, `BL`, `B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, `BR`, `BLR`, `RET`), all integer & FP/SIMD load/store addressing modes (`LDR`/`STR`, `LDP`/`STP`, `LDTR`/`STTR`, acquire-release, LL/SC exclusives `LDXR`/`STXR`/`LDXP`/`STXP`/`CLREX`), system/barrier/cache/TLBI (`MRS`/`MSR`/`SYS`/`SVC`/`HVC`/`SMC`/`ERET`/`WFI`/`WFE`/`BRK`/`DMB`/`DSB`/`ISB`/`DC ZVA`/`TLBI`/`AT`), scalar FP (`F32`/`F64` + `F16` conversion), and **128-bit ASIMD/NEON** (required by Alpine musl and Linux 6.12 kernel).
  - **ARMv8.1-A practical extensions:** **`FEAT_LSE`** (atomic `CAS`/`CASP`, `LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN`, `SWP`) and **`FEAT_PAN`** (Privileged Access Never, mapping cleanly onto `SoftTlb`'s existing 4th bank).
  - **Optional small extension:** **`FEAT_CRC32`** (`CRC32B/H/W/X`, `CRC32CB/CH/CW/CX`).
- **MMU:** `VMSAv8-64` Stage-1 with dual `TTBR0_EL1`/`TTBR1_EL1`, **4 KiB / 16 KiB / 64 KiB** translation granules, `TBI0`/`TBI1`, `AP[2:1]`/`PXN`/`UXN`/`AF`/`nG`/`WXN`/`PAN`, `AT` instructions, and `TLBI` invalidation.

### Non-Goals & Anti-Goals
- **Non-Goals (deferred to Projects 3–4):**
  - No ARM64 `virt` board, GICv3 MMIO/ITS, PL011/PL031, PSCI SMP bring-up, ARM64 FDT builder, or Linux kernel boot in Project 2 (`--arch aarch64 -M virt` continues returning `ErrorCode::UNIMPLEMENTED` at `BoardFactory` until Project 3).
  - No AArch32/Thumb execution (`PSTATE.nRW == 1` is unsupported and traps cleanly).
  - No EL2/EL3, SVE/SME, PAC (`FEAT_PAuth`), MTE, BTI, or AES/SHA Crypto extensions.
  - No 128-bit vector IR register allocator (ASIMD/NEON runs through C-ABI helpers in Project 2).
- **Anti-Goals (must never happen):**
  - Zero regression in RISC-V (`riscv64`) correctness, performance, or `420/420` existing CTest cases.
  - Zero new CMake libraries (keep the exact 6 static libraries: `prism_core`, `prism_jit`, `prism_host`, `prism_debug`, `prism_hw`, `prism_machine`).
  - Zero relaxation of `scripts/check_include_dag.py` multi-arch isolation gates (`core/arch/aarch64`, `jit/frontend/aarch64`, and `machine/arch/aarch64` must never touch `riscv` files, and `jit/{ir,backend}` must stay 100% arch-neutral).
  - Never mutate `cmake/vcpkg-ports/berkeley-softfloat-riscv/` (which uses RISC-V NaN canonicalization incompatible with ARMv8 `FPCR.DN == 0`).

---

## 2. Approaches Considered

| Approach | Summary | Trade-Offs |
|---|---|---|
| **Approach A (Selected)** | **Inline IR for hot integer/NZCV/branch/load-store; C-ABI helpers for FP, ASIMD/NEON, atomics, and system ops.** Add `IrBlock::gpr0_is_zero`, `CpuState::nzcv`, and a small set of arch-neutral IR ops (`READ_VREG_HI`/`WRITE_VREG_HI`, `READ_NZCV`/`WRITE_NZCV`, `NZCV_ADD*`/`NZCV_SUB*`, `RBIT*`, `REV16`/`REV32`) across both ARM64 and `x86_64` backends; split `LDP`/`STP` into two inline `GUEST_LOAD`/`GUEST_STORE` ops; run scalar FP, 128-bit ASIMD, LSE/LL-SC atomics, and `MRS`/`MSR`/`TLBI`/`AT` via C-ABI helpers with deterministic ARMv8 soft-FP semantics. | **Pros:** Integer, branch, and memory hot paths achieve RV64-class JIT throughput (fast Linux 6.12 boot and interactive shell in Project 3); IR and dual-backend changes stay small (~8 ops) and easy to verify with IR-vs-JIT differential tests.<br>**Cons:** Moderate initial work to add 8 IR ops across optimizer, interpreter, ARM64, and `x86_64` backends. |
| **Approach B (Helper-First)** | Keep IR nearly unchanged (only add `gpr0_is_zero`); delegate NZCV updates, conditional select, bitfields, and `LDP`/`STP` to C-ABI helpers. | **Pros:** Minimal IR/backend edits.<br>**Cons:** Nearly every AArch64 basic block executes `ADDS`/`SUBS`/`CMP`/`B.cond`; forcing C-ABI spills on every flag update degrades Linux boot speed by 5–10× and forces a later rewrite. |
| **Approach C (Full 128-bit Vector IR)** | Introduce 128-bit vector IR temporaries and SIMD register allocation in `IrInst`, `RegAlloc`, `Arm64Backend`, and `X86_64Backend`. | **Pros:** Peak NEON throughput.<br>**Cons:** Invasive 3× scope expansion across IR representation, register allocator, and both host backends; unnecessary for full-system Linux parity. |

**Decision:** User selected **Approach A**.

---

## 3. Detailed Technical Design

### 3.1 `CpuState` & Hot-Path ABI (`src/core/cpu/cpu_state.hpp`, `src/jit/backend/jit_abi_offsets.hpp`)

Project 1 already appended `vreg_hi[32]`, `pstate`, `fpcr`, and `fpsr` to `CpuState`. Project 2 adds one dedicated 8-byte hot field right after `pstate` (keeping all existing RV64 offsets unchanged and `sizeof(CpuState) <= 4096`):

```cpp
uint64_t vreg_hi[kNumFprs]{};  // High 64 bits of AArch64 128-bit V0..V31 (V0..V31 low live in fpr[0..31])
uint64_t pstate = 0;           // Cold PSTATE bits: DAIF[9:6], EL[3:2], SPSEL[0], PAN[22]
uint64_t nzcv = 0;             // Hot AArch64 NZCV flags in bits [31:28] (bits [63:32] and [27:0] always 0)
uint32_t fpcr = 0;             // AArch64 FPCR
uint32_t fpsr = 0;             // AArch64 FPSR
```

#### Critical Register & Stack-Pointer Invariants
1. **`X0..X30` and active `SP` live in `CpuState::gpr[0..31]`:**
   - `gpr[0..30]` = `X0..X30` (`X0` is writable; `XZR` is NEVER stored in `gpr` — the A64 translator lowers `XZR` reads to `CONST_I64(0)` and drops `XZR` writes).
   - **`gpr[31]` ALWAYS holds the currently active stack pointer** (`SP_EL0` when `EL == 0 || SPSEL == 0`; `SP_EL1` when `EL == 1 && SPSEL == 1`). The inactive stack pointer is shadowed in `A64SysRegBank` (`sp_el0_` / `sp_el1_`).
   - Any transition that changes which SP is active (`DeliverA64Exception`, `ERET`, `MSR SPSel, #imm`) atomically swaps `cpu.gpr[31]` with the shadow slot in `A64SysRegBank`. Therefore, every `ADD/SUB/LDR/STR [SP, #imm]` accesses `[x19, #31*8]` directly with zero branches.
2. **Decoupled `nzcv` vs. `pstate`:**
   - Keeping `nzcv` (bits `[31:28]`) in its own 64-bit slot eliminates false read-modify-write dependencies on `pstate` control bits.
   - `ADDS`/`SUBS`/`CMP`/`ANDS`/`CCMP` simply emit `WRITE_NZCV(val)`. `IrOptimizer` caches `nzcv` (just like a 1-slot `RegCacheBank`), forwarding flags directly into `B.cond`/`CSEL`/`ADC` without hitting memory and dead-store-eliminating overwritten flags before basic-block exits!
   - Cold synchronization: `MRS NZCV` reads `cpu.nzcv`; `MSR NZCV` writes `cpu.nzcv = val & 0xF000'0000ULL`; `DeliverA64Exception` packs `(cpu.pstate & ~0xF000'0000ULL) | cpu.nzcv` into `SPSR_EL1`; `ERET` unpacks `SPSR_EL1` back into `cpu.pstate` and `cpu.nzcv`.
3. **128-bit `V0..V31` layout:**
   - Low 64 bits (`D0..D31` / `S0..S31` / `H0..H31` / `B0..B31`) live in `CpuState::fpr[0..31]` (zero-extending upper bits on scalar writes as required by ARMv8 — e.g., writing `S0` or `D0` clears `vreg_hi[0] = 0`).
   - High 64 bits live in `CpuState::vreg_hi[0..31]`.
4. **128-bit exclusive monitor (`LDXP`/`STXP`):**
   - `CpuState` already has `reservation_valid`, `reservation_paddr`, `reservation_value`, `reservation_size`. For 128-bit pair exclusives (`LDXP X`/`STLXP X`, `size == 16`), `reservation_value_hi` (`uint64_t`) is appended to `CpuState` (or stored in `A64RuntimeEnv`; keeping `uint64_t reservation_value_hi = 0;` on `CpuState` after `fpsr` keeps all monitor state trivially copyable and resettable in one place while keeping `sizeof(CpuState) <= 4096`). *(Author's call: append `uint64_t reservation_value_hi = 0;` at the end of `CpuState` so no existing offset shifts.)*

---

### 3.2 Minimal Arch-Neutral IR & Dual-Backend Extensions (`src/jit/ir/`, `src/jit/backend/`)

#### 3.2.1 `IrBlock::gpr0_is_zero`
Add `bool gpr0_is_zero = true;` to `IrBlock` (`src/jit/ir/ir_block.hpp`).
- RV64 `Translator` leaves it `true` (zero change to RV64 behavior or existing tests).
- AArch64 `A64Translator` sets `block.gpr0_is_zero = false`.
- Four exact sites honor `block.gpr0_is_zero`:
  1. `src/jit/ir/ir_optimizer.cpp`: `RegCacheBank gpr_bank{IrOp::WRITE_GPR, /*skip_reg0=*/block.gpr0_is_zero};`
  2. `src/jit/ir/ir_interpreter.cpp`: `READ_GPR` / `WRITE_GPR` check `block.gpr0_is_zero && inst.subop == 0U`.
  3. `src/jit/backend/arm64/arm64_lower.cpp`: `READ_GPR` / `WRITE_GPR` check `block.gpr0_is_zero && inst.subop == 0U`.
  4. `src/jit/backend/x86_64/x86_64_lower.cpp`: `READ_GPR` / `WRITE_GPR` check `block.gpr0_is_zero && inst.subop == 0U`.

#### 3.2.2 New `IrOp` Entries (`src/jit/ir/ir_ops.def`, 72 → 84 ops)
Every new op is 100% arch-neutral, verified at compile time in `ValidateIrOpTable()`, folded/verified in `IrOptimizer`/`IrVerifier`, evaluated in `EvalIrAlu` + `IrInterpreter`, and lowered identically on both ARM64 and SysV `x86_64` backends:

| `IrOp` | Arity / Dst | Flags | Semantics & Host Lowering |
|---|---|---|---|
| `READ_VREG_HI` | `0`, `REQUIRED` | `kNone` | Loads `cpu.vreg_hi[subop]` (`[base + kVregHiOffset + subop*8]`), flag-preserving. |
| `WRITE_VREG_HI` | `1`, `NONE` | `kSideEffect` | Stores `src1` to `cpu.vreg_hi[subop]`, flag-preserving. |
| `READ_NZCV` | `0`, `REQUIRED` | `kNone` | Loads `cpu.nzcv` (`[base + kNzcvOffset]`), flag-preserving. |
| `WRITE_NZCV` | `1`, `NONE` | `kSideEffect` | Stores `src1` to `cpu.nzcv`, flag-preserving. |
| `NZCV_ADD` | `2`, `REQUIRED` | `kBinaryAlu \| kZext32` | Computes 64-bit `src1 + src2` NZCV bits `(N<<31)\|(Z<<30)\|(C<<29)\|(V<<28)`. ARM64: `adds xzr, s1, s2; mrs d, nzcv`. x86_64: `mov r, s1; add r, s2` + flag pack (`N=SF, Z=ZF, C=CF, V=OF`). |
| `NZCV_SUB` | `2`, `REQUIRED` | `kBinaryAlu \| kZext32` | Computes 64-bit `src1 - src2` NZCV bits (`C = !borrow`, i.e., `src1 >= src2` unsigned). ARM64: `subs xzr, s1, s2; mrs d, nzcv`. x86_64: `cmp s1, s2` + flag pack (`C = !CF`!). |
| `NZCV_ADD_W` | `2`, `REQUIRED` | `kBinaryAlu \| kZext32` | 32-bit variant of `NZCV_ADD`. ARM64: `adds wzr, w1, w2; mrs d, nzcv`. x86_64: `mov r32, s1; add r32, s2` + flag pack. |
| `NZCV_SUB_W` | `2`, `REQUIRED` | `kBinaryAlu \| kZext32` | 32-bit variant of `NZCV_SUB` (`C = !borrow`). ARM64: `subs wzr, w1, w2; mrs d, nzcv`. x86_64: `cmp r32_1, r32_2` + flag pack (`C = !CF`!). |
| `RBIT` | `1`, `REQUIRED` | `kUnaryAlu` | Reverses all 64 bits. ARM64: `rbit d, s`. x86_64: `bswap` + 3 parallel nibble/crumb/bit swaps. |
| `RBIT_W` | `1`, `REQUIRED` | `kUnaryAlu \| kZext32` | Reverses low 32 bits, zero-extended to 64. ARM64: `rbit wd, ws`. x86_64: 32-bit `bswap` + 3 swaps. |
| `REV16` | `1`, `REQUIRED` | `kUnaryAlu` | Reverses bytes within each 16-bit halfword across all 64 bits. ARM64: `rev16 d, s`. x86_64: mask+shift swap. |
| `REV32` | `1`, `REQUIRED` | `kUnaryAlu` | Reverses bytes within each 32-bit word across all 64 bits. ARM64: `rev32 d, s`. x86_64: `bswap` + `rol 32`. |

> **Subtle x86_64 `SUB` Carry Flag Invariant:** On ARM64, `SUBS` sets `C = 1` when there is **no borrow** (`a >= b` unsigned), whereas x86_64 `cmp`/`sub` sets `CF = 1` when there **is a borrow** (`a < b` unsigned). `NZCV_SUB` and `NZCV_SUB_W` MUST invert x86_64 `CF` (`C = !CF`) so `EvalIrAlu`, ARM64 lowering, and `x86_64` lowering agree bit-for-bit!
>
> **A64 idioms without extra IR ops:**
> - **A64 `SDIV`/`UDIV` (divide-by-zero → 0):** Lower `q = DIV(rn, rm)` (or `DIV_U`) followed by `CZERO_EQZ(q, rm)` (for 32-bit: `ZEXT32(CZERO_EQZ(DIV_W(rn, rm), ZEXT32(rm)))`). Exact ARMv8 semantics for both `rm == 0` and `INT_MIN / -1`!
> - **A64 `CSEL`/`CSINC`/`CSINV`/`CSNEG`:** Evaluate 1-bit predicate `cond` from `READ_NZCV()` (`0` or `1`), then emit `OR(CZERO_EQZ(t_true, cond), CZERO_NEZ(t_false, cond))`.
> - **A64 `ADC`/`ADCS`/`SBC`/`SBCS`:** Extract `c = SHR_U(AND(READ_NZCV(), 1<<29), 29)`. Implement `ADCS(a, b, c)` and `SBCS(a, b, c)` uniformly via `AddWithCarry(a, op2, c)` (`op2 = b` for `ADCS`, `op2 = ~b` for `SBCS`): two-step `NZCV_ADD(a, op2)` then `NZCV_ADD(sum1, c)` combining `C = C1 | C2`, `V = V1 ^ V2`, `N = N2`, `Z = Z2` (avoids the `b == 0, C == 0` corner case of `NZCV_SUB`).
> - **A64 32-bit (`W`) arithmetic/logic/shifts:** Emit existing 64-bit or `W` ops followed by `ZEXT32` (since AArch64 clears bits `[63:32]` on every `W` destination write).
> - **A64 `LDP`/`STP`:** Compute both addresses first (honoring pre/post-index writeback **only after both loads/stores succeed** so a page fault on the second half leaves the base register and first destination unmodified; for `LDP X1, X2, [X1], #16`, save both loaded values in IR temps before writing `X1`/`X2` so a fault on the 2nd load never corrupts `X1`).

#### 3.2.3 `IrOptimizer`, Verifier, Printer & Dual-Backend Touchpoints
- **`IrBuilder` / `IrVerifier` / `IrPrinter` (`src/jit/ir/`):**
  - Add `SetGpr0IsZero(bool)` and emit methods for `READ_VREG_HI`, `WRITE_VREG_HI`, `READ_NZCV`, `WRITE_NZCV`, `NZCV_ADD*`, `NZCV_SUB*`, `RBIT*`, `REV16`, `REV32`.
  - Validate `inst.subop < kNumFprs` for `READ_VREG_HI`/`WRITE_VREG_HI` and `inst.subop == 0U` for `READ_NZCV`/`WRITE_NZCV` in `ir_verifier.cpp`.
  - Add formatting cases for the 4 new state ops in `ir_printer.cpp`.
  - Update `ValidateIrOpTable()` (`72U` → `84U`) and `tests/unit/test_ir.cpp` (`kOpCount` `72U` → `84U`, `zext32_count` `9U` → `14U`).
- **`IrOptimizer` (`src/jit/ir/ir_optimizer.cpp`):**
  - Add a 1-slot `nzcv` cache and a 32-slot `vreg_hi` `RegCacheBank` (`skip_reg0 = false`) so `WRITE_NZCV` → `READ_NZCV` forwards directly within a TB and overwritten `WRITE_NZCV` writes are dead-store-eliminated.
  - Under `CallHelperEffect::PRESERVES_GPR`, invalidate **both** `fpr_bank` and `vreg_hi_bank` while keeping `gpr_bank` and `nzcv` warm. FP comparison helpers (`FCMP`/`FCMPE`/`FCCMP`/`FCCMPE`) write `cpu.nzcv` and therefore use `CallHelperEffect::CLOBBER_ALL`.
- **Host Flag-Preservation & `x86_64` Scratch Register Discipline:**
  - Whitelist `READ_VREG_HI`, `WRITE_VREG_HI`, `READ_NZCV`, and `WRITE_NZCV` in both `IrOpPreservesArm64Nzcv` (`arm64_lower.cpp`) and `IrOpPreservesX86_64Flags` (`x86_64_lower.cpp`); whitelist `RBIT*`, `REV16`, `REV32` on ARM64 only; keep `NZCV_ADD*`/`NZCV_SUB*` excluded on both.
  - Because `x86_64_lower.cpp` has only two scratch GPRs (`r10`, `r11`), `NZCV_ADD*`/`NZCV_SUB*` use `pushfq; pop r10` (extracting SF/ZF/CF/OF with `C = !CF` on `NZCV_SUB*`) to avoid exhausting scratch byte registers when `dst` is spilled, and `RBIT*`/`REV16` follow `EmitX86Cpop`'s `movq xmm0, rax` stash pattern when `dst` is spilled.
- **ABI Offsets (`src/jit/backend/jit_abi_offsets.hpp`):**
  - Add `kVregHiOffset`, `kPstateOffset`, `kNzcvOffset`, `kFpcrOffset`, `kFpsrOffset`, and `static_assert`s verifying alignment and `<= 4096` single-instruction ARM64 reachability (`sizeof(CpuState)` grows to `984` bytes).

---

### 3.3 AArch64 Architectural Core (`src/core/arch/aarch64/`)

All files below live in `src/core/arch/aarch64/` and are compiled into `prism_core`:

#### 3.3.1 `a64_defs.hpp`
- **PSTATE masks:** `kPstateN` (`1<<31`), `kPstateZ` (`1<<30`), `kPstateC` (`1<<29`), `kPstateV` (`1<<28`), `kPstateNzcvMask` (`0xF000'0000`), `kPstatePan` (`1<<22`), `kPstateD` (`1<<9`), `kPstateA` (`1<<8`), `kPstateI` (`1<<7`), `kPstateF` (`1<<6`), `kPstateDaifMask` (`0x3C0`), `kPstateElMask` (`0xC`), `kPstateEl0` (`0`), `kPstateEl1` (`1<<2`), `kPstateSpSel` (`1<<0`).
- **Condition codes (`A64Cond` 0..15):** `EQ`, `NE`, `CS`/`HS`, `CC`/`LO`, `MI`, `PL`, `VS`, `VC`, `HI`, `LS`, `GE`, `LT`, `GT`, `LE`, `AL`, `NV` (both `AL` and `NV` evaluate to `true` in A64!).
- **Exception Classes (`A64Ec`):** `UNKNOWN (0x00)`, `WFI_WFE (0x01)`, `FP_ASIMD_ACCESS (0x07)`, `SVC_A64 (0x15)`, `HVC_A64 (0x16)`, `SMC_A64 (0x17)`, `SYS_REG (0x18)`, `INSN_ABORT_LOWER (0x20)`, `INSN_ABORT_SAME (0x21)`, `PC_ALIGN (0x22)`, `DATA_ABORT_LOWER (0x24)`, `DATA_ABORT_SAME (0x25)`, `SP_ALIGN (0x26)`, `BRK_A64 (0x3C)`.
- **`A64TbSpecFlags` (`uint32_t` packed into `TbKey::flags`):**
  - Bits `[1:0]`: `el` (`0` or `1`)
  - Bit `2`: `fp_en` (effective FP/ASIMD enabled at current EL from `CPACR_EL1.FPEN`)
  - Bit `3`: `sp_align_check` (`EL==1 ? SCTLR_EL1.SA : SCTLR_EL1.SA0`)
  - Bit `4`: `align_check` (`SCTLR_EL1.A`)
  - Bit `5`: `dze` (`SCTLR_EL1.DZE`, allows EL0 `DC ZVA`)
  - Bit `6`: `uci` (`SCTLR_EL1.UCI`, allows EL0 cache maintenance)
  - Bit `7`: `uct` (`SCTLR_EL1.UCT`, allows EL0 `CTR_EL0`)
  - Bit `8`: `tbi0_fetch` (`TCR_EL1.TBI0 && !TCR_EL1.TBID0`, canonicalizes indirect branch target PCs in low VA range)
  - Bit `9`: `tbi1_fetch` (`TCR_EL1.TBI1 && !TCR_EL1.TBID1`, canonicalizes indirect branch target PCs in high VA range)
  - Bit `10`: `pcrel` (VA-page-independent TB flag; Project 2 sets `allow_pcrel = false` initially for simplicity, matching `RiscvCpu`'s explicit flag discipline)
  - Bits `[23:16]`: `isa_profile` (`0..255`)
  - **Explicitly excluded from `A64TbSpecFlags`:** **`PSTATE.PAN`** (just like RV64 excludes `sstatus.SUM`). `A64Translator` does not specialize IR on `PAN`; the 4-bank `SoftTlb` handles `PAN` transitions in O(1) via `cpu.tlb_ptr`, and `LDTR`/`STTR` always call unprivileged helpers.
  - **Cache Coherency & `exec_budget` Contract:** Because `LocalVaddrCache::LookupVaddr(pc)` and `JumpCache` key on `(priv_bank, vaddr)` without inspecting `TbKey::flags`, **every** sysreg write that alters any `A64TbSpecFlags` bit (`CPACR_EL1.FPEN`, `SCTLR_EL1.{A,SA,SA0,DZE,UCI,UCT}`, `TCR_EL1.{TBI0,TBI1,TBID0,TBID1}`) MUST invoke `env.on_flush_vaddr_cache()` and set `cpu.exec_budget = 0`. Additionally, **every** helper that updates `cpu.tlb_ptr` (`MSR PAN`, `MSR SCTLR_EL1`, `ERET`) MUST set `cpu.exec_budget = 0` and terminate the TB (satisfying the Debug-build `tlb_ptr` invariant in `arm64_stubs.cpp` / `x86_64_stubs.cpp`).

#### 3.3.2 `a64_gic_interface.hpp`
Pure abstract interface (mirroring `core/arch/riscv/aia_interface.hpp`) for GICv3 CPU-interface system registers (`ICC_*_EL1`) wired by Project 3's GICv3 without `core` depending on `hw`:
```cpp
class A64GicSysRegTarget {
 public:
  virtual ~A64GicSysRegTarget() = default;
  virtual bool ReadIccSysReg(uint16_t sysreg_key, uint64_t& val_out) noexcept = 0;
  virtual bool WriteIccSysReg(uint16_t sysreg_key, uint64_t val) noexcept = 0;
};
```

#### 3.3.3 `a64_sysregs.{hpp,cpp}`
- Encodes every system register by its canonical 15-bit key `EncodeSysRegKey(op0, op1, crn, crm, op2) = ((op0 & 3) << 14) | ((op1 & 7) << 11) | ((crn & 15) << 7) | ((crm & 15) << 3) | (op2 & 7)`.
- `SysRegWriteResult { bool ok; uint32_t change_flags; }` with `a64_sysreg_change::*` flags (`kTlbFlushAll`, `kTlbFlushNonGlobal`, `kTlbBankSwitch`, `kSyncPriv`, `kTimerChange`, `kFpStateChange`).
- Enforces EL0 vs. EL1 access permissions (`op1 == 0` requires EL1; `op1 == 3` allowed at EL0 subject to `SCTLR_EL1.UCT` for `CTR_EL0` and `CNTKCTL_EL1` for `CNTFRQ_EL0`/`CNTVCT_EL0`/`CNTV_*_EL0`; illegal/unprivileged accesses return `ok = false` so caller traps with `EC = UNKNOWN/SYS_REG`).
- Populates Linux 6.12-ready ID registers:
  - `MIDR_EL1 = 0x411FD070` (ARM Cortex-A57 r1p0, standard QEMU `virt` baseline)
  - `MPIDR_EL1 = 0x8000'0000ULL | cpu_id` (UP=0, Aff0=cpu_id)
  - `CTR_EL0 = 0x8444'8004ULL` (64 B I/D cachelines, 64 B ERG/CWG)
  - `DCZID_EL0`: returns `0x4ULL` (64-byte `DC ZVA` block, `DZP = 0`) at EL1 or when `SCTLR_EL1.DZE == 1`, and returns `0x14ULL` (`DZP = 1`, bit 4 set) when read at EL0 with `SCTLR_EL1.DZE == 0` so musl/glibc `memset` detects `DC ZVA` prohibition.
  - `ID_AA64PFR0_EL1`: EL0=AArch64-only (`1`), EL1=AArch64-only (`1`), FP=`0` (implemented), AdvSIMD=`0` (implemented), GIC=`1` (GICv3 CPU interface sysregs supported when GIC target attached, configurable)
  - `ID_AA64ISAR0_EL1`: `Atomic = 2` (`FEAT_LSE`), `CRC32 = 1` (`FEAT_CRC32`)
  - `ID_AA64MMFR0_EL1`: `PARange = 2` (40-bit 1 TiB PA), `ASIDBits = 2` (16-bit ASID), `TGran4 = 0`, `TGran16 = 1`, `TGran64 = 0`
  - `ID_AA64MMFR1_EL1`: `PAN = 1` (`FEAT_PAN`)
- Holds shadow `sp_el0_` / `sp_el1_` with `SwapSpForTransition(CpuState& cpu, uint8_t old_el, bool old_spsel, uint8_t new_el, bool new_spsel)` so `cpu.gpr[31]` always tracks the active SP.
- Generic Timer state (`cntfrq_el0_`, `cntkctl_el1_`, `cntv_ctl_el0_`, `cntv_cval_el0_`, `cntp_ctl_el0_`, `cntp_cval_el0_`) plus `SetCounterSource(std::function<uint64_t()>)` and `CNTV_TVAL_EL0`/`CNTP_TVAL_EL0` relative views (`CVAL = now + sign_ext32(TVAL)`).
- Exposes `TimerPendingVirtual()` / `TimerPendingPhysical()` and `NextEnabledTimerDeadline()` for Project 3's GICv3 PPIs and `SmpCoordinator`'s WFI wakeups.

#### 3.3.4 `a64_trap.{hpp,cpp}`
- `A64TrapPayload`: Packs `(ec, iss, far, il_32bit)` cleanly into arch-neutral `TrapCause`:
  - `TrapCause::code = (static_cast<uint64_t>(ec) << 26) | (il ? (1ULL << 25) : 0ULL) | (iss & 0x01FF'FFFFULL)` (exact `ESR_EL1` encoding!).
  - `TrapCause::tval = far` (faulting VA for Data/Instruction Aborts and PC Alignment faults, `0` otherwise).
  - Asynchronous interrupts use `TrapCause::is_interrupt = true` with `code = 0` (IRQ) or `1` (FIQ).
- `DeliverA64Exception(CpuState& cpu, A64SysRegBank& sysregs, const TrapCause& trap)`:
  - Computes vector table offset from `VBAR_EL1`:
    - Same EL (`EL1`) with `SPSEL == 0`: Sync `+0x000`, IRQ `+0x080`, FIQ `+0x100`.
    - Same EL (`EL1`) with `SPSEL == 1`: Sync `+0x200`, IRQ `+0x280`, FIQ `+0x300`.
    - Lower EL (`EL0` AArch64): Sync `+0x400`, IRQ `+0x480`, FIQ `+0x500`.
  - Saves `ELR_EL1 = cpu.pc`, `SPSR_EL1 = (cpu.pstate & ~kPstateNzcvMask) | (cpu.nzcv & kPstateNzcvMask)`.
  - For synchronous exceptions (`!trap.is_interrupt`): writes `ESR_EL1 = trap.code`, and (for Data/Insn Abort or PC Align) writes `FAR_EL1 = trap.tval`. For asynchronous IRQ/FIQ (`trap.is_interrupt == true`), leaves `ESR_EL1` and `FAR_EL1` unchanged (per ARMv8-A D1.10.2).
  - Swaps SP via `SwapSpForTransition(cpu, old_el, old_spsel, /*new_el=*/1, /*new_spsel=*/true)`.
  - Updates `cpu.pstate = kPstateEl1 | kPstateSpSel | kPstateDaifMask | (sysregs.SctlrEl1Span() ? (old_pstate & kPstatePan) : kPstatePan)` (per ARMv8.1 D13.2.118: `SCTLR_EL1.SPAN` resets to `1` leaving `PAN` unchanged; `SPAN == 0` forces `PAN = 1`).
  - Sets `cpu.pc = (sysregs.VbarEl1() & ~0x7FFULL) + offset`, clears `cpu.reservation_valid = false`, and returns `true` if privilege/bank changed.
- `ExecuteA64Eret(CpuState& cpu, A64SysRegBank& sysregs)`:
  - Reads `spsr = sysregs.SpsrEl1()`, validates target EL (`0` or `1`; invalid/AArch32 mode treated as illegal execution state or clamped to EL1 safely), swaps SP via `SwapSpForTransition`, restores `cpu.pstate` & `cpu.nzcv`, sets `cpu.pc = sysregs.ElrEl1()`, clears `cpu.reservation_valid = false`.

#### 3.3.5 `a64_page_table_walker.{hpp,cpp}` & `a64_mmu.{hpp,cpp}`
- **`VMSAv8-64` Stage-1 Walk (`A64PageTableWalker`):**
  1. **VA Split & TBI:**
     - Inspects bit 55 of `vaddr` to select TTBR0 (`bit55 == 0`) vs. TTBR1 (`bit55 == 1`).
     - If `TBI0`/`TBI1` is enabled (for data accesses / `AT`, or instruction fetch when `TBID == 0`), strips tag bits `[63:56]` by sign-extending bit 55 before checking canonical upper bits against `T0SZ`/`T1SZ`. Out-of-range `TxSZ < 16 || TxSZ > 39` or non-canonical upper bits raise Translation Fault Level 0 (`DFSC/IFSC = 0x04`).
     - Checks `EPD0`/`EPD1`: if disabled, raises Translation Fault Level 0 (`DFSC/IFSC = 0x04`).
  2. **Granule Geometry (`TG0` / `TG1`):**
     - **4 KiB** (`page_shift = 12`, 9 bits/level, L0..L3, block descriptors at L1 = 1 GiB, L2 = 2 MiB).
     - **16 KiB** (`page_shift = 14`, 11 bits/level, L0..L3, block descriptors at L2 = 32 MiB).
     - **64 KiB** (`page_shift = 16`, 13 bits/level, L1..L3, block descriptors at L2 = 512 MiB).
     - Computes starting lookup level `start_level` from `(64 - TxSZ)` and `page_shift` per ARMv8 ARM Table D5-11/D5-15/D5-19.
  3. **Descriptor Walk & Permissions:**
     - Reads 64-bit little-endian descriptors via `AddressSpace::ReadPhys`. Rejects output addresses exceeding 40-bit PARange with Address Size Fault (`0x00..0x03`), and unmapped physical addresses with External Abort (`IFSC/DFSC = 0x10`).
     - Accumulates hierarchical table attributes: `ap_table`, `pxn_table`, `uxn_table`.
     - Leaf checks:
       - `AF == 0` → Access Flag Fault (`0x08 + level`).
       - Permission check using `(effective_el, access_type, ap, pxn, uxn, sctlr.WXN, pan)` per ARMv8-A Table D5-33:
         - `AP[2:1]`: `00` = EL1 RW / EL0 none; `01` = EL1 RW / EL0 RW; `10` = EL1 RO / EL0 none; `11` = EL1 RO / EL0 RO.
         - `PAN == 1` at EL1 blocks EL1 data reads/writes to EL0-accessible pages (`AP[1] == 1`) unless `access_type` is unprivileged (`LDTR`/`STTR`).
         - **Execute check (exact ARMv8-A rules):**
           - **EL1:** denied iff `PXN || (AP[2:1] == 0b01) || (WXN && (AP[2] == 0))` (shared RO `AP[2:1] == 0b11` remains executable at EL1 when `PXN == 0`; only EL0-writable `0b01` implies PXN).
           - **EL0:** denied iff `UXN || (WXN && (AP[2] == 0))` (`AP[1] == 0` does NOT block EL0 execute, enabling Execute-Only Memory `PROT_EXEC` without `PROT_READ`).
         - Violation → Permission Fault (`0x0C + level`).
     - Abort syndrome (`ESR_EL1`) encodes `EC = 0x24/0x20` from EL0 vs. `0x25/0x21` from EL1, sets `WnR = 1` for stores, `FEAT_LSE` atomic RMWs, and `DC ZVA` (`CM = 0`).
     - Extracts `is_global = (nG == 0)`, `is_block = (level < 3)`, `is_superpage = (level < 3 || page_shift > 12)`, and memory attributes from `MAIR_EL1[AttrIndx]` (distinguishing Normal vs. Device memory).
- **`A64Mmu` + 4-Bank `SoftTlb` Integration:**
  - **1:1 Bank Mapping:**
    - `SCTLR_EL1.M == 0` → `TlbBank::MACHINE` (identity PA = VA, RWX).
    - `EL == 0` → `TlbBank::USER`.
    - `EL == 1 && PAN == 1` → `TlbBank::SUPERVISOR`.
    - `EL == 1 && PAN == 0` → `TlbBank::SUPERVISOR_SUM`.
  - **Strict `SoftTlb` Eligibility Rules (Device Memory & TBI):**
    - **Never cache Device memory in `SoftTlb`:** `A64Mmu` only installs Normal-memory DRAM pages (`MAIR_EL1` Normal && `DramHostPtr != nullptr`) into `SoftTlb`. Device pages always fall through to slow-path helpers so alignment checks (`DFSC = 0x21`) and MMIO side effects are never bypassed by the inline JIT SoftTLB fast path.
    - **TBI + `FAR_EL1` + `TLBI` Coherency:** `A64Translator` passes the **raw** (unstripped) `vaddr` to `GUEST_LOAD`/`GUEST_STORE`/`CBO_ZERO` so any Data Abort preserves original tag bits in `FAR_EL1[63:56]`. `A64Mmu` ALWAYS installs the **canonical untagged** VA into `SoftTlb`. Normal untagged pointers (99.9% of accesses even with `TBI0 = 1`) hit inline SoftTLB at full speed; non-zero tagged pointers miss the 64-bit tag compare and execute cleanly via slow-path helpers with exact `FAR_EL1` and zero stale `TLBI` risk.
    - **Tagged PCs:** On indirect branches (`BR`/`BLR`/`RET`), `ERET`, and `PrepareTbFetch`, when `tbi0_fetch`/`tbi1_fetch` applies (`TBI == 1 && TBID == 0`), sign-extend bit 55 into `[63:56]` so `JumpCache`, `LocalVaddrCache`, and `pc_page_base` never store tagged PCs.
  - **ASID / TTBR caching & `TLBI` Block-Descriptor Safety:**
    - Tracks per-bank `{ttbr0, ttbr1, tcr, sctlr_mmu_bits}` so switching `TTBR0_EL1` (process context switch) flushes only non-global entries (`tlb_.FlushNonGlobalSv39()`) while keeping kernel `TTBR1_EL1` global entries warm.
    - Tracks `bool has_block_tlb_entry_` (set whenever any `level < 3` block descriptor is installed in `SoftTlb`, cleared on full paged flush). On `TLBI VAE1`/`VAAE1`/`VALE1`/`VAALE1`: if `has_block_tlb_entry_` is true, calls `tlb_.FlushSv39()` (eliminating stale sub-page slots inside 2 MiB/32 MiB/512 MiB/1 GiB blocks); otherwise flushes all `1 / 4 / 16` contiguous 4 KiB slots of the active granule and invokes `on_flush_vaddr_page(va, /*napot_active=*/(page_shift > 12), /*asid_scoped=*/...)` so `LocalVaddrCache` scans all constituent 4 KiB pages for 16K/64K granules. `TLBI ASIDE1` calls `tlb_.FlushNonGlobalSv39()`.
  - **Unaligned, Strict-Alignment & Cross-Page Accesses:**
    - Because the inline JIT SoftTLB fast path only redirects **cross-page** unaligned accesses (`(vaddr & 0xFFF) > 4096 - size`), strict intra-page alignment requirements are enforced cleanly in translation/helpers:
      - When `A64TbSpecFlags::align_check == 1` (`SCTLR_EL1.A == 1`), `A64Translator` routes `size > 1` loads/stores (or emits an inline `(vaddr & (elem_size - 1)) != 0` check) so intra-page unaligned accesses raise Alignment Fault (`DFSC = 0x21`) identically in JIT and `IrInterp` (using single-element size for `LDP`/`STP`).
      - ARMv8.0-A acquire/release loads/stores (`LDAR`/`STLR`/`LDARH`/`STLRH`, `size > 1`) ALWAYS require natural alignment even when `SCTLR_EL1.A == 0`, so `A64Translator` enforces alignment (inline check or slow-path helper) unconditionally.
      - `DC ZVA` (`CBO_ZERO`) always checks Device memory in `HelperA64DcZva` and raises Alignment Fault (`DFSC = 0x21`) on Device pages.
    - Normal-memory unaligned accesses (`SCTLR_EL1.A == 0`) crossing a 4 KiB boundary translate **both pages before mutating either** (precise abort semantics: if page 2 faults, page 1 is untouched).
  - **Exclusive Monitor & `FEAT_LSE` Atomics:**
    - Exclusive loads (`LDXR`/`LDAXR`/`LDXP`/`LDAXP`) record `reservation_paddr`, `reservation_value`, `reservation_value_hi` (for 16B), `reservation_size`, `reservation_valid = true`.
    - Exclusive stores (`STXR`/`STLXR`/`STXP`/`STLXP`) verify match and perform host atomic CAS (`std::atomic_ref` on DRAM; `mmio_amo_mutex` fallback for non-DRAM; 16-byte `STXP` and `CASP` perform both 64-bit accesses via `std::atomic_ref<uint64_t>` under `mmio_amo_mutex` for TSan cleanliness against concurrent 64-bit loads/stores on other CPUs), returning `0` (success) or `1` (failure) and firing `on_code_page_write` if target page is tracked as JIT code!
    - `FEAT_LSE` (`CAS`, `CASP`, `SWP`, `LDADD`, `LDCLR`, `LDEOR`, `LDSET`, `LDSMAX`, `LDSMIN`, `LDUMAX`, `LDUMIN` across `B`/`H`/`W`/`X`) execute atomically via `std::atomic_ref` on DRAM (with `on_code_page_write` SMC notification).

#### 3.3.6 `a64_fp_helpers.{hpp,cpp}` — Deterministic ARMv8 FP & 128-Bit ASIMD/NEON
- **Why not `berkeley-softfloat-riscv`?** That vcpkg overlay builds `source/RISCV/` NaN canonicalization (stripping NaN payloads), lacks `FPCR.FZ` flush-to-zero, and lacks `f16` conversion.
- **ARMv8 Soft-FP Core (`a64_fp_helpers.cpp`):**
  - Self-contained, pure C++20 bit-exact IEEE-754 arithmetic for `f32` and `f64` (plus IEEE-754 binary16 `f16` ↔ `f32`/`f64` conversion for `FCVT`):
    - Exact `FPCR.RMode` (`RN` ties-to-even, `RP` +inf, `RM` -inf, `RZ` toward zero) + `FRINTA`/`FCVTA*` ties-away-from-zero.
    - Exact `FPCR.FZ` (flush subnormal inputs and underflowed outputs to signed zero, setting `FPSR.IDC`/`UFC`) and `FPCR.DN` (Default NaN `0x7FC00000`/`0x7FF8000000000000` vs. ARMv8 NaN payload propagation: first sNaN quietened, else first qNaN).
    - Exact `FMIN`/`FMAX` (IEEE NaN propagation) vs. `FMINNM`/`FMAXNM` (numeric preference when one operand is quiet NaN) and `-0.0 < +0.0` tie-breaking.
    - Exact fused multiply-add (`FMADD`/`FMSUB`/`FNMADD`/`FNMSUB`/`FMLA`/`FMLS`) with single rounding (128-bit exact significand product + sticky accumulation).
    - Exact `FCMP`/`FCMPE` writing `cpu.nzcv` (`EQ=0110`, `LT=1000`, `GT=0010`, `UNORDERED=0011` — bits `[31:28]`).
  - **128-bit ASIMD/NEON Operations:** Organized cleanly by category inside `a64_fp_helpers.cpp` (or split into `a64_fp_helpers.cpp` + `a64_simd_helpers.cpp` so no single file becomes monolithic — **recommended: split into `a64_fp_helpers.{hpp,cpp}` (scalar FP + IEEE core + CRC32) and `a64_simd_helpers.{hpp,cpp}` (128-bit ASIMD/NEON vector & structure load/store helpers)**):
    - Element/lane/permute: `DUP` (gen/elem), `INS` (gen/elem), `UMOV`, `SMOV`, `EXT`, `ZIP1/2`, `UZP1/2`, `TRN1/2`, `REV16/32/64`, `TBL`/`TBX`, `MOVI`/`MVNI`/`ORR`/`BIC` (modified immediate).
    - Integer vector ALU: `ADD`/`SUB`/`NEG`/`ABS`/`SQADD`/`UQADD`/`SQSUB`/`UQSUB`/`ADDP`/`ADDV`/`SMAX`/`UMAX`/`SMIN`/`UMIN`/`SMAXP`/`UMAXP`/`SMINP`/`UMINP`/`SMAXV`/`UMAXV`/`SMINV`/`UMINV`/`ADDL`/`SUBL`/`ADDW`/`SUBW`/`ADDHN`/`SUBHN`/`SADDLP`/`UADDLP`/`SADALP`/`UADALP`, compares (`CMEQ`/`CMGE`/`CMGT`/`CMHI`/`CMHS`/`CMLE`/`CMLT`/`CMTST`), bitwise (`AND`/`BIC`/`ORR`/`ORN`/`EOR`/`NOT`/`BSL`/`BIT`/`BIF`/`CNT`/`CLS`/`CLZ`/`RBIT`), shifts (`SSHL`/`USHL`/`SHL`/`SSHR`/`USHR`/`SRSHR`/`URSHR`/`SSRA`/`USRA`/`SHRN`/`RSHRN`/`SSHLL`/`USHLL`/`SLI`/`SRI`/`SQSHL`/`UQSHL`/`SQSHRN`/`UQSHRN`), multiply (`MUL`/`MLA`/`MLS`/`PMUL`/`SMULL`/`UMULL`/`SMLAL`/`UMLAL`/`SMLSL`/`UMLSL`/`SQDMULH`/`SQRDMULH`/`SQDMULL`/`SQDMLAL`/`SQDMLSL`).
    - Floating-point vector ALU: `FADD`/`FSUB`/`FMUL`/`FMULX`/`FDIV`/`FSQRT`/`FMLA`/`FMLS`/`FNEG`/`FABS`/`FMIN`/`FMAX`/`FMINNM`/`FMAXNM`/`FADDP`/`FMAXP`/`FMINP`/`FMAXNMP`/`FMINNMP`/`FCMEQ`/`FCMGE`/`FCMGT`/`FCMLE`/`FCMLT`/`FACGE`/`FACGT`/`SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU`/`FCVTNS`/`FCVTNU`/`FCVTMS`/`FCVTMU`/`FCVTPS`/`FCVTPU`/`FCVTAS`/`FCVTAU`/`FCVTL`/`FCVTN`/`FRINT*`/`FRECPE`/`FRSQRTE`/`FRECPS`/`FRSQRTS`.
    - Structure loads/stores: `LD1`/`ST1` (1–4 regs, single & multiple structures), `LD1R`, `LD2`/`ST2`, `LD3`/`ST3`, `LD4`/`ST4` (all via `A64Mmu` with exact pre-mutation page-fault safety).

---

### 3.4 Declarative A64 Decoder & Modular Frontend (`scripts/gen_a64_decoder.py`, `src/jit/frontend/aarch64/`)

#### 3.4.1 Declarative ISA Table (`src/jit/frontend/aarch64/a64_isa.def` + `scripts/gen_a64_decoder.py`)
Following the proven pattern of `rv64_isa.def` + `scripts/gen_decoder.py`:
- **Table format (`a64_isa.def`):**
  ```
  GROUP  MNEMONIC  32_BIT_PATTERN  [CONSTRAINTS...]
  ```
  where `32_BIT_PATTERN` uses `0`, `1`, and named/wildcard field bits (or `-` wildcards) across bits `[31:0]`, and optional constraints handle A64 encoding exclusions cleanly (e.g., `op!=0b11`, `sz!=3`, `immh!=0`, `Rn!=31`, or explicit `prio=<N>` when a narrower encoding overlaps a broader one, such as `RET` vs. `BR`, or `MOVI` vs. `SHL` imm).
- **Build-time validation in `gen_a64_decoder.py`:**
  - Validates exact 32-bit pattern length, unique mnemonics, valid group tags (`DP_IMM`, `DP_REG`, `BRANCH`, `LDST`, `SYS`, `FP`, `SIMD`, `LSE`, `CRC32`).
  - Runs pairwise overlap check across every entry sharing the same `(op0_bucket, prio)` and fails the build with a concrete witness 32-bit instruction word on any unintentional ambiguity!
  - Generates into `build/generated/`:
    1. `jit/frontend/aarch64/a64_opcodes_gen.hpp` (`enum class A64Opcode : uint16_t`, `A64OpcodeName`)
    2. `jit/frontend/aarch64/a64_decode_table_gen.hpp` (16-bucket dispatch table indexed by A64 `op0 = (insn >> 25) & 0xF`, sorted by descending specificity/priority for O(1) bucket scan)
    3. `tests/a64_asm_gen.hpp` (typed `constexpr uint32_t` A64 instruction encoders for unit and differential tests)
- **CMake integration (`src/jit/CMakeLists.txt`):**
  - Adds `prism_generate_a64_isa` custom command/target and attaches it alongside `prism_generate_isa` on `prism_isa_codegen` — zero new CMake libraries.

#### 3.4.2 Modular A64 Translators (`src/jit/frontend/aarch64/`)
Cleanly mirrors `src/jit/frontend/riscv/`:
- `a64_decoder.{hpp,cpp}`: Decodes 32-bit A64 word → `DecodedA64Insn` + `DecodeBitMasks(N, imms, immr)` (with exact ARMv8 reserved-pattern rejection returning `std::nullopt` → `A64Opcode::ILLEGAL`).
- `a64_translator.{hpp,cpp}`: Translates a Translation Block into `IrBlock` (`block.gpr0_is_zero = false`), respecting live `A64TbSpecFlags` (`fp_en`, `sp_align_check`, `align_check`, `dze`, `uci`, `uct`, `tbi0_fetch`, `tbi1_fetch`), breakpoint stopping, and `max_insns_override`.
  - **Self-Contained Fetch & Alignment Validation:** Because `IrInterpExecutionEngine`, `StepOne`, and `NON_CACHEABLE_FALLBACK` call `ArchCpu::TranslateBlock` directly with `spec_flags = 0U` (bypassing `PrepareTbFetch`), `Aarch64Cpu::TranslateBlock` ALWAYS captures live `A64TbSpecFlags` from `ctx.cpu` + `sysregs_` (reading only `pcrel` from the `spec_flags` parameter, matching `RiscvCpu::TranslateBlock`), and `A64Translator::TranslateBlock` itself checks `(start_pc & 3ULL) != 0ULL` (`PC_ALIGN` `EC = 0x22`) and handles Stage-1 fetch faults cleanly!
  - **SP Alignment Checking:** When `sp_align_check` is set in `A64TbSpecFlags`, base-SP memory instructions check `(SP & 0xF) != 0` before memory access (raising `EC = SP_ALIGN` `0x26`).
  - **FP/ASIMD Trap Gate:** When `fp_en == 0` in `A64TbSpecFlags`, ANY FP/ASIMD instruction (scalar or vector, load/store or ALU) emits a synchronous `EC = FP_ASIMD_ACCESS` (`0x07`) trap helper call + `EXIT_TRAP` immediately (required for Linux lazy FP context switching!).
  - **Hint / Wait Instructions:** `NOP`, `YIELD`, `WFE`, `SEV`, and `SEVL` execute as architectural no-ops in Project 2 (avoiding spinlock stalls before Project 3 SMP event-register wiring); `WFI` sets `env.wfi_requested = true`, sets `cpu.exec_budget = 0`, and exits the TB cleanly.
  - **TB-terminating instructions:** Unconditional/conditional branches, `SVC`/`HVC`/`SMC`/`ERET`/`BRK`/`HLT`, `WFI`, `MSR` writing control/MMU/PSTATE (`SCTLR_EL1`, `TCR_EL1`, `TTBR*`, `CPACR_EL1`, `DAIF`, `SPSel`, `PAN`), `TLBI`, `IC IALLU`/`IC IVAU`, `ISB`, and illegal instructions end the TB cleanly so `ExecutionEngine` re-evaluates privilege/TLB/IRQs/SMC at the boundary!
- Extension translation units:
  - `trans_a64_dp_imm.cpp`
  - `trans_a64_dp_reg.cpp`
  - `trans_a64_branch.cpp`
  - `trans_a64_ldst.cpp`
  - `trans_a64_sys.cpp`
  - `trans_a64_fp_simd.cpp`

---

### 3.5 `Aarch64Cpu` Plugin & ELF64 Support (`src/machine/arch/aarch64/`, `src/machine/boot/elf_loader.*`)

#### 3.5.1 `Aarch64Cpu` (`src/machine/arch/aarch64/aarch64_cpu.{hpp,cpp}`)
Concrete `ArchCpu` implementation parallel to `RiscvCpu`:
- Owns `A64HelperTable`, `A64SysRegBank`, `A64RuntimeEnv`, `A64Translator`, `A64Mmu`.
- Constructor accepts `(AddressSpace& bus, SoftTlb& tlb, uint32_t cpu_id, std::function<void(uint64_t)> on_code_page_write, bool smp_mode, std::function<uint64_t()> counter_source = {}, A64GicSysRegTarget* gic_target = nullptr, std::function<bool(CpuState&, uint32_t imm16, bool is_smc)> psci_handler = {})`.
  - Notice `psci_handler` & `gic_target` are optional callbacks/interfaces: in Project 2 bare-metal tests, `psci_handler` lets an ELF issue `HVC #0` to cleanly power off or return test results, and in Project 3 `ArmVirtBoard` plugs in full PSCI 1.1 + GICv3 seamlessly!
- Implements all `ArchCpu` methods:
  - `Arch()` → `GuestArch::AARCH64`
  - `ActivePrivBank(cpu)` → `(cpu.pstate & kPstateElMask) == kPstateEl0 ? kPrivBankUser : kPrivBankSupervisor`
  - `PrivModeLabel(cpu)` → `"EL0"` or `"EL1"`
  - `PrepareTbFetch(...)`:
    - Canonicalizes tagged `pc` if `tbi0_fetch`/`tbi1_fetch` applies, then checks `(pc & 3ULL) != 0ULL` → delivers `PC_ALIGN` (`EC = 0x22`, `FAR_EL1 = pc`) and returns `Outcome::TRAP_DELIVERED`.
    - Translates fetch via `A64Mmu::TranslateFetch` (4-byte aligned, so **A64 instructions NEVER straddle a 4 KiB page boundary** — `phys_page1 = kInvalidPhysPage`, `is_straddle = false` always!).
    - Mirrors `RiscvCpu::PrepareTbFetch`: rejects unmapped physical fetch addresses (`!bus_.IsPhysMapped(paddr, 4)`) with External Instruction Abort (`IFSC = 0x10`) and returns `Outcome::NON_CACHEABLE_FALLBACK` when `bus_.DramHostPtr(paddr, 4) == nullptr` (e.g., execute-in-place ROM/MMIO).
    - Computes `A64TbSpecFlags` from `cpu.pstate` + `sysregs_` + `isa_profile` (`allow_pcrel = false`).
    - Marks code page before lookup when `mark_before_lookup` is true (SMP Dekker ordering).
  - `DeliverPendingIrq(ctx, trace_irq, logger)`:
    - Checks board-driven pending IRQ (`pending_irq_` atomic/flag synced via `PlatformBoard::SyncCpuIrqLines`) gated by `(cpu.pstate & kPstateI) == 0`; delivers IRQ exception via `DeliverA64Exception` and syncs MMU bank + `ExecutionEngine::SyncPriv`.
  - `ResetToBoot(ctx, boot, is_warm_reboot)`:
    - Resets `sysregs_` & `mmu_` (flushing all 4 SoftTLB banks).
    - Sets `cpu.pc = boot.entry_pc`, `cpu.pstate = kPstateEl1 | kPstateSpSel | kPstateDaifMask`, `cpu.nzcv = 0`, `cpu.gpr[0] = boot.dtb_addr`, `cpu.gpr[1..3] = 0`, `cpu.tlb_ptr = ctx.tlb.Data()`, `cpu.machine_ptr = &env_`.
    - Syncs `mmu_.SyncBank(cpu, sysregs_)` (`TlbBank::MACHINE` since `SCTLR_EL1.M == 0`) and (guarded by `if (ctx.engine != nullptr)`) calls `ctx.engine->SyncPriv(ctx, kPrivBankSupervisor)`.
  - **GDB core contract (Project 2 baseline; full Target XML expanded in Project 4):**
    - `GdbCoreRegCount()` = `34` (`X0..X30` = `0..30`, `SP` = `31`, `PC` = `32`, `CPSR` = `33`; total `g` packet = `33 * 8 + 4 = 268` bytes — already unit-tested in Project 1's `GdbStubTest.VariableWidthCoreRegsReadWriteAndRollback`!).
    - `GdbCoreRegByteSize(regnum)` = `(regnum == 33) ? 4U : 8U`.
    - `GdbPcRegNum()` = `32U`.
    - `ReadGdbReg`/`WriteGdbReg` handle `0..30` (`gpr`), `31` (`gpr[31]`), `32` (`pc`), `33` (packed 32-bit `CPSR = (pstate & ~NZCV) | nzcv`; writes to `CPSR` run `SwapSpForTransition`, sync MMU bank, and if `ctx.engine != nullptr` call `ctx.engine->SyncPriv` when `EL`/`SPSEL`/`PAN` changes), and `34..65` (`V0..V31` 16B), `66` (`FPSR` 4B), `67` (`FPCR` 4B).
    - `FormatThreadExtraInfo` returns `"CPU <id> (EL<n>)"`.

#### 3.5.2 `LoadElf64` Multi-Arch Support (`src/machine/boot/elf_loader.{hpp,cpp}`)
- Extend signature:
  ```cpp
  Result<LoadedElf> LoadElf64(const std::string& path, AddressSpace& bus,
                              GuestArch expected_arch = GuestArch::RISCV64);
  ```
- Validates `ELFIO::EM_RISCV` when `expected_arch == GuestArch::RISCV64`, and `ELFIO::EM_AARCH64` when `expected_arch == GuestArch::AARCH64` (default parameter keeps all existing RV64 callers unchanged).

#### 3.5.3 `Disassembler::DisassembleArm64`
`src/debug/disassembler.{hpp,cpp}` already provides `Disassembler::DisassembleArm64(code, size, start_addr)` via Capstone `arm64`, so `--dump-asm` and diagnostic test output work out of the box for AArch64 guest instructions as well!

---

### 3.6 DAG Hygiene, CMake & Verification Matrix

- **CMake (exact 6 static libraries preserved):**
  - `src/core/CMakeLists.txt`: add `arch/aarch64/a64_{sysregs,trap,page_table_walker,mmu,fp_helpers,simd_helpers,runtime_helpers}.cpp`.
  - `src/jit/CMakeLists.txt`: add `prism_generate_a64_isa` codegen target + `frontend/aarch64/{a64_decoder,a64_translator,trans_a64_dp_imm,trans_a64_dp_reg,trans_a64_branch,trans_a64_ldst,trans_a64_sys,trans_a64_fp_simd}.cpp`.
  - `src/machine/CMakeLists.txt`: add `arch/aarch64/aarch64_cpu.cpp`.
  - `tests/CMakeLists.txt`: add AArch64 unit/differential test `.cpp` files directly into the existing layered test executables (`prism_core_tests`, `prism_mmu_tests`, `prism_jit_tests`, `prism_machine_tests`, `prism_diff_tests`).
- **Include DAG (`scripts/check_include_dag.py`):**
  - Already enforces sibling arch isolation across `core/arch/{riscv,aarch64}`, `jit/frontend/{riscv,aarch64}`, `machine/arch/{riscv,aarch64}`, and zero `core/arch/*` leaks in `jit/{ir,backend}` and generic `machine/*`. Zero rule relaxations permitted!
- **Verification Matrix:**
  1. `tests/scripts/test_gen_a64_decoder.py`: A64 ISA table parsing, overlap detection, determinism, and `--validate-only`.
  2. `tests/unit/test_a64_core.cpp`: PSTATE/NZCV/SP banking, SysReg permissions & reset values, exception vectoring & `ERET`, ARMv8 soft-FP NaN/FZ/RMode/FMA/FCVT, 128-bit ASIMD/NEON ops, and CRC32.
  3. `tests/unit/test_a64_mmu.cpp`: VMSAv8-64 Stage-1 walks (4K/16K/64K granules, block descriptors, `TTBR0`/`TTBR1`, `TBI`, `PAN`, `AP`/`WXN`/`PXN`/`UXN`/`AF`/`nG`), 4-bank `SoftTlb` switching, `LDTR`/`STTR`, `AT`, `TLBI`, unaligned & cross-page faults, exclusive monitor & `FEAT_LSE` atomics.
  4. `tests/unit/test_a64_frontend.cpp`: A64 decoder coverage, `DecodeBitMasks`, translator IR generation across all groups, `gpr0_is_zero == false`, `READ_NZCV`/`WRITE_NZCV` optimizer forwarding & DCE, `CPACR_EL1.FPEN` trapping, and SP alignment traps.
  5. `tests/diff/test_a64_ir_vs_jit.cpp`: Differential IR-interpreter vs. native JIT execution parity on every instruction group (integer, NZCV flags, branches, `CSEL`, bitfields, `LDP`/`STP` fault precision, LSE & LL/SC atomics, scalar FP, ASIMD/NEON, and mid-TB traps).
  6. `tests/unit/test_a64_baremetal.cpp`: End-to-end bare-metal `EM_AARCH64` ELF64 execution on `Aarch64Cpu` under both `IrInterpExecutionEngine` and `JitExecutionEngine` (EL1 setup → Stage-1 MMU enable → `ERET` to EL0 → `SVC` syscall back to EL1 → NEON vector loop → `HVC` clean exit), verifying identical final register/memory state.

---

## 4. What Is Left to the Builder

- **Thematic commit slicing (recommended 7 clean, independently-compilable commits, no `phase*` messages):**
  1. `feat(jit): add IrBlock::gpr0_is_zero, CpuState::nzcv, and AArch64-ready IR ops across ARM64/x86_64 backends`
  2. `feat(core): add AArch64 architectural defs, system register bank, and EL1/EL0 exception model`
  3. `feat(core): implement VMSAv8-64 Stage-1 page table walker, 4-bank SoftTlb MMU, and exclusive/LSE atomics`
  4. `feat(core): implement deterministic ARMv8 soft-FP, 128-bit ASIMD/NEON, CRC32, and C-ABI runtime helpers`
  5. `feat(jit): add declarative A64 decoder codegen and integer/branch/load-store/system IR translators`
  6. `feat(jit): add A64 scalar FP and 128-bit ASIMD/NEON translators and IR-vs-JIT differential tests`
  7. `feat(machine,boot): add Aarch64Cpu plugin, EM_AARCH64 ELF64 loading, and bare-metal execution tests`
- Exact bit-level coverage lists inside `a64_isa.def` and helper decompositions inside `a64_simd_helpers.cpp` are left to the implementation plan, subject to covering all ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` instructions emitted by GCC/Clang/musl/Linux 6.12.
- Every commit must compile cleanly with `-DPRISM_WARNINGS_AS_ERRORS=ON`, pass `clang-format --dry-run --Werror`, pass `scripts/check_include_dag.py --verbose` with 0 violations, and pass the full CTest & Python test suites.
