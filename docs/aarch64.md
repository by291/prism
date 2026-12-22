# ARM64 (`aarch64`) Architecture Core, Decoder & MMU

This document specifies `prism`'s `aarch64` guest implementation (`src/core/arch/aarch64/`, `src/jit/frontend/aarch64/`, `src/machine/arch/aarch64/`): the ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + 128-bit ASIMD/NEON execution core, deterministic pure-C++20 ARMv8 SoftFP, system-register and SP-banking invariants, exception vectoring, VMSAv8-64 Stage-1 MMU with precision `BlockRangeFilter` / KPTI flush scoping, and the declarative 149-encoding A64 decoder and modular translator.

For the shared arch-neutral `CpuState`, 4-bank `SoftTlb`, and `AddressSpace` substrate, see [docs/architecture.md](architecture.md). For native hardware-accelerated ARM64 execution (`HVF` and `KVM`), see [docs/virtualization.md](virtualization.md).

---

## 1. ISA Baseline, Deterministic SoftFP, ASIMD/NEON & Atomics

### Architectural Baseline (`src/core/arch/aarch64/`)

`prism`'s software AArch64 core targets **ARMv8.0-A EL1/EL0** (no EL2, EL3, or AArch32) with the extensions required by modern upstream Linux 6.12 LTS `aarch64` kernels and musl/glibc userlands:

- **Base A64:** Integer DP-Imm / DP-Reg, bitfields (`UBFM`/`SBFM`/`BFM`/`EXTR`), shifts, divide, conditional select/compare, PC-relative (`ADR`/`ADRP`), branches (`B`/`BL`/`B.cond`/`CBZ`/`TBZ`/`BR`/`BLR`/`RET`), scalar loads/stores (unscaled, pre/post-index, unsigned offset, register offset, `LDTR`/`STTR`, `LDAR`/`STLR`, `LDP`/`STP`/`LDPSW`/`LDNP`/`STNP`), system/barrier/cache ops (`MRS`/`MSR`, `SVC`/`HVC`/`SMC`/`BRK`/`ERET`, `WFI`/`WFE`/`SEV`/`YIELD`/`NOP`, `ISB`/`DSB`/`DMB`, `DC ZVA`, `IC`/`TLBI`/`AT`).
- **`FEAT_LSE`:** Large System Extensions atomics (`CAS`/`CASP`, `SWP`, `LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN` with acquire/release variants) alongside ARMv8.0 load/store exclusives (`LDXR`/`STXR`/`LDAXR`/`STLXR`/`LDXP`/`STXP`/`CLREX`).
- **`FEAT_PAN`:** Privileged Access Never (`PSTATE.PAN`, `SCTLR_EL1.SPAN`, `MSR PAN, #imm`), mapped O(1) onto `SoftTlb` banks `KERNEL` (`PAN=1`) vs `KERNEL_USER_ACCESS` (`PAN=0`) with zero TB invalidation.
- **`FEAT_CRC32`:** IEEE (`CRC32{B,H,W,X}`) and Castagnoli (`CRC32C{B,H,W,X}`) instructions (verified against live Linux `ext4` superblock checksums).
- **Deterministic ARMv8 Scalar SoftFP + HardFloat Fast Path (`a64_fp_helpers.{hpp,cpp}`, see [docs/softfp.md](softfp.md)):** Thin ARMv8 adapter over the shared Layer 0 pure-C++20 `prism::softfp` core (`src/core/cpu/softfp.{hpp,cpp}`), configured with `TininessMode::BEFORE_ROUNDING`, `NanToIntPolicy::RETURN_ZERO`, `FPCR.DN` NaN payload propagation, `FPCR.FZ` flush-to-zero (`IDC`/`UFC`), all 5 rounding modes (`FPCR.RMode` + `TIE_AWAY`), half-precision `f16` ↔ `f32`/`f64`, O(1) exact `Div`/`Sqrt`, and single-rounding 128-bit FMA (`FMADD`/`FMSUB`/`FNMADD`/`FNMSUB`). When `FPCR.RMode == RN`, `FPCR.FZ == 0`, and sticky `FPSR.IXC` is already set, `A64F{32,64}{Add,Sub,Mul,Mulx,Div,Sqrt,Fma}` execute natively on the host FPU (`~1.3–1.5 ns/op` on Apple Silicon) while enforcing `IsStrictlyAboveMinNormal(res)` on `Mul`/`Mulx`/`Div`/`Fma` so subnormal/NaN/Inf/overflow/exact-`min_normal`-underflow boundaries fall back to `prism::softfp` without dropping `UFC`/`OFC`/`DZC`/`IOC`.
- **128-Bit ASIMD / NEON (`a64_simd_helpers.hpp`, `a64_simd_fp.cpp`, `a64_simd_int.cpp`):** Full 128-bit vector register file (`V0..V31` split across `cpu.vreg_lo[32]` low 64 bits and `cpu.vreg_hi[32]` high 64 bits) covering scalar/vector integer, logical, shift, compare, table lookup (`TBL`/`TBX`), permute (`ZIP`/`UZP`/`TRN`/`EXT`/`DUP`/`INS`/`UMOV`/`SMOV`), floating-point, and single/multi-structure loads & stores (`LD1`–`LD4`, `ST1`–`ST4`, `LDR Q`/`STR Q`).

### File Inventory

| Directory | Files | Responsibility |
|---|---|---|
| `src/core/arch/aarch64/` | `a64_defs.hpp`, `a64_debug_unit.{hpp,cpp}`, `a64_gic_interface.hpp`, `a64_sysregs.{hpp,cpp}`, `a64_trap.{hpp,cpp}`, `a64_page_table_walker.{hpp,cpp}`, `a64_mmu.{hpp,cpp}`, `a64_fp_helpers.{hpp,cpp}`, `a64_simd_helpers.hpp`, `a64_simd_internal.hpp`, `a64_simd_fp.cpp`, `a64_simd_int.cpp`, `a64_runtime_helpers.{hpp,cpp}` | Architectural definitions, ARMv8 debug unit, GIC `ICC_*_EL1` interface, EL1/EL0 sysregs, exception vectoring, VMSAv8-64 walker & MMU, ARMv8 SoftFP, split 128-bit ASIMD FP/integer helpers, C-ABI helpers |
| `src/jit/frontend/aarch64/` | `a64_isa.def`, `a64_decoder.{hpp,cpp}`, `a64_translator.{hpp,cpp}`, `a64_translator_internal.hpp`, `trans_a64_{dp_imm,dp_reg,branch,ldst,sys,fp_simd}.cpp` | Declarative 149-encoding A64 table, 16-bucket `op0` decoder, modular A64 → Flat SSA IR translators |
| `src/machine/arch/aarch64/` | `aarch64_cpu.{hpp,cpp}`, `a64_gdb.{hpp,cpp}` | `ArchCpu` plugin, power-off/PSCI handoff state, GDB core/FPU/sysreg target XML & register accessors |

---

## 2. System Registers, SP Banking & Exception Model

### Hot `CpuState` Split & SP-Banking Invariant (`a64_defs.hpp`, `a64_sysregs.{hpp,cpp}`)

- **Active vs. Shadow Stack Pointers:**
  - `cpu.gpr[31]` **always** holds the currently active stack pointer (`SP_EL0` when `EL == 0 || PSTATE.SP == 0`; `SP_EL1` when `EL == 1 && PSTATE.SP == 1`).
  - Inactive `SP_EL0` resides directly in `cpu.sp_el0` (enabling zero-helper inline `MRS Xd, SP_EL0` for Linux `get_current()`).
  - Inactive `SP_EL1` resides in `A64SysRegBank::sp_el1_`.
  - `A64SysRegBank::SwapSpForTransition()` swaps active and shadow stack pointers atomically on exception entry, `ERET`, `MSR SPSel, #imm`, and GDB `CPSR` edits.
- **Decoupled `NZCV` vs. Cold `PSTATE`:** Condition flags live in `cpu.nzcv` (bits `[31:28]`), separated from cold `cpu.pstate` (`DAIF[9:6]`, `EL[3:2]`, `SPSEL[0]`, `PAN[22]`). Exception entry and `ERET` pack/unpack `cpu.nzcv | cpu.pstate` to/from `SPSR_EL1`.
- **Identity, Cache, Timer & GICv3 SysRegs:**
  - `MIDR_EL1 = 0x411FD070` (Cortex-A57 r1p0), `MPIDR_EL1 = 0x8000'0000 | cpu_id`, `CTR_EL0 = 0x8444'8004`, `DCZID_EL0 = 0x4` (64 B `DC ZVA`; returns `0x14` with `DZP=1` at EL0 when `SCTLR_EL1.DZE == 0`).
  - `ID_AA64MMFR0_EL1` advertises `PARange = 40-bit`, `ASIDBits = 16-bit`, and `TGran4`/`TGran16`/`TGran64`; unimplemented EL1 ID-space registers (`op0=3, op1=0, CRn=0, CRm=1..7`) read-as-zero (RAZ) as required by ARMv8.
  - Generic Timer (`CNTFRQ_EL0 = 62.5 MHz` default, `CNTVCT_EL0`, `CNTV_{CTL,CVAL,TVAL}_EL0`, `CNTP_{CTL,CVAL,TVAL}_EL0`).
  - `A64GicSysRegTarget` (`a64_gic_interface.hpp`) bridges `ICC_*_EL1` accesses (`op0=3, op1=0, CRn=4/CRm=6/op2=0` and `CRn=12, CRm=8..12`) directly to `Gicv3`.

### `A64TbSpecFlags` & `a64_sysreg_change::*`

`A64TbSpecFlags` (`src/core/arch/aarch64/a64_defs.hpp`) packs translation-time specialization state into `TbKey::flags`:

| Bits | Field | Meaning |
|---|---|---|
| `[1:0]` | `el` | Current exception level (`0` = EL0, `1` = EL1) |
| `2` | `fp_en` | `CPACR_EL1.FPEN` permits FP/SIMD at current EL (traps `EC = 0x07` at translate time when false) |
| `3` | `sp_align_check` | `SCTLR_EL1.SA` (EL1) / `SA0` (EL0) 16-byte SP alignment enforcement |
| `4` | `align_check` | `SCTLR_EL1.A` strict data alignment check (`DFSC = 0x21`) |
| `5` | `dze` | `SCTLR_EL1.DZE` allows EL0 `DC ZVA` |
| `6` | `uci` | `SCTLR_EL1.UCI` allows EL0 cache maintenance |
| `7` | `uct` | `SCTLR_EL1.UCT` allows EL0 `CTR_EL0` read |
| `8` / `9` | `tbi0_fetch` / `tbi1_fetch` | `TCR_EL1.TBI{0,1} && !TBID{0,1}` instruction-fetch top-byte-ignore |
| `10` | `pcrel` | VA-page-independent TB anchored on `cpu.pc_page_base` (enabled in EL0 when `SCTLR_EL1.M == 1` and no breakpoints are active) |
| `[23:16]` | `isa_profile` | Board per-CPU ISA profile |

`PSTATE.PAN` is intentionally **excluded** from `A64TbSpecFlags` because `SoftTlb` bank switching (`KERNEL` ↔ `KERNEL_USER_ACCESS`) handles `PAN` in O(1) with zero TB flushes.

`A64SysRegBank::WriteSysReg` returns a pure architectural `a64_sysreg_change::*` bitmask consumed by `HelperA64Msr` (`a64_runtime_helpers.cpp`):
- `kTlbFlushAll (1<<0)`: full paged `SoftTlb` + vaddr flush (`SCTLR_EL1.M`, `TCR_EL1` global geometry, `MAIR_EL1`).
- `kTlbFlushNonGlobal (1<<1)`: non-global `SoftTlb` + non-global vaddr flush (e.g., `TTBR1_EL1` ASID change when `TCR_EL1.A1 == 1`).
- `kTlbBankSwitch (1<<2)`: O(1) active `SoftTlb` bank switch (`PAN` toggle).
- `kSpecFlagsChanged (1<<3)`: flush spec vaddr/JumpCache (`SCTLR_EL1.{A,SA,SA0,DZE,UCI,UCT}`, `CPACR_EL1.FPEN` EL1 disable).
- `kTimerChanged (1<<4)` & `kIrqStateChanged (1<<5)`: zero `cpu.exec_budget` to return promptly for IRQ/timer evaluation (also triggered on `ICC_*_EL1` and `DAIF` unmasks).
- `kTlbFlushTtbr0 (1<<6)`: low-half-only `SoftTlb::FlushLowHalf()` + `LocalVaddrCache::FlushLowHalfNonGlobal()` (`TTBR0_EL1` or `TTBR0`-only `TCR_EL1` / `EPD0` / `SW_TTBR0_PAN` writes).
- `kSpecFlagsChangedUser (1<<7)`: EL0-only spec flush (`CPACR_EL1.FPEN` `0b01 ↔ 0b11` lazy FP save/restore, flushing only the `USER` vaddr bank without breaking the EL1 slice).
- `kDebug (1<<8)`: debug sysreg write (`MDSCR_EL1`, `OSLAR_EL1`, `OSDLR_EL1`, `DBGBVR/BCR/WVR/WCR 0..3`); flushes ALL `SoftTlb` banks (including `TlbBank::BARE`), vaddr cache, and exits slice (see [docs/debugging.md](debugging.md)).

### Exception Vectoring (`a64_trap.{hpp,cpp}`)

- Packs `TrapCause::code = PackA64Esr(ec, iss, il=true)` and `TrapCause::tval = far`.
- Dispatches off `VBAR_EL1`:
  - `+0x000` (Sync), `+0x080` (IRQ), `+0x100` (FIQ): Current EL with `SP_EL0` (`EL1t`)
  - `+0x200` (Sync), `+0x280` (IRQ), `+0x300` (FIQ): Current EL with `SP_EL1` (`EL1h`)
  - `+0x400` (Sync), `+0x480` (IRQ), `+0x500` (FIQ): Lower EL using AArch64 (`EL0`)
- Saves `ELR_EL1`, `SPSR_EL1`, `ESR_EL1`, and `FAR_EL1` (for aborts/alignment/watchpoint faults), sets `DAIF` masked + `EL1h`, sets `PSTATE.PAN = 1` when `SCTLR_EL1.SPAN == 0` (`SPAN` resets to `1`), and swaps `SP` via `SwapSpForTransition()`.

---

## 3. VMSAv8-64 Stage-1 MMU & Precision Flush Scoping

Implemented in `src/core/arch/aarch64/a64_page_table_walker.{hpp,cpp}` and `a64_mmu.{hpp,cpp}`:

### Stage-1 Translation & Permission Model

- **Dual translation regimes:** Splits on VA bit 55 between `TTBR0_EL1` (`T0SZ`, `EPD0`, `TG0`, `TBI0`/`TBID0`) and `TTBR1_EL1` (`T1SZ`, `EPD1`, `TG1`, `TBI1`/`TBID1`), supporting `TxSZ ∈ [16, 39]`.
- **All three ARMv8 granules & block descriptors:**
  - **4 KiB granule:** L1 `1 GiB` blocks (`shift = 30`), L2 `2 MiB` blocks (`shift = 21`), L3 `4 KiB` pages (`shift = 12`).
  - **16 KiB granule:** L2 `32 MiB` blocks (`shift = 25`), L3 `16 KiB` pages (`shift = 14`).
  - **64 KiB granule:** L2 `512 MiB` blocks (`shift = 29`), L3 `64 KiB` pages (`shift = 16`).
  - `EffectiveBlockShift()` returns the exact resolved shift for `SoftTlb` and `BlockRangeFilter` registration.
- **Permissions & attributes:** Hierarchical `APTable`, `PXNTable`, `UXNTable`; leaf `AF` (Access Flag fault when `0`), `nG` (non-Global), `AP[2:1]` (exact EL1 shared-RO and EL0 execute-only semantics), `PXN`, `UXN`, `SCTLR_EL1.WXN`, `PSTATE.PAN`, `MAIR_EL1` Normal vs Device memory classification, and `AT S1E{0,1}{R,W}` populating `PAR_EL1`.
- **Top-Byte Ignore (TBI) & canonical PCs:** `SoftTlb` stores **canonical untagged** VAs while translators pass raw tagged VAs so `FAR_EL1[63:56]` retains tag bits on data aborts. Tagged PCs are canonicalized via `CanonicalizeA64Pc` on indirect branches, `ERET`, and `PrepareTbFetch` when `TBIx && !TBIDx`.

### Fast Paths, Safety Invariants & Precision Flushes

- **Comprehensive `SoftTlb` fast paths (`a64_mmu.cpp`):**
  - `TranslateFetch`: O(1) `exec_tag` hit; installs `kTagExec | kTagRead` on miss.
  - `Load` / `Store`: O(1) fast paths for normal loads/stores, unprivileged `LDTR`/`STTR` (explicit `TlbBank::USER` lookup accelerating Linux `copy_{from,to}_user`), and acquire/release `LDAR`/`STLR`.
  - `LoadBytes` / `StoreBytes`: single-page `SoftTlb` fast path for 128-bit `LDR Q`/`STR Q`/`LD1`/`ST1`.
  - `TrySoftTlbDramHostPtr`: O(1) fast path for aligned DRAM `LoadExclusive`, `StoreExclusive`, `AtomicLseRmw`, and `AtomicLseCas`.
- **Caching & atomicity invariants:**
  - Never caches `MAIR_EL1` Device or non-DRAM pages in `SoftTlb`.
  - Suppresses `SoftTlb` data tags (`read_tag`/`write_tag`) on both MMU-ON and MMU-OFF paths whenever GDB watchpoints are active (keeping `exec_tag` intact).
  - Unaligned cross-page `Load`/`Store`/`LoadBytes`/`StoreBytes` translate all touched pages *before* mutating any byte.
  - `LDXR`/`STXR`/`LDXP`/`STXP` and `FEAT_LSE` execute via `std::atomic_ref` on aligned DRAM (using `mmio_amo_mutex` for MMIO and 16-byte `STXP`/`CASP` for TSan cleanliness) + `NotifyCodePageWrite`.
- **Per-TTBR-half `BlockRangeFilter` & KPTI flush scoping:**
  - `A64Mmu` maintains separate `block_filter_lo_` (`TTBR0`) and `block_filter_hi_` (`TTBR1`) filters so 4 KiB `TLBI VAE1IS` (`vmalloc`, `fixmap`, user COW) avoids full-bank wipes even when 2 MiB/1 GiB kernel linear-map blocks are resident.
  - `TTBR0_EL1` writes and `TTBR0`-only `TCR_EL1` (`EPD0`) writes flush only low-half entries (`SoftTlb::FlushLowHalf()` + `LocalVaddrCache::FlushLowHalfNonGlobal()`), preserving high-half `TTBR1_EL1` kernel entries even under KPTI (`nG == 1`).
  - `TTBR1_EL1` ASID-only writes (`bits[63:48]`, Linux `cpu_do_switch_mm` mirroring) are a no-op when `TCR_EL1.A1 == 0` and a non-global flush when `TCR_EL1.A1 == 1`.
- **Inner-shareable SMP broadcasts:** `TLBI *IS` (`CRm == 3`: `VMALLE1IS`, `ASIDE1IS`, `VAE1IS`/`VAAE1IS`/`VALE1IS`/`VAALE1IS`) and `IC IALLUIS` (`CRm == 1`) broadcast to sibling CPUs through `SmpCoordinator` (see [docs/smp.md](smp.md)).

---

## 4. Declarative A64 Decoder Codegen & Modular Translators

### Single Source of Truth (`src/jit/frontend/aarch64/a64_isa.def` + `scripts/gen_a64_decoder.py`)

All **149** A64 instruction encodings are declared in `a64_isa.def` across 9 groups (`DP_IMM`, `DP_REG`, `BRANCH`, `LDST`, `SYS`, `FP`, `SIMD`, `LSE`, `CRC32`).

At build time (`prism_generate_isa` → `prism_isa_codegen`) and in local checks (`--validate-only` + `tests/scripts/test_gen_a64_decoder.py`), `scripts/gen_a64_decoder.py` validates exact 32-bit bit patterns, enum validity, global name uniqueness, and **full pairwise overlap disjointness** (printing concrete conflict witnesses), generating:
- `frontend/a64_opcodes_gen.hpp` (`A64Opcode`, `kA64OpcodeNames`)
- `frontend/a64_decode_table_gen.hpp` (16-bucket `op0 = word[28:25]` O(1) dispatch table)
- `tests/a64_asm_gen.hpp` (typed `constexpr uint32_t` test encoders)

### Modular A64 → Flat SSA IR Translators (`src/jit/frontend/aarch64/`)

| File | Scope |
|---|---|
| `a64_translator.{hpp,cpp}` | Top-level block driver (`IrBlock::gpr0_is_zero = false`), PC 4-byte alignment check (`EC = 0x22`), EL0 `pcrel` TB anchoring, breakpoint truncation |
| `trans_a64_dp_imm.cpp` | `ADD`/`SUB` (flags), logical imm (`DecodeBitMasks`), `MOVZ`/`MOVN`/`MOVK`, `ADR`/`ADRP`, `UBFM`/`SBFM`/`BFM`/`EXTR` (with direct alias fast paths) |
| `trans_a64_dp_reg.cpp` | Shifted/extended ALU, `ADC`/`SBC`, `CCMP`/`CSEL`, shifts, `UDIV`/`SDIV`, `MADD`/`MSUB`/`SMULH`/`UMULH`, `CLZ`/`RBIT`/`REV*`, `CRC32*` |
| `trans_a64_branch.cpp` | `B`/`BL`, direct flag-bit `B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, `BR`/`BLR`/`RET` (with TBI PC canonicalization) |
| `trans_a64_ldst.cpp` | Scalar/pair/unprivileged/acquire-release loads & stores, pre-mutation `LDP`/`STP` writeback, `sp_known_aligned` tracking, exclusives, `FEAT_LSE` atomics, `DC ZVA` |
| `trans_a64_sys.cpp` | Inline hot `MRS`/`MSR`/`DAIFSet`, trapped sysregs, `SVC`/`HVC`/`SMC`/`BRK`/`ERET`, `WFI`/`WFE`, `ISB`/`DSB`/`DMB`, `TLBI`/`IC`/`AT` |
| `trans_a64_fp_simd.cpp` | `CPACR_EL1.FPEN` translate-time gate (`EC = 0x07`), scalar FP & 128-bit ASIMD/NEON lowering |

Because every A64 instruction is fixed 32-bit aligned, A64 TBs never straddle 4 KiB pages (`phys_page1 = kInvalidPhysPage`). For details on A64 frontend optimizations (inline `MRS`/`MSR`, `sp_known_aligned`, `UBFM`/`SBFM` aliases, direct `B.cond`, `pcrel` sharing), see [docs/jit.md](jit.md).
