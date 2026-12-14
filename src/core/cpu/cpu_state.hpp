#pragma once

// =============================================================================
// core/cpu/cpu_state.hpp — Standard-Layout Guest CPU & JIT Runtime State
// =============================================================================
//
// Defines `TrapCause` and `CpuState`, the single arch-neutral state block
// accessed by both C++ subsystems (arch plugins, MMU, devices, IR interpreter)
// and host JIT machine code (ARM64 / x86_64):
//   - Strictly standard-layout and trivially copyable so C++ `offsetof` and
//     host JIT `[base, #offset]` addressing stay guaranteed in lockstep.
//   - `gpr[32]` starts at byte offset 0 (`[x19, #r*8]` on ARM64), and the
//     entire struct stays well under 4 KiB for single-instruction addressing.
//   - Holds hot JIT runtime pointers (`tlb_ptr`, `jump_cache_ptr`,
//     `machine_ptr`), exit/trap handoff fields (`exec_budget`, `exit_reason`,
//     `exit_slot_addr`, `next_pc`, `pending_trap`), and both RV64 (`fpr`,
//     `fcsr`) and AArch64 (`vreg_hi`, `pstate`, `fpcr`, `fpsr`) hot registers.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/types.hpp"

namespace prism {

// Arch-neutral trap payload passed between MMU/helpers, JIT exit stubs, and
// architectural trap dispatchers.
//
// Kept strictly standard-layout and trivially copyable because `TrapCause` is
// embedded directly inside `CpuState` for offset-based JIT inspection.
struct TrapCause {
  bool is_interrupt = false;  // True for asynchronous interrupt
  uint64_t code = 0;          // Architectural exception or interrupt code
  uint64_t tval = 0;          // Faulting address, raw instruction/syndrome, or 0

  static constexpr TrapCause RawException(uint64_t exc_code, uint64_t trap_val = 0) noexcept {
    return TrapCause{false, exc_code, trap_val};
  }

  static constexpr TrapCause RawInterrupt(uint64_t irq_code) noexcept {
    return TrapCause{true, irq_code, 0};
  }

  template <typename Enum>
    requires std::is_enum_v<Enum>
  static constexpr TrapCause Exception(Enum exc, uint64_t trap_val = 0) noexcept {
    return TrapCause{false, static_cast<uint64_t>(exc), trap_val};
  }

  template <typename Enum>
    requires std::is_enum_v<Enum>
  static constexpr TrapCause Interrupt(Enum irq) noexcept {
    return TrapCause{true, static_cast<uint64_t>(irq), 0};
  }

  // Encodes the RV64 `mcause` / `scause` register value: bit 63 indicates an
  // interrupt, and bits [62:0] carry the exception or interrupt code.
  constexpr uint64_t EncodedCause() const noexcept {
    return (is_interrupt ? (uint64_t{1} << 63) : 0ULL) | code;
  }
};

static_assert(std::is_standard_layout_v<TrapCause>,
              "TrapCause must remain standard-layout for embedding in CpuState");
static_assert(std::is_trivially_copyable_v<TrapCause>, "TrapCause must remain trivially copyable");

// Architectural and JIT-runtime state for a single guest CPU (RV64 or AArch64).
//
// ARCHITECTURAL & ABI INVARIANTS:
// 1. `CpuState` MUST stay strictly standard-layout and trivially copyable so
//    both C++ code and emitted JIT machine code agree on every `offsetof`.
// 2. While executing inside compiled Translation Blocks (TBs), the ARM64
//    trampoline pins callee-saved `x19` to `CpuState*`, `x20` to the active
//    signed `exec_budget`, and `x21` to the non-null `SoftTlbEntry*` table.
// 3. `gpr[32]` MUST sit at byte offset 0 so any guest register `r` can be
//    addressed directly as `[x19, #r*8]` (`0..248` fits in ARM64's 12-bit
//    scaled unsigned immediate without pointer arithmetic).
// 4. Keeping the entire struct under 4 KiB ensures every `uint64_t` / pointer
//    field is reachable via a single `ldr`/`str` `[x19, #offset]` instruction
//    and every `bool` / `uint8_t` flag is reachable via `ldrb`/`strb`.
struct CpuState {
  uint64_t gpr[kNumGprs]{};  // Integer registers (`x0..x31` on RV64; `X0..X30,SP` on AArch64)
  uint64_t pc = 0;           // Next guest PC, or faulting PC on synchronous trap
  PrivMode priv = PrivMode::MACHINE;  // Current privilege mode (RV64 U=0/S=1/M=3)
  int64_t exec_budget = 0;            // Signed JIT slice budget (mirrored in ARM64 `x20`)
  int64_t slice_start_budget = 0;     // Anchor budget for lazy `instret` delta accounting
  uint64_t instret = 0;               // Total retired guest instructions
  uint64_t cpu_id = 0;                // Logical CPU index (`0..num_cpus-1`; RV64 `mhartid`)

  bool reservation_valid = false;     // Active LR/SC or LDAXR/STLXR exclusive monitor flag
  uint64_t reservation_paddr = 0;     // Physical address reserved by exclusive load
  uint64_t reservation_value = 0;     // Value atomically loaded for CAS verification
  uint8_t reservation_size = 0;       // Width in bytes (`4` or `8`) of active reservation

  bool trap_pending = false;          // Set by slow-path/helper on synchronous architectural trap
  bool debug_exit_pending = false;    // Set by helper on host GDB pre-access watchpoint hit
  TrapCause pending_trap{};           // Trap cause/tval handed off to dispatcher

  // Returns `true` when either a synchronous architectural trap or a host
  // debugger watchpoint stop requires immediate exit from the active IR/JIT block.
  constexpr bool HasPendingExit() const noexcept { return trap_pending || debug_exit_pending; }

  void* tlb_ptr = nullptr;           // `SoftTlbEntry*` direct-mapped SoftTLB table
  void* jump_cache_ptr = nullptr;    // `JumpCacheEntry*` indirect-branch jump cache
  void* machine_ptr = nullptr;       // Owning per-arch runtime env pointer for C-ABI helpers

  uint64_t exit_reason = 0;          // `JitExitReason` written by TB exit stub
  uint64_t exit_slot_addr = 0;       // Host addr of patchable branch slot for direct chaining
  uint64_t next_pc = 0;              // Guest target PC to resume or chain toward
  uint64_t pc_page_base = 0;         // Active 4 KiB virtual page base (`pc & ~0xFFF`) for pcrel TBs

  uint64_t tlb_hits = 0;             // Inline JIT SoftTLB fast-path hit counter
  uint64_t indirect_cache_hits = 0;  // Inline JIT `JumpCache` fast-path hit counter

  uint64_t fpr[kNumFprs]{};          // FP / SIMD low 64-bit lanes (`f0..f31` on RV64; `V0..V31` lo)
  uint32_t fcsr = 0;                 // RV64 FP control/status: `frm[7:5] | fflags[4:0]`

  // AArch64 hot architectural state appended after existing RV64 fields so no
  // existing JIT `offsetof` shifts while keeping `sizeof(CpuState) <= 4096`.
  uint64_t vreg_hi[kNumFprs]{};       // High 64 bits of AArch64 128-bit `V0..V31`
  uint64_t pstate = 0;                // Cold PSTATE bits: DAIF[9:6], EL[3:2], SPSEL[0], PAN[22]
  uint64_t nzcv = 0;                  // Hot AArch64 NZCV flags in bits [31:28] (other bits 0)
  uint32_t fpcr = 0;                  // AArch64 floating-point control register
  uint32_t fpsr = 0;                  // AArch64 floating-point status register
  uint64_t reservation_value_hi = 0;  // High 64 bits for 128-bit AArch64 `LDXP`/`STXP` exclusives

  // Hot AArch64 thread-ID and shadow stack pointer registers stored directly in
  // `CpuState` as the single source of truth so JIT `READ_CPU_U64`/`WRITE_CPU_U64`
  // lowers `MRS`/`MSR` on `TPIDR_EL0`/`TPIDR_EL1`/`TPIDRRO_EL0`/`SP_EL0` to a
  // single `[x19, #off]` load/store with zero C-ABI helper calls.
  uint64_t tpidr_el0 = 0;    // AArch64 `TPIDR_EL0` (user TLS base)
  uint64_t tpidr_el1 = 0;    // AArch64 `TPIDR_EL1` (Linux per-CPU offset)
  uint64_t tpidrro_el0 = 0;  // AArch64 `TPIDRRO_EL0` (EL0 read-only TLS)
  uint64_t sp_el0 = 0;       // AArch64 shadow `SP_EL0` (Linux `current` task pointer in EL1)
};

// Typed identifier for 64-bit `CpuState` fields accessible inline via
// `IrOp::READ_CPU_U64` and `IrOp::WRITE_CPU_U64` (`IrInst::subop`).
enum class CpuFieldId : uint8_t {
  PSTATE = 0,       // `CpuState::pstate`
  TPIDR_EL0 = 1,    // `CpuState::tpidr_el0`
  TPIDR_EL1 = 2,    // `CpuState::tpidr_el1`
  TPIDRRO_EL0 = 3,  // `CpuState::tpidrro_el0`
  SP_EL0 = 4,       // `CpuState::sp_el0`
  COUNT = 5,
};

// Returns the validated byte offset of a `CpuFieldId` inside `CpuState`.
constexpr int32_t CpuFieldOffset(CpuFieldId id) noexcept {
  switch (id) {
    case CpuFieldId::PSTATE:
      return static_cast<int32_t>(offsetof(CpuState, pstate));
    case CpuFieldId::TPIDR_EL0:
      return static_cast<int32_t>(offsetof(CpuState, tpidr_el0));
    case CpuFieldId::TPIDR_EL1:
      return static_cast<int32_t>(offsetof(CpuState, tpidr_el1));
    case CpuFieldId::TPIDRRO_EL0:
      return static_cast<int32_t>(offsetof(CpuState, tpidrro_el0));
    case CpuFieldId::SP_EL0:
      return static_cast<int32_t>(offsetof(CpuState, sp_el0));
    case CpuFieldId::COUNT:
      return 0;
  }
  return 0;
}

// Human-readable name for `IrPrinter` diagnostics.
constexpr const char* CpuFieldName(CpuFieldId id) noexcept {
  switch (id) {
    case CpuFieldId::PSTATE:
      return "pstate";
    case CpuFieldId::TPIDR_EL0:
      return "tpidr_el0";
    case CpuFieldId::TPIDR_EL1:
      return "tpidr_el1";
    case CpuFieldId::TPIDRRO_EL0:
      return "tpidrro_el0";
    case CpuFieldId::SP_EL0:
      return "sp_el0";
    case CpuFieldId::COUNT:
      return "invalid";
  }
  return "invalid";
}

static_assert(std::is_standard_layout_v<CpuState>,
              "CpuState must remain standard-layout for JIT offsetof addressing");
static_assert(std::is_trivially_copyable_v<CpuState>,
              "CpuState must remain trivially copyable POD");
static_assert(offsetof(CpuState, gpr) == 0,
              "CpuState::gpr must reside at offset 0 for ARM64 [x19, #reg*8]");
static_assert(offsetof(CpuState, fpr) % 8 == 0 && offsetof(CpuState, fcsr) % 4 == 0,
              "CpuState::fpr and fcsr must remain naturally aligned for JIT addressing");
static_assert(offsetof(CpuState, vreg_hi) % 8 == 0 && offsetof(CpuState, pstate) % 8 == 0 &&
                  offsetof(CpuState, nzcv) % 8 == 0 && offsetof(CpuState, fpcr) % 4 == 0 &&
                  offsetof(CpuState, fpsr) % 4 == 0 &&
                  offsetof(CpuState, reservation_value_hi) % 8 == 0 &&
                  offsetof(CpuState, tpidr_el0) % 8 == 0 &&
                  offsetof(CpuState, tpidr_el1) % 8 == 0 &&
                  offsetof(CpuState, tpidrro_el0) % 8 == 0 && offsetof(CpuState, sp_el0) % 8 == 0,
              "AArch64 CpuState fields must remain naturally aligned for JIT addressing");
static_assert(sizeof(CpuState) <= 4096,
              "CpuState must fit within 4 KiB for single-instruction ARM64 [x19, #off]");

}  // namespace prism
