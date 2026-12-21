#pragma once

// =============================================================================
// jit/ir/ir_interpreter.hpp — Reference Platform-Independent Flat IR Interpreter
// =============================================================================
//
// Evaluates a single `IrBlock` directly against `CpuState` using pluggable
// memory and C-ABI helper hooks (`IrRuntimeHooks`). Strictly intended as a
// clean reference oracle (`--exec=ir-interp` and IR-vs-ARM64-JIT differential
// tests); all guest ISA semantics reside solely in `src/jit/frontend/`.
// =============================================================================

#include <cstdint>
#include <functional>

#include "core/cpu/cpu_state.hpp"
#include "core/cpu/jit_helpers.hpp"
#include "core/types.hpp"
#include "jit/ir/ir_block.hpp"
#include "jit/ir/ir_op.hpp"

namespace prism {

// Runtime callbacks supplying guest memory translation/access and helper calls
// to `RunIrBlock`.
struct IrRuntimeHooks {
  // Reads `width` bytes from guest virtual address `vaddr` into `out`,
  // forwarding the arch-defined 8-bit `mem_flags` stored in `IrInst::imm`
  // (matching `PackMemArg[31:24]`). Returns `false` if a synchronous trap
  // occurred (updating `cpu`).
  std::function<bool(CpuState& cpu, Addr vaddr, MemWidth width, uint8_t mem_flags, Addr pc,
                     uint16_t insns, uint64_t& out)>
      guest_load;

  // Writes `width` low bytes of `val` to guest virtual address `vaddr`,
  // forwarding the arch-defined 8-bit `mem_flags` stored in `IrInst::imm`
  // (matching `PackMemArg[31:24]`). Returns `false` if a synchronous trap
  // occurred (updating `cpu`).
  std::function<bool(CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, uint8_t mem_flags,
                     Addr pc, uint16_t insns)>
      guest_store;

  // Zeroes the 64-byte cache block containing guest virtual address `vaddr`
  // (e.g., RV64 `cbo.zero`, AArch64 `DC ZVA`). Returns `false` on synchronous
  // trap (updating `cpu`).
  std::function<bool(CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc)> cache_zero_64;

  // Invokes a C-ABI helper `(CpuState*, a0, a1, a2, a3) -> uint64_t`.
  // When left unset, `RunIrBlock` invokes `fn` directly via `HelperFn`.
  std::function<uint64_t(void* fn, CpuState& cpu, const uint64_t args[4])> invoke_helper;

  // Fallback exception codes raised only when a unit test leaves `guest_load`,
  // `guest_store`, or `cache_zero_64` unbound. Defaults to `0` so `src/jit/ir/`
  // remains guest-ISA-neutral; architecture layers override these as needed.
  uint64_t unbound_load_fault_code = 0ULL;
  uint64_t unbound_store_fault_code = 0ULL;
};

// Executes `block` once against `cpu`, stopping cleanly on any synchronous trap
// (`guest_load`/`guest_store` returning `false` or `cpu.trap_pending`) or upon
// reaching `ExitDirect` / `ExitIndirect`.
void RunIrBlock(const IrBlock& block, CpuState& cpu, const IrRuntimeHooks& hooks);

}  // namespace prism
