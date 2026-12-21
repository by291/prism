#pragma once

// =============================================================================
// core/cpu/jit_helpers.hpp — Arch-Neutral JIT Slow-Path C-ABI Helper Contract
// =============================================================================
//
// Defines the minimal, architecture-neutral C-ABI helper surface consumed by
// host JIT backends (`src/jit/backend/`) and `SharedTbStore`:
//   - `HelperFn`: uniform 5-argument C-ABI helper function pointer matching
//     AAPCS64 (`x0..x4 -> x0`), System V AMD64 (`rdi,rsi,rdx,rcx,r8 -> rax`),
//     and `IrInterpreter` helper dispatch without type-punning UB.
//   - `JitSlowPathHelpers`: the exact 3 slow-path entry points emitted by JIT
//     memory/cache-zero stubs (`load_slow`, `store_slow`, `cache_zero_64`).
//   - `PackMemArg` / `UnpackMemWidth` / `UnpackMemInsns` / `UnpackMemFlags`:
//     bit-packed argument codec shared between JIT slow-path emitters and
//     per-architecture memory helper implementations.
//
// Keeping this contract in arch-neutral `core/cpu/` completely decouples
// `src/jit/backend/` from `src/core/arch/riscv/runtime_helpers.hpp`.
// =============================================================================

#include <cstdint>

#include "core/types.hpp"

namespace prism {

struct CpuState;

// Unified C-ABI signature shared by every runtime helper callable from both
// `IrInterpreter` (`IrOp::CALL_HELPER`) and compiled host JIT machine code.
using HelperFn = uint64_t (*)(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);

// -----------------------------------------------------------------------------
// Slow-Path Memory Access Packing (`load_slow` / `store_slow`)
// -----------------------------------------------------------------------------
// Layout:
//   [7:0]   `MemWidth` (`0..6`)
//   [23:8]  `insns_so_far` (`0..65535`) — retired instructions prior to access
//   [31:24] `mem_flags` (`0..255`) — optional arch-defined slow-path flags
//
// `load_slow(cpu, a0 = vaddr, a1 = PackMemArg(width, insns, flags), a2 = pc, a3 = 0) -> value`
// `store_slow(cpu, a0 = vaddr, a1 = val, a2 = PackMemArg(width, insns, flags), a3 = pc) -> 0`
// -----------------------------------------------------------------------------

constexpr uint64_t PackMemArg(MemWidth width, uint16_t insns_so_far = 0,
                              uint8_t mem_flags = 0) noexcept {
  return (static_cast<uint64_t>(width) & 0xFFULL) | (static_cast<uint64_t>(insns_so_far) << 8) |
         (static_cast<uint64_t>(mem_flags) << 24);
}

constexpr MemWidth UnpackMemWidth(uint64_t packed) noexcept {
  return static_cast<MemWidth>(packed & 0xFFULL);
}

constexpr uint16_t UnpackMemInsns(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 8) & 0xFFFFULL);
}

constexpr uint8_t UnpackMemFlags(uint64_t packed) noexcept {
  return static_cast<uint8_t>((packed >> 24) & 0xFFULL);
}

// Minimal arch-neutral slow-path helper table consumed by JIT backends and
// `SharedTbStore` for SoftTLB miss loads/stores and cache-block zeroing.
struct JitSlowPathHelpers {
  HelperFn load_slow = nullptr;
  HelperFn store_slow = nullptr;
  HelperFn cache_zero_64 = nullptr;
};

}  // namespace prism
