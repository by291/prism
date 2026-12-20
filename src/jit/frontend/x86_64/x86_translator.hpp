#pragma once

// =============================================================================
// jit/frontend/x86_64/x86_translator.hpp — x86_64 Translation Block Driver
// =============================================================================
//
// Translates straight-line x86_64 instruction sequences into verified,
// optimized flat SSA `IrBlock`s (`block.gpr0_is_zero = false`), enforcing:
//   - Variable-length fetch/decode via `X86Mmu::FetchBytes` + `DecodeX86Insn`.
//   - 4 KiB page-boundary truncation: stops before any instruction that would
//     cross a page boundary, while `spec.straddle == true` (or a straddling
//     instruction at index 0) caps the block at 1 instruction for SMC safety.
//   - Trap-precise lazy-CC flushing before every faulting memory op, forward
//     branch, runtime helper call, and TB exit.
//   - Exact `#GP(0)` on >15-byte encodings (`TOO_LONG_GP`) and `#UD` on invalid
//     or unimplemented encodings (`INVALID_UD`).
// =============================================================================

#include <cstdint>
#include <unordered_set>
#include <vector>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/types.hpp"
#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "jit/ir/ir_block.hpp"
#include "jit/ir/ir_optimizer.hpp"

namespace prism {

class X86Translator {
 public:
  explicit X86Translator(const X86HelperTable& helpers, uint32_t max_tb_insns = 64U);

  // Translates one x86_64 Translation Block starting at `start_pc`, capturing
  // live `X86TbSpecFlags` from `(cpu, sysregs)`.
  IrBlock TranslateBlock(const CpuState& cpu, const X86SysRegBank& sysregs, X86Mmu& mmu,
                         Addr start_pc, const std::unordered_set<Addr>* breakpoints = nullptr,
                         uint32_t max_insns_override = 0U, bool allow_pcrel = false);

  // Overload taking explicit pre-captured `X86TbSpecFlags` so CPU execution
  // engines and `TbCache` agree 100% on `TbKey::flags`.
  IrBlock TranslateBlock(const CpuState& cpu, const X86SysRegBank& sysregs, X86Mmu& mmu,
                         Addr start_pc, const std::unordered_set<Addr>* breakpoints,
                         uint32_t max_insns_override, X86TbSpecFlags spec);

  uint32_t MaxTbInsns() const noexcept { return max_tb_insns_; }

 private:
  X86HelperTable helpers_;
  uint32_t max_tb_insns_;
  IrOptScratch opt_scratch_;

  // Reusable per-TB pre-decode and backward flag-liveness scratch buffers
  // (avoids per-TB heap allocations and handles arbitrary `max_tb_insns_` +
  // `STI` shadow `limit + 1` extensions without fixed-size stack arrays).
  std::vector<X86DecodedInsn> pre_decoded_insns_;
  std::vector<Addr> pre_decoded_pcs_;
  std::vector<uint8_t> live_flags_after_;
};

}  // namespace prism
