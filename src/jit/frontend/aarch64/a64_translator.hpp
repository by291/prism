#pragma once

// =============================================================================
// jit/frontend/aarch64/a64_translator.hpp — AArch64 Translation Block Driver
// =============================================================================
//
// Translates straight-line AArch64 (A64) instruction sequences into verified,
// optimized flat SSA `IrBlock`s (`block.gpr0_is_zero = false`), enforcing:
//   - PC 4-byte alignment (`PC_ALIGN`, `EC = 0x22`) and Stage-1 fetch faults.
//   - Live `A64TbSpecFlags` specialization (`fp_en`, `sp_align_check`,
//     `align_check`, `dze`, `uci`, `uct`, `tbi0_fetch`, `tbi1_fetch`).
//   - Breakpoint truncation, `max_insns_override`, and 4 KiB page boundaries.
// =============================================================================

#include <cstdint>
#include <unordered_set>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/types.hpp"
#include "jit/ir/ir_block.hpp"
#include "jit/ir/ir_optimizer.hpp"

namespace prism {

class A64Translator {
 public:
  explicit A64Translator(const A64HelperTable& helpers, uint32_t max_tb_insns = 64U);

  // Translates one AArch64 Translation Block starting at `start_pc` using live
  // `A64TbSpecFlags` captured from `(cpu, sysregs)`.
  IrBlock TranslateBlock(const CpuState& cpu, const A64SysRegBank& sysregs, A64Mmu& mmu,
                         Addr start_pc, const std::unordered_set<Addr>* breakpoints = nullptr,
                         uint32_t max_insns_override = 0U, bool pcrel = false);

  // Overload taking explicit pre-captured `A64TbSpecFlags` so `Aarch64Cpu` and
  // `TbCache` agree 100% on `TbKey::flags`.
  IrBlock TranslateBlock(const CpuState& cpu, const A64SysRegBank& sysregs, A64Mmu& mmu,
                         Addr start_pc, const std::unordered_set<Addr>* breakpoints,
                         uint32_t max_insns_override, A64TbSpecFlags spec);

  uint32_t MaxTbInsns() const noexcept { return max_tb_insns_; }

 private:
  A64HelperTable helpers_;
  uint32_t max_tb_insns_;
  IrOptScratch opt_scratch_;
};

}  // namespace prism
