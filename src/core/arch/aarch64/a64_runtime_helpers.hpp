#pragma once

// =============================================================================
// core/arch/aarch64/a64_runtime_helpers.hpp — AArch64 C-ABI Runtime Helpers
// =============================================================================
//
// Defines `A64RuntimeEnv` (bound to `CpuState::machine_ptr`) and the complete
// set of C-ABI slow-path, atomic, system-register, exception, and CRC32 helper
// functions invoked by AArch64 flat-IR blocks and JIT code.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/jit_helpers.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/stats.hpp"

namespace prism {

class AddressSpace;
class SoftTlb;

// Per-CPU AArch64 runtime environment pointed to by `CpuState::machine_ptr`.
struct A64RuntimeEnv {
  A64SysRegBank* sysregs = nullptr;
  A64Mmu* mmu = nullptr;
  SoftTlb* tlb = nullptr;
  AddressSpace* bus = nullptr;
  std::mutex* mmio_amo_mutex = nullptr;
  ExecStats* stats = nullptr;
  const std::atomic<bool>* stop_requested = nullptr;

  bool wfi_requested = false;
  bool retired_eret = false;
  WatchpointHit gdb_watch_info{};

  // Optional PSCI/HVC/SMC handler (`return true` if handled directly by board/test
  // without trapping to EL1; e.g., Project 3 built-in PSCI 1.1 or Project 2 tests).
  std::function<bool(CpuState&, uint32_t imm16, bool is_smc)> psci_handler;

  // Engine / SMP coherency hooks wired from `Machine` and `SmpCoordinator`.
  std::function<void()> on_flush_vaddr_cache;
  std::function<void()> on_flush_non_global_vaddr;
  std::function<void()> on_flush_low_half_vaddr;
  std::function<void(bool user_only, bool fp_only)> on_flush_spec_vaddr;
  std::function<void(uint64_t vaddr, uint8_t inv_page_shift, bool asid_scoped)> on_flush_vaddr_page;
  std::function<void(uint8_t priv_bank)> on_priv_change;
  std::function<void(uint64_t paddr)> on_code_page_write;
  std::function<void()> on_drain_smc;
  // Cross-CPU inner-shareable broadcast hooks for SMP `TLBI *IS` (`scope`:
  // 0 = all paged, 1 = non-global/ASID, 2 = single VA) and `IC IALLUIS`.
  std::function<void(uint8_t scope, uint64_t vaddr, bool asid_scoped)> on_broadcast_tlb_flush;
  std::function<void()> on_broadcast_icache_flush;
};

// Table of C-ABI helper function pointers consumed by `A64Translator` and
// `JitBackend` (`SlowPathHelpers()`).
struct A64HelperTable {
  HelperFn load_slow = nullptr;
  HelperFn store_slow = nullptr;
  HelperFn dc_zva = nullptr;
  HelperFn load_special = nullptr;
  HelperFn store_special = nullptr;
  HelperFn load_vec = nullptr;
  HelperFn store_vec = nullptr;
  HelperFn load_excl = nullptr;
  HelperFn store_excl = nullptr;
  HelperFn lse_atomic = nullptr;
  HelperFn mrs = nullptr;
  HelperFn msr = nullptr;
  HelperFn msr_pstate_imm = nullptr;
  HelperFn sys_op = nullptr;
  HelperFn svc_hvc_smc = nullptr;
  HelperFn eret = nullptr;
  HelperFn wfi = nullptr;
  HelperFn trap = nullptr;
  HelperFn crc32 = nullptr;
  HelperFn fp_exec = nullptr;
  HelperFn simd_exec = nullptr;

  constexpr JitSlowPathHelpers SlowPathHelpers() const noexcept {
    return JitSlowPathHelpers{load_slow, store_slow, dc_zva};
  }
};

// Returns the default AArch64 C-ABI helper table.
A64HelperTable MakeDefaultA64Helpers() noexcept;

// Direct C-ABI helper declarations (usable from `IrRuntimeHooks` and tests).
uint64_t HelperA64LoadSlow(CpuState* cpu, uint64_t vaddr, uint64_t mem_arg, uint64_t pc,
                           uint64_t unused) noexcept;
uint64_t HelperA64StoreSlow(CpuState* cpu, uint64_t vaddr, uint64_t val, uint64_t mem_arg,
                            uint64_t pc) noexcept;
uint64_t HelperA64DcZva(CpuState* cpu, uint64_t vaddr, uint64_t insns, uint64_t pc,
                        uint64_t unused) noexcept;
uint64_t HelperA64LoadSpecial(CpuState* cpu, uint64_t vaddr, uint64_t mem_arg, uint64_t flags,
                              uint64_t pc) noexcept;
uint64_t HelperA64StoreSpecial(CpuState* cpu, uint64_t vaddr, uint64_t val, uint64_t mem_arg_flags,
                               uint64_t pc) noexcept;
uint64_t HelperA64LoadVec(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                          uint64_t flags) noexcept;
uint64_t HelperA64StoreVec(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t flags) noexcept;
uint64_t HelperA64LoadExcl(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t unused) noexcept;
uint64_t HelperA64StoreExcl(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                            uint64_t unused) noexcept;
uint64_t HelperA64LseAtomic(CpuState* cpu, uint64_t vaddr, uint64_t insn, uint64_t pc,
                            uint64_t insns) noexcept;
uint64_t HelperA64Mrs(CpuState* cpu, uint64_t sysreg_key, uint64_t rd_and_insns, uint64_t pc,
                      uint64_t unused) noexcept;
uint64_t HelperA64Msr(CpuState* cpu, uint64_t sysreg_key, uint64_t val, uint64_t insns,
                      uint64_t pc) noexcept;
uint64_t HelperA64MsrPstateImm(CpuState* cpu, uint64_t packed_op, uint64_t insns, uint64_t pc,
                               uint64_t unused) noexcept;
uint64_t HelperA64Sys(CpuState* cpu, uint64_t sys_key, uint64_t val, uint64_t insns,
                      uint64_t pc) noexcept;
uint64_t HelperA64SvcHvcSmc(CpuState* cpu, uint64_t kind_and_imm16, uint64_t insns, uint64_t pc,
                            uint64_t unused) noexcept;
uint64_t HelperA64Eret(CpuState* cpu, uint64_t insns, uint64_t pc, uint64_t unused1,
                       uint64_t unused2) noexcept;
uint64_t HelperA64Wfi(CpuState* cpu, uint64_t next_pc, uint64_t insns, uint64_t unused1,
                      uint64_t unused2) noexcept;
uint64_t HelperA64Trap(CpuState* cpu, uint64_t esr, uint64_t far, uint64_t insns,
                       uint64_t pc) noexcept;
uint64_t HelperA64Crc32(CpuState* cpu, uint64_t acc, uint64_t data, uint64_t bytes_and_c,
                        uint64_t unused) noexcept;

}  // namespace prism
