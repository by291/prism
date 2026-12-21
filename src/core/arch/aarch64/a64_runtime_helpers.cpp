// =============================================================================
// core/arch/aarch64/a64_runtime_helpers.cpp — AArch64 C-ABI Runtime Helpers
// =============================================================================

#include "core/arch/aarch64/a64_runtime_helpers.hpp"

#include <array>
#include <cstdint>
#include <cstring>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_fp_helpers.hpp"
#include "core/arch/aarch64/a64_simd_helpers.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/mmu/address_space.hpp"

namespace prism {
namespace {

A64RuntimeEnv* EnvOf(CpuState* cpu) noexcept {
  return (cpu != nullptr) ? static_cast<A64RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

void RecordTrapOrWatchExit(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

void ApplySysRegChanges(CpuState* cpu, A64RuntimeEnv* env, uint32_t change_flags) noexcept {
  if (change_flags == a64_sysreg_change::kNone) {
    return;
  }

  if ((change_flags & a64_sysreg_change::kTlbFlushAll) != 0U) {
    env->mmu->FlushPagedTlb();
    if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
  } else if ((change_flags & a64_sysreg_change::kTlbFlushNonGlobal) != 0U) {
    env->mmu->FlushNonGlobalTlb();
    if (env->on_flush_non_global_vaddr) {
      env->on_flush_non_global_vaddr();
    }
  } else if ((change_flags & a64_sysreg_change::kTlbFlushTtbr0) != 0U) {
    env->mmu->FlushTtbr0Tlb();
    if (env->on_flush_low_half_vaddr) {
      env->on_flush_low_half_vaddr();
    } else if (env->on_flush_non_global_vaddr) {
      env->on_flush_non_global_vaddr();
    }
  }

  if ((change_flags & a64_sysreg_change::kTlbBankSwitch) != 0U) {
    env->mmu->SyncActiveTlb(*cpu, *env->sysregs);
    cpu->exec_budget = 0;
  }

  if ((change_flags & a64_sysreg_change::kSpecFlagsChanged) != 0U) {
    if (env->on_flush_spec_vaddr) {
      env->on_flush_spec_vaddr(/*user_only=*/false, /*fp_only=*/false);
    } else if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
  } else if ((change_flags & a64_sysreg_change::kSpecFlagsChangedUser) != 0U) {
    // Only EL0 specialization flags changed (e.g., `CPACR_EL1.FPEN` toggling
    // `0b01 <-> 0b11` during Linux lazy FP context switch). Clear only EL0's
    // virtual lookup table without unchaining or breaking the active EL1 slice.
    if (env->on_flush_spec_vaddr) {
      env->on_flush_spec_vaddr(/*user_only=*/true, /*fp_only=*/false);
    } else if (env->on_flush_non_global_vaddr) {
      env->on_flush_non_global_vaddr();
    }
  }

  if ((change_flags & a64_sysreg_change::kDebug) != 0U) {
    // Debug sysreg updates (`MDSCR_EL1`, `OSLAR_EL1`, `OSDLR_EL1`,
    // `DBGBVR/BCR`, `DBGWVR/WCR`) can arm/disarm watchpoints in both paged
    // and MMU-off (`TlbBank::BARE`) modes and toggle single-step pages.
    if (env->mmu != nullptr) {
      env->mmu->FlushAllTlb();
    }
    if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
  }

  if ((change_flags & (a64_sysreg_change::kTimerChanged | a64_sysreg_change::kIrqStateChanged)) !=
      0U) {
    cpu->exec_budget = 0;
  }
}

}  // namespace

A64HelperTable MakeDefaultA64Helpers() noexcept {
  A64HelperTable t{};
  t.load_slow = &HelperA64LoadSlow;
  t.store_slow = &HelperA64StoreSlow;
  t.dc_zva = &HelperA64DcZva;
  t.load_special = &HelperA64LoadSpecial;
  t.store_special = &HelperA64StoreSpecial;
  t.load_vec = &HelperA64LoadVec;
  t.store_vec = &HelperA64StoreVec;
  t.load_excl = &HelperA64LoadExcl;
  t.store_excl = &HelperA64StoreExcl;
  t.lse_atomic = &HelperA64LseAtomic;
  t.mrs = &HelperA64Mrs;
  t.msr = &HelperA64Msr;
  t.msr_pstate_imm = &HelperA64MsrPstateImm;
  t.sys_op = &HelperA64Sys;
  t.svc_hvc_smc = &HelperA64SvcHvcSmc;
  t.eret = &HelperA64Eret;
  t.wfi = &HelperA64Wfi;
  t.trap = &HelperA64Trap;
  t.crc32 = &HelperA64Crc32;
  t.fp_exec = &HelperA64FpExec;
  t.simd_exec = &HelperA64SimdExec;
  return t;
}

uint64_t HelperA64LoadSlow(CpuState* cpu, uint64_t vaddr, uint64_t mem_arg, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const MemWidth width = UnpackMemWidth(mem_arg);
  const uint16_t insns = UnpackMemInsns(mem_arg);
  uint64_t val = 0ULL;
  if (!env->mmu->Load(*cpu, *env->sysregs, vaddr, width, val, /*unprivileged=*/false,
                      /*require_aligned=*/false, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  return val;
}

uint64_t HelperA64StoreSlow(CpuState* cpu, uint64_t vaddr, uint64_t val, uint64_t mem_arg,
                            uint64_t pc) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const MemWidth width = UnpackMemWidth(mem_arg);
  const uint16_t insns = UnpackMemInsns(mem_arg);
  if (!env->mmu->Store(*cpu, *env->sysregs, vaddr, width, val, /*unprivileged=*/false,
                       /*require_aligned=*/false, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

uint64_t HelperA64DcZva(CpuState* cpu, uint64_t vaddr, uint64_t insns, uint64_t pc,
                        uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (!env->mmu->DcZva(*cpu, *env->sysregs, vaddr, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
  }
  return 0ULL;
}

uint64_t HelperA64LoadSpecial(CpuState* cpu, uint64_t vaddr, uint64_t mem_arg, uint64_t flags,
                              uint64_t pc) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const MemWidth width = UnpackMemWidth(mem_arg);
  const uint16_t insns = UnpackMemInsns(mem_arg);
  const bool unprivileged = (flags & 1ULL) != 0ULL;
  const bool require_aligned = (flags & 2ULL) != 0ULL;

  uint64_t val = 0ULL;
  if (!env->mmu->Load(*cpu, *env->sysregs, vaddr, width, val, unprivileged, require_aligned,
                      &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  return val;
}

uint64_t HelperA64StoreSpecial(CpuState* cpu, uint64_t vaddr, uint64_t val, uint64_t mem_arg_flags,
                               uint64_t pc) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const MemWidth width = UnpackMemWidth(mem_arg_flags & 0xFFFF'FFFFULL);
  const uint16_t insns = UnpackMemInsns(mem_arg_flags & 0xFFFF'FFFFULL);
  const uint64_t flags = mem_arg_flags >> 32;
  const bool unprivileged = (flags & 1ULL) != 0ULL;
  const bool require_aligned = (flags & 2ULL) != 0ULL;

  if (!env->mmu->Store(*cpu, *env->sysregs, vaddr, width, val, unprivileged, require_aligned,
                       &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

uint64_t HelperA64LoadVec(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                          uint64_t flags) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  // `packed`: bits [4:0] = rt, bits [12:8] = bytes (1,2,4,8,16), bits [31:16] = insns.
  const uint8_t rt = static_cast<uint8_t>(packed & 0x1FULL);
  const size_t bytes = static_cast<size_t>((packed >> 8) & 0x1FULL);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const bool require_aligned = (flags & 2ULL) != 0ULL;

  std::array<uint8_t, 16> buf{};
  if (!env->mmu->LoadBytes(*cpu, *env->sysregs, vaddr, buf.data(), bytes, require_aligned,
                           &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;
  std::memcpy(&lo, buf.data(), 8U);
  std::memcpy(&hi, buf.data() + 8U, 8U);
  cpu->vreg_lo[rt] = lo;
  cpu->vreg_hi[rt] = hi;
  return 0ULL;
}

uint64_t HelperA64StoreVec(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t flags) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint8_t rt = static_cast<uint8_t>(packed & 0x1FULL);
  const size_t bytes = static_cast<size_t>((packed >> 8) & 0x1FULL);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const bool require_aligned = (flags & 2ULL) != 0ULL;

  std::array<uint8_t, 16> buf{};
  std::memcpy(buf.data(), &cpu->vreg_lo[rt], 8U);
  std::memcpy(buf.data() + 8U, &cpu->vreg_hi[rt], 8U);
  if (!env->mmu->StoreBytes(*cpu, *env->sysregs, vaddr, buf.data(), bytes, require_aligned,
                            &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
  }
  return 0ULL;
}

uint64_t HelperA64LoadExcl(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  // `packed`: [4:0] = rt, [9:5] = rt2, [14:10] = size (1,2,4,8,16), [15] = is_pair, [31:16] =
  // insns.
  const uint8_t rt = static_cast<uint8_t>(packed & 0x1FULL);
  const uint8_t rt2 = static_cast<uint8_t>((packed >> 5) & 0x1FULL);
  const uint8_t size = static_cast<uint8_t>((packed >> 10) & 0x1FULL);
  const bool is_pair = ((packed >> 15) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);

  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;
  if (!env->mmu->LoadExclusive(*cpu, *env->sysregs, vaddr, size, lo, hi, env->mmio_amo_mutex,
                               &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  if (is_pair) {
    if (size == 8U) {
      // 32-bit pair (`LDXP Wt, Wt2`): split 64-bit load into two 32-bit regs.
      if (rt < 31U) {
        cpu->gpr[rt] = static_cast<uint32_t>(lo);
      }
      if (rt2 < 31U) {
        cpu->gpr[rt2] = static_cast<uint32_t>(lo >> 32);
      }
    } else {
      if (rt < 31U) {
        cpu->gpr[rt] = lo;
      }
      if (rt2 < 31U) {
        cpu->gpr[rt2] = hi;
      }
    }
  } else if (rt < 31U) {
    cpu->gpr[rt] = lo;
  }
  return 0ULL;
}

uint64_t HelperA64StoreExcl(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                            uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  // `packed`: [4:0] = rt, [9:5] = rt2, [14:10] = rs, [19:15] = size, [20] = is_pair, [36:21] =
  // insns.
  const uint8_t rt = static_cast<uint8_t>(packed & 0x1FULL);
  const uint8_t rt2 = static_cast<uint8_t>((packed >> 5) & 0x1FULL);
  const uint8_t rs = static_cast<uint8_t>((packed >> 10) & 0x1FULL);
  const uint8_t size = static_cast<uint8_t>((packed >> 15) & 0x1FULL);
  const bool is_pair = ((packed >> 20) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 21) & 0xFFFFULL);

  uint64_t lo = (rt < 31U) ? cpu->gpr[rt] : 0ULL;
  uint64_t hi = (rt2 < 31U) ? cpu->gpr[rt2] : 0ULL;
  if (is_pair && size == 8U) {
    lo = (lo & 0xFFFF'FFFFULL) | ((hi & 0xFFFF'FFFFULL) << 32);
    hi = 0ULL;
  }

  uint64_t status = 1ULL;
  if (!env->mmu->StoreExclusive(*cpu, *env->sysregs, vaddr, size, lo, hi, status,
                                env->mmio_amo_mutex, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  if (rs < 31U) {
    cpu->gpr[rs] = status;
  }
  return 0ULL;
}

uint64_t HelperA64LseAtomic(CpuState* cpu, uint64_t vaddr, uint64_t raw_insn, uint64_t pc,
                            uint64_t insns) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint32_t insn = static_cast<uint32_t>(raw_insn);
  const uint8_t rt = static_cast<uint8_t>(insn & 0x1FU);
  const uint8_t rs = static_cast<uint8_t>((insn >> 16) & 0x1FU);

  // Distinguish `CAS`/`CASP` (`bits [29:24] == 001000`, so `bit 28 == 0`;
  // `CASP` has `bit 23 == 0`, while `CAS` has `bit 23 == 1`) from
  // `LDADD`..`SWP` (`bits [29:24] == 111000`, so `bit 28 == 1`).
  if (((insn >> 28) & 1U) == 0U) {
    const bool is_casp = ((insn >> 23) & 1U) == 0U;
    if (is_casp) {
      // `CASP Ws, W(s+1), Wt, W(t+1), [Xn]` (`bit 30 == 0` -> 8B) or 64-bit (`bit 30 == 1` -> 16B).
      const bool is_64 = ((insn >> 30) & 1U) != 0U;
      const uint8_t size = is_64 ? 16U : 8U;
      const uint8_t rs2 = static_cast<uint8_t>((rs + 1U) & 0x1FU);
      const uint8_t rt2 = static_cast<uint8_t>((rt + 1U) & 0x1FU);
      uint64_t exp_lo = (rs < 31U) ? cpu->gpr[rs] : 0ULL;
      uint64_t exp_hi = (rs2 < 31U) ? cpu->gpr[rs2] : 0ULL;
      uint64_t des_lo = (rt < 31U) ? cpu->gpr[rt] : 0ULL;
      uint64_t des_hi = (rt2 < 31U) ? cpu->gpr[rt2] : 0ULL;
      if (!is_64) {
        exp_lo = (exp_lo & 0xFFFF'FFFFULL) | ((exp_hi & 0xFFFF'FFFFULL) << 32);
        des_lo = (des_lo & 0xFFFF'FFFFULL) | ((des_hi & 0xFFFF'FFFFULL) << 32);
        exp_hi = 0ULL;
        des_hi = 0ULL;
      }

      uint64_t old_lo = 0ULL;
      uint64_t old_hi = 0ULL;
      if (!env->mmu->AtomicLseCas(*cpu, *env->sysregs, vaddr, size, exp_lo, exp_hi, des_lo, des_hi,
                                  old_lo, old_hi, env->mmio_amo_mutex, &env->gdb_watch_info)) {
        RecordTrapOrWatchExit(cpu, pc, insns);
        return 0ULL;
      }
      if (!is_64) {
        if (rs < 31U) {
          cpu->gpr[rs] = static_cast<uint32_t>(old_lo);
        }
        if (rs2 < 31U) {
          cpu->gpr[rs2] = static_cast<uint32_t>(old_lo >> 32);
        }
      } else {
        if (rs < 31U) {
          cpu->gpr[rs] = old_lo;
        }
        if (rs2 < 31U) {
          cpu->gpr[rs2] = old_hi;
        }
      }
      return 0ULL;
    }

    // `CAS{B,H,,}` (`size = 1 << ((insn >> 30) & 3)`).
    const uint8_t size = static_cast<uint8_t>(1U << ((insn >> 30) & 3U));
    const uint64_t exp = (rs < 31U) ? cpu->gpr[rs] : 0ULL;
    const uint64_t des = (rt < 31U) ? cpu->gpr[rt] : 0ULL;
    uint64_t old_lo = 0ULL;
    uint64_t old_hi = 0ULL;
    if (!env->mmu->AtomicLseCas(*cpu, *env->sysregs, vaddr, size, exp, 0ULL, des, 0ULL, old_lo,
                                old_hi, env->mmio_amo_mutex, &env->gdb_watch_info)) {
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }
    if (rs < 31U) {
      cpu->gpr[rs] = old_lo;
    }
    return 0ULL;
  }

  // `LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN`/`SWP`.
  const uint8_t size = static_cast<uint8_t>(1U << ((insn >> 30) & 3U));
  const uint8_t opc = static_cast<uint8_t>((insn >> 12) & 0x7U);
  const bool is_swp = ((insn >> 15) & 1U) != 0U;
  const A64LseOp op = is_swp ? A64LseOp::SWP : static_cast<A64LseOp>(opc);
  const uint64_t operand = (rs < 31U) ? cpu->gpr[rs] : 0ULL;

  uint64_t old_val = 0ULL;
  if (!env->mmu->AtomicLseRmw(*cpu, *env->sysregs, vaddr, size, op, operand, old_val,
                              env->mmio_amo_mutex, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  if (rt < 31U) {
    cpu->gpr[rt] = old_val;
  }
  return 0ULL;
}

uint64_t HelperA64Mrs(CpuState* cpu, uint64_t sysreg_key, uint64_t rd_and_insns, uint64_t pc,
                      uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint16_t key = static_cast<uint16_t>(sysreg_key & 0xFFFFULL);
  const uint8_t rd = static_cast<uint8_t>(rd_and_insns & 0x1FULL);
  const uint16_t insns = static_cast<uint16_t>((rd_and_insns >> 16) & 0xFFFFULL);

  // Accessing `FPCR`/`FPSR` while FP/ASIMD is disabled traps with `FP_ASIMD_ACCESS`.
  if (key == a64_sysreg::kFpcr || key == a64_sysreg::kFpsr) {
    if (!a64::IsFpAsimdEnabled(env->sysregs->CpacrEl1(), a64::CurrentEl(A64Pstate(*cpu)))) {
      cpu->trap_pending = true;
      cpu->pending_trap = MakeA64SyncTrap(A64Ec::FP_ASIMD_ACCESS, 0x01E0'0000U);
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }
  }

  uint64_t val = 0ULL;
  if (!env->sysregs->Read(key, *cpu, val)) {
    cpu->trap_pending = true;
    cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  if (rd < 31U) {
    cpu->gpr[rd] = val;
  }
  return 0ULL;
}

uint64_t HelperA64Msr(CpuState* cpu, uint64_t sysreg_key, uint64_t val, uint64_t insns,
                      uint64_t pc) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint16_t key = static_cast<uint16_t>(sysreg_key & 0xFFFFULL);
  if (key == a64_sysreg::kFpcr || key == a64_sysreg::kFpsr) {
    if (!a64::IsFpAsimdEnabled(env->sysregs->CpacrEl1(), a64::CurrentEl(A64Pstate(*cpu)))) {
      cpu->trap_pending = true;
      cpu->pending_trap = MakeA64SyncTrap(A64Ec::FP_ASIMD_ACCESS, 0x01E0'0000U);
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }
  }

  const A64SysRegWriteResult res = env->sysregs->Write(key, *cpu, val);
  if (!res.ok) {
    cpu->trap_pending = true;
    cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  ApplySysRegChanges(cpu, env, res.change_flags);
  return 0ULL;
}

uint64_t HelperA64MsrPstateImm(CpuState* cpu, uint64_t packed_op, uint64_t insns, uint64_t pc,
                               uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint8_t op1 = static_cast<uint8_t>((packed_op >> 8) & 7U);
  const uint8_t crm = static_cast<uint8_t>((packed_op >> 4) & 15U);
  const uint8_t op2 = static_cast<uint8_t>(packed_op & 7U);
  const uint8_t el = a64::CurrentEl(A64Pstate(*cpu));

  if (el == 0U) {
    cpu->trap_pending = true;
    cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  if (op1 == 0U && op2 == 5U) {
    // `MSR SPSel, #imm`
    const A64SysRegWriteResult res = env->sysregs->Write(a64_sysreg::kSpSel, *cpu, crm & 1U);
    ApplySysRegChanges(cpu, env, res.change_flags);
    return 0ULL;
  }
  if (op1 == 0U && op2 == 4U) {
    // `MSR PAN, #imm`
    const uint64_t pan_val = ((crm & 1U) != 0U) ? a64::kPstatePan : 0ULL;
    const A64SysRegWriteResult res = env->sysregs->Write(a64_sysreg::kPan, *cpu, pan_val);
    ApplySysRegChanges(cpu, env, res.change_flags);
    return 0ULL;
  }
  if (op1 == 3U && op2 == 6U) {
    // `MSR DAIFSet, #imm`
    A64Pstate(*cpu) |= (static_cast<uint64_t>(crm & 0xFU) << 6);
    return 0ULL;
  }
  if (op1 == 3U && op2 == 7U) {
    // `MSR DAIFClr, #imm`
    A64Pstate(*cpu) &= ~(static_cast<uint64_t>(crm & 0xFU) << 6);
    cpu->exec_budget = 0;  // Unmasking IRQs must exit slice promptly.
    return 0ULL;
  }

  cpu->trap_pending = true;
  cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
  RecordTrapOrWatchExit(cpu, pc, insns);
  return 0ULL;
}

uint64_t HelperA64Sys(CpuState* cpu, uint64_t sys_key, uint64_t val, uint64_t insns,
                      uint64_t pc) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }

  const uint8_t op0 = static_cast<uint8_t>((sys_key >> 14) & 3U);
  const uint8_t op1 = static_cast<uint8_t>((sys_key >> 11) & 7U);
  const uint8_t crn = static_cast<uint8_t>((sys_key >> 7) & 15U);
  const uint8_t crm = static_cast<uint8_t>((sys_key >> 3) & 15U);
  const uint8_t op2 = static_cast<uint8_t>(sys_key & 7U);
  const uint8_t el = a64::CurrentEl(A64Pstate(*cpu));

  // `CLREX` (`op0=0, op1=3, CRn=3, CRm=*, op2=2`): clear local exclusive monitor.
  if (op0 == 0U && op1 == 3U && crn == 3U && op2 == 2U) {
    env->mmu->ClearExclusive(*cpu);
    return 0ULL;
  }

  // `DC ZVA` (`op1=3, CRn=7, CRm=4, op2=1`).
  if (op1 == 3U && crn == 7U && crm == 4U && op2 == 1U) {
    if (el == 0U && (env->sysregs->SctlrEl1() & a64::kSctlrDze) == 0ULL) {
      cpu->trap_pending = true;
      cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }
    if (!env->mmu->DcZva(*cpu, *env->sysregs, val, &env->gdb_watch_info)) {
      RecordTrapOrWatchExit(cpu, pc, insns);
    }
    return 0ULL;
  }

  // `IC IVAU` (`op1=3, CRn=7, CRm=5, op2=1`): like RV64 `FENCE.I`, every store
  // to a compiled code page already triggered per-page SMC invalidation via
  // `BroadcastCodePageWrite`, so draining pending SMC guarantees coherence
  // without wiping the JIT code cache.
  if (op1 == 3U && crn == 7U && crm == 5U && op2 == 1U) {
    if (el == 0U && (env->sysregs->SctlrEl1() & a64::kSctlrUci) == 0ULL) {
      cpu->trap_pending = true;
      cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (env->on_drain_smc) {
      env->on_drain_smc();
    }
    cpu->exec_budget = 0;
    return 0ULL;
  }

  // `DC CVAC`/`CVAU`/`CIVAC`/`CVAP` at `op1=3, CRn=7`: coherent no-op (gated by `UCI` at EL0).
  if (op1 == 3U && crn == 7U && (crm == 10U || crm == 11U || crm == 12U || crm == 14U)) {
    if (el == 0U && (env->sysregs->SctlrEl1() & a64::kSctlrUci) == 0ULL) {
      cpu->trap_pending = true;
      cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
      RecordTrapOrWatchExit(cpu, pc, insns);
    }
    return 0ULL;
  }

  // Remaining `SYS` ops (`IC IALLU`, `DC ISW/CSW/CISW/IVAC`, `AT`, `TLBI`) require EL1.
  if (el == 0U) {
    cpu->trap_pending = true;
    cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  // `IC IALLU` (`CRm=5`) / `IC IALLUIS` (`CRm=1`, inner-shareable SMP broadcast).
  // All writes to marked code pages (CPU stores & DMA) already invalidate the
  // affected physical pages in `SharedTbStore` and enqueue sibling SMC drains,
  // so `IC IALLU*` only drains pending SMC notifications without wiping the
  // shared JIT code cache.
  if (op1 == 0U && crn == 7U && (crm == 1U || crm == 5U) && op2 == 0U) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (env->on_drain_smc) {
      env->on_drain_smc();
    }
    if (crm == 1U && env->on_broadcast_icache_flush) {
      env->on_broadcast_icache_flush();
    }
    cpu->exec_budget = 0;
    return 0ULL;
  }

  // `DC IVAC`/`ISW`/`CSW`/`CISW` (`op1=0, CRn=7, CRm={6,10,14}`): coherent no-op.
  if (op1 == 0U && crn == 7U && (crm == 6U || crm == 10U || crm == 14U)) {
    return 0ULL;
  }

  // `AT S1E1R/W`, `AT S1E0R/W` (`op1=0, CRn=7, CRm=8, op2=0..3`).
  if (op1 == 0U && crn == 7U && crm == 8U && op2 <= 3U) {
    const bool is_write = (op2 & 1U) != 0U;
    const bool el0_stage1 = (op2 >= 2U);
    env->mmu->ExecuteAt(*cpu, *env->sysregs, val, is_write, el0_stage1);
    return 0ULL;
  }

  // `TLBI` (`op1=0, CRn=8, CRm={3=IS broadcast, 7=local}`).
  if (op1 == 0U && crn == 8U && (crm == 3U || crm == 7U)) {
    const bool is_inner_shareable = (crm == 3U);
    uint8_t bcast_scope = 0U;
    Addr bcast_va = 0ULL;
    bool bcast_asid = false;

    switch (op2) {
      case 0U:  // VMALLE1 / VMALLE1IS
        env->mmu->FlushPagedTlb();
        if (env->on_flush_vaddr_cache) {
          env->on_flush_vaddr_cache();
        }
        bcast_scope = 0U;
        break;
      case 2U:  // ASIDE1 / ASIDE1IS
        env->mmu->FlushNonGlobalTlb();
        if (env->on_flush_non_global_vaddr) {
          env->on_flush_non_global_vaddr();
        }
        bcast_scope = 1U;
        break;
      case 1U:  // VAE1 / VAE1IS
      case 3U:  // VAAE1 / VAAE1IS
      case 5U:  // VALE1 / VALE1IS
      case 7U:  // VAALE1 / VAALE1IS
      {
        // `Xt[43:0]` holds `VA[55:12]`; sign-extend bit 55 across `[63:56]`.
        const Addr va = a64::StripTbiTag((val & 0x0000'0FFF'FFFF'FFFFULL) << 12);
        const bool wide_or_full = env->mmu->FlushVaddrTlb(va, *env->sysregs);
        const uint8_t inv_page_shift =
            wide_or_full ? uint8_t{16U} : static_cast<uint8_t>(kPageShift);
        const bool asid_scoped = (op2 == 1U || op2 == 5U);
        if (env->on_flush_vaddr_page) {
          env->on_flush_vaddr_page(va, inv_page_shift, asid_scoped);
        }
        bcast_scope = 2U;
        bcast_va = va;
        bcast_asid = asid_scoped;
        break;
      }
      default:
        env->mmu->FlushPagedTlb();
        if (env->on_flush_vaddr_cache) {
          env->on_flush_vaddr_cache();
        }
        bcast_scope = 0U;
        break;
    }

    if (is_inner_shareable && env->on_broadcast_tlb_flush) {
      env->on_broadcast_tlb_flush(bcast_scope, bcast_va, bcast_asid);
    }
    cpu->exec_budget = 0;
    return 0ULL;
  }

  // Unrecognized `SYS` encoding -> trap as `UNKNOWN`.
  cpu->trap_pending = true;
  cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
  RecordTrapOrWatchExit(cpu, pc, insns);
  return 0ULL;
}

uint64_t HelperA64SvcHvcSmc(CpuState* cpu, uint64_t kind_and_imm16, uint64_t insns, uint64_t pc,
                            uint64_t /*unused*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  const uint32_t kind = static_cast<uint32_t>((kind_and_imm16 >> 16) & 3ULL);
  const uint32_t imm16 = static_cast<uint32_t>(kind_and_imm16 & 0xFFFFULL);

  if (kind == 0U) {
    // `SVC #imm16`: preferred return address in `ELR_EL1` is `pc + 4`.
    cpu->trap_pending = true;
    cpu->pending_trap = MakeA64SyncTrap(A64Ec::SVC_A64, imm16);
    RecordTrapOrWatchExit(cpu, pc + 4ULL, insns + 1ULL);
    return 0ULL;
  }

  // `HVC` (`kind == 1`) / `SMC` (`kind == 2`): offer to built-in PSCI handler.
  if (env != nullptr && env->psci_handler) {
    const bool is_smc = (kind == 2U);
    if (env->psci_handler(*cpu, imm16, is_smc)) {
      cpu->pc = pc + 4ULL;
      cpu->next_pc = pc + 4ULL;
      cpu->exec_budget = 0;
      return 0ULL;
    }
  }

  cpu->trap_pending = true;
  cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
  RecordTrapOrWatchExit(cpu, pc, insns);
  return 0ULL;
}

uint64_t HelperA64Eret(CpuState* cpu, uint64_t insns, uint64_t pc, uint64_t /*unused1*/,
                       uint64_t /*unused2*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }

  if (a64::CurrentEl(A64Pstate(*cpu)) == 0U) {
    cpu->trap_pending = true;
    cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  const bool changed = ExecuteA64Eret(*cpu, *env->sysregs);
  env->retired_eret = true;
  env->mmu->SyncActiveTlb(*cpu, *env->sysregs);
  if (changed && env->on_priv_change) {
    const uint8_t bank = (a64::CurrentEl(A64Pstate(*cpu)) == 0U) ? 0U : 1U;
    env->on_priv_change(bank);
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperA64Wfi(CpuState* cpu, uint64_t next_pc, uint64_t /*insns*/, uint64_t /*unused1*/,
                      uint64_t /*unused2*/) noexcept {
  A64RuntimeEnv* env = EnvOf(cpu);
  if (env != nullptr) {
    env->wfi_requested = true;
  }
  cpu->pc = next_pc;
  cpu->next_pc = next_pc;
  cpu->exec_budget = 0;
  return 0ULL;
}

uint64_t HelperA64Trap(CpuState* cpu, uint64_t esr, uint64_t far, uint64_t insns,
                       uint64_t pc) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = TrapCause::RawException(esr, far);
  RecordTrapOrWatchExit(cpu, pc, insns);
  return 0ULL;
}

uint64_t HelperA64Crc32(CpuState* /*cpu*/, uint64_t acc, uint64_t data, uint64_t bytes_and_c,
                        uint64_t /*unused*/) noexcept {
  const uint8_t bytes = static_cast<uint8_t>(bytes_and_c & 0xFULL);
  const bool castagnoli = ((bytes_and_c >> 4) & 1ULL) != 0ULL;
  return static_cast<uint64_t>(A64Crc32(static_cast<uint32_t>(acc), data, bytes, castagnoli));
}

}  // namespace prism
