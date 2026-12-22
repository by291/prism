#pragma once

// =============================================================================
// core/arch/x86_64/x86_runtime_internal.hpp — Shared x86_64 Runtime Internals
// =============================================================================
//
// Internal inline helpers shared by `x86_runtime_helpers.cpp`,
// `x86_mem_helpers.cpp`, and `x86_sys_helpers.cpp`:
//   - Environment lookup, trap/watchpoint exits, privilege bank computation,
//     and sysreg change propagation.
//   - Memory width mapping, partial GPR writes, I/O privilege checks, and
//     unsigned 128-by-64 division.
//   - Lazy `RFLAGS` / atomic flag commit and string index/address helpers.
// =============================================================================

#include <bit>
#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_trap.hpp"

namespace prism::x86_rt_detail {

inline constexpr size_t kRax = static_cast<size_t>(X86Gpr::RAX);
inline constexpr size_t kRcx = static_cast<size_t>(X86Gpr::RCX);
inline constexpr size_t kRdx = static_cast<size_t>(X86Gpr::RDX);
inline constexpr size_t kRbx = static_cast<size_t>(X86Gpr::RBX);
inline constexpr size_t kRsi = static_cast<size_t>(X86Gpr::RSI);
inline constexpr size_t kRdi = static_cast<size_t>(X86Gpr::RDI);

inline constexpr uint32_t kSegTypeExecutable = 0x0000'0800U;
inline constexpr uint32_t kSegTypeWritable = 0x0000'0200U;
inline constexpr uint32_t kSegTypeConforming = 0x0000'0400U;
inline constexpr uint32_t kSegTypeLdt = 0x0000'0200U;
inline constexpr uint32_t kSegTypeTss64Avail = 0x0000'0900U;

inline X86RuntimeEnv* EnvOf(CpuState* cpu) noexcept {
  return (cpu != nullptr) ? static_cast<X86RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

inline void RecordTrapOrWatchExit(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

inline void RaiseAndExit(CpuState* cpu, const TrapCause& trap, uint64_t pc,
                         uint64_t insns) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = trap;
  RecordTrapOrWatchExit(cpu, pc, insns);
}

// Mirrors `jit/backend/tb_types.hpp` (`kPrivBankUser = 0`, `kPrivBankSupervisor = 1`,
// `kPrivBankMachine = 2`) and `X86Cpu::ActivePrivBank` without crossing the Layer 0 DAG.
inline constexpr uint8_t kX86PrivBankUser = 0U;
inline constexpr uint8_t kX86PrivBankSupervisor = 1U;
inline constexpr uint8_t kX86PrivBankMachine = 2U;

inline uint8_t ComputeX86PrivBank(const X86SysRegBank& sysregs) noexcept {
  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    return kX86PrivBankMachine;
  }
  return (sysregs.Cpl() == 3U) ? kX86PrivBankUser : kX86PrivBankSupervisor;
}

inline void ApplySysRegChanges(CpuState* cpu, X86RuntimeEnv* env, uint32_t change_flags) noexcept {
  if (change_flags == x86_sysreg_change::kNone) {
    return;
  }

  if ((change_flags & x86_sysreg_change::kTlbFlushAll) != 0U) {
    // Include `TlbBank::BARE` when paging is disabled so relocating
    // `IA32_APIC_BASE` over DRAM in flat mode drops stale identity entries.
    if ((env->sysregs->Cr0() & kX86Cr0Pg) == 0ULL) {
      env->mmu->FlushAllTlb();
    } else {
      env->mmu->FlushPagedTlb();
    }
    if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
  } else if ((change_flags & x86_sysreg_change::kTlbFlushNonGlobal) != 0U) {
    env->mmu->FlushNonGlobalTlb();
    if (env->on_flush_non_global_vaddr) {
      env->on_flush_non_global_vaddr();
    }
  }

  if ((change_flags & x86_sysreg_change::kTlbBankSwitch) != 0U) {
    env->mmu->SyncActiveTlb(*cpu, *env->sysregs);
    if (env->on_priv_change) {
      env->on_priv_change(ComputeX86PrivBank(*env->sysregs));
    }
    cpu->exec_budget = 0;
  }

  if ((change_flags & x86_sysreg_change::kSpecFlagsChanged) != 0U) {
    if (env->on_flush_spec_vaddr) {
      env->on_flush_spec_vaddr(/*user_only=*/false, /*fp_only=*/false);
    } else if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
  }

  if ((change_flags & x86_sysreg_change::kDebugChanged) != 0U) {
    env->mmu->FlushAllTlb();
    if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
  }

  if ((change_flags & (x86_sysreg_change::kTimerChanged | x86_sysreg_change::kIrqStateChanged)) !=
      0U) {
    cpu->exec_budget = 0;
  }
}

constexpr bool WidthToMemWidth(uint8_t width, MemWidth& out) noexcept {
  switch (width) {
    case 1U:
      out = MemWidth::U8;
      return true;
    case 2U:
      out = MemWidth::U16;
      return true;
    case 4U:
      out = MemWidth::U32;
      return true;
    case 8U:
      out = MemWidth::U64;
      return true;
    default:
      return false;
  }
}

// Writes `val` to a GPR following x86_64 partial-register rules: 1/2-byte
// writes preserve upper bytes, 4-byte writes zero-extend to 64 bits.
inline void WriteSizedGpr(uint64_t& reg, uint8_t width, uint64_t val) noexcept {
  switch (width) {
    case 1U:
      reg = (reg & ~0xFFULL) | (val & 0xFFULL);
      break;
    case 2U:
      reg = (reg & ~0xFFFFULL) | (val & 0xFFFFULL);
      break;
    case 4U:
      reg = val & 0xFFFF'FFFFULL;
      break;
    case 8U:
      reg = val;
      break;
    default:
      break;
  }
}

inline bool CheckIoPrivilege(CpuState* cpu, X86RuntimeEnv* env, uint64_t pc,
                             uint64_t insns) noexcept {
  const uint64_t iopl = (ReadMaterializedRflags(*cpu) & kX86RflagsIoplMask) >> kX86RflagsIoplShift;
  if (env->sysregs->Cpl() > iopl) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return false;
  }
  return true;
}

constexpr uint64_t FloatingBusRead(uint8_t width) noexcept {
  switch (width) {
    case 1U:
      return 0xFFULL;
    case 2U:
      return 0xFFFFULL;
    case 4U:
      return 0xFFFF'FFFFULL;
    default:
      return 0ULL;
  }
}

// Unsigned 128-by-64 division; caller must guarantee `d != 0 && hi < d`.
inline void DivModU128By64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t& q_out,
                           uint64_t& r_out) noexcept {
#if defined(__SIZEOF_INT128__)
  __extension__ using u128 = unsigned __int128;
  const u128 num = (static_cast<u128>(hi) << 64U) | static_cast<u128>(lo);
  q_out = static_cast<uint64_t>(num / d);
  r_out = static_cast<uint64_t>(num % d);
#else
  uint64_t rem = hi;
  uint64_t quot = 0ULL;
  for (int i = 63; i >= 0; --i) {
    const bool rem_msb = (rem >> 63) != 0ULL;
    rem = (rem << 1) | ((lo >> i) & 1ULL);
    if (rem_msb || rem >= d) {
      rem -= d;
      quot |= uint64_t{1} << i;
    }
  }
  q_out = quot;
  r_out = rem;
#endif
}

inline X86CcOp SelectCcOp(X86CcOp base8, uint8_t size) noexcept {
  const uint8_t off = (size == 1U) ? 0U : (size == 2U) ? 1U : (size == 4U) ? 2U : 3U;
  return static_cast<X86CcOp>(static_cast<uint8_t>(base8) + off);
}

inline void SetLazyCc(CpuState& cpu, X86CcOp op, uint64_t dst, uint64_t src,
                      uint64_t src2) noexcept {
  X86CcOpSlot(cpu) = static_cast<uint64_t>(op);
  X86CcDst(cpu) = dst;
  X86CcSrc(cpu) = src;
  X86CcSrc2(cpu) = src2;
}

// Materializes flags for 8/16-bit `ADC`/`SBB` (lazy `X86CcOp` carries 32/64-bit tags).
inline void SetSmallAdcSbbFlags(CpuState& cpu, uint8_t size, bool is_sub, uint64_t old_val,
                                uint64_t operand, bool carry_in, uint64_t new_val) noexcept {
  const unsigned bits = static_cast<unsigned>(size) * 8U;
  const uint64_t mask = WidthMask(size);
  const uint64_t sign_bit = uint64_t{1} << (bits - 1U);
  const uint64_t a = old_val & mask;
  const uint64_t b = operand & mask;
  const uint64_t d = new_val & mask;
  const uint64_t cin = carry_in ? 1ULL : 0ULL;

  const bool cf = is_sub ? ((a < b) || ((cin != 0ULL) && (a == b))) : ((a + b + cin) > mask);
  const bool af = (((a ^ b ^ d) & 0x10ULL) != 0ULL);
  const bool of = is_sub ? ((((a ^ b) & (a ^ d)) & sign_bit) != 0ULL)
                         : (((~(a ^ b) & (a ^ d)) & sign_bit) != 0ULL);
  const bool zf = (d == 0ULL);
  const bool sf = ((d & sign_bit) != 0ULL);
  const bool pf = ((std::popcount(static_cast<uint8_t>(d)) & 1) == 0);

  uint64_t rflags = MaterializeRflags(cpu) & ~kX86RflagsArithMask;
  if (cf) {
    rflags |= kX86RflagsCf;
  }
  if (pf) {
    rflags |= kX86RflagsPf;
  }
  if (af) {
    rflags |= kX86RflagsAf;
  }
  if (zf) {
    rflags |= kX86RflagsZf;
  }
  if (sf) {
    rflags |= kX86RflagsSf;
  }
  if (of) {
    rflags |= kX86RflagsOf;
  }
  X86Rflags(cpu) = rflags;
}

inline void UpdateAtomicRmwFlags(CpuState& cpu, uint8_t size, X86AtomicOp op, uint64_t old_val,
                                 uint64_t operand, bool carry_in, uint64_t new_val) noexcept {
  switch (op) {
    case X86AtomicOp::ADD:
    case X86AtomicOp::XADD:
      SetLazyCc(cpu, SelectCcOp(X86CcOp::ADD8, size), new_val, old_val, operand);
      break;
    case X86AtomicOp::SUB:
      SetLazyCc(cpu, SelectCcOp(X86CcOp::SUB8, size), new_val, old_val, operand);
      break;
    case X86AtomicOp::AND:
    case X86AtomicOp::OR:
    case X86AtomicOp::XOR:
      SetLazyCc(cpu, SelectCcOp(X86CcOp::LOGIC8, size), new_val, old_val, operand);
      break;
    case X86AtomicOp::INC: {
      const uint64_t prior_cf = ReadMaterializedRflags(cpu) & kX86RflagsCf;
      SetLazyCc(cpu, SelectCcOp(X86CcOp::INC8, size), new_val, old_val, prior_cf);
      break;
    }
    case X86AtomicOp::DEC: {
      const uint64_t prior_cf = ReadMaterializedRflags(cpu) & kX86RflagsCf;
      SetLazyCc(cpu, SelectCcOp(X86CcOp::DEC8, size), new_val, old_val, prior_cf);
      break;
    }
    case X86AtomicOp::NEG:
      SetLazyCc(cpu, SelectCcOp(X86CcOp::SUB8, size), new_val, 0ULL, old_val);
      break;
    case X86AtomicOp::ADC:
      if (size == 4U || size == 8U) {
        SetLazyCc(cpu, (size == 4U) ? X86CcOp::ADC32 : X86CcOp::ADC64, new_val, old_val,
                  carry_in ? 1ULL : 0ULL);
      } else {
        SetSmallAdcSbbFlags(cpu, size, false, old_val, operand, carry_in, new_val);
      }
      break;
    case X86AtomicOp::SBB:
      if (size == 4U || size == 8U) {
        SetLazyCc(cpu, (size == 4U) ? X86CcOp::SBB32 : X86CcOp::SBB64, new_val, old_val,
                  carry_in ? 1ULL : 0ULL);
      } else {
        SetSmallAdcSbbFlags(cpu, size, true, old_val, operand, carry_in, new_val);
      }
      break;
    case X86AtomicOp::BTS:
    case X86AtomicOp::BTR:
    case X86AtomicOp::BTC: {
      const unsigned bit =
          static_cast<unsigned>(operand & ((static_cast<uint64_t>(size) * 8U) - 1U));
      const bool old_bit = ((old_val >> bit) & 1ULL) != 0ULL;
      uint64_t rflags = MaterializeRflags(cpu) & ~kX86RflagsCf;
      if (old_bit) {
        rflags |= kX86RflagsCf;
      }
      X86Rflags(cpu) = rflags;
      break;
    }
    case X86AtomicOp::NOT:
    case X86AtomicOp::XCHG:
      break;
  }
}

inline uint64_t ReadIndexReg(const CpuState& cpu, size_t idx, uint8_t addr_size) noexcept {
  if (addr_size == 2U) {
    return cpu.gpr[idx] & 0xFFFFULL;
  }
  if (addr_size == 4U) {
    return cpu.gpr[idx] & 0xFFFF'FFFFULL;
  }
  return cpu.gpr[idx];
}

inline void WriteIndexReg(CpuState& cpu, size_t idx, uint64_t val, uint8_t addr_size) noexcept {
  if (addr_size == 2U) {
    // 16-bit string addressing updates CX/SI/DI while preserving bits [63:16].
    cpu.gpr[idx] = (cpu.gpr[idx] & ~0xFFFFULL) | (val & 0xFFFFULL);
  } else if (addr_size == 4U) {
    cpu.gpr[idx] = val & 0xFFFF'FFFFULL;
  } else {
    cpu.gpr[idx] = val;
  }
}

inline uint64_t StepAddr(uint64_t addr, int64_t step, uint8_t addr_size) noexcept {
  const uint64_t next = addr + static_cast<uint64_t>(step);
  if (addr_size == 2U) {
    return next & 0xFFFFULL;
  }
  if (addr_size == 4U) {
    return next & 0xFFFF'FFFFULL;
  }
  return next;
}

// Maximum number of consecutive `width`-byte forward steps from `idx` that do
// not wrap the `addr_size`-byte index register (`SI`/`ESI`/`RSI` or `DI`/`EDI`/`RDI`).
inline uint64_t MaxElemsBeforeIndexWrap(uint64_t idx, uint8_t width, uint8_t addr_size) noexcept {
  if (addr_size == 2U) {
    return (0x1'0000ULL - (idx & 0xFFFFULL)) / width;
  }
  if (addr_size == 4U) {
    return (0x1'0000'0000ULL - (idx & 0xFFFF'FFFFULL)) / width;
  }
  if (idx == 0ULL) {
    return (~uint64_t{0}) / width;
  }
  return (uint64_t{0} - idx) / width;
}

}  // namespace prism::x86_rt_detail
