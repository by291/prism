// =============================================================================
// core/arch/x86_64/x86_runtime_helpers.cpp — x86_64 C-ABI Runtime Helpers
// =============================================================================

#include "core/arch/x86_64/x86_runtime_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_simd_helpers.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/mmu/io_port_space.hpp"

namespace prism {
namespace {

constexpr size_t kRax = static_cast<size_t>(X86Gpr::RAX);
constexpr size_t kRcx = static_cast<size_t>(X86Gpr::RCX);
constexpr size_t kRdx = static_cast<size_t>(X86Gpr::RDX);
constexpr size_t kRbx = static_cast<size_t>(X86Gpr::RBX);
constexpr size_t kRsi = static_cast<size_t>(X86Gpr::RSI);
constexpr size_t kRdi = static_cast<size_t>(X86Gpr::RDI);

constexpr uint32_t kSegTypeExecutable = 0x0000'0800U;
constexpr uint32_t kSegTypeWritable = 0x0000'0200U;
constexpr uint32_t kSegTypeConforming = 0x0000'0400U;
constexpr uint32_t kSegTypeLdt = 0x0000'0200U;
constexpr uint32_t kSegTypeTss64Avail = 0x0000'0900U;

X86RuntimeEnv* EnvOf(CpuState* cpu) noexcept {
  return (cpu != nullptr) ? static_cast<X86RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

void RecordTrapOrWatchExit(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

void RaiseAndExit(CpuState* cpu, const TrapCause& trap, uint64_t pc, uint64_t insns) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = trap;
  RecordTrapOrWatchExit(cpu, pc, insns);
}

// Mirrors `jit/backend/tb_types.hpp` (`kPrivBankUser = 0`, `kPrivBankSupervisor = 1`,
// `kPrivBankMachine = 2`) and `X86Cpu::ActivePrivBank` without crossing the Layer 0 DAG.
constexpr uint8_t kX86PrivBankUser = 0U;
constexpr uint8_t kX86PrivBankSupervisor = 1U;
constexpr uint8_t kX86PrivBankMachine = 2U;

uint8_t ComputeX86PrivBank(const X86SysRegBank& sysregs) noexcept {
  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    return kX86PrivBankMachine;
  }
  return (sysregs.Cpl() == 3U) ? kX86PrivBankUser : kX86PrivBankSupervisor;
}

void ApplySysRegChanges(CpuState* cpu, X86RuntimeEnv* env, uint32_t change_flags) noexcept {
  if (change_flags == x86_sysreg_change::kNone) {
    return;
  }

  if ((change_flags & x86_sysreg_change::kTlbFlushAll) != 0U) {
    // Include `TlbBank::MACHINE` when paging is disabled so relocating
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
void WriteSizedGpr(uint64_t& reg, uint8_t width, uint64_t val) noexcept {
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

bool CheckIoPrivilege(CpuState* cpu, X86RuntimeEnv* env, uint64_t pc, uint64_t insns) noexcept {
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
void DivModU128By64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t& q_out,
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

// 64x64->128 multiply returning `(lo, hi)`.
void Mul64To128(uint64_t a, uint64_t b, bool is_signed, uint64_t& lo_out,
                uint64_t& hi_out) noexcept {
#if defined(__SIZEOF_INT128__)
  if (is_signed) {
    __extension__ using i128 = __int128;
    const i128 prod =
        static_cast<i128>(static_cast<int64_t>(a)) * static_cast<i128>(static_cast<int64_t>(b));
    lo_out = static_cast<uint64_t>(prod);
    hi_out = static_cast<uint64_t>(static_cast<unsigned __int128>(prod) >> 64U);
  } else {
    __extension__ using u128 = unsigned __int128;
    const u128 prod = static_cast<u128>(a) * static_cast<u128>(b);
    lo_out = static_cast<uint64_t>(prod);
    hi_out = static_cast<uint64_t>(prod >> 64U);
  }
#else
  const uint64_t a_lo = a & 0xFFFF'FFFFULL;
  const uint64_t a_hi = a >> 32;
  const uint64_t b_lo = b & 0xFFFF'FFFFULL;
  const uint64_t b_hi = b >> 32;
  const uint64_t p0 = a_lo * b_lo;
  const uint64_t p1 = a_lo * b_hi;
  const uint64_t p2 = a_hi * b_lo;
  const uint64_t p3 = a_hi * b_hi;
  const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFF'FFFFULL) + (p2 & 0xFFFF'FFFFULL);
  uint64_t lo = (p0 & 0xFFFF'FFFFULL) | (mid << 32);
  uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
  if (is_signed) {
    if (static_cast<int64_t>(a) < 0) {
      hi -= b;
    }
    if (static_cast<int64_t>(b) < 0) {
      hi -= a;
    }
  }
  lo_out = lo;
  hi_out = hi;
#endif
}

X86CcOp SelectCcOp(X86CcOp base8, uint8_t size) noexcept {
  const uint8_t off = (size == 1U) ? 0U : (size == 2U) ? 1U : (size == 4U) ? 2U : 3U;
  return static_cast<X86CcOp>(static_cast<uint8_t>(base8) + off);
}

void SetLazyCc(CpuState& cpu, X86CcOp op, uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  X86CcOpSlot(cpu) = static_cast<uint64_t>(op);
  X86CcDst(cpu) = dst;
  X86CcSrc(cpu) = src;
  X86CcSrc2(cpu) = src2;
}

// Materializes flags for 8/16-bit `ADC`/`SBB` (lazy `X86CcOp` carries 32/64-bit tags).
void SetSmallAdcSbbFlags(CpuState& cpu, uint8_t size, bool is_sub, uint64_t old_val,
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

void UpdateAtomicRmwFlags(CpuState& cpu, uint8_t size, X86AtomicOp op, uint64_t old_val,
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

uint64_t ReadIndexReg(const CpuState& cpu, size_t idx, uint8_t addr_size) noexcept {
  if (addr_size == 2U) {
    return cpu.gpr[idx] & 0xFFFFULL;
  }
  if (addr_size == 4U) {
    return cpu.gpr[idx] & 0xFFFF'FFFFULL;
  }
  return cpu.gpr[idx];
}

void WriteIndexReg(CpuState& cpu, size_t idx, uint64_t val, uint8_t addr_size) noexcept {
  if (addr_size == 2U) {
    // 16-bit string addressing updates CX/SI/DI while preserving bits [63:16].
    cpu.gpr[idx] = (cpu.gpr[idx] & ~0xFFFFULL) | (val & 0xFFFFULL);
  } else if (addr_size == 4U) {
    cpu.gpr[idx] = val & 0xFFFF'FFFFULL;
  } else {
    cpu.gpr[idx] = val;
  }
}

uint64_t StepAddr(uint64_t addr, int64_t step, uint8_t addr_size) noexcept {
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
uint64_t MaxElemsBeforeIndexWrap(uint64_t idx, uint8_t width, uint8_t addr_size) noexcept {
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

}  // namespace

X86HelperTable MakeDefaultX86Helpers() noexcept {
  X86HelperTable t{};
  t.load_slow = &HelperX86LoadSlow;
  t.store_slow = &HelperX86StoreSlow;
  t.compute_rflags = &HelperX86ComputeRflags;
  t.eval_cond = &HelperX86EvalCond;
  t.div_u64 = &HelperX86DivU64;
  t.div_s64 = &HelperX86DivS64;
  t.mul_128 = &HelperX86Mul128;
  t.atomic_rmw = &HelperX86AtomicRmw;
  t.cmpxchg = &HelperX86Cmpxchg;
  t.cmpxchg16b = &HelperX86Cmpxchg16b;
  t.rep_string = &HelperX86RepString;
  t.io_in = &HelperX86IoIn;
  t.io_out = &HelperX86IoOut;
  t.cpuid = &HelperX86Cpuid;
  t.rdmsr = &HelperX86Rdmsr;
  t.wrmsr = &HelperX86Wrmsr;
  t.read_cr = &HelperX86ReadCr;
  t.write_cr = &HelperX86WriteCr;
  t.rdtsc = &HelperX86Rdtsc;
  t.invlpg = &HelperX86Invlpg;
  t.syscall = &HelperX86Syscall;
  t.sysret = &HelperX86Sysret;
  t.iretq = &HelperX86Iretq;
  t.retf = &HelperX86Retf;
  t.hlt = &HelperX86Hlt;
  t.lgdt_lidt = &HelperX86LgdtLidt;
  t.sgdt_sidt = &HelperX86SgdtSidt;
  t.ltr_lldt = &HelperX86LtrLldt;
  t.str_sldt = &HelperX86StrSldt;
  t.load_seg = &HelperX86LoadSeg;
  t.read_seg = &HelperX86ReadSeg;
  t.seg_query = &HelperX86SegQuery;
  t.read_dr = &HelperX86ReadDr;
  t.write_dr = &HelperX86WriteDr;
  t.cli_sti = &HelperX86CliSti;
  t.stac_clac = &HelperX86StacClac;
  t.popf = &HelperX86Popf;
  t.swapgs = &HelperX86Swapgs;
  t.trap = &HelperX86Trap;
  t.load_xmm = &HelperX86LoadXmm;
  t.store_xmm = &HelperX86StoreXmm;
  t.sse_fp_exec = &HelperX86SseFpExec;
  t.simd_int_exec = &HelperX86SimdIntExec;
  t.x87_exec = &HelperX86X87Exec;
  t.fxsave_fxrstor = &HelperX86FxsaveFxrstor;
  t.crc32 = &HelperX86Crc32;
  t.clts = &HelperX86Clts;
  t.read_seg_base = &HelperX86ReadSegBase;
  t.far_jmp_call = &HelperX86FarJumpCall;
  t.lmsw = &HelperX86Lmsw;
  t.smsw = &HelperX86Smsw;
  return t;
}

uint64_t HelperX86LoadSlow(CpuState* cpu, uint64_t vaddr, uint64_t mem_arg, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const MemWidth width = UnpackMemWidth(mem_arg);
  const uint16_t insns = UnpackMemInsns(mem_arg);
  const bool is_ss_seg = (UnpackMemFlags(mem_arg) & kX86MemFlagSsSeg) != 0U;
  uint64_t val = 0ULL;
  if (!env->mmu->Load(*cpu, *env->sysregs, vaddr, width, val, is_ss_seg, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  return val;
}

uint64_t HelperX86StoreSlow(CpuState* cpu, uint64_t vaddr, uint64_t val, uint64_t mem_arg,
                            uint64_t pc) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const MemWidth width = UnpackMemWidth(mem_arg);
  const uint16_t insns = UnpackMemInsns(mem_arg);
  const bool is_ss_seg = (UnpackMemFlags(mem_arg) & kX86MemFlagSsSeg) != 0U;
  if (!env->mmu->Store(*cpu, *env->sysregs, vaddr, width, val, is_ss_seg, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

uint64_t HelperX86ComputeRflags(CpuState* /*cpu*/, uint64_t cc_op, uint64_t dst, uint64_t src,
                                uint64_t src2) noexcept {
  return ComputeX86CcFlags(static_cast<X86CcOp>(cc_op), dst, src, src2);
}

uint64_t HelperX86EvalCond(CpuState* cpu, uint64_t cc, uint64_t /*unused1*/, uint64_t /*unused2*/,
                           uint64_t /*unused3*/) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }
  return EvaluateX86Cond(static_cast<uint8_t>(cc & 0x0FU), *cpu) ? 1ULL : 0ULL;
}

uint64_t HelperX86DivU64(CpuState* cpu, uint64_t divisor, uint64_t width, uint64_t pc,
                         uint64_t insns) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }

  switch (static_cast<uint8_t>(width)) {
    case 1U: {
      const uint16_t num = static_cast<uint16_t>(cpu->gpr[kRax] & 0xFFFFULL);
      const uint8_t den = static_cast<uint8_t>(divisor & 0xFFULL);
      if (den == 0U || (num / den) > 0xFFU) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const uint64_t q = static_cast<uint64_t>(num / den);
      const uint64_t r = static_cast<uint64_t>(num % den);
      cpu->gpr[kRax] = (cpu->gpr[kRax] & ~0xFFFFULL) | q | (r << 8);
      return 0ULL;
    }
    case 2U: {
      const uint32_t num = static_cast<uint32_t>(((cpu->gpr[kRdx] & 0xFFFFULL) << 16) |
                                                 (cpu->gpr[kRax] & 0xFFFFULL));
      const uint16_t den = static_cast<uint16_t>(divisor & 0xFFFFULL);
      if (den == 0U || (num / den) > 0xFFFFU) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 2U, num / den);
      WriteSizedGpr(cpu->gpr[kRdx], 2U, num % den);
      return 0ULL;
    }
    case 4U: {
      const uint64_t num =
          ((cpu->gpr[kRdx] & 0xFFFF'FFFFULL) << 32) | (cpu->gpr[kRax] & 0xFFFF'FFFFULL);
      const uint64_t den = divisor & 0xFFFF'FFFFULL;
      if (den == 0ULL || (num / den) > 0xFFFF'FFFFULL) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 4U, num / den);
      WriteSizedGpr(cpu->gpr[kRdx], 4U, num % den);
      return 0ULL;
    }
    case 8U: {
      const uint64_t hi = cpu->gpr[kRdx];
      const uint64_t lo = cpu->gpr[kRax];
      if (divisor == 0ULL || hi >= divisor) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      uint64_t q = 0ULL;
      uint64_t r = 0ULL;
      DivModU128By64(hi, lo, divisor, q, r);
      cpu->gpr[kRax] = q;
      cpu->gpr[kRdx] = r;
      return 0ULL;
    }
    default:
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
      return 0ULL;
  }
}

uint64_t HelperX86DivS64(CpuState* cpu, uint64_t divisor, uint64_t width, uint64_t pc,
                         uint64_t insns) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }

  switch (static_cast<uint8_t>(width)) {
    case 1U: {
      const int16_t num = static_cast<int16_t>(cpu->gpr[kRax] & 0xFFFFULL);
      const int8_t den = static_cast<int8_t>(divisor & 0xFFULL);
      if (den == 0 || (num == std::numeric_limits<int16_t>::min() && den == -1)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const int32_t q = static_cast<int32_t>(num) / den;
      const int32_t r = static_cast<int32_t>(num) % den;
      if (q < std::numeric_limits<int8_t>::min() || q > std::numeric_limits<int8_t>::max()) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const uint16_t packed = static_cast<uint16_t>(
          static_cast<uint8_t>(q) | (static_cast<uint16_t>(static_cast<uint8_t>(r)) << 8));
      cpu->gpr[kRax] = (cpu->gpr[kRax] & ~0xFFFFULL) | packed;
      return 0ULL;
    }
    case 2U: {
      const int32_t num =
          static_cast<int32_t>(((cpu->gpr[kRdx] & 0xFFFFULL) << 16) | (cpu->gpr[kRax] & 0xFFFFULL));
      const int16_t den = static_cast<int16_t>(divisor & 0xFFFFULL);
      if (den == 0 || (num == std::numeric_limits<int32_t>::min() && den == -1)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const int32_t q = num / den;
      const int32_t r = num % den;
      if (q < std::numeric_limits<int16_t>::min() || q > std::numeric_limits<int16_t>::max()) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 2U, static_cast<uint16_t>(q));
      WriteSizedGpr(cpu->gpr[kRdx], 2U, static_cast<uint16_t>(r));
      return 0ULL;
    }
    case 4U: {
      const int64_t num = static_cast<int64_t>(((cpu->gpr[kRdx] & 0xFFFF'FFFFULL) << 32) |
                                               (cpu->gpr[kRax] & 0xFFFF'FFFFULL));
      const int32_t den = static_cast<int32_t>(divisor & 0xFFFF'FFFFULL);
      if (den == 0 || (num == std::numeric_limits<int64_t>::min() && den == -1)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const int64_t q = num / den;
      const int64_t r = num % den;
      if (q < std::numeric_limits<int32_t>::min() || q > std::numeric_limits<int32_t>::max()) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 4U, static_cast<uint32_t>(q));
      WriteSizedGpr(cpu->gpr[kRdx], 4U, static_cast<uint32_t>(r));
      return 0ULL;
    }
    case 8U: {
      const int64_t hi = static_cast<int64_t>(cpu->gpr[kRdx]);
      const uint64_t lo = cpu->gpr[kRax];
      const int64_t den = static_cast<int64_t>(divisor);
      if (den == 0) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }

      // Compute unsigned magnitudes to handle `-2^127 / -1` and `INT64_MIN`
      // without signed overflow UB.
      const bool num_neg = (hi < 0);
      const bool den_neg = (den < 0);
      uint64_t abs_hi = static_cast<uint64_t>(hi);
      uint64_t abs_lo = lo;
      if (num_neg) {
        abs_lo = uint64_t{0} - abs_lo;
        abs_hi = ~abs_hi + ((abs_lo == 0ULL) ? 1ULL : 0ULL);
      }
      const uint64_t abs_den =
          den_neg ? (uint64_t{0} - static_cast<uint64_t>(den)) : static_cast<uint64_t>(den);

      if (abs_hi >= abs_den) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }

      uint64_t uq = 0ULL;
      uint64_t ur = 0ULL;
      DivModU128By64(abs_hi, abs_lo, abs_den, uq, ur);

      const bool q_neg = (num_neg != den_neg);
      if ((!q_neg && uq > 0x7FFF'FFFF'FFFF'FFFFULL) || (q_neg && uq > 0x8000'0000'0000'0000ULL)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }

      cpu->gpr[kRax] = q_neg ? (uint64_t{0} - uq) : uq;
      cpu->gpr[kRdx] = num_neg ? (uint64_t{0} - ur) : ur;
      return 0ULL;
    }
    default:
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
      return 0ULL;
  }
}

uint64_t HelperX86Mul128(CpuState* cpu, uint64_t lhs, uint64_t rhs, uint64_t is_signed,
                         uint64_t /*unused*/) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }
  const bool sign = (is_signed != 0ULL);
  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;
  Mul64To128(lhs, rhs, sign, lo, hi);
  cpu->gpr[kRax] = lo;
  cpu->gpr[kRdx] = hi;

  const bool overflow =
      sign ? (hi != ((static_cast<int64_t>(lo) < 0) ? ~uint64_t{0} : 0ULL)) : (hi != 0ULL);
  uint64_t rflags = MaterializeRflags(*cpu) & ~(kX86RflagsCf | kX86RflagsOf);
  if (overflow) {
    rflags |= kX86RflagsCf | kX86RflagsOf;
  }
  X86Rflags(*cpu) = rflags;
  return lo;
}

uint64_t HelperX86AtomicRmw(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t operand,
                            uint64_t pc) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint8_t size = static_cast<uint8_t>(packed & 0xFFULL);
  const auto op = static_cast<X86AtomicOp>((packed >> 8) & 0xFFULL);
  const bool is_ss_seg = ((packed >> 16) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 32) & 0xFFFFULL);
  const bool carry_in = (op == X86AtomicOp::ADC || op == X86AtomicOp::SBB) &&
                        ((ReadMaterializedRflags(*cpu) & kX86RflagsCf) != 0ULL);

  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  if (!env->mmu->AtomicRmw(*cpu, *env->sysregs, vaddr, size, op, operand, carry_in, old_val,
                           new_val, env->mmio_amo_mutex, is_ss_seg, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  UpdateAtomicRmwFlags(*cpu, size, op, old_val, operand, carry_in, new_val);
  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return old_val;
}

uint64_t HelperX86Cmpxchg(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t desired,
                          uint64_t pc) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint8_t size = static_cast<uint8_t>(packed & 0xFFULL);
  const bool is_ss_seg = ((packed >> 8) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const uint64_t mask = WidthMask(size);
  const uint64_t expected = cpu->gpr[kRax] & mask;

  uint64_t old_val = 0ULL;
  bool matched = false;
  if (!env->mmu->AtomicCmpxchg(*cpu, *env->sysregs, vaddr, size, expected, desired, old_val,
                               matched, env->mmio_amo_mutex, is_ss_seg, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  SetLazyCc(*cpu, SelectCcOp(X86CcOp::SUB8, size), (expected - old_val) & mask, expected, old_val);
  if (!matched) {
    WriteSizedGpr(cpu->gpr[kRax], size, old_val);
  }
  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return matched ? 1ULL : 0ULL;
}

uint64_t HelperX86Cmpxchg16b(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                             uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const bool is_ss_seg = (packed & 1ULL) != 0ULL;
  const bool is_8b = ((packed >> 1) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  bool matched = false;

  if (is_8b) {
    const uint64_t expected =
        ((cpu->gpr[kRdx] & 0xFFFF'FFFFULL) << 32) | (cpu->gpr[kRax] & 0xFFFF'FFFFULL);
    const uint64_t desired =
        ((cpu->gpr[kRcx] & 0xFFFF'FFFFULL) << 32) | (cpu->gpr[kRbx] & 0xFFFF'FFFFULL);
    uint64_t old_val = 0ULL;
    if (!env->mmu->AtomicCmpxchg(*cpu, *env->sysregs, vaddr, 8U, expected, desired, old_val,
                                 matched, env->mmio_amo_mutex, is_ss_seg, &env->gdb_watch_info)) {
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }

    uint64_t rflags = MaterializeRflags(*cpu) & ~kX86RflagsZf;
    if (matched) {
      rflags |= kX86RflagsZf;
    } else {
      cpu->gpr[kRax] = old_val & 0xFFFF'FFFFULL;
      cpu->gpr[kRdx] = old_val >> 32;
    }
    X86Rflags(*cpu) = rflags;
  } else {
    uint64_t old_lo = 0ULL;
    uint64_t old_hi = 0ULL;
    if (!env->mmu->AtomicCmpxchg16b(*cpu, *env->sysregs, vaddr, cpu->gpr[kRax], cpu->gpr[kRdx],
                                    cpu->gpr[kRbx], cpu->gpr[kRcx], old_lo, old_hi, matched,
                                    env->mmio_amo_mutex, is_ss_seg, &env->gdb_watch_info)) {
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }

    uint64_t rflags = MaterializeRflags(*cpu) & ~kX86RflagsZf;
    if (matched) {
      rflags |= kX86RflagsZf;
    } else {
      cpu->gpr[kRax] = old_lo;
      cpu->gpr[kRdx] = old_hi;
    }
    X86Rflags(*cpu) = rflags;
  }
  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return matched ? 1ULL : 0ULL;
}

uint64_t HelperX86RepString(CpuState* cpu, uint64_t packed, uint64_t pc, uint64_t /*unused1*/,
                            uint64_t /*unused2*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86StringOp>(packed & 0xFULL);
  const uint8_t width = static_cast<uint8_t>((packed >> 4) & 0xFULL);
  const auto rep = static_cast<X86RepPrefix>((packed >> 8) & 0xFULL);
  const uint8_t raw_addr_size = static_cast<uint8_t>((packed >> 12) & 0xFULL);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const uint8_t raw_seg = static_cast<uint8_t>((packed >> 32) & 0xFULL);

  MemWidth mw = MemWidth::U8;
  if (!WidthToMemWidth(width, mw)) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }

  const uint8_t addr_size = (raw_addr_size == 2U || raw_addr_size == 4U) ? raw_addr_size : 8U;
  const bool has_rep = (rep != X86RepPrefix::NONE);
  uint64_t count = has_rep ? ReadIndexReg(*cpu, kRcx, addr_size) : 1ULL;
  if (count == 0ULL) {
    return 0ULL;
  }

  // Resolve effective source (`DS` or override) and destination (`ES`) bases.
  // In `LONG_64`, `ES`/`CS`/`SS`/`DS` bases are architecturally zero; only `FS`/`GS` apply.
  const bool is_long64 = (env->sysregs->ExecMode() == X86ExecMode::LONG_64);
  const X86Seg src_seg =
      (raw_seg <= static_cast<uint8_t>(X86Seg::GS)) ? static_cast<X86Seg>(raw_seg) : X86Seg::DS;
  const bool src_is_ss = !is_long64 && (src_seg == X86Seg::SS);
  uint64_t src_base = 0ULL;
  if (src_seg == X86Seg::FS) {
    src_base = X86FsBase(*cpu);
  } else if (src_seg == X86Seg::GS) {
    src_base = X86GsBase(*cpu);
  } else if (!is_long64) {
    src_base = env->sysregs->Seg(src_seg).base;
  }
  const uint64_t dst_base = is_long64 ? 0ULL : env->sysregs->Seg(X86Seg::ES).base;

  const bool df = (X86Rflags(*cpu) & kX86RflagsDf) != 0ULL;
  const int64_t step = df ? -static_cast<int64_t>(width) : static_cast<int64_t>(width);
  const uint64_t mask = WidthMask(width);

  uint64_t rsi = ReadIndexReg(*cpu, kRsi, addr_size);
  uint64_t rdi = ReadIndexReg(*cpu, kRdi, addr_size);
  auto should_yield = [&]() noexcept -> bool {
    if (env->pre_step_tf || env->mmu->HasPendingDataDb()) {
      if (has_rep && count > 0ULL) {
        RecordTrapOrWatchExit(cpu, pc, insns);
        return true;
      }
      return false;
    }
    if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
      if (count > 0ULL) {
        RecordTrapOrWatchExit(cpu, pc, insns);
        return true;
      }
      cpu->exec_budget = 0;
    }
    return false;
  };

  // Page-chunked bulk DRAM fast path for forward `REP MOVS` / `REP STOS`.
  // Caps each chunk to at most `kMaxBulkChunkBytes` (one 4 KiB page) so
  // `should_yield()` runs promptly for Ctrl-C / IPIs, and falls back to the
  // scalar loop on page-straddling elements, forward physical overlap,
  // watchpoints, guest single-step/debug watchpoints, MMIO/LAPIC, or
  // translation faults.
  constexpr size_t kMaxBulkChunkBytes = 4096U;
  const bool stop_already_requested =
      env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire);
  const bool debug_step_rep = env->pre_step_tf || ((X86Rflags(*cpu) & kX86RflagsTf) != 0ULL) ||
                              env->mmu->IsInGuestDebugStep() ||
                              env->sysregs->DebugUnit().HasAnyData();
  bool allow_bulk = has_rep && !df && !stop_already_requested && !debug_step_rep &&
                    (op == X86StringOp::MOVS || op == X86StringOp::STOS);

  while (count > 0ULL) {
    if (allow_bulk && count >= 4ULL) {
      const Addr dst_va = dst_base + rdi;
      const size_t dst_page_rem = kPageSize - static_cast<size_t>(dst_va & kPageMask);
      uint64_t max_elems = std::min<uint64_t>(count, kMaxBulkChunkBytes / width);
      max_elems = std::min<uint64_t>(max_elems, MaxElemsBeforeIndexWrap(rdi, width, addr_size));

      if (op == X86StringOp::STOS) {
        if (max_elems > 0ULL && dst_page_rem >= width) {
          X86Mmu::BulkDramPage dst_page{};
          if (env->mmu->ResolveBulkDramPage(*cpu, *env->sysregs, dst_va, width, /*is_write=*/true,
                                            /*is_ss_seg=*/false, dst_page)) {
            const size_t elems =
                static_cast<size_t>(std::min<uint64_t>(max_elems, dst_page.avail_bytes / width));
            const size_t byte_len = elems * width;
            switch (width) {
              case 1U:
                std::memset(dst_page.host_ptr, static_cast<int>(cpu->gpr[kRax] & 0xFFULL),
                            byte_len);
                break;
              case 2U: {
                const uint16_t v = static_cast<uint16_t>(cpu->gpr[kRax]);
                for (size_t i = 0U; i < elems; ++i) {
                  std::memcpy(dst_page.host_ptr + i * 2U, &v, 2U);
                }
                break;
              }
              case 4U: {
                const uint32_t v = static_cast<uint32_t>(cpu->gpr[kRax]);
                for (size_t i = 0U; i < elems; ++i) {
                  std::memcpy(dst_page.host_ptr + i * 4U, &v, 4U);
                }
                break;
              }
              case 8U: {
                const uint64_t v = cpu->gpr[kRax];
                for (size_t i = 0U; i < elems; ++i) {
                  std::memcpy(dst_page.host_ptr + i * 8U, &v, 8U);
                }
                break;
              }
              default:
                break;
            }
            env->mmu->NotifyBulkWritePage(dst_page.paddr);
            rdi = StepAddr(rdi, static_cast<int64_t>(byte_len), addr_size);
            count -= elems;
            WriteIndexReg(*cpu, kRdi, rdi, addr_size);
            WriteIndexReg(*cpu, kRcx, count, addr_size);
            if (should_yield()) {
              return 1ULL;
            }
            continue;
          }
          allow_bulk = false;
        }
      } else {
        // `X86StringOp::MOVS`: resolve source before destination so a source
        // fault never mutates destination `A`/`D` bits.
        const Addr src_va = src_base + rsi;
        const size_t src_page_rem = kPageSize - static_cast<size_t>(src_va & kPageMask);
        max_elems = std::min<uint64_t>(max_elems, MaxElemsBeforeIndexWrap(rsi, width, addr_size));
        if (max_elems > 0ULL && src_page_rem >= width && dst_page_rem >= width) {
          X86Mmu::BulkDramPage src_page{};
          X86Mmu::BulkDramPage dst_page{};
          if (env->mmu->ResolveBulkDramPage(*cpu, *env->sysregs, src_va, width, /*is_write=*/false,
                                            src_is_ss, src_page) &&
              env->mmu->ResolveBulkDramPage(*cpu, *env->sysregs, dst_va, width, /*is_write=*/true,
                                            /*is_ss_seg=*/false, dst_page)) {
            const size_t page_elems = std::min(src_page.avail_bytes, dst_page.avail_bytes) / width;
            const size_t elems = static_cast<size_t>(std::min<uint64_t>(max_elems, page_elems));
            const size_t byte_len = elems * width;
            if (dst_page.paddr > src_page.paddr && dst_page.paddr < src_page.paddr + byte_len) {
              // Forward overlap (`src < dst < src + byte_len`): earlier written
              // elements feed later reads in a repeating pattern — fall back to
              // the exact scalar element loop.
              allow_bulk = false;
            } else {
              if (dst_page.paddr != src_page.paddr) {
                std::memmove(dst_page.host_ptr, src_page.host_ptr, byte_len);
              }
              env->mmu->NotifyBulkWritePage(dst_page.paddr);
              rsi = StepAddr(rsi, static_cast<int64_t>(byte_len), addr_size);
              rdi = StepAddr(rdi, static_cast<int64_t>(byte_len), addr_size);
              count -= elems;
              WriteIndexReg(*cpu, kRsi, rsi, addr_size);
              WriteIndexReg(*cpu, kRdi, rdi, addr_size);
              WriteIndexReg(*cpu, kRcx, count, addr_size);
              if (should_yield()) {
                return 1ULL;
              }
              continue;
            }
          } else {
            allow_bulk = false;
          }
        }
      }
    }

    switch (op) {
      case X86StringOp::MOVS: {
        uint64_t val = 0ULL;
        if (!env->mmu->Load(*cpu, *env->sysregs, src_base + rsi, mw, val, src_is_ss,
                            &env->gdb_watch_info) ||
            !env->mmu->Store(*cpu, *env->sysregs, dst_base + rdi, mw, val, false,
                             &env->gdb_watch_info)) {
          RecordTrapOrWatchExit(cpu, pc, insns);
          return 0ULL;
        }
        rsi = StepAddr(rsi, step, addr_size);
        rdi = StepAddr(rdi, step, addr_size);
        WriteIndexReg(*cpu, kRsi, rsi, addr_size);
        WriteIndexReg(*cpu, kRdi, rdi, addr_size);
        break;
      }
      case X86StringOp::STOS: {
        if (!env->mmu->Store(*cpu, *env->sysregs, dst_base + rdi, mw, cpu->gpr[kRax] & mask, false,
                             &env->gdb_watch_info)) {
          RecordTrapOrWatchExit(cpu, pc, insns);
          return 0ULL;
        }
        rdi = StepAddr(rdi, step, addr_size);
        WriteIndexReg(*cpu, kRdi, rdi, addr_size);
        break;
      }
      case X86StringOp::LODS: {
        uint64_t val = 0ULL;
        if (!env->mmu->Load(*cpu, *env->sysregs, src_base + rsi, mw, val, src_is_ss,
                            &env->gdb_watch_info)) {
          RecordTrapOrWatchExit(cpu, pc, insns);
          return 0ULL;
        }
        WriteSizedGpr(cpu->gpr[kRax], width, val);
        rsi = StepAddr(rsi, step, addr_size);
        WriteIndexReg(*cpu, kRsi, rsi, addr_size);
        break;
      }
      case X86StringOp::CMPS: {
        uint64_t lhs = 0ULL;
        uint64_t rhs = 0ULL;
        if (!env->mmu->Load(*cpu, *env->sysregs, src_base + rsi, mw, lhs, src_is_ss,
                            &env->gdb_watch_info) ||
            !env->mmu->Load(*cpu, *env->sysregs, dst_base + rdi, mw, rhs, false,
                            &env->gdb_watch_info)) {
          RecordTrapOrWatchExit(cpu, pc, insns);
          return 0ULL;
        }
        const uint64_t diff = (lhs - rhs) & mask;
        SetLazyCc(*cpu, SelectCcOp(X86CcOp::SUB8, width), diff, lhs, rhs);
        rsi = StepAddr(rsi, step, addr_size);
        rdi = StepAddr(rdi, step, addr_size);
        WriteIndexReg(*cpu, kRsi, rsi, addr_size);
        WriteIndexReg(*cpu, kRdi, rdi, addr_size);
        --count;
        if (has_rep) {
          WriteIndexReg(*cpu, kRcx, count, addr_size);
          const bool zf = (diff == 0ULL);
          if ((rep == X86RepPrefix::REPE && !zf) || (rep == X86RepPrefix::REPNE && zf)) {
            return 0ULL;
          }
        }
        if (should_yield()) {
          return 1ULL;
        }
        continue;
      }
      case X86StringOp::SCAS: {
        uint64_t rhs = 0ULL;
        if (!env->mmu->Load(*cpu, *env->sysregs, dst_base + rdi, mw, rhs, false,
                            &env->gdb_watch_info)) {
          RecordTrapOrWatchExit(cpu, pc, insns);
          return 0ULL;
        }
        const uint64_t lhs = cpu->gpr[kRax] & mask;
        const uint64_t diff = (lhs - rhs) & mask;
        SetLazyCc(*cpu, SelectCcOp(X86CcOp::SUB8, width), diff, lhs, rhs);
        rdi = StepAddr(rdi, step, addr_size);
        WriteIndexReg(*cpu, kRdi, rdi, addr_size);
        --count;
        if (has_rep) {
          WriteIndexReg(*cpu, kRcx, count, addr_size);
          const bool zf = (diff == 0ULL);
          if ((rep == X86RepPrefix::REPE && !zf) || (rep == X86RepPrefix::REPNE && zf)) {
            return 0ULL;
          }
        }
        if (should_yield()) {
          return 1ULL;
        }
        continue;
      }
    }

    --count;
    if (has_rep) {
      WriteIndexReg(*cpu, kRcx, count, addr_size);
    }
    if (should_yield()) {
      return 1ULL;
    }
  }
  return 0ULL;
}

uint64_t HelperX86IoIn(CpuState* cpu, uint64_t port, uint64_t width, uint64_t pc,
                       uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (!CheckIoPrivilege(cpu, env, pc, insns)) {
    return 0ULL;
  }

  const uint8_t size = static_cast<uint8_t>(width);
  const uint16_t port16 = static_cast<uint16_t>(port);
  if (env->mmu != nullptr && !env->mmu->IsSuppressWatchpointsOnce()) {
    const uint8_t io_match = env->sysregs->DebugUnit().MatchIo(port16, size);
    if (io_match != 0U) {
      if (!env->mmu->IsInGuestDebugStep()) {
        // Defer port read to 1-instruction replay so I/O side effects occur
        // strictly once before post-access `#DB` fires.
        RaiseAndExit(cpu,
                     TrapCause::RawException(
                         PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), false, 0U) |
                             kX86TrapDeferredDataDbBit,
                         port16),
                     pc, insns);
        return 0ULL;
      }
      env->pending_io_db_mask = static_cast<uint8_t>(env->pending_io_db_mask | io_match);
    }
  }
  if (env->io_ports == nullptr) {
    return FloatingBusRead(size);
  }
  return static_cast<uint64_t>(env->io_ports->Read(port16, size));
}

uint64_t HelperX86IoOut(CpuState* cpu, uint64_t port, uint64_t value, uint64_t packed,
                        uint64_t pc) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint8_t size = static_cast<uint8_t>(packed & 0xFFULL);
  const uint16_t insns = static_cast<uint16_t>((packed >> 8) & 0xFFFFULL);
  if (!CheckIoPrivilege(cpu, env, pc, insns)) {
    return 0ULL;
  }

  const uint16_t port16 = static_cast<uint16_t>(port);
  if (env->mmu != nullptr && !env->mmu->IsSuppressWatchpointsOnce()) {
    const uint8_t io_match = env->sysregs->DebugUnit().MatchIo(port16, size);
    if (io_match != 0U) {
      if (!env->mmu->IsInGuestDebugStep()) {
        // Defer port write to 1-instruction replay so I/O side effects occur
        // strictly once before post-access `#DB` fires.
        RaiseAndExit(cpu,
                     TrapCause::RawException(
                         PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), false, 0U) |
                             kX86TrapDeferredDataDbBit,
                         port16),
                     pc, insns);
        return 0ULL;
      }
      env->pending_io_db_mask = static_cast<uint8_t>(env->pending_io_db_mask | io_match);
    }
  }

  if (env->io_ports != nullptr) {
    env->io_ports->Write(port16, size, static_cast<uint32_t>(value));
  }
  if (env->stop_requested != nullptr && env->stop_requested->load(std::memory_order_acquire)) {
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

uint64_t HelperX86Cpuid(CpuState* cpu, uint64_t /*unused1*/, uint64_t /*unused2*/,
                        uint64_t /*unused3*/, uint64_t /*unused4*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  const X86CpuidResult res = env->sysregs->ExecuteCpuid(static_cast<uint32_t>(cpu->gpr[kRax]),
                                                        static_cast<uint32_t>(cpu->gpr[kRcx]));
  cpu->gpr[kRax] = res.eax;
  cpu->gpr[kRbx] = res.ebx;
  cpu->gpr[kRcx] = res.ecx;
  cpu->gpr[kRdx] = res.edx;
  return 0ULL;
}

uint64_t HelperX86Rdmsr(CpuState* cpu, uint64_t msr, uint64_t pc, uint64_t insns,
                        uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }

  uint64_t val = 0ULL;
  if (!env->sysregs->ReadMsr(static_cast<uint32_t>(msr), *cpu, val)) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  cpu->gpr[kRax] = val & 0xFFFF'FFFFULL;
  cpu->gpr[kRdx] = val >> 32;
  return 0ULL;
}

uint64_t HelperX86Wrmsr(CpuState* cpu, uint64_t msr, uint64_t val, uint64_t pc,
                        uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }

  uint32_t change_flags = x86_sysreg_change::kNone;
  if (!env->sysregs->WriteMsr(static_cast<uint32_t>(msr), val, *cpu, change_flags)) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  ApplySysRegChanges(cpu, env, change_flags);
  return 0ULL;
}

uint64_t HelperX86ReadCr(CpuState* cpu, uint64_t cr_idx, uint64_t pc, uint64_t insns,
                         uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }

  switch (cr_idx) {
    case 0ULL:
      return env->sysregs->Cr0();
    case 2ULL:
      return env->sysregs->Cr2();
    case 3ULL:
      return env->sysregs->Cr3();
    case 4ULL:
      return env->sysregs->Cr4();
    case 8ULL:
      return env->sysregs->Cr8();
    default:
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
      return 0ULL;
  }
}

uint64_t HelperX86WriteCr(CpuState* cpu, uint64_t cr_idx, uint64_t val, uint64_t pc,
                          uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }

  X86SysRegWriteResult res{};
  switch (cr_idx) {
    case 0ULL:
      res = env->sysregs->WriteCr0(val);
      break;
    case 2ULL:
      res = env->sysregs->WriteCr2(val);
      break;
    case 3ULL:
      res = env->sysregs->WriteCr3(val);
      break;
    case 4ULL:
      res = env->sysregs->WriteCr4(val);
      break;
    case 8ULL:
      res = env->sysregs->WriteCr8(val);
      break;
    default:
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
      return 0ULL;
  }

  if (!res.ok) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  ApplySysRegChanges(cpu, env, res.change_flags);
  return 0ULL;
}

uint64_t HelperX86Rdtsc(CpuState* cpu, uint64_t is_rdtscp, uint64_t /*unused1*/,
                        uint64_t /*unused2*/, uint64_t /*unused3*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  const uint64_t base_tsc = env->tsc_source ? env->tsc_source() : cpu->instret;
  const uint64_t tsc = base_tsc + env->sysregs->TscAdjust();
  cpu->gpr[kRax] = tsc & 0xFFFF'FFFFULL;
  cpu->gpr[kRdx] = tsc >> 32;
  if (is_rdtscp != 0ULL) {
    cpu->gpr[kRcx] = env->sysregs->TscAux() & 0xFFFF'FFFFULL;
  }
  return tsc;
}

uint64_t HelperX86Invlpg(CpuState* cpu, uint64_t vaddr, uint64_t pc, uint64_t insns,
                         uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  env->mmu->Invlpg(vaddr);
  if (env->on_flush_vaddr_page) {
    env->on_flush_vaddr_page(vaddr, /*napot_active=*/false, /*asid_scoped=*/false);
  }
  cpu->exec_budget = 0;
  return 0ULL;
}

uint64_t HelperX86Syscall(CpuState* cpu, uint64_t next_rip, uint64_t pc, uint64_t insns,
                          uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }
  const uint8_t old_cpl = env->sysregs->Cpl();
  const bool had_tf = (X86Rflags(*cpu) & kX86RflagsTf) != 0ULL;
  if (!ExecuteX86Syscall(*cpu, *env->sysregs, *env->mmu, next_rip)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  if (had_tf && (X86Rflags(*cpu) & kX86RflagsTf) == 0ULL) {
    env->syscall_cleared_tf = true;
  }
  if (old_cpl != env->sysregs->Cpl() && env->on_priv_change) {
    env->on_priv_change((env->sysregs->Cpl() == 3U) ? 0U : 1U);
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperX86Sysret(CpuState* cpu, uint64_t is_64bit, uint64_t pc, uint64_t insns,
                         uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }
  const uint8_t old_cpl = env->sysregs->Cpl();
  if (!ExecuteX86Sysret(*cpu, *env->sysregs, *env->mmu, is_64bit != 0ULL)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  if (old_cpl != env->sysregs->Cpl() && env->on_priv_change) {
    env->on_priv_change((env->sysregs->Cpl() == 3U) ? 0U : 1U);
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperX86Iretq(CpuState* cpu, uint64_t pc, uint64_t insns, uint64_t /*unused1*/,
                        uint64_t /*unused2*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }
  const uint8_t old_cpl = env->sysregs->Cpl();
  if (!ExecuteX86Iretq(*cpu, *env->sysregs, *env->mmu)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  env->retired_iret = true;
  if (old_cpl != env->sysregs->Cpl() && env->on_priv_change) {
    env->on_priv_change((env->sysregs->Cpl() == 3U) ? 0U : 1U);
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperX86Retf(CpuState* cpu, uint64_t packed, uint64_t pc, uint64_t insns,
                       uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }
  const uint8_t op_size = static_cast<uint8_t>(packed & 0xFFULL);
  const uint16_t imm16 = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const uint8_t old_bank = ComputeX86PrivBank(*env->sysregs);
  const X86ExecMode old_mode = env->sysregs->ExecMode();
  const uint64_t old_cs_base = env->sysregs->Seg(X86Seg::CS).base;
  if (!ExecuteX86Retf(*cpu, *env->sysregs, *env->mmu, op_size, imm16)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  const X86ExecMode new_mode = env->sysregs->ExecMode();
  const uint64_t new_cs_base = env->sysregs->Seg(X86Seg::CS).base;
  if ((old_mode != new_mode || old_cs_base != new_cs_base) && env->on_flush_vaddr_cache) {
    env->on_flush_vaddr_cache();
  }
  const uint8_t new_bank = ComputeX86PrivBank(*env->sysregs);
  if (old_bank != new_bank && env->on_priv_change) {
    env->on_priv_change(new_bank);
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperX86Hlt(CpuState* cpu, uint64_t next_rip, uint64_t pc, uint64_t insns,
                      uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  env->hlt_requested = true;
  env->hlt_if_enabled = (X86Rflags(*cpu) & kX86RflagsIf) != 0ULL;
  cpu->pc = next_rip;
  cpu->next_pc = next_rip;
  cpu->exec_budget = 0;
  return 0ULL;
}

uint64_t HelperX86LgdtLidt(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  const bool is_lidt = (packed & 1ULL) != 0ULL;
  const bool is_64_flag = (packed & 2ULL) != 0ULL;
  const uint8_t raw_op_size = static_cast<uint8_t>((packed >> 8) & 0xFFULL);
  const uint8_t op_size = (raw_op_size != 0U) ? raw_op_size : (is_64_flag ? 8U : 4U);
  const bool is_64 = (op_size == 8U);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);

  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }

  std::array<uint8_t, 10> buf{};
  const size_t len = is_64 ? 10U : 6U;
  if (!env->mmu->LoadBytes(*cpu, *env->sysregs, vaddr, buf.data(), len, /*is_ss_seg=*/false,
                           &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  uint16_t limit = 0U;
  std::memcpy(&limit, buf.data(), 2U);
  uint64_t base = 0ULL;
  if (is_64) {
    std::memcpy(&base, buf.data() + 2U, 8U);
  } else {
    uint32_t base32 = 0U;
    std::memcpy(&base32, buf.data() + 2U, 4U);
    if (op_size == 2U) {
      // 16-bit operand-size LGDT/LIDT clears base bits [31:24] per Intel SDM.
      base32 &= 0x00FF'FFFFU;
    }
    base = base32;
  }

  const X86DescTable dt{base, limit};
  if (is_lidt) {
    env->sysregs->SetIdtr(dt);
  } else {
    env->sysregs->SetGdtr(dt);
  }
  return 0ULL;
}

uint64_t HelperX86LtrLldt(CpuState* cpu, uint64_t selector, uint64_t packed, uint64_t pc,
                          uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  const bool is_ltr = (packed & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const uint16_t sel = static_cast<uint16_t>(selector & 0xFFFFULL);

  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }

  if ((sel & 0xFFFCU) == 0U) {
    if (is_ltr) {
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    } else {
      env->sysregs->SetLdtr(X86SegDesc{});
    }
    return 0ULL;
  }

  const uint32_t sel_err = static_cast<uint32_t>(sel & ~3U);
  if ((sel & 4U) != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
    return 0ULL;
  }

  const bool is_lma = (env->sysregs->Efer() & kX86EferLma) != 0ULL;
  const size_t desc_size = is_lma ? 16U : 8U;
  const uint32_t offset = static_cast<uint32_t>(sel & 0xFFF8U);
  if (offset + desc_size - 1U > env->sysregs->Gdtr().limit) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
    return 0ULL;
  }

  const Addr desc_addr = env->sysregs->Gdtr().base + offset;
  std::array<uint8_t, 16> raw{};
  if (!ReadX86DescTableBytes(*cpu, *env->sysregs, *env->mmu, desc_addr, raw.data(), desc_size)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;
  std::memcpy(&lo, raw.data(), 8U);
  if (is_lma) {
    std::memcpy(&hi, raw.data() + 8U, 8U);
  }

  X86SegDesc desc = ParseX86LegacySegDesc(lo, sel);
  if (is_lma) {
    desc.base |= (hi & 0xFFFF'FFFFULL) << 32;
  }

  const uint32_t type = desc.flags & x86_seg_flag::kTypeMask;
  const bool is_sys = (desc.flags & x86_seg_flag::kS) == 0U;
  const uint32_t expected_type = is_ltr ? kSegTypeTss64Avail : kSegTypeLdt;
  if (!is_sys || type != expected_type) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
    return 0ULL;
  }
  if ((desc.flags & x86_seg_flag::kP) == 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::NP, true, sel_err), pc, insns);
    return 0ULL;
  }

  if (is_ltr) {
    // Transition available TSS (0x9) -> busy TSS (0xB) in the guest GDT.
    const uint8_t busy_attr = static_cast<uint8_t>(raw[5] | 0x02U);
    if (!WriteX86DescTableBytes(*cpu, *env->sysregs, *env->mmu, desc_addr + 5U, &busy_attr, 1U)) {
      RecordTrapOrWatchExit(cpu, pc, insns);
      return 0ULL;
    }
    desc.flags |= 0x0000'0200U;
    env->sysregs->SetTr(desc);
  } else {
    env->sysregs->SetLdtr(desc);
  }
  return 0ULL;
}

uint64_t HelperX86LoadSeg(CpuState* cpu, uint64_t selector, uint64_t packed, uint64_t pc,
                          uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const uint8_t seg_idx = static_cast<uint8_t>(packed & 0xFULL);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  if (seg_idx > static_cast<uint8_t>(X86Seg::GS) || seg_idx == static_cast<uint8_t>(X86Seg::CS)) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }

  const auto seg = static_cast<X86Seg>(seg_idx);
  const uint16_t sel = static_cast<uint16_t>(selector & 0xFFFFULL);

  // Real mode: base is simply `selector << 4` with no descriptor fetch.
  if ((env->sysregs->Cr0() & kX86Cr0Pe) == 0ULL) {
    X86SegDesc desc = env->sysregs->Seg(seg);
    desc.selector = sel;
    desc.base = static_cast<uint64_t>(sel) << 4;
    env->sysregs->SetSeg(seg, desc);
    if (seg == X86Seg::FS) {
      X86FsBase(*cpu) = desc.base;
    } else if (seg == X86Seg::GS) {
      X86GsBase(*cpu) = desc.base;
    } else if (seg == X86Seg::SS) {
      env->mov_ss_shadow_pending = true;
      cpu->exec_budget = 0;
    }
    return 0ULL;
  }

  const uint8_t cpl = env->sysregs->Cpl();
  const bool is_lma = (env->sysregs->Efer() & kX86EferLma) != 0ULL;

  // Null selector handling.
  if ((sel & 0xFFFCU) == 0U) {
    if (seg == X86Seg::SS) {
      if (!is_lma || cpl == 3U || (sel & 3U) != cpl) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
        return 0ULL;
      }
      env->sysregs->SetSeg(X86Seg::SS, X86SegDesc{sel, 0ULL, 0U, 0U});
      env->mov_ss_shadow_pending = true;
      cpu->exec_budget = 0;
      return 0ULL;
    }
    env->sysregs->SetSeg(seg, X86SegDesc{sel, 0ULL, 0U, 0U});
    if (seg == X86Seg::FS) {
      X86FsBase(*cpu) = 0ULL;
    } else if (seg == X86Seg::GS) {
      X86GsBase(*cpu) = 0ULL;
    }
    return 0ULL;
  }

  const uint32_t sel_err = static_cast<uint32_t>(sel & ~3U);
  const bool in_ldt = (sel & 4U) != 0U;
  const uint32_t offset = static_cast<uint32_t>(sel & 0xFFF8U);
  uint64_t table_base = 0ULL;
  uint32_t table_limit = 0U;
  if (in_ldt) {
    if ((env->sysregs->Ldtr().flags & x86_seg_flag::kP) == 0U) {
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
      return 0ULL;
    }
    table_base = env->sysregs->Ldtr().base;
    table_limit = env->sysregs->Ldtr().limit;
  } else {
    table_base = env->sysregs->Gdtr().base;
    table_limit = env->sysregs->Gdtr().limit;
  }
  if (offset + 7U > table_limit) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
    return 0ULL;
  }

  std::array<uint8_t, 8> raw{};
  if (!ReadX86DescTableBytes(*cpu, *env->sysregs, *env->mmu, table_base + offset, raw.data(),
                             raw.size())) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  uint64_t raw_u64 = 0ULL;
  std::memcpy(&raw_u64, raw.data(), 8U);
  const X86SegDesc desc = ParseX86LegacySegDesc(raw_u64, sel);
  const uint8_t dpl =
      static_cast<uint8_t>((desc.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
  const uint8_t rpl = static_cast<uint8_t>(sel & 3U);
  const bool is_code_data = (desc.flags & x86_seg_flag::kS) != 0U;
  const bool is_exec = (desc.flags & kSegTypeExecutable) != 0U;
  const bool is_writable = (desc.flags & kSegTypeWritable) != 0U;
  const bool is_conforming = (desc.flags & kSegTypeConforming) != 0U;

  if (seg == X86Seg::SS) {
    if (!is_code_data || is_exec || !is_writable || rpl != cpl || dpl != cpl) {
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
      return 0ULL;
    }
    if ((desc.flags & x86_seg_flag::kP) == 0U) {
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::SS, true, sel_err), pc, insns);
      return 0ULL;
    }
  } else {
    const bool readable_code = is_exec && ((desc.flags & kSegTypeWritable) != 0U);
    if (!is_code_data || (is_exec && !readable_code) ||
        ((!is_exec || !is_conforming) && (dpl < cpl || dpl < rpl))) {
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, sel_err), pc, insns);
      return 0ULL;
    }
    if ((desc.flags & x86_seg_flag::kP) == 0U) {
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::NP, true, sel_err), pc, insns);
      return 0ULL;
    }
  }

  env->sysregs->SetSeg(seg, desc);
  if (seg == X86Seg::FS) {
    X86FsBase(*cpu) = desc.base;
  } else if (seg == X86Seg::GS) {
    X86GsBase(*cpu) = desc.base;
  } else if (seg == X86Seg::SS) {
    env->mov_ss_shadow_pending = true;
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

uint64_t HelperX86SgdtSidt(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  const bool is_sidt = (packed & 1ULL) != 0ULL;
  const bool is_64_flag = (packed & 2ULL) != 0ULL;
  const uint8_t raw_op_size = static_cast<uint8_t>((packed >> 8) & 0xFFULL);
  const uint8_t op_size = (raw_op_size != 0U) ? raw_op_size : (is_64_flag ? 8U : 4U);
  const bool is_64 = (op_size == 8U);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);

  const X86DescTable& dt = is_sidt ? env->sysregs->Idtr() : env->sysregs->Gdtr();
  std::array<uint8_t, 10> buf{};
  std::memcpy(buf.data(), &dt.limit, 2U);
  const size_t len = is_64 ? 10U : 6U;
  if (is_64) {
    std::memcpy(buf.data() + 2U, &dt.base, 8U);
  } else {
    uint32_t base32 = static_cast<uint32_t>(dt.base);
    if (op_size == 2U) {
      // 16-bit operand-size SGDT/SIDT clears base bits [31:24] per Intel SDM.
      base32 &= 0x00FF'FFFFU;
    }
    std::memcpy(buf.data() + 2U, &base32, 4U);
  }

  if (!env->mmu->StoreBytes(*cpu, *env->sysregs, vaddr, buf.data(), len, /*is_ss_seg=*/false,
                            &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
  }
  return 0ULL;
}

uint64_t HelperX86StrSldt(CpuState* cpu, uint64_t is_str, uint64_t /*unused1*/,
                          uint64_t /*unused2*/, uint64_t /*unused3*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  return (is_str != 0ULL) ? static_cast<uint64_t>(env->sysregs->Tr().selector)
                          : static_cast<uint64_t>(env->sysregs->Ldtr().selector);
}

uint64_t HelperX86ReadSeg(CpuState* cpu, uint64_t seg_idx, uint64_t /*unused1*/,
                          uint64_t /*unused2*/, uint64_t /*unused3*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || seg_idx > static_cast<uint64_t>(X86Seg::GS)) {
    return 0ULL;
  }
  return static_cast<uint64_t>(env->sysregs->Seg(static_cast<X86Seg>(seg_idx)).selector);
}

uint64_t HelperX86ReadSegBase(CpuState* cpu, uint64_t seg_idx, uint64_t /*unused1*/,
                              uint64_t /*unused2*/, uint64_t /*unused3*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || seg_idx > static_cast<uint64_t>(X86Seg::GS)) {
    return 0ULL;
  }
  const auto seg = static_cast<X86Seg>(seg_idx);
  if (seg == X86Seg::FS) {
    return X86FsBase(*cpu);
  }
  if (seg == X86Seg::GS) {
    return X86GsBase(*cpu);
  }
  return env->sysregs->Seg(seg).base;
}

uint64_t HelperX86FarJumpCall(CpuState* cpu, uint64_t new_off, uint64_t sel_and_meta, uint64_t pc,
                              uint64_t next_linear) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }
  const uint16_t new_sel = static_cast<uint16_t>(sel_and_meta & 0xFFFFULL);
  const uint8_t op_size = static_cast<uint8_t>((sel_and_meta >> 16) & 0xFFULL);
  const bool is_call = ((sel_and_meta >> 24) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((sel_and_meta >> 32) & 0xFFFFULL);

  const uint8_t old_bank = ComputeX86PrivBank(*env->sysregs);
  const X86ExecMode old_mode = env->sysregs->ExecMode();
  const uint64_t old_cs_base = env->sysregs->Seg(X86Seg::CS).base;
  if (!ExecuteX86FarJumpCall(*cpu, *env->sysregs, *env->mmu, is_call, op_size, new_sel, new_off,
                             next_linear)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }
  const X86ExecMode new_mode = env->sysregs->ExecMode();
  const uint64_t new_cs_base = env->sysregs->Seg(X86Seg::CS).base;
  // Flush local vaddr TB cache whenever decode mode or `CS.base` changes so
  // non-64 TBs built under a different `CS.base` can never be reused.
  if ((old_mode != new_mode || old_cs_base != new_cs_base) && env->on_flush_vaddr_cache) {
    env->on_flush_vaddr_cache();
  }
  const uint8_t new_bank = ComputeX86PrivBank(*env->sysregs);
  if (old_bank != new_bank && env->on_priv_change) {
    env->on_priv_change(new_bank);
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperX86Lmsw(CpuState* cpu, uint64_t val, uint64_t pc, uint64_t insns,
                       uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  // `LMSW` loads `CR0[3:0]` without ever clearing `CR0.PE`.
  const uint64_t old_cr0 = env->sysregs->Cr0();
  const uint64_t new_cr0 = (old_cr0 & ~0x0EULL) | (val & 0x0FULL) | (old_cr0 & kX86Cr0Pe);
  const X86SysRegWriteResult res = env->sysregs->WriteCr0(new_cr0);
  if (!res.ok) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  ApplySysRegChanges(cpu, env, res.change_flags);
  return 0ULL;
}

uint64_t HelperX86Smsw(CpuState* cpu, uint64_t /*unused1*/, uint64_t /*unused2*/,
                       uint64_t /*unused3*/, uint64_t /*unused4*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  return env->sysregs->Cr0() & 0xFFFFULL;
}

uint64_t HelperX86SegQuery(CpuState* cpu, uint64_t selector, uint64_t packed, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto kind = static_cast<X86SegQueryKind>(packed & 0x3ULL);
  const auto dst_reg = static_cast<size_t>((packed >> 2) & 0xFULL);
  const uint8_t op_size = static_cast<uint8_t>((packed >> 6) & 0xFULL);
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);
  const uint16_t sel = static_cast<uint16_t>(selector & 0xFFFFULL);

  auto set_zf = [&](bool valid) noexcept {
    uint64_t rflags = MaterializeRflags(*cpu) & ~kX86RflagsZf;
    if (valid) {
      rflags |= kX86RflagsZf;
    }
    X86Rflags(*cpu) = rflags;
  };

  if ((sel & 0xFFFCU) == 0U) {
    set_zf(false);
    return 0ULL;
  }

  const bool in_ldt = (sel & 4U) != 0U;
  const uint32_t offset = static_cast<uint32_t>(sel & 0xFFF8U);
  uint64_t table_base = 0ULL;
  uint32_t table_limit = 0U;
  if (in_ldt) {
    if ((env->sysregs->Ldtr().flags & x86_seg_flag::kP) == 0U) {
      set_zf(false);
      return 0ULL;
    }
    table_base = env->sysregs->Ldtr().base;
    table_limit = env->sysregs->Ldtr().limit;
  } else {
    table_base = env->sysregs->Gdtr().base;
    table_limit = env->sysregs->Gdtr().limit;
  }
  if (offset + 7U > table_limit) {
    set_zf(false);
    return 0ULL;
  }

  std::array<uint8_t, 8> raw{};
  if (!ReadX86DescTableBytes(*cpu, *env->sysregs, *env->mmu, table_base + offset, raw.data(),
                             raw.size())) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return 0ULL;
  }

  uint64_t raw_u64 = 0ULL;
  std::memcpy(&raw_u64, raw.data(), 8U);
  const X86SegDesc desc = ParseX86LegacySegDesc(raw_u64, sel);
  const uint8_t cpl = env->sysregs->Cpl();
  const uint8_t rpl = static_cast<uint8_t>(sel & 3U);
  const uint8_t dpl =
      static_cast<uint8_t>((desc.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
  const bool is_code_data = (desc.flags & x86_seg_flag::kS) != 0U;
  const bool is_exec = (desc.flags & kSegTypeExecutable) != 0U;
  const bool is_rw = (desc.flags & kSegTypeWritable) != 0U;
  const bool is_conforming = (desc.flags & kSegTypeConforming) != 0U;
  const bool priv_ok = (is_code_data && is_exec && is_conforming) || (dpl >= cpl && dpl >= rpl);

  if (!priv_ok) {
    set_zf(false);
    return 0ULL;
  }

  if (kind == X86SegQueryKind::VERR) {
    set_zf(is_code_data && (!is_exec || is_rw));
    return 0ULL;
  }
  if (kind == X86SegQueryKind::VERW) {
    set_zf(is_code_data && !is_exec && is_rw);
    return 0ULL;
  }

  if (!is_code_data) {
    const uint32_t sys_type = desc.flags & x86_seg_flag::kTypeMask;
    const bool valid_sys = (sys_type == kSegTypeLdt) || (sys_type == kSegTypeTss64Avail) ||
                           (sys_type == x86_seg_flag::kTypeTss64Busy);
    if (!valid_sys) {
      set_zf(false);
      return 0ULL;
    }
  }

  set_zf(true);
  const uint64_t val = (kind == X86SegQueryKind::LAR) ? (desc.flags & 0x00F0'FF00ULL) : desc.limit;
  if (dst_reg < 16U) {
    WriteSizedGpr(cpu->gpr[dst_reg], op_size, val);
  }
  return val;
}

uint64_t HelperX86ReadDr(CpuState* cpu, uint64_t dr_idx, uint64_t pc, uint64_t insns,
                         uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  if (dr_idx >= 8ULL) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }
  if ((dr_idx == 4ULL || dr_idx == 5ULL) && ((env->sysregs->Cr4() & kX86Cr4De) != 0ULL)) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }
  if ((env->sysregs->Dr(7U) & kX86Dr7Gd) != 0ULL) {
    env->sysregs->ClearDr7Gd();
    env->sysregs->LatchDr6Bits(kX86Dr6Bd);
    RaiseAndExit(
        cpu,
        TrapCause::RawException(
            PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), false, 0U) | kX86TrapSetRfBit,
            0ULL),
        pc, insns);
    return 0ULL;
  }
  return env->sysregs->Dr(static_cast<size_t>(dr_idx));
}

uint64_t HelperX86WriteDr(CpuState* cpu, uint64_t dr_idx, uint64_t val, uint64_t pc,
                          uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  if (dr_idx >= 8ULL) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }
  if ((dr_idx == 4ULL || dr_idx == 5ULL) && ((env->sysregs->Cr4() & kX86Cr4De) != 0ULL)) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }
  if ((env->sysregs->Dr(7U) & kX86Dr7Gd) != 0ULL) {
    env->sysregs->ClearDr7Gd();
    env->sysregs->LatchDr6Bits(kX86Dr6Bd);
    RaiseAndExit(
        cpu,
        TrapCause::RawException(
            PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), false, 0U) | kX86TrapSetRfBit,
            0ULL),
        pc, insns);
    return 0ULL;
  }
  const X86SysRegWriteResult res =
      env->sysregs->WriteDrWithChanges(static_cast<size_t>(dr_idx), val);
  if (!res.ok) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  ApplySysRegChanges(cpu, env, res.change_flags);
  return 0ULL;
}

uint64_t HelperX86CliSti(CpuState* cpu, uint64_t is_sti, uint64_t pc, uint64_t insns,
                         uint64_t next_rip) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  const uint64_t iopl = (X86Rflags(*cpu) & kX86RflagsIoplMask) >> kX86RflagsIoplShift;
  if (env->sysregs->Cpl() > iopl) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  if (is_sti != 0ULL) {
    const bool was_if_zero = (X86Rflags(*cpu) & kX86RflagsIf) == 0ULL;
    X86Rflags(*cpu) |= kX86RflagsIf;
    if (was_if_zero) {
      env->sti_shadow_active = true;
      env->sti_shadow_pc = next_rip;
    }
    cpu->exec_budget = 0;
  } else {
    X86Rflags(*cpu) &= ~kX86RflagsIf;
    env->sti_shadow_active = false;
  }
  return 0ULL;
}

uint64_t HelperX86StacClac(CpuState* cpu, uint64_t is_stac, uint64_t pc, uint64_t insns,
                           uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr || env->mmu == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U || (env->sysregs->Cr4() & kX86Cr4Smap) == 0ULL) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }
  if (is_stac != 0ULL) {
    X86Rflags(*cpu) |= kX86RflagsAc;
  } else {
    X86Rflags(*cpu) &= ~kX86RflagsAc;
  }
  // Switch between `SUPERVISOR` and `SUPERVISOR_SUM` in O(1) without flushing TBs,
  // and zero `exec_budget` so JIT backends exit and reload pinned `tlb_ptr`.
  env->mmu->SyncActiveTlb(*cpu, *env->sysregs);
  cpu->exec_budget = 0;
  return 0ULL;
}

uint64_t HelperX86Popf(CpuState* cpu, uint64_t popped, uint64_t op_size, uint64_t /*unused1*/,
                       uint64_t /*unused2*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  constexpr uint64_t kPopfValidMask = kX86RflagsArithMask | kX86RflagsReserved1 | kX86RflagsTf |
                                      kX86RflagsIf | kX86RflagsDf | kX86RflagsIoplMask |
                                      kX86RflagsNt | kX86RflagsAc | kX86RflagsId;
  const uint64_t cur = MaterializeRflags(*cpu);
  const uint8_t cpl = env->sysregs->Cpl();
  const uint64_t iopl = (cur & kX86RflagsIoplMask) >> kX86RflagsIoplShift;

  uint64_t writable = (op_size == 2ULL) ? (kPopfValidMask & 0xFFFFULL) : kPopfValidMask;
  if (cpl > 0U) {
    writable &= ~kX86RflagsIoplMask;
  }
  if (cpl > iopl) {
    writable &= ~kX86RflagsIf;
  }
  uint64_t next = (cur & ~writable) | (popped & writable);
  if (op_size != 2ULL) {
    next &= ~(kX86RflagsRf | kX86RflagsVm);
  }
  const uint64_t next_rflags = next | kX86RflagsReserved1;
  X86Rflags(*cpu) = next_rflags;
  X86CcOpSlot(*cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
  if (env->mmu != nullptr && cpl < 3U && ((cur ^ next_rflags) & kX86RflagsAc) != 0ULL &&
      (env->sysregs->Cr4() & kX86Cr4Smap) != 0ULL) {
    env->mmu->SyncActiveTlb(*cpu, *env->sysregs);
    cpu->exec_budget = 0;
  }
  if ((cur & kX86RflagsIf) == 0ULL && (next_rflags & kX86RflagsIf) != 0ULL) {
    cpu->exec_budget = 0;
  }
  if (((cur ^ next_rflags) & kX86RflagsTf) != 0ULL) {
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

uint64_t HelperX86Swapgs(CpuState* cpu, uint64_t pc, uint64_t insns, uint64_t /*unused1*/,
                         uint64_t /*unused2*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->ExecMode() != X86ExecMode::LONG_64) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::UD), pc, insns);
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  env->sysregs->SwapGs(*cpu);
  return 0ULL;
}

uint64_t HelperX86Trap(CpuState* cpu, uint64_t trap_code, uint64_t tval, uint64_t insns,
                       uint64_t pc) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }
  RaiseAndExit(cpu, TrapCause::RawException(trap_code, tval), pc, insns);
  return 0ULL;
}

}  // namespace prism
