// =============================================================================
// core/arch/x86_64/x86_mem_helpers.cpp — x86_64 Memory, Atomic & String Helpers
// =============================================================================
//
// Implements slow-path scalar loads/stores, `LOCK` atomic RMW/`CMPXCHG`/
// `CMPXCHG16B`, and `REP`-prefixed string helpers declared in
// `x86_runtime_helpers.hpp`.
// =============================================================================

#include "core/arch/x86_64/x86_runtime_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_runtime_internal.hpp"

namespace prism {
namespace {

using x86_rt_detail::EnvOf;
using x86_rt_detail::kRax;
using x86_rt_detail::kRbx;
using x86_rt_detail::kRcx;
using x86_rt_detail::kRdi;
using x86_rt_detail::kRdx;
using x86_rt_detail::kRsi;
using x86_rt_detail::MaxElemsBeforeIndexWrap;
using x86_rt_detail::RaiseAndExit;
using x86_rt_detail::ReadIndexReg;
using x86_rt_detail::RecordTrapOrWatchExit;
using x86_rt_detail::SelectCcOp;
using x86_rt_detail::SetLazyCc;
using x86_rt_detail::StepAddr;
using x86_rt_detail::UpdateAtomicRmwFlags;
using x86_rt_detail::WidthToMemWidth;
using x86_rt_detail::WriteIndexReg;
using x86_rt_detail::WriteSizedGpr;

}  // namespace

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

}  // namespace prism
