// =============================================================================
// core/arch/x86_64/x86_sys_helpers.cpp — x86_64 System, I/O & Trap Helpers
// =============================================================================
//
// Implements the privileged, system-register, segmentation, control-transfer,
// I/O port, debug-register, flag-control, and trap helpers declared in
// `x86_runtime_helpers.hpp`.
// =============================================================================

#include "core/arch/x86_64/x86_runtime_helpers.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_runtime_internal.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/mmu/io_port_space.hpp"

namespace prism {
namespace {

using x86_rt_detail::ApplySysRegChanges;
using x86_rt_detail::CheckIoPrivilege;
using x86_rt_detail::ComputeX86PrivBank;
using x86_rt_detail::EnvOf;
using x86_rt_detail::FloatingBusRead;
using x86_rt_detail::kRax;
using x86_rt_detail::kRbx;
using x86_rt_detail::kRcx;
using x86_rt_detail::kRdx;
using x86_rt_detail::kSegTypeConforming;
using x86_rt_detail::kSegTypeExecutable;
using x86_rt_detail::kSegTypeLdt;
using x86_rt_detail::kSegTypeTss64Avail;
using x86_rt_detail::kSegTypeWritable;
using x86_rt_detail::RaiseAndExit;
using x86_rt_detail::RecordTrapOrWatchExit;
using x86_rt_detail::WriteSizedGpr;

}  // namespace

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
    env->on_flush_vaddr_page(vaddr, static_cast<uint8_t>(kPageShift), /*asid_scoped=*/false);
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
  // Switch between `KERNEL` and `KERNEL_USER_ACCESS` in O(1) without flushing TBs,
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
