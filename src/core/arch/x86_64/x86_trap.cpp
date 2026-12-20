// =============================================================================
// core/arch/x86_64/x86_trap.cpp — x86_64 IDT64 Trap, `IRETQ` & `SYSCALL`/`SYSRET`
// =============================================================================

#include "core/arch/x86_64/x86_trap.hpp"

#include <array>
#include <cstdint>
#include <cstring>

#include "core/arch/x86_64/x86_flags.hpp"

namespace prism {
namespace {

constexpr size_t kRspIdx = static_cast<size_t>(X86Gpr::RSP);
constexpr size_t kRcxIdx = static_cast<size_t>(X86Gpr::RCX);
constexpr size_t kR11Idx = static_cast<size_t>(X86Gpr::R11);

// Intel SDM Vol. 2B `SYSRET` architectural `RFLAGS` preservation mask: clears
// `RF` (16), `VM` (17), and reserved bits; bit 1 is forced to 1.
constexpr uint64_t kSysretRflagsMask = 0x0000'0000'003C'7FD7ULL;

// Architectural RFLAGS bits retained by `SYSCALL` / `IRETQ` in IA-32e mode
// (`VM` is always cleared in long mode; bit 1 is forced to 1).
constexpr uint64_t kIa32eRflagsValidMask =
    kX86RflagsArithMask | kX86RflagsReserved1 | kX86RflagsTf | kX86RflagsIf | kX86RflagsDf |
    kX86RflagsIoplMask | kX86RflagsNt | kX86RflagsRf | kX86RflagsAc | kX86RflagsId;

// Segment descriptor `Type` bits (shifted to match `x86_seg_flag::kTypeMask`).
constexpr uint32_t kSegTypeConforming = 0x0000'0400U;
constexpr uint32_t kSegTypeExecutable = 0x0000'0800U;
constexpr uint32_t kSegTypeWritable = 0x0000'0200U;

// 64-bit IDT gate type encodings (Intel SDM Vol. 3A §6.14.1).
constexpr uint8_t kIdtGateInterrupt64 = 0x0EU;
constexpr uint8_t kIdtGateTrap64 = 0x0FU;

// TSS64 stack-pointer offsets (Intel SDM Vol. 3A Figure 7-11).
constexpr uint32_t kTss64Rsp0Offset = 4U;
constexpr uint32_t kTss64Ist1Offset = 36U;

constexpr uint32_t MakeSelectorErrorCode(uint16_t index_or_sel, bool is_idt, bool is_ext) noexcept {
  if (is_idt) {
    return (static_cast<uint32_t>(index_or_sel) << 3) | 2U | (is_ext ? 1U : 0U);
  }
  return (static_cast<uint32_t>(index_or_sel) & ~3U) | (is_ext ? 1U : 0U);
}

constexpr bool IsContributoryException(uint8_t vec) noexcept {
  return vec == static_cast<uint8_t>(X86Exception::DE) ||
         vec == static_cast<uint8_t>(X86Exception::TS) ||
         vec == static_cast<uint8_t>(X86Exception::NP) ||
         vec == static_cast<uint8_t>(X86Exception::SS) ||
         vec == static_cast<uint8_t>(X86Exception::GP);
}

uint64_t ReadLeU64(const uint8_t* buf) noexcept {
  uint64_t val = 0ULL;
  std::memcpy(&val, buf, 8U);
  return val;
}

uint32_t ReadLeU32(const uint8_t* buf) noexcept {
  uint32_t val = 0U;
  std::memcpy(&val, buf, 4U);
  return val;
}

uint16_t ReadLeU16(const uint8_t* buf) noexcept {
  uint16_t val = 0U;
  std::memcpy(&val, buf, 2U);
  return val;
}

constexpr uint64_t MaskToWidthU64(uint64_t val, uint8_t size) noexcept {
  switch (size) {
    case 2U:
      return val & 0xFFFFULL;
    case 4U:
      return val & 0xFFFF'FFFFULL;
    default:
      return val;
  }
}

constexpr uint8_t StackWidthOf(const X86SysRegBank& sysregs) noexcept {
  if (sysregs.ExecMode() == X86ExecMode::LONG_64) {
    return 8U;
  }
  return ((sysregs.Seg(X86Seg::SS).flags & x86_seg_flag::kDb) != 0U) ? 4U : 2U;
}

void WriteStackPtr(uint64_t& reg, uint8_t stack_sz, uint64_t val) noexcept {
  if (stack_sz == 2U) {
    reg = (reg & ~0xFFFFULL) | (val & 0xFFFFULL);
  } else if (stack_sz == 4U) {
    reg = val & 0xFFFF'FFFFULL;
  } else {
    reg = val;
  }
}

uint64_t ReadSlotLe(const uint8_t* ptr, uint8_t op_size) noexcept {
  if (op_size == 8U) {
    return ReadLeU64(ptr);
  }
  if (op_size == 4U) {
    return static_cast<uint64_t>(ReadLeU32(ptr));
  }
  return static_cast<uint64_t>(ReadLeU16(ptr));
}

void WriteSlotLe(uint8_t* ptr, uint8_t op_size, uint64_t val) noexcept {
  if (op_size == 8U) {
    std::memcpy(ptr, &val, 8U);
  } else if (op_size == 4U) {
    const uint32_t v = static_cast<uint32_t>(val);
    std::memcpy(ptr, &v, 4U);
  } else {
    const uint16_t v = static_cast<uint16_t>(val);
    std::memcpy(ptr, &v, 2U);
  }
}

// Loads a `(offset, selector)` pair of `op_size` bytes each from the stack,
// handling 16-bit `SP` wraparound when the two slots straddle `0x10000`.
bool LoadFarFrameFromStack(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, uint64_t ss_base,
                           uint8_t stack_sz, uint64_t sp, uint8_t op_size, uint64_t& off_out,
                           uint16_t& sel_out) noexcept {
  std::array<uint8_t, 16> frame_buf{};
  const size_t pair_bytes = static_cast<size_t>(op_size) * 2U;
  const uint64_t sel_sp = MaskToWidthU64(sp + op_size, stack_sz);
  if (sp + op_size == sel_sp) {
    if (!mmu.LoadBytes(cpu, sysregs, ss_base + sp, frame_buf.data(), pair_bytes,
                       /*is_ss_seg=*/true)) {
      return false;
    }
    off_out = ReadSlotLe(frame_buf.data(), op_size);
    sel_out = static_cast<uint16_t>(ReadSlotLe(frame_buf.data() + op_size, op_size) & 0xFFFFU);
    return true;
  }
  if (!mmu.LoadBytes(cpu, sysregs, ss_base + sp, frame_buf.data(), op_size, /*is_ss_seg=*/true) ||
      !mmu.LoadBytes(cpu, sysregs, ss_base + sel_sp, frame_buf.data() + op_size, op_size,
                     /*is_ss_seg=*/true)) {
    return false;
  }
  off_out = ReadSlotLe(frame_buf.data(), op_size);
  sel_out = static_cast<uint16_t>(ReadSlotLe(frame_buf.data() + op_size, op_size) & 0xFFFFU);
  return true;
}

// Pushes `(selector, return_offset)` (`op_size` bytes each) onto the stack,
// leaving `SP/ESP/RSP` untouched if the guest store faults.
bool StoreFarFrameToStack(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, uint64_t ss_base,
                          uint8_t stack_sz, uint64_t old_sp, uint8_t op_size, uint16_t cs_sel,
                          uint64_t ret_off, uint64_t& new_sp_out) noexcept {
  std::array<uint8_t, 16> frame_buf{};
  WriteSlotLe(frame_buf.data(), op_size, ret_off);
  WriteSlotLe(frame_buf.data() + op_size, op_size, static_cast<uint64_t>(cs_sel));

  const uint64_t cs_sp = MaskToWidthU64(old_sp - op_size, stack_sz);
  const uint64_t off_sp = MaskToWidthU64(cs_sp - op_size, stack_sz);
  const size_t pair_bytes = static_cast<size_t>(op_size) * 2U;
  if (off_sp + op_size == cs_sp) {
    if (!mmu.StoreBytes(cpu, sysregs, ss_base + off_sp, frame_buf.data(), pair_bytes,
                        /*is_ss_seg=*/true)) {
      return false;
    }
  } else {
    if (!mmu.StoreBytes(cpu, sysregs, ss_base + cs_sp, frame_buf.data() + op_size, op_size,
                        /*is_ss_seg=*/true) ||
        !mmu.StoreBytes(cpu, sysregs, ss_base + off_sp, frame_buf.data(), op_size,
                        /*is_ss_seg=*/true)) {
      return false;
    }
  }
  new_sp_out = off_sp;
  return true;
}

void SetTrap(CpuState& cpu, const TrapCause& trap) noexcept {
  cpu.trap_pending = true;
  cpu.pending_trap = trap;
}

void ClearTrap(CpuState& cpu) noexcept {
  cpu.trap_pending = false;
  cpu.pending_trap = TrapCause{};
}

// Temporarily switches `CPL` and `SoftTlb` bank to `target_cpl` for implicit
// descriptor-table, TSS, and interrupt-frame accesses, clearing `RFLAGS.AC`
// whenever `target_cpl < 3` so `CR4.SMAP` blocks supervisor access to `U=1`
// pages even if the interrupted context had `AC = 1` (Intel SDM Vol. 3A §4.6).
// Restores the caller's exact `CPL`, `CpuState::priv`, `RFLAGS.AC`, and active
// `SoftTlb` bank on scope exit.
class ScopedCplSwitch {
 public:
  ScopedCplSwitch(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, uint8_t target_cpl) noexcept
      : cpu_(cpu),
        sysregs_(sysregs),
        mmu_(mmu),
        saved_cpl_(sysregs.Cpl()),
        saved_priv_(cpu.priv),
        saved_ac_(X86Rflags(cpu) & kX86RflagsAc) {
    const bool cpl_changed = (saved_cpl_ != target_cpl);
    const bool clear_ac = (target_cpl < 3U) && (saved_ac_ != 0ULL);
    if (cpl_changed || clear_ac) {
      if (cpl_changed) {
        sysregs_.SetCpl(target_cpl);
        cpu_.priv = (target_cpl == 3U) ? PrivMode::USER : PrivMode::SUPERVISOR;
      }
      if (clear_ac) {
        // Safe while lazy `kCcOp` is active because `AC` is bit 18.
        X86Rflags(cpu_) &= ~kX86RflagsAc;
      }
      mmu_.SyncActiveTlb(cpu_, sysregs_);
      switched_ = true;
    }
  }

  ~ScopedCplSwitch() noexcept {
    if (switched_) {
      sysregs_.SetCpl(saved_cpl_);
      cpu_.priv = saved_priv_;
      if (saved_ac_ != 0ULL) {
        X86Rflags(cpu_) |= saved_ac_;
      }
      mmu_.SyncActiveTlb(cpu_, sysregs_);
    }
  }

  ScopedCplSwitch(const ScopedCplSwitch&) = delete;
  ScopedCplSwitch& operator=(const ScopedCplSwitch&) = delete;

 private:
  CpuState& cpu_;
  X86SysRegBank& sysregs_;
  X86Mmu& mmu_;
  uint8_t saved_cpl_ = 0U;
  PrivMode saved_priv_ = PrivMode::SUPERVISOR;
  uint64_t saved_ac_ = 0ULL;
  bool switched_ = false;
};

// Suppresses guest `DR0..DR3` data watchpoints during implicit IDT/GDT/TSS
// fetches and IDT64 stack-frame pushes inside `DeliverX86Trap` so trap delivery
// cannot self-abort with a deferred replay `#DB`.
class ScopedSuppressGuestDataDb {
 public:
  explicit ScopedSuppressGuestDataDb(X86Mmu& mmu) noexcept : mmu_(mmu) {
    mmu_.SetSuppressGuestDataDb(true);
  }
  ~ScopedSuppressGuestDataDb() noexcept { mmu_.SetSuppressGuestDataDb(false); }

  ScopedSuppressGuestDataDb(const ScopedSuppressGuestDataDb&) = delete;
  ScopedSuppressGuestDataDb& operator=(const ScopedSuppressGuestDataDb&) = delete;

 private:
  X86Mmu& mmu_;
};

X86SegDesc MakeFlatNullStackDesc(uint8_t cpl) noexcept {
  return X86SegDesc{
      static_cast<uint16_t>(cpl),
      0ULL,
      0xFFFF'FFFFU,
      x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG | x86_seg_flag::kDb |
          (static_cast<uint32_t>(cpl) << x86_seg_flag::kDplShift) |
          x86_seg_flag::kTypeDataReadWrite,
  };
}

// Loads an 8-byte code/data segment descriptor from GDT or LDT at CPL 0.
// Sets `fault_out` on limit violation or memory fault (preserving `cpu.trap_pending`
// cleared so the caller controls escalation or propagation).
bool FetchLegacySegDesc(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, uint16_t selector,
                        bool is_ext, X86SegDesc& desc_out, TrapCause& fault_out) noexcept {
  const uint32_t sel_err = MakeSelectorErrorCode(selector, /*is_idt=*/false, is_ext);
  const bool in_ldt = (selector & 4U) != 0U;
  const uint32_t offset = static_cast<uint32_t>(selector & 0xFFF8U);

  uint64_t table_base = 0ULL;
  uint32_t table_limit = 0U;
  if (in_ldt) {
    if ((sysregs.Ldtr().flags & x86_seg_flag::kP) == 0U) {
      fault_out = MakeX86Exception(X86Exception::GP, true, sel_err);
      return false;
    }
    table_base = sysregs.Ldtr().base;
    table_limit = sysregs.Ldtr().limit;
  } else {
    table_base = sysregs.Gdtr().base;
    table_limit = sysregs.Gdtr().limit;
  }

  if (offset + 7U > table_limit) {
    fault_out = MakeX86Exception(X86Exception::GP, true, sel_err);
    return false;
  }

  std::array<uint8_t, 8> raw_bytes{};
  if (!ReadX86DescTableBytes(cpu, sysregs, mmu, table_base + offset, raw_bytes.data(),
                             raw_bytes.size())) {
    fault_out = cpu.pending_trap;
    ClearTrap(cpu);
    return false;
  }

  desc_out = ParseX86LegacySegDesc(ReadLeU64(raw_bytes.data()), selector);
  return true;
}

// Escalates a delivery fault according to Intel SDM Vol. 3A Table 6-5:
//   - Fault while delivering `#DF` -> triple fault (`return false`).
//   - Contributory/`#PF` while delivering contributory/`#PF` -> `#DF(0)`.
//   - Otherwise deliver the newly encountered fault directly.
bool EscalateTrapFault(uint8_t active_vec, bool active_is_interrupt, bool active_is_soft_int,
                       const TrapCause& next_fault, uint8_t& out_vec, bool& out_has_err,
                       uint32_t& out_err, bool& out_is_interrupt, bool& out_is_soft_int,
                       Addr& out_tval) noexcept {
  constexpr uint8_t kVecDf = static_cast<uint8_t>(X86Exception::DF);
  constexpr uint8_t kVecPf = static_cast<uint8_t>(X86Exception::PF);

  // Vector 8 is only `#DF` for hardware exceptions, not software `INT 8` or external IRQ 8.
  if (!active_is_interrupt && !active_is_soft_int && active_vec == kVecDf) {
    return false;
  }

  const uint8_t next_vec = UnpackX86TrapVector(next_fault.code);
  const bool active_is_pf = !active_is_interrupt && !active_is_soft_int && (active_vec == kVecPf);
  const bool active_is_contrib =
      !active_is_interrupt && !active_is_soft_int && IsContributoryException(active_vec);
  const bool next_is_pf = (next_vec == kVecPf);
  const bool next_is_contrib = IsContributoryException(next_vec);

  // Per Intel SDM Vol. 3A §6.15, update CR2 on a nested `#PF` even if it
  // immediately escalates to `#DF`.
  out_tval = next_fault.tval;

  if ((active_is_contrib && (next_is_contrib || next_is_pf)) ||
      (active_is_pf && (next_is_contrib || next_is_pf))) {
    out_vec = kVecDf;
    out_has_err = true;
    out_err = 0U;
    out_is_interrupt = false;
    out_is_soft_int = false;
    return true;
  }

  out_vec = next_vec;
  out_has_err = UnpackX86TrapHasErrorCode(next_fault.code);
  out_err = UnpackX86TrapErrorCode(next_fault.code);
  out_is_interrupt = false;
  out_is_soft_int = false;
  return true;
}

}  // namespace

X86SegDesc ParseX86LegacySegDesc(uint64_t raw, uint16_t selector) noexcept {
  const uint32_t raw_limit =
      static_cast<uint32_t>((raw & 0xFFFFULL) | (((raw >> 48) & 0xFULL) << 16));
  const uint64_t base =
      ((raw >> 16) & 0xFFFFULL) | (((raw >> 32) & 0xFFULL) << 16) | (((raw >> 56) & 0xFFULL) << 24);
  const uint32_t flags = static_cast<uint32_t>((raw >> 32) & 0x00F0'FF00ULL);
  const uint32_t limit =
      ((flags & x86_seg_flag::kG) != 0U) ? ((raw_limit << 12) | 0xFFFU) : raw_limit;
  return X86SegDesc{selector, base, limit, flags};
}

bool ReadX86DescTableBytes(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr linear_addr,
                           uint8_t* dst, size_t len) noexcept {
  ScopedCplSwitch sup(cpu, sysregs, mmu, 0U);
  return mmu.LoadBytes(cpu, sysregs, linear_addr, dst, len, /*is_ss_seg=*/false);
}

bool WriteX86DescTableBytes(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr linear_addr,
                            const uint8_t* src, size_t len) noexcept {
  ScopedCplSwitch sup(cpu, sysregs, mmu, 0U);
  return mmu.StoreBytes(cpu, sysregs, linear_addr, src, len, /*is_ss_seg=*/false);
}

bool DeliverX86Trap(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu,
                    const TrapCause& trap) noexcept {
  ClearTrap(cpu);

  // Phase 1 supports IA-32e 64-bit IDT delivery (`EFER.LMA == 1`).
  if ((sysregs.Efer() & kX86EferLma) == 0ULL) {
    return false;
  }

  const ScopedSuppressGuestDataDb suppress_guest_db(mmu);

  // Snapshot the interrupted context ONCE before any escalation so nested
  // faults (`#DF(0)`) still save the original RIP/CS/RFLAGS/RSP/SS and check
  // software-interrupt DPL against the original caller CPL.
  // Fault-class `#DB` (`kX86TrapSetRfBit`) sets `RF = 1` in the pushed `RFLAGS`
  // image while clearing `TF | RF` in active `RFLAGS` on IDT64 entry.
  const uint64_t saved_rip = cpu.pc;
  const uint64_t saved_rflags =
      MaterializeRflags(cpu) |
      ((!trap.is_interrupt && UnpackX86TrapSetRf(trap.code)) ? kX86RflagsRf : 0ULL);
  const uint8_t old_cpl = sysregs.Cpl();
  const X86SegDesc old_cs = sysregs.Seg(X86Seg::CS);
  const X86SegDesc old_ss = sysregs.Seg(X86Seg::SS);
  const uint64_t old_rsp = cpu.gpr[kRspIdx];

  uint8_t active_vec = UnpackX86TrapVector(trap.code);
  bool active_has_err = UnpackX86TrapHasErrorCode(trap.code);
  uint32_t active_err = UnpackX86TrapErrorCode(trap.code);
  bool active_is_interrupt = trap.is_interrupt;
  bool active_is_soft_int = !trap.is_interrupt && UnpackX86TrapIsSoftInt(trap.code);
  Addr active_tval = trap.tval;

  // Bounded escalation loop: primary -> (optional benign -> `#PF`) -> `#DF(0)` -> triple fault.
  for (int attempt = 0; attempt < 3; ++attempt) {
    if (!active_is_interrupt && !active_is_soft_int &&
        active_vec == static_cast<uint8_t>(X86Exception::PF)) {
      sysregs.SetCr2(active_tval);
    }

    const bool is_ext = active_is_interrupt;
    const uint32_t idt_err = MakeSelectorErrorCode(active_vec, /*is_idt=*/true, is_ext);
    const uint32_t gate_offset = static_cast<uint32_t>(active_vec) * 16U;

    TrapCause delivery_fault{};
    auto escalate = [&](const TrapCause& fault) -> bool {
      if (UnpackX86TrapVector(fault.code) == static_cast<uint8_t>(X86Exception::PF)) {
        sysregs.SetCr2(fault.tval);
      }
      return EscalateTrapFault(active_vec, active_is_interrupt, active_is_soft_int, fault,
                               active_vec, active_has_err, active_err, active_is_interrupt,
                               active_is_soft_int, active_tval);
    };

    // 1. IDT64 limit check and 16-byte gate fetch at CPL 0.
    if (gate_offset + 15U > sysregs.Idtr().limit) {
      delivery_fault = MakeX86Exception(X86Exception::GP, true, idt_err);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    std::array<uint8_t, 16> gate{};
    if (!ReadX86DescTableBytes(cpu, sysregs, mmu, sysregs.Idtr().base + gate_offset, gate.data(),
                               gate.size())) {
      delivery_fault = cpu.pending_trap;
      ClearTrap(cpu);
      if (!escalate(delivery_fault)) {
        return false;
      }
      continue;
    }

    const uint64_t off_lo = ReadLeU16(gate.data() + 0);
    const uint16_t target_sel = ReadLeU16(gate.data() + 2);
    const uint8_t ist = static_cast<uint8_t>(gate[4] & 0x07U);
    const uint8_t type_attr = gate[5];
    const uint8_t gate_type = static_cast<uint8_t>(type_attr & 0x0FU);
    const bool s_bit = (type_attr & 0x10U) != 0U;
    const uint8_t gate_dpl = static_cast<uint8_t>((type_attr >> 5) & 0x03U);
    const bool gate_present = (type_attr & 0x80U) != 0U;
    const uint64_t off_mid = ReadLeU16(gate.data() + 6);
    const uint64_t off_hi = ReadLeU32(gate.data() + 8);
    const uint64_t target_rip = off_lo | (off_mid << 16) | (off_hi << 32);

    if (s_bit || (gate_type != kIdtGateInterrupt64 && gate_type != kIdtGateTrap64)) {
      delivery_fault = MakeX86Exception(X86Exception::GP, true, idt_err);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    // 2. Software interrupt (`INT n`, `INT3`, `INTO`) DPL check against `old_cpl`.
    if (active_is_soft_int && old_cpl > gate_dpl) {
      delivery_fault = MakeX86Exception(X86Exception::GP, true, idt_err);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    if (!gate_present) {
      delivery_fault = MakeX86Exception(X86Exception::NP, true, idt_err);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    // 3. Validate target 64-bit code segment descriptor in GDT/LDT.
    if ((target_sel & 0xFFFCU) == 0U) {
      delivery_fault = MakeX86Exception(X86Exception::GP, true, is_ext ? 1U : 0U);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    X86SegDesc new_cs{};
    if (!FetchLegacySegDesc(cpu, sysregs, mmu, target_sel, is_ext, new_cs, delivery_fault)) {
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    const uint32_t cs_err = MakeSelectorErrorCode(target_sel, /*is_idt=*/false, is_ext);
    const uint8_t cs_dpl =
        static_cast<uint8_t>((new_cs.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
    const bool cs_conforming = (new_cs.flags & kSegTypeConforming) != 0U;
    const bool cs_valid_type = ((new_cs.flags & x86_seg_flag::kS) != 0U) &&
                               ((new_cs.flags & kSegTypeExecutable) != 0U) &&
                               ((new_cs.flags & x86_seg_flag::kL) != 0U) &&
                               ((new_cs.flags & x86_seg_flag::kDb) == 0U) && (cs_dpl <= old_cpl);

    if (!cs_valid_type) {
      delivery_fault = MakeX86Exception(X86Exception::GP, true, cs_err);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }
    if ((new_cs.flags & x86_seg_flag::kP) == 0U) {
      delivery_fault = MakeX86Exception(X86Exception::NP, true, cs_err);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }
    if (!IsCanonicalX86Addr(target_rip)) {
      delivery_fault = MakeX86Exception(X86Exception::GP, true, 0U);
      if (!escalate(delivery_fault)) {
        ClearTrap(cpu);
        return false;
      }
      continue;
    }

    const uint8_t new_cpl = cs_conforming ? old_cpl : cs_dpl;
    new_cs.selector = static_cast<uint16_t>((target_sel & 0xFFFCU) | new_cpl);

    // 4. Select stack pointer (`TSS64.IST[ist]` takes priority over `RSP[new_cpl]`,
    //    even when already in Ring 0; stack is unconditionally 16-byte aligned).
    const bool stack_switch = (ist != 0U) || (new_cpl < old_cpl);
    uint64_t new_rsp = old_rsp;

    if (stack_switch) {
      const uint32_t tss_off = (ist != 0U)
                                   ? (kTss64Ist1Offset + (static_cast<uint32_t>(ist - 1U) * 8U))
                                   : (kTss64Rsp0Offset + (static_cast<uint32_t>(new_cpl) * 8U));
      const uint32_t ts_err =
          MakeSelectorErrorCode(sysregs.Tr().selector, /*is_idt=*/false, is_ext);
      if (tss_off + 7U > sysregs.Tr().limit) {
        delivery_fault = MakeX86Exception(X86Exception::TS, true, ts_err);
        if (!escalate(delivery_fault)) {
          ClearTrap(cpu);
          return false;
        }
        continue;
      }

      std::array<uint8_t, 8> sp_bytes{};
      if (!ReadX86DescTableBytes(cpu, sysregs, mmu, sysregs.Tr().base + tss_off, sp_bytes.data(),
                                 sp_bytes.size())) {
        delivery_fault = cpu.pending_trap;
        ClearTrap(cpu);
        if (!escalate(delivery_fault)) {
          return false;
        }
        continue;
      }
      new_rsp = ReadLeU64(sp_bytes.data());
    }

    new_rsp &= ~0xFULL;

    // 5. Push 6-qword (with error code) or 5-qword frame atomically via
    //    `StoreBytes` so cross-page stack faults stay completely precise.
    const size_t frame_qwords = active_has_err ? 6U : 5U;
    const size_t frame_bytes = frame_qwords * 8U;
    const uint64_t frame_base = new_rsp - frame_bytes;

    std::array<uint8_t, 48> frame_buf{};
    size_t write_idx = 0U;
    auto push_qword = [&](uint64_t v) {
      std::memcpy(frame_buf.data() + write_idx, &v, 8U);
      write_idx += 8U;
    };
    if (active_has_err) {
      push_qword(static_cast<uint64_t>(active_err));
    }
    push_qword(saved_rip);
    push_qword(static_cast<uint64_t>(old_cs.selector));
    push_qword(saved_rflags);
    push_qword(old_rsp);
    push_qword(static_cast<uint64_t>(old_ss.selector));

    bool pushed = false;
    {
      ScopedCplSwitch target_priv(cpu, sysregs, mmu, new_cpl);
      pushed = mmu.StoreBytes(cpu, sysregs, frame_base, frame_buf.data(), frame_bytes,
                              /*is_ss_seg=*/true);
    }
    if (!pushed) {
      delivery_fault = cpu.pending_trap;
      ClearTrap(cpu);
      if (!escalate(delivery_fault)) {
        return false;
      }
      continue;
    }

    // 6. Commit all architectural state only after the frame push succeeds.
    cpu.gpr[kRspIdx] = frame_base;
    sysregs.SetSeg(X86Seg::CS, new_cs);
    if (stack_switch) {
      sysregs.SetSeg(X86Seg::SS, MakeFlatNullStackDesc(new_cpl));
    }
    sysregs.SetCpl(new_cpl);
    cpu.priv = (new_cpl == 3U) ? PrivMode::USER : PrivMode::SUPERVISOR;

    // Clear TF, RF, NT, VM, and AC (for SMAP) on every IDT64 entry; clear IF
    // only on Interrupt Gate (0xE) and preserve IF on Trap Gate (0xF).
    uint64_t new_rflags =
        saved_rflags & ~(kX86RflagsTf | kX86RflagsRf | kX86RflagsNt | kX86RflagsVm | kX86RflagsAc);
    if (gate_type == kIdtGateInterrupt64) {
      new_rflags &= ~kX86RflagsIf;
    }
    X86Rflags(cpu) = (new_rflags & kIa32eRflagsValidMask) | kX86RflagsReserved1;
    X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);

    cpu.pc = target_rip;
    cpu.next_pc = target_rip;
    cpu.reservation_valid = false;
    ClearTrap(cpu);
    mmu.SyncActiveTlb(cpu, sysregs);
    return true;
  }

  ClearTrap(cpu);
  return false;
}

bool ExecuteX86Iretq(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu) noexcept {
  ClearTrap(cpu);

  const uint8_t old_cpl = sysregs.Cpl();
  const uint64_t old_rflags = MaterializeRflags(cpu);
  const uint64_t old_iopl = (old_rflags & kX86RflagsIoplMask) >> kX86RflagsIoplShift;
  const uint64_t old_rsp = cpu.gpr[kRspIdx];

  // 1. Pop the 5-qword IA-32e interrupt return frame (`RIP/CS/RFLAGS/RSP/SS`).
  std::array<uint8_t, 40> frame_buf{};
  if (!mmu.LoadBytes(cpu, sysregs, old_rsp, frame_buf.data(), frame_buf.size(),
                     /*is_ss_seg=*/true)) {
    return false;
  }

  uint64_t new_rip = ReadLeU64(frame_buf.data() + 0);
  const uint16_t new_cs_sel = static_cast<uint16_t>(ReadLeU64(frame_buf.data() + 8) & 0xFFFFULL);
  const uint64_t popped_rflags = ReadLeU64(frame_buf.data() + 16);
  const uint64_t new_rsp = ReadLeU64(frame_buf.data() + 24);
  const uint16_t new_ss_sel = static_cast<uint16_t>(ReadLeU64(frame_buf.data() + 32) & 0xFFFFULL);

  // 2. Validate target `CS` descriptor and privilege transition.
  if ((new_cs_sel & 0xFFFCU) == 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
    return false;
  }

  X86SegDesc new_cs{};
  TrapCause fault{};
  if (!FetchLegacySegDesc(cpu, sysregs, mmu, new_cs_sel, /*is_ext=*/false, new_cs, fault)) {
    SetTrap(cpu, fault);
    return false;
  }

  const uint32_t cs_err = static_cast<uint32_t>(new_cs_sel & ~3U);
  const uint8_t new_cpl = static_cast<uint8_t>(new_cs_sel & 3U);
  const uint8_t cs_dpl =
      static_cast<uint8_t>((new_cs.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
  const bool cs_conforming = (new_cs.flags & kSegTypeConforming) != 0U;
  const bool cs_is_64 = (new_cs.flags & x86_seg_flag::kL) != 0U;
  const bool cs_dpl_ok = cs_conforming ? (cs_dpl <= new_cpl) : (cs_dpl == new_cpl);

  if (new_cpl < old_cpl || ((new_cs.flags & x86_seg_flag::kS) == 0U) ||
      ((new_cs.flags & kSegTypeExecutable) == 0U) || !cs_dpl_ok ||
      (cs_is_64 && ((new_cs.flags & x86_seg_flag::kDb) != 0U))) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, cs_err));
    return false;
  }
  if ((new_cs.flags & x86_seg_flag::kP) == 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::NP, true, cs_err));
    return false;
  }

  // 3. Validate target `RIP` canonicality (64-bit) or truncate to 32 bits (compat).
  if (cs_is_64) {
    if (!IsCanonicalX86Addr(new_rip)) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
      return false;
    }
  } else {
    new_rip &= 0xFFFF'FFFFULL;
  }

  // 4. Validate target `SS` selector and descriptor.
  X86SegDesc new_ss{};
  if ((new_ss_sel & 0xFFFCU) == 0U) {
    if (new_cpl == 3U || new_cpl != old_cpl || (new_ss_sel & 3U) != new_cpl) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
      return false;
    }
    new_ss = MakeFlatNullStackDesc(new_cpl);
  } else {
    if (!FetchLegacySegDesc(cpu, sysregs, mmu, new_ss_sel, /*is_ext=*/false, new_ss, fault)) {
      SetTrap(cpu, fault);
      return false;
    }
    const uint32_t ss_err = static_cast<uint32_t>(new_ss_sel & ~3U);
    const uint8_t ss_dpl =
        static_cast<uint8_t>((new_ss.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
    const bool ss_writable_data = ((new_ss.flags & x86_seg_flag::kS) != 0U) &&
                                  ((new_ss.flags & kSegTypeExecutable) == 0U) &&
                                  ((new_ss.flags & kSegTypeWritable) != 0U);
    if ((new_ss_sel & 3U) != new_cpl || !ss_writable_data || ss_dpl != new_cpl) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, ss_err));
      return false;
    }
    if ((new_ss.flags & x86_seg_flag::kP) == 0U) {
      SetTrap(cpu, MakeX86Exception(X86Exception::SS, true, ss_err));
      return false;
    }
  }

  // 5. Enforce architectural `RFLAGS` privilege rules (Intel SDM Vol. 2A `IRET`):
  //    - Clear `VM` and reserved bits; force reserved bit 1 = 1.
  //    - When `old_cpl > 0`, preserve `IOPL` from `old_rflags`.
  //    - When `old_cpl > old_iopl`, preserve `IF` from `old_rflags`.
  uint64_t applied_rflags = (popped_rflags & kIa32eRflagsValidMask) | kX86RflagsReserved1;
  if (old_cpl > 0U) {
    applied_rflags = (applied_rflags & ~kX86RflagsIoplMask) | (old_rflags & kX86RflagsIoplMask);
  }
  if (old_cpl > old_iopl) {
    applied_rflags = (applied_rflags & ~kX86RflagsIf) | (old_rflags & kX86RflagsIf);
  }

  // 6. Commit restored CPU, segment, privilege, and SoftTLB state.
  sysregs.SetSeg(X86Seg::CS, new_cs);
  sysregs.SetSeg(X86Seg::SS, new_ss);
  sysregs.SetCpl(new_cpl);
  cpu.priv = (new_cpl == 3U) ? PrivMode::USER : PrivMode::SUPERVISOR;
  cpu.gpr[kRspIdx] = new_rsp;
  cpu.pc = new_rip;
  cpu.next_pc = new_rip;
  X86Rflags(cpu) = applied_rflags;
  X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
  cpu.reservation_valid = false;
  ClearTrap(cpu);
  mmu.SyncActiveTlb(cpu, sysregs);
  return true;
}

bool ExecuteX86FarJumpCall(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, bool is_call,
                           uint8_t op_size, uint16_t new_sel, uint64_t new_off,
                           Addr next_linear) noexcept {
  ClearTrap(cpu);

  if (op_size != 2U && op_size != 4U && op_size != 8U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::UD));
    return false;
  }

  const X86SegDesc old_cs = sysregs.Seg(X86Seg::CS);
  const X86SegDesc old_ss = sysregs.Seg(X86Seg::SS);
  const bool caller_is_64 = (sysregs.ExecMode() == X86ExecMode::LONG_64);
  const uint8_t stack_sz = StackWidthOf(sysregs);
  const uint64_t stack_base = caller_is_64 ? 0ULL : old_ss.base;
  const uint64_t old_sp = MaskToWidthU64(cpu.gpr[kRspIdx], stack_sz);
  const uint64_t ret_off =
      caller_is_64 ? next_linear : MaskToWidthU64(next_linear - old_cs.base, op_size);

  // Real Mode (`CR0.PE == 0`): load `CS.base = new_sel << 4` without fetching a descriptor.
  if ((sysregs.Cr0() & kX86Cr0Pe) == 0ULL) {
    uint64_t new_sp = old_sp;
    if (is_call && !StoreFarFrameToStack(cpu, sysregs, mmu, stack_base, stack_sz, old_sp, op_size,
                                         old_cs.selector, ret_off, new_sp)) {
      return false;
    }

    const X86SegDesc new_cs{
        new_sel,
        static_cast<uint64_t>(new_sel) << 4,
        0xFFFFU,
        x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kTypeCodeReadExec,
    };
    const uint64_t target_linear = new_cs.base + MaskToWidthU64(new_off, op_size);
    if (is_call) {
      WriteStackPtr(cpu.gpr[kRspIdx], stack_sz, new_sp);
    }
    sysregs.SetSeg(X86Seg::CS, new_cs);
    cpu.pc = target_linear;
    cpu.next_pc = target_linear;
    cpu.reservation_valid = false;
    ClearTrap(cpu);
    return true;
  }

  // Protected / Compatibility / Long Mode (`CR0.PE == 1`).
  if ((new_sel & 0xFFFCU) == 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
    return false;
  }

  X86SegDesc new_cs{};
  TrapCause fault{};
  if (!FetchLegacySegDesc(cpu, sysregs, mmu, new_sel, /*is_ext=*/false, new_cs, fault)) {
    SetTrap(cpu, fault);
    return false;
  }

  const uint32_t cs_err = static_cast<uint32_t>(new_sel & ~3U);
  const uint8_t old_cpl = sysregs.Cpl();
  const uint8_t rpl = static_cast<uint8_t>(new_sel & 3U);
  const uint8_t cs_dpl =
      static_cast<uint8_t>((new_cs.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
  const bool is_code_data = (new_cs.flags & x86_seg_flag::kS) != 0U;
  const bool is_exec = (new_cs.flags & kSegTypeExecutable) != 0U;
  const bool cs_conforming = (new_cs.flags & kSegTypeConforming) != 0U;
  const bool is_lma = (sysregs.Efer() & kX86EferLma) != 0ULL;
  const bool cs_is_64 = is_lma && ((new_cs.flags & x86_seg_flag::kL) != 0U);
  const bool priv_ok = cs_conforming ? (cs_dpl <= old_cpl) : (rpl <= old_cpl && cs_dpl == old_cpl);

  if (!is_code_data || !is_exec || !priv_ok ||
      (cs_is_64 && ((new_cs.flags & x86_seg_flag::kDb) != 0U))) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, cs_err));
    return false;
  }
  if ((new_cs.flags & x86_seg_flag::kP) == 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::NP, true, cs_err));
    return false;
  }

  uint64_t target_linear = 0ULL;
  if (cs_is_64) {
    if (!IsCanonicalX86Addr(new_off)) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
      return false;
    }
    target_linear = new_off;
  } else {
    target_linear = new_cs.base + MaskToWidthU64(new_off, op_size);
  }

  // Push caller return frame only after all descriptor/target checks pass.
  uint64_t new_sp = old_sp;
  if (is_call && !StoreFarFrameToStack(cpu, sysregs, mmu, stack_base, stack_sz, old_sp, op_size,
                                       old_cs.selector, ret_off, new_sp)) {
    return false;
  }

  new_cs.selector = static_cast<uint16_t>((new_sel & 0xFFFCU) | old_cpl);
  if (is_call) {
    WriteStackPtr(cpu.gpr[kRspIdx], stack_sz, new_sp);
  }
  sysregs.SetSeg(X86Seg::CS, new_cs);
  cpu.pc = target_linear;
  cpu.next_pc = target_linear;
  cpu.reservation_valid = false;
  ClearTrap(cpu);
  mmu.SyncActiveTlb(cpu, sysregs);
  return true;
}

bool ExecuteX86Retf(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, uint8_t op_size,
                    uint16_t imm16) noexcept {
  ClearTrap(cpu);

  if (op_size != 2U && op_size != 4U && op_size != 8U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::UD));
    return false;
  }

  const uint8_t old_cpl = sysregs.Cpl();
  const X86SegDesc old_ss = sysregs.Seg(X86Seg::SS);
  const bool caller_is_64 = (sysregs.ExecMode() == X86ExecMode::LONG_64);
  const uint8_t stack_sz = StackWidthOf(sysregs);
  const uint64_t stack_base = caller_is_64 ? 0ULL : old_ss.base;
  const uint64_t old_sp = MaskToWidthU64(cpu.gpr[kRspIdx], stack_sz);
  const size_t pair_bytes = static_cast<size_t>(op_size) * 2U;

  // 1. Pop target `IP/EIP/RIP` and `CS` (`2 * op_size` bytes from `SS:SP/ESP/RSP`).
  uint64_t new_rip = 0ULL;
  uint16_t new_cs_sel = 0U;
  if (!LoadFarFrameFromStack(cpu, sysregs, mmu, stack_base, stack_sz, old_sp, op_size, new_rip,
                             new_cs_sel)) {
    return false;
  }

  // Real Mode (`CR0.PE == 0`): reload `CS.base = new_cs_sel << 4` with no descriptor lookup.
  if ((sysregs.Cr0() & kX86Cr0Pe) == 0ULL) {
    const X86SegDesc new_cs{
        new_cs_sel,
        static_cast<uint64_t>(new_cs_sel) << 4,
        0xFFFFU,
        x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kTypeCodeReadExec,
    };
    const uint64_t target_linear = new_cs.base + MaskToWidthU64(new_rip, op_size);
    const uint64_t new_sp =
        MaskToWidthU64(old_sp + pair_bytes + static_cast<uint64_t>(imm16), stack_sz);
    sysregs.SetSeg(X86Seg::CS, new_cs);
    WriteStackPtr(cpu.gpr[kRspIdx], stack_sz, new_sp);
    cpu.pc = target_linear;
    cpu.next_pc = target_linear;
    cpu.reservation_valid = false;
    ClearTrap(cpu);
    return true;
  }

  // 2. Validate target `CS` descriptor and privilege transition (`new_cpl >= old_cpl`).
  if ((new_cs_sel & 0xFFFCU) == 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
    return false;
  }

  X86SegDesc new_cs{};
  TrapCause fault{};
  if (!FetchLegacySegDesc(cpu, sysregs, mmu, new_cs_sel, /*is_ext=*/false, new_cs, fault)) {
    SetTrap(cpu, fault);
    return false;
  }

  const uint32_t cs_err = static_cast<uint32_t>(new_cs_sel & ~3U);
  const uint8_t new_cpl = static_cast<uint8_t>(new_cs_sel & 3U);
  const uint8_t cs_dpl =
      static_cast<uint8_t>((new_cs.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
  const bool cs_conforming = (new_cs.flags & kSegTypeConforming) != 0U;
  const bool is_lma = (sysregs.Efer() & kX86EferLma) != 0ULL;
  const bool cs_is_64 = is_lma && ((new_cs.flags & x86_seg_flag::kL) != 0U);
  const bool cs_dpl_ok = cs_conforming ? (cs_dpl <= new_cpl) : (cs_dpl == new_cpl);

  if (new_cpl < old_cpl || ((new_cs.flags & x86_seg_flag::kS) == 0U) ||
      ((new_cs.flags & kSegTypeExecutable) == 0U) || !cs_dpl_ok ||
      (cs_is_64 && ((new_cs.flags & x86_seg_flag::kDb) != 0U))) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, cs_err));
    return false;
  }
  if ((new_cs.flags & x86_seg_flag::kP) == 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::NP, true, cs_err));
    return false;
  }

  // 3. Validate target `RIP` canonicality (64-bit) or add `CS.base` (non-64).
  if (cs_is_64) {
    if (!IsCanonicalX86Addr(new_rip)) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
      return false;
    }
  } else {
    new_rip = new_cs.base + MaskToWidthU64(new_rip, op_size);
  }

  // 4. Same-privilege far return: simply advance `SP/ESP/RSP` past `IP`/`CS` + `imm16`.
  if (new_cpl == old_cpl) {
    sysregs.SetSeg(X86Seg::CS, new_cs);
    const uint64_t new_sp =
        MaskToWidthU64(old_sp + pair_bytes + static_cast<uint64_t>(imm16), stack_sz);
    WriteStackPtr(cpu.gpr[kRspIdx], stack_sz, new_sp);
    cpu.pc = new_rip;
    cpu.next_pc = new_rip;
    cpu.reservation_valid = false;
    ClearTrap(cpu);
    mmu.SyncActiveTlb(cpu, sysregs);
    return true;
  }

  // 5. Outer-privilege far return (`new_cpl > old_cpl`): pop outer `RSP`/`SS`.
  const uint64_t outer_sp =
      MaskToWidthU64(old_sp + pair_bytes + static_cast<uint64_t>(imm16), stack_sz);
  uint64_t popped_rsp = 0ULL;
  uint16_t new_ss_sel = 0U;
  if (!LoadFarFrameFromStack(cpu, sysregs, mmu, stack_base, stack_sz, outer_sp, op_size, popped_rsp,
                             new_ss_sel)) {
    return false;
  }

  X86SegDesc new_ss{};
  if ((new_ss_sel & 0xFFFCU) == 0U) {
    if (!is_lma || new_cpl == 3U || (new_ss_sel & 3U) != new_cpl) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
      return false;
    }
    new_ss = MakeFlatNullStackDesc(new_cpl);
  } else {
    if (!FetchLegacySegDesc(cpu, sysregs, mmu, new_ss_sel, /*is_ext=*/false, new_ss, fault)) {
      SetTrap(cpu, fault);
      return false;
    }
    const uint32_t ss_err = static_cast<uint32_t>(new_ss_sel & ~3U);
    const uint8_t ss_dpl =
        static_cast<uint8_t>((new_ss.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
    const bool ss_writable_data = ((new_ss.flags & x86_seg_flag::kS) != 0U) &&
                                  ((new_ss.flags & kSegTypeExecutable) == 0U) &&
                                  ((new_ss.flags & kSegTypeWritable) != 0U);
    if ((new_ss_sel & 3U) != new_cpl || !ss_writable_data || ss_dpl != new_cpl) {
      SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, ss_err));
      return false;
    }
    if ((new_ss.flags & x86_seg_flag::kP) == 0U) {
      SetTrap(cpu, MakeX86Exception(X86Exception::SS, true, ss_err));
      return false;
    }
  }

  // Null out any data segment registers (`DS`/`ES`/`FS`/`GS`) whose DPL < `new_cpl`.
  for (const X86Seg seg : {X86Seg::DS, X86Seg::ES, X86Seg::FS, X86Seg::GS}) {
    const X86SegDesc cur = sysregs.Seg(seg);
    const uint8_t seg_dpl =
        static_cast<uint8_t>((cur.flags & x86_seg_flag::kDplMask) >> x86_seg_flag::kDplShift);
    const bool is_conforming_code =
        ((cur.flags & kSegTypeExecutable) != 0U) && ((cur.flags & kSegTypeConforming) != 0U);
    if ((cur.selector & 0xFFFCU) != 0U && !is_conforming_code && seg_dpl < new_cpl) {
      X86SegDesc nulled{};
      sysregs.SetSeg(seg, nulled);
    }
  }

  sysregs.SetSeg(X86Seg::CS, new_cs);
  sysregs.SetSeg(X86Seg::SS, new_ss);
  sysregs.SetCpl(new_cpl);
  cpu.priv = (new_cpl == 3U) ? PrivMode::USER : PrivMode::SUPERVISOR;
  const uint8_t outer_stack_sz =
      cs_is_64 ? 8U : (((new_ss.flags & x86_seg_flag::kDb) != 0U) ? 4U : 2U);
  WriteStackPtr(cpu.gpr[kRspIdx], outer_stack_sz, popped_rsp + static_cast<uint64_t>(imm16));
  cpu.pc = new_rip;
  cpu.next_pc = new_rip;
  cpu.reservation_valid = false;
  ClearTrap(cpu);
  mmu.SyncActiveTlb(cpu, sysregs);
  return true;
}

bool ExecuteX86Syscall(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr next_rip) noexcept {
  ClearTrap(cpu);

  if (((sysregs.Efer() & kX86EferSce) == 0ULL) || (sysregs.ExecMode() != X86ExecMode::LONG_64)) {
    SetTrap(cpu, MakeX86Exception(X86Exception::UD));
    return false;
  }

  const uint64_t saved_rflags = MaterializeRflags(cpu);
  cpu.gpr[kRcxIdx] = next_rip;
  cpu.gpr[kR11Idx] = saved_rflags;

  const uint64_t lstar = sysregs.Lstar();
  cpu.pc = lstar;
  cpu.next_pc = lstar;
  X86Rflags(cpu) =
      ((saved_rflags & ~sysregs.Sfmask()) & kIa32eRflagsValidMask) | kX86RflagsReserved1;
  X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);

  const uint16_t cs_sel = static_cast<uint16_t>((sysregs.Star() >> 32) & 0xFFFCU);
  const uint16_t ss_sel = static_cast<uint16_t>((cs_sel + 8U) & 0xFFFFU);
  sysregs.SetSeg(X86Seg::CS, X86SegDesc{cs_sel, 0ULL, 0xFFFF'FFFFU,
                                        x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG |
                                            x86_seg_flag::kL | x86_seg_flag::kTypeCodeReadExec});
  sysregs.SetSeg(X86Seg::SS, X86SegDesc{ss_sel, 0ULL, 0xFFFF'FFFFU,
                                        x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG |
                                            x86_seg_flag::kDb | x86_seg_flag::kTypeDataReadWrite});

  sysregs.SetCpl(0U);
  cpu.priv = PrivMode::SUPERVISOR;
  mmu.SyncActiveTlb(cpu, sysregs);
  return true;
}

bool ExecuteX86Sysret(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, bool is_64bit) noexcept {
  ClearTrap(cpu);

  if (((sysregs.Efer() & kX86EferSce) == 0ULL) || (sysregs.ExecMode() != X86ExecMode::LONG_64)) {
    SetTrap(cpu, MakeX86Exception(X86Exception::UD));
    return false;
  }

  if (sysregs.Cpl() != 0U) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
    return false;
  }

  // SECURITY INVARIANT (Intel non-canonical SYSRET): validate `RCX` strictly
  // BEFORE modifying `CS`, `SS`, `RFLAGS`, or dropping `CPL` to Ring 3 so `#GP(0)`
  // is always delivered while still at CPL 0.
  const uint64_t target_rip = is_64bit ? cpu.gpr[kRcxIdx] : (cpu.gpr[kRcxIdx] & 0xFFFF'FFFFULL);
  if (is_64bit && !IsCanonicalX86Addr(target_rip)) {
    SetTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U));
    return false;
  }

  const uint16_t star_base = static_cast<uint16_t>((sysregs.Star() >> 48) & 0xFFFFU);
  const uint16_t cs_sel =
      static_cast<uint16_t>(((is_64bit ? (star_base + 16U) : star_base) & 0xFFFFU) | 3U);
  const uint16_t ss_sel = static_cast<uint16_t>(((star_base + 8U) & 0xFFFFU) | 3U);
  const uint32_t cs_mode_flag = is_64bit ? x86_seg_flag::kL : x86_seg_flag::kDb;

  sysregs.SetSeg(X86Seg::CS,
                 X86SegDesc{cs_sel, 0ULL, 0xFFFF'FFFFU,
                            x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG | cs_mode_flag |
                                (3U << x86_seg_flag::kDplShift) | x86_seg_flag::kTypeCodeReadExec});
  sysregs.SetSeg(X86Seg::SS, X86SegDesc{ss_sel, 0ULL, 0xFFFF'FFFFU,
                                        x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG |
                                            x86_seg_flag::kDb | (3U << x86_seg_flag::kDplShift) |
                                            x86_seg_flag::kTypeDataReadWrite});

  cpu.pc = target_rip;
  cpu.next_pc = target_rip;
  X86Rflags(cpu) = (cpu.gpr[kR11Idx] & kSysretRflagsMask) | kX86RflagsReserved1;
  X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);

  sysregs.SetCpl(3U);
  cpu.priv = PrivMode::USER;
  mmu.SyncActiveTlb(cpu, sysregs);
  return true;
}

}  // namespace prism
