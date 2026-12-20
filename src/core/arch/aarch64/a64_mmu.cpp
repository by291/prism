// =============================================================================
// core/arch/aarch64/a64_mmu.cpp — AArch64 Stage-1 MMU, 4-Bank SoftTLB & Atomics
// =============================================================================

#include "core/arch/aarch64/a64_mmu.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

#include "core/arch/aarch64/a64_trap.hpp"
#include "core/mmu/address_space.hpp"

namespace prism {
namespace {

uint64_t LoadLeBytes(const uint8_t* buf, size_t n) noexcept {
  uint64_t val = 0ULL;
  for (size_t i = 0; i < n; ++i) {
    val |= static_cast<uint64_t>(buf[i]) << (i * 8U);
  }
  return val;
}

void StoreLeBytes(uint8_t* buf, size_t n, uint64_t val) noexcept {
  for (size_t i = 0; i < n; ++i) {
    buf[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

template <typename T>
T ApplyLseOp(A64LseOp op, T old_val, T operand) noexcept {
  using S = std::make_signed_t<T>;
  switch (op) {
    case A64LseOp::ADD:
      return static_cast<T>(old_val + operand);
    case A64LseOp::CLR:
      return static_cast<T>(old_val & static_cast<T>(~operand));
    case A64LseOp::EOR:
      return static_cast<T>(old_val ^ operand);
    case A64LseOp::SET:
      return static_cast<T>(old_val | operand);
    case A64LseOp::SMAX:
      return (static_cast<S>(old_val) > static_cast<S>(operand)) ? old_val : operand;
    case A64LseOp::SMIN:
      return (static_cast<S>(old_val) < static_cast<S>(operand)) ? old_val : operand;
    case A64LseOp::UMAX:
      return (old_val > operand) ? old_val : operand;
    case A64LseOp::UMIN:
      return (old_val < operand) ? old_val : operand;
    case A64LseOp::SWP:
      return operand;
  }
  return old_val;
}

template <typename T>
uint64_t AtomicDramRmw(uint8_t* ptr, A64LseOp op, uint64_t operand) noexcept {
  std::atomic_ref<T> cell(*reinterpret_cast<T*>(ptr));
  T expected = cell.load(std::memory_order_acquire);
  const T rhs = static_cast<T>(operand);
  for (;;) {
    const T desired = ApplyLseOp<T>(op, expected, rhs);
    if (cell.compare_exchange_weak(expected, desired, std::memory_order_acq_rel,
                                   std::memory_order_acquire)) {
      return static_cast<uint64_t>(expected);
    }
  }
}

template <typename T>
uint64_t AtomicDramCas(uint8_t* ptr, uint64_t expected_val, uint64_t desired_val) noexcept {
  std::atomic_ref<T> cell(*reinterpret_cast<T*>(ptr));
  T expected = static_cast<T>(expected_val);
  const T desired = static_cast<T>(desired_val);
  (void)cell.compare_exchange_strong(expected, desired, std::memory_order_acq_rel,
                                     std::memory_order_acquire);
  return static_cast<uint64_t>(expected);
}

}  // namespace

A64Mmu::A64Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write,
               bool /*smp_mode*/)
    : bus_(bus), tlb_(tlb), on_code_page_write_(std::move(on_code_page_write)) {}

TlbBank A64Mmu::SelectBank(const CpuState& cpu, const A64SysRegBank& sysregs) const noexcept {
  if (!sysregs.SctlrEl1MmuEnabled()) {
    return TlbBank::MACHINE;
  }
  if (a64::CurrentEl(A64Pstate(cpu)) == 0U) {
    return TlbBank::USER;
  }
  return ((A64Pstate(cpu) & a64::kPstatePan) != 0ULL) ? TlbBank::SUPERVISOR
                                                      : TlbBank::SUPERVISOR_SUM;
}

void A64Mmu::SyncActiveTlb(CpuState& cpu, const A64SysRegBank& sysregs) noexcept {
  const TlbBank bank = SelectBank(cpu, sysregs);
  tlb_.SetActiveBank(bank);
  cpu.tlb_ptr = tlb_.Data();
}

void A64Mmu::FlushAllTlb() noexcept {
  tlb_.FlushAll();
  block_filter_lo_.Clear();
  block_filter_hi_.Clear();
}

void A64Mmu::FlushPagedTlb() noexcept {
  tlb_.FlushPaged();
  block_filter_lo_.Clear();
  block_filter_hi_.Clear();
}

void A64Mmu::FlushNonGlobalTlb() noexcept {
  tlb_.FlushNonGlobalPaged();
}

void A64Mmu::FlushTtbr0Tlb() noexcept {
  tlb_.FlushLowHalf();
  block_filter_lo_.Clear();
}

bool A64Mmu::FlushVaddrTlb(Addr vaddr, const A64SysRegBank& sysregs) noexcept {
  const bool high_half = ((vaddr >> 55) & 1ULL) != 0ULL;

  // Upgrade to a full paged TLB flush ONLY when `vaddr` may overlap an
  // actually cached L1/L2 block or >4 KiB granule range in the targeted TTBR
  // half. Unrelated 4 KiB `vmalloc`/`fixmap`/`ioremap`/user `TLBI VAE1IS`
  // operations miss the range filter and complete in O(1) single-slot time.
  const BlockRangeFilter& filter = high_half ? block_filter_hi_ : block_filter_lo_;
  if (filter.MayContain(vaddr)) {
    FlushPagedTlb();
    return true;
  }

  uint8_t page_shift = DecodeA64GranuleShift(sysregs.TcrEl1(), high_half);
  if (page_shift == 0U) {
    page_shift = 12U;
  }

  const uint64_t granule_size = uint64_t{1} << page_shift;
  const Addr aligned_va = vaddr & ~(granule_size - 1ULL);
  const uint64_t num_4k_slots = granule_size >> kPageShift;
  for (uint64_t i = 0; i < num_4k_slots; ++i) {
    tlb_.FlushVaddr(aligned_va + (i << kPageShift));
  }
  return page_shift > 12U;
}

A64WalkConfig A64Mmu::MakeWalkConfig(const CpuState& cpu, const A64SysRegBank& sysregs,
                                     bool unprivileged, bool is_cache_maint) const noexcept {
  A64WalkConfig cfg{};
  cfg.ttbr0_el1 = sysregs.Ttbr0El1();
  cfg.ttbr1_el1 = sysregs.Ttbr1El1();
  cfg.tcr_el1 = sysregs.TcrEl1();
  cfg.mair_el1 = sysregs.MairEl1();
  cfg.sctlr_el1 = sysregs.SctlrEl1();
  cfg.current_el = a64::CurrentEl(A64Pstate(cpu));
  cfg.unprivileged = unprivileged;
  cfg.pan = (A64Pstate(cpu) & a64::kPstatePan) != 0ULL;
  cfg.is_cache_maint = is_cache_maint;
  return cfg;
}

bool A64Mmu::IsPageWatchedForData(Addr vaddr, uint8_t el,
                                  const A64SysRegBank& sysregs) const noexcept {
  if (watchpoints_ != nullptr && !watchpoints_->empty()) {
    const std::span<const Watchpoint> wps(*watchpoints_);
    if (WatchpointsCoverPage(wps, vaddr, /*is_write=*/false) ||
        WatchpointsCoverPage(wps, vaddr, /*is_write=*/true)) {
      return true;
    }
    const Addr canon_va = a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1());
    if (canon_va != vaddr && (WatchpointsCoverPage(wps, canon_va, /*is_write=*/false) ||
                              WatchpointsCoverPage(wps, canon_va, /*is_write=*/true))) {
      return true;
    }
  }
  return sysregs.DebugUnit().HasDataWatchOnPage(vaddr, el, sysregs.TcrEl1());
}

bool A64Mmu::ValidateFetchAccess(const CpuState& cpu, const A64SysRegBank& sysregs,
                                 Addr pc) const noexcept {
  const Addr canon_pc = a64::CanonicalizeA64Pc(pc, sysregs.TcrEl1());
  if ((canon_pc & 3ULL) != 0ULL) {
    return false;
  }
  if (!sysregs.SctlrEl1MmuEnabled()) {
    return bus_.IsPhysMapped(canon_pc, 4U);
  }
  const A64WalkConfig cfg = MakeWalkConfig(cpu, sysregs, /*unprivileged=*/false);
  const A64WalkResult walk = WalkVmsa64Stage1(bus_, cfg, canon_pc, A64AccessType::FETCH);
  return walk.ok && bus_.IsPhysMapped(walk.paddr, 4U);
}

bool A64Mmu::CheckWatchpoint(const A64SysRegBank& sysregs, Addr vaddr, size_t len, bool is_read,
                             bool is_write, WatchpointHit* watch_hit_out) noexcept {
  if (watchpoints_ == nullptr || watchpoints_->empty() || suppress_watchpoints_once_ || len == 0U) {
    return false;
  }

  WatchpointHit hit{};
  const std::span<const Watchpoint> wps(*watchpoints_);
  if (MatchWatchpoint(wps, vaddr, static_cast<uint64_t>(len), is_read, is_write, hit)) {
    if (watch_hit_out != nullptr) {
      *watch_hit_out = hit;
    }
    return true;
  }

  // Also match against the TBI-canonicalized VA so Host GDB watchpoints set on
  // an untagged canonical address still take priority over Guest `DBGWVR` when
  // accessed via a tagged pointer (`TCR_EL1.TBI0` / `TBI1`).
  const Addr canon_va = a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1());
  if (canon_va != vaddr &&
      MatchWatchpoint(wps, canon_va, static_cast<uint64_t>(len), is_read, is_write, hit)) {
    if (watch_hit_out != nullptr) {
      *watch_hit_out = hit;
    }
    return true;
  }
  return false;
}

bool A64Mmu::CheckGuestDataWatchpoint(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                                      size_t size, bool is_read, bool is_write,
                                      bool iss_wnr) const noexcept {
  const A64DebugUnit& dbg = sysregs.DebugUnit();
  if (!dbg.HasAnyData()) {
    return false;
  }

  const uint64_t pstate = A64Pstate(cpu);
  const uint8_t el = a64::CurrentEl(pstate);
  Addr matched_raw_va = 0ULL;
  if (!dbg.MatchData(vaddr, size, is_read, is_write, el, pstate, sysregs.TcrEl1(),
                     matched_raw_va)) {
    return false;
  }

  const A64Ec ec = (el == 0U) ? A64Ec::WATCHPOINT_LOWER : A64Ec::WATCHPOINT_SAME;
  const uint32_t iss = kA64DebugIssFsc | (iss_wnr ? kA64DataAbortWnr : 0U);
  cpu.trap_pending = true;
  cpu.pending_trap = MakeA64SyncTrap(ec, iss, matched_raw_va);
  return true;
}

void A64Mmu::RaiseDataFault(CpuState& cpu, const A64WalkResult& walk,
                            Addr raw_vaddr) const noexcept {
  cpu.trap_pending = true;
  cpu.pending_trap = MakeA64SyncTrap(walk.ec, walk.iss, raw_vaddr);
}

void A64Mmu::RaiseAlignmentFault(CpuState& cpu, Addr raw_vaddr, bool is_write,
                                 bool is_cache_maint) const noexcept {
  const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
  const A64Ec ec = from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME;
  const uint32_t iss = static_cast<uint32_t>(A64Fsc::ALIGNMENT) |
                       (is_write ? kA64DataAbortWnr : 0U) | (is_cache_maint ? kA64DataAbortCm : 0U);
  cpu.trap_pending = true;
  cpu.pending_trap = MakeA64SyncTrap(ec, iss, raw_vaddr);
}

void A64Mmu::NotifyCodePageWrite(Addr paddr) const noexcept {
  if (on_code_page_write_ && bus_.IsCodePage(paddr)) {
    on_code_page_write_(paddr);
  }
}

bool A64Mmu::TranslateDataBytePage(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                                   A64AccessType access, bool unprivileged, bool is_cache_maint,
                                   bool allow_tlb_install, A64WalkResult& out) noexcept {
  if (!sysregs.SctlrEl1MmuEnabled()) {
    out = A64WalkResult{};
    out.ok = true;
    out.paddr = vaddr;
    out.canonical_vaddr = vaddr;
    out.page_shift = 12U;
    out.level = 3U;
    out.is_global = true;
    // Bare MMU-off accesses to DRAM are Normal; non-DRAM MMIO is Device.
    uint8_t* const host_ptr = bus_.DramHostPtr(vaddr & ~kPageMask, kPageSize);
    out.is_device = (host_ptr == nullptr);
    out.readable = true;
    out.writable = true;
    out.executable = true;

    // When MMU is off, `TlbBank::MACHINE` is shared across EL0 and EL1, so
    // skip installing tags whenever either EL0 or EL1 watches this page.
    if (allow_tlb_install && host_ptr != nullptr && !unprivileged &&
        !IsPageWatchedForData(vaddr, /*el=*/0U, sysregs) &&
        !IsPageWatchedForData(vaddr, /*el=*/1U, sysregs)) {
      uint8_t mask = SoftTlb::kTagRead;
      if (!bus_.IsCodePage(vaddr)) {
        mask |= SoftTlb::kTagWrite;
      }
      tlb_.InstallTags(vaddr & ~kPageMask, host_ptr, mask, /*is_global=*/true,
                       /*is_superpage=*/false);
    }
    return true;
  }

  const A64WalkConfig cfg = MakeWalkConfig(cpu, sysregs, unprivileged, is_cache_maint);
  out = WalkVmsa64Stage1(bus_, cfg, vaddr, access);
  if (!out.ok) {
    return false;
  }

  // Strictly enforce `SoftTlb` eligibility rules:
  //   1. Never install `MAIR_EL1` Device memory or non-DRAM pages into `SoftTlb`.
  //   2. Route unprivileged (`LDTR`/`STTR`) walks into `TlbBank::USER` (exact
  //      EL0 permission semantics) instead of the active EL1 bank.
  //   3. Always install the canonical untagged VA (`out.canonical_vaddr`) so
  //      `TLBI VAE1` always hits the exact installed tag.
  //   4. Never install data tags for any page covered by a Host GDB watchpoint
  //      or Guest `DBGWVR/WCR` watchpoint for the target bank's EL.
  const uint8_t target_el = unprivileged ? 0U : a64::CurrentEl(A64Pstate(cpu));
  if (allow_tlb_install && !out.is_device && !IsPageWatchedForData(vaddr, target_el, sysregs)) {
    const Addr page_pa = out.paddr & ~kPageMask;
    uint8_t* const host_ptr = bus_.DramHostPtr(page_pa, kPageSize);
    if (host_ptr != nullptr) {
      uint8_t tag_mask = 0U;
      if (out.readable) {
        tag_mask |= SoftTlb::kTagRead;
      }
      if (out.writable && !bus_.IsCodePage(page_pa)) {
        tag_mask |= SoftTlb::kTagWrite;
      }
      if (out.executable) {
        tag_mask |= SoftTlb::kTagExec;
      }
      if (tag_mask != 0U) {
        const uint8_t eff_shift = out.EffectiveBlockShift();
        const bool is_super = out.is_block || (eff_shift > kPageShift);
        if (is_super) {
          if (((out.canonical_vaddr >> 55) & 1ULL) != 0ULL) {
            block_filter_hi_.Record(out.canonical_vaddr, eff_shift);
          } else {
            block_filter_lo_.Record(out.canonical_vaddr, eff_shift);
          }
        }
        const TlbBank target_bank = unprivileged ? TlbBank::USER : SelectBank(cpu, sysregs);
        tlb_.InstallTagsInBank(target_bank, out.canonical_vaddr & ~kPageMask, host_ptr, tag_mask,
                               out.is_global, is_super, is_super ? eff_shift : 0U);
      }
    }
  }

  return true;
}

A64FetchTranslation A64Mmu::TranslateFetch(const CpuState& cpu, const A64SysRegBank& sysregs,
                                           Addr vaddr) noexcept {
  A64FetchTranslation res{};
  const Addr canon_pc = a64::CanonicalizeA64Pc(vaddr, sysregs.TcrEl1());
  if ((canon_pc & 3ULL) != 0ULL) {
    res.ok = false;
    res.trap = MakeA64SyncTrap(A64Ec::PC_ALIGN, 0U, vaddr);
    return res;
  }

  if (!sysregs.SctlrEl1MmuEnabled()) {
    res.ok = true;
    res.paddr = canon_pc;
    res.is_global = true;
    res.is_superpage = false;
    return res;
  }

  // O(1) SoftTLB execute-tag fast path: avoids a 4-level page-table walk on
  // every TB lookup and every instruction fetch inside `TranslateBlock`.
  const TlbBank bank = SelectBank(cpu, sysregs);
  const Addr page_va = canon_pc & ~kPageMask;
  const SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_pc);
  if (slot.exec_tag == page_va) {
    const uintptr_t host_addr = static_cast<uintptr_t>(canon_pc) + slot.host_addend;
    const uintptr_t dram_base_host =
        reinterpret_cast<uintptr_t>(bus_.DramHostPtr(bus_.DramBase(), 0U));
    res.ok = true;
    res.paddr = bus_.DramBase() + static_cast<uint64_t>(host_addr - dram_base_host);
    res.is_global = tlb_.IsSlotGlobal(bank, canon_pc);
    res.is_superpage = tlb_.IsSlotSuperpage(bank, canon_pc);
    res.superpage_shift = res.is_superpage ? tlb_.SlotSuperpageShift(bank, canon_pc) : 0U;
    return res;
  }

  const A64WalkConfig cfg = MakeWalkConfig(cpu, sysregs, /*unprivileged=*/false);
  const A64WalkResult walk = WalkVmsa64Stage1(bus_, cfg, canon_pc, A64AccessType::FETCH);
  if (!walk.ok) {
    res.ok = false;
    res.trap = MakeA64SyncTrap(walk.ec, walk.iss, vaddr);
    return res;
  }

  const uint8_t eff_shift = walk.EffectiveBlockShift();
  const bool is_super = walk.is_block || (eff_shift > kPageShift);

  // Install Normal DRAM executable pages into `SoftTlb` (keeping `exec_tag`
  // populated even when GDB watchpoints are active, since watchpoints only
  // suppress data `read_tag`/`write_tag`).
  if (!walk.is_device) {
    const Addr page_pa = walk.paddr & ~kPageMask;
    uint8_t* const host_ptr = bus_.DramHostPtr(page_pa, kPageSize);
    if (host_ptr != nullptr) {
      uint8_t tag_mask = SoftTlb::kTagExec;
      if (walk.readable &&
          !IsPageWatchedForData(canon_pc, a64::CurrentEl(A64Pstate(cpu)), sysregs)) {
        tag_mask |= SoftTlb::kTagRead;
      }
      if (is_super) {
        if (((walk.canonical_vaddr >> 55) & 1ULL) != 0ULL) {
          block_filter_hi_.Record(walk.canonical_vaddr, eff_shift);
        } else {
          block_filter_lo_.Record(walk.canonical_vaddr, eff_shift);
        }
      }
      tlb_.InstallTagsInBank(bank, page_va, host_ptr, tag_mask, walk.is_global, is_super,
                             is_super ? eff_shift : 0U);
    }
  }

  res.ok = true;
  res.paddr = walk.paddr;
  res.is_global = walk.is_global;
  res.is_superpage = is_super;
  res.superpage_shift = is_super ? eff_shift : 0U;
  return res;
}

bool A64Mmu::FetchInsn(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                       uint32_t& insn_out, TrapCause& fault_out) noexcept {
  const Addr canon_pc = a64::CanonicalizeA64Pc(vaddr, sysregs.TcrEl1());
  if ((canon_pc & 3ULL) != 0ULL) {
    fault_out = MakeA64SyncTrap(A64Ec::PC_ALIGN, 0U, vaddr);
    return false;
  }

  if (sysregs.SctlrEl1MmuEnabled()) {
    const TlbBank bank = SelectBank(cpu, sysregs);
    const SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_pc);
    if (slot.exec_tag == (canon_pc & ~kPageMask)) {
      const uintptr_t host_addr = static_cast<uintptr_t>(canon_pc) + slot.host_addend;
      std::memcpy(&insn_out, reinterpret_cast<const uint8_t*>(host_addr), 4U);
      return true;
    }
  }

  const A64FetchTranslation tr = TranslateFetch(cpu, sysregs, vaddr);
  if (!tr.ok) {
    fault_out = tr.trap;
    return false;
  }

  if (uint8_t* const host_ptr = bus_.DramHostPtr(tr.paddr, 4U); host_ptr != nullptr) {
    std::memcpy(&insn_out, host_ptr, 4U);
    return true;
  }

  uint64_t raw = 0ULL;
  if (!bus_.ReadPhys(tr.paddr, 4U, raw)) {
    const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
    fault_out = MakeA64SyncTrap(from_el0 ? A64Ec::INSN_ABORT_LOWER : A64Ec::INSN_ABORT_SAME,
                                static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr);
    return false;
  }
  insn_out = static_cast<uint32_t>(raw);
  return true;
}

bool A64Mmu::Load(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, MemWidth width,
                  uint64_t& val_out, bool unprivileged, bool require_aligned,
                  WatchpointHit* watch_hit_out) noexcept {
  const uint8_t bytes = MemWidthBytes(width);
  const bool unaligned = (bytes > 1U) && ((vaddr & (bytes - 1U)) != 0ULL);

  if (CheckWatchpoint(sysregs, vaddr, bytes, /*is_read=*/true, /*is_write=*/false, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }

  if (unaligned && (require_aligned || sysregs.SctlrEl1AlignCheck())) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
    return false;
  }

  const bool crosses_page = ((vaddr & kPageMask) + bytes) > kPageSize;
  if (!crosses_page) {
    // O(1) SoftTLB fast path for `LDTR` (`TlbBank::USER`), `LDAR`, and slow-path
    // DRAM loads when MMU is enabled and no Host/Guest data watchpoints cover
    // this page.
    if (sysregs.SctlrEl1MmuEnabled() &&
        !IsPageWatchedForData(vaddr, a64::CurrentEl(A64Pstate(cpu)), sysregs)) {
      const TlbBank bank = unprivileged ? TlbBank::USER : SelectBank(cpu, sysregs);
      const Addr canon_va = a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1());
      const SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_va);
      if (slot.read_tag == (canon_va & ~kPageMask)) {
        const uintptr_t host_addr = static_cast<uintptr_t>(canon_va) + slot.host_addend;
        uint64_t raw = 0ULL;
        std::memcpy(&raw, reinterpret_cast<const uint8_t*>(host_addr), bytes);
        val_out = NormalizeLoadValue(width, raw);
        return true;
      }
    }

    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::LOAD, unprivileged, false,
                               /*allow_tlb_install=*/true, walk)) {
      RaiseDataFault(cpu, walk, vaddr);
      return false;
    }
    if (unaligned && walk.is_device) {
      RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
      return false;
    }
    if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, bytes, /*is_read=*/true, /*is_write=*/false,
                                 /*iss_wnr=*/false)) {
      return false;
    }

    if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, bytes); host_ptr != nullptr) {
      uint64_t raw = 0ULL;
      std::memcpy(&raw, host_ptr, bytes);
      val_out = NormalizeLoadValue(width, raw);
      return true;
    }

    uint64_t raw = 0ULL;
    if (!bus_.ReadPhys(walk.paddr, bytes, raw)) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap =
          MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr);
      return false;
    }
    val_out = NormalizeLoadValue(width, raw);
    return true;
  }

  // Unaligned cross-page Normal-memory load: translate both pages first!
  const size_t first_len = static_cast<size_t>(kPageSize - (vaddr & kPageMask));
  const size_t second_len = bytes - first_len;
  A64WalkResult w0{};
  A64WalkResult w1{};
  if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::LOAD, unprivileged, false, false,
                             w0)) {
    RaiseDataFault(cpu, w0, vaddr);
    return false;
  }
  if (w0.is_device) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
    return false;
  }
  if (!TranslateDataBytePage(cpu, sysregs, vaddr + first_len, A64AccessType::LOAD, unprivileged,
                             false, false, w1)) {
    RaiseDataFault(cpu, w1, vaddr + first_len);
    return false;
  }
  if (w1.is_device) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
    return false;
  }
  if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, bytes, /*is_read=*/true, /*is_write=*/false,
                               /*iss_wnr=*/false)) {
    return false;
  }

  std::array<uint8_t, 8> buf{};
  for (size_t i = 0; i < first_len; ++i) {
    uint64_t b = 0ULL;
    if (!bus_.ReadPhys(w0.paddr + i, 1U, b)) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap =
          MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr + i);
      return false;
    }
    buf[i] = static_cast<uint8_t>(b);
  }
  for (size_t i = 0; i < second_len; ++i) {
    uint64_t b = 0ULL;
    if (!bus_.ReadPhys(w1.paddr + i, 1U, b)) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap =
          MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr + first_len + i);
      return false;
    }
    buf[first_len + i] = static_cast<uint8_t>(b);
  }

  val_out = NormalizeLoadValue(width, LoadLeBytes(buf.data(), bytes));
  return true;
}

bool A64Mmu::Store(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, MemWidth width,
                   uint64_t val, bool unprivileged, bool require_aligned,
                   WatchpointHit* watch_hit_out) noexcept {
  const uint8_t bytes = MemWidthBytes(width);
  const bool unaligned = (bytes > 1U) && ((vaddr & (bytes - 1U)) != 0ULL);

  if (CheckWatchpoint(sysregs, vaddr, bytes, /*is_read=*/false, /*is_write=*/true, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }

  if (unaligned && (require_aligned || sysregs.SctlrEl1AlignCheck())) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }

  const bool crosses_page = ((vaddr & kPageMask) + bytes) > kPageSize;
  if (!crosses_page) {
    // O(1) SoftTLB fast path for `STTR` (`TlbBank::USER`, e.g. Linux
    // `copy_to_user`) and `STLR`. `write_tag` is never installed on Device,
    // marked code pages, or watched pages, so a hit is guaranteed safe.
    if (sysregs.SctlrEl1MmuEnabled() &&
        !IsPageWatchedForData(vaddr, a64::CurrentEl(A64Pstate(cpu)), sysregs)) {
      const TlbBank bank = unprivileged ? TlbBank::USER : SelectBank(cpu, sysregs);
      const Addr canon_va = a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1());
      SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_va);
      if (std::atomic_ref<uint64_t>(slot.write_tag).load(std::memory_order_relaxed) ==
          (canon_va & ~kPageMask)) {
        const uintptr_t host_addr = static_cast<uintptr_t>(canon_va) + slot.host_addend;
        std::memcpy(reinterpret_cast<uint8_t*>(host_addr), &val, bytes);
        return true;
      }
    }

    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::STORE, unprivileged, false,
                               /*allow_tlb_install=*/true, walk)) {
      RaiseDataFault(cpu, walk, vaddr);
      return false;
    }
    if (unaligned && walk.is_device) {
      RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
      return false;
    }
    if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, bytes, /*is_read=*/false, /*is_write=*/true,
                                 /*iss_wnr=*/true)) {
      return false;
    }

    if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, bytes); host_ptr != nullptr) {
      std::memcpy(host_ptr, &val, bytes);
      NotifyCodePageWrite(walk.paddr);
      return true;
    }

    if (!bus_.WritePhys(walk.paddr, bytes, val)) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap =
          MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr);
      return false;
    }
    NotifyCodePageWrite(walk.paddr);
    return true;
  }

  // Cross-page unaligned store: translate BOTH pages before writing a single
  // byte so page-2 faults leave page 1 completely untouched.
  const size_t first_len = static_cast<size_t>(kPageSize - (vaddr & kPageMask));
  const size_t second_len = bytes - first_len;
  A64WalkResult w0{};
  A64WalkResult w1{};
  if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::STORE, unprivileged, false, false,
                             w0)) {
    RaiseDataFault(cpu, w0, vaddr);
    return false;
  }
  if (w0.is_device) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }
  if (!TranslateDataBytePage(cpu, sysregs, vaddr + first_len, A64AccessType::STORE, unprivileged,
                             false, false, w1)) {
    RaiseDataFault(cpu, w1, vaddr + first_len);
    return false;
  }
  if (w1.is_device) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }
  if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, bytes, /*is_read=*/false, /*is_write=*/true,
                               /*iss_wnr=*/true)) {
    return false;
  }

  std::array<uint8_t, 8> buf{};
  StoreLeBytes(buf.data(), bytes, val);
  for (size_t i = 0; i < first_len; ++i) {
    if (!bus_.WritePhys(w0.paddr + i, 1U, buf[i])) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap = MakeA64SyncTrap(
          from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr + i);
      return false;
    }
  }
  for (size_t i = 0; i < second_len; ++i) {
    if (!bus_.WritePhys(w1.paddr + i, 1U, buf[first_len + i])) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap = MakeA64SyncTrap(
          from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr + first_len + i);
      return false;
    }
  }
  NotifyCodePageWrite(w0.paddr);
  NotifyCodePageWrite(w1.paddr);
  return true;
}

bool A64Mmu::LoadBytes(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                       size_t len, bool require_aligned, WatchpointHit* watch_hit_out) noexcept {
  if (len == 0U) {
    return true;
  }
  if (CheckWatchpoint(sysregs, vaddr, len, /*is_read=*/true, /*is_write=*/false, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }
  const bool unaligned = (len > 1U) && ((vaddr & (len - 1U)) != 0ULL);
  if (unaligned && (require_aligned || sysregs.SctlrEl1AlignCheck())) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
    return false;
  }

  // Single-page SoftTLB fast path for 128-bit `LDR Q` / `LD1` vector loads.
  const bool single_page = ((vaddr & kPageMask) + len) <= kPageSize;
  if (single_page && sysregs.SctlrEl1MmuEnabled() &&
      !IsPageWatchedForData(vaddr, a64::CurrentEl(A64Pstate(cpu)), sysregs)) {
    const TlbBank bank = SelectBank(cpu, sysregs);
    const Addr canon_va = a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1());
    const SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_va);
    if (slot.read_tag == (canon_va & ~kPageMask)) {
      const uintptr_t host_addr = static_cast<uintptr_t>(canon_va) + slot.host_addend;
      std::memcpy(dst, reinterpret_cast<const uint8_t*>(host_addr), len);
      return true;
    }
  }

  // Two-pass translation ensures every touched page passes permission &
  // Device-alignment checks before Guest watchpoints or memory reads occur.
  struct Span {
    Addr paddr;
    size_t offset;
    size_t chunk;
  };
  std::array<Span, 4> spans{};
  size_t span_count = 0U;
  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, cur_va, A64AccessType::LOAD, false, false, true,
                               walk)) {
      RaiseDataFault(cpu, walk, cur_va);
      return false;
    }
    if (unaligned && walk.is_device) {
      RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
      return false;
    }
    if (span_count < spans.size()) {
      spans[span_count++] = Span{walk.paddr, done, chunk};
    }
    done += chunk;
  }

  if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, len, /*is_read=*/true, /*is_write=*/false,
                               /*iss_wnr=*/false)) {
    return false;
  }

  for (size_t s = 0U; s < span_count; ++s) {
    if (uint8_t* const host_ptr = bus_.DramHostPtr(spans[s].paddr, spans[s].chunk);
        host_ptr != nullptr) {
      std::memcpy(dst + spans[s].offset, host_ptr, spans[s].chunk);
      continue;
    }
    for (size_t i = 0U; i < spans[s].chunk; ++i) {
      uint64_t b = 0ULL;
      if (!bus_.ReadPhys(spans[s].paddr + i, 1U, b)) {
        const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
        cpu.trap_pending = true;
        cpu.pending_trap = MakeA64SyncTrap(
            from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
            static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr + spans[s].offset + i);
        return false;
      }
      dst[spans[s].offset + i] = static_cast<uint8_t>(b);
    }
  }
  return true;
}

bool A64Mmu::StoreBytes(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, const uint8_t* src,
                        size_t len, bool require_aligned, WatchpointHit* watch_hit_out) noexcept {
  if (len == 0U) {
    return true;
  }
  if (CheckWatchpoint(sysregs, vaddr, len, /*is_read=*/false, /*is_write=*/true, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }
  const bool unaligned = (len > 1U) && ((vaddr & (len - 1U)) != 0ULL);
  if (unaligned && (require_aligned || sysregs.SctlrEl1AlignCheck())) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }

  // Single-page SoftTLB fast path for 128-bit `STR Q` / `ST1` vector stores.
  const bool single_page = ((vaddr & kPageMask) + len) <= kPageSize;
  if (single_page && sysregs.SctlrEl1MmuEnabled() &&
      !IsPageWatchedForData(vaddr, a64::CurrentEl(A64Pstate(cpu)), sysregs)) {
    const TlbBank bank = SelectBank(cpu, sysregs);
    const Addr canon_va = a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1());
    SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_va);
    if (std::atomic_ref<uint64_t>(slot.write_tag).load(std::memory_order_relaxed) ==
        (canon_va & ~kPageMask)) {
      const uintptr_t host_addr = static_cast<uintptr_t>(canon_va) + slot.host_addend;
      std::memcpy(reinterpret_cast<uint8_t*>(host_addr), src, len);
      return true;
    }
  }

  // Two-pass translation ensures every touched page passes permission &
  // Device-alignment checks before any byte is written.
  struct Span {
    Addr paddr;
    size_t offset;
    size_t chunk;
  };
  std::array<Span, 4> spans{};
  size_t span_count = 0U;
  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, cur_va, A64AccessType::STORE, false, false, true,
                               walk)) {
      RaiseDataFault(cpu, walk, cur_va);
      return false;
    }
    if (unaligned && walk.is_device) {
      RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
      return false;
    }
    if (span_count < spans.size()) {
      spans[span_count++] = Span{walk.paddr, done, chunk};
    }
    done += chunk;
  }

  if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, len, /*is_read=*/false, /*is_write=*/true,
                               /*iss_wnr=*/true)) {
    return false;
  }

  for (size_t s = 0; s < span_count; ++s) {
    for (size_t i = 0; i < spans[s].chunk; ++i) {
      if (!bus_.WritePhys(spans[s].paddr + i, 1U, src[spans[s].offset + i])) {
        const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
        cpu.trap_pending = true;
        cpu.pending_trap =
            MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                            static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr,
                            vaddr + spans[s].offset + i);
        return false;
      }
    }
    NotifyCodePageWrite(spans[s].paddr);
  }
  return true;
}

bool A64Mmu::DcZva(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                   WatchpointHit* watch_hit_out) noexcept {
  constexpr size_t kZvaBytes = 64U;
  const Addr aligned_va = vaddr & ~(static_cast<Addr>(kZvaBytes) - 1ULL);
  if (CheckWatchpoint(sysregs, aligned_va, kZvaBytes, /*is_read=*/false, /*is_write=*/true,
                      watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }

  // `DC ZVA` sets `WnR = 1, CM = 0` per ARMv8-A §D13.2.37 and raises Alignment
  // Fault (`DFSC = 0x21`) if targeting Device memory.
  A64WalkResult walk{};
  if (!TranslateDataBytePage(cpu, sysregs, aligned_va, A64AccessType::STORE, false,
                             /*is_cache_maint=*/false, true, walk)) {
    RaiseDataFault(cpu, walk, vaddr);
    return false;
  }
  if (walk.is_device) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true, /*is_cache_maint=*/false);
    return false;
  }
  if (CheckGuestDataWatchpoint(cpu, sysregs, aligned_va, kZvaBytes, /*is_read=*/false,
                               /*is_write=*/true, /*iss_wnr=*/true)) {
    return false;
  }

  uint8_t* const ptr = bus_.DramHostPtr(walk.paddr, kZvaBytes);
  if (ptr != nullptr) {
    std::memset(ptr, 0, kZvaBytes);
  } else {
    for (size_t i = 0; i < kZvaBytes; ++i) {
      if (!bus_.WritePhys(walk.paddr + i, 1U, 0ULL)) {
        const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
        cpu.trap_pending = true;
        cpu.pending_trap =
            MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                            static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr);
        return false;
      }
    }
  }
  NotifyCodePageWrite(walk.paddr);
  return true;
}

void A64Mmu::ExecuteAt(const CpuState& cpu, A64SysRegBank& sysregs, Addr vaddr, bool is_write,
                       bool el0_stage1) noexcept {
  if (!sysregs.SctlrEl1MmuEnabled()) {
    // MMU off -> successful identity PA with Normal non-cacheable attrs.
    sysregs.SetParEl1((vaddr & 0x0000'FFFF'FFFF'F000ULL) | (uint64_t{0x44} << 56));
    return;
  }

  const A64WalkConfig cfg = MakeWalkConfig(cpu, sysregs, /*unprivileged=*/el0_stage1);
  const A64WalkResult walk =
      WalkVmsa64Stage1(bus_, cfg, vaddr, is_write ? A64AccessType::STORE : A64AccessType::LOAD);
  if (!walk.ok) {
    // `PAR_EL1.F = 1` (bit 0), `FST[6:1] = walk.fsc`.
    sysregs.SetParEl1(1ULL | (static_cast<uint64_t>(walk.fsc) << 1));
    return;
  }

  // `PAR_EL1.F = 0`, `PA[47:12]`, `SH[8:7]`, `ATTR[63:56]`.
  const uint64_t par = (static_cast<uint64_t>(walk.mair_attr) << 56) |
                       (walk.paddr & 0x0000'FFFF'FFFF'F000ULL) |
                       (static_cast<uint64_t>(walk.sh & 3U) << 7);
  sysregs.SetParEl1(par);
}

bool A64Mmu::TrySoftTlbDramHostPtr(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                                   bool need_read, bool need_write, uint8_t*& host_ptr_out,
                                   Addr* paddr_out) noexcept {
  if (IsPageWatchedForData(vaddr, a64::CurrentEl(A64Pstate(cpu)), sysregs)) {
    return false;
  }

  const Addr canon_va =
      sysregs.SctlrEl1MmuEnabled() ? a64::CanonicalizeDataVa(vaddr, sysregs.TcrEl1()) : vaddr;
  const Addr page_va = canon_va & ~kPageMask;
  const TlbBank bank = SelectBank(cpu, sysregs);
  SoftTlbEntry& slot = tlb_.EntryFor(bank, canon_va);

  if (need_read && slot.read_tag != page_va) {
    return false;
  }
  if (need_write &&
      std::atomic_ref<uint64_t>(slot.write_tag).load(std::memory_order_acquire) != page_va) {
    return false;
  }

  const uintptr_t host_addr = static_cast<uintptr_t>(canon_va) + slot.host_addend;
  host_ptr_out = reinterpret_cast<uint8_t*>(host_addr);
  if (paddr_out != nullptr) {
    const uintptr_t dram_base_host =
        reinterpret_cast<uintptr_t>(bus_.DramHostPtr(bus_.DramBase(), 0U));
    *paddr_out = bus_.DramBase() + static_cast<uint64_t>(host_addr - dram_base_host);
  }
  return true;
}

bool A64Mmu::LoadExclusive(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                           uint64_t& lo_out, uint64_t& hi_out, std::mutex* mmio_amo_mutex,
                           WatchpointHit* watch_hit_out) noexcept {
  hi_out = 0ULL;
  if (CheckWatchpoint(sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/false, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }
  if ((size > 1U) && ((vaddr & (size - 1U)) != 0ULL)) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/false);
    return false;
  }

  Addr paddr = 0ULL;
  uint8_t* dram = nullptr;
  if (!TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/false, dram,
                             &paddr)) {
    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::LOAD, false, false, true,
                               walk)) {
      RaiseDataFault(cpu, walk, vaddr);
      return false;
    }
    if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/false,
                                 /*iss_wnr=*/false)) {
      return false;
    }
    paddr = walk.paddr;
    dram = bus_.DramHostPtr(paddr, size);
  }

  if (dram != nullptr) {
    switch (size) {
      case 1U:
        lo_out = std::atomic_ref<uint8_t>(*dram).load(std::memory_order_acquire);
        break;
      case 2U:
        lo_out = std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(dram))
                     .load(std::memory_order_acquire);
        break;
      case 4U:
        lo_out = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(dram))
                     .load(std::memory_order_acquire);
        break;
      case 8U:
        lo_out = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(dram))
                     .load(std::memory_order_acquire);
        break;
      case 16U: {
        std::unique_lock<std::mutex> lock;
        if (mmio_amo_mutex != nullptr) {
          lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
        }
        lo_out = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(dram))
                     .load(std::memory_order_acquire);
        hi_out = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(dram + 8U))
                     .load(std::memory_order_acquire);
        break;
      }
      default:
        return false;
    }
  } else {
    std::unique_lock<std::mutex> lock;
    if (mmio_amo_mutex != nullptr) {
      lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
    }
    if (size == 16U) {
      if (!bus_.ReadPhys(paddr, 8U, lo_out) || !bus_.ReadPhys(paddr + 8U, 8U, hi_out)) {
        const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
        cpu.trap_pending = true;
        cpu.pending_trap =
            MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                            static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr);
        return false;
      }
    } else if (!bus_.ReadPhys(paddr, size, lo_out)) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap =
          MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL), vaddr);
      return false;
    }
  }

  cpu.reservation_valid = true;
  cpu.reservation_paddr = paddr;
  cpu.reservation_value = lo_out;
  cpu.reservation_value_hi = hi_out;
  cpu.reservation_size = size;
  return true;
}

bool A64Mmu::StoreExclusive(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                            uint64_t lo_val, uint64_t hi_val, uint64_t& status_out,
                            std::mutex* mmio_amo_mutex, WatchpointHit* watch_hit_out) noexcept {
  status_out = 1ULL;
  if (CheckWatchpoint(sysregs, vaddr, size, /*is_read=*/false, /*is_write=*/true, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }
  if ((size > 1U) && ((vaddr & (size - 1U)) != 0ULL)) {
    cpu.reservation_valid = false;
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }

  Addr paddr = 0ULL;
  uint8_t* dram = nullptr;
  // A `SoftTlb::write_tag` hit guarantees Normal DRAM, write permission, and
  // non-code-page status (so `NotifyCodePageWrite` is unnecessary on hit).
  const bool tlb_write_hit = TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/false,
                                                   /*need_write=*/true, dram, &paddr);
  if (!tlb_write_hit) {
    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::STORE, false, false, true,
                               walk)) {
      cpu.reservation_valid = false;
      RaiseDataFault(cpu, walk, vaddr);
      return false;
    }
    if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, size, /*is_read=*/false, /*is_write=*/true,
                                 /*iss_wnr=*/true)) {
      return false;
    }
    paddr = walk.paddr;
    dram = bus_.DramHostPtr(paddr, size);
  }

  const bool res_match =
      cpu.reservation_valid && (cpu.reservation_paddr == paddr) && (cpu.reservation_size == size);
  const uint64_t expected_lo = cpu.reservation_value;
  const uint64_t expected_hi = cpu.reservation_value_hi;
  cpu.reservation_valid = false;

  if (!res_match) {
    status_out = 1ULL;
    return true;
  }

  bool succeeded = false;
  if (dram != nullptr) {
    switch (size) {
      case 1U: {
        uint8_t exp = static_cast<uint8_t>(expected_lo);
        succeeded = std::atomic_ref<uint8_t>(*dram).compare_exchange_strong(
            exp, static_cast<uint8_t>(lo_val), std::memory_order_acq_rel,
            std::memory_order_acquire);
        break;
      }
      case 2U: {
        uint16_t exp = static_cast<uint16_t>(expected_lo);
        succeeded =
            std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(dram))
                .compare_exchange_strong(exp, static_cast<uint16_t>(lo_val),
                                         std::memory_order_acq_rel, std::memory_order_acquire);
        break;
      }
      case 4U: {
        uint32_t exp = static_cast<uint32_t>(expected_lo);
        succeeded =
            std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(dram))
                .compare_exchange_strong(exp, static_cast<uint32_t>(lo_val),
                                         std::memory_order_acq_rel, std::memory_order_acquire);
        break;
      }
      case 8U: {
        uint64_t exp = expected_lo;
        succeeded = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(dram))
                        .compare_exchange_strong(exp, lo_val, std::memory_order_acq_rel,
                                                 std::memory_order_acquire);
        break;
      }
      case 16U: {
        // Perform both 64-bit accesses via `std::atomic_ref<uint64_t>` under
        // `mmio_amo_mutex` so concurrent 64-bit loads/stores remain TSan-clean.
        std::unique_lock<std::mutex> lock;
        if (mmio_amo_mutex != nullptr) {
          lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
        }
        std::atomic_ref<uint64_t> cell_lo(*reinterpret_cast<uint64_t*>(dram));
        std::atomic_ref<uint64_t> cell_hi(*reinterpret_cast<uint64_t*>(dram + 8U));
        if (cell_lo.load(std::memory_order_acquire) == expected_lo &&
            cell_hi.load(std::memory_order_acquire) == expected_hi) {
          cell_lo.store(lo_val, std::memory_order_release);
          cell_hi.store(hi_val, std::memory_order_release);
          succeeded = true;
        }
        break;
      }
      default:
        break;
    }
  } else {
    std::unique_lock<std::mutex> lock;
    if (mmio_amo_mutex != nullptr) {
      lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
    }
    if (size == 16U) {
      uint64_t cur_lo = 0ULL;
      uint64_t cur_hi = 0ULL;
      if (bus_.ReadPhys(paddr, 8U, cur_lo) && bus_.ReadPhys(paddr + 8U, 8U, cur_hi) &&
          cur_lo == expected_lo && cur_hi == expected_hi) {
        succeeded = bus_.WritePhys(paddr, 8U, lo_val) && bus_.WritePhys(paddr + 8U, 8U, hi_val);
      }
    } else {
      uint64_t cur = 0ULL;
      if (bus_.ReadPhys(paddr, size, cur) && cur == expected_lo) {
        succeeded = bus_.WritePhys(paddr, size, lo_val);
      }
    }
  }

  if (succeeded) {
    if (!tlb_write_hit) {
      NotifyCodePageWrite(paddr);
    }
    status_out = 0ULL;
  } else {
    status_out = 1ULL;
  }
  return true;
}

bool A64Mmu::AtomicLseRmw(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                          A64LseOp op, uint64_t operand, uint64_t& old_val_out,
                          std::mutex* mmio_amo_mutex, WatchpointHit* watch_hit_out) noexcept {
  if (CheckWatchpoint(sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/true, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }
  if ((size > 1U) && ((vaddr & (size - 1U)) != 0ULL)) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }

  // O(1) SoftTLB fast path: hitting both `read_tag` and `write_tag` guarantees
  // Normal DRAM, R+W permissions, and non-code-page status (zero walk, zero
  // `DramHostPtr` range check, and no SMC notification needed).
  uint8_t* dram = nullptr;
  if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/true, dram)) {
    switch (size) {
      case 1U:
        old_val_out = AtomicDramRmw<uint8_t>(dram, op, operand);
        return true;
      case 2U:
        old_val_out = AtomicDramRmw<uint16_t>(dram, op, operand);
        return true;
      case 4U:
        old_val_out = AtomicDramRmw<uint32_t>(dram, op, operand);
        return true;
      case 8U:
        old_val_out = AtomicDramRmw<uint64_t>(dram, op, operand);
        return true;
      default:
        return false;
    }
  }

  // `FEAT_LSE` RMWs require both read and write permission; Data Abort sets `WnR = 1`.
  A64WalkResult walk{};
  if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::STORE, false, false, true, walk)) {
    RaiseDataFault(cpu, walk, vaddr);
    return false;
  }
  if (!walk.readable) {
    A64WalkResult rwalk{};
    (void)TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::LOAD, false, false, false,
                                rwalk);
    rwalk.iss |= kA64DataAbortWnr;
    RaiseDataFault(cpu, rwalk, vaddr);
    return false;
  }
  // `FEAT_LSE` RMWs perform both read and write accesses -> match both load
  // (`LSC[0]`) and store (`LSC[1]`) watchpoints, reporting `WnR = 1`.
  if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/true,
                               /*iss_wnr=*/true)) {
    return false;
  }

  dram = bus_.DramHostPtr(walk.paddr, size);
  if (dram != nullptr) {
    switch (size) {
      case 1U:
        old_val_out = AtomicDramRmw<uint8_t>(dram, op, operand);
        break;
      case 2U:
        old_val_out = AtomicDramRmw<uint16_t>(dram, op, operand);
        break;
      case 4U:
        old_val_out = AtomicDramRmw<uint32_t>(dram, op, operand);
        break;
      case 8U:
        old_val_out = AtomicDramRmw<uint64_t>(dram, op, operand);
        break;
      default:
        return false;
    }
  } else {
    std::unique_lock<std::mutex> lock;
    if (mmio_amo_mutex != nullptr) {
      lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
    }
    uint64_t cur = 0ULL;
    if (!bus_.ReadPhys(walk.paddr, size, cur)) {
      const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
      cpu.trap_pending = true;
      cpu.pending_trap =
          MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                          static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr);
      return false;
    }
    old_val_out = cur;
    uint64_t next = 0ULL;
    switch (size) {
      case 1U:
        next = ApplyLseOp<uint8_t>(op, static_cast<uint8_t>(cur), static_cast<uint8_t>(operand));
        break;
      case 2U:
        next = ApplyLseOp<uint16_t>(op, static_cast<uint16_t>(cur), static_cast<uint16_t>(operand));
        break;
      case 4U:
        next = ApplyLseOp<uint32_t>(op, static_cast<uint32_t>(cur), static_cast<uint32_t>(operand));
        break;
      case 8U:
        next = ApplyLseOp<uint64_t>(op, cur, operand);
        break;
      default:
        return false;
    }
    (void)bus_.WritePhys(walk.paddr, size, next);
  }

  NotifyCodePageWrite(walk.paddr);
  return true;
}

bool A64Mmu::AtomicLseCas(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                          uint64_t expected_lo, uint64_t expected_hi, uint64_t desired_lo,
                          uint64_t desired_hi, uint64_t& old_lo_out, uint64_t& old_hi_out,
                          std::mutex* mmio_amo_mutex, WatchpointHit* watch_hit_out) noexcept {
  old_hi_out = 0ULL;
  if (CheckWatchpoint(sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/true, watch_hit_out)) {
    cpu.debug_exit_pending = true;
    return false;
  }
  if ((size > 1U) && ((vaddr & (size - 1U)) != 0ULL)) {
    RaiseAlignmentFault(cpu, vaddr, /*is_write=*/true);
    return false;
  }

  uint8_t* dram = nullptr;
  const bool tlb_hit =
      TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/true, dram);
  Addr paddr = 0ULL;
  if (!tlb_hit) {
    A64WalkResult walk{};
    if (!TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::STORE, false, false, true,
                               walk)) {
      RaiseDataFault(cpu, walk, vaddr);
      return false;
    }
    if (!walk.readable) {
      A64WalkResult rwalk{};
      (void)TranslateDataBytePage(cpu, sysregs, vaddr, A64AccessType::LOAD, false, false, false,
                                  rwalk);
      rwalk.iss |= kA64DataAbortWnr;
      RaiseDataFault(cpu, rwalk, vaddr);
      return false;
    }
    // `FEAT_LSE` CAS performs both read and write -> match both load and store
    // watchpoints, reporting `WnR = 1`.
    if (CheckGuestDataWatchpoint(cpu, sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/true,
                                 /*iss_wnr=*/true)) {
      return false;
    }
    paddr = walk.paddr;
    dram = bus_.DramHostPtr(paddr, size);
  }

  bool swapped = false;
  if (dram != nullptr) {
    switch (size) {
      case 1U:
        old_lo_out = AtomicDramCas<uint8_t>(dram, expected_lo, desired_lo);
        swapped = (static_cast<uint8_t>(old_lo_out) == static_cast<uint8_t>(expected_lo));
        break;
      case 2U:
        old_lo_out = AtomicDramCas<uint16_t>(dram, expected_lo, desired_lo);
        swapped = (static_cast<uint16_t>(old_lo_out) == static_cast<uint16_t>(expected_lo));
        break;
      case 4U:
        old_lo_out = AtomicDramCas<uint32_t>(dram, expected_lo, desired_lo);
        swapped = (static_cast<uint32_t>(old_lo_out) == static_cast<uint32_t>(expected_lo));
        break;
      case 8U:
        old_lo_out = AtomicDramCas<uint64_t>(dram, expected_lo, desired_lo);
        swapped = (old_lo_out == expected_lo);
        break;
      case 16U: {
        std::unique_lock<std::mutex> lock;
        if (mmio_amo_mutex != nullptr) {
          lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
        }
        std::atomic_ref<uint64_t> cell_lo(*reinterpret_cast<uint64_t*>(dram));
        std::atomic_ref<uint64_t> cell_hi(*reinterpret_cast<uint64_t*>(dram + 8U));
        old_lo_out = cell_lo.load(std::memory_order_acquire);
        old_hi_out = cell_hi.load(std::memory_order_acquire);
        if (old_lo_out == expected_lo && old_hi_out == expected_hi) {
          cell_lo.store(desired_lo, std::memory_order_release);
          cell_hi.store(desired_hi, std::memory_order_release);
          swapped = true;
        }
        break;
      }
      default:
        return false;
    }
  } else {
    std::unique_lock<std::mutex> lock;
    if (mmio_amo_mutex != nullptr) {
      lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
    }
    if (size == 16U) {
      if (!bus_.ReadPhys(paddr, 8U, old_lo_out) || !bus_.ReadPhys(paddr + 8U, 8U, old_hi_out)) {
        const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
        cpu.trap_pending = true;
        cpu.pending_trap =
            MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                            static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr);
        return false;
      }
      if (old_lo_out == expected_lo && old_hi_out == expected_hi) {
        swapped =
            bus_.WritePhys(paddr, 8U, desired_lo) && bus_.WritePhys(paddr + 8U, 8U, desired_hi);
      }
    } else {
      if (!bus_.ReadPhys(paddr, size, old_lo_out)) {
        const bool from_el0 = (a64::CurrentEl(A64Pstate(cpu)) == 0U);
        cpu.trap_pending = true;
        cpu.pending_trap =
            MakeA64SyncTrap(from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME,
                            static_cast<uint32_t>(A64Fsc::SYNC_EXTERNAL) | kA64DataAbortWnr, vaddr);
        return false;
      }
      const uint64_t mask = (size == 8U) ? ~uint64_t{0} : ((uint64_t{1} << (size * 8U)) - 1ULL);
      if ((old_lo_out & mask) == (expected_lo & mask)) {
        swapped = bus_.WritePhys(paddr, size, desired_lo);
      }
    }
  }

  if (swapped && !tlb_hit) {
    NotifyCodePageWrite(paddr);
  }
  return true;
}

bool A64Mmu::DebugRead(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                       size_t len) const noexcept {
  for (size_t i = 0; i < len; ++i) {
    const Addr va = vaddr + i;
    Addr pa = va;
    if (sysregs.SctlrEl1MmuEnabled()) {
      A64WalkConfig cfg = MakeWalkConfig(cpu, sysregs, /*unprivileged=*/false);
      cfg.current_el = 1U;
      cfg.pan = false;
      const A64WalkResult walk = WalkVmsa64Stage1(bus_, cfg, va, A64AccessType::LOAD);
      if (!walk.ok) {
        return false;
      }
      pa = walk.paddr;
    }
    uint64_t b = 0ULL;
    if (!bus_.PeekPhys(pa, 1U, b)) {
      return false;
    }
    dst[i] = static_cast<uint8_t>(b);
  }
  return true;
}

bool A64Mmu::DebugWrite(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                        const uint8_t* src, size_t len) noexcept {
  for (size_t i = 0; i < len; ++i) {
    const Addr va = vaddr + i;
    Addr pa = va;
    if (sysregs.SctlrEl1MmuEnabled()) {
      A64WalkConfig cfg = MakeWalkConfig(cpu, sysregs, /*unprivileged=*/false);
      cfg.current_el = 1U;
      cfg.pan = false;
      const A64WalkResult walk = WalkVmsa64Stage1(bus_, cfg, va, A64AccessType::LOAD);
      if (!walk.ok) {
        return false;
      }
      pa = walk.paddr;
    }
    if (!bus_.WritePhys(pa, 1U, src[i])) {
      return false;
    }
    NotifyCodePageWrite(pa);
  }
  return true;
}

}  // namespace prism
