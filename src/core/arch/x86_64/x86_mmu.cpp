// =============================================================================
// core/arch/x86_64/x86_mmu.cpp — x86_64 MMU, Multi-Segment SoftTLB & Atomics
// =============================================================================

#include "core/arch/x86_64/x86_mmu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <span>
#include <utility>

#include "core/arch/x86_64/x86_trap.hpp"
#include "core/mmu/address_space.hpp"

namespace prism {
namespace {

constexpr uint64_t kMaxPhysAddr = uint64_t{1} << X86SysRegBank::kPhysAddrBits;
constexpr uint64_t kMaxPhysAddrMask = kMaxPhysAddr - 1ULL;

bool IsLocalApicPage(const X86SysRegBank& sysregs, Addr paddr) noexcept {
  if (sysregs.ApicTarget() == nullptr) {
    return false;
  }
  const uint64_t apic_base = sysregs.ApicBase();
  if ((apic_base & X86SysRegBank::kApicBaseEnable) == 0ULL) {
    return false;
  }
  const Addr apic_page = apic_base & ~kPageMask & kMaxPhysAddrMask;
  return (paddr & ~kPageMask) == apic_page;
}

uint8_t PickApicChunkSize(size_t remaining) noexcept {
  if (remaining >= 8U) {
    return 8U;
  }
  if (remaining >= 4U) {
    return 4U;
  }
  if (remaining >= 2U) {
    return 2U;
  }
  return 1U;
}

uint64_t LoadLeBytes(const uint8_t* buf, size_t n) noexcept {
  uint64_t val = 0ULL;
  for (size_t i = 0U; i < n; ++i) {
    val |= static_cast<uint64_t>(buf[i]) << (i * 8U);
  }
  return val;
}

void StoreLeBytes(uint8_t* buf, size_t n, uint64_t val) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    buf[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

void ReadApicBytes(X86ApicTarget& apic, Addr paddr, uint8_t* dst, size_t len) noexcept {
  size_t off = 0U;
  while (off < len) {
    const uint8_t chunk = PickApicChunkSize(len - off);
    const uint64_t val = apic.ReadMmio((paddr + off) & kPageMask, chunk);
    StoreLeBytes(dst + off, chunk, val);
    off += chunk;
  }
}

void PeekApicBytes(const X86ApicTarget& apic, Addr paddr, uint8_t* dst, size_t len) noexcept {
  size_t off = 0U;
  while (off < len) {
    const uint8_t chunk = PickApicChunkSize(len - off);
    const uint64_t val = apic.PeekMmio((paddr + off) & kPageMask, chunk);
    StoreLeBytes(dst + off, chunk, val);
    off += chunk;
  }
}

void WriteApicBytes(X86ApicTarget& apic, Addr paddr, const uint8_t* src, size_t len) noexcept {
  size_t off = 0U;
  while (off < len) {
    const uint8_t chunk = PickApicChunkSize(len - off);
    apic.WriteMmio((paddr + off) & kPageMask, chunk, LoadLeBytes(src + off, chunk));
    off += chunk;
  }
}

TrapCause MakeCanonicalFault(bool is_ss_seg) noexcept {
  return MakeX86Exception(is_ss_seg ? X86Exception::SS : X86Exception::GP, true, 0U, 0ULL);
}

TrapCause MakeBusFault(bool is_ss_seg) noexcept {
  return MakeX86Exception(is_ss_seg ? X86Exception::SS : X86Exception::GP, true, 0U, 0ULL);
}

template <typename T>
T ApplyX86AtomicOp(X86AtomicOp op, T old_val, T operand, bool carry_in) noexcept {
  constexpr unsigned kBits = sizeof(T) * 8U;
  const T carry = carry_in ? T{1} : T{0};
  switch (op) {
    case X86AtomicOp::ADD:
    case X86AtomicOp::XADD:
      return static_cast<T>(old_val + operand);
    case X86AtomicOp::SUB:
      return static_cast<T>(old_val - operand);
    case X86AtomicOp::AND:
      return static_cast<T>(old_val & operand);
    case X86AtomicOp::OR:
      return static_cast<T>(old_val | operand);
    case X86AtomicOp::XOR:
      return static_cast<T>(old_val ^ operand);
    case X86AtomicOp::ADC:
      return static_cast<T>(old_val + operand + carry);
    case X86AtomicOp::SBB:
      return static_cast<T>(old_val - operand - carry);
    case X86AtomicOp::INC:
      return static_cast<T>(old_val + T{1});
    case X86AtomicOp::DEC:
      return static_cast<T>(old_val - T{1});
    case X86AtomicOp::NEG:
      return static_cast<T>(T{0} - old_val);
    case X86AtomicOp::NOT:
      return static_cast<T>(~old_val);
    case X86AtomicOp::BTS:
      return static_cast<T>(old_val | static_cast<T>(T{1} << (operand & (kBits - 1U))));
    case X86AtomicOp::BTR:
      return static_cast<T>(old_val & static_cast<T>(~(T{1} << (operand & (kBits - 1U)))));
    case X86AtomicOp::BTC:
      return static_cast<T>(old_val ^ static_cast<T>(T{1} << (operand & (kBits - 1U))));
    case X86AtomicOp::XCHG:
      return operand;
  }
  return old_val;
}

uint64_t ApplyX86AtomicOpSized(uint8_t size, X86AtomicOp op, uint64_t old_val, uint64_t operand,
                               bool carry_in) noexcept {
  switch (size) {
    case 1U:
      return ApplyX86AtomicOp<uint8_t>(op, static_cast<uint8_t>(old_val),
                                       static_cast<uint8_t>(operand), carry_in);
    case 2U:
      return ApplyX86AtomicOp<uint16_t>(op, static_cast<uint16_t>(old_val),
                                        static_cast<uint16_t>(operand), carry_in);
    case 4U:
      return ApplyX86AtomicOp<uint32_t>(op, static_cast<uint32_t>(old_val),
                                        static_cast<uint32_t>(operand), carry_in);
    case 8U:
      return ApplyX86AtomicOp<uint64_t>(op, old_val, operand, carry_in);
    default:
      return old_val;
  }
}

template <typename T>
void AtomicDramRmw(uint8_t* ptr, X86AtomicOp op, uint64_t operand, bool carry_in,
                   uint64_t& old_val_out, uint64_t& new_val_out) noexcept {
  std::atomic_ref<T> cell(*reinterpret_cast<T*>(ptr));
  T expected = cell.load(std::memory_order_acquire);
  const T rhs = static_cast<T>(operand);
  for (;;) {
    const T desired = ApplyX86AtomicOp<T>(op, expected, rhs, carry_in);
    if (cell.compare_exchange_weak(expected, desired, std::memory_order_acq_rel,
                                   std::memory_order_acquire)) {
      old_val_out = static_cast<uint64_t>(expected);
      new_val_out = static_cast<uint64_t>(desired);
      return;
    }
  }
}

template <typename T>
bool AtomicDramCas(uint8_t* ptr, uint64_t expected_val, uint64_t desired_val,
                   uint64_t& old_val_out) noexcept {
  std::atomic_ref<T> cell(*reinterpret_cast<T*>(ptr));
  T expected = static_cast<T>(expected_val);
  const T desired = static_cast<T>(desired_val);
  const bool matched = cell.compare_exchange_strong(expected, desired, std::memory_order_acq_rel,
                                                    std::memory_order_acquire);
  old_val_out = static_cast<uint64_t>(expected);
  return matched;
}

bool AtomicDramCas128(uint8_t* ptr, uint64_t expected_lo, uint64_t expected_hi, uint64_t desired_lo,
                      uint64_t desired_hi, uint64_t& old_lo_out, uint64_t& old_hi_out,
                      bool& matched_out) noexcept {
#if defined(__SIZEOF_INT128__) && \
    (defined(__aarch64__) ||      \
     (defined(__x86_64__) && defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16)))
  if constexpr (__atomic_always_lock_free(16U, nullptr)) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 0xFULL) != 0U) {
      return false;
    }
    __extension__ using u128 = unsigned __int128;
    const u128 desired = static_cast<u128>(desired_lo) | (static_cast<u128>(desired_hi) << 64U);
    u128 expected = static_cast<u128>(expected_lo) | (static_cast<u128>(expected_hi) << 64U);
    auto* const cell = reinterpret_cast<u128*>(ptr);
    matched_out = __atomic_compare_exchange_n(cell, &expected, desired, /*weak=*/false,
                                              __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    old_lo_out = static_cast<uint64_t>(expected);
    old_hi_out = static_cast<uint64_t>(expected >> 64U);
    return true;
  }
#else
  (void)ptr;
  (void)expected_lo;
  (void)expected_hi;
  (void)desired_lo;
  (void)desired_hi;
  (void)old_lo_out;
  (void)old_hi_out;
  (void)matched_out;
#endif
  return false;
}

// Byte-wise atomic DRAM helpers for unaligned / split-lock fallbacks so
// concurrent accesses through `std::atomic_ref` or `AddressSpace::ReadPhys`/
// `WritePhys` remain data-race-free under C++20 and TSan.
void AtomicLoadDramBytes(uint8_t* ptr, uint8_t* dst, size_t n) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    dst[i] = std::atomic_ref<uint8_t>(ptr[i]).load(std::memory_order_acquire);
  }
}

void AtomicStoreDramBytes(uint8_t* ptr, const uint8_t* src, size_t n) noexcept {
  for (size_t i = 0U; i < n; ++i) {
    std::atomic_ref<uint8_t>(ptr[i]).store(src[i], std::memory_order_release);
  }
}

bool IsValidAtomicSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U || size == 8U;
}

}  // namespace

X86Mmu::X86Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write,
               bool /*smp_mode*/)
    : bus_(bus), tlb_(tlb), on_code_page_write_(std::move(on_code_page_write)) {}

TlbBank X86Mmu::SelectBank(const CpuState& cpu, const X86SysRegBank& sysregs) const noexcept {
  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    return TlbBank::MACHINE;
  }
  if (sysregs.Cpl() == 3U) {
    return TlbBank::USER;
  }
  const bool smap = (sysregs.Cr4() & kX86Cr4Smap) != 0ULL;
  const bool ac = (X86Rflags(cpu) & kX86RflagsAc) != 0ULL;
  return (smap && !ac) ? TlbBank::SUPERVISOR : TlbBank::SUPERVISOR_SUM;
}

void X86Mmu::SyncActiveTlb(CpuState& cpu, const X86SysRegBank& sysregs) noexcept {
  tlb_.SetActiveBank(SelectBank(cpu, sysregs));
  cpu.tlb_ptr = tlb_.Data();
}

void X86Mmu::FlushAllTlb() noexcept {
  tlb_.FlushAll();
  block_filter_lo_.Clear();
  block_filter_hi_.Clear();
  for (auto& bank_cache : cached_paddr_) {
    bank_cache.fill(PaddrCacheEntry{});
  }
}

void X86Mmu::FlushPagedTlb() noexcept {
  tlb_.FlushPaged();
  block_filter_lo_.Clear();
  block_filter_hi_.Clear();
  for (size_t b = 0U; b < SoftTlb::kPagedBankCount; ++b) {
    cached_paddr_[b].fill(PaddrCacheEntry{});
  }
}

void X86Mmu::FlushNonGlobalTlb() noexcept {
  tlb_.FlushNonGlobalPaged();
  // Drop stale parallel physical-address entries invalidated by the flush.
  for (size_t b = 0U; b < SoftTlb::kPagedBankCount; ++b) {
    const auto bank = static_cast<TlbBank>(b);
    for (size_t idx = 0U; idx < SoftTlb::kSize; ++idx) {
      PaddrCacheEntry& pe = cached_paddr_[b][idx];
      if (pe.vtag != kInvalidTlbTag && tlb_.Data(bank)[idx].exec_tag != pe.vtag) {
        pe = PaddrCacheEntry{};
      }
    }
  }
}

void X86Mmu::Invlpg(Addr vaddr) noexcept {
  if (!IsCanonicalX86Addr(vaddr)) {
    return;
  }

  // Upgrade to a full paged TLB flush only when a cached 2 MiB / 1 GiB block in
  // the targeted canonical half may cover `vaddr`. Unrelated 4 KiB `INVLPG`
  // calls stay O(1) and preserve kernel superpage entries.
  const bool high_half = (vaddr >> 63) != 0ULL;
  const BlockRangeFilter& filter = high_half ? block_filter_hi_ : block_filter_lo_;
  if (filter.MayContain(vaddr)) {
    FlushPagedTlb();
    return;
  }

  const Addr page_va = vaddr & ~kPageMask;
  const size_t idx = SoftTlb::IndexFor(vaddr);
  for (size_t b = 0U; b < SoftTlb::kPagedBankCount; ++b) {
    if (cached_paddr_[b][idx].vtag == page_va) {
      cached_paddr_[b][idx] = PaddrCacheEntry{};
    }
  }
  if (tlb_.ActiveBank() == TlbBank::MACHINE) {
    const size_t mb = SoftTlb::BankIndex(TlbBank::MACHINE);
    if (cached_paddr_[mb][idx].vtag == page_va) {
      cached_paddr_[mb][idx] = PaddrCacheEntry{};
    }
  }
  tlb_.FlushVaddr(vaddr);
}

bool X86Mmu::CheckLinearAddr(const X86SysRegBank& sysregs, Addr vaddr, bool is_ss_seg,
                             TrapCause& fault_out) const noexcept {
  const bool check_canonical =
      ((sysregs.Cr0() & kX86Cr0Pg) != 0ULL) || (sysregs.ExecMode() == X86ExecMode::LONG_64);
  if (check_canonical) {
    if (!IsCanonicalX86Addr(vaddr)) {
      fault_out = MakeCanonicalFault(is_ss_seg);
      return false;
    }
    return true;
  }
  if (vaddr >= kMaxPhysAddr) {
    fault_out = MakeBusFault(is_ss_seg);
    return false;
  }
  return true;
}

bool X86Mmu::CheckLinearRange(const X86SysRegBank& sysregs, Addr vaddr, size_t len, bool is_ss_seg,
                              TrapCause& fault_out) const noexcept {
  if (len == 0U) {
    return true;
  }
  const Addr last = vaddr + (len - 1U);
  if (last < vaddr) {
    fault_out = MakeCanonicalFault(is_ss_seg);
    return false;
  }
  if (!CheckLinearAddr(sysregs, vaddr, is_ss_seg, fault_out) ||
      !CheckLinearAddr(sysregs, last, is_ss_seg, fault_out)) {
    return false;
  }
  // A non-wrapping range cannot span across the 48-bit non-canonical hole
  // (`[0x0000'8000'0000'0000, 0xFFFF'7FFF'FFFF'FFFF]`) without changing bits [63:47].
  const bool check_canonical =
      ((sysregs.Cr0() & kX86Cr0Pg) != 0ULL) || (sysregs.ExecMode() == X86ExecMode::LONG_64);
  if (check_canonical && ((vaddr >> 47) != (last >> 47))) {
    fault_out = MakeCanonicalFault(is_ss_seg);
    return false;
  }
  return true;
}

bool X86Mmu::IsPageWatchedForData(Addr vaddr, const X86SysRegBank& sysregs) const noexcept {
  if (watchpoints_ != nullptr && !watchpoints_->empty()) {
    const std::span<const Watchpoint> wps(*watchpoints_);
    if (WatchpointsCoverPage(wps, vaddr, /*is_write=*/false) ||
        WatchpointsCoverPage(wps, vaddr, /*is_write=*/true)) {
      return true;
    }
  }
  return sysregs.DebugUnit().HasDataWatchOnPage(vaddr);
}

bool X86Mmu::ValidateFetchAccess(const CpuState& cpu, const X86SysRegBank& sysregs,
                                 Addr pc) const noexcept {
  TrapCause ignored{};
  if (!CheckLinearAddr(sysregs, pc, /*is_ss_seg=*/false, ignored)) {
    return false;
  }
  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    return bus_.IsPhysMapped(pc, 1U);
  }
  const X86WalkResult walk =
      WalkX86PageTable(bus_, sysregs, X86Rflags(cpu), pc, X86AccessType::EXEC, /*update_ad=*/false);
  return walk.ok && bus_.IsPhysMapped(walk.paddr, 1U);
}

bool X86Mmu::CheckWatchpoint(Addr vaddr, uint64_t len, bool is_write,
                             WatchpointHit* wp_out) noexcept {
  if (len == 0U || watchpoints_ == nullptr || watchpoints_->empty() || suppress_watchpoints_once_) {
    return false;
  }

  // Compare inclusive endpoints to avoid unsigned wraparound at `UINT64_MAX`.
  const Addr raw_last = vaddr + (len - 1U);
  const Addr last = (raw_last < vaddr) ? ~Addr{0} : raw_last;
  for (const Watchpoint& wp : *watchpoints_) {
    if (wp.len == 0U) {
      continue;
    }
    const bool type_matches =
        (wp.type == WatchpointType::ACCESS) ||
        (is_write ? (wp.type == WatchpointType::WRITE) : (wp.type == WatchpointType::READ));
    if (!type_matches) {
      continue;
    }
    const Addr wp_raw_last = wp.addr + (wp.len - 1U);
    const Addr wp_last = (wp_raw_last < wp.addr) ? ~Addr{0} : wp_raw_last;
    if (vaddr <= wp_last && wp.addr <= last) {
      if (wp_out != nullptr) {
        wp_out->addr = wp.addr;
        wp_out->type = wp.type;
      }
      return true;
    }
  }
  return false;
}

bool X86Mmu::CheckWatchpointValidated(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                                      size_t len, bool is_write, bool is_ss_seg,
                                      WatchpointHit* wp_out) noexcept {
  if (len == 0U || suppress_watchpoints_once_) {
    return false;
  }

  WatchpointHit host_hit{};
  const bool host_matched = CheckWatchpoint(vaddr, len, is_write, &host_hit);
  const uint8_t guest_mask =
      suppress_guest_data_db_ ? 0U : sysregs.DebugUnit().MatchData(vaddr, len, is_write);
  if (!host_matched && guest_mask == 0U) {
    return false;
  }

  // Intel SDM Vol. 3B §17.3.1.4: page/protection/bus faults take priority over
  // both Host GDB and Guest `DR0..DR3` data watchpoints. Validate every touched
  // page without mutating `A`/`D` bits or guest memory; if any page faults,
  // return `false` so the normal fault path delivers `#PF`/`#GP`/`#SS` first.
  const X86AccessType access = is_write ? X86AccessType::WRITE : X86AccessType::READ;
  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    X86WalkResult walk{};
    TrapCause fault{};
    if (!TranslateDataPage(cpu, sysregs, cur_va, access, is_ss_seg, /*update_ad=*/false,
                           /*allow_tlb_install=*/false, walk, fault)) {
      return false;
    }
    if (!IsLocalApicPage(sysregs, walk.paddr) && bus_.DramHostPtr(walk.paddr, chunk) == nullptr) {
      for (size_t i = 0U; i < chunk; ++i) {
        if (!bus_.IsPhysMapped(walk.paddr + i, 1U)) {
          return false;
        }
      }
    }
    done += chunk;
  }

  // Priority 1: Host GDB watchpoint (`Z2`/`Z3`/`Z4`) always takes priority
  // over Guest `DR0..DR3` data watchpoints.
  if (host_matched) {
    if (wp_out != nullptr) {
      *wp_out = host_hit;
    }
    cpu.debug_exit_pending = true;
    return true;
  }

  // Priority 2: Guest `DR0..DR3` data watchpoint.
  if (in_guest_debug_step_) {
    // Single-step execution (or deferred replay): latch matching `DR6.B0..B3`
    // bits and return `false` so the memory access commits before
    // `CheckAndDeliverPostInsnDebug` delivers trap-class `#DB` at `next_pc`.
    pending_data_db_mask_ = static_cast<uint8_t>(pending_data_db_mask_ | guest_mask);
    return false;
  }

  // Multi-instruction TB fast path: abort BEFORE mutating guest memory or
  // `A`/`D` bits so `ExecutionEngine` replays this 1 instruction under
  // `in_guest_debug_step_ = true`.
  RaiseTrap(cpu, TrapCause::RawException(
                     PackX86TrapCode(static_cast<uint8_t>(X86Exception::DB), false, 0U) |
                         kX86TrapDeferredDataDbBit,
                     vaddr));
  return true;
}

void X86Mmu::InstallTlbSlot(TlbBank bank, Addr page_va, Addr page_pa, uint8_t* host_ptr,
                            uint8_t tag_mask, bool is_global, bool is_super,
                            uint8_t super_shift) noexcept {
  if (is_super) {
    if ((page_va >> 63) != 0ULL) {
      block_filter_hi_.Record(page_va, super_shift);
    } else {
      block_filter_lo_.Record(page_va, super_shift);
    }
  }
  tlb_.InstallTagsInBank(bank, page_va, host_ptr, tag_mask, is_global, is_super,
                         is_super ? super_shift : 0U);
  cached_paddr_[SoftTlb::BankIndex(bank)][SoftTlb::IndexFor(page_va)] =
      PaddrCacheEntry{page_va, page_pa};
}

bool X86Mmu::TranslateDataPage(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                               X86AccessType access, bool is_ss_seg, bool update_ad,
                               bool allow_tlb_install, X86WalkResult& out,
                               TrapCause& fault_out) noexcept {
  if (!CheckLinearAddr(sysregs, vaddr, is_ss_seg, fault_out)) {
    return false;
  }

  const bool paging_on = (sysregs.Cr0() & kX86Cr0Pg) != 0ULL;
  if (!paging_on) {
    out = X86WalkResult{};
    out.ok = true;
    out.paddr = vaddr;
    out.readable = true;
    out.writable = true;
    out.executable = true;
    out.global = true;
    out.page_shift = 12U;
    out.dirty = true;

    const Addr page_pa = vaddr & ~kPageMask;
    // Never install a SoftTLB DRAM entry for an active xAPIC page, even if the
    // guest relocated `IA32_APIC_BASE` onto a DRAM physical address.
    if (allow_tlb_install && !IsPageWatchedForData(vaddr, sysregs) &&
        !IsLocalApicPage(sysregs, page_pa)) {
      if (uint8_t* const host_ptr = bus_.DramHostPtr(page_pa, kPageSize); host_ptr != nullptr) {
        uint8_t tag_mask = SoftTlb::kTagRead | SoftTlb::kTagExec;
        if (!bus_.IsCodePage(page_pa)) {
          tag_mask |= SoftTlb::kTagWrite;
        }
        InstallTlbSlot(TlbBank::MACHINE, page_pa, page_pa, host_ptr, tag_mask,
                       /*is_global=*/true, /*is_super=*/false, 0U);
      }
    }
    return true;
  }

  out = WalkX86PageTable(bus_, sysregs, X86Rflags(cpu), vaddr, access, update_ad);
  if (!out.ok) {
    fault_out = MakeX86Exception(X86Exception::PF, true, out.pf_error_code, vaddr);
    return false;
  }

  // Only cache DRAM pages when `update_ad` ran (so `A == 1`), and only install
  // `write_tag` when `D == 1` and the physical page is not a compiled code page.
  if (allow_tlb_install && update_ad && !IsPageWatchedForData(vaddr, sysregs)) {
    const Addr page_va = vaddr & ~kPageMask;
    const Addr page_pa = out.paddr & ~kPageMask;
    if (!IsLocalApicPage(sysregs, page_pa)) {
      if (uint8_t* const host_ptr = bus_.DramHostPtr(page_pa, kPageSize); host_ptr != nullptr) {
        uint8_t tag_mask = 0U;
        if (out.readable) {
          tag_mask |= SoftTlb::kTagRead;
        }
        if (out.writable && out.dirty && !bus_.IsCodePage(page_pa)) {
          tag_mask |= SoftTlb::kTagWrite;
        }
        if (out.executable) {
          tag_mask |= SoftTlb::kTagExec;
        }
        if (tag_mask != 0U) {
          const bool is_super = out.page_shift > kPageShift;
          InstallTlbSlot(SelectBank(cpu, sysregs), page_va, page_pa, host_ptr, tag_mask, out.global,
                         is_super, is_super ? out.page_shift : 0U);
        }
      }
    }
  }
  return true;
}

bool X86Mmu::TrySoftTlbDramHostPtr(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                                   bool need_read, bool need_write,
                                   uint8_t*& host_ptr_out) noexcept {
  if (IsPageWatchedForData(vaddr, sysregs)) {
    return false;
  }
  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    return false;
  }

  const Addr page_va = vaddr & ~kPageMask;
  const TlbBank bank = SelectBank(cpu, sysregs);
  SoftTlbEntry& slot = tlb_.EntryFor(bank, vaddr);
  if (need_read && slot.read_tag != page_va) {
    return false;
  }
  if (need_write &&
      std::atomic_ref<uint64_t>(slot.write_tag).load(std::memory_order_acquire) != page_va) {
    return false;
  }

  const uintptr_t host_addr = static_cast<uintptr_t>(vaddr) + slot.host_addend;
  host_ptr_out = reinterpret_cast<uint8_t*>(host_addr);
  return true;
}

void X86Mmu::RaiseTrap(CpuState& cpu, const TrapCause& trap) const noexcept {
  cpu.trap_pending = true;
  cpu.pending_trap = trap;
}

void X86Mmu::NotifyCodePageWrite(Addr paddr) const noexcept {
  if (on_code_page_write_ && bus_.IsCodePage(paddr)) {
    on_code_page_write_(paddr);
  }
}

X86FetchTranslation X86Mmu::TranslateFetch(const CpuState& cpu, const X86SysRegBank& sysregs,
                                           Addr vaddr) noexcept {
  X86FetchTranslation res{};
  if (!CheckLinearAddr(sysregs, vaddr, /*is_ss_seg=*/false, res.trap)) {
    return res;
  }

  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    res.ok = true;
    res.paddr = vaddr;
    res.is_global = true;
    return res;
  }

  // O(1) SoftTLB + parallel physical-address cache fast path (safe across
  // disjoint multi-segment DRAM layouts).
  const TlbBank bank = SelectBank(cpu, sysregs);
  const Addr page_va = vaddr & ~kPageMask;
  const size_t idx = SoftTlb::IndexFor(vaddr);
  const SoftTlbEntry& slot = tlb_.Data(bank)[idx];
  const PaddrCacheEntry& cached = cached_paddr_[SoftTlb::BankIndex(bank)][idx];
  if (slot.exec_tag == page_va && cached.vtag == page_va) {
    res.ok = true;
    res.paddr = cached.paddr | (vaddr & kPageMask);
    res.is_global = tlb_.IsSlotGlobal(bank, vaddr);
    res.is_superpage = tlb_.IsSlotSuperpage(bank, vaddr);
    res.superpage_shift = res.is_superpage ? tlb_.SlotSuperpageShift(bank, vaddr) : 0U;
    return res;
  }

  const X86WalkResult walk =
      WalkX86PageTable(bus_, sysregs, X86Rflags(cpu), vaddr, X86AccessType::EXEC, true);
  if (!walk.ok) {
    res.trap = MakeX86Exception(X86Exception::PF, true, walk.pf_error_code, vaddr);
    return res;
  }

  const bool is_super = walk.page_shift > kPageShift;
  const Addr page_pa = walk.paddr & ~kPageMask;
  if (!IsLocalApicPage(sysregs, page_pa)) {
    if (uint8_t* const host_ptr = bus_.DramHostPtr(page_pa, kPageSize); host_ptr != nullptr) {
      uint8_t tag_mask = SoftTlb::kTagExec;
      // Respect SMAP (`walk.readable`) and active GDB watchpoints when opportunistically
      // caching `read_tag` alongside `exec_tag`.
      if (walk.readable && !IsPageWatchedForData(vaddr, sysregs)) {
        tag_mask |= SoftTlb::kTagRead;
      }
      InstallTlbSlot(bank, page_va, page_pa, host_ptr, tag_mask, walk.global, is_super,
                     is_super ? walk.page_shift : 0U);
    }
  }

  res.ok = true;
  res.paddr = walk.paddr;
  res.is_global = walk.global;
  res.is_superpage = is_super;
  res.superpage_shift = is_super ? walk.page_shift : 0U;
  return res;
}

bool X86Mmu::FetchBytes(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                        size_t max_len, size_t& fetched_out, TrapCause& fault_out) noexcept {
  fetched_out = 0U;
  if (max_len == 0U) {
    return true;
  }

  const X86FetchTranslation tr0 = TranslateFetch(cpu, sysregs, vaddr);
  if (!tr0.ok) {
    fault_out = tr0.trap;
    return false;
  }

  const size_t first_chunk =
      std::min(max_len, static_cast<size_t>(kPageSize - (vaddr & kPageMask)));
  if (uint8_t* const host_ptr = bus_.DramHostPtr(tr0.paddr, first_chunk); host_ptr != nullptr) {
    std::memcpy(dst, host_ptr, first_chunk);
    fetched_out = first_chunk;
  } else {
    for (size_t i = 0U; i < first_chunk; ++i) {
      uint64_t byte = 0ULL;
      if (!bus_.ReadPhys(tr0.paddr + i, 1U, byte)) {
        if (i == 0U) {
          fault_out = MakeBusFault(/*is_ss_seg=*/false);
          return false;
        }
        fetched_out = i;
        return true;
      }
      dst[i] = static_cast<uint8_t>(byte);
    }
    fetched_out = first_chunk;
  }

  // Subsequent pages are optional: return bytes already fetched from earlier
  // pages without surfacing a premature fault if a trailing page cannot translate.
  while (fetched_out < max_len) {
    const Addr cur_va = vaddr + fetched_out;
    if (cur_va < vaddr) {
      break;
    }
    const X86FetchTranslation tr = TranslateFetch(cpu, sysregs, cur_va);
    if (!tr.ok) {
      break;
    }
    const size_t chunk =
        std::min(max_len - fetched_out, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    if (uint8_t* const host_ptr = bus_.DramHostPtr(tr.paddr, chunk); host_ptr != nullptr) {
      std::memcpy(dst + fetched_out, host_ptr, chunk);
      fetched_out += chunk;
      continue;
    }
    for (size_t i = 0U; i < chunk; ++i) {
      uint64_t byte = 0ULL;
      if (!bus_.ReadPhys(tr.paddr + i, 1U, byte)) {
        return true;
      }
      dst[fetched_out++] = static_cast<uint8_t>(byte);
    }
  }
  return true;
}

bool X86Mmu::Load(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, MemWidth width,
                  uint64_t& val_out, bool is_ss_seg, WatchpointHit* wp_out) noexcept {
  const uint8_t bytes = MemWidthBytes(width);
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, bytes, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  const bool crosses_page = ((vaddr & kPageMask) + bytes) > kPageSize;
  if (!crosses_page) {
    if (CheckWatchpointValidated(cpu, sysregs, vaddr, bytes, /*is_write=*/false, is_ss_seg,
                                 wp_out)) {
      return false;
    }

    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/false,
                              dram)) {
      uint64_t raw = 0ULL;
      std::memcpy(&raw, dram, bytes);
      val_out = NormalizeLoadValue(width, raw);
      return true;
    }

    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, vaddr, X86AccessType::READ, is_ss_seg, /*update_ad=*/true,
                           /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }

    // Route active per-CPU xAPIC accesses before checking DRAM so relocating
    // `IA32_APIC_BASE` over DRAM still hits this CPU's Local APIC.
    if (IsLocalApicPage(sysregs, walk.paddr)) {
      val_out =
          NormalizeLoadValue(width, sysregs.ApicTarget()->ReadMmio(walk.paddr & kPageMask, bytes));
      return true;
    }

    if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, bytes); host_ptr != nullptr) {
      uint64_t raw = 0ULL;
      std::memcpy(&raw, host_ptr, bytes);
      val_out = NormalizeLoadValue(width, raw);
      return true;
    }

    uint64_t raw = 0ULL;
    if (!bus_.ReadPhys(walk.paddr, bytes, raw)) {
      RaiseTrap(cpu, MakeBusFault(is_ss_seg));
      return false;
    }
    val_out = NormalizeLoadValue(width, raw);
    return true;
  }

  std::array<uint8_t, 8> buf{};
  if (!LoadBytes(cpu, sysregs, vaddr, buf.data(), bytes, is_ss_seg, wp_out)) {
    return false;
  }
  val_out = NormalizeLoadValue(width, LoadLeBytes(buf.data(), bytes));
  return true;
}

bool X86Mmu::Store(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, MemWidth width,
                   uint64_t val, bool is_ss_seg, WatchpointHit* wp_out) noexcept {
  const uint8_t bytes = MemWidthBytes(width);
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, bytes, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  const bool crosses_page = ((vaddr & kPageMask) + bytes) > kPageSize;
  if (!crosses_page) {
    if (CheckWatchpointValidated(cpu, sysregs, vaddr, bytes, /*is_write=*/true, is_ss_seg,
                                 wp_out)) {
      return false;
    }

    // A `SoftTlb::write_tag` hit guarantees Normal DRAM, `D == 1`, write
    // permission, and non-code-page status (zero SMC callback needed).
    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/false, /*need_write=*/true,
                              dram)) {
      std::memcpy(dram, &val, bytes);
      return true;
    }

    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, vaddr, X86AccessType::WRITE, is_ss_seg, /*update_ad=*/true,
                           /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }

    // Route active per-CPU xAPIC writes before DRAM/SMC checks so relocating
    // `IA32_APIC_BASE` over DRAM never bypasses this CPU's Local APIC.
    if (IsLocalApicPage(sysregs, walk.paddr)) {
      sysregs.ApicTarget()->WriteMmio(walk.paddr & kPageMask, bytes, val);
      return true;
    }

    if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, bytes); host_ptr != nullptr) {
      std::memcpy(host_ptr, &val, bytes);
      NotifyCodePageWrite(walk.paddr);
      return true;
    }

    if (!bus_.WritePhys(walk.paddr, bytes, val)) {
      RaiseTrap(cpu, MakeBusFault(is_ss_seg));
      return false;
    }
    NotifyCodePageWrite(walk.paddr);
    return true;
  }

  std::array<uint8_t, 8> buf{};
  StoreLeBytes(buf.data(), bytes, val);
  return StoreBytes(cpu, sysregs, vaddr, buf.data(), bytes, is_ss_seg, wp_out);
}

bool X86Mmu::LoadBytes(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                       size_t len, bool is_ss_seg, WatchpointHit* wp_out) noexcept {
  if (len == 0U) {
    return true;
  }
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, len, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, len, /*is_write=*/false, is_ss_seg, wp_out)) {
    return false;
  }

  // Single-page SoftTLB fast path (e.g., `MOVDQU`, `FXRSTOR` inside one page).
  const bool single_page = ((vaddr & kPageMask) + len) <= kPageSize;
  if (single_page) {
    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/false,
                              dram)) {
      std::memcpy(dst, dram, len);
      return true;
    }
  }

  // Pass 1: validate canonicality and page permissions for every touched page
  // without mutating `A`/`D` bits or destination memory.
  std::array<PageSpan, 4> spans{};
  size_t span_count = 0U;
  bool overflow = false;
  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, cur_va, X86AccessType::READ, is_ss_seg,
                           /*update_ad=*/false, /*allow_tlb_install=*/false, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    if (span_count < spans.size()) {
      spans[span_count++] = PageSpan{cur_va, walk.paddr, done, chunk};
    } else {
      overflow = true;
    }
    done += chunk;
  }

  // Pass 2: commit `A` bits (and populate `SoftTlb`) and copy all chunks.
  if (!overflow) {
    for (size_t s = 0U; s < span_count; ++s) {
      X86WalkResult walk{};
      if (!TranslateDataPage(cpu, sysregs, spans[s].vaddr, X86AccessType::READ, is_ss_seg,
                             /*update_ad=*/true, /*allow_tlb_install=*/true, walk, fault)) {
        RaiseTrap(cpu, fault);
        return false;
      }
      if (IsLocalApicPage(sysregs, walk.paddr)) {
        ReadApicBytes(*sysregs.ApicTarget(), walk.paddr, dst + spans[s].offset, spans[s].chunk);
        continue;
      }
      if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, spans[s].chunk);
          host_ptr != nullptr) {
        std::memcpy(dst + spans[s].offset, host_ptr, spans[s].chunk);
        continue;
      }
      for (size_t i = 0U; i < spans[s].chunk; ++i) {
        uint64_t byte = 0ULL;
        if (!bus_.ReadPhys(walk.paddr + i, 1U, byte)) {
          RaiseTrap(cpu, MakeBusFault(is_ss_seg));
          return false;
        }
        dst[spans[s].offset + i] = static_cast<uint8_t>(byte);
      }
    }
    return true;
  }

  done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, cur_va, X86AccessType::READ, is_ss_seg,
                           /*update_ad=*/true, /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    if (IsLocalApicPage(sysregs, walk.paddr)) {
      ReadApicBytes(*sysregs.ApicTarget(), walk.paddr, dst + done, chunk);
    } else if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, chunk); host_ptr != nullptr) {
      std::memcpy(dst + done, host_ptr, chunk);
    } else {
      for (size_t i = 0U; i < chunk; ++i) {
        uint64_t byte = 0ULL;
        if (!bus_.ReadPhys(walk.paddr + i, 1U, byte)) {
          RaiseTrap(cpu, MakeBusFault(is_ss_seg));
          return false;
        }
        dst[done + i] = static_cast<uint8_t>(byte);
      }
    }
    done += chunk;
  }
  return true;
}

bool X86Mmu::StoreBytes(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, const uint8_t* src,
                        size_t len, bool is_ss_seg, WatchpointHit* wp_out) noexcept {
  if (len == 0U) {
    return true;
  }
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, len, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, len, /*is_write=*/true, is_ss_seg, wp_out)) {
    return false;
  }

  // Single-page SoftTLB fast path (guaranteed non-code-page DRAM with `D == 1`).
  const bool single_page = ((vaddr & kPageMask) + len) <= kPageSize;
  if (single_page) {
    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/false, /*need_write=*/true,
                              dram)) {
      std::memcpy(dram, src, len);
      return true;
    }
  }

  // Pass 1: validate canonicality and write permissions on EVERY touched page
  // before mutating a single byte of guest memory or `A`/`D` bits.
  std::array<PageSpan, 4> spans{};
  size_t span_count = 0U;
  bool overflow = false;
  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, cur_va, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/false, /*allow_tlb_install=*/false, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    if (span_count < spans.size()) {
      spans[span_count++] = PageSpan{cur_va, walk.paddr, done, chunk};
    } else {
      overflow = true;
    }
    done += chunk;
  }

  // Pass 2: commit `A`/`D`, perform stores, and notify SMC using walked `paddr`.
  if (!overflow) {
    for (size_t s = 0U; s < span_count; ++s) {
      X86WalkResult walk{};
      if (!TranslateDataPage(cpu, sysregs, spans[s].vaddr, X86AccessType::WRITE, is_ss_seg,
                             /*update_ad=*/true, /*allow_tlb_install=*/true, walk, fault)) {
        RaiseTrap(cpu, fault);
        return false;
      }
      if (IsLocalApicPage(sysregs, walk.paddr)) {
        WriteApicBytes(*sysregs.ApicTarget(), walk.paddr, src + spans[s].offset, spans[s].chunk);
        continue;
      }
      if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, spans[s].chunk);
          host_ptr != nullptr) {
        std::memcpy(host_ptr, src + spans[s].offset, spans[s].chunk);
      } else {
        for (size_t i = 0U; i < spans[s].chunk; ++i) {
          if (!bus_.WritePhys(walk.paddr + i, 1U, src[spans[s].offset + i])) {
            RaiseTrap(cpu, MakeBusFault(is_ss_seg));
            return false;
          }
        }
      }
      NotifyCodePageWrite(walk.paddr);
    }
    return true;
  }

  done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, cur_va, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/true, /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    if (IsLocalApicPage(sysregs, walk.paddr)) {
      WriteApicBytes(*sysregs.ApicTarget(), walk.paddr, src + done, chunk);
    } else {
      if (uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, chunk); host_ptr != nullptr) {
        std::memcpy(host_ptr, src + done, chunk);
      } else {
        for (size_t i = 0U; i < chunk; ++i) {
          if (!bus_.WritePhys(walk.paddr + i, 1U, src[done + i])) {
            RaiseTrap(cpu, MakeBusFault(is_ss_seg));
            return false;
          }
        }
      }
      NotifyCodePageWrite(walk.paddr);
    }
    done += chunk;
  }
  return true;
}

bool X86Mmu::ValidateWriteByte(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                               bool is_ss_seg, TrapCause& fault_out) noexcept {
  X86WalkResult walk{};
  return TranslateDataPage(cpu, sysregs, vaddr, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/false, /*allow_tlb_install=*/false, walk, fault_out);
}

bool X86Mmu::ResolveBulkDramPage(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                                 size_t min_bytes, bool is_write, bool is_ss_seg,
                                 BulkDramPage& out) noexcept {
  if (min_bytes == 0U || IsPageWatchedForData(vaddr, sysregs)) {
    return false;
  }

  const size_t page_off = static_cast<size_t>(vaddr & kPageMask);
  const size_t page_rem = kPageSize - page_off;
  if (min_bytes > page_rem) {
    return false;
  }

  TrapCause ignored_fault{};
  if (!CheckLinearRange(sysregs, vaddr, page_rem, is_ss_seg, ignored_fault)) {
    return false;
  }

  // O(1) SoftTLB + parallel physical-address cache fast path (both paged and flat modes).
  const Addr page_va = vaddr & ~kPageMask;
  const TlbBank bank = SelectBank(cpu, sysregs);
  const size_t idx = SoftTlb::IndexFor(vaddr);
  SoftTlbEntry& slot = tlb_.Data(bank)[idx];
  const PaddrCacheEntry& cached = cached_paddr_[SoftTlb::BankIndex(bank)][idx];
  const bool tag_hit =
      is_write
          ? (std::atomic_ref<uint64_t>(slot.write_tag).load(std::memory_order_acquire) == page_va)
          : (slot.read_tag == page_va);
  if (tag_hit && cached.vtag == page_va) {
    const uintptr_t host_addr = static_cast<uintptr_t>(vaddr) + slot.host_addend;
    out = BulkDramPage{reinterpret_cast<uint8_t*>(host_addr), cached.paddr | page_off, page_rem};
    return true;
  }

  // Slow path: walk page tables (updating A/D and populating SoftTLB) without
  // raising any guest trap on failure so callers fall back to scalar semantics.
  X86WalkResult walk{};
  if (!TranslateDataPage(cpu, sysregs, vaddr, is_write ? X86AccessType::WRITE : X86AccessType::READ,
                         is_ss_seg, /*update_ad=*/true, /*allow_tlb_install=*/true, walk,
                         ignored_fault)) {
    return false;
  }
  if (IsLocalApicPage(sysregs, walk.paddr)) {
    return false;
  }
  uint8_t* const host_ptr = bus_.DramHostPtr(walk.paddr, page_rem);
  if (host_ptr == nullptr) {
    return false;
  }

  out = BulkDramPage{host_ptr, walk.paddr, page_rem};
  return true;
}

void X86Mmu::NotifyBulkWritePage(Addr paddr) const noexcept {
  NotifyCodePageWrite(paddr);
}

bool X86Mmu::AtomicRmw(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t size,
                       X86AtomicOp op, uint64_t operand, bool carry_in, uint64_t& old_val_out,
                       uint64_t& new_val_out, std::mutex* mmio_amo_mutex, bool is_ss_seg,
                       WatchpointHit* wp_out) noexcept {
  if (!IsValidAtomicSize(size)) {
    return false;
  }
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, size, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, size, /*is_write=*/true, is_ss_seg, wp_out)) {
    return false;
  }

  const bool aligned = (size == 1U) || ((vaddr & (size - 1U)) == 0ULL);
  if (aligned) {
    // O(1) SoftTLB fast path: hitting both `read_tag` and `write_tag` guarantees
    // aligned Normal DRAM, R+W permissions, `D == 1`, and non-code-page status.
    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/true, dram)) {
      switch (size) {
        case 1U:
          AtomicDramRmw<uint8_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          return true;
        case 2U:
          AtomicDramRmw<uint16_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          return true;
        case 4U:
          AtomicDramRmw<uint32_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          return true;
        case 8U:
          AtomicDramRmw<uint64_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          return true;
        default:
          return false;
      }
    }

    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, vaddr, X86AccessType::WRITE, is_ss_seg, /*update_ad=*/true,
                           /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }

    if (IsLocalApicPage(sysregs, walk.paddr)) {
      std::unique_lock<std::mutex> lock;
      if (mmio_amo_mutex != nullptr) {
        lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
      }
      X86ApicTarget* const apic = sysregs.ApicTarget();
      const uint64_t cur = apic->ReadMmio(walk.paddr & kPageMask, size);
      old_val_out = cur & WidthMask(size);
      new_val_out = ApplyX86AtomicOpSized(size, op, old_val_out, operand, carry_in);
      apic->WriteMmio(walk.paddr & kPageMask, size, new_val_out);
      return true;
    }

    dram = bus_.DramHostPtr(walk.paddr, size);
    if (dram != nullptr) {
      switch (size) {
        case 1U:
          AtomicDramRmw<uint8_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          break;
        case 2U:
          AtomicDramRmw<uint16_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          break;
        case 4U:
          AtomicDramRmw<uint32_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
          break;
        case 8U:
          AtomicDramRmw<uint64_t>(dram, op, operand, carry_in, old_val_out, new_val_out);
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
        RaiseTrap(cpu, MakeBusFault(is_ss_seg));
        return false;
      }
      old_val_out = cur & WidthMask(size);
      new_val_out = ApplyX86AtomicOpSized(size, op, old_val_out, operand, carry_in);
      if (!bus_.WritePhys(walk.paddr, size, new_val_out)) {
        RaiseTrap(cpu, MakeBusFault(is_ss_seg));
        return false;
      }
    }

    NotifyCodePageWrite(walk.paddr);
    return true;
  }

  // Unaligned / split-lock fallback serialized via `mmio_amo_mutex`.
  // Pre-validate write permission across both touched pages with `update_ad = false`
  // so a fault on page 1 (or a read-only page 0) never sets `A`/`D` or mutates memory.
  std::unique_lock<std::mutex> lock;
  if (mmio_amo_mutex != nullptr) {
    lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
  }
  const size_t first_len =
      std::min(static_cast<size_t>(size), static_cast<size_t>(kPageSize - (vaddr & kPageMask)));
  const size_t second_len = static_cast<size_t>(size) - first_len;
  std::array<PageSpan, 2> spans{};
  const size_t span_count = (second_len > 0U) ? 2U : 1U;
  spans[0] = PageSpan{vaddr, 0ULL, 0U, first_len};
  if (span_count == 2U) {
    spans[1] = PageSpan{vaddr + first_len, 0ULL, first_len, second_len};
  }

  for (size_t s = 0U; s < span_count; ++s) {
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, spans[s].vaddr, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/false, /*allow_tlb_install=*/false, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
  }
  for (size_t s = 0U; s < span_count; ++s) {
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, spans[s].vaddr, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/true, /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    spans[s].paddr = walk.paddr;
  }

  std::array<uint8_t, 8> buf{};
  for (size_t s = 0U; s < span_count; ++s) {
    if (IsLocalApicPage(sysregs, spans[s].paddr)) {
      ReadApicBytes(*sysregs.ApicTarget(), spans[s].paddr, buf.data() + spans[s].offset,
                    spans[s].chunk);
      continue;
    }
    if (uint8_t* const host_ptr = bus_.DramHostPtr(spans[s].paddr, spans[s].chunk);
        host_ptr != nullptr) {
      AtomicLoadDramBytes(host_ptr, buf.data() + spans[s].offset, spans[s].chunk);
      continue;
    }
    for (size_t i = 0U; i < spans[s].chunk; ++i) {
      uint64_t byte = 0ULL;
      if (!bus_.ReadPhys(spans[s].paddr + i, 1U, byte)) {
        RaiseTrap(cpu, MakeBusFault(is_ss_seg));
        return false;
      }
      buf[spans[s].offset + i] = static_cast<uint8_t>(byte);
    }
  }

  old_val_out = LoadLeBytes(buf.data(), size);
  new_val_out = ApplyX86AtomicOpSized(size, op, old_val_out, operand, carry_in);
  StoreLeBytes(buf.data(), size, new_val_out);

  for (size_t s = 0U; s < span_count; ++s) {
    if (IsLocalApicPage(sysregs, spans[s].paddr)) {
      WriteApicBytes(*sysregs.ApicTarget(), spans[s].paddr, buf.data() + spans[s].offset,
                     spans[s].chunk);
      continue;
    }
    if (uint8_t* const host_ptr = bus_.DramHostPtr(spans[s].paddr, spans[s].chunk);
        host_ptr != nullptr) {
      AtomicStoreDramBytes(host_ptr, buf.data() + spans[s].offset, spans[s].chunk);
    } else {
      for (size_t i = 0U; i < spans[s].chunk; ++i) {
        if (!bus_.WritePhys(spans[s].paddr + i, 1U, buf[spans[s].offset + i])) {
          RaiseTrap(cpu, MakeBusFault(is_ss_seg));
          return false;
        }
      }
    }
  }
  // Release `mmio_amo_mutex` before invoking SMC callbacks to prevent lock-order inversion.
  if (lock.owns_lock()) {
    lock.unlock();
  }
  for (size_t s = 0U; s < span_count; ++s) {
    if (!IsLocalApicPage(sysregs, spans[s].paddr)) {
      NotifyCodePageWrite(spans[s].paddr);
    }
  }
  return true;
}

bool X86Mmu::AtomicCmpxchg(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t size,
                           uint64_t expected, uint64_t desired, uint64_t& old_val_out,
                           bool& matched_out, std::mutex* mmio_amo_mutex, bool is_ss_seg,
                           WatchpointHit* wp_out) noexcept {
  matched_out = false;
  if (!IsValidAtomicSize(size)) {
    return false;
  }
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, size, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, size, /*is_write=*/true, is_ss_seg, wp_out)) {
    return false;
  }

  const bool aligned = (size == 1U) || ((vaddr & (size - 1U)) == 0ULL);
  if (aligned) {
    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/true, dram)) {
      switch (size) {
        case 1U:
          matched_out = AtomicDramCas<uint8_t>(dram, expected, desired, old_val_out);
          return true;
        case 2U:
          matched_out = AtomicDramCas<uint16_t>(dram, expected, desired, old_val_out);
          return true;
        case 4U:
          matched_out = AtomicDramCas<uint32_t>(dram, expected, desired, old_val_out);
          return true;
        case 8U:
          matched_out = AtomicDramCas<uint64_t>(dram, expected, desired, old_val_out);
          return true;
        default:
          return false;
      }
    }

    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, vaddr, X86AccessType::WRITE, is_ss_seg, /*update_ad=*/true,
                           /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }

    if (IsLocalApicPage(sysregs, walk.paddr)) {
      std::unique_lock<std::mutex> lock;
      if (mmio_amo_mutex != nullptr) {
        lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
      }
      X86ApicTarget* const apic = sysregs.ApicTarget();
      const uint64_t cur = apic->ReadMmio(walk.paddr & kPageMask, size);
      const uint64_t mask = WidthMask(size);
      old_val_out = cur & mask;
      if (old_val_out == (expected & mask)) {
        apic->WriteMmio(walk.paddr & kPageMask, size, desired & mask);
        matched_out = true;
      }
      return true;
    }

    dram = bus_.DramHostPtr(walk.paddr, size);
    if (dram != nullptr) {
      switch (size) {
        case 1U:
          matched_out = AtomicDramCas<uint8_t>(dram, expected, desired, old_val_out);
          break;
        case 2U:
          matched_out = AtomicDramCas<uint16_t>(dram, expected, desired, old_val_out);
          break;
        case 4U:
          matched_out = AtomicDramCas<uint32_t>(dram, expected, desired, old_val_out);
          break;
        case 8U:
          matched_out = AtomicDramCas<uint64_t>(dram, expected, desired, old_val_out);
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
        RaiseTrap(cpu, MakeBusFault(is_ss_seg));
        return false;
      }
      const uint64_t mask = WidthMask(size);
      old_val_out = cur & mask;
      if (old_val_out == (expected & mask)) {
        if (!bus_.WritePhys(walk.paddr, size, desired & mask)) {
          RaiseTrap(cpu, MakeBusFault(is_ss_seg));
          return false;
        }
        matched_out = true;
      }
    }

    if (matched_out) {
      NotifyCodePageWrite(walk.paddr);
    }
    return true;
  }

  // Unaligned / split-lock fallback serialized via `mmio_amo_mutex`.
  // Pre-validate write permission across both touched pages before reading/updating.
  std::unique_lock<std::mutex> lock;
  if (mmio_amo_mutex != nullptr) {
    lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
  }
  const size_t first_len =
      std::min(static_cast<size_t>(size), static_cast<size_t>(kPageSize - (vaddr & kPageMask)));
  const size_t second_len = static_cast<size_t>(size) - first_len;
  std::array<PageSpan, 2> spans{};
  const size_t span_count = (second_len > 0U) ? 2U : 1U;
  spans[0] = PageSpan{vaddr, 0ULL, 0U, first_len};
  if (span_count == 2U) {
    spans[1] = PageSpan{vaddr + first_len, 0ULL, first_len, second_len};
  }

  for (size_t s = 0U; s < span_count; ++s) {
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, spans[s].vaddr, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/false, /*allow_tlb_install=*/false, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
  }
  for (size_t s = 0U; s < span_count; ++s) {
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, spans[s].vaddr, X86AccessType::WRITE, is_ss_seg,
                           /*update_ad=*/true, /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    spans[s].paddr = walk.paddr;
  }

  std::array<uint8_t, 8> buf{};
  for (size_t s = 0U; s < span_count; ++s) {
    if (IsLocalApicPage(sysregs, spans[s].paddr)) {
      ReadApicBytes(*sysregs.ApicTarget(), spans[s].paddr, buf.data() + spans[s].offset,
                    spans[s].chunk);
      continue;
    }
    if (uint8_t* const host_ptr = bus_.DramHostPtr(spans[s].paddr, spans[s].chunk);
        host_ptr != nullptr) {
      AtomicLoadDramBytes(host_ptr, buf.data() + spans[s].offset, spans[s].chunk);
      continue;
    }
    for (size_t i = 0U; i < spans[s].chunk; ++i) {
      uint64_t byte = 0ULL;
      if (!bus_.ReadPhys(spans[s].paddr + i, 1U, byte)) {
        RaiseTrap(cpu, MakeBusFault(is_ss_seg));
        return false;
      }
      buf[spans[s].offset + i] = static_cast<uint8_t>(byte);
    }
  }

  const uint64_t mask = WidthMask(size);
  old_val_out = LoadLeBytes(buf.data(), size);
  if (old_val_out == (expected & mask)) {
    StoreLeBytes(buf.data(), size, desired & mask);
    for (size_t s = 0U; s < span_count; ++s) {
      if (IsLocalApicPage(sysregs, spans[s].paddr)) {
        WriteApicBytes(*sysregs.ApicTarget(), spans[s].paddr, buf.data() + spans[s].offset,
                       spans[s].chunk);
        continue;
      }
      if (uint8_t* const host_ptr = bus_.DramHostPtr(spans[s].paddr, spans[s].chunk);
          host_ptr != nullptr) {
        AtomicStoreDramBytes(host_ptr, buf.data() + spans[s].offset, spans[s].chunk);
      } else {
        for (size_t i = 0U; i < spans[s].chunk; ++i) {
          if (!bus_.WritePhys(spans[s].paddr + i, 1U, buf[spans[s].offset + i])) {
            RaiseTrap(cpu, MakeBusFault(is_ss_seg));
            return false;
          }
        }
      }
    }
    matched_out = true;
  }
  // Release `mmio_amo_mutex` before invoking SMC callbacks to prevent lock-order inversion.
  if (lock.owns_lock()) {
    lock.unlock();
  }
  if (matched_out) {
    for (size_t s = 0U; s < span_count; ++s) {
      if (!IsLocalApicPage(sysregs, spans[s].paddr)) {
        NotifyCodePageWrite(spans[s].paddr);
      }
    }
  }
  return true;
}

bool X86Mmu::AtomicCmpxchg16b(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                              uint64_t expected_lo, uint64_t expected_hi, uint64_t desired_lo,
                              uint64_t desired_hi, uint64_t& old_lo_out, uint64_t& old_hi_out,
                              bool& matched_out, std::mutex* mmio_amo_mutex, bool is_ss_seg,
                              WatchpointHit* wp_out) noexcept {
  matched_out = false;
  TrapCause fault{};
  if (!CheckLinearRange(sysregs, vaddr, 16U, is_ss_seg, fault)) {
    RaiseTrap(cpu, fault);
    return false;
  }
  // Intel SDM Vol. 2A `CMPXCHG16B`: misaligned 16-byte operand always raises `#GP(0)`.
  if ((vaddr & 0xFULL) != 0ULL) {
    RaiseTrap(cpu, MakeX86Exception(X86Exception::GP, true, 0U, 0ULL));
    return false;
  }
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, 16U, /*is_write=*/true, is_ss_seg, wp_out)) {
    return false;
  }

  uint8_t* dram = nullptr;
  const bool tlb_hit =
      TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/true, dram);
  Addr paddr = 0ULL;
  if (!tlb_hit) {
    X86WalkResult walk{};
    if (!TranslateDataPage(cpu, sysregs, vaddr, X86AccessType::WRITE, is_ss_seg, /*update_ad=*/true,
                           /*allow_tlb_install=*/true, walk, fault)) {
      RaiseTrap(cpu, fault);
      return false;
    }
    paddr = walk.paddr;
    if (IsLocalApicPage(sysregs, paddr)) {
      std::unique_lock<std::mutex> lock;
      if (mmio_amo_mutex != nullptr) {
        lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
      }
      X86ApicTarget* const apic = sysregs.ApicTarget();
      const uint64_t off = paddr & kPageMask;
      old_lo_out = apic->ReadMmio(off, 8U);
      old_hi_out = apic->ReadMmio(off + 8U, 8U);
      if (old_lo_out == expected_lo && old_hi_out == expected_hi) {
        apic->WriteMmio(off, 8U, desired_lo);
        apic->WriteMmio(off + 8U, 8U, desired_hi);
        matched_out = true;
      }
      return true;
    }
    dram = bus_.DramHostPtr(paddr, 16U);
  }

  // Prefer native lock-free 128-bit CAS on aligned DRAM so concurrent 8-byte
  // `LOCK` ops and stores cannot interleave between the low/high 64-bit halves.
  if (dram != nullptr && AtomicDramCas128(dram, expected_lo, expected_hi, desired_lo, desired_hi,
                                          old_lo_out, old_hi_out, matched_out)) {
    if (matched_out && !tlb_hit) {
      NotifyCodePageWrite(paddr);
    }
    return true;
  }

  // Non-lock-free target or MMIO fallback serialized via `mmio_amo_mutex`.
  // Note: when lock-free 128-bit atomics are unavailable, paired 64-bit ops
  // remain TSan-clean against 64-bit accesses but serialize only among callers
  // holding `mmio_amo_mutex`.
  {
    std::unique_lock<std::mutex> lock;
    if (mmio_amo_mutex != nullptr) {
      lock = std::unique_lock<std::mutex>(*mmio_amo_mutex);
    }
    if (dram != nullptr) {
      std::atomic_ref<uint64_t> cell_lo(*reinterpret_cast<uint64_t*>(dram));
      std::atomic_ref<uint64_t> cell_hi(*reinterpret_cast<uint64_t*>(dram + 8U));
      old_lo_out = cell_lo.load(std::memory_order_acquire);
      old_hi_out = cell_hi.load(std::memory_order_acquire);
      if (old_lo_out == expected_lo && old_hi_out == expected_hi) {
        cell_lo.store(desired_lo, std::memory_order_release);
        cell_hi.store(desired_hi, std::memory_order_release);
        matched_out = true;
      }
    } else {
      if (!bus_.ReadPhys(paddr, 8U, old_lo_out) || !bus_.ReadPhys(paddr + 8U, 8U, old_hi_out)) {
        RaiseTrap(cpu, MakeBusFault(is_ss_seg));
        return false;
      }
      if (old_lo_out == expected_lo && old_hi_out == expected_hi) {
        if (!bus_.WritePhys(paddr, 8U, desired_lo) || !bus_.WritePhys(paddr + 8U, 8U, desired_hi)) {
          RaiseTrap(cpu, MakeBusFault(is_ss_seg));
          return false;
        }
        matched_out = true;
      }
    }
  }

  // `mmio_amo_mutex` is released before notifying SMC callbacks.
  if (matched_out && !tlb_hit) {
    NotifyCodePageWrite(paddr);
  }
  return true;
}

bool X86Mmu::DebugRead(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                       size_t len) const noexcept {
  if (len == 0U) {
    return true;
  }
  if ((vaddr + (len - 1U)) < vaddr) {
    return false;
  }

  const bool paging_on = (sysregs.Cr0() & kX86Cr0Pg) != 0ULL;
  X86SysRegBank dbg_sys = sysregs;
  dbg_sys.SetCpl(0U);
  const uint64_t dbg_rflags = X86Rflags(cpu) | kX86RflagsAc;

  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    Addr pa = cur_va;
    if (paging_on) {
      if (!IsCanonicalX86Addr(cur_va)) {
        return false;
      }
      const X86WalkResult walk = WalkX86PageTable(bus_, dbg_sys, dbg_rflags, cur_va,
                                                  X86AccessType::READ, /*update_ad=*/false);
      if (!walk.ok) {
        return false;
      }
      pa = walk.paddr;
    } else if (cur_va >= kMaxPhysAddr) {
      return false;
    }

    if (IsLocalApicPage(sysregs, pa)) {
      PeekApicBytes(*sysregs.ApicTarget(), pa, dst + done, chunk);
      done += chunk;
      continue;
    }

    for (size_t i = 0U; i < chunk; ++i) {
      uint64_t byte = 0ULL;
      if (!bus_.PeekPhys(pa + i, 1U, byte)) {
        return false;
      }
      dst[done + i] = static_cast<uint8_t>(byte);
    }
    done += chunk;
  }
  return true;
}

bool X86Mmu::DebugWrite(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                        const uint8_t* src, size_t len) noexcept {
  if (len == 0U) {
    return true;
  }
  if (src == nullptr || (vaddr + (len - 1U)) < vaddr) {
    return false;
  }

  const bool paging_on = (sysregs.Cr0() & kX86Cr0Pg) != 0ULL;
  X86SysRegBank dbg_sys = sysregs;
  dbg_sys.SetCpl(0U);
  const uint64_t dbg_rflags = X86Rflags(cpu) | kX86RflagsAc;

  auto translate_chunk = [&](Addr cur_va, Addr& pa_out) noexcept -> bool {
    if (paging_on) {
      if (!IsCanonicalX86Addr(cur_va)) {
        return false;
      }
      // Walk with `READ` so GDB can patch breakpoints (`INT3`) into RO kernel text.
      const X86WalkResult walk = WalkX86PageTable(bus_, dbg_sys, dbg_rflags, cur_va,
                                                  X86AccessType::READ, /*update_ad=*/false);
      if (!walk.ok) {
        return false;
      }
      pa_out = walk.paddr;
      return true;
    }
    if (cur_va >= kMaxPhysAddr) {
      return false;
    }
    pa_out = cur_va;
    return true;
  };

  // Pass 1 (zero-allocation): validate canonicality, page translations, and
  // physical writability across EVERY touched page before mutating any guest
  // byte or firing SMC callbacks, guaranteeing atomic cross-page failure
  // semantics with strict `noexcept` safety.
  size_t done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    Addr pa = 0ULL;
    if (!translate_chunk(cur_va, pa)) {
      return false;
    }
    if (!IsLocalApicPage(sysregs, pa) && bus_.DramHostPtr(pa, chunk) == nullptr) {
      for (size_t i = 0U; i < chunk; ++i) {
        if (!bus_.IsPhysMapped(pa + i, 1U)) {
          return false;
        }
      }
    }
    done += chunk;
  }

  // Pass 2: all touched pages validated — commit bytes and notify SMC once
  // per committed non-LAPIC page.
  done = 0U;
  while (done < len) {
    const Addr cur_va = vaddr + done;
    const size_t chunk =
        std::min(len - done, static_cast<size_t>(kPageSize - (cur_va & kPageMask)));
    Addr pa = 0ULL;
    if (!translate_chunk(cur_va, pa)) {
      return false;
    }
    if (IsLocalApicPage(sysregs, pa)) {
      WriteApicBytes(*sysregs.ApicTarget(), pa, src + done, chunk);
    } else if (uint8_t* const dram_ptr = bus_.DramHostPtr(pa, chunk); dram_ptr != nullptr) {
      std::memcpy(dram_ptr, src + done, chunk);
      NotifyCodePageWrite(pa);
    } else {
      for (size_t i = 0U; i < chunk; ++i) {
        if (!bus_.WritePhys(pa + i, 1U, src[done + i])) {
          return false;
        }
      }
      NotifyCodePageWrite(pa);
    }
    done += chunk;
  }
  return true;
}

}  // namespace prism
