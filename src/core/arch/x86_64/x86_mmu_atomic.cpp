// =============================================================================
// core/arch/x86_64/x86_mmu_atomic.cpp — x86_64 MMU LOCK Atomic RMW & CAS
// =============================================================================
//
// Implements `X86Mmu::AtomicRmw`, `X86Mmu::AtomicCmpxchg`, and
// `X86Mmu::AtomicCmpxchg16b` declared in `x86_mmu.hpp`. Uses lock-free
// `std::atomic_ref` / 128-bit CAS on aligned Normal DRAM and falls back to
// `mmio_amo_mutex`-serialized byte/MMIO/LAPIC paths for unaligned, split-lock
// cross-page, or non-DRAM targets.
// =============================================================================

#include "core/arch/x86_64/x86_mmu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "core/arch/x86_64/x86_trap.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/dram_atomic.hpp"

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

void WriteApicBytes(X86ApicTarget& apic, Addr paddr, const uint8_t* src, size_t len) noexcept {
  size_t off = 0U;
  while (off < len) {
    const uint8_t chunk = PickApicChunkSize(len - off);
    apic.WriteMmio((paddr + off) & kPageMask, chunk, LoadLeBytes(src + off, chunk));
    off += chunk;
  }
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
  const T rhs = static_cast<T>(operand);
  const DramRmwResult res = DramAtomicRmw<T>(ptr, [op, rhs, carry_in](T cur) noexcept {
    return ApplyX86AtomicOp<T>(op, cur, rhs, carry_in);
  });
  old_val_out = res.old_val;
  new_val_out = res.new_val;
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
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/true,
                               is_ss_seg, wp_out)) {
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
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, size, /*is_read=*/true, /*is_write=*/true,
                               is_ss_seg, wp_out)) {
    return false;
  }

  const bool aligned = (size == 1U) || ((vaddr & (size - 1U)) == 0ULL);
  if (aligned) {
    uint8_t* dram = nullptr;
    if (TrySoftTlbDramHostPtr(cpu, sysregs, vaddr, /*need_read=*/true, /*need_write=*/true, dram)) {
      switch (size) {
        case 1U:
          matched_out = DramAtomicCas<uint8_t>(dram, expected, desired, old_val_out);
          return true;
        case 2U:
          matched_out = DramAtomicCas<uint16_t>(dram, expected, desired, old_val_out);
          return true;
        case 4U:
          matched_out = DramAtomicCas<uint32_t>(dram, expected, desired, old_val_out);
          return true;
        case 8U:
          matched_out = DramAtomicCas<uint64_t>(dram, expected, desired, old_val_out);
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
          matched_out = DramAtomicCas<uint8_t>(dram, expected, desired, old_val_out);
          break;
        case 2U:
          matched_out = DramAtomicCas<uint16_t>(dram, expected, desired, old_val_out);
          break;
        case 4U:
          matched_out = DramAtomicCas<uint32_t>(dram, expected, desired, old_val_out);
          break;
        case 8U:
          matched_out = DramAtomicCas<uint64_t>(dram, expected, desired, old_val_out);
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
  if (CheckWatchpointValidated(cpu, sysregs, vaddr, 16U, /*is_read=*/true, /*is_write=*/true,
                               is_ss_seg, wp_out)) {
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

}  // namespace prism
