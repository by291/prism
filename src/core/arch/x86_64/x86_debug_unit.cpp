// =============================================================================
// core/arch/x86_64/x86_debug_unit.cpp — Architectural x86_64 Hardware Debug Unit
// =============================================================================

#include "core/arch/x86_64/x86_debug_unit.hpp"

#include "core/cpu/watchpoint.hpp"

namespace prism {
namespace {

// Intel SDM Vol. 3B §17.2.4 `DR7.LEN_i` decoding:
//   `00 -> 1 byte`, `01 -> 2 bytes`, `10 -> 8 bytes`, `11 -> 4 bytes`.
constexpr uint8_t DecodeDr7Len(uint8_t raw_len) noexcept {
  switch (raw_len & 3U) {
    case 0U:
      return 1U;
    case 1U:
      return 2U;
    case 2U:
      return 8U;
    case 3U:
    default:
      return 4U;
  }
}

}  // namespace

void X86DebugUnit::Reset() noexcept {
  slots_.fill(Slot{});
  exec_mask_ = 0U;
  data_mask_ = 0U;
  io_mask_ = 0U;
}

void X86DebugUnit::Rebuild(const std::array<uint64_t, 8>& dr, bool cr4_de) noexcept {
  const uint64_t dr7 = dr[7];
  uint8_t next_exec = 0U;
  uint8_t next_data = 0U;
  uint8_t next_io = 0U;

  for (size_t i = 0U; i < kNumSlots; ++i) {
    const uint8_t bit = static_cast<uint8_t>(1U << i);
    // Slot `i` is enabled iff either local (`L_i = DR7[2*i]`) or global
    // (`G_i = DR7[2*i + 1]`) enable bit is set.
    const bool enabled = ((dr7 >> (2U * i)) & 3ULL) != 0ULL;
    const uint8_t rw = static_cast<uint8_t>((dr7 >> (16U + (4U * i))) & 3ULL);
    const uint8_t raw_len = static_cast<uint8_t>((dr7 >> (18U + (4U * i))) & 3ULL);

    // Per Intel SDM Vol. 3B §17.2.4, instruction execution breakpoints (`R/W=00`)
    // match the exact 1-byte linear address of the instruction's first byte;
    // data/I/O breakpoints mask the low bits according to `LEN_i` so the
    // monitored range is naturally `len`-aligned.
    const uint8_t len = (rw == kX86Dr7RwExec) ? 1U : DecodeDr7Len(raw_len);
    const Addr aligned_addr = dr[i] & ~(static_cast<uint64_t>(len) - 1ULL);

    slots_[i] = Slot{
        .aligned_addr = aligned_addr,
        .len = len,
        .rw = rw,
        .enabled = enabled,
    };

    if (!enabled) {
      continue;
    }

    if (rw == kX86Dr7RwExec) {
      next_exec = static_cast<uint8_t>(next_exec | bit);
    } else if (rw == kX86Dr7RwDataWrite || rw == kX86Dr7RwDataRw) {
      next_data = static_cast<uint8_t>(next_data | bit);
    } else if (rw == kX86Dr7RwIo && cr4_de) {
      next_io = static_cast<uint8_t>(next_io | bit);
    }
  }

  exec_mask_ = next_exec;
  data_mask_ = next_data;
  io_mask_ = next_io;
}

bool X86DebugUnit::HasExecOnPageSlow(Addr pc) const noexcept {
  const Addr page_base = pc & ~kPageMask;
  for (size_t i = 0U; i < kNumSlots; ++i) {
    if ((exec_mask_ & static_cast<uint8_t>(1U << i)) == 0U) {
      continue;
    }
    if ((slots_[i].aligned_addr & ~kPageMask) == page_base) {
      return true;
    }
  }
  return false;
}

bool X86DebugUnit::HasDataOnPageSlow(Addr vaddr) const noexcept {
  const Addr page_base = vaddr & ~kPageMask;
  for (size_t i = 0U; i < kNumSlots; ++i) {
    if ((data_mask_ & static_cast<uint8_t>(1U << i)) == 0U) {
      continue;
    }
    if ((slots_[i].aligned_addr & ~kPageMask) == page_base) {
      return true;
    }
  }
  return false;
}

uint8_t X86DebugUnit::MatchExec(Addr pc) const noexcept {
  if (exec_mask_ == 0U) {
    return 0U;
  }

  uint8_t matched = 0U;
  for (size_t i = 0U; i < kNumSlots; ++i) {
    const uint8_t bit = static_cast<uint8_t>(1U << i);
    if ((exec_mask_ & bit) != 0U && slots_[i].aligned_addr == pc) {
      matched = static_cast<uint8_t>(matched | bit);
    }
  }
  return matched;
}

uint8_t X86DebugUnit::MatchData(Addr vaddr, size_t size, bool is_write) const noexcept {
  if (data_mask_ == 0U || size == 0U) {
    return 0U;
  }

  const Addr access_end = detail::InclusiveRangeEnd(vaddr, static_cast<uint64_t>(size));
  uint8_t matched = 0U;

  for (size_t i = 0U; i < kNumSlots; ++i) {
    const uint8_t bit = static_cast<uint8_t>(1U << i);
    if ((data_mask_ & bit) == 0U) {
      continue;
    }
    if (!is_write && slots_[i].rw == kX86Dr7RwDataWrite) {
      continue;
    }

    // `aligned_addr` is naturally `len`-aligned (`len` in `{1, 2, 4, 8}`), so
    // `aligned_addr + (len - 1)` never overflows 64-bit unsigned arithmetic.
    const Addr slot_end = slots_[i].aligned_addr + (static_cast<uint64_t>(slots_[i].len) - 1ULL);
    if (vaddr <= slot_end && slots_[i].aligned_addr <= access_end) {
      matched = static_cast<uint8_t>(matched | bit);
    }
  }
  return matched;
}

uint8_t X86DebugUnit::MatchIo(uint16_t port, uint8_t size) const noexcept {
  if (io_mask_ == 0U || size == 0U) {
    return 0U;
  }

  const uint64_t port_start = static_cast<uint64_t>(port);
  const uint64_t port_end = port_start + (static_cast<uint64_t>(size) - 1ULL);
  uint8_t matched = 0U;

  for (size_t i = 0U; i < kNumSlots; ++i) {
    const uint8_t bit = static_cast<uint8_t>(1U << i);
    if ((io_mask_ & bit) == 0U) {
      continue;
    }

    const Addr slot_end = slots_[i].aligned_addr + (static_cast<uint64_t>(slots_[i].len) - 1ULL);
    if (port_start <= slot_end && slots_[i].aligned_addr <= port_end) {
      matched = static_cast<uint8_t>(matched | bit);
    }
  }
  return matched;
}

}  // namespace prism
