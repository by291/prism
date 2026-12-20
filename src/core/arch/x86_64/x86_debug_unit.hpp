#pragma once

// =============================================================================
// core/arch/x86_64/x86_debug_unit.hpp — Architectural x86_64 Hardware Debug Unit
// =============================================================================
//
// Self-contained Layer 0 implementation of the Intel SDM Vol. 3B Ch. 17/18
// hardware debug breakpoint/watchpoint unit (`DR0..DR3`, `DR6`, `DR7`,
// `CR4.DE`):
//   - Eagerly decodes the 4 hardware slots (`0..3`) whenever `DR0..DR3`, `DR7`,
//     or `CR4.DE` changes into aligned base/length/kind tuples and cached 4-bit
//     `exec_mask_`, `data_mask_`, and `io_mask_` bitmasks.
//   - Provides single-branch O(1) cold-state checks (`HasAnyExec`, `HasAnyData`,
//     `HasAnyIo`, `HasExecBreakpointOnPage`, `HasDataWatchOnPage`) so idle
//     guests incur 0.0% JIT hot-path overhead.
//   - Keeps `X86DebugUnit` strictly decoupled from `X86SysRegBank`, `X86Mmu`,
//     and `CpuState`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/types.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// Architectural `DR6` / `DR7` Bit Layouts (Intel SDM Vol. 3B §§17.2.3–17.2.4)
// -----------------------------------------------------------------------------

// `DR6` (Debug Status Register) status bits and fixed-bit masks.
inline constexpr uint64_t kX86Dr6B0 = uint64_t{1} << 0;
inline constexpr uint64_t kX86Dr6B1 = uint64_t{1} << 1;
inline constexpr uint64_t kX86Dr6B2 = uint64_t{1} << 2;
inline constexpr uint64_t kX86Dr6B3 = uint64_t{1} << 3;
inline constexpr uint64_t kX86Dr6B0ToB3Mask = 0x0000'000FULL;
inline constexpr uint64_t kX86Dr6FixedZeroBit = uint64_t{1} << 12;  // Bit 12 fixed-0.
inline constexpr uint64_t kX86Dr6Bd = uint64_t{1} << 13;            // Debug register access (`GD`).
inline constexpr uint64_t kX86Dr6Bs = uint64_t{1} << 14;            // Single-step (`RFLAGS.TF`).
inline constexpr uint64_t kX86Dr6Bt = uint64_t{1} << 15;            // Task switch.
inline constexpr uint64_t kX86Dr6FixedOneMask = 0xFFFF'0FF0ULL;  // Bits [31:16] & [11:4] fixed-1.
inline constexpr uint64_t kX86Dr6WritableMask = 0x0000'EFFFULL;  // Writable mask (bit 12 = 0).

// `DR7` (Debug Control Register) control bits and fixed-bit masks.
inline constexpr uint64_t kX86Dr7FixedOneMask = 0x0000'0400ULL;  // Bit 10 fixed-1.
inline constexpr uint64_t kX86Dr7Gd = uint64_t{1} << 13;         // General Detect Enable.
inline constexpr uint64_t kX86Dr7WritableMask = 0xFFFF'27FFULL;  // Bits 15,14,12,11 fixed-0.

// Decoded `DR7.R/W_i` breakpoint condition encodings (Intel SDM Vol. 3B §17.2.4).
inline constexpr uint8_t kX86Dr7RwExec = 0U;       // `00`: instruction execution only.
inline constexpr uint8_t kX86Dr7RwDataWrite = 1U;  // `01`: data writes only.
inline constexpr uint8_t kX86Dr7RwIo = 2U;         // `10`: I/O reads or writes (`CR4.DE == 1`).
inline constexpr uint8_t kX86Dr7RwDataRw = 3U;     // `11`: data reads or writes.

// Per-vCPU x86_64 hardware debug slot bank (`DR0..DR3` + `DR7` + `CR4.DE`).
class X86DebugUnit {
 public:
  static constexpr size_t kNumSlots = 4U;

  // Eagerly decoded hardware breakpoint/watchpoint slot (`0..3`).
  struct Slot {
    Addr aligned_addr = 0ULL;  // `dr[i] & ~(len - 1)` (exact linear address for exec).
    uint8_t len = 1U;          // Decoded byte width (`1`, `2`, `4`, or `8`).
    uint8_t rw = 0U;           // `DR7.R/W_i` (`0..3`).
    bool enabled = false;      // `(L_i | G_i) != 0`.
  };

  X86DebugUnit() noexcept = default;

  // Resets all 4 slots and cached active bitmasks to idle state.
  void Reset() noexcept;

  // Rebuilds all 4 decoded slots and active `exec_mask_` / `data_mask_` /
  // `io_mask_` caches from `dr[0..7]` and `CR4.DE`.
  void Rebuild(const std::array<uint64_t, 8>& dr, bool cr4_de) noexcept;

  // O(1) cold-state active predicates.
  [[nodiscard]] bool HasAnyExec() const noexcept { return exec_mask_ != 0U; }
  [[nodiscard]] bool HasAnyData() const noexcept { return data_mask_ != 0U; }
  [[nodiscard]] bool HasAnyIo() const noexcept { return io_mask_ != 0U; }

  // Direct read-only slot inspection for unit tests.
  [[nodiscard]] const Slot& SlotAt(size_t idx) const noexcept { return slots_[idx]; }

  // Returns `true` iff any enabled execution breakpoint (`R/W == 00`) lies on
  // the 4 KiB linear page containing `pc`. Intentionally ignores `RFLAGS.RF`
  // so direct TB chaining / `JumpCache` installation never bypasses an armed
  // exec breakpoint page.
  [[nodiscard]] bool HasExecBreakpointOnPage(Addr pc) const noexcept {
    if (exec_mask_ == 0U) {
      return false;
    }
    return HasExecOnPageSlow(pc);
  }

  // Returns `true` iff any enabled data watchpoint (`R/W == 01` or `11`) lies
  // on the 4 KiB linear page containing `vaddr`. Since `aligned_addr` is
  // naturally `len`-aligned (`1..8` bytes), a slot never straddles 4 KiB pages.
  [[nodiscard]] bool HasDataWatchOnPage(Addr vaddr) const noexcept {
    if (data_mask_ == 0U) {
      return false;
    }
    return HasDataOnPageSlow(vaddr);
  }

  // Returns the 4-bit `DR6.B0..B3` mask of all enabled execution breakpoints
  // matching exact linear address `pc`.
  [[nodiscard]] uint8_t MatchExec(Addr pc) const noexcept;

  // Returns the 4-bit `DR6.B0..B3` mask of all enabled data watchpoints
  // overlapping `[vaddr, vaddr + size)` for a read (`!is_write`) or write
  // (`is_write`) access.
  [[nodiscard]] uint8_t MatchData(Addr vaddr, size_t size, bool is_write) const noexcept;

  // Returns the 4-bit `DR6.B0..B3` mask of all enabled I/O watchpoints
  // (`CR4.DE == 1 && R/W == 10`) overlapping I/O port range
  // `[port, port + size)`.
  [[nodiscard]] uint8_t MatchIo(uint16_t port, uint8_t size) const noexcept;

 private:
  [[nodiscard]] bool HasExecOnPageSlow(Addr pc) const noexcept;
  [[nodiscard]] bool HasDataOnPageSlow(Addr vaddr) const noexcept;

  std::array<Slot, kNumSlots> slots_{};
  uint8_t exec_mask_ = 0U;
  uint8_t data_mask_ = 0U;
  uint8_t io_mask_ = 0U;
};

}  // namespace prism
