#pragma once

// =============================================================================
// core/mmu/io_port_space.hpp — 16-Bit x86 I/O Port Bus & Range Dispatch
// =============================================================================
//
// Models the 64 KiB (16-bit, `0x0000..0xFFFF`) x86 I/O port address space
// (`IoPortSpace`) shared by x86-64 `IN`/`OUT`/`INS`/`OUTS` execution paths,
// device wiring, and debugger inspection:
//   - Disjoint port ranges `[base, base + count)` registered via
//     `RegisterPortRange(base, count, dev)` and stored sorted by ascending
//     `base` for O(log N) binary-search dispatch.
//   - Width-validated (`1`, `2`, or `4` bytes) `Read`, `Peek`, and `Write`
//     methods forwarding exact relative offsets and masked values to the
//     owning `IoPortDevice`.
//   - Standard x86 floating-bus semantics (`0xFF`/`0xFFFF`/`0xFFFF'FFFF`) for
//     unmapped, out-of-range, range-straddling, and 16-bit-wrapping reads,
//     with silent drop on corresponding writes and `0` return on invalid widths.
//
// ARCHITECTURAL INVARIANTS:
// 1. Every registered range satisfies `count > 0`, `dev != nullptr`, and
//    `uint32_t(base) + count <= 0x10000U`, and is pairwise disjoint from all
//    previously registered ranges.
// 2. Only `1`, `2`, and `4`-byte accesses are valid on the 16-bit I/O port bus;
//    any other width returns `0` on `Read`/`Peek` and performs no device I/O.
// 3. Port containment uses overflow-safe `offset < count && size <= count - offset`
//    arithmetic, guaranteeing neither range straddles nor `0xFFFF` wraparound
//    can ever reach a device.
// =============================================================================

#include <cstdint>
#include <vector>

#include "core/io_port_device.hpp"
#include "core/status.hpp"

namespace prism {

// Registered 16-bit I/O port window forwarding accesses to `dev`.
struct IoPortRange {
  uint16_t base = 0;
  uint32_t count = 0;
  IoPortDevice* dev = nullptr;
};

// 16-bit I/O port bus routing `1`/`2`/`4`-byte accesses to disjoint peripherals.
class IoPortSpace {
 public:
  static constexpr uint32_t kPortSpaceSize = 0x10000U;

  // Attaches a non-null `IoPortDevice` covering `[base, base + count)`.
  // Rejects `dev == nullptr`, `count == 0`, ranges extending past `0x10000`,
  // or overlaps with any previously registered range
  // (`ErrorCode::INVALID_ARGUMENT`).
  Status RegisterPortRange(uint16_t base, uint32_t count, IoPortDevice* dev);

  // Reads `size` (`1`, `2`, or `4`) bytes from I/O `port`. Returns all-ones
  // (`0xFF` / `0xFFFF` / `0xFFFF'FFFF`) for unmapped, straddling, or wrapping
  // accesses, and `0` for invalid widths outside `{1, 2, 4}`.
  uint32_t Read(uint16_t port, uint8_t size);

  // Side-effect-free read for debuggers: dispatches `IoPortDevice::PeekPort`
  // on mapped ranges with the same width validation, masking, and floating-bus
  // semantics as `Read`.
  uint32_t Peek(uint16_t port, uint8_t size);

  // Writes the low `size` (`1`, `2`, or `4`) bytes of `value` to I/O `port`.
  // Silently drops writes to unmapped, straddling, wrapping, or invalid-width
  // ports.
  void Write(uint16_t port, uint8_t size, uint32_t value);

  // Returns `true` iff `size` is in `{1, 2, 4}` and `[port, port + size)`
  // lies completely within a single registered port range.
  bool IsPortMapped(uint16_t port, uint8_t size) const noexcept;

  // Resets every unique registered `IoPortDevice` once in ascending port-range
  // order.
  void ResetAll();

 private:
  uint32_t ReadCore(uint16_t port, uint8_t size, bool peek);
  const IoPortRange* FindPortRange(uint16_t port, uint8_t size) const noexcept;

  std::vector<IoPortRange> port_ranges_;
};

}  // namespace prism
