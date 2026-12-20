#pragma once

// =============================================================================
// core/io_port_device.hpp — Abstract 16-bit I/O Port Peripheral Interface
// =============================================================================
//
// Defines the uniform `IoPortDevice` contract implemented by legacy x86-64
// port-mapped peripherals (8259 PIC, 8254 PIT, MC146818 CMOS/RTC, 16550 UART,
// PCI configuration mechanism #1 `0xCF8`/`0xCFC`, Bochs/QEMU debug ports, and
// ACPI PM registers) and dispatched by `IoPortSpace`:
//   - `ReadPort(offset, size)`: performs an 8/16/32-bit I/O port read relative
//     to the registered range base port.
//   - `PeekPort(offset, size)`: side-effect-free debugger inspection read.
//   - `WritePort(offset, size, value)`: performs a width-qualified I/O port
//     write relative to the registered range base port.
//   - `Reset()`: restores guest-visible registers and latched state to power-on
//     reset defaults while preserving static host wiring.
//
// Lives in `src/core/` (Layer 0) as a pure `<cstdint>` interface so
// `src/core/mmu/io_port_space.*` dispatches I/O port peripherals without
// depending back on `src/hw/` (Layer 2).
// =============================================================================

#include <cstdint>

namespace prism {

// Abstract interface for 16-bit I/O port peripherals attached to `IoPortSpace`.
class IoPortDevice {
 public:
  virtual ~IoPortDevice() = default;

  // Reads `size` bytes (`1`, `2`, or `4`) at port `offset` within the device's
  // registered range.
  virtual uint32_t ReadPort(uint16_t offset, uint8_t size) = 0;

  // Performs a side-effect-free debugger read of `size` bytes at port `offset`.
  // Devices whose normal `ReadPort` pops FIFOs or clears latched status bits
  // must override `PeekPort` so debugger inspection never perturbs guest state;
  // pure read devices inherit the default delegation to `ReadPort`.
  virtual uint32_t PeekPort(uint16_t offset, uint8_t size) { return ReadPort(offset, size); }

  // Writes the low `size` bytes (`1`, `2`, or `4`) of `value` at port `offset`.
  virtual void WritePort(uint16_t offset, uint8_t size, uint32_t value) = 0;

  // Restores guest-visible device registers, FIFOs, and latched interrupt state
  // to power-on reset defaults while preserving static host wiring.
  virtual void Reset() = 0;
};

}  // namespace prism
