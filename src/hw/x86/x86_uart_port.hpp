#pragma once

// =============================================================================
// hw/x86/x86_uart_port.hpp — x86_64 COM1 I/O Port Adapter over `Uart16550`
// =============================================================================
//
// Adapts the platform-agnostic `Uart16550` NS16550A controller (Layer 2) to
// the 16-bit x86 I/O port bus (`IoPortSpace`) at standard PC/Q35 COM1 base
// `0x03F8..0x03FF` wired to IOAPIC GSI 4:
//   - Delegates 1-byte port accesses at offsets `0..7` directly to `uart_`.
//   - Handles 2/4-byte accesses byte-by-byte in little-endian lane order,
//     returning `0xFF` on out-of-range lanes and dropping out-of-range writes.
//   - Exposes `Uart()` and `Console()` so board wiring attaches host stdin/
//     stdout directly to the underlying `ConsoleDevice`.
//
// Concurrency and lock ordering are inherited directly from `Uart16550`
// (`Uart16550::mu_` -> `PlatformIrqController::mu_`).
// =============================================================================

#include <cstdint>

#include "core/io_port_device.hpp"
#include "hw/intc/irq_controller.hpp"
#include "hw/misc/console_device.hpp"
#include "hw/misc/uart16550.hpp"

namespace prism {

// Thin `IoPortDevice` wrapper exposing `Uart16550` at COM1 (`0x03F8..0x03FF`).
class X86UartPort final : public IoPortDevice {
 public:
  static constexpr uint16_t kCom1Base = 0x03F8U;
  static constexpr uint32_t kCom1Size = 8U;
  static constexpr uint32_t kCom1Irq = 4U;

  explicit X86UartPort(PlatformIrqController& irq_ctrl, uint32_t irq = kCom1Irq);
  ~X86UartPort() override = default;

  X86UartPort(const X86UartPort&) = delete;
  X86UartPort& operator=(const X86UartPort&) = delete;

  Uart16550& Uart() noexcept { return uart_; }
  const Uart16550& Uart() const noexcept { return uart_; }

  ConsoleDevice* Console() noexcept { return &uart_; }
  const ConsoleDevice* Console() const noexcept { return &uart_; }

  uint32_t ReadPort(uint16_t offset, uint8_t size) override;
  uint32_t PeekPort(uint16_t offset, uint8_t size) override;
  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override;
  void Reset() override;

 private:
  uint32_t ReadImpl(uint16_t offset, uint8_t size, bool peek);

  Uart16550 uart_;
};

}  // namespace prism
