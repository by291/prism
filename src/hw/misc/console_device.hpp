#pragma once

// =============================================================================
// hw/misc/console_device.hpp — Abstract Platform Serial Console Contract
// =============================================================================
//
// Decouples `Machine`, `HostConsole`, and `PlatformBoard` from the concrete
// UART IP block mounted by a board:
//   - `Uart16550` (`--machine virt`, NS16550A at `0x1000_0000`)
//   - `SifiveUart` (`--machine sifive_u`, SiFive UART0 at `0x1001_0000`)
// =============================================================================

#include <cstdint>
#include <functional>

namespace prism {

// Board-agnostic byte-stream serial console interface.
class ConsoleDevice {
 public:
  virtual ~ConsoleDevice() = default;

  // Registers or replaces the host callback invoked synchronously on every
  // transmitted guest byte (always invoked outside internal device locks).
  virtual void SetTxCallback(std::function<void(uint8_t)> cb) = 0;

  // Enqueues an incoming host byte into the device's bounded RX FIFO and
  // updates the platform interrupt line when RX interrupts are enabled.
  virtual void PushRxByte(uint8_t byte) = 0;
};

}  // namespace prism
