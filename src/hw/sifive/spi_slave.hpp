#pragma once

// =============================================================================
// hw/sifive/spi_slave.hpp — Abstract Byte-Stream SPI Peripheral Interface
// =============================================================================
//
// Decouples `SifiveQspi` (SiFive FU540 QSPI master controller) from concrete
// SPI slave devices attached on chip-select lines:
//   - `QSPI0` (`0x1004_0000`, PLIC IRQ 51): `SpiNorFlash` (32 MiB IS25WP256)
//   - `QSPI2` (`0x1005_0000`, PLIC IRQ  6): `SdSpiCard`   (`mmc-spi-slot` SD)
// =============================================================================

#include <cstdint>

namespace prism {

// Abstract SPI slave device shifted one byte at a time by `SifiveQspi`.
class SpiSlave {
 public:
  virtual ~SpiSlave() = default;

  // Updates active-low chip select state (`true` = slave selected / CS low).
  virtual void SetChipSelect(bool active) = 0;

  // Shifts one byte (`tx_byte` MOSI -> return value MISO) while selected.
  virtual uint8_t TransferByte(uint8_t tx_byte) = 0;

  // Resets volatile protocol state (preserving backing disk/flash contents as
  // appropriate for the concrete slave during warm reboot).
  virtual void Reset() = 0;
};

}  // namespace prism
