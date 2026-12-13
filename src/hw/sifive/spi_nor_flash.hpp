#pragma once

// =============================================================================
// hw/sifive/spi_nor_flash.hpp — JEDEC SPI NOR Flash (`IS25WP256`, 32 MiB)
// =============================================================================
//
// Models the HiFive Unleashed onboard ISSI `IS25WP256` 32 MiB JEDEC SPI NOR
// Flash attached to `QSPI0` CS0 (`jedec,spi-nor` in FU540 DTB, matching QEMU
// `hw/riscv/sifive_u.c` `is25wp256d`):
//   - JEDEC ID (`RDID 0x9F`): `0x9D, 0x70, 0x19` (ISSI, 1.8V, 256 Mbit / 32 MiB).
//   - Sparse 4 KiB page backing: unwritten pages implicitly read as `0xFF`
//     (erased NOR state) so idle boots consume 0 bytes of host RAM.
//   - NOR programming semantics: `PP` (`0x02`) / `4PP` (`0x12`) AND-mask bits
//     within the 256-byte page boundary (1->0 only) when `WEL` is set, while
//     `SE_4K` (`0x20`/`0x21`), `SE_64K` (`0xD8`/`0xDC`), and `BE` (`0xC7`/`0x60`)
//     restore pages to `0xFF`.
//   - Supports 3-byte & 4-byte addressing (`EN4B 0xB7` / `EX4B 0xE9`), `READ`
//     (`0x03`/`0x13`), `FAST_READ` (`0x0B`/`0x0C`), `RDSR` (`0x05`), `WRSR`
//     (`0x01`), `RDCR` (`0x15`), `WREN` (`0x06`), `WRDI` (`0x04`), and returns
//     `0xFF` for `RDSFDP` (`0x5A`) so Linux `spi-nor` uses its built-in
//     `is25wp256` table cleanly.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include "hw/sifive/spi_slave.hpp"

namespace prism {

// Sparse 32 MiB JEDEC IS25WP256 SPI NOR Flash slave for `SifiveQspi` (`QSPI0`).
class SpiNorFlash final : public SpiSlave {
 public:
  static constexpr uint32_t kTotalSize = 32U * 1024U * 1024U;
  static constexpr uint32_t kPageSize = 256U;
  static constexpr uint32_t kSector4kSize = 4096U;
  static constexpr uint32_t kSector64kSize = 65536U;

  // ISSI IS25WP256 JEDEC identification bytes (`RDID 0x9F`).
  static constexpr std::array<uint8_t, 3> kJedecId = {0x9DU, 0x70U, 0x19U};

  // Status register bits.
  static constexpr uint8_t kSrWip = 1U << 0U;
  static constexpr uint8_t kSrWel = 1U << 1U;

  SpiNorFlash() = default;

  void SetChipSelect(bool active) override;
  uint8_t TransferByte(uint8_t tx_byte) override;
  void Reset() override;

  // Diagnostic accessor returning the number of allocated 4 KiB pages.
  size_t AllocatedPageCount() const noexcept { return pages_.size(); }

 private:
  enum class State : uint8_t {
    IDLE,
    READ_ID,
    READ_SR,
    WRITE_SR,
    READ_CR,
    COLLECT_ADDR,
    DUMMY_BYTES,
    DATA_READ,
    DATA_READ_SFDP,
    DATA_PROGRAM,
    SINK,
  };

  uint8_t ReadFlashByte(uint32_t addr) const;
  void ProgramFlashByte(uint32_t addr, uint8_t val);
  void EraseRange(uint32_t addr, uint32_t len);
  void BeginCommand(uint8_t cmd);
  void OnAddressComplete();

  bool selected_ = false;
  bool addr4b_ = false;
  uint8_t status_reg_ = 0U;
  uint8_t config_reg_ = 0U;

  State state_ = State::IDLE;
  uint8_t cur_cmd_ = 0U;
  uint32_t addr_ = 0U;
  uint8_t addr_bytes_left_ = 0U;
  uint8_t dummy_bytes_left_ = 0U;
  uint8_t id_index_ = 0U;

  std::unordered_map<uint32_t, std::array<uint8_t, kSector4kSize>> pages_;
};

}  // namespace prism
