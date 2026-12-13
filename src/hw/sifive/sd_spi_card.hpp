#pragma once

// =============================================================================
// hw/sifive/sd_spi_card.hpp — SD v2.0 SPI Card (`mmc-spi-slot`) for SiFive QSPI2
// =============================================================================
//
// Models a file-backed or in-memory SD v2.0 SPI card attached to `QSPI2` CS0
// (`0x1005_0000`, PLIC IRQ 6, `mmc-spi-slot` in FU540 DTB), compatible with
// upstream Linux `drivers/mmc/host/mmc_spi.c` + `of_mmc_spi.c` + `mmc_block.ko`:
//   - Addressing & CSD:
//       * SDHC (`CCS=1`, 512-byte sector-addressed, CSD v2.0) whenever card
//         capacity is a multiple of 512 KiB (`>= 512 KiB`, covering 8 MiB
//         `disk.ext4`, 256 MiB `rootfs.ext4`, etc.).
//       * SDSC (`CCS=0`, byte-addressed, CSD v1.0) for smaller or non-512-KiB-
//         aligned images.
//   - Commands implemented:
//       * `CMD0`  (GO_IDLE_STATE), `CMD6` (SWITCH_FUNC), `CMD8` (SEND_IF_COND)
//       * `CMD9`  (SEND_CSD), `CMD10` (SEND_CID), `CMD12` (STOP_TRANSMISSION)
//       * `CMD13` (SEND_STATUS), `CMD16` (SET_BLOCKLEN)
//       * `CMD17` (READ_SINGLE_BLOCK), `CMD18` (READ_MULTIPLE_BLOCK)
//       * `CMD24` (WRITE_BLOCK), `CMD25` (WRITE_MULTIPLE_BLOCK)
//       * `CMD55` (APP_CMD), `CMD58` (READ_OCR), `CMD59` (CRC_ON_OFF)
//       * `ACMD41` (SD_SEND_OP_COND), `ACMD51` (SEND_SCR)
//   - Computes exact CRC-7 (CSD/CID) and CRC-16-CCITT on every data packet sent
//     to the host so Linux `mmc_spi` hardware CRC checks pass cleanly.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "core/status.hpp"
#include "hw/sifive/spi_slave.hpp"

namespace prism {

// SD v2.0 SPI card slave backed by a raw host image file or in-memory buffer.
class SdSpiCard final : public SpiSlave {
 public:
  static constexpr uint32_t kSectorSize = 512U;

  // Opens an existing raw disk image at `path` for persistent read/write access.
  static Result<std::unique_ptr<SdSpiCard>> OpenFile(const std::string& path);

  // Creates an in-memory SD card image (for deterministic unit tests).
  static std::unique_ptr<SdSpiCard> CreateInMemory(std::vector<uint8_t> image);

  ~SdSpiCard() override;

  SdSpiCard(const SdSpiCard&) = delete;
  SdSpiCard& operator=(const SdSpiCard&) = delete;

  void SetChipSelect(bool active) override;
  uint8_t TransferByte(uint8_t tx_byte) override;
  void Reset() override;

  uint64_t CapacityBytes() const noexcept { return capacity_bytes_; }
  bool IsSdhc() const noexcept { return is_sdhc_; }

  // Exposes the in-memory backing image (empty for file-backed cards).
  const std::vector<uint8_t>& InMemoryImage() const noexcept { return mem_image_; }

 private:
  enum class State : uint8_t {
    IDLE,
    COLLECT_CMD,
    SEND_RESP,
    MULTI_READ_NEXT,
    WRITE_WAIT_TOKEN,
    WRITE_DATA,
    MULTI_WRITE_WAIT_TOKEN,
    MULTI_WRITE_DATA,
  };

  SdSpiCard(int fd, uint64_t capacity_bytes, std::vector<uint8_t> mem_image);

  bool ReadSector(uint64_t sector_idx, std::array<uint8_t, kSectorSize>& out) const;
  bool WriteSector(uint64_t sector_idx, const std::array<uint8_t, kSectorSize>& in);
  void FlushBacking();

  std::array<uint8_t, 16> BuildCsd() const;
  std::array<uint8_t, 16> BuildCid() const;
  void QueueDataPacket(const uint8_t* data, size_t len);
  void QueueNextMultiReadBlock();
  void DispatchCommand();
  void ResetProtocolState();

  int fd_ = -1;
  uint64_t capacity_bytes_ = 0ULL;
  bool is_sdhc_ = false;
  std::vector<uint8_t> mem_image_;

  bool selected_ = false;
  bool in_idle_state_ = true;
  bool app_cmd_pending_ = false;
  bool multi_read_active_ = false;

  State state_ = State::IDLE;
  std::array<uint8_t, 6> cmd_buf_{};
  uint8_t cmd_pos_ = 0U;
  std::deque<uint8_t> resp_queue_;

  uint64_t cur_sector_ = 0ULL;
  std::array<uint8_t, kSectorSize> write_buf_{};
  size_t write_pos_ = 0U;
  uint8_t write_crc_left_ = 0U;
};

}  // namespace prism
