// =============================================================================
// hw/sifive/sd_spi_card.cpp — SD v2.0 SPI Card (`mmc-spi-slot`) Implementation
// =============================================================================

#include "hw/sifive/sd_spi_card.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <utility>

namespace prism {
namespace {

constexpr uint64_t kSdhcUnitBytes = 512ULL * 1024ULL;  // 512 KiB per CSD v2.0 unit.

constexpr uint8_t kR1Idle = 0x01U;
constexpr uint8_t kR1IllegalCmd = 0x04U;
constexpr uint8_t kR1AddrError = 0x20U;
constexpr uint8_t kR1ParamError = 0x40U;

constexpr uint8_t kTokenStartSingle = 0xFEU;
constexpr uint8_t kTokenStartMultiWrite = 0xFCU;
constexpr uint8_t kTokenStopMultiWrite = 0xFDU;
constexpr uint8_t kDataRespAccepted = 0x05U;
constexpr uint8_t kDataRespWriteError = 0x0DU;

// Standard SD CRC-7 (`x^7 + x^3 + 1`), returned shifted left by 1 with stop bit 1.
uint8_t ComputeCrc7(const uint8_t* data, size_t len) noexcept {
  uint8_t crc = 0U;
  for (size_t i = 0U; i < len; ++i) {
    uint8_t byte = data[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc <<= 1U;
      if (((byte ^ crc) & 0x80U) != 0U) {
        crc ^= 0x09U;
      }
      byte <<= 1U;
    }
  }
  return static_cast<uint8_t>((crc << 1U) | 0x01U);
}

// Standard SD CRC-16-CCITT (`x^16 + x^12 + x^5 + 1`, init `0x0000`).
uint16_t ComputeCrc16(const uint8_t* data, size_t len) noexcept {
  uint16_t crc = 0U;
  for (size_t i = 0U; i < len; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8U;
    for (int bit = 0; bit < 8; ++bit) {
      if ((crc & 0x8000U) != 0U) {
        crc = static_cast<uint16_t>((crc << 1U) ^ 0x1021U);
      } else {
        crc <<= 1U;
      }
    }
  }
  return crc;
}

}  // namespace

SdSpiCard::SdSpiCard(int fd, uint64_t capacity_bytes, std::vector<uint8_t> mem_image)
    : fd_(fd),
      capacity_bytes_(capacity_bytes & ~(uint64_t{kSectorSize} - 1ULL)),
      is_sdhc_(capacity_bytes_ >= kSdhcUnitBytes && (capacity_bytes_ % kSdhcUnitBytes) == 0ULL),
      mem_image_(std::move(mem_image)) {}

SdSpiCard::~SdSpiCard() {
  FlushBacking();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

Result<std::unique_ptr<SdSpiCard>> SdSpiCard::OpenFile(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDWR);
  if (fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "SdSpiCard: failed to open '{}': {}", path,
                          std::strerror(errno));
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kSectorSize)) {
    ::close(fd);
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "SdSpiCard: image '{}' must be at least {} bytes", path, kSectorSize);
  }

  const uint64_t cap = static_cast<uint64_t>(st.st_size);
  return std::unique_ptr<SdSpiCard>(new SdSpiCard(fd, cap, {}));
}

std::unique_ptr<SdSpiCard> SdSpiCard::CreateInMemory(std::vector<uint8_t> image) {
  const uint64_t cap = static_cast<uint64_t>(image.size());
  return std::unique_ptr<SdSpiCard>(new SdSpiCard(-1, cap, std::move(image)));
}

bool SdSpiCard::ReadSector(uint64_t sector_idx, std::array<uint8_t, kSectorSize>& out) const {
  const uint64_t byte_off = sector_idx * kSectorSize;
  if (byte_off > capacity_bytes_ || kSectorSize > capacity_bytes_ - byte_off) {
    return false;
  }

  if (fd_ >= 0) {
    size_t done = 0U;
    while (done < kSectorSize) {
      const ssize_t n =
          ::pread(fd_, out.data() + done, kSectorSize - done, static_cast<off_t>(byte_off + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        std::fill(out.begin() + static_cast<ptrdiff_t>(done), out.end(), 0U);
        break;
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }

  std::copy_n(mem_image_.begin() + static_cast<ptrdiff_t>(byte_off), kSectorSize, out.begin());
  return true;
}

bool SdSpiCard::WriteSector(uint64_t sector_idx, const std::array<uint8_t, kSectorSize>& in) {
  const uint64_t byte_off = sector_idx * kSectorSize;
  if (byte_off > capacity_bytes_ || kSectorSize > capacity_bytes_ - byte_off) {
    return false;
  }

  if (fd_ >= 0) {
    size_t done = 0U;
    while (done < kSectorSize) {
      const ssize_t n =
          ::pwrite(fd_, in.data() + done, kSectorSize - done, static_cast<off_t>(byte_off + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }

  std::copy_n(in.begin(), kSectorSize, mem_image_.begin() + static_cast<ptrdiff_t>(byte_off));
  return true;
}

void SdSpiCard::FlushBacking() {
  if (fd_ >= 0) {
    (void)::fsync(fd_);
  }
}

std::array<uint8_t, 16> SdSpiCard::BuildCsd() const {
  std::array<uint8_t, 16> csd{};
  if (is_sdhc_) {
    // SDHC CSD Version 2.0 (SD Physical Layer Spec §5.3.3).
    const uint32_t c_size = static_cast<uint32_t>((capacity_bytes_ / kSdhcUnitBytes) - 1ULL);
    csd[0] = 0x40U;  // CSD_STRUCTURE = 1 (v2.0)
    csd[1] = 0x0EU;  // TAAC = 1 ms
    csd[2] = 0x00U;  // NSAC = 0
    csd[3] = 0x32U;  // TRAN_SPEED = 25 MHz
    csd[4] = 0x5BU;  // CCC[11:4]
    csd[5] = 0x59U;  // CCC[3:0]=5, READ_BL_LEN=9 (512 B)
    csd[6] = 0x00U;
    csd[7] = static_cast<uint8_t>((c_size >> 16U) & 0x3FU);
    csd[8] = static_cast<uint8_t>((c_size >> 8U) & 0xFFU);
    csd[9] = static_cast<uint8_t>(c_size & 0xFFU);
    csd[10] = 0x7FU;  // ERASE_BLK_EN=1, SECTOR_SIZE[6:1]=0x3F
    csd[11] = 0x80U;  // SECTOR_SIZE[0]=1
    csd[12] = 0x0AU;  // R2W_FACTOR=2, WRITE_BL_LEN[3:2]=2
    csd[13] = 0x40U;  // WRITE_BL_LEN[1:0]=1 -> 9 (512 B)
    csd[14] = 0x00U;
    csd[15] = ComputeCrc7(csd.data(), 15U);
    return csd;
  }

  // SDSC CSD Version 1.0 (SD Physical Layer Spec §5.3.2):
  // `capacity = (C_SIZE + 1) * 2^(C_SIZE_MULT + 2) * 512`.
  const uint64_t total_sectors = std::max<uint64_t>(1ULL, capacity_bytes_ / kSectorSize);
  uint32_t mult_exp = 0U;
  while (mult_exp < 7U && (total_sectors >> (mult_exp + 2U)) > 4096ULL) {
    ++mult_exp;
  }
  const uint32_t c_size =
      static_cast<uint32_t>(std::min<uint64_t>(4095ULL, (total_sectors >> (mult_exp + 2U)) - 1ULL));

  csd[0] = 0x00U;  // CSD_STRUCTURE = 0 (v1.0)
  csd[1] = 0x0EU;  // TAAC
  csd[2] = 0x00U;  // NSAC
  csd[3] = 0x32U;  // TRAN_SPEED = 25 MHz
  csd[4] = 0x5BU;  // CCC[11:4]
  csd[5] = 0x59U;  // CCC[3:0]=5, READ_BL_LEN=9 (512 B)
  csd[6] = static_cast<uint8_t>((c_size >> 10U) & 0x03U);
  csd[7] = static_cast<uint8_t>((c_size >> 2U) & 0xFFU);
  csd[8] = static_cast<uint8_t>((c_size & 0x03U) << 6U);
  csd[9] = static_cast<uint8_t>((mult_exp >> 1U) & 0x03U);
  csd[10] = static_cast<uint8_t>(((mult_exp & 0x01U) << 7U) | 0x7FU);
  csd[11] = 0x80U;
  csd[12] = 0x0AU;
  csd[13] = 0x40U;
  csd[14] = 0x00U;
  csd[15] = ComputeCrc7(csd.data(), 15U);
  return csd;
}

std::array<uint8_t, 16> SdSpiCard::BuildCid() const {
  std::array<uint8_t, 16> cid = {
      0x50U, 'P',   'R',   'P',   'R',   'I', 'S', 'M',  // MID + OID + PNM ("PRISM")
      0x10U, 0x00U, 0x00U, 0x00U, 0x01U,                 // PRV 1.0 + PSN 1
      0x01U, 0xA0U, 0x00U,                               // MDT + CRC placeholder
  };
  cid[15] = ComputeCrc7(cid.data(), 15U);
  return cid;
}

void SdSpiCard::QueueDataPacket(const uint8_t* data, size_t len) {
  resp_queue_.push_back(kTokenStartSingle);
  for (size_t i = 0U; i < len; ++i) {
    resp_queue_.push_back(data[i]);
  }
  const uint16_t crc = ComputeCrc16(data, len);
  resp_queue_.push_back(static_cast<uint8_t>(crc >> 8U));
  resp_queue_.push_back(static_cast<uint8_t>(crc & 0xFFU));
}

void SdSpiCard::QueueNextMultiReadBlock() {
  std::array<uint8_t, kSectorSize> sector{};
  if (!ReadSector(cur_sector_, sector)) {
    multi_read_active_ = false;
    state_ = State::IDLE;
    return;
  }
  ++cur_sector_;
  QueueDataPacket(sector.data(), sector.size());
  state_ = State::SEND_RESP;
}

void SdSpiCard::DispatchCommand() {
  const uint8_t cmd = cmd_buf_[0] & 0x3FU;
  const uint32_t arg =
      (static_cast<uint32_t>(cmd_buf_[1]) << 24U) | (static_cast<uint32_t>(cmd_buf_[2]) << 16U) |
      (static_cast<uint32_t>(cmd_buf_[3]) << 8U) | static_cast<uint32_t>(cmd_buf_[4]);
  const uint8_t base_r1 = in_idle_state_ ? kR1Idle : 0x00U;

  resp_queue_.clear();
  // SD Physical Layer Spec §7.5.1 (SPI Mode): Ncr command response delay is
  // 1..8 bytes of 0xFF between the command CRC byte and the R1 response byte.
  // Linux `mmc_spi_command_send()` transmits one trailing 0xFF byte in the
  // TX-only command transfer before switching to RX to sample R1.
  resp_queue_.push_back(0xFFU);
  state_ = State::SEND_RESP;

  // CMD0 always resets the card and CMD55 always re-arms APP_CMD, even if an
  // earlier APP_CMD was not followed by an ACMD.
  if (app_cmd_pending_ && cmd != 0U && cmd != 55U) {
    app_cmd_pending_ = false;
    switch (cmd) {
      case 41U:  // ACMD41: SD_SEND_OP_COND
        in_idle_state_ = false;
        resp_queue_.push_back(0x00U);
        return;

      case 51U: {  // ACMD51: SEND_SCR (8 bytes + CRC16)
        resp_queue_.push_back(base_r1);
        // SD Spec v2.00, 1-bit/4-bit bus widths supported.
        const std::array<uint8_t, 8> scr = {0x02U, 0x35U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U};
        QueueDataPacket(scr.data(), scr.size());
        return;
      }

      case 13U: {  // ACMD13: SD_STATUS (64 bytes + CRC16)
        resp_queue_.push_back(base_r1);
        std::array<uint8_t, 64> sd_status{};
        QueueDataPacket(sd_status.data(), sd_status.size());
        return;
      }

      case 22U: {  // ACMD22: SEND_NUM_WR_BLOCKS (4 bytes + CRC16)
        resp_queue_.push_back(base_r1);
        const std::array<uint8_t, 4> wr_blocks = {0x00U, 0x00U, 0x00U, 0x01U};
        QueueDataPacket(wr_blocks.data(), wr_blocks.size());
        return;
      }

      case 23U:  // ACMD23: SET_WR_BLK_ERASE_COUNT
        resp_queue_.push_back(base_r1);
        return;

      default:
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1IllegalCmd));
        return;
    }
  }

  switch (cmd) {
    case 0U:  // CMD0: GO_IDLE_STATE
      in_idle_state_ = true;
      app_cmd_pending_ = false;
      multi_read_active_ = false;
      resp_queue_.push_back(kR1Idle);
      break;

    case 6U: {  // CMD6: SWITCH_FUNC (64-byte status block + CRC16)
      resp_queue_.push_back(base_r1);
      std::array<uint8_t, 64> sw_status{};
      sw_status[1] = 0x01U;   // max current
      sw_status[13] = 0x01U;  // group 1 default mode supported
      QueueDataPacket(sw_status.data(), sw_status.size());
      break;
    }

    case 8U:  // CMD8: SEND_IF_COND (R7: R1 + echo voltage/check pattern)
      resp_queue_.push_back(base_r1);
      resp_queue_.push_back(0x00U);
      resp_queue_.push_back(0x00U);
      resp_queue_.push_back(static_cast<uint8_t>((arg >> 8U) & 0x0FU));
      resp_queue_.push_back(static_cast<uint8_t>(arg & 0xFFU));
      break;

    case 9U: {  // CMD9: SEND_CSD (16 bytes + CRC16)
      resp_queue_.push_back(base_r1);
      const auto csd = BuildCsd();
      QueueDataPacket(csd.data(), csd.size());
      break;
    }

    case 10U: {  // CMD10: SEND_CID (16 bytes + CRC16)
      resp_queue_.push_back(base_r1);
      const auto cid = BuildCid();
      QueueDataPacket(cid.data(), cid.size());
      break;
    }

    case 12U:  // CMD12: STOP_TRANSMISSION (1 stuff byte 0xFF + R1b 0x00)
      multi_read_active_ = false;
      resp_queue_.push_back(0xFFU);
      resp_queue_.push_back(0x00U);
      break;

    case 13U:  // CMD13: SEND_STATUS (R2: 2 bytes)
      resp_queue_.push_back(base_r1);
      resp_queue_.push_back(0x00U);
      break;

    case 16U:  // CMD16: SET_BLOCKLEN
      resp_queue_.push_back((arg == kSectorSize) ? base_r1
                                                 : static_cast<uint8_t>(base_r1 | kR1ParamError));
      break;

    case 17U: {  // CMD17: READ_SINGLE_BLOCK
      if (!is_sdhc_ && (arg % kSectorSize) != 0U) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1AddrError));
        break;
      }
      const uint64_t sector_idx = is_sdhc_ ? static_cast<uint64_t>(arg) : (arg / kSectorSize);
      std::array<uint8_t, kSectorSize> sector{};
      if (!ReadSector(sector_idx, sector)) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1ParamError));
        break;
      }
      resp_queue_.push_back(0x00U);
      QueueDataPacket(sector.data(), sector.size());
      break;
    }

    case 18U: {  // CMD18: READ_MULTIPLE_BLOCK
      if (!is_sdhc_ && (arg % kSectorSize) != 0U) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1AddrError));
        break;
      }
      cur_sector_ = is_sdhc_ ? static_cast<uint64_t>(arg) : (arg / kSectorSize);
      std::array<uint8_t, kSectorSize> sector{};
      if (!ReadSector(cur_sector_, sector)) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1ParamError));
        break;
      }
      ++cur_sector_;
      multi_read_active_ = true;
      resp_queue_.push_back(0x00U);
      QueueDataPacket(sector.data(), sector.size());
      break;
    }

    case 24U:  // CMD24: WRITE_BLOCK
      if (!is_sdhc_ && (arg % kSectorSize) != 0U) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1AddrError));
        break;
      }
      cur_sector_ = is_sdhc_ ? static_cast<uint64_t>(arg) : (arg / kSectorSize);
      if (cur_sector_ * kSectorSize >= capacity_bytes_) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1ParamError));
        break;
      }
      resp_queue_.push_back(0x00U);
      // After emitting R1, transition to wait for `0xFE` start-block token.
      state_ = State::WRITE_WAIT_TOKEN;
      break;

    case 25U:  // CMD25: WRITE_MULTIPLE_BLOCK
      if (!is_sdhc_ && (arg % kSectorSize) != 0U) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1AddrError));
        break;
      }
      cur_sector_ = is_sdhc_ ? static_cast<uint64_t>(arg) : (arg / kSectorSize);
      if (cur_sector_ * kSectorSize >= capacity_bytes_) {
        resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1ParamError));
        break;
      }
      resp_queue_.push_back(0x00U);
      state_ = State::MULTI_WRITE_WAIT_TOKEN;
      break;

    case 55U:  // CMD55: APP_CMD
      app_cmd_pending_ = true;
      resp_queue_.push_back(base_r1);
      break;

    case 58U: {  // CMD58: READ_OCR (R3: R1 + 32-bit OCR)
      // Bit 31 = power-up complete (when not idle); bit 30 = CCS (SDHC);
      // bits 23:15 = 2.7..3.6V VDD window (`0x00FF8000`).
      uint32_t ocr = 0x00FF'8000U;
      if (!in_idle_state_) {
        ocr |= 0x8000'0000U;
        if (is_sdhc_) {
          ocr |= 0x4000'0000U;
        }
      }
      resp_queue_.push_back(base_r1);
      resp_queue_.push_back(static_cast<uint8_t>((ocr >> 24U) & 0xFFU));
      resp_queue_.push_back(static_cast<uint8_t>((ocr >> 16U) & 0xFFU));
      resp_queue_.push_back(static_cast<uint8_t>((ocr >> 8U) & 0xFFU));
      resp_queue_.push_back(static_cast<uint8_t>(ocr & 0xFFU));
      break;
    }

    case 59U:  // CMD59: CRC_ON_OFF
      resp_queue_.push_back(base_r1);
      break;

    default:
      resp_queue_.push_back(static_cast<uint8_t>(base_r1 | kR1IllegalCmd));
      break;
  }
}

void SdSpiCard::SetChipSelect(bool active) {
  if (!active && selected_) {
    // Deasserting CS aborts any incomplete command frame cleanly.
    if (state_ == State::COLLECT_CMD) {
      state_ = State::IDLE;
      cmd_pos_ = 0U;
    }
  }
  selected_ = active;
}

uint8_t SdSpiCard::TransferByte(uint8_t tx_byte) {
  if (!selected_) {
    return 0xFFU;
  }

  // Drain any queued R1 / data-response bytes first for write states.
  if ((state_ == State::WRITE_WAIT_TOKEN || state_ == State::MULTI_WRITE_WAIT_TOKEN) &&
      !resp_queue_.empty()) {
    const uint8_t out = resp_queue_.front();
    resp_queue_.pop_front();
    return out;
  }

  switch (state_) {
    case State::IDLE:
      if ((tx_byte & 0xC0U) == 0x40U) {
        cmd_buf_[0] = tx_byte;
        cmd_pos_ = 1U;
        state_ = State::COLLECT_CMD;
      }
      return 0xFFU;

    case State::COLLECT_CMD:
      cmd_buf_[cmd_pos_++] = tx_byte;
      if (cmd_pos_ == 6U) {
        cmd_pos_ = 0U;
        DispatchCommand();
      }
      return 0xFFU;

    case State::SEND_RESP: {
      // Allow `CMD12` (`0x4C`) to interrupt an active multi-block read stream.
      if (multi_read_active_ && tx_byte == 0x4CU) {
        multi_read_active_ = false;
        resp_queue_.clear();
        cmd_buf_[0] = tx_byte;
        cmd_pos_ = 1U;
        state_ = State::COLLECT_CMD;
        return 0xFFU;
      }

      if (resp_queue_.empty()) {
        state_ = multi_read_active_ ? State::MULTI_READ_NEXT : State::IDLE;
        return 0xFFU;
      }

      const uint8_t out = resp_queue_.front();
      resp_queue_.pop_front();
      if (resp_queue_.empty()) {
        state_ = multi_read_active_ ? State::MULTI_READ_NEXT : State::IDLE;
      }
      return out;
    }

    case State::MULTI_READ_NEXT:
      if ((tx_byte & 0xC0U) == 0x40U) {
        multi_read_active_ = false;
        cmd_buf_[0] = tx_byte;
        cmd_pos_ = 1U;
        state_ = State::COLLECT_CMD;
        return 0xFFU;
      }
      QueueNextMultiReadBlock();
      if (!resp_queue_.empty()) {
        const uint8_t out = resp_queue_.front();
        resp_queue_.pop_front();
        return out;
      }
      return 0xFFU;

    case State::WRITE_WAIT_TOKEN:
      if (tx_byte == kTokenStartSingle) {
        write_pos_ = 0U;
        write_crc_left_ = 2U;
        state_ = State::WRITE_DATA;
      }
      return 0xFFU;

    case State::WRITE_DATA:
      if (write_pos_ < kSectorSize) {
        write_buf_[write_pos_++] = tx_byte;
        return 0xFFU;
      }
      --write_crc_left_;
      if (write_crc_left_ == 0U) {
        const bool ok = WriteSector(cur_sector_, write_buf_);
        resp_queue_.clear();
        resp_queue_.push_back(ok ? kDataRespAccepted : kDataRespWriteError);
        state_ = State::SEND_RESP;
      }
      return 0xFFU;

    case State::MULTI_WRITE_WAIT_TOKEN:
      if (tx_byte == kTokenStartMultiWrite) {
        write_pos_ = 0U;
        write_crc_left_ = 2U;
        state_ = State::MULTI_WRITE_DATA;
      } else if (tx_byte == kTokenStopMultiWrite) {
        state_ = State::IDLE;
      }
      return 0xFFU;

    case State::MULTI_WRITE_DATA:
      if (write_pos_ < kSectorSize) {
        write_buf_[write_pos_++] = tx_byte;
        return 0xFFU;
      }
      --write_crc_left_;
      if (write_crc_left_ == 0U) {
        const bool ok = WriteSector(cur_sector_, write_buf_);
        ++cur_sector_;
        resp_queue_.clear();
        resp_queue_.push_back(ok ? kDataRespAccepted : kDataRespWriteError);
        state_ = State::MULTI_WRITE_WAIT_TOKEN;
      }
      return 0xFFU;
  }

  return 0xFFU;
}

void SdSpiCard::ResetProtocolState() {
  selected_ = false;
  in_idle_state_ = true;
  app_cmd_pending_ = false;
  multi_read_active_ = false;
  state_ = State::IDLE;
  cmd_pos_ = 0U;
  resp_queue_.clear();
  cur_sector_ = 0ULL;
  write_pos_ = 0U;
  write_crc_left_ = 0U;
}

void SdSpiCard::Reset() {
  FlushBacking();
  ResetProtocolState();
}

}  // namespace prism
