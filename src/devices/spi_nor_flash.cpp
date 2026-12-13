// =============================================================================
// devices/spi_nor_flash.cpp — JEDEC SPI NOR Flash (`IS25WP256`) Implementation
// =============================================================================

#include "devices/spi_nor_flash.hpp"

#include <algorithm>
#include <cstdint>

namespace prism {
namespace {

constexpr uint8_t kCmdWrSr = 0x01U;
constexpr uint8_t kCmdPageProg = 0x02U;
constexpr uint8_t kCmdRead = 0x03U;
constexpr uint8_t kCmdWrDi = 0x04U;
constexpr uint8_t kCmdRdSr = 0x05U;
constexpr uint8_t kCmdWrEn = 0x06U;
constexpr uint8_t kCmdFastRead = 0x0BU;
constexpr uint8_t kCmdFastRead4B = 0x0CU;
constexpr uint8_t kCmdPageProg4B = 0x12U;
constexpr uint8_t kCmdRead4B = 0x13U;
constexpr uint8_t kCmdRdCr = 0x15U;
constexpr uint8_t kCmdSectorErase4K = 0x20U;
constexpr uint8_t kCmdSectorErase4K4B = 0x21U;
constexpr uint8_t kCmdRdSfdp = 0x5AU;
constexpr uint8_t kCmdChipEraseAlt = 0x60U;
constexpr uint8_t kCmdRdId = 0x9FU;
constexpr uint8_t kCmdEn4B = 0xB7U;
constexpr uint8_t kCmdChipErase = 0xC7U;
constexpr uint8_t kCmdSectorErase64K = 0xD8U;
constexpr uint8_t kCmdSectorErase64K4B = 0xDCU;
constexpr uint8_t kCmdEx4B = 0xE9U;

}  // namespace

uint8_t SpiNorFlash::ReadFlashByte(uint32_t addr) const {
  const uint32_t wrapped = addr % kTotalSize;
  const uint32_t page_idx = wrapped / kSector4kSize;
  const auto it = pages_.find(page_idx);
  if (it == pages_.end()) {
    return 0xFFU;
  }
  return it->second[wrapped % kSector4kSize];
}

void SpiNorFlash::ProgramFlashByte(uint32_t addr, uint8_t val) {
  if ((status_reg_ & kSrWel) == 0U || val == 0xFFU) {
    return;
  }

  const uint32_t wrapped = addr % kTotalSize;
  const uint32_t page_idx = wrapped / kSector4kSize;
  auto [it, inserted] = pages_.try_emplace(page_idx);
  if (inserted) {
    it->second.fill(0xFFU);
  }
  // Real NOR flash programming can only clear bits (`1 -> 0`).
  it->second[wrapped % kSector4kSize] &= val;
}

void SpiNorFlash::EraseRange(uint32_t addr, uint32_t len) {
  if ((status_reg_ & kSrWel) == 0U) {
    return;
  }

  const uint32_t aligned = (addr % kTotalSize) & ~(len - 1U);
  const uint32_t first_page = aligned / kSector4kSize;
  const uint32_t page_count = len / kSector4kSize;
  for (uint32_t i = 0U; i < page_count; ++i) {
    pages_.erase(first_page + i);
  }
  status_reg_ &= static_cast<uint8_t>(~kSrWel);
}

void SpiNorFlash::SetChipSelect(bool active) {
  if (selected_ && !active) {
    // Programming commands clear WEL once the chip-select transaction ends.
    if (state_ == State::DATA_PROGRAM || state_ == State::WRITE_SR) {
      status_reg_ &= static_cast<uint8_t>(~kSrWel);
    }
    state_ = State::IDLE;
    cur_cmd_ = 0U;
    addr_ = 0U;
    addr_bytes_left_ = 0U;
    dummy_bytes_left_ = 0U;
    id_index_ = 0U;
  }
  selected_ = active;
}

void SpiNorFlash::BeginCommand(uint8_t cmd) {
  cur_cmd_ = cmd;
  addr_ = 0U;
  id_index_ = 0U;
  dummy_bytes_left_ = 0U;

  switch (cmd) {
    case kCmdRdId:
      state_ = State::READ_ID;
      break;
    case kCmdRdSr:
      state_ = State::READ_SR;
      break;
    case kCmdWrSr:
      state_ = State::WRITE_SR;
      break;
    case kCmdRdCr:
      state_ = State::READ_CR;
      break;
    case kCmdWrEn:
      status_reg_ |= kSrWel;
      state_ = State::SINK;
      break;
    case kCmdWrDi:
      status_reg_ &= static_cast<uint8_t>(~kSrWel);
      state_ = State::SINK;
      break;
    case kCmdEn4B:
      addr4b_ = true;
      state_ = State::SINK;
      break;
    case kCmdEx4B:
      addr4b_ = false;
      state_ = State::SINK;
      break;
    case kCmdChipErase:
    case kCmdChipEraseAlt:
      if ((status_reg_ & kSrWel) != 0U) {
        pages_.clear();
        status_reg_ &= static_cast<uint8_t>(~kSrWel);
      }
      state_ = State::SINK;
      break;
    case kCmdRead:
    case kCmdPageProg:
    case kCmdSectorErase4K:
    case kCmdSectorErase64K:
      addr_bytes_left_ = addr4b_ ? 4U : 3U;
      state_ = State::COLLECT_ADDR;
      break;
    case kCmdFastRead:
      addr_bytes_left_ = addr4b_ ? 4U : 3U;
      dummy_bytes_left_ = 1U;
      state_ = State::COLLECT_ADDR;
      break;
    case kCmdRead4B:
    case kCmdPageProg4B:
    case kCmdSectorErase4K4B:
    case kCmdSectorErase64K4B:
      addr_bytes_left_ = 4U;
      state_ = State::COLLECT_ADDR;
      break;
    case kCmdFastRead4B:
      addr_bytes_left_ = 4U;
      dummy_bytes_left_ = 1U;
      state_ = State::COLLECT_ADDR;
      break;
    case kCmdRdSfdp:
    default:
      // Return `0xFF` for unsupported commands and RDSFDP so Linux `spi-nor`
      // skips SFDP and uses its built-in `is25wp256` table.
      state_ = State::SINK;
      break;
  }
}

void SpiNorFlash::OnAddressComplete() {
  switch (cur_cmd_) {
    case kCmdRead:
    case kCmdRead4B:
      state_ = State::DATA_READ;
      break;
    case kCmdFastRead:
    case kCmdFastRead4B:
      state_ = (dummy_bytes_left_ > 0U) ? State::DUMMY_BYTES : State::DATA_READ;
      break;
    case kCmdPageProg:
    case kCmdPageProg4B:
      state_ = State::DATA_PROGRAM;
      break;
    case kCmdSectorErase4K:
    case kCmdSectorErase4K4B:
      EraseRange(addr_, kSector4kSize);
      state_ = State::SINK;
      break;
    case kCmdSectorErase64K:
    case kCmdSectorErase64K4B:
      EraseRange(addr_, kSector64kSize);
      state_ = State::SINK;
      break;
    default:
      state_ = State::SINK;
      break;
  }
}

uint8_t SpiNorFlash::TransferByte(uint8_t tx_byte) {
  if (!selected_) {
    return 0xFFU;
  }

  switch (state_) {
    case State::IDLE:
      BeginCommand(tx_byte);
      return 0xFFU;

    case State::READ_ID: {
      const uint8_t out = (id_index_ < kJedecId.size()) ? kJedecId[id_index_] : 0x00U;
      if (id_index_ < kJedecId.size()) {
        ++id_index_;
      }
      return out;
    }

    case State::READ_SR:
      return static_cast<uint8_t>(status_reg_ & ~kSrWip);

    case State::WRITE_SR:
      if ((status_reg_ & kSrWel) != 0U) {
        status_reg_ = static_cast<uint8_t>((tx_byte & 0xFCU) | (status_reg_ & kSrWel));
      }
      return 0xFFU;

    case State::READ_CR:
      return config_reg_;

    case State::COLLECT_ADDR:
      addr_ = (addr_ << 8U) | static_cast<uint32_t>(tx_byte);
      --addr_bytes_left_;
      if (addr_bytes_left_ == 0U) {
        OnAddressComplete();
      }
      return 0xFFU;

    case State::DUMMY_BYTES:
      --dummy_bytes_left_;
      if (dummy_bytes_left_ == 0U) {
        state_ = State::DATA_READ;
      }
      return 0xFFU;

    case State::DATA_READ: {
      const uint8_t out = ReadFlashByte(addr_);
      addr_ = (addr_ + 1U) % kTotalSize;
      return out;
    }

    case State::DATA_PROGRAM: {
      ProgramFlashByte(addr_, tx_byte);
      // Page Program wraps strictly within the 256-byte page boundary.
      const uint32_t page_base = addr_ & ~(kPageSize - 1U);
      addr_ = page_base | ((addr_ + 1U) & (kPageSize - 1U));
      return 0xFFU;
    }

    case State::SINK:
      return 0xFFU;
  }

  return 0xFFU;
}

void SpiNorFlash::Reset() {
  selected_ = false;
  addr4b_ = false;
  status_reg_ = 0U;
  config_reg_ = 0U;
  state_ = State::IDLE;
  cur_cmd_ = 0U;
  addr_ = 0U;
  addr_bytes_left_ = 0U;
  dummy_bytes_left_ = 0U;
  id_index_ = 0U;
}

}  // namespace prism
