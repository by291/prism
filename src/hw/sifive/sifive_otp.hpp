#pragma once

// =============================================================================
// hw/sifive/sifive_otp.hpp — SiFive FU540-C000 One-Time Programmable (OTP) Memory
// =============================================================================
//
// Models the SiFive FU540-C000 eFuse / OTP peripheral (`0x1007_0000`, 4 KiB),
// matching QEMU `hw/misc/sifive_u_otp.c` so OpenSBI and Linux OTP reads return
// deterministic board serial metadata without bus faults:
//   - `0x00` `pa`     (10-bit fuse word address, `0..1023`)
//   - `0x04` `paio`, `0x08` `pas`, `0x0C` `pce` (chip enable), `0x10` `pprog`,
//     `0x14` `ptrim`, `0x18` `pwe` (write enable), `0x1C` `pdin`
//   - `0x20` `pdout`  (RO fuse data when `pce != 0 && pwe == 0`, else `0xFF`)
//   - `0x24` `rsctrl` (read sequencer control)
// =============================================================================

#include <array>
#include <cstdint>
#include <mutex>

#include "core/mmio_device.hpp"

namespace prism {

// SiFive FU540-C000 4 KiB (1024-word) OTP fuse memory (`0x1007_0000`).
class SifiveOtp final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr uint32_t kNumFuses = 1024U;

  // FU540 OTP 32-bit register offsets (FU540-C000 Manual §20).
  static constexpr uint64_t kRegPa = 0x00ULL;
  static constexpr uint64_t kRegPaio = 0x04ULL;
  static constexpr uint64_t kRegPas = 0x08ULL;
  static constexpr uint64_t kRegPce = 0x0CULL;
  static constexpr uint64_t kRegPprog = 0x10ULL;
  static constexpr uint64_t kRegPtrim = 0x14ULL;
  static constexpr uint64_t kRegPwe = 0x18ULL;
  static constexpr uint64_t kRegPdin = 0x1CULL;
  static constexpr uint64_t kRegPdout = 0x20ULL;
  static constexpr uint64_t kRegRsctrl = 0x24ULL;

  // Board serial fuse word indices (matching QEMU `hw/misc/sifive_u_otp.c`).
  static constexpr uint32_t kSerialWordIdx = 0xFCU;
  static constexpr uint32_t kSerialInvWordIdx = 0xFDU;
  static constexpr uint32_t kDefaultSerial = 1U;

  explicit SifiveOtp(uint32_t serial = kDefaultSerial);

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint32_t serial_ = kDefaultSerial;
  mutable std::mutex mu_;

  uint32_t pa_ = 0U;
  uint32_t paio_ = 0U;
  uint32_t pas_ = 0U;
  uint32_t pce_ = 0U;
  uint32_t pprog_ = 0U;
  uint32_t ptrim_ = 0U;
  uint32_t pwe_ = 0U;
  uint32_t pdin_ = 0U;
  uint32_t rsctrl_ = 0U;
  std::array<uint32_t, kNumFuses> fuse_{};
};

}  // namespace prism
