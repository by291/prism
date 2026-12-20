#pragma once

// =============================================================================
// hw/x86/x86_pci_io.hpp — PCI Type 1 Config I/O (`0xCF8`/`0xCFC`) & `0x0CF9` Reset
// =============================================================================
//
// Models the single disjoint 8-byte PCI I/O port window `0x0CF8..0x0CFF`:
//   - `0x0CF8` (`offset == 0, size == 4`): PCI Type 1 `CONFIG_ADDRESS`
//     (masked to `0x80FF'FFFC`: bit 31 enable, Bus `[23:16]`, Dev `[15:11]`,
//     Func `[10:8]`, Dword Reg `[7:2]`).
//   - `0x0CF9` (`offset == 1, size == 1`): ICH9 Reset Control register; writes
//     update bits `[3:1]` and invoke `on_reset_()` strictly outside `mu_` when
//     `RST_CPU` (bit 2) is written as `1`.
//   - `0x0CFC..0x0CFF` (`offset >= 4 && offset + size <= 8`): forwards 1/2/4-byte
//     reads/peeks/writes to `pci_host_.EcamDevice()` when `CONFIG_ADDRESS[31]`
//     is set using the exact Type-1-to-ECAM translation:
//       `((addr & 0x00FF'FF00) << 4) | (addr & 0xFC) | (offset - 4)`.
//     When bit 31 is clear (or out of ECAM bounds), reads return floating-bus
//     all-1s and writes are dropped.
//
// CONCURRENCY & LOCK HIERARCHY:
// - `X86PciIo::mu_` is ALWAYS released before forwarding to
//   `pci_host_.EcamDevice()` or invoking `on_reset_()`, so `mu_` never nests
//   with `PciHostBridge::config_mu_` or board reset logic.
// =============================================================================

#include <cstdint>
#include <functional>
#include <mutex>

#include "core/io_port_device.hpp"
#include "hw/pci/pci_host.hpp"

namespace prism {

// Disjoint `0x0CF8..0x0CFF` PCI Type 1 config & ICH9 `0x0CF9` reset port device.
class X86PciIo final : public IoPortDevice {
 public:
  static constexpr uint16_t kBasePort = 0x0CF8U;
  static constexpr uint32_t kPortCount = 8U;

  static constexpr uint32_t kConfigAddrEnable = 0x8000'0000U;
  static constexpr uint32_t kConfigAddrMask = 0x80FF'FFFCU;
  static constexpr uint8_t kResetCtrlRstCpu = 1U << 2;
  static constexpr uint8_t kResetCtrlMask = 0x0EU;

  using ResetCallback = std::function<void()>;

  explicit X86PciIo(PciHostBridge& pci_host, ResetCallback on_reset = {});
  ~X86PciIo() override = default;

  X86PciIo(const X86PciIo&) = delete;
  X86PciIo& operator=(const X86PciIo&) = delete;

  uint32_t ReadPort(uint16_t offset, uint8_t size) override;
  uint32_t PeekPort(uint16_t offset, uint8_t size) override;
  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override;
  void Reset() override;

 private:
  uint32_t ReadImpl(uint16_t offset, uint8_t size, bool peek);

  PciHostBridge& pci_host_;
  ResetCallback on_reset_;

  mutable std::mutex mu_;
  uint32_t config_addr_ = 0U;
  uint8_t reset_ctrl_ = 0U;
};

}  // namespace prism
