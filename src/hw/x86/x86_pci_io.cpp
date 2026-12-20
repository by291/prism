// =============================================================================
// hw/x86/x86_pci_io.cpp — PCI Type 1 Config I/O & `0x0CF9` Reset Implementation
// =============================================================================

#include "hw/x86/x86_pci_io.hpp"

#include <cstdint>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr bool IsValidPortSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U;
}

uint32_t FloatingBusValue(uint8_t size) noexcept {
  return static_cast<uint32_t>(WidthMask(size));
}

uint64_t Type1ToEcamOffset(uint32_t config_addr, uint16_t data_lane) noexcept {
  // Type 1 bits `[23:16]` bus -> ECAM `[27:20]`, `[15:11]` dev -> `[19:15]`,
  // `[10:8]` func -> `[14:12]`, `[7:2]` dword reg -> `[7:2]`, `[1:0]` byte lane.
  return (static_cast<uint64_t>(config_addr & 0x00FF'FF00U) << 4) |
         static_cast<uint64_t>(config_addr & 0x0000'00FCU) | static_cast<uint64_t>(data_lane);
}

}  // namespace

X86PciIo::X86PciIo(PciHostBridge& pci_host, ResetCallback on_reset)
    : pci_host_(pci_host), on_reset_(std::move(on_reset)) {}

uint32_t X86PciIo::ReadImpl(uint16_t offset, uint8_t size, bool peek) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  uint32_t addr = 0U;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (offset == 0U && size == 4U) {
      return config_addr_;
    }
    if (offset == 1U && size == 1U) {
      return reset_ctrl_;
    }
    if (offset < 4U || static_cast<uint32_t>(offset) + size > kPortCount) {
      return FloatingBusValue(size);
    }
    addr = config_addr_;
  }

  // Forward strictly outside `mu_` so `X86PciIo::mu_` never nests with
  // `PciHostBridge::config_mu_`.
  if ((addr & kConfigAddrEnable) == 0U) {
    return FloatingBusValue(size);
  }
  Device* ecam = pci_host_.EcamDevice();
  if (ecam == nullptr) {
    return FloatingBusValue(size);
  }
  const uint64_t ecam_off = Type1ToEcamOffset(addr, static_cast<uint16_t>(offset - 4U));
  const uint64_t ecam_size = pci_host_.EcamSize();
  if (ecam_off >= ecam_size || size > ecam_size - ecam_off) {
    return FloatingBusValue(size);
  }
  const uint64_t raw = peek ? ecam->Peek(ecam_off, size) : ecam->Read(ecam_off, size);
  return static_cast<uint32_t>(raw & WidthMask(size));
}

uint32_t X86PciIo::ReadPort(uint16_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*peek=*/false);
}

uint32_t X86PciIo::PeekPort(uint16_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*peek=*/true);
}

void X86PciIo::WritePort(uint16_t offset, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size)) {
    return;
  }

  uint32_t addr = 0U;
  ResetCallback reset_cb;
  bool forward_ecam = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (offset == 0U && size == 4U) {
      config_addr_ = value & kConfigAddrMask;
      return;
    }
    if (offset == 1U && size == 1U) {
      reset_ctrl_ = static_cast<uint8_t>(value & kResetCtrlMask);
      if ((value & kResetCtrlRstCpu) != 0U) {
        reset_cb = on_reset_;
      }
    } else if (offset >= 4U && static_cast<uint32_t>(offset) + size <= kPortCount) {
      addr = config_addr_;
      forward_ecam = (addr & kConfigAddrEnable) != 0U;
    }
  }

  if (reset_cb) {
    reset_cb();
    return;
  }
  if (!forward_ecam) {
    return;
  }

  Device* ecam = pci_host_.EcamDevice();
  if (ecam == nullptr) {
    return;
  }
  const uint64_t ecam_off = Type1ToEcamOffset(addr, static_cast<uint16_t>(offset - 4U));
  const uint64_t ecam_size = pci_host_.EcamSize();
  if (ecam_off < ecam_size && size <= ecam_size - ecam_off) {
    ecam->Write(ecam_off, size, value & WidthMask(size));
  }
}

void X86PciIo::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  config_addr_ = 0U;
  reset_ctrl_ = 0U;
}

}  // namespace prism
