// =============================================================================
// hw/x86/x86_uart_port.cpp — x86_64 COM1 I/O Port Adapter Implementation
// =============================================================================

#include "hw/x86/x86_uart_port.hpp"

#include <cstdint>

namespace prism {
namespace {

constexpr bool IsValidPortSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U;
}

}  // namespace

X86UartPort::X86UartPort(PlatformIrqController& irq_ctrl, uint32_t irq) : uart_(irq_ctrl, irq) {}

uint32_t X86UartPort::ReadImpl(uint16_t offset, uint8_t size, bool peek) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  // Forward each byte lane individually in little-endian order; out-of-range
  // lanes float high (`0xFF`) matching x86 I/O bus behavior.
  uint32_t result = 0U;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    uint32_t byte = 0xFFU;
    if (lane < kCom1Size) {
      const uint64_t raw = peek ? uart_.Peek(lane, 1U) : uart_.Read(lane, 1U);
      byte = static_cast<uint32_t>(raw & 0xFFULL);
    }
    result |= byte << (i * 8U);
  }
  return result;
}

uint32_t X86UartPort::ReadPort(uint16_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*peek=*/false);
}

uint32_t X86UartPort::PeekPort(uint16_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*peek=*/true);
}

void X86UartPort::WritePort(uint16_t offset, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size)) {
    return;
  }

  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    if (lane < kCom1Size) {
      uart_.Write(lane, 1U, (value >> (i * 8U)) & 0xFFU);
    }
  }
}

void X86UartPort::Reset() {
  uart_.Reset();
}

}  // namespace prism
