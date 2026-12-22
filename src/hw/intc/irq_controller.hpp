#pragma once

// =============================================================================
// hw/intc/irq_controller.hpp — Abstract Platform Interrupt Controller Contract
// =============================================================================
//
// Arch-neutral interrupt controller interface decoupling boards, shared
// peripherals (`Uart16550`, `GoldfishRtc`, `Pl011`, `Pl031`, `VirtioMmioDevice`,
// `PciHostBridge`), and `VirtioBoardHost` from concrete interrupt controllers:
//   - RISC-V (`RiscvIrqController`): `Plic` and `AiaController` (APLIC + IMSIC)
//   - AArch64: `Gicv3` and `HypervisorIrqController` (HVF/KVM in-kernel GIC)
//   - x86_64: `X86ApicController` (IOAPIC + per-CPU LAPIC + Intel MSI)
// =============================================================================

#include <cstdint>
#include <functional>

#include "core/status.hpp"

namespace prism {

class AddressSpace;

// Arch-neutral board-level platform interrupt controller contract.
class PlatformIrqController {
 public:
  virtual ~PlatformIrqController() = default;

  // Registers all controller MMIO windows into `bus`. Called once during board
  // assembly.
  virtual Status RegisterMmio(AddressSpace& bus) = 0;

  // Asserts or deasserts wired external interrupt source `irq`.
  virtual void SetIrq(uint32_t irq, bool level) = 0;

  // Installs or replaces the callback invoked outside internal locks when any
  // CPU transitions from idle to pending external interrupt (WFI/HLT wakeup).
  virtual void SetIrqWakeCallback(std::function<void()> cb) = 0;

  // Dedicated posted-MSI write sink for PCIe MSI-X (`PciHostBridge`): accepts
  // only writes targeting valid MSI apertures (RISC-V IMSIC interrupt files,
  // GICv3 ITS `GITS_TRANSLATER`, GICv2m, or x86 APIC `0xFEE0_0000..0xFEEF_FFFF`)
  // and silently drops all other addresses (preventing guest-controlled lock
  // re-entrancy). `requester_id` carries the 16-bit PCI BDF (`slot << 3`) used
  // as the GICv3 ITS DeviceID (ignored by controllers that do not decode it).
  virtual void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) {
    (void)addr;
    (void)data;
    (void)requester_id;
  }

  // Resets all domains, interrupt files, and pending/enable state for warm reboot.
  virtual void Reset() = 0;
};

}  // namespace prism
