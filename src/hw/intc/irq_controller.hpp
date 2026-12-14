#pragma once

// =============================================================================
// hw/intc/irq_controller.hpp — Abstract Platform Interrupt Controller Contract
// =============================================================================
//
// Decouples `VirtBoard`, `SmpCoordinator`, and platform peripherals (`Uart16550`,
// `GoldfishRtc`, `VirtioMmioDevice`, `PciHostBridge`) from the concrete
// interrupt controller implementation:
//   - `Plic` (`--aia none`): Traditional SiFive PLIC at `0x0C00_0000`.
//   - `AiaController` (`--aia aplic` / `--aia aplic-imsic`): Dual-domain M/S
//     APLIC (Direct Delivery or MSI mode) with optional per-hart M/S IMSIC.
// =============================================================================

#include <cstdint>
#include <functional>

#include "core/status.hpp"

namespace prism {

class AddressSpace;
class ImsicCsrTarget;
class Plic;

// Abstract board-level platform interrupt controller hosted by `VirtBoard`.
class PlatformIrqController {
 public:
  virtual ~PlatformIrqController() = default;

  // Registers all controller MMIO windows (PLIC, or M/S APLIC + optional
  // M/S IMSIC) into `bus`. Called once during `VirtBoard::Create()`.
  virtual Status RegisterMmio(AddressSpace& bus) = 0;

  // Asserts or deasserts wired external interrupt source `irq` (`1..N`).
  virtual void SetIrq(uint32_t irq, bool level) = 0;

  // Lock-free per-hart M-mode (`MEIP`) and S-mode (`SEIP`) external IRQ lines
  // (RISC-V PLIC/AIA; default `false` on non-RISC-V controllers such as GICv3).
  virtual bool MeipPending(uint32_t /*hart_id*/) const noexcept { return false; }
  virtual bool SeipPending(uint32_t /*hart_id*/) const noexcept { return false; }

  // Installs or replaces the callback invoked outside internal locks when any
  // hart transitions from idle to pending external interrupt (WFI wakeup).
  virtual void SetIrqWakeCallback(std::function<void()> cb) = 0;

  // Dedicated posted-MSI write sink for PCIe MSI-X (`PciHostBridge`): accepts
  // only writes targeting valid IMSIC interrupt-file or GICv3 ITS `GITS_TRANSLATER`
  // apertures and silently drops all other addresses (preventing guest-controlled
  // lock re-entrancy). `requester_id` carries the 16-bit PCI BDF (`slot << 3`)
  // used as the GICv3 ITS DeviceID (ignored by RISC-V IMSIC).
  virtual void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) {
    (void)addr;
    (void)data;
    (void)requester_id;
  }

  // Returns the per-hart IMSIC CSR bridge (`ImsicCsrTarget*`) when IMSIC is
  // active (`--aia aplic-imsic`), or `nullptr` otherwise.
  virtual ImsicCsrTarget* HartImsicTarget(uint32_t hart_id) noexcept {
    (void)hart_id;
    return nullptr;
  }

  // Returns `this` iff the active controller is a legacy `Plic`, else `nullptr`.
  virtual Plic* AsPlic() noexcept { return nullptr; }
  virtual const Plic* AsPlic() const noexcept { return nullptr; }

  // Resets all domains, interrupt files, and pending/enable state for warm reboot.
  virtual void Reset() = 0;
};

}  // namespace prism
