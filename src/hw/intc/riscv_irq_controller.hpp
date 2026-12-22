#pragma once

// =============================================================================
// hw/intc/riscv_irq_controller.hpp — RISC-V Platform Interrupt Controller Base
// =============================================================================
//
// Specializes the arch-neutral `PlatformIrqController` contract with RISC-V
// per-hart external interrupt lines (`MEIP` / `SEIP`), optional AIA IMSIC CSR
// bridge lookup (`HartImsicTarget`), and legacy `Plic` narrowing (`AsPlic`):
//   - `Plic` (`--aia none`): Traditional SiFive PLIC at `0x0C00_0000`.
//   - `AiaController` (`--aia aplic` / `--aia aplic-imsic`): Dual-domain M/S
//     APLIC (Direct Delivery or MSI mode) with optional per-hart M/S IMSIC.
//
// Keeping these RV64-only hooks off `PlatformIrqController` keeps non-RISC-V
// controllers (`Gicv3`, `X86ApicController`, `HypervisorIrqController`) free
// of unused RISC-V virtual slots.
// =============================================================================

#include <cstdint>

#include "hw/intc/irq_controller.hpp"

namespace prism {

class ImsicCsrTarget;
class Plic;

// Abstract RISC-V platform interrupt controller hosted by `VirtBoard`.
class RiscvIrqController : public PlatformIrqController {
 public:
  ~RiscvIrqController() override = default;

  // Lock-free per-hart M-mode (`MEIP`) and S-mode (`SEIP`) external IRQ lines.
  virtual bool MeipPending(uint32_t hart_id) const noexcept = 0;
  virtual bool SeipPending(uint32_t hart_id) const noexcept = 0;

  // Returns the per-hart IMSIC CSR bridge (`ImsicCsrTarget*`) when IMSIC is
  // active (`--aia aplic-imsic`), or `nullptr` otherwise.
  virtual ImsicCsrTarget* HartImsicTarget(uint32_t hart_id) noexcept {
    (void)hart_id;
    return nullptr;
  }

  // Returns `this` iff the active controller is a legacy `Plic`, else `nullptr`.
  virtual Plic* AsPlic() noexcept { return nullptr; }
  virtual const Plic* AsPlic() const noexcept { return nullptr; }
};

}  // namespace prism
