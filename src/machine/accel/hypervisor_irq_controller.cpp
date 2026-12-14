// =============================================================================
// machine/accel/hypervisor_irq_controller.cpp — In-Kernel GIC `PlatformIrqController`
// =============================================================================

#include "machine/accel/hypervisor_irq_controller.hpp"

#include <cstdint>

namespace prism {

HypervisorIrqController::HypervisorIrqController(HypervisorVm& vm,
                                                 const HypervisorIrqChipConfig& cfg) noexcept
    : vm_(vm), cfg_(cfg) {}

Status HypervisorIrqController::RegisterMmio(AddressSpace& /*bus*/) {
  return Status::Ok();
}

void HypervisorIrqController::SetIrq(uint32_t spi_intid, bool level) {
  if (spi_intid < 32U) {
    return;
  }
  (void)vm_.SetSpi(spi_intid, level);
}

void HypervisorIrqController::WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id) {
  if (cfg_.msi_base == 0ULL) {
    return;
  }

  // Per `PlatformIrqController::WriteMsi`, unprogrammed or out-of-range PCIe
  // MSI-X table writes are silently ignored rather than faulting the hypervisor.
  if (cfg_.msi_kind == HypervisorMsiKind::ITS) {
    const uint64_t expected_addr = cfg_.msi_base + kGitsTranslaterOffset;
    if (addr != expected_addr) {
      return;
    }
    (void)vm_.SendMsi(addr, data, requester_id);
    return;
  }

  if (cfg_.msi_kind != HypervisorMsiKind::GICV2M || cfg_.msi_spi_count == 0U) {
    return;
  }

  const uint64_t expected_addr = cfg_.msi_base + kGicmSetSpiNsrOffset;
  if (addr != expected_addr) {
    return;
  }
  if (data < cfg_.msi_spi_base || data >= cfg_.msi_spi_base + cfg_.msi_spi_count) {
    return;
  }

  (void)vm_.SendMsi(addr, data, 0U);
}

void HypervisorIrqController::Reset() {
  (void)vm_.ResetIrqChip();
}

}  // namespace prism
