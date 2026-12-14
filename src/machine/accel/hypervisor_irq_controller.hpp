#pragma once

// =============================================================================
// machine/accel/hypervisor_irq_controller.hpp — In-Kernel GIC `PlatformIrqController`
// =============================================================================
//
// Thin `PlatformIrqController` adapter forwarding peripheral SPI transitions,
// PCIe GICv2m MSI-X writes, and warm-reboot resets straight into an in-kernel
// host hypervisor interrupt controller (Apple Silicon `hv_gic`, future KVM
// in-kernel GICv3). Keeps `src/hw/` completely free of `host/virt/` headers.
// =============================================================================

#include <cstdint>
#include <functional>

#include "core/status.hpp"
#include "host/virt/hypervisor.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// Bridges board peripherals (`Pl011`, `Pl031`, `VirtioBoardHost`) to a host
// hypervisor's in-kernel GICv3 + GICv2m MSI controller.
class HypervisorIrqController final : public PlatformIrqController {
 public:
  HypervisorIrqController(HypervisorVm& vm, const HypervisorIrqChipConfig& cfg) noexcept;
  ~HypervisorIrqController() override = default;

  HypervisorIrqController(const HypervisorIrqController&) = delete;
  HypervisorIrqController& operator=(const HypervisorIrqController&) = delete;

  // In-kernel GICv3 owns its Distributor, Redistributor, and GICv2m IPA windows
  // directly inside the hypervisor, so no userspace MMIO windows are registered.
  Status RegisterMmio(AddressSpace& bus) override;

  // Asserts or deasserts a GIC Shared Peripheral Interrupt (`spi_intid >= 32`).
  void SetIrq(uint32_t spi_intid, bool level) override;

  // RISC-V external interrupt queries are unused on AArch64 platforms.
  bool MeipPending(uint32_t /*hart_id*/) const noexcept override { return false; }
  bool SeipPending(uint32_t /*hart_id*/) const noexcept override { return false; }

  // In-kernel GIC wakes guest `WFI` directly in hardware without host condvars.
  void SetIrqWakeCallback(std::function<void()> /*cb*/) override {}

  // Injects a PCIe MSI-X interrupt via the configured in-kernel MSI controller:
  //   - `GICV2M` (HVF): `addr == msi_base + 0x0040` (`GICM_SET_SPI_NSR`) with
  //     `data` inside `[msi_spi_base, msi_spi_base + msi_spi_count)`.
  //   - `ITS` (KVM): `addr == msi_base + 0x10040` (`GITS_TRANSLATER`) with PCI
  //     `requester_id` forwarded as the ITS `DeviceID`.
  // Silently ignores unprogrammed or out-of-range PCIe MSI-X table entries.
  void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) override;

  // Resets the in-kernel GIC distributor and redistributor state.
  void Reset() override;

 private:
  static constexpr uint64_t kGicmSetSpiNsrOffset = 0x0040ULL;
  static constexpr uint64_t kGitsTranslaterOffset = 0x1'0040ULL;

  HypervisorVm& vm_;
  HypervisorIrqChipConfig cfg_{};
};

}  // namespace prism
