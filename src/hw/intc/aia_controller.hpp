#pragma once

// =============================================================================
// hw/intc/aia_controller.hpp — Composite RISC-V AIA Platform Controller
// =============================================================================
//
// Implements `PlatformIrqController` for QEMU `virt` RISC-V AIA configurations:
//   - `enable_imsic == false`: `M-APLIC` (`0x0C00_0000`) + `S-APLIC`
//                              (`0x0D00_0000`) in Direct Delivery mode.
//   - `enable_imsic == true`:  `M-APLIC` + `S-APLIC` (MSI mode) + per-hart
//                              `M-IMSIC` (`0x2400_0000`) & `S-IMSIC`
//                              (`0x2800_0000`) with dedicated `WriteMsi()`
//                              routing for PCIe/VirtIO-PCI MSI-X.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>

#include "core/arch/riscv/aia_interface.hpp"
#include "core/status.hpp"
#include "hw/intc/aplic.hpp"
#include "hw/intc/imsic.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// Memory-map parameters for `AiaController` (defaults match QEMU `virt`).
struct AiaControllerConfig {
  uint64_t aplic_m_base = 0x0C00'0000ULL;
  uint64_t aplic_s_base = 0x0D00'0000ULL;
  uint64_t aplic_size = Aplic::kSize;
  uint32_t num_sources = Aplic::kDefaultNumSources;
  uint64_t imsic_m_base = Imsic::kMBaseAddr;
  uint64_t imsic_s_base = Imsic::kSBaseAddr;
};

// Composite dual-domain APLIC + optional IMSIC controller implementing `PlatformIrqController`.
class AiaController final : public PlatformIrqController {
 public:
  AiaController(bool enable_imsic, uint32_t num_harts, std::function<void()> on_irq_wake = {},
                AiaControllerConfig cfg = {});
  ~AiaController() override = default;

  AiaController(const AiaController&) = delete;
  AiaController& operator=(const AiaController&) = delete;

  bool ImsicEnabled() const noexcept { return imsic_ != nullptr; }
  Aplic& MAplic() noexcept { return m_aplic_; }
  Aplic& SAplic() noexcept { return s_aplic_; }
  Imsic* ImsicDev() noexcept { return imsic_.get(); }

  Status RegisterMmio(AddressSpace& bus) override;
  void SetIrq(uint32_t irq, bool level) override;
  bool MeipPending(uint32_t hart_id) const noexcept override;
  bool SeipPending(uint32_t hart_id) const noexcept override;
  void SetIrqWakeCallback(std::function<void()> cb) override;
  void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) override;
  ImsicCsrTarget* HartImsicTarget(uint32_t hart_id) noexcept override;
  void Reset() override;

 private:
  AiaControllerConfig cfg_{};
  std::unique_ptr<Imsic> imsic_;
  Aplic s_aplic_;
  Aplic m_aplic_;
};

}  // namespace prism
