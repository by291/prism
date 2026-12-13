#pragma once

// =============================================================================
// devices/aia_controller.hpp — Composite RISC-V AIA Platform Controller
// =============================================================================
//
// Implements `PlatformIrqController` for QEMU `virt` RISC-V AIA modes:
//   - `AiaMode::APLIC`:       `M-APLIC` (`0x0C00_0000`) + `S-APLIC`
//                             (`0x0D00_0000`) in Direct Delivery mode.
//   - `AiaMode::APLIC_IMSIC`: `M-APLIC` + `S-APLIC` (MSI mode) + per-hart
//                             `M-IMSIC` (`0x2400_0000`) & `S-IMSIC`
//                             (`0x2800_0000`) with dedicated `WriteMsi()`
//                             routing for PCIe/VirtIO-PCI MSI-X.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>

#include "core/status.hpp"
#include "core/virt_map.hpp"
#include "devices/aplic.hpp"
#include "devices/imsic.hpp"
#include "devices/irq_controller.hpp"

namespace prism {

// Composite dual-domain APLIC + optional IMSIC controller implementing `PlatformIrqController`.
class AiaController final : public PlatformIrqController {
 public:
  AiaController(virt_map::AiaMode mode, uint32_t num_harts, std::function<void()> on_irq_wake = {});
  ~AiaController() override = default;

  AiaController(const AiaController&) = delete;
  AiaController& operator=(const AiaController&) = delete;

  virt_map::AiaMode Mode() const noexcept { return mode_; }
  Aplic& MAplic() noexcept { return m_aplic_; }
  Aplic& SAplic() noexcept { return s_aplic_; }
  Imsic* ImsicDev() noexcept { return imsic_.get(); }

  Status RegisterMmio(AddressSpace& bus) override;
  void SetIrq(uint32_t irq, bool level) override;
  bool MeipPending(uint32_t hart_id) const noexcept override;
  bool SeipPending(uint32_t hart_id) const noexcept override;
  void SetIrqWakeCallback(std::function<void()> cb) override;
  void WriteMsi(uint64_t addr, uint32_t data) override;
  ImsicCsrTarget* HartImsicTarget(uint32_t hart_id) noexcept override;
  void Reset() override;

 private:
  virt_map::AiaMode mode_ = virt_map::AiaMode::APLIC;
  std::unique_ptr<Imsic> imsic_;
  Aplic s_aplic_;
  Aplic m_aplic_;
};

}  // namespace prism
