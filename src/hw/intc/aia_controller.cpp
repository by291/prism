// =============================================================================
// hw/intc/aia_controller.cpp — Composite RISC-V AIA Platform Controller
// =============================================================================

#include "hw/intc/aia_controller.hpp"

#include <utility>

#include "core/mmu/address_space.hpp"

namespace prism {

AiaController::AiaController(AiaMode mode, uint32_t num_harts, std::function<void()> on_irq_wake,
                             AiaControllerConfig cfg)
    : mode_(mode),
      cfg_(cfg),
      imsic_(
          (mode == AiaMode::APLIC_IMSIC)
              ? std::make_unique<Imsic>(num_harts, on_irq_wake, cfg.imsic_m_base, cfg.imsic_s_base)
              : nullptr),
      s_aplic_(/*is_root=*/false, /*msi_supported=*/mode == AiaMode::APLIC_IMSIC, num_harts,
               cfg.num_sources, cfg.imsic_m_base, cfg.imsic_s_base),
      m_aplic_(/*is_root=*/true, /*msi_supported=*/mode == AiaMode::APLIC_IMSIC, num_harts,
               cfg.num_sources, cfg.imsic_m_base, cfg.imsic_s_base) {
  m_aplic_.SetChildDomain(&s_aplic_);
  s_aplic_.SetParentDomain(&m_aplic_);

  if (imsic_ != nullptr) {
    auto msi_sink = [imsic = imsic_.get()](uint64_t addr, uint32_t data) {
      imsic->WriteMsi(addr, data);
    };
    m_aplic_.SetMsiWriteSink(msi_sink);
    s_aplic_.SetMsiWriteSink(std::move(msi_sink));
  }

  if (on_irq_wake) {
    m_aplic_.SetIrqWakeCallback(on_irq_wake);
    s_aplic_.SetIrqWakeCallback(std::move(on_irq_wake));
  }
}

Status AiaController::RegisterMmio(AddressSpace& bus) {
  if (const Status st = bus.RegisterMmio(cfg_.aplic_m_base, cfg_.aplic_size, &m_aplic_);
      !st.IsOk()) {
    return st;
  }

  if (const Status st = bus.RegisterMmio(cfg_.aplic_s_base, cfg_.aplic_size, &s_aplic_);
      !st.IsOk()) {
    return st;
  }

  if (imsic_ != nullptr) {
    const uint64_t imsic_size = imsic_->ApertureSize();
    if (const Status st = bus.RegisterMmio(cfg_.imsic_m_base, imsic_size, imsic_->MFileDevice());
        !st.IsOk()) {
      return st;
    }
    if (const Status st = bus.RegisterMmio(cfg_.imsic_s_base, imsic_size, imsic_->SFileDevice());
        !st.IsOk()) {
      return st;
    }
  }

  return Status::Ok();
}

void AiaController::SetIrq(uint32_t irq, bool level) {
  m_aplic_.SetIrq(irq, level);
}

bool AiaController::MeipPending(uint32_t hart_id) const noexcept {
  if (imsic_ != nullptr) {
    return imsic_->MeipPending(hart_id);
  }
  return m_aplic_.HartPending(hart_id);
}

bool AiaController::SeipPending(uint32_t hart_id) const noexcept {
  if (imsic_ != nullptr) {
    return imsic_->SeipPending(hart_id);
  }
  return s_aplic_.HartPending(hart_id);
}

void AiaController::SetIrqWakeCallback(std::function<void()> cb) {
  m_aplic_.SetIrqWakeCallback(cb);
  s_aplic_.SetIrqWakeCallback(cb);
  if (imsic_ != nullptr) {
    imsic_->SetIrqWakeCallback(std::move(cb));
  }
}

void AiaController::WriteMsi(uint64_t addr, uint32_t data, uint32_t /*requester_id*/) {
  if (imsic_ != nullptr) {
    imsic_->WriteMsi(addr, data);
  }
}

ImsicCsrTarget* AiaController::HartImsicTarget(uint32_t hart_id) noexcept {
  return (imsic_ != nullptr) ? imsic_->HartCsrTarget(hart_id) : nullptr;
}

void AiaController::Reset() {
  m_aplic_.Reset();
  s_aplic_.Reset();
  if (imsic_ != nullptr) {
    imsic_->Reset();
  }
}

}  // namespace prism
