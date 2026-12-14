// =============================================================================
// host/virt/hypervisor.cpp — Host Hypervisor Capability Probe & Factory Dispatch
// =============================================================================

#include "host/virt/hypervisor.hpp"

#include <memory>

#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
#include "host/virt/hvf/hvf_vm.hpp"
#endif

#if defined(PRISM_ENABLE_KVM) && PRISM_ENABLE_KVM
#include "host/virt/kvm/kvm_vm.hpp"
#endif

namespace prism {
namespace {

// Resolves `HypervisorBackendKind::NONE` to the host platform's native backend.
HypervisorBackendKind ResolveRequestedBackend(HypervisorBackendKind requested) noexcept {
  if (requested != HypervisorBackendKind::NONE) {
    return requested;
  }

#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
  return HypervisorBackendKind::HVF;
#elif defined(PRISM_ENABLE_KVM) && PRISM_ENABLE_KVM
  return HypervisorBackendKind::KVM;
#else
  return HypervisorBackendKind::NONE;
#endif
}

}  // namespace

HypervisorCapabilities QueryHostHypervisorCapabilities() {
  return QueryHostHypervisorCapabilities(HypervisorBackendKind::NONE);
}

HypervisorCapabilities QueryHostHypervisorCapabilities(HypervisorBackendKind backend) {
  const HypervisorBackendKind resolved = ResolveRequestedBackend(backend);

  if (resolved == HypervisorBackendKind::HVF) {
#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
    return QueryHvfCapabilities();
#else
    HypervisorCapabilities caps{};
    caps.backend = HypervisorBackendKind::HVF;
    return caps;
#endif
  }

  if (resolved == HypervisorBackendKind::KVM) {
#if defined(PRISM_ENABLE_KVM) && PRISM_ENABLE_KVM
    return QueryKvmCapabilities();
#else
    HypervisorCapabilities caps{};
    caps.backend = HypervisorBackendKind::KVM;
    return caps;
#endif
  }

  return HypervisorCapabilities{};
}

Result<std::unique_ptr<HypervisorVm>> CreateHostHypervisorVm(const HypervisorVmConfig& cfg) {
  const HypervisorBackendKind resolved = ResolveRequestedBackend(cfg.backend);

  if (resolved == HypervisorBackendKind::HVF) {
#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
    return CreateHvfVm(cfg);
#else
    return Status::Error(
        ErrorCode::UNIMPLEMENTED,
        "Host hardware virtualization (--exec hvf) is only supported on Apple Silicon macOS 15+");
#endif
  }

  if (resolved == HypervisorBackendKind::KVM) {
#if defined(PRISM_ENABLE_KVM) && PRISM_ENABLE_KVM
    return CreateKvmVm(cfg);
#else
    return Status::Error(
        ErrorCode::UNIMPLEMENTED,
        "Host hardware virtualization (--exec kvm) is only supported on ARM64 Linux with /dev/kvm");
#endif
  }

  return Status::Error(ErrorCode::UNIMPLEMENTED,
                       "No hardware virtualization backend is available on this host platform");
}

}  // namespace prism
