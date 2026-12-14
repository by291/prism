// =============================================================================
// host/virt/hypervisor.cpp — Host Hypervisor Capability Probe & Factory Dispatch
// =============================================================================

#include "host/virt/hypervisor.hpp"

#include <memory>

#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
#include "host/virt/hvf/hvf_vm.hpp"
#endif

namespace prism {

HypervisorCapabilities QueryHostHypervisorCapabilities() {
#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
  return QueryHvfCapabilities();
#else
  return HypervisorCapabilities{};
#endif
}

Result<std::unique_ptr<HypervisorVm>> CreateHostHypervisorVm(const HypervisorVmConfig& cfg) {
#if defined(PRISM_ENABLE_HVF) && PRISM_ENABLE_HVF
  return CreateHvfVm(cfg);
#else
  (void)cfg;
  return Status::Error(
      ErrorCode::UNIMPLEMENTED,
      "Host hardware virtualization (--exec hvf) is only supported on Apple Silicon macOS 15+");
#endif
}

}  // namespace prism
