#pragma once

// =============================================================================
// host/virt/hvf/hvf_vm.hpp — Internal Apple Silicon HVF Backend Declarations
// =============================================================================
//
// Internal Layer-1 bridge between `src/host/virt/hypervisor.cpp`,
// `src/host/virt/hvf/hvf_vm.cpp`, and `src/host/virt/hvf/hvf_vcpu.cpp`.
//
// HEADER HYGIENE: strictly free of `<Hypervisor/...>` — uses opaque `uint64_t`
// handles matching `hv_vcpu_t` so no Apple framework header ever enters a `.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>

#include "host/virt/hypervisor.hpp"

namespace prism {

// Internal registry contract implemented by `HvfVm` and consumed by `HvfVcpu`
// so `hv_vcpu_destroy` always serializes cleanly against `hv_vcpus_exit`.
class HvfVcpuRegistry {
 public:
  virtual ~HvfVcpuRegistry() = default;

  virtual void RegisterVcpuHandle(uint32_t cpu_id, uint64_t handle) = 0;
  virtual void DestroyVcpuHandle(uint32_t cpu_id, uint64_t handle) noexcept = 0;
};

// Probes macOS Apple Silicon `Hypervisor.framework` capabilities.
HypervisorCapabilities QueryHvfCapabilities();

// Creates a new process-exclusive Apple Silicon HVF virtual machine.
Result<std::unique_ptr<HypervisorVm>> CreateHvfVm(const HypervisorVmConfig& cfg);

// Internal helper creating a thread-affine `HvfVcpu` on the calling OS thread.
Result<std::unique_ptr<HypervisorVcpu>> CreateHvfVcpu(HvfVcpuRegistry& registry, uint32_t cpu_id,
                                                      const HypervisorCapabilities& caps,
                                                      bool has_in_kernel_gic);

}  // namespace prism
