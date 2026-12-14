#pragma once

// =============================================================================
// host/virt/kvm/kvm_vm.hpp — Internal Linux ARM64 KVM Backend Declarations
// =============================================================================
//
// Internal Layer-1 bridge between `src/host/virt/hypervisor.cpp`,
// `src/host/virt/kvm/kvm_vm.cpp`, and `src/host/virt/kvm/kvm_vcpu.cpp`.
//
// HEADER HYGIENE: strictly free of `<linux/kvm.h>`, `<asm/kvm.h>`, and OS
// signal headers — uses opaque `int` file descriptors and `void*` mmap pointers
// so no Linux kernel UAPI header ever enters any `.hpp` file.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "host/virt/hypervisor.hpp"

namespace prism {

// Per-vCPU kick & mmap state shared between `KvmVm` (async kicks) and
// `KvmVcpu` (owning-thread `KVM_RUN` loop).
struct KvmVcpuSlot {
  std::atomic<bool> kick_pending{false};
  void* kvm_run_ptr = nullptr;
  int vcpu_fd = -1;
};

// Internal registry contract implemented by `KvmVm` and consumed by `KvmVcpu`
// so `munmap` / `close` always serialize cleanly against `KickVcpu` /
// `KickAllVcpus` (`immediate_exit` + `pthread_kill(..., SIGUSR1)`).
class KvmVcpuRegistry {
 public:
  virtual ~KvmVcpuRegistry() = default;

  virtual KvmVcpuSlot* RegisterVcpuSlot(uint32_t cpu_id, int vcpu_fd, void* kvm_run_ptr) = 0;
  virtual void DeregisterVcpuSlot(uint32_t cpu_id, int vcpu_fd) noexcept = 0;
};

// Probes Linux ARM64 `/dev/kvm` capabilities without mutating global state.
HypervisorCapabilities QueryKvmCapabilities();

// Creates a new Linux ARM64 KVM virtual machine backed by `/dev/kvm`.
Result<std::unique_ptr<HypervisorVm>> CreateKvmVm(const HypervisorVmConfig& cfg);

// Internal helper creating a thread-affine `KvmVcpu` on the calling OS thread.
Result<std::unique_ptr<HypervisorVcpu>> CreateKvmVcpu(KvmVcpuRegistry& registry, int vm_fd,
                                                      size_t vcpu_mmap_size, uint32_t cpu_id,
                                                      const HypervisorCapabilities& caps);

}  // namespace prism
