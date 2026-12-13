// =============================================================================
// machine/cpu_context.cpp — Per-CPU Lifecycle & Arch-Neutral Boot Reset
// =============================================================================

#include "machine/cpu_context.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>

#include "machine/arch_cpu.hpp"
#include "machine/execution_engine.hpp"

namespace prism {

CpuContext::CpuContext(uint32_t id) : cpu_id(id), tlb() {}

CpuContext::~CpuContext() = default;

void CpuContext::ResetToBoot(const CpuBootParams& boot, bool is_warm_reboot) {
  if (is_warm_reboot) {
    // Drain any queued cross-CPU SMC notifications left over from the prior
    // boot while worker threads are stopped.
    {
      std::lock_guard<std::mutex> lock(smc_mu);
      pending_smc_pages.clear();
      has_pending_smc.store(false, std::memory_order_release);
    }

    // Preserve accumulated inline JIT statistics (`tlb_hits`,
    // `indirect_cache_hits`) and the engine-owned `jump_cache_ptr` across warm
    // reboots while zeroing all architectural registers and exit flags.
    const uint64_t saved_tlb_hits = cpu.tlb_hits;
    const uint64_t saved_indirect_hits = cpu.indirect_cache_hits;
    void* const saved_jump_cache = cpu.jump_cache_ptr;

    cpu = CpuState{};
    cpu.tlb_hits = saved_tlb_hits;
    cpu.indirect_cache_hits = saved_indirect_hits;
    cpu.jump_cache_ptr = saved_jump_cache;

    last_instret = 0ULL;
    tick_remainder = 0ULL;
  }

  cpu.cpu_id = cpu_id;
  cpu.tlb_ptr = tlb.Data();

  if (arch != nullptr) {
    arch->ResetToBoot(*this, boot, is_warm_reboot);
  }
}

}  // namespace prism
