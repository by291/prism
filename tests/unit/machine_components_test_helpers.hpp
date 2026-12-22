#pragma once

// =============================================================================
// tests/unit/machine_components_test_helpers.hpp — Shared Machine Test Helpers
// =============================================================================

#include <cstdint>
#include <memory>

#include "machine/arch_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/platform_board.hpp"

namespace prism::test_machine_components {

// Helper that constructs a `CpuContext` backed by `board.CreateArchCpu(...)`
// and binds its runtime environment to `board.Bus()` for unit tests.
inline std::unique_ptr<prism::CpuContext> MakeTestCpuContext(prism::PlatformBoard& board,
                                                             uint32_t cpu_id, bool smp_mode) {
  auto ctx = std::make_unique<prism::CpuContext>(cpu_id);
  ctx->arch = board.CreateArchCpu(cpu_id, ctx->tlb, nullptr, smp_mode);
  prism::CpuRuntimeHooks hooks{};
  hooks.bus = &board.Bus();
  ctx->arch->BindRuntimeHooks(*ctx, hooks);
  ctx->cpu.tlb_ptr = ctx->tlb.Data();
  return ctx;
}

}  // namespace prism::test_machine_components
