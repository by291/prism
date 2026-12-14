// =============================================================================
// machine/gdb_adapter.cpp — Arch-Neutral Multi-CPU `GdbTarget` Implementation
// =============================================================================

#include "machine/gdb_adapter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <fmt/format.h>

#include "machine/arch_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism {

MachineGdbAdapter::MachineGdbAdapter(std::vector<std::unique_ptr<CpuContext>>& cpus,
                                     std::function<void()> on_flush_all_jit,
                                     std::function<void()> on_flush_all_tlb,
                                     uint32_t primary_app_cpu_id, uint32_t max_hw_breakpoints,
                                     uint32_t max_hw_watchpoints)
    : cpus_(cpus),
      on_flush_all_jit_(std::move(on_flush_all_jit)),
      on_flush_all_tlb_(std::move(on_flush_all_tlb)),
      primary_app_cpu_id_(primary_app_cpu_id),
      max_hw_breakpoints_(max_hw_breakpoints),
      max_hw_watchpoints_(max_hw_watchpoints) {
  // Align all CPUs with the primary application CPU's GDB Target XML schema
  // so heterogeneous boards (e.g., FU540 E51 + U54) return zero for unavailable
  // registers advertised in the shared XML description.
  const CpuContext* const primary = PrimaryCpu();
  if (primary != nullptr && primary->arch != nullptr) {
    for (auto& ctx : cpus_) {
      if (ctx != nullptr && ctx->arch != nullptr) {
        ctx->arch->ConfigureGdbSchema(*primary->arch);
      }
    }
  }
}

CpuContext* MachineGdbAdapter::CpuAt(uint32_t cpu_id) noexcept {
  return (cpu_id < cpus_.size()) ? cpus_[cpu_id].get() : nullptr;
}

const CpuContext* MachineGdbAdapter::CpuAt(uint32_t cpu_id) const noexcept {
  return (cpu_id < cpus_.size()) ? cpus_[cpu_id].get() : nullptr;
}

const CpuContext* MachineGdbAdapter::PrimaryCpu() const noexcept {
  const CpuContext* primary = CpuAt(primary_app_cpu_id_);
  if (primary == nullptr) {
    primary = CpuAt(0U);
  }
  return primary;
}

std::unordered_map<std::string, std::string> MachineGdbAdapter::BuildTargetXmlMap() const {
  const CpuContext* const primary = PrimaryCpu();
  if (primary == nullptr || primary->arch == nullptr) {
    return {};
  }
  return primary->arch->BuildGdbTargetXmlMap();
}

uint32_t MachineGdbAdapter::CoreRegCount() const noexcept {
  const CpuContext* const primary = PrimaryCpu();
  return (primary != nullptr && primary->arch != nullptr) ? primary->arch->GdbCoreRegCount() : 0U;
}

size_t MachineGdbAdapter::CoreRegByteSize(uint32_t regnum) const noexcept {
  const CpuContext* const primary = PrimaryCpu();
  return (primary != nullptr && primary->arch != nullptr)
             ? primary->arch->GdbCoreRegByteSize(regnum)
             : 0U;
}

uint32_t MachineGdbAdapter::PcRegNum() const noexcept {
  const CpuContext* const primary = PrimaryCpu();
  return (primary != nullptr && primary->arch != nullptr) ? primary->arch->GdbPcRegNum() : 32U;
}

std::string MachineGdbAdapter::ThreadExtraInfo(uint32_t cpu_id) const {
  const CpuContext* const ctx = CpuAt(cpu_id);
  if (ctx == nullptr || ctx->arch == nullptr) {
    return fmt::format("CPU {}", cpu_id);
  }
  return ctx->arch->FormatThreadExtraInfo(*ctx);
}

bool MachineGdbAdapter::ReadReg(uint32_t cpu_id, uint32_t regnum, std::vector<uint8_t>& out) const {
  const CpuContext* const ctx = CpuAt(cpu_id);
  if (ctx == nullptr || ctx->arch == nullptr) {
    return false;
  }
  return ctx->arch->ReadGdbReg(*ctx, regnum, out);
}

bool MachineGdbAdapter::WriteReg(uint32_t cpu_id, uint32_t regnum, std::span<const uint8_t> data) {
  CpuContext* const ctx = CpuAt(cpu_id);
  if (ctx == nullptr || ctx->arch == nullptr) {
    return false;
  }
  const bool ok = ctx->arch->WriteGdbReg(*ctx, regnum, data);
  if (ok && ctx->engine != nullptr) {
    ctx->engine->MarkContextDirty();
  }
  return ok;
}

bool MachineGdbAdapter::ReadMemory(uint32_t cpu_id, Addr vaddr, size_t len,
                                   std::vector<uint8_t>& out) const {
  const CpuContext* const ctx = CpuAt(cpu_id);
  if (ctx == nullptr || ctx->arch == nullptr) {
    return false;
  }
  return ctx->arch->DebugReadMemory(*ctx, vaddr, len, out);
}

bool MachineGdbAdapter::WriteMemory(uint32_t cpu_id, Addr vaddr, std::span<const uint8_t> data) {
  CpuContext* const ctx = CpuAt(cpu_id);
  if (ctx == nullptr || ctx->arch == nullptr) {
    return false;
  }
  return ctx->arch->DebugWriteMemory(*ctx, vaddr, data);
}

bool MachineGdbAdapter::AddBreakpoint(Addr vaddr, bool is_hw) {
  if (max_hw_breakpoints_ > 0U && !all_breakpoints_.contains(vaddr) &&
      all_breakpoints_.size() >= max_hw_breakpoints_) {
    return false;
  }

  auto& specific = is_hw ? hw_breakpoints_ : sw_breakpoints_;
  specific.insert(vaddr);
  const bool newly_added = all_breakpoints_.insert(vaddr).second;
  if (newly_added && on_flush_all_jit_) {
    // Flush cached multi-instruction TBs across `SharedTbStore` and all CPUs
    // so no previously compiled block spans across `vaddr` or chains into it.
    on_flush_all_jit_();
  }
  return true;
}

bool MachineGdbAdapter::RemoveBreakpoint(Addr vaddr, bool is_hw) {
  auto& specific = is_hw ? hw_breakpoints_ : sw_breakpoints_;
  specific.erase(vaddr);
  if (!sw_breakpoints_.contains(vaddr) && !hw_breakpoints_.contains(vaddr)) {
    if (all_breakpoints_.erase(vaddr) > 0U && on_flush_all_jit_) {
      on_flush_all_jit_();
    }
  }
  return true;
}

bool MachineGdbAdapter::AddWatchpoint(Addr vaddr, uint64_t len, WatchpointType type) {
  if (len == 0ULL) {
    return false;
  }

  const Watchpoint wp{.addr = vaddr, .len = len, .type = type};
  if (std::find(watchpoints_.begin(), watchpoints_.end(), wp) == watchpoints_.end()) {
    if (max_hw_watchpoints_ > 0U) {
      // ARM64 hardware `DBGWVR`/`DBGWCR` BAS encoding supports 1..8-byte
      // watchpoints strictly contained within a single aligned 8-byte doubleword.
      if (watchpoints_.size() >= max_hw_watchpoints_ || len > 8ULL ||
          ((vaddr & 7ULL) + len) > 8ULL) {
        return false;
      }
    }
    watchpoints_.push_back(wp);
    if (on_flush_all_tlb_) {
      // Flush all SoftTLB banks across every CPU so no stale fast-path tag
      // bypasses the newly watched 4 KiB page(s).
      on_flush_all_tlb_();
    }
  }
  return true;
}

bool MachineGdbAdapter::RemoveWatchpoint(Addr vaddr, uint64_t len, WatchpointType type) {
  const Watchpoint wp{.addr = vaddr, .len = len, .type = type};
  const auto it = std::find(watchpoints_.begin(), watchpoints_.end(), wp);
  if (it != watchpoints_.end()) {
    watchpoints_.erase(it);
    if (on_flush_all_tlb_) {
      on_flush_all_tlb_();
    }
  }
  return true;
}

void MachineGdbAdapter::ClearAllBreakpoints() {
  const bool had_bps = !all_breakpoints_.empty();
  const bool had_wps = !watchpoints_.empty();
  sw_breakpoints_.clear();
  hw_breakpoints_.clear();
  all_breakpoints_.clear();
  watchpoints_.clear();

  if (had_bps && on_flush_all_jit_) {
    on_flush_all_jit_();
  }
  if (had_wps && on_flush_all_tlb_) {
    on_flush_all_tlb_();
  }
}

GdbStopReason MachineGdbAdapter::BreakpointStopReason(Addr pc) const noexcept {
  if (sw_breakpoints_.contains(pc)) {
    return GdbStopReason::SW_BREAK;
  }
  if (hw_breakpoints_.contains(pc)) {
    return GdbStopReason::HW_BREAK;
  }
  return GdbStopReason::TRAP;
}

}  // namespace prism
