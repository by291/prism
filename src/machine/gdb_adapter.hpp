#pragma once

// =============================================================================
// machine/gdb_adapter.hpp — Arch-Neutral Multi-CPU `GdbTarget` Adapter
// =============================================================================
//
// Bridges `GdbStub` to all guest `CpuContext` instances (delegating XML target
// descriptions, core register sizing, per-CPU register/memory reads/writes, and
// thread summaries to `ArchCpu`) while managing shared SW/HW breakpoint and
// host watchpoint sets across all CPUs.
//
// CONCURRENCY CONTRACT:
//   - All `GdbTarget` methods are invoked strictly while ALL guest CPUs are
//     parked inside GDB's all-stop safepoint (or before worker threads spawn).
//   - While CPUs are running, `AllBreakpoints()` and `Watchpoints()` are
//     strictly read-only, so every CPU's `RunSlice()` can probe them lock-free.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/types.hpp"
#include "debug/gdb_target.hpp"

namespace prism {

struct CpuContext;

// Adapts all guest `CpuContext`s to `GdbTarget` and manages active breakpoints
// and host watchpoints.
class MachineGdbAdapter final : public GdbTarget {
 public:
  MachineGdbAdapter(std::vector<std::unique_ptr<CpuContext>>& cpus,
                    std::function<void()> on_flush_all_jit,
                    std::function<void()> on_flush_all_tlb = {}, uint32_t primary_app_cpu_id = 0U,
                    uint32_t max_hw_breakpoints = 0U, uint32_t max_hw_watchpoints = 0U);

  std::unordered_map<std::string, std::string> BuildTargetXmlMap() const override;
  uint32_t CoreRegCount() const noexcept override;
  size_t CoreRegByteSize(uint32_t regnum) const noexcept override;
  uint32_t PcRegNum() const noexcept override;

  uint32_t CpuCount() const noexcept override { return static_cast<uint32_t>(cpus_.size()); }
  std::string ThreadExtraInfo(uint32_t cpu_id) const override;

  bool ReadReg(uint32_t cpu_id, uint32_t regnum, std::vector<uint8_t>& out) const override;
  bool WriteReg(uint32_t cpu_id, uint32_t regnum, std::span<const uint8_t> data) override;

  bool ReadMemory(uint32_t cpu_id, Addr vaddr, size_t len,
                  std::vector<uint8_t>& out) const override;
  bool WriteMemory(uint32_t cpu_id, Addr vaddr, std::span<const uint8_t> data) override;

  bool AddBreakpoint(Addr vaddr, bool is_hw) override;
  bool RemoveBreakpoint(Addr vaddr, bool is_hw) override;
  bool AddWatchpoint(Addr vaddr, uint64_t len, WatchpointType type) override;
  bool RemoveWatchpoint(Addr vaddr, uint64_t len, WatchpointType type) override;
  void ClearAllBreakpoints() override;

  // Returns the combined set of active software and hardware breakpoint PCs.
  const std::unordered_set<Addr>& AllBreakpoints() const noexcept { return all_breakpoints_; }

  // Returns the active host GDB watchpoints (mutated strictly at safepoints,
  // read lock-free across all CPUs while running).
  const std::vector<Watchpoint>& Watchpoints() const noexcept { return watchpoints_; }

  // Classifies an active breakpoint at `pc` as `SW_BREAK`, `HW_BREAK`, or `TRAP`.
  GdbStopReason BreakpointStopReason(Addr pc) const noexcept;

 private:
  CpuContext* CpuAt(uint32_t cpu_id) noexcept;
  const CpuContext* CpuAt(uint32_t cpu_id) const noexcept;
  const CpuContext* PrimaryCpu() const noexcept;

  std::vector<std::unique_ptr<CpuContext>>& cpus_;
  std::function<void()> on_flush_all_jit_;
  std::function<void()> on_flush_all_tlb_;
  uint32_t primary_app_cpu_id_ = 0U;
  // Hardware debug slot caps (`0` = unlimited software emulation in JIT/IR mode).
  uint32_t max_hw_breakpoints_ = 0U;
  uint32_t max_hw_watchpoints_ = 0U;

  std::unordered_set<Addr> sw_breakpoints_;
  std::unordered_set<Addr> hw_breakpoints_;
  std::unordered_set<Addr> all_breakpoints_;
  std::vector<Watchpoint> watchpoints_;
};

}  // namespace prism
