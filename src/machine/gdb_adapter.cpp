// =============================================================================
// machine/gdb_adapter.cpp — Multi-Hart `GdbTarget` Implementation
// =============================================================================

#include "machine/gdb_adapter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <fmt/format.h>

#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "machine/execution_engine.hpp"
#include "machine/hart_context.hpp"

namespace prism {
namespace {

void StoreLe64(uint64_t val, std::vector<uint8_t>& out) {
  out.resize(8U);
  for (size_t i = 0; i < 8U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

void StoreLe32(uint32_t val, std::vector<uint8_t>& out) {
  out.resize(4U);
  for (size_t i = 0; i < 4U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFU);
  }
}

uint64_t LoadLe64(std::span<const uint8_t> data) noexcept {
  uint64_t val = 0;
  for (size_t i = 0; i < 8U; ++i) {
    val |= static_cast<uint64_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint32_t LoadLe32(std::span<const uint8_t> data) noexcept {
  uint32_t val = 0;
  for (size_t i = 0; i < 4U; ++i) {
    val |= static_cast<uint32_t>(data[i]) << (i * 8U);
  }
  return val;
}

}  // namespace

MachineGdbAdapter::MachineGdbAdapter(std::vector<std::unique_ptr<HartContext>>& harts,
                                     const IsaConfig& isa, std::function<void()> on_flush_all_jit,
                                     std::function<void()> on_flush_all_tlb,
                                     uint32_t primary_app_hart_id)
    : harts_(harts),
      isa_(isa),
      on_flush_all_jit_(std::move(on_flush_all_jit)),
      on_flush_all_tlb_(std::move(on_flush_all_tlb)),
      primary_app_hart_id_(primary_app_hart_id) {
  InitCsrList();
}

HartContext* MachineGdbAdapter::HartAt(uint32_t hart_id) noexcept {
  return (hart_id < harts_.size()) ? harts_[hart_id].get() : nullptr;
}

const HartContext* MachineGdbAdapter::HartAt(uint32_t hart_id) const noexcept {
  return (hart_id < harts_.size()) ? harts_[hart_id].get() : nullptr;
}

void MachineGdbAdapter::InitCsrList() {
  // Enumerate the primary application hart's active CSR metadata directly from
  // `CsrBank::ImplementedCsrs()` (`0` on homogeneous `virt`, `1` on
  // heterogeneous `sifive_u` so Target XML advertises S-mode & FP CSRs).
  // Because this reads purely static CSR metadata without invoking live
  // `DebugRead` callbacks, initialization has zero runtime side effects.
  gdb_csr_list_.clear();
  gdb_csr_addrs_.clear();
  const HartContext* primary = HartAt(primary_app_hart_id_);
  if (primary == nullptr) {
    primary = HartAt(0U);
  }
  if (primary == nullptr) {
    return;
  }

  const std::vector<CsrMeta> implemented = primary->csrs.ImplementedCsrs();
  gdb_csr_list_.reserve(implemented.size());
  gdb_csr_addrs_.reserve(implemented.size());
  for (const CsrMeta& meta : implemented) {
    if (meta.name == nullptr || meta.name[0] == '\0') {
      continue;
    }
    gdb_csr_list_.push_back(GdbCsrEntry{meta.addr, meta.name});
    gdb_csr_addrs_.insert(meta.addr);
  }
}

std::unordered_map<std::string, std::string> MachineGdbAdapter::BuildTargetXmlMap() const {
  return BuildGdbTargetXmlMap(isa_, gdb_csr_list_);
}

std::string MachineGdbAdapter::ThreadExtraInfo(uint32_t cpu_id) const {
  const HartContext* const hart = HartAt(cpu_id);
  if (hart == nullptr) {
    return fmt::format("Hart {}", cpu_id);
  }

  return fmt::format("Hart {} ({}{})", cpu_id, PrivModeName(hart->cpu.priv),
                     hart->env.wfi_requested ? ", WFI" : "");
}

bool MachineGdbAdapter::ReadReg(uint32_t hart_id, uint32_t regnum,
                                std::vector<uint8_t>& out) const {
  const HartContext* const hart = HartAt(hart_id);
  if (hart == nullptr) {
    return false;
  }

  if (regnum < kGdbRegCountGpr) {
    StoreLe64(hart->cpu.gpr[regnum], out);
    return true;
  }

  if (regnum == kGdbRegPc) {
    StoreLe64(hart->cpu.pc, out);
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!isa_.Has(IsaExt::F)) {
      return false;
    }
    // On heterogeneous boards (e.g., FU540 E51 Hart 0 without F/D), return 0
    // for Target-XML-advertised FPRs so `info all-registers` never fails.
    const uint64_t raw =
        hart->csrs.Isa().Has(IsaExt::F) ? hart->cpu.fpr[regnum - kGdbRegFprBase] : 0ULL;
    if (isa_.Has(IsaExt::D)) {
      StoreLe64(raw, out);
    } else {
      StoreLe32(static_cast<uint32_t>(raw), out);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    StoreLe64(static_cast<uint64_t>(hart->cpu.priv), out);
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrResult res = hart->csrs.DebugRead(addr, hart->cpu);
    if (!res.ok) {
      // Unavailable-as-zero for CSRs advertised in the shared Target XML
      // (e.g., S-mode or FP CSRs queried while focused on Hart 0 E51).
      if (gdb_csr_addrs_.contains(addr)) {
        StoreLe64(0ULL, out);
        return true;
      }
      return false;
    }
    StoreLe64(res.value, out);
    return true;
  }

  return false;
}

bool MachineGdbAdapter::WriteReg(uint32_t hart_id, uint32_t regnum, std::span<const uint8_t> data) {
  HartContext* const hart = HartAt(hart_id);
  if (hart == nullptr) {
    return false;
  }

  if (regnum == 0U) {
    return data.size() == 8U;  // `x0` is architecturally hardwired to zero.
  }

  if (regnum < kGdbRegCountGpr) {
    if (data.size() != 8U) {
      return false;
    }
    hart->cpu.gpr[regnum] = LoadLe64(data);
    return true;
  }

  if (regnum == kGdbRegPc) {
    if (data.size() != 8U) {
      return false;
    }
    hart->cpu.pc = LoadLe64(data);
    hart->env.wfi_requested = false;
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!isa_.Has(IsaExt::F) || !hart->csrs.Isa().Has(IsaExt::F)) {
      return false;
    }

    const size_t idx = regnum - kGdbRegFprBase;
    if (isa_.Has(IsaExt::D)) {
      if (data.size() != 8U) {
        return false;
      }
      hart->cpu.fpr[idx] = LoadLe64(data);
    } else {
      if (data.size() != 4U) {
        return false;
      }
      // NaN-box single-precision writes into 64-bit FPR storage.
      hart->cpu.fpr[idx] = 0xFFFF'FFFF'0000'0000ULL | static_cast<uint64_t>(LoadLe32(data));
    }

    if (hart->csrs.MarkFsDirty() && hart->engine != nullptr) {
      hart->engine->FlushVaddr(*hart);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    if (data.size() != 8U) {
      return false;
    }

    const uint64_t val = LoadLe64(data);
    if (val != static_cast<uint64_t>(PrivMode::USER) &&
        val != static_cast<uint64_t>(PrivMode::SUPERVISOR) &&
        val != static_cast<uint64_t>(PrivMode::MACHINE)) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::SUPERVISOR) && !hart->csrs.Isa().HasSupervisor()) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::USER) && !hart->csrs.Isa().HasUser()) {
      return false;
    }

    hart->cpu.priv = static_cast<PrivMode>(val);
    hart->mmu.SyncActiveTlb(hart->cpu, hart->csrs);
    if (hart->engine != nullptr) {
      hart->engine->SyncPriv(*hart, hart->cpu.priv);
    }
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    if (data.size() != 8U) {
      return false;
    }

    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrWriteResult wr = hart->csrs.DebugWriteWithChanges(addr, hart->cpu, LoadLe64(data));
    if (!wr.ok) {
      return false;
    }

    ApplyCsrChanges(wr.changes, hart->cpu, hart->csrs, &hart->mmu, &hart->tlb, [hart]() {
      if (hart->engine != nullptr) {
        hart->engine->FlushVaddr(*hart);
      }
    });
    return true;
  }

  return false;
}

bool MachineGdbAdapter::ReadMemory(uint32_t hart_id, Addr vaddr, size_t len,
                                   std::vector<uint8_t>& out) const {
  const HartContext* const hart = HartAt(hart_id);
  if (hart == nullptr) {
    return false;
  }

  out.resize(len);
  if (len == 0U) {
    return true;
  }
  return hart->mmu.DebugRead(hart->cpu, hart->csrs, vaddr, len, out.data());
}

bool MachineGdbAdapter::WriteMemory(uint32_t hart_id, Addr vaddr, std::span<const uint8_t> data) {
  HartContext* const hart = HartAt(hart_id);
  if (hart == nullptr) {
    return false;
  }

  if (data.empty()) {
    return true;
  }
  return hart->mmu.DebugWrite(hart->cpu, hart->csrs, vaddr, data.size(), data.data());
}

bool MachineGdbAdapter::AddBreakpoint(Addr vaddr, bool is_hw) {
  auto& specific = is_hw ? hw_breakpoints_ : sw_breakpoints_;
  specific.insert(vaddr);
  const bool newly_added = all_breakpoints_.insert(vaddr).second;
  if (newly_added && on_flush_all_jit_) {
    // Flush cached multi-instruction TBs across `SharedTbStore` and all harts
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
    watchpoints_.push_back(wp);
    if (on_flush_all_tlb_) {
      // Flush all 4 SoftTLB banks across every hart so no stale fast-path tag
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
