#pragma once

// =============================================================================
// core/arch/x86_64/x86_apic_interface.hpp — Pure Abstract Local APIC Bridge
// =============================================================================
//
// Decouples Layer 0 `X86SysRegBank` and `X86Trap` (`prism_core`) from concrete
// Local APIC hardware implementations (Layer 2 `prism_hw`), mirroring
// `core/arch/aarch64/a64_gic_interface.hpp` and `core/arch/riscv/aia_interface.hpp`.
//
// Covers the minimal per-CPU LAPIC surface accessed synchronously by system
// registers (`CR8` <-> `TPR[7:4]`, `IA32_APIC_BASE`, `IA32_TSC_DEADLINE`) and
// interrupt-delivery / halt-wake paths.
// =============================================================================

#include <cstdint>

namespace prism {

// Opaque `SnapshotWfiWakeMask` bit flags shared by `X86Cpu` and `X86Q35Board`
// so `CLI; HLT` (`kX86WfiWakeNmi`), `STI; HLT` (both bits), and triple-fault
// shutdown (`0ULL`) remain distinct inside `SmpCoordinator`'s lock-free poll.
inline constexpr uint64_t kX86WfiWakeMaskable = uint64_t{1} << 0;
inline constexpr uint64_t kX86WfiWakeNmi = uint64_t{1} << 1;

// Per-CPU Local APIC (xAPIC) bridge consumed by `X86SysRegBank` and trap paths.
class X86ApicTarget {
 public:
  virtual ~X86ApicTarget() = default;

  // Reads/writes the Task Priority Register (`CR8[3:0]` aliases `TPR[7:4]`).
  virtual uint8_t ReadTpr() const noexcept = 0;
  virtual void WriteTpr(uint8_t tpr) noexcept = 0;

  // Reads/writes `IA32_APIC_BASE` (MSR `0x0000'001B`).
  virtual uint64_t ReadApicBase() const noexcept = 0;
  virtual void WriteApicBase(uint64_t val) noexcept = 0;

  // Reads/writes `IA32_TSC_DEADLINE` (MSR `0x0000'06E0`).
  virtual uint64_t ReadTscDeadline() const noexcept = 0;
  virtual void WriteTscDeadline(uint64_t deadline) noexcept = 0;

  // Atomically acknowledges the highest-priority deliverable external vector
  // (`ISR` set, `IRR` cleared) into `vector_out`. Returns `false` if none.
  virtual bool AcknowledgePendingVector(uint8_t& vector_out) noexcept = 0;

  // Returns `true` when an external interrupt is pending and deliverable under
  // the supplied `RFLAGS.IF` enable state and current `TPR`/`PPR`.
  virtual bool HasPendingInterrupt(bool if_enabled) const noexcept = 0;

  // Returns `true` when a Non-Maskable Interrupt (NMI) is latched for delivery.
  virtual bool HasPendingNmi() const noexcept = 0;

  // Clears the latched NMI flag when architectural NMI delivery begins.
  virtual void ConsumePendingNmi() noexcept = 0;

  // Returns the earliest armed APIC timer deadline in TSC ticks (`UINT64_MAX` if none).
  virtual uint64_t TimerDeadline() const noexcept = 0;

  // Per-CPU xAPIC MMIO dispatch routed directly by `X86Mmu` for accesses
  // targeting this CPU's active `IA32_APIC_BASE` 4 KiB page. Default no-op
  // implementations preserve compatibility with existing lightweight mock targets.
  virtual uint64_t ReadMmio(uint64_t offset, uint8_t size) noexcept {
    (void)offset;
    (void)size;
    return 0ULL;
  }
  virtual uint64_t PeekMmio(uint64_t offset, uint8_t size) const noexcept {
    (void)offset;
    (void)size;
    return 0ULL;
  }
  virtual void WriteMmio(uint64_t offset, uint8_t size, uint64_t val) noexcept {
    (void)offset;
    (void)size;
    (void)val;
  }

  // Advances this CPU's Local APIC timer state to `now_ticks` (TSC domain).
  virtual void PollTimer(uint64_t now_ticks) noexcept { (void)now_ticks; }
};

}  // namespace prism
