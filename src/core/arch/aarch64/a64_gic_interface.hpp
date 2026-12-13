#pragma once

// =============================================================================
// core/arch/aarch64/a64_gic_interface.hpp — Pure Abstract GICv3 `ICC_*` Hook
// =============================================================================
//
// Decouples `A64SysRegBank` (Layer 0 `prism_core`) from concrete GICv3
// hardware implementations (Layer 2 `prism_hw`, added in Project 3), mirroring
// `core/arch/riscv/aia_interface.hpp`.
// =============================================================================

#include <cstdint>

namespace prism {

// Per-CPU GICv3 CPU-interface system register bridge (`ICC_*_EL1`).
class A64GicSysRegTarget {
 public:
  virtual ~A64GicSysRegTarget() = default;

  // Reads an `ICC_*_EL1` register identified by its 15-bit `EncodeA64SysRegKey`
  // value. Returns `false` if the register encoding is unsupported.
  virtual bool ReadIccSysReg(uint16_t sysreg_key, uint64_t& val_out) noexcept = 0;

  // Writes an `ICC_*_EL1` register identified by its 15-bit `EncodeA64SysRegKey`
  // value. Returns `false` if the register is read-only or unsupported.
  virtual bool WriteIccSysReg(uint16_t sysreg_key, uint64_t val) noexcept = 0;
};

}  // namespace prism
