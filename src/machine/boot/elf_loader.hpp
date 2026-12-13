#pragma once

// =============================================================================
// machine/boot/elf_loader.hpp — Multi-Arch ELF64 Executable Loader (`elfio`)
// =============================================================================
//
// Loads little-endian ELF64 binaries (`PT_LOAD` segments and `.bss` zero-fill)
// for supported guest architectures (`GuestArch::RISCV64` / `GuestArch::AARCH64`)
// into guest physical DRAM (`AddressSpace`) and optionally extracts the `tohost`
// symbol address from `.symtab` for `riscv-tests` HTIF exit detection.
// =============================================================================

#include <optional>
#include <string>

#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

// Entry point, physical load bounds, and optional HTIF `tohost` address
// extracted from an ELF64 binary.
struct LoadedElf {
  Addr entry_pc = 0;
  Addr min_paddr = 0;  // Lowest `PT_LOAD` physical start address (`0` if none).
  Addr max_paddr = 0;  // Exclusive end address of the highest `PT_LOAD` segment.
  std::optional<Addr> tohost_addr;
};

// Validates and loads a little-endian ELF64 file at `path` matching
// `expected_arch` into `bus`, returning `ErrorCode::IO_ERROR` or
// `ErrorCode::ELF_ERROR` on failure.
Result<LoadedElf> LoadElf64(const std::string& path, AddressSpace& bus,
                            GuestArch expected_arch = GuestArch::RISCV64);

}  // namespace prism
