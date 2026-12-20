#pragma once

// =============================================================================
// machine/boards/x86_q35/x86_boot_loader.hpp — x86_64 bzImage & ELF64 Boot Loader
// =============================================================================
//
// Direct-boot image loader for the QEMU `q35` x86_64 platform, auto-detecting
// bare-metal `EM_X86_64` ELF64 executables (`\x7fELF`) vs. 64-bit Linux
// `bzImage` kernels (`"HdrS"`, protocol `>= 2.08`, `LOADED_HIGH`, and
// `XLF_KERNEL_64` when protocol `>= 2.12`):
//   - Bare-metal `EM_X86_64` ELF64: delegates to `LoadElf64` and returns zero
//     `boot_params_addr` / `boot_cr3` / `boot_gdt_base` so `X86Cpu::ResetToBoot`
//     enters flat Long Mode (`CR0.PG = 0`) without disturbing low RAM.
//   - 64-bit Linux `bzImage`: validates the setup header, places the kernel
//     payload (and zero-fills up to `init_size`), places optional initrd below
//     `min(low_ram_size, initrd_addr_max + 1)` with overflow-safe non-overlap
//     checks against `kernel_load_addr + max(payload_size, init_size)`, writes
//     the 4-entry 64-bit boot GDT (`kBootGdtAddr`), 4-level identity page tables
//     (`kBootPtBase..+kBootPtSize`: 2 MiB leaves covering `[0, 4 GiB)` plus
//     1 GiB leaves for high DRAM above 4 GiB), Q35 static ACPI tables
//     (`kAcpiBaseAddr`), NUL-terminated cmdline (`kCmdlineAddr`), and 4 KiB
//     `boot_params` zero page (`kBootParamsAddr`) with exact `e820_table`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"

namespace prism {

// Input parameters describing an x86_64 direct-boot load into `q35` guest DRAM.
struct X86BootLoadRequest {
  std::string kernel_path;
  std::string initrd_path;
  std::string cmdline;
  uint32_t num_cpus = 1U;
  uint64_t pcie_ecam_base = x86_q35_map::kPcieEcamBase;
  uint64_t pcie_mmio32_base = x86_q35_map::kPcieMmio32Base;
  uint64_t pcie_mmio32_size = x86_q35_map::kPcieMmio32Size;
  uint64_t pcie_mmio64_base = x86_q35_map::kPcieMmio64DefaultBase;
  uint64_t pcie_mmio64_size = x86_q35_map::kPcieMmio64Size;
};

// Resolved entry PC and `X86Cpu::ResetToBoot` `arch_boot_args[0..2]` values.
struct X86BootLoadResult {
  Addr entry_pc = 0ULL;
  Addr boot_params_addr = 0ULL;  // `arch_boot_args[0]` (`RSI` when non-zero).
  Addr boot_cr3 = 0ULL;          // `arch_boot_args[1]` (`0` = flat `CR0.PG = 0`).
  Addr boot_gdt_base = 0ULL;     // `arch_boot_args[2]`.
  Addr acpi_rsdp_addr = 0ULL;    // `0` for bare-metal ELF64.
  Addr kernel_load_addr = 0ULL;
  bool is_bzimage = false;
  std::optional<std::pair<Addr, Addr>> initrd_range;
};

// Auto-detects and loads an `EM_X86_64` ELF64 executable or 64-bit Linux
// `bzImage` (plus optional initrd, cmdline, boot GDT/PTs, ACPI, and
// `boot_params`) into `bus`.
Result<X86BootLoadResult> LoadX86BootImages(const X86BootLoadRequest& req, AddressSpace& bus);

}  // namespace prism
