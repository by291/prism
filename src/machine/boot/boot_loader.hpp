#pragma once

// =============================================================================
// machine/boot/boot_loader.hpp — OpenSBI + Linux Kernel / Initrd / DTB Boot Loader
// =============================================================================
//
// Coordinates board-agnostic OpenSBI + Linux firmware boot loading in guest DRAM:
//   - Auto-detects ELF64 (`\x7fELF`) vs flat raw binary for both `--bios`
//     (OpenSBI `fw_dynamic.bin` / `fw_jump.bin`) and `--kernel` (Linux `Image`
//     or ELF `vmlinux`).
//   - Invokes the caller-supplied board DTB generator callback (`BuildFdtFn`),
//     places the resulting DTB v17 at a 2 MiB-aligned address near the top of
//     DRAM (when RAM >= 4 MiB), places optional `--initrd` immediately below
//     the DTB (4 KiB-aligned), and writes the 48-byte OpenSBI `FwDynamicInfo`
//     struct right after the DTB with the board's requested `boot_hart`.
//   - Returns exact reset register targets (`entry_pc`, `dtb_addr` for `a1`,
//     and `fw_dynamic_info_addr` for `a2`), with overflow-safe overlap checks
//     between BIOS, kernel, initrd, DTB, and `FwDynamicInfo`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

// Standard RV64 Linux `Image` load offset above `dram_base` (2 MiB).
inline constexpr uint64_t kLinuxKernelOffset = 0x0020'0000ULL;

// OpenSBI `fw_dynamic` v2 protocol constants (`include/sbi/fw_dynamic.h`).
inline constexpr uint64_t kFwDynamicMagic = 0x4942534FULL;  // Little-endian "OSBI".
inline constexpr uint64_t kFwDynamicVersion = 2ULL;
inline constexpr uint64_t kFwDynamicNextModeS = 1ULL;       // Supervisor mode (`PRV_S`).
inline constexpr uint64_t kFwDynamicBootHartAny = ~uint64_t{0};

// OpenSBI `struct fw_dynamic_info` (v2, 48 bytes, little-endian in guest DRAM).
struct FwDynamicInfo {
  uint64_t magic = kFwDynamicMagic;
  uint64_t version = kFwDynamicVersion;
  uint64_t next_addr = 0ULL;
  uint64_t next_mode = kFwDynamicNextModeS;
  uint64_t options = 0ULL;
  uint64_t boot_hart = kFwDynamicBootHartAny;
};

static_assert(std::is_standard_layout_v<FwDynamicInfo>,
              "FwDynamicInfo must be standard-layout for guest DRAM serialization");
static_assert(std::is_trivially_copyable_v<FwDynamicInfo>,
              "FwDynamicInfo must be trivially copyable");
static_assert(sizeof(FwDynamicInfo) == 48U,
              "FwDynamicInfo must match OpenSBI v2 48-byte ABI layout");

// Board-supplied DTB synthesis callback invoked twice by `LoadFirmwareBootImages`:
// once with a placeholder initrd range for DRAM sizing, and once with the final
// placed `[initrd_start, initrd_end)` physical range.
using BuildFdtFn = std::function<Result<std::vector<uint8_t>>(
    uint64_t dram_base, uint64_t dram_size,
    std::optional<std::pair<uint64_t, uint64_t>> initrd_range)>;

// Input parameters describing a board-agnostic firmware-backed Linux/OS boot layout.
struct BootLoadRequest {
  std::string bios_path;
  std::string kernel_path;
  std::string initrd_path;
  std::string dtb_dump_path;
  // OpenSBI `fw_dynamic_info.boot_hart` selector (`~0ULL` lets any hart win the
  // coldboot lottery on homogeneous boards; heterogeneous boards such as
  // `sifive_u` pin this to `1ULL` so Hart 0 E51 never enters S-mode).
  uint64_t boot_hart = kFwDynamicBootHartAny;
  BuildFdtFn build_fdt;
};

// Resolved physical addresses returned to `Machine::Create` for hart reset.
struct BootLoadResult {
  Addr entry_pc = 0;              // Firmware entry PC (`0x8000_0000` for raw OpenSBI).
  Addr dtb_addr = 0;              // Physical DTB address passed in `a1`.
  Addr fw_dynamic_info_addr = 0;  // Physical `FwDynamicInfo` address passed in `a2`.
  Addr kernel_entry_pc = 0;       // Next-stage kernel physical entry (`next_addr`).
  std::optional<std::pair<Addr, Addr>> initrd_range;
};

// Returns `true` if `path` begins with the 4-byte ELF magic (`\x7fELF`).
Result<bool> IsElfFile(const std::string& path);

// Returns the exact byte size of `path`, or `IO_ERROR` if unreadable.
Result<size_t> GetFileSizeBytes(const std::string& path);

// Loads a raw flat binary file at `path` directly into guest DRAM at `paddr`.
Result<size_t> LoadRawBinary(const std::string& path, AddressSpace& bus, Addr paddr);

// Loads BIOS, kernel, optional initrd, generated DTB, and `FwDynamicInfo` into
// `bus` with strict non-overlap validation.
Result<BootLoadResult> LoadFirmwareBootImages(const BootLoadRequest& req, AddressSpace& bus);

// Direct ARM64 Linux `Image` (64-byte `ARM\x64` header) or bare-metal
// `EM_AARCH64` ELF64 boot request (no external firmware required).
struct Arm64BootLoadRequest {
  std::string kernel_path;
  std::string initrd_path;
  std::string dtb_dump_path;
  BuildFdtFn build_fdt;
};

struct Arm64BootLoadResult {
  Addr entry_pc = 0ULL;
  Addr dtb_addr = 0ULL;
  bool is_linux_image = false;
  std::optional<std::pair<Addr, Addr>> initrd_range;
};

// Loads an ARM64 Linux `Image` (validating the `ARM\x64` magic and honoring
// `text_offset` / `image_size` `.bss` zero-fill) or an `EM_AARCH64` ELF64
// binary along with optional initrd and generated FDT v17 into `bus`.
Result<Arm64BootLoadResult> LoadArm64BootImages(const Arm64BootLoadRequest& req, AddressSpace& bus);

}  // namespace prism
