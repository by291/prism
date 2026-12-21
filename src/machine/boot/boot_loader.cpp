// =============================================================================
// machine/boot/boot_loader.cpp — OpenSBI + Linux Kernel / Initrd / DTB Boot Loader
// =============================================================================

#include "machine/boot/boot_loader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "machine/boot/elf_loader.hpp"

namespace prism {
namespace {

constexpr uint64_t kDtbMegaAlign = 2ULL * 1024ULL * 1024ULL;  // 2 MiB Sv39 megapage alignment.

constexpr uint64_t AlignUp(uint64_t value, uint64_t align) noexcept {
  return (value + (align - 1ULL)) & ~(align - 1ULL);
}

constexpr uint64_t AlignDown(uint64_t value, uint64_t align) noexcept {
  return value & ~(align - 1ULL);
}

}  // namespace

Result<bool> IsElfFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "IsElfFile: failed to open '{}'", path);
  }

  std::array<char, 4> magic{};
  file.read(magic.data(), static_cast<std::streamsize>(magic.size()));
  if (file.gcount() < 4) {
    return false;
  }

  return magic[0] == '\x7f' && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F';
}

Result<size_t> GetFileSizeBytes(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "GetFileSizeBytes: failed to open '{}'", path);
  }

  const std::streampos end_pos = file.tellg();
  if (end_pos < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "GetFileSizeBytes: failed to query size of '{}'",
                          path);
  }

  return static_cast<size_t>(end_pos);
}

Result<size_t> LoadRawBinary(const std::string& path, AddressSpace& bus, Addr paddr) {
  auto size_res = GetFileSizeBytes(path);
  if (!size_res.IsOk()) {
    return size_res.GetStatus();
  }

  const size_t file_size = size_res.Value();
  if (file_size == 0U) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "LoadRawBinary: file '{}' is empty", path);
  }

  uint8_t* const dst = bus.DramHostPtr(paddr, file_size);
  if (dst == nullptr) {
    const auto primary = bus.PrimaryDramSegment();
    if (!primary.has_value()) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "LoadRawBinary: address space has no primary DRAM segment");
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadRawBinary: '{}' ({} bytes) at 0x{:x} does not fit in DRAM "
                          "[0x{:x}, +0x{:x})",
                          path, file_size, paddr, primary->base, primary->size);
  }

  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadRawBinary: failed to open '{}'", path);
  }

  file.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(file_size));
  if (!file.good() || static_cast<size_t>(file.gcount()) != file_size) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadRawBinary: short read from '{}'", path);
  }

  return file_size;
}

Result<BootLoadResult> LoadFirmwareBootImages(const BootLoadRequest& req, AddressSpace& bus) {
  if (req.bios_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: bios_path must not be empty");
  }
  if (req.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: kernel_path must not be empty");
  }
  if (!req.build_fdt) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: build_fdt callback must not be null");
  }

  const auto primary = bus.PrimaryDramSegment();
  if (!primary.has_value()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: address space has no primary DRAM segment");
  }
  const Addr dram_base = primary->base;
  const uint64_t dram_size = static_cast<uint64_t>(primary->size);
  const Addr dram_end = dram_base + dram_size;

  if (dram_size <= kLinuxKernelOffset) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadFirmwareBootImages: DRAM size ({} bytes) must exceed 2 MiB kernel "
                          "offset",
                          dram_size);
  }

  const Addr kernel_default_addr = dram_base + kLinuxKernelOffset;

  // 1. Load M-mode firmware (`--bios`) at `dram_base` (ELF64 or raw binary).
  auto bios_is_elf_res = IsElfFile(req.bios_path);
  if (!bios_is_elf_res.IsOk()) {
    return bios_is_elf_res.GetStatus();
  }

  Addr bios_entry = dram_base;
  Addr bios_end = dram_base;
  if (bios_is_elf_res.Value()) {
    auto elf_res = LoadElf64(req.bios_path, bus);
    if (!elf_res.IsOk()) {
      return elf_res.GetStatus();
    }
    bios_entry = elf_res.Value().entry_pc;
    bios_end = elf_res.Value().max_paddr;
  } else {
    auto bios_size_res = LoadRawBinary(req.bios_path, bus, dram_base);
    if (!bios_size_res.IsOk()) {
      return bios_size_res.GetStatus();
    }
    bios_entry = dram_base;
    bios_end = dram_base + static_cast<uint64_t>(bios_size_res.Value());
  }

  if (bios_end > kernel_default_addr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadFirmwareBootImages: BIOS '{}' end (0x{:x}) overlaps kernel load "
                          "address (0x{:x})",
                          req.bios_path, bios_end, kernel_default_addr);
  }

  // 2. Load next-stage kernel (`--kernel`) at `0x8020'0000` (raw `Image`) or via ELF64.
  auto kernel_is_elf_res = IsElfFile(req.kernel_path);
  if (!kernel_is_elf_res.IsOk()) {
    return kernel_is_elf_res.GetStatus();
  }

  Addr kernel_entry = kernel_default_addr;
  Addr kernel_end = kernel_default_addr;
  if (kernel_is_elf_res.Value()) {
    auto elf_res = LoadElf64(req.kernel_path, bus);
    if (!elf_res.IsOk()) {
      return elf_res.GetStatus();
    }
    const LoadedElf& kernel_elf = elf_res.Value();
    // Reject any ELF64 kernel whose segments or entry point overlap the loaded
    // BIOS region `[dram_base, bios_end)`.
    if (kernel_elf.min_paddr < bios_end || kernel_elf.entry_pc < bios_end) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: ELF kernel '{}' (min_paddr=0x{:x}, "
                            "entry=0x{:x}) overlaps BIOS region [0x{:x}, 0x{:x})",
                            req.kernel_path, kernel_elf.min_paddr, kernel_elf.entry_pc, dram_base,
                            bios_end);
    }
    kernel_entry = kernel_elf.entry_pc;
    kernel_end = kernel_elf.max_paddr;
  } else {
    auto kernel_size_res = LoadRawBinary(req.kernel_path, bus, kernel_default_addr);
    if (!kernel_size_res.IsOk()) {
      return kernel_size_res.GetStatus();
    }
    kernel_entry = kernel_default_addr;
    kernel_end = kernel_default_addr + static_cast<uint64_t>(kernel_size_res.Value());
  }

  // 3. Measure optional initrd and synthesize a sizing DTB to compute exact
  //    high-DRAM placement without overlap.
  size_t initrd_size = 0U;
  if (!req.initrd_path.empty()) {
    auto initrd_size_res = GetFileSizeBytes(req.initrd_path);
    if (!initrd_size_res.IsOk()) {
      return initrd_size_res.GetStatus();
    }
    initrd_size = initrd_size_res.Value();
    if (initrd_size == 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: initrd '{}' is empty", req.initrd_path);
    }
  }

  // Fixed 64-bit placeholder keeps DTB byte size invariant across address calculation.
  const std::optional<std::pair<uint64_t, uint64_t>> sizing_initrd =
      (initrd_size > 0U) ? std::make_optional(std::make_pair(0ULL, 0ULL)) : std::nullopt;

  auto sizing_dtb_res = req.build_fdt(dram_base, dram_size, sizing_initrd);
  if (!sizing_dtb_res.IsOk()) {
    return sizing_dtb_res.GetStatus();
  }

  const uint64_t dtb_size = static_cast<uint64_t>(sizing_dtb_res.Value().size());
  const uint64_t dtb_pages = AlignUp(dtb_size, kPageSize);
  const uint64_t dtb_and_info_bytes = dtb_pages + kPageSize;
  if (dtb_and_info_bytes >= dram_size) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: DRAM too small for DTB and FwDynamicInfo");
  }

  // Align DTB to a 2 MiB boundary when RAM >= 4 MiB so Linux early fixmap maps
  // the entire DTB within a single Sv39 megapage.
  const uint64_t dtb_align = (dram_size >= 2ULL * kDtbMegaAlign) ? kDtbMegaAlign : kPageSize;
  const Addr dtb_addr = AlignDown(dram_end - dtb_and_info_bytes, dtb_align);
  const Addr fw_info_addr = dtb_addr + dtb_pages;
  if (dtb_addr < dram_base || fw_info_addr + sizeof(FwDynamicInfo) > dram_end) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: failed to place DTB inside DRAM");
  }

  // 4. Load optional initrd immediately below `dtb_addr` (4 KiB-aligned) and
  //    verify zero overlap with the kernel image.
  std::optional<std::pair<Addr, Addr>> initrd_range;
  Addr top_reserved_start = dtb_addr;
  if (initrd_size > 0U) {
    const uint64_t initrd_bytes = static_cast<uint64_t>(initrd_size);
    if (dtb_addr < dram_base || initrd_bytes > dtb_addr - dram_base) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: initrd '{}' ({} bytes) does not fit below DTB "
                            "at 0x{:x}",
                            req.initrd_path, initrd_size, dtb_addr);
    }

    const Addr initrd_start = AlignDown(dtb_addr - initrd_bytes, kPageSize);
    const Addr initrd_end = initrd_start + initrd_bytes;
    if (kernel_end > initrd_start) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: kernel end (0x{:x}) overlaps initrd at "
                            "0x{:x}; increase --ram-mb",
                            kernel_end, initrd_start);
    }

    auto loaded_initrd = LoadRawBinary(req.initrd_path, bus, initrd_start);
    if (!loaded_initrd.IsOk()) {
      return loaded_initrd.GetStatus();
    }
    initrd_range = std::make_pair(initrd_start, initrd_end);
    top_reserved_start = initrd_start;
  }

  if (kernel_end > top_reserved_start) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadFirmwareBootImages: kernel end (0x{:x}) overlaps DTB at 0x{:x}; "
                          "increase --ram-mb",
                          kernel_end, top_reserved_start);
  }

  // 5. Generate final DTB with exact initrd addresses and write DTB +
  //    `FwDynamicInfo` into DRAM.
  auto final_dtb_res = req.build_fdt(dram_base, dram_size, initrd_range);
  if (!final_dtb_res.IsOk()) {
    return final_dtb_res.GetStatus();
  }
  const std::vector<uint8_t>& dtb = final_dtb_res.Value();

  uint8_t* const dtb_dst = bus.DramHostPtr(dtb_addr, dtb.size());
  if (dtb_dst == nullptr || dtb.size() > dtb_pages) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: finalized DTB exceeds reserved DRAM slot");
  }
  std::memcpy(dtb_dst, dtb.data(), dtb.size());

  if (!req.dtb_dump_path.empty()) {
    std::ofstream dump(req.dtb_dump_path, std::ios::binary | std::ios::trunc);
    if (!dump.is_open()) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "LoadFirmwareBootImages: failed to open --dtb-dump '{}'",
                            req.dtb_dump_path);
    }
    dump.write(reinterpret_cast<const char*>(dtb.data()), static_cast<std::streamsize>(dtb.size()));
    dump.flush();
    if (!dump.good()) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "LoadFirmwareBootImages: failed to write --dtb-dump '{}'",
                            req.dtb_dump_path);
    }
  }

  FwDynamicInfo fw_info{};
  fw_info.next_addr = kernel_entry;
  fw_info.boot_hart = req.boot_hart;
  uint8_t* const info_dst = bus.DramHostPtr(fw_info_addr, sizeof(fw_info));
  if (info_dst == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: failed to map FwDynamicInfo in DRAM");
  }
  std::memcpy(info_dst, &fw_info, sizeof(fw_info));

  return BootLoadResult{
      .entry_pc = bios_entry,
      .dtb_addr = dtb_addr,
      .fw_dynamic_info_addr = fw_info_addr,
      .kernel_entry_pc = kernel_entry,
      .initrd_range = initrd_range,
  };
}

Result<Arm64BootLoadResult> LoadArm64BootImages(const Arm64BootLoadRequest& req,
                                                AddressSpace& bus) {
  if (req.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadArm64BootImages: kernel_path must not be empty");
  }

  const auto primary = bus.PrimaryDramSegment();
  if (!primary.has_value()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadArm64BootImages: address space has no primary DRAM segment");
  }
  const Addr dram_base = primary->base;
  const size_t dram_size = primary->size;
  const Addr dram_end = dram_base + dram_size;

  auto is_elf_res = IsElfFile(req.kernel_path);
  if (!is_elf_res.IsOk()) {
    return is_elf_res.GetStatus();
  }

  Arm64BootLoadResult out{};
  Addr kernel_start = dram_base;
  Addr kernel_end = dram_base;

  if (is_elf_res.Value()) {
    // Bare-metal `EM_AARCH64` ELF64 image.
    auto elf_res = LoadElf64(req.kernel_path, bus, GuestArch::AARCH64);
    if (!elf_res.IsOk()) {
      return elf_res.GetStatus();
    }
    out.entry_pc = elf_res.Value().entry_pc;
    out.is_linux_image = false;
    kernel_start = elf_res.Value().min_paddr;
    kernel_end = elf_res.Value().max_paddr;
  } else {
    // Standard ARM64 Linux `Image` binary (`Documentation/arch/arm64/booting.rst`).
    auto size_res = GetFileSizeBytes(req.kernel_path);
    if (!size_res.IsOk()) {
      return size_res.GetStatus();
    }
    const size_t file_size = size_res.Value();
    if (file_size < 64U) {
      return Status::Errorf(ErrorCode::ELF_ERROR,
                            "LoadArm64BootImages: '{}' ({} bytes) is too small for an ARM64 "
                            "Linux Image header",
                            req.kernel_path, file_size);
    }

    std::ifstream file(req.kernel_path, std::ios::binary);
    if (!file.is_open()) {
      return Status::Errorf(ErrorCode::IO_ERROR, "LoadArm64BootImages: failed to open '{}'",
                            req.kernel_path);
    }
    std::array<uint8_t, 64> hdr{};
    file.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    if (!file.good() || file.gcount() != 64) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "LoadArm64BootImages: failed to read 64-byte header from '{}'",
                            req.kernel_path);
    }

    auto read_le32 = [&](size_t off) -> uint32_t {
      uint32_t v = 0U;
      std::memcpy(&v, hdr.data() + off, sizeof(v));
      return v;
    };
    auto read_le64 = [&](size_t off) -> uint64_t {
      uint64_t v = 0ULL;
      std::memcpy(&v, hdr.data() + off, sizeof(v));
      return v;
    };

    constexpr uint32_t kArm64ImageMagic = 0x644D'5241U;  // "ARM\x64" LE
    const uint32_t magic = read_le32(0x38U);
    if (magic != kArm64ImageMagic) {
      return Status::Errorf(
          ErrorCode::ELF_ERROR,
          "LoadArm64BootImages: '{}' is neither an EM_AARCH64 ELF64 nor an ARM64 Linux Image "
          "(header magic=0x{:08x}, expected 0x{:08x})",
          req.kernel_path, magic, kArm64ImageMagic);
    }

    uint64_t text_offset = read_le64(0x08U);
    const uint64_t header_image_size = read_le64(0x10U);
    if (header_image_size == 0ULL) {
      text_offset = 0x0008'0000ULL;
    }
    const uint64_t effective_size =
        std::max<uint64_t>(static_cast<uint64_t>(file_size), header_image_size);

    kernel_start = dram_base + text_offset;
    kernel_end = kernel_start + effective_size;
    if (kernel_end < kernel_start || kernel_end > dram_end) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadArm64BootImages: kernel '{}' [0x{:x}, 0x{:x}) exceeds DRAM "
                            "[0x{:x}, 0x{:x})",
                            req.kernel_path, kernel_start, kernel_end, dram_base, dram_end);
    }

    auto load_res = LoadRawBinary(req.kernel_path, bus, kernel_start);
    if (!load_res.IsOk()) {
      return load_res.GetStatus();
    }

    // Zero-fill `.bss` tail between `file_size` and `effective_size`.
    if (effective_size > file_size) {
      const size_t bss_bytes = static_cast<size_t>(effective_size - file_size);
      uint8_t* const bss_ptr = bus.DramHostPtr(kernel_start + file_size, bss_bytes);
      if (bss_ptr == nullptr) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "LoadArm64BootImages: kernel .bss tail falls outside DRAM");
      }
      std::memset(bss_ptr, 0, bss_bytes);
    }

    out.entry_pc = kernel_start;
    out.is_linux_image = true;
  }

  // Synthesize and place FDT v17 + optional initrd if a DTB builder was supplied.
  if (req.build_fdt) {
    std::optional<std::pair<uint64_t, uint64_t>> dummy_initrd;
    size_t initrd_size = 0U;
    if (!req.initrd_path.empty()) {
      auto sz_res = GetFileSizeBytes(req.initrd_path);
      if (!sz_res.IsOk()) {
        return sz_res.GetStatus();
      }
      initrd_size = sz_res.Value();
      if (initrd_size == 0U) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "LoadArm64BootImages: initrd '{}' is empty", req.initrd_path);
      }
      dummy_initrd = std::make_pair(dram_base, dram_base + initrd_size);
    }

    auto est_dtb_res = req.build_fdt(dram_base, dram_size, dummy_initrd);
    if (!est_dtb_res.IsOk()) {
      return est_dtb_res.GetStatus();
    }
    const uint64_t dtb_reserve = AlignUp(est_dtb_res.Value().size() + 256U, kPageSize);

    // Place DTB at a 2 MiB-aligned address within the first 512 MiB of DRAM
    // (Linux `arch/arm64/kernel/head.S` initial fixmap constraint), falling back
    // to 64 KiB alignment on small test RAM (< 4 MiB).
    const Addr max_dtb_ceiling =
        std::min<Addr>(dram_end, dram_base + (Addr{512} * Addr{1024} * Addr{1024}));
    const uint64_t dtb_align =
        (dram_size >= 4ULL * 1024ULL * 1024ULL) ? kDtbMegaAlign : (64ULL * 1024ULL);
    if (max_dtb_ceiling < dram_base + dtb_reserve) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "LoadArm64BootImages: DRAM too small to hold DTB");
    }

    const Addr dtb_addr = AlignDown(max_dtb_ceiling - dtb_reserve, dtb_align);
    const Addr aligned_kernel_end = AlignUp(kernel_end, kPageSize);
    if (dtb_addr < aligned_kernel_end) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadArm64BootImages: DTB at 0x{:x} overlaps kernel end 0x{:x}",
                            dtb_addr, aligned_kernel_end);
    }

    // Place optional initrd 4 KiB-aligned immediately below the DTB.
    std::optional<std::pair<uint64_t, uint64_t>> final_initrd;
    if (initrd_size > 0U) {
      const uint64_t initrd_span = AlignUp(initrd_size, kPageSize);
      if (dtb_addr < dram_base + initrd_span) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "LoadArm64BootImages: initrd does not fit below DTB");
      }
      const Addr initrd_start = AlignDown(dtb_addr - initrd_span, kPageSize);
      if (initrd_start < aligned_kernel_end) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "LoadArm64BootImages: initrd [0x{:x}, 0x{:x}) overlaps kernel "
                              "end 0x{:x} (increase --ram)",
                              initrd_start, initrd_start + initrd_size, aligned_kernel_end);
      }
      auto rd_res = LoadRawBinary(req.initrd_path, bus, initrd_start);
      if (!rd_res.IsOk()) {
        return rd_res.GetStatus();
      }
      final_initrd = std::make_pair(initrd_start, initrd_start + initrd_size);
      out.initrd_range = final_initrd;
    }

    // Pass 2: build final DTB with exact `[initrd_start, initrd_end)` bounds.
    auto final_dtb_res = req.build_fdt(dram_base, dram_size, final_initrd);
    if (!final_dtb_res.IsOk()) {
      return final_dtb_res.GetStatus();
    }
    const std::vector<uint8_t>& dtb_bytes = final_dtb_res.Value();
    if (dtb_bytes.size() > dtb_reserve) {
      return Status::Error(ErrorCode::INTERNAL_ERROR,
                           "LoadArm64BootImages: final DTB exceeded reserved DRAM slot");
    }

    uint8_t* const dtb_dst = bus.DramHostPtr(dtb_addr, dtb_bytes.size());
    if (dtb_dst == nullptr) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "LoadArm64BootImages: DTB placement falls outside DRAM");
    }
    std::memcpy(dtb_dst, dtb_bytes.data(), dtb_bytes.size());
    out.dtb_addr = dtb_addr;

    if (!req.dtb_dump_path.empty()) {
      std::ofstream dump(req.dtb_dump_path, std::ios::binary | std::ios::trunc);
      if (!dump.is_open()) {
        return Status::Errorf(ErrorCode::IO_ERROR,
                              "LoadArm64BootImages: failed to open --dtb-dump '{}'",
                              req.dtb_dump_path);
      }
      dump.write(reinterpret_cast<const char*>(dtb_bytes.data()),
                 static_cast<std::streamsize>(dtb_bytes.size()));
      if (!dump.good()) {
        return Status::Errorf(ErrorCode::IO_ERROR,
                              "LoadArm64BootImages: failed to write --dtb-dump '{}'",
                              req.dtb_dump_path);
      }
    }
  }

  return out;
}

}  // namespace prism
