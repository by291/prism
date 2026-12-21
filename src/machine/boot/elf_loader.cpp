// =============================================================================
// machine/boot/elf_loader.cpp — Multi-Arch ELF64 Executable Loader Implementation
// =============================================================================

#include "machine/boot/elf_loader.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include <fmt/format.h>
#include <elfio/elfio.hpp>

namespace prism {

Result<LoadedElf> LoadElf64(const std::string& path, AddressSpace& bus, GuestArch expected_arch) {
  ELFIO::elfio reader;
  if (!reader.load(path)) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadElf64: failed to load ELF file '{}'", path);
  }

  if (reader.get_class() != ELFIO::ELFCLASS64) {
    return Status::Errorf(ErrorCode::ELF_ERROR, "LoadElf64: '{}' is not an ELF64 executable", path);
  }
  if (reader.get_encoding() != ELFIO::ELFDATA2LSB) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadElf64: '{}' is not little-endian (ELFDATA2LSB)", path);
  }

  uint16_t want_machine = 0U;
  const char* arch_name = nullptr;
  switch (expected_arch) {
    case GuestArch::RISCV64:
      want_machine = ELFIO::EM_RISCV;
      arch_name = "RISC-V";
      break;
    case GuestArch::AARCH64:
      want_machine = ELFIO::EM_AARCH64;
      arch_name = "AArch64";
      break;
    case GuestArch::X86_64:
      want_machine = ELFIO::EM_X86_64;
      arch_name = "x86_64";
      break;
  }
  if (arch_name == nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadElf64: unsupported guest architecture ({})",
                          static_cast<int>(expected_arch));
  }
  if (reader.get_machine() != want_machine) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadElf64: '{}' machine ({}) does not match expected {} ELF ({})", path,
                          reader.get_machine(), arch_name, want_machine);
  }

  Addr min_paddr = std::numeric_limits<Addr>::max();
  Addr max_paddr = 0;
  bool loaded_any_segment = false;
  for (const auto& seg : reader.segments) {
    if (seg == nullptr || seg->get_type() != ELFIO::PT_LOAD) {
      continue;
    }

    const uint64_t memsz = seg->get_memory_size();
    const uint64_t filesz = seg->get_file_size();
    if (memsz == 0ULL) {
      continue;
    }
    if (filesz > memsz) {
      return Status::Errorf(ErrorCode::ELF_ERROR,
                            "LoadElf64: PT_LOAD segment in '{}' has p_filesz ({}) > p_memsz "
                            "({})",
                            path, filesz, memsz);
    }
    if (memsz > std::numeric_limits<size_t>::max()) {
      return Status::Errorf(ErrorCode::ELF_ERROR,
                            "LoadElf64: PT_LOAD segment in '{}' exceeds host size_t", path);
    }

    // Prefer `p_paddr` (used by bare-metal and OS kernel images); fall back to
    // `p_vaddr` if `p_paddr == 0`.
    Addr paddr = seg->get_physical_address();
    if (paddr == 0ULL) {
      paddr = seg->get_virtual_address();
    }

    uint8_t* const dst = bus.DramHostPtr(paddr, static_cast<size_t>(memsz));
    if (dst == nullptr) {
      const auto primary = bus.PrimaryDramSegment();
      if (!primary.has_value()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "LoadElf64: address space has no primary DRAM segment");
      }
      return Status::Errorf(
          ErrorCode::ELF_ERROR,
          "LoadElf64: PT_LOAD segment [0x{:x}, +0x{:x}) in '{}' falls outside guest DRAM "
          "[0x{:x}, +0x{:x})",
          paddr, memsz, path, primary->base, primary->size);
    }

    if (filesz > 0ULL) {
      const char* const payload = seg->get_data();
      if (payload == nullptr) {
        return Status::Errorf(ErrorCode::ELF_ERROR,
                              "LoadElf64: failed to read PT_LOAD segment data in '{}'", path);
      }
      std::memcpy(dst, payload, static_cast<size_t>(filesz));
    }

    if (memsz > filesz) {
      std::memset(dst + filesz, 0, static_cast<size_t>(memsz - filesz));
    }

    const Addr seg_end = paddr + memsz;
    if (paddr < min_paddr) {
      min_paddr = paddr;
    }
    if (seg_end > max_paddr) {
      max_paddr = seg_end;
    }
    loaded_any_segment = true;
  }

  LoadedElf loaded{};
  loaded.entry_pc = static_cast<Addr>(reader.get_entry());
  loaded.min_paddr = loaded_any_segment ? min_paddr : 0ULL;
  loaded.max_paddr = max_paddr;

  // Scan static symbol tables (`SHT_SYMTAB`) for HTIF `tohost` symbol.
  for (const auto& sec : reader.sections) {
    if (sec == nullptr || sec->get_type() != ELFIO::SHT_SYMTAB) {
      continue;
    }

    ELFIO::const_symbol_section_accessor symbols(reader, sec.get());
    ELFIO::Elf64_Addr sym_value = 0;
    ELFIO::Elf_Xword sym_size = 0;
    unsigned char bind = 0;
    unsigned char type = 0;
    ELFIO::Elf_Half shndx = 0;
    unsigned char other = 0;
    if (symbols.get_symbol("tohost", sym_value, sym_size, bind, type, shndx, other)) {
      loaded.tohost_addr = static_cast<Addr>(sym_value);
      break;
    }
  }

  return loaded;
}

}  // namespace prism
