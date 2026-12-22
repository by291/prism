#pragma once

// =============================================================================
// tests/unit/x86_q35_test_helpers.hpp — Shared Q35/ACPI/Boot Test Builders
// =============================================================================

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <elfio/elfio.hpp>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "jit/backend/jit_target.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"
#include "machine/machine.hpp"

namespace prism::test_x86_q35 {

using prism::Machine;
using prism::MachineConfig;
using prism::X86Gpr;
using prism::test_asm::X86Asm;

namespace q35_map = prism::x86_q35_map;

inline uint16_t ReadLe16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(uint16_t{p[1]} << 8U);
}

inline uint32_t ReadLe32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

inline uint64_t ReadLe64(const uint8_t* p) {
  return static_cast<uint64_t>(ReadLe32(p)) | (static_cast<uint64_t>(ReadLe32(p + 4U)) << 32U);
}

inline uint8_t SumMod256(std::span<const uint8_t> bytes) {
  uint8_t sum = 0U;
  for (uint8_t b : bytes) {
    sum = static_cast<uint8_t>(sum + b);
  }
  return sum;
}

inline std::string ReadAscii(const uint8_t* p, size_t len) {
  return std::string(reinterpret_cast<const char*>(p), len);
}

inline void WriteLe16(std::vector<uint8_t>& buf, size_t off, uint16_t val) {
  buf[off] = static_cast<uint8_t>(val & 0xFFU);
  buf[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
}

inline void WriteLe32(std::vector<uint8_t>& buf, size_t off, uint32_t val) {
  buf[off] = static_cast<uint8_t>(val & 0xFFU);
  buf[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
  buf[off + 2U] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
  buf[off + 3U] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
}

inline void WriteLe64(std::vector<uint8_t>& buf, size_t off, uint64_t val) {
  WriteLe32(buf, off, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
  WriteLe32(buf, off + 4U, static_cast<uint32_t>((val >> 32U) & 0xFFFF'FFFFULL));
}

struct TempDir {
  std::filesystem::path path;

  explicit TempDir(const std::string& tag) {
    path = std::filesystem::temp_directory_path() /
           ("prism_x86_boot_" + tag + "_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  std::string WriteFile(const std::string& name, const std::vector<uint8_t>& bytes) const {
    const auto file_path = path / name;
    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    return file_path.string();
  }
};

struct SyntheticBzImageOptions {
  uint8_t setup_sects = 0U;  // 0 -> default 4 sectors (payload at 0xA00)
  uint16_t boot_flag = 0xAA55U;
  uint8_t jump_rel = 0x6AU;  // Header ends at `0x202 + 0x6A = 0x26C`
  uint32_t magic = 0x5372'6448U;
  uint16_t version = 0x020FU;
  uint8_t loadflags = 0x01U;  // LOADED_HIGH
  uint32_t initrd_addr_max = 0x37FF'FFFFU;
  uint32_t kernel_alignment = 0x0020'0000U;
  uint8_t relocatable_kernel = 1U;
  uint16_t xloadflags = 0x0001U;  // XLF_KERNEL_64
  uint32_t cmdline_size = 2047U;
  uint64_t pref_address = 0x0100'0000ULL;
  uint32_t init_size = 0x0040'0000U;
  std::vector<uint8_t> payload;
};

inline std::vector<uint8_t> MakeSyntheticBzImage(const SyntheticBzImageOptions& opt) {
  const size_t sects = (opt.setup_sects == 0U) ? 4U : opt.setup_sects;
  const size_t payload_offset = (sects + 1U) * 512U;
  std::vector<uint8_t> img(payload_offset + opt.payload.size(), 0U);
  img[0x1F1U] = opt.setup_sects;
  WriteLe16(img, 0x1FEU, opt.boot_flag);
  img[0x200U] = 0xEBU;
  img[0x201U] = opt.jump_rel;
  WriteLe32(img, 0x202U, opt.magic);
  WriteLe16(img, 0x206U, opt.version);
  img[0x211U] = opt.loadflags;
  WriteLe32(img, 0x22CU, opt.initrd_addr_max);
  WriteLe32(img, 0x230U, opt.kernel_alignment);
  img[0x234U] = opt.relocatable_kernel;
  WriteLe16(img, 0x236U, opt.xloadflags);
  WriteLe32(img, 0x238U, opt.cmdline_size);
  WriteLe64(img, 0x258U, opt.pref_address);
  WriteLe32(img, 0x260U, opt.init_size);
  if (!opt.payload.empty()) {
    std::memcpy(img.data() + payload_offset, opt.payload.data(), opt.payload.size());
  }
  return img;
}

inline std::string WriteSyntheticElf64(const TempDir& dir, const std::string& name,
                                       uint16_t machine, uint64_t load_addr, uint64_t entry_addr,
                                       const std::vector<uint8_t>& code) {
  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_LINUX);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(machine);
  writer.set_entry(entry_addr);

  ELFIO::section* text = writer.sections.add(".text");
  text->set_type(ELFIO::SHT_PROGBITS);
  text->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
  text->set_addr_align(16);
  text->set_data(reinterpret_cast<const char*>(code.data()),
                 static_cast<ELFIO::Elf_Word>(code.size()));

  ELFIO::segment* seg = writer.segments.add();
  seg->set_type(ELFIO::PT_LOAD);
  seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
  seg->set_virtual_address(load_addr);
  seg->set_physical_address(load_addr);
  seg->set_align(0x1000);
  seg->add_section(text, text->get_addr_align());

  const auto file_path = dir.path / name;
  writer.save(file_path.string());
  return file_path.string();
}

struct E820EntryView {
  uint64_t addr = 0ULL;
  uint64_t size = 0ULL;
  uint32_t type = 0U;
};

inline E820EntryView ReadE820Entry(const uint8_t* bp, size_t idx) {
  const uint8_t* p = bp + 0x2D0U + (idx * 20U);
  return E820EntryView{
      .addr = ReadLe64(p),
      .size = ReadLe64(p + 8U),
      .type = ReadLe32(p + 16U),
  };
}

inline constexpr uint64_t kTestResultAddr = 0x0003'0000ULL;
inline constexpr uint64_t kTestIdtrAddr = 0x0003'0100ULL;
inline constexpr uint64_t kTestIdtBase = 0x0003'1000ULL;
inline constexpr uint64_t kTestPayloadStartupOff = 0x0200ULL;
inline constexpr uint64_t kTestStartup64Addr = q35_map::kKernelLoadBase + kTestPayloadStartupOff;
inline constexpr uint8_t kTestCom1Vec = 0x24U;
inline constexpr uint8_t kTestTimerVec = 0x40U;
inline constexpr uint64_t kTestStageDone = 0xCAFE'BABE'1234'5678ULL;

inline std::vector<MachineConfig::ExecMode> ActiveX86ExecModes() {
  std::vector<MachineConfig::ExecMode> modes = {MachineConfig::ExecMode::IR_INTERP};
  if (prism::HostHasJitBackend()) {
    modes.push_back(MachineConfig::ExecMode::JIT);
  }
  return modes;
}

inline const char* ExecModeName(MachineConfig::ExecMode mode) {
  return (mode == MachineConfig::ExecMode::JIT) ? "jit" : "ir-interp";
}

inline void EmitWriteIdtGate64(X86Asm& a, uint8_t vec, uint64_t handler_addr) {
  a.MovRegImm64(X86Gpr::RDI, kTestIdtBase + static_cast<uint64_t>(vec) * 16ULL);
  const uint32_t dw0 = static_cast<uint32_t>(handler_addr & 0xFFFFULL) | (0x10U << 16U);
  const uint32_t dw1 = static_cast<uint32_t>(handler_addr & 0xFFFF'0000ULL) | 0x8E00U;
  const uint32_t dw2 = static_cast<uint32_t>(handler_addr >> 32U);
  a.MovRegImm32(X86Gpr::RAX, dw0).StoreMem(4U, X86Gpr::RDI, 0, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, dw1).StoreMem(4U, X86Gpr::RDI, 4, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, dw2).StoreMem(4U, X86Gpr::RDI, 8, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 12, X86Gpr::RAX);
}

// Emits `LIDT [RAX]` (`0F 01 18`).
inline void EmitLidtRax(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x18U);
}

}  // namespace prism::test_x86_q35
