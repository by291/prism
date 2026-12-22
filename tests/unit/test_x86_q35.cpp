// =============================================================================
// tests/unit/test_x86_q35.cpp — Unit Tests for ACPI/AML Builder & Q35 Tables
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <elfio/elfio.hpp>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_page_table_walker.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "host/audio/audio_backend.hpp"
#include "host/display/display_backend.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_backend.hpp"
#include "hw/misc/console_device.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "jit/backend/jit_target.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/boards/x86_q35/x86_acpi.hpp"
#include "machine/boards/x86_q35/x86_boot_loader.hpp"
#include "machine/boards/x86_q35/x86_q35_board.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"
#include "machine/boot/acpi_builder.hpp"
#include "machine/cpu_context.hpp"
#include "machine/machine.hpp"

namespace {

using prism::AcpiGas;
using prism::AddressSpace;
using prism::AmlBuilder;
using prism::AmlResourceBuilder;
using prism::AppendAcpiGas;
using prism::BuildAcpiRsdpV2;
using prism::BuildAcpiXsdt;
using prism::BuildX86Q35AcpiTables;
using prism::ComputeAcpiChecksum;
using prism::FinalizeAcpiSdt;
using prism::InitAcpiSdtHeader;
using prism::kAcpiGasAccessByte;
using prism::kAcpiGasAccessDword;
using prism::kAcpiGasAccessWord;
using prism::kAcpiGasSystemIo;
using prism::kAcpiRsdpV1Size;
using prism::kAcpiRsdpV2Size;
using prism::kAcpiSdtHeaderSize;
using prism::LoadX86BootImages;
using prism::WalkX86PageTable;
using prism::X86AccessType;
using prism::X86BootLoadRequest;
using prism::X86BootLoadResult;
using prism::X86CpuFeatures;
using prism::X86Q35AcpiConfig;
using prism::X86Q35AcpiResult;
using prism::X86SysRegBank;

namespace q35_map = prism::x86_q35_map;

uint16_t ReadLe16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(uint16_t{p[1]} << 8U);
}

uint32_t ReadLe32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

uint64_t ReadLe64(const uint8_t* p) {
  return static_cast<uint64_t>(ReadLe32(p)) | (static_cast<uint64_t>(ReadLe32(p + 4U)) << 32U);
}

uint8_t SumMod256(std::span<const uint8_t> bytes) {
  uint8_t sum = 0U;
  for (uint8_t b : bytes) {
    sum = static_cast<uint8_t>(sum + b);
  }
  return sum;
}

std::string ReadAscii(const uint8_t* p, size_t len) {
  return std::string(reinterpret_cast<const char*>(p), len);
}

// =============================================================================
// Minimal AML Structural Parser (for DSDT framing & content verification)
// =============================================================================

struct ParsedMethod {
  uint8_t flags = 0U;
  std::vector<uint8_t> body;
};

struct ParsedAml {
  std::map<std::string, std::vector<uint8_t>> names;
  std::vector<std::string> scopes;
  std::vector<std::string> devices;
  std::map<std::string, ParsedMethod> methods;
};

bool DecodePkgLength(std::span<const uint8_t> data, size_t pos, size_t& out_total,
                     size_t& out_hdr_len) {
  if (pos >= data.size()) {
    return false;
  }
  const uint8_t b0 = data[pos];
  const size_t extra = static_cast<size_t>((b0 >> 6U) & 0x03U);
  out_hdr_len = extra + 1U;
  if (pos + out_hdr_len > data.size()) {
    return false;
  }

  if (extra == 0U) {
    out_total = static_cast<size_t>(b0 & 0x3FU);
    return out_total >= 1U;
  }

  if ((b0 & 0x30U) != 0U) {
    return false;  // Bits [5:4] must be 0 in multi-byte PkgLength.
  }

  size_t len = static_cast<size_t>(b0 & 0x0FU);
  for (size_t i = 0U; i < extra; ++i) {
    len |= static_cast<size_t>(data[pos + 1U + i]) << (4U + i * 8U);
  }
  out_total = len;
  return out_total >= out_hdr_len;
}

bool DecodeNameString(std::span<const uint8_t> data, size_t& pos, std::string& out_name) {
  if (pos >= data.size()) {
    return false;
  }

  out_name.clear();
  if (data[pos] == 0x5CU) {
    out_name.push_back('\\');
    ++pos;
  }

  if (pos >= data.size()) {
    return false;
  }

  size_t seg_count = 1U;
  if (data[pos] == 0x00U) {
    ++pos;
    return true;
  }
  if (data[pos] == 0x2EU) {
    seg_count = 2U;
    ++pos;
  } else if (data[pos] == 0x2FU) {
    if (pos + 1U >= data.size()) {
      return false;
    }
    seg_count = data[pos + 1U];
    pos += 2U;
  }

  if (pos + seg_count * 4U > data.size()) {
    return false;
  }

  for (size_t i = 0U; i < seg_count; ++i) {
    if (i > 0U) {
      out_name.push_back('.');
    }
    out_name.append(reinterpret_cast<const char*>(data.data() + pos), 4U);
    pos += 4U;
  }
  return true;
}

std::string JoinAmlPath(const std::string& prefix, const std::string& rel) {
  if (!rel.empty() && rel.front() == '\\') {
    return rel;
  }
  if (prefix.empty() || prefix == "\\") {
    return "\\" + rel;
  }
  return prefix + "." + rel;
}

bool DecodeInteger(std::span<const uint8_t> data, size_t& pos, uint64_t& out_val) {
  if (pos >= data.size()) {
    return false;
  }
  const uint8_t op = data[pos++];
  switch (op) {
    case 0x00U:
      out_val = 0ULL;
      return true;
    case 0x01U:
      out_val = 1ULL;
      return true;
    case 0x0AU:
      if (pos + 1U > data.size()) {
        return false;
      }
      out_val = data[pos++];
      return true;
    case 0x0BU:
      if (pos + 2U > data.size()) {
        return false;
      }
      out_val = ReadLe16(data.data() + pos);
      pos += 2U;
      return true;
    case 0x0CU:
      if (pos + 4U > data.size()) {
        return false;
      }
      out_val = ReadLe32(data.data() + pos);
      pos += 4U;
      return true;
    case 0x0EU:
      if (pos + 8U > data.size()) {
        return false;
      }
      out_val = ReadLe64(data.data() + pos);
      pos += 8U;
      return true;
    default:
      return false;
  }
}

bool ParseDataObject(std::span<const uint8_t> data, size_t& pos, size_t limit);

bool ParsePackage(std::span<const uint8_t> data, size_t& pos, size_t limit,
                  std::vector<std::vector<uint8_t>>& out_elems) {
  if (pos >= limit || data[pos] != 0x12U) {
    return false;
  }
  ++pos;
  const size_t pkg_start = pos;
  size_t total_len = 0U;
  size_t hdr_len = 0U;
  if (!DecodePkgLength(data, pkg_start, total_len, hdr_len) || pkg_start + total_len > limit) {
    return false;
  }
  const size_t pkg_end = pkg_start + total_len;
  pos = pkg_start + hdr_len;
  if (pos >= pkg_end) {
    return false;
  }
  const size_t elem_count = data[pos++];
  out_elems.clear();
  out_elems.reserve(elem_count);
  for (size_t i = 0U; i < elem_count; ++i) {
    const size_t elem_start = pos;
    if (!ParseDataObject(data, pos, pkg_end)) {
      return false;
    }
    out_elems.emplace_back(data.begin() + static_cast<std::ptrdiff_t>(elem_start),
                           data.begin() + static_cast<std::ptrdiff_t>(pos));
  }
  return pos == pkg_end;
}

bool ParseBuffer(std::span<const uint8_t> data, size_t& pos, size_t limit,
                 std::vector<uint8_t>& out_raw) {
  if (pos >= limit || data[pos] != 0x11U) {
    return false;
  }
  ++pos;
  const size_t pkg_start = pos;
  size_t total_len = 0U;
  size_t hdr_len = 0U;
  if (!DecodePkgLength(data, pkg_start, total_len, hdr_len) || pkg_start + total_len > limit) {
    return false;
  }
  const size_t pkg_end = pkg_start + total_len;
  pos = pkg_start + hdr_len;
  uint64_t declared_len = 0ULL;
  if (!DecodeInteger(data, pos, declared_len) || pos + declared_len != pkg_end) {
    return false;
  }
  out_raw.assign(data.begin() + static_cast<std::ptrdiff_t>(pos),
                 data.begin() + static_cast<std::ptrdiff_t>(pkg_end));
  pos = pkg_end;
  return true;
}

bool ParseDataObject(std::span<const uint8_t> data, size_t& pos, size_t limit) {
  if (pos >= limit) {
    return false;
  }
  const uint8_t op = data[pos];
  if (op == 0x12U) {
    std::vector<std::vector<uint8_t>> unused;
    return ParsePackage(data, pos, limit, unused);
  }
  if (op == 0x11U) {
    std::vector<uint8_t> unused;
    return ParseBuffer(data, pos, limit, unused);
  }
  if (op == 0x0DU) {
    ++pos;
    while (pos < limit && data[pos] != 0x00U) {
      ++pos;
    }
    if (pos >= limit) {
      return false;
    }
    ++pos;
    return true;
  }
  uint64_t unused_int = 0ULL;
  return DecodeInteger(data, pos, unused_int) && pos <= limit;
}

bool ParseAmlBlock(std::span<const uint8_t> data, size_t start, size_t end,
                   const std::string& scope_prefix, ParsedAml& out) {
  size_t pos = start;
  while (pos < end) {
    const uint8_t op = data[pos];
    if (op == 0x08U) {  // NameOp
      ++pos;
      std::string rel_name;
      if (!DecodeNameString(data, pos, rel_name)) {
        return false;
      }
      const size_t val_start = pos;
      if (!ParseDataObject(data, pos, end)) {
        return false;
      }
      out.names[JoinAmlPath(scope_prefix, rel_name)].assign(
          data.begin() + static_cast<std::ptrdiff_t>(val_start),
          data.begin() + static_cast<std::ptrdiff_t>(pos));
      continue;
    }

    if (op == 0x10U) {  // ScopeOp
      ++pos;
      const size_t pkg_start = pos;
      size_t total_len = 0U;
      size_t hdr_len = 0U;
      if (!DecodePkgLength(data, pkg_start, total_len, hdr_len) || pkg_start + total_len > end) {
        return false;
      }
      const size_t block_end = pkg_start + total_len;
      pos = pkg_start + hdr_len;
      std::string rel_name;
      if (!DecodeNameString(data, pos, rel_name) || pos > block_end) {
        return false;
      }
      const std::string full_path = JoinAmlPath(scope_prefix, rel_name);
      out.scopes.push_back(full_path);
      if (!ParseAmlBlock(data, pos, block_end, full_path, out)) {
        return false;
      }
      pos = block_end;
      continue;
    }

    if (op == 0x5BU && pos + 1U < end && data[pos + 1U] == 0x82U) {  // DeviceOp
      pos += 2U;
      const size_t pkg_start = pos;
      size_t total_len = 0U;
      size_t hdr_len = 0U;
      if (!DecodePkgLength(data, pkg_start, total_len, hdr_len) || pkg_start + total_len > end) {
        return false;
      }
      const size_t block_end = pkg_start + total_len;
      pos = pkg_start + hdr_len;
      std::string rel_name;
      if (!DecodeNameString(data, pos, rel_name) || pos > block_end) {
        return false;
      }
      const std::string full_path = JoinAmlPath(scope_prefix, rel_name);
      out.devices.push_back(full_path);
      if (!ParseAmlBlock(data, pos, block_end, full_path, out)) {
        return false;
      }
      pos = block_end;
      continue;
    }

    if (op == 0x14U) {  // MethodOp
      ++pos;
      const size_t pkg_start = pos;
      size_t total_len = 0U;
      size_t hdr_len = 0U;
      if (!DecodePkgLength(data, pkg_start, total_len, hdr_len) || pkg_start + total_len > end) {
        return false;
      }
      const size_t block_end = pkg_start + total_len;
      pos = pkg_start + hdr_len;
      std::string rel_name;
      if (!DecodeNameString(data, pos, rel_name) || pos >= block_end) {
        return false;
      }
      const uint8_t flags = data[pos++];
      ParsedMethod method;
      method.flags = flags;
      method.body.assign(data.begin() + static_cast<std::ptrdiff_t>(pos),
                         data.begin() + static_cast<std::ptrdiff_t>(block_end));
      out.methods[JoinAmlPath(scope_prefix, rel_name)] = std::move(method);
      pos = block_end;
      continue;
    }

    return false;
  }
  return pos == end;
}

// =============================================================================
// AcpiBuilderTest — SDT, RSDP, XSDT & AML Encoder Primitives
// =============================================================================

TEST(AcpiBuilderTest, PkgLengthBoundaryEncodings) {
  auto encode = [](size_t payload_len) {
    std::vector<uint8_t> out;
    AmlBuilder::AppendPkgLength(out, payload_len);
    return out;
  };

  // 1-byte range: payload 0..62 (total 1..63).
  EXPECT_EQ(encode(0U), (std::vector<uint8_t>{0x01U}));
  EXPECT_EQ(encode(62U), (std::vector<uint8_t>{0x3FU}));

  // 2-byte range: payload 63..4093 (total 65..4095).
  EXPECT_EQ(encode(63U), (std::vector<uint8_t>{0x41U, 0x04U}));
  EXPECT_EQ(encode(4093U), (std::vector<uint8_t>{0x4FU, 0xFFU}));

  // 3-byte range: payload 4094..1048572 (total 4097..1048575).
  EXPECT_EQ(encode(4094U), (std::vector<uint8_t>{0x81U, 0x00U, 0x01U}));
  EXPECT_EQ(encode(1'048'572U), (std::vector<uint8_t>{0x8FU, 0xFFU, 0xFFU}));

  // 4-byte range: payload >= 1048573 (total 1048577 = 0x00100001).
  EXPECT_EQ(encode(1'048'573U), (std::vector<uint8_t>{0xC1U, 0x00U, 0x00U, 0x01U}));

  // Verify DecodePkgLength round-trips every boundary value with bits [5:4] == 0.
  for (size_t payload : {0U, 1U, 62U, 63U, 255U, 4093U, 4094U, 1'048'572U, 1'048'573U}) {
    const std::vector<uint8_t> enc = encode(payload);
    size_t total = 0U;
    size_t hdr_len = 0U;
    ASSERT_TRUE(DecodePkgLength(enc, 0U, total, hdr_len));
    EXPECT_EQ(hdr_len, enc.size());
    EXPECT_EQ(total, payload + enc.size());
  }
}

TEST(AcpiBuilderTest, NameStringIntegerStringAndEisaId) {
  EXPECT_EQ(AmlBuilder::EncodeNameString(""), (std::vector<uint8_t>{0x00U}));
  EXPECT_EQ(AmlBuilder::EncodeNameString("\\"), (std::vector<uint8_t>{0x5CU, 0x00U}));
  EXPECT_EQ(AmlBuilder::EncodeNameString("PCI0"), (std::vector<uint8_t>{'P', 'C', 'I', '0'}));
  EXPECT_EQ(AmlBuilder::EncodeNameString("\\_S5"),
            (std::vector<uint8_t>{0x5CU, '_', 'S', '5', '_'}));
  EXPECT_EQ(AmlBuilder::EncodeNameString("\\_SB.PCI0"),
            (std::vector<uint8_t>{0x5CU, 0x2EU, '_', 'S', 'B', '_', 'P', 'C', 'I', '0'}));
  EXPECT_EQ(AmlBuilder::EncodeNameString("\\_SB.PCI0.COM1"),
            (std::vector<uint8_t>{0x5CU, 0x2FU, 0x03U, '_', 'S', 'B', '_', 'P', 'C', 'I', '0', 'C',
                                  'O', 'M', '1'}));

  EXPECT_EQ(AmlBuilder::EncodeInteger(0ULL), (std::vector<uint8_t>{0x00U}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(1ULL), (std::vector<uint8_t>{0x01U}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(2ULL), (std::vector<uint8_t>{0x0AU, 0x02U}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(0xFFULL), (std::vector<uint8_t>{0x0AU, 0xFFU}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(0x100ULL), (std::vector<uint8_t>{0x0BU, 0x00U, 0x01U}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(0xFFFFULL), (std::vector<uint8_t>{0x0BU, 0xFFU, 0xFFU}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(0x1'0000ULL),
            (std::vector<uint8_t>{0x0CU, 0x00U, 0x00U, 0x01U, 0x00U}));
  EXPECT_EQ(AmlBuilder::EncodeInteger(0x1'0000'0000ULL),
            (std::vector<uint8_t>{0x0EU, 0x00U, 0x00U, 0x00U, 0x00U, 0x01U, 0x00U, 0x00U, 0x00U}));

  EXPECT_EQ(AmlBuilder::EncodeString("Q35"), (std::vector<uint8_t>{0x0DU, 'Q', '3', '5', 0x00U}));

  // `"PNP0A08"` -> compressed DWORD `0x080AD041` -> `0C 41 D0 0A 08`.
  const std::vector<uint8_t> pnp0a08 = AmlBuilder::EncodeEisaId("PNP0A08");
  ASSERT_EQ(pnp0a08.size(), 5U);
  EXPECT_EQ(pnp0a08[0], 0x0CU);
  EXPECT_EQ(pnp0a08, (std::vector<uint8_t>{0x0CU, 0x41U, 0xD0U, 0x0AU, 0x08U}));
  EXPECT_EQ(ReadLe32(pnp0a08.data() + 1U), 0x080A'D041U);

  EXPECT_EQ(AmlBuilder::EncodeEisaId("PNP0A03"),
            (std::vector<uint8_t>{0x0CU, 0x41U, 0xD0U, 0x0AU, 0x03U}));
  EXPECT_EQ(AmlBuilder::EncodeEisaId("PNP0501"),
            (std::vector<uint8_t>{0x0CU, 0x41U, 0xD0U, 0x05U, 0x01U}));
  EXPECT_EQ(AmlBuilder::EncodeEisaId("PNP0B00"),
            (std::vector<uint8_t>{0x0CU, 0x41U, 0xD0U, 0x0BU, 0x00U}));

  // Invalid EISA IDs return empty vectors cleanly.
  EXPECT_TRUE(AmlBuilder::EncodeEisaId("PNP0A").empty());
  EXPECT_TRUE(AmlBuilder::EncodeEisaId("pnp0a08").empty());
  EXPECT_TRUE(AmlBuilder::EncodeEisaId("PNP0G08").empty());
}

TEST(AcpiBuilderTest, SdtHeaderFinalizeRsdpV2AndXsdt) {
  std::vector<uint8_t> sdt;
  InitAcpiSdtHeader(sdt, "TEST", 3U, "PRISM", "UNIT", 7U, "PRSM", 2U);
  ASSERT_EQ(sdt.size(), kAcpiSdtHeaderSize);
  AppendAcpiGas(sdt, AcpiGas{kAcpiGasSystemIo, 8U, 0U, kAcpiGasAccessByte, 0x0CF9ULL});
  EXPECT_EQ(sdt.size(), kAcpiSdtHeaderSize + prism::kAcpiGasSize);

  FinalizeAcpiSdt(sdt);
  EXPECT_EQ(ReadAscii(sdt.data(), 4U), "TEST");
  EXPECT_EQ(ReadLe32(sdt.data() + 4U), sdt.size());
  EXPECT_EQ(sdt[8], 3U);
  EXPECT_EQ(ReadAscii(sdt.data() + 10U, 6U), "PRISM ");
  EXPECT_EQ(ReadAscii(sdt.data() + 16U, 8U), "UNIT    ");
  EXPECT_EQ(ReadLe32(sdt.data() + 24U), 7U);
  EXPECT_EQ(ReadAscii(sdt.data() + 28U, 4U), "PRSM");
  EXPECT_EQ(ReadLe32(sdt.data() + 32U), 2U);
  EXPECT_EQ(SumMod256(sdt), 0U);

  // Re-finalizing must be idempotent.
  const std::vector<uint8_t> copy = sdt;
  FinalizeAcpiSdt(sdt);
  EXPECT_EQ(sdt, copy);

  // Too-short buffer must be ignored without writing out of bounds.
  std::vector<uint8_t> tiny = {1U, 2U, 3U};
  FinalizeAcpiSdt(tiny);
  EXPECT_EQ(tiny, (std::vector<uint8_t>{1U, 2U, 3U}));

  // RSDP v2 checksums for both v1 [0..19] and extended [0..35] slices.
  constexpr uint64_t kXsdtAddr = 0x0000'0000'000E'1230ULL;
  const std::vector<uint8_t> rsdp = BuildAcpiRsdpV2("PRISM", kXsdtAddr);
  ASSERT_EQ(rsdp.size(), kAcpiRsdpV2Size);
  EXPECT_EQ(ReadAscii(rsdp.data(), 8U), "RSD PTR ");
  EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp.data(), kAcpiRsdpV1Size)), 0U);
  EXPECT_EQ(ReadAscii(rsdp.data() + 9U, 6U), "PRISM ");
  EXPECT_EQ(rsdp[15], 2U);
  EXPECT_EQ(ReadLe32(rsdp.data() + 16U), 0U);
  EXPECT_EQ(ReadLe32(rsdp.data() + 20U), kAcpiRsdpV2Size);
  EXPECT_EQ(ReadLe64(rsdp.data() + 24U), kXsdtAddr);
  EXPECT_EQ(SumMod256(rsdp), 0U);
  EXPECT_EQ(rsdp[33], 0U);
  EXPECT_EQ(rsdp[34], 0U);
  EXPECT_EQ(rsdp[35], 0U);
  EXPECT_EQ(ComputeAcpiChecksum(std::span<const uint8_t>(rsdp.data(), 0U)), 0U);

  // XSDT referencing 3 tables.
  const uint64_t addrs[3] = {0xE0100ULL, 0xE0300ULL, 0xE0400ULL};
  const std::vector<uint8_t> xsdt = BuildAcpiXsdt("PRISM", "Q35", addrs);
  ASSERT_EQ(xsdt.size(), kAcpiSdtHeaderSize + 3U * sizeof(uint64_t));
  EXPECT_EQ(ReadAscii(xsdt.data(), 4U), "XSDT");
  EXPECT_EQ(ReadLe32(xsdt.data() + 4U), xsdt.size());
  EXPECT_EQ(SumMod256(xsdt), 0U);
  EXPECT_EQ(ReadLe64(xsdt.data() + 36U), addrs[0]);
  EXPECT_EQ(ReadLe64(xsdt.data() + 44U), addrs[1]);
  EXPECT_EQ(ReadLe64(xsdt.data() + 52U), addrs[2]);
}

TEST(AcpiBuilderTest, ResourceBuilderEndTagAndVarPackage) {
  AmlResourceBuilder res;
  res.AddIoPort(0x03F8U, 0x03F8U, 1U, 8U);
  res.AddIrqNoFlags(4U);
  res.AddExtendedIrq(16U, /*edge_triggered=*/false, /*active_low=*/false);
  res.AddWordBusNumber(0U, 255U);
  res.AddDWordIo(0x0000U, 0x0CF7U);
  res.AddDWordMemory(0xC000'0000U, 0xEFEF'FFFFU, /*cacheable=*/false, /*rw=*/true);
  res.AddQWordMemory(0x1'0000'0000ULL, 0x4'FFFF'FFFFULL, /*cacheable=*/true, /*rw=*/true);

  const std::vector<uint8_t> buf1 = res.Finish();
  const std::vector<uint8_t> buf2 = res.Finish();
  EXPECT_EQ(buf1, buf2);

  size_t pos = 0U;
  std::vector<uint8_t> raw;
  ASSERT_TRUE(ParseBuffer(buf1, pos, buf1.size(), raw));
  EXPECT_EQ(pos, buf1.size());
  // Verify exact descriptor bytes for every ResourceTemplate encoding.
  const std::vector<uint8_t> expected_io = {0x47U, 0x01U, 0xF8U, 0x03U, 0xF8U, 0x03U, 0x01U, 0x08U};
  const std::vector<uint8_t> expected_irq = {0x22U, 0x10U, 0x00U};
  const std::vector<uint8_t> expected_ext_irq = {0x89U, 0x06U, 0x00U, 0x01U, 0x01U,
                                                 0x10U, 0x00U, 0x00U, 0x00U};
  const size_t ext_irq_off = expected_io.size() + expected_irq.size();
  const size_t qword_off = ext_irq_off + expected_ext_irq.size() + 16U + 26U + 26U;
  ASSERT_EQ(raw.size(), qword_off + 46U + 2U);
  EXPECT_EQ(std::vector<uint8_t>(raw.begin(), raw.begin() + 8), expected_io);
  EXPECT_EQ(std::vector<uint8_t>(raw.begin() + 8, raw.begin() + 11), expected_irq);
  EXPECT_EQ(std::vector<uint8_t>(raw.begin() + static_cast<std::ptrdiff_t>(ext_irq_off),
                                 raw.begin() + static_cast<std::ptrdiff_t>(ext_irq_off + 9U)),
            expected_ext_irq);
  // QWordMemory (cacheable=true, rw=true -> type-specific flags 0x03).
  EXPECT_EQ(raw[qword_off], 0x8AU);
  EXPECT_EQ(ReadLe16(raw.data() + qword_off + 1U), 43U);
  EXPECT_EQ(raw[qword_off + 3U], 0x00U);  // Memory Range
  EXPECT_EQ(raw[qword_off + 4U], 0x0CU);  // MinFixed | MaxFixed
  EXPECT_EQ(raw[qword_off + 5U], 0x03U);  // Cacheable | ReadWrite
  EXPECT_EQ(ReadLe64(raw.data() + qword_off + 6U), 0ULL);
  EXPECT_EQ(ReadLe64(raw.data() + qword_off + 14U), 0x1'0000'0000ULL);
  EXPECT_EQ(ReadLe64(raw.data() + qword_off + 22U), 0x4'FFFF'FFFFULL);
  EXPECT_EQ(ReadLe64(raw.data() + qword_off + 30U), 0ULL);
  EXPECT_EQ(ReadLe64(raw.data() + qword_off + 38U), 0x4'0000'0000ULL);
  EXPECT_EQ(raw[raw.size() - 2U], 0x79U);  // End Tag
  EXPECT_EQ(raw[raw.size() - 1U], 0x00U);  // Unchecked checksum

  // VarPackageOp (`0x13`) activates cleanly when element count > 255.
  std::vector<std::vector<uint8_t>> many(256U, AmlBuilder::EncodeInteger(0ULL));
  const std::vector<uint8_t> var_pkg = AmlBuilder::EncodePackage(many);
  ASSERT_FALSE(var_pkg.empty());
  EXPECT_EQ(var_pkg[0], 0x13U);
  size_t var_total = 0U;
  size_t var_hdr = 0U;
  ASSERT_TRUE(DecodePkgLength(var_pkg, 1U, var_total, var_hdr));
  EXPECT_EQ(1U + var_total, var_pkg.size());
  size_t vp = 1U + var_hdr;
  uint64_t var_count = 0ULL;
  ASSERT_TRUE(DecodeInteger(var_pkg, vp, var_count));
  EXPECT_EQ(var_count, 256ULL);
  EXPECT_EQ(vp - (1U + var_hdr), 3U);  // WordPrefix (0x0B) + LE16(256)
  EXPECT_EQ(var_pkg.size() - vp, 256U);
  for (size_t i = vp; i < var_pkg.size(); ++i) {
    EXPECT_EQ(var_pkg[i], 0x00U);
  }
}

// =============================================================================
// X86AcpiTest — Q35 Static ACPI Tables & DSDT AML Verification
// =============================================================================

TEST(X86AcpiTest, BuildsValidatedQ35TablesForOneAndFourCpus) {
  for (uint32_t num_cpus : {1U, 4U}) {
    SCOPED_TRACE(::testing::Message() << "num_cpus=" << num_cpus);

    AddressSpace bus(q35_map::kLowDramBase, 2U * 1024U * 1024U);
    X86Q35AcpiConfig cfg;
    cfg.num_cpus = num_cpus;
    cfg.pcie_mmio64_base = q35_map::ComputePcieMmio64Base(0x1'2000'0000ULL);
    EXPECT_EQ(cfg.pcie_mmio64_base, 0x1'4000'0000ULL);

    const auto built = BuildX86Q35AcpiTables(cfg, bus);
    ASSERT_TRUE(built.IsOk()) << built.GetStatus().Message();
    const X86Q35AcpiResult& res = built.Value();

    // Every table is 16-byte aligned and stays inside `[0xE0000, 0x100000)`.
    for (uint64_t addr : {res.rsdp_addr, res.dsdt_addr, res.fadt_addr, res.madt_addr, res.mcfg_addr,
                          res.xsdt_addr}) {
      EXPECT_EQ(addr % 16ULL, 0ULL);
      EXPECT_GE(addr, q35_map::kAcpiBaseAddr);
      EXPECT_LT(addr, q35_map::kAcpiBaseAddr + q35_map::kAcpiSize);
    }
    EXPECT_EQ(res.rsdp_addr, q35_map::kAcpiBaseAddr);
    EXPECT_GT(res.total_bytes, kAcpiRsdpV2Size);
    EXPECT_LE(res.total_bytes, q35_map::kAcpiSize);

    // 1. Validate RSDP v2 -> XSDT.
    const uint8_t* rsdp = bus.DramHostPtr(res.rsdp_addr, kAcpiRsdpV2Size);
    ASSERT_NE(rsdp, nullptr);
    EXPECT_EQ(ReadAscii(rsdp, 8U), "RSD PTR ");
    EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp, kAcpiRsdpV1Size)), 0U);
    EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp, kAcpiRsdpV2Size)), 0U);
    EXPECT_EQ(rsdp[15], 2U);
    EXPECT_EQ(ReadLe32(rsdp + 20U), kAcpiRsdpV2Size);
    EXPECT_EQ(ReadLe64(rsdp + 24U), res.xsdt_addr);

    auto read_sdt = [&](uint64_t addr, const char* expected_sig) -> std::span<const uint8_t> {
      const uint8_t* hdr = bus.DramHostPtr(addr, kAcpiSdtHeaderSize);
      EXPECT_NE(hdr, nullptr);
      if (hdr == nullptr) {
        return {};
      }
      const uint32_t len = ReadLe32(hdr + 4U);
      EXPECT_GE(len, kAcpiSdtHeaderSize);
      const uint8_t* full = bus.DramHostPtr(addr, len);
      EXPECT_NE(full, nullptr);
      if (full == nullptr) {
        return {};
      }
      EXPECT_EQ(ReadAscii(full, 4U), expected_sig);
      EXPECT_EQ(SumMod256(std::span<const uint8_t>(full, len)), 0U);
      return std::span<const uint8_t>(full, len);
    };

    const auto xsdt = read_sdt(res.xsdt_addr, "XSDT");
    ASSERT_EQ(xsdt.size(), kAcpiSdtHeaderSize + 3U * sizeof(uint64_t));
    EXPECT_EQ(ReadLe64(xsdt.data() + 36U), res.fadt_addr);
    EXPECT_EQ(ReadLe64(xsdt.data() + 44U), res.madt_addr);
    EXPECT_EQ(ReadLe64(xsdt.data() + 52U), res.mcfg_addr);

    // 2. Validate FADT v6 (276 B).
    const auto fadt = read_sdt(res.fadt_addr, "FACP");
    ASSERT_EQ(fadt.size(), 276U);
    EXPECT_EQ(fadt[8], 6U);
    EXPECT_EQ(ReadLe32(fadt.data() + 40U), res.dsdt_addr);
    EXPECT_EQ(ReadLe16(fadt.data() + 46U), q35_map::kGsiSci);
    EXPECT_EQ(ReadLe32(fadt.data() + 56U), q35_map::kAcpiPm1aEvt);
    EXPECT_EQ(ReadLe32(fadt.data() + 64U), q35_map::kAcpiPm1aCnt);
    EXPECT_EQ(ReadLe32(fadt.data() + 76U), q35_map::kAcpiPmTmr);
    EXPECT_EQ(fadt[88], 4U);                      // PM1_EVT_LEN
    EXPECT_EQ(fadt[89], 2U);                      // PM1_CNT_LEN
    EXPECT_EQ(fadt[91], 4U);                      // PM_TMR_LEN
    EXPECT_EQ(fadt[108], 0x32U);                  // CENTURY
    EXPECT_EQ(ReadLe16(fadt.data() + 109U), 0U);  // IAPC_BOOT_ARCH
    EXPECT_EQ(ReadLe32(fadt.data() + 112U), 0x0000'0525U);
    // RESET_REG GAS (`SystemIO`, 8-bit, offset 0, byte access, `0x0CF9`).
    EXPECT_EQ(fadt[116], kAcpiGasSystemIo);
    EXPECT_EQ(fadt[117], 8U);
    EXPECT_EQ(fadt[118], 0U);
    EXPECT_EQ(fadt[119], kAcpiGasAccessByte);
    EXPECT_EQ(ReadLe64(fadt.data() + 120U), q35_map::kResetCtrlPort);
    EXPECT_EQ(fadt[128], 0x06U);  // RESET_VALUE
    EXPECT_EQ(fadt[131], 4U);     // FADT minor version 4
    EXPECT_EQ(ReadLe64(fadt.data() + 140U), res.dsdt_addr);
    // X_PM1a_EVT_BLK, X_PM1a_CNT_BLK, X_PM_TMR_BLK.
    EXPECT_EQ(fadt[148], kAcpiGasSystemIo);
    EXPECT_EQ(fadt[151], kAcpiGasAccessWord);
    EXPECT_EQ(ReadLe64(fadt.data() + 152U), q35_map::kAcpiPm1aEvt);
    EXPECT_EQ(fadt[172], kAcpiGasSystemIo);
    EXPECT_EQ(fadt[175], kAcpiGasAccessWord);
    EXPECT_EQ(ReadLe64(fadt.data() + 176U), q35_map::kAcpiPm1aCnt);
    EXPECT_EQ(fadt[208], kAcpiGasSystemIo);
    EXPECT_EQ(fadt[211], kAcpiGasAccessDword);
    EXPECT_EQ(ReadLe64(fadt.data() + 212U), q35_map::kAcpiPmTmr);

    // 3. Validate MADT (`"APIC"`, rev 4, FLAGS=0, N Local APICs, IOAPIC, SCI ISO).
    const auto madt = read_sdt(res.madt_addr, "APIC");
    ASSERT_EQ(madt.size(), 44U + num_cpus * 8U + 12U + 10U);
    EXPECT_EQ(madt[8], 4U);
    EXPECT_EQ(ReadLe32(madt.data() + 36U), q35_map::kLapicBase);
    EXPECT_EQ(ReadLe32(madt.data() + 40U), 0U);  // No legacy dual-8259 PIC

    size_t off = 44U;
    for (uint32_t i = 0U; i < num_cpus; ++i) {
      EXPECT_EQ(madt[off], 0U);
      EXPECT_EQ(madt[off + 1U], 8U);
      EXPECT_EQ(madt[off + 2U], i);
      EXPECT_EQ(madt[off + 3U], i);
      EXPECT_EQ(ReadLe32(madt.data() + off + 4U), 1U);
      off += 8U;
    }
    // Type 1 IOAPIC.
    EXPECT_EQ(madt[off], 1U);
    EXPECT_EQ(madt[off + 1U], 12U);
    EXPECT_EQ(madt[off + 2U], 0U);
    EXPECT_EQ(ReadLe32(madt.data() + off + 4U), q35_map::kIoapicBase);
    EXPECT_EQ(ReadLe32(madt.data() + off + 8U), 0U);
    off += 12U;
    // Type 2 SCI ISO.
    EXPECT_EQ(madt[off], 2U);
    EXPECT_EQ(madt[off + 1U], 10U);
    EXPECT_EQ(madt[off + 2U], 0U);
    EXPECT_EQ(madt[off + 3U], q35_map::kGsiSci);
    EXPECT_EQ(ReadLe32(madt.data() + off + 4U), q35_map::kGsiSci);
    EXPECT_EQ(ReadLe16(madt.data() + off + 8U), 0x000DU);

    // 4. Validate MCFG (60 B, Bus 0..255).
    const auto mcfg = read_sdt(res.mcfg_addr, "MCFG");
    ASSERT_EQ(mcfg.size(), 60U);
    EXPECT_EQ(ReadLe64(mcfg.data() + 44U), cfg.pcie_ecam_base);
    EXPECT_EQ(ReadLe16(mcfg.data() + 52U), 0U);
    EXPECT_EQ(mcfg[54], 0U);
    EXPECT_EQ(mcfg[55], 255U);

    // 5. Recursively parse and verify DSDT AML framing and semantics.
    const auto dsdt = read_sdt(res.dsdt_addr, "DSDT");
    ASSERT_GT(dsdt.size(), kAcpiSdtHeaderSize);
    ParsedAml aml;
    ASSERT_TRUE(ParseAmlBlock(dsdt, kAcpiSdtHeaderSize, dsdt.size(), "", aml));

    // `\_S5_ = Package { 5, 5, 0, 0 }`.
    ASSERT_TRUE(aml.names.contains("\\_S5_"));
    {
      size_t p = 0U;
      std::vector<std::vector<uint8_t>> elems;
      ASSERT_TRUE(ParsePackage(aml.names.at("\\_S5_"), p, aml.names.at("\\_S5_").size(), elems));
      ASSERT_EQ(elems.size(), 4U);
      const uint64_t expected[4] = {5ULL, 5ULL, 0ULL, 0ULL};
      for (size_t i = 0U; i < 4U; ++i) {
        size_t ep = 0U;
        uint64_t v = 0ULL;
        ASSERT_TRUE(DecodeInteger(elems[i], ep, v));
        EXPECT_EQ(v, expected[i]);
      }
    }

    EXPECT_NE(std::find(aml.scopes.begin(), aml.scopes.end(), "\\_SB_"), aml.scopes.end());
    EXPECT_NE(std::find(aml.devices.begin(), aml.devices.end(), "\\_SB_.PCI0"), aml.devices.end());
    EXPECT_NE(std::find(aml.devices.begin(), aml.devices.end(), "\\_SB_.COM1"), aml.devices.end());
    EXPECT_NE(std::find(aml.devices.begin(), aml.devices.end(), "\\_SB_.RTC0"), aml.devices.end());

    // Verify device HID/CID values.
    EXPECT_EQ(aml.names.at("\\_SB_.PCI0._HID"), AmlBuilder::EncodeEisaId("PNP0A08"));
    EXPECT_EQ(aml.names.at("\\_SB_.PCI0._CID"), AmlBuilder::EncodeEisaId("PNP0A03"));
    EXPECT_EQ(aml.names.at("\\_SB_.COM1._HID"), AmlBuilder::EncodeEisaId("PNP0501"));
    EXPECT_EQ(aml.names.at("\\_SB_.RTC0._HID"), AmlBuilder::EncodeEisaId("PNP0B00"));

    // Verify `_OSC` validates PCI Host Bridge UUID & revision 1 before returning `Arg3`.
    ASSERT_TRUE(aml.methods.contains("\\_SB_.PCI0._OSC"));
    EXPECT_EQ(aml.methods.at("\\_SB_.PCI0._OSC").flags, 0x04U);
    {
      const std::vector<uint8_t>& osc = aml.methods.at("\\_SB_.PCI0._OSC").body;
      size_t p = 0U;
      // CreateDWordField(Arg3, Zero, CDW1)
      ASSERT_LE(p + 7U, osc.size());
      EXPECT_EQ(osc[p++], 0x8AU);
      EXPECT_EQ(osc[p++], 0x6BU);
      EXPECT_EQ(osc[p++], 0x00U);
      EXPECT_EQ(ReadAscii(osc.data() + p, 4U), "CDW1");
      p += 4U;

      // Outer If (LEqual(Arg0, ToUUID("33DB4D5B-1FF7-401C-9657-7441C03DD766"))) { ... }
      ASSERT_LT(p, osc.size());
      EXPECT_EQ(osc[p++], 0xA0U);
      size_t if_total = 0U;
      size_t if_hdr = 0U;
      ASSERT_TRUE(DecodePkgLength(osc, p, if_total, if_hdr));
      const size_t if_end = p + if_total;
      ASSERT_LE(if_end, osc.size());
      p += if_hdr;
      ASSERT_LE(p + 2U, if_end);
      EXPECT_EQ(osc[p++], 0x93U);  // LEqual
      EXPECT_EQ(osc[p++], 0x68U);  // Arg0
      std::vector<uint8_t> uuid_bytes;
      ASSERT_TRUE(ParseBuffer(osc, p, if_end, uuid_bytes));
      EXPECT_EQ(uuid_bytes,
                (std::vector<uint8_t>{0x5BU, 0x4DU, 0xDBU, 0x33U, 0xF7U, 0x1FU, 0x1CU, 0x40U, 0x96U,
                                      0x57U, 0x74U, 0x41U, 0xC0U, 0x3DU, 0xD7U, 0x66U}));

      // Inner If (LNotEqual(Arg1, One)) { Or(CDW1, 0x08, CDW1) }
      ASSERT_LT(p, if_end);
      EXPECT_EQ(osc[p++], 0xA0U);
      size_t rev_total = 0U;
      size_t rev_hdr = 0U;
      ASSERT_TRUE(DecodePkgLength(osc, p, rev_total, rev_hdr));
      const size_t rev_end = p + rev_total;
      ASSERT_EQ(rev_end, if_end);
      p += rev_hdr;
      const std::vector<uint8_t> expected_rev_body = {
          0x92U, 0x93U, 0x69U, 0x01U,  // LNot(LEqual(Arg1, One))
          0x7DU, 'C',   'D',   'W',   '1', 0x0AU, 0x08U, 'C', 'D', 'W', '1',  // Or(CDW1, 8, CDW1)
      };
      EXPECT_EQ(std::vector<uint8_t>(osc.begin() + static_cast<std::ptrdiff_t>(p),
                                     osc.begin() + static_cast<std::ptrdiff_t>(rev_end)),
                expected_rev_body);
      p = if_end;

      // Else { Or(CDW1, 0x04, CDW1) }
      ASSERT_LT(p, osc.size());
      EXPECT_EQ(osc[p++], 0xA1U);
      size_t else_total = 0U;
      size_t else_hdr = 0U;
      ASSERT_TRUE(DecodePkgLength(osc, p, else_total, else_hdr));
      const size_t else_end = p + else_total;
      ASSERT_LE(else_end, osc.size());
      p += else_hdr;
      const std::vector<uint8_t> expected_else_body = {
          0x7DU, 'C', 'D', 'W', '1', 0x0AU, 0x04U, 'C', 'D', 'W', '1',  // Or(CDW1, 4, CDW1)
      };
      EXPECT_EQ(std::vector<uint8_t>(osc.begin() + static_cast<std::ptrdiff_t>(p),
                                     osc.begin() + static_cast<std::ptrdiff_t>(else_end)),
                expected_else_body);
      p = else_end;

      // Return(Arg3)
      ASSERT_EQ(p + 2U, osc.size());
      EXPECT_EQ(osc[p], 0xA4U);
      EXPECT_EQ(osc[p + 1U], 0x6BU);
    }

    // Verify `PCI0._PRT` has all 128 Bus 0 entries matching `PciHostBridge` swizzle.
    ASSERT_TRUE(aml.names.contains("\\_SB_.PCI0._PRT"));
    {
      const auto& prt_bytes = aml.names.at("\\_SB_.PCI0._PRT");
      size_t p = 0U;
      std::vector<std::vector<uint8_t>> entries;
      ASSERT_TRUE(ParsePackage(prt_bytes, p, prt_bytes.size(), entries));
      ASSERT_EQ(entries.size(), 128U);
      for (uint32_t slot = 0U; slot < 32U; ++slot) {
        for (uint32_t pin = 0U; pin < 4U; ++pin) {
          const auto& entry_bytes = entries[slot * 4U + pin];
          size_t ep = 0U;
          std::vector<std::vector<uint8_t>> fields;
          ASSERT_TRUE(ParsePackage(entry_bytes, ep, entry_bytes.size(), fields));
          ASSERT_EQ(fields.size(), 4U);

          uint64_t vals[4] = {};
          for (size_t k = 0U; k < 4U; ++k) {
            size_t fp = 0U;
            ASSERT_TRUE(DecodeInteger(fields[k], fp, vals[k]));
          }
          EXPECT_EQ(vals[0], (uint64_t{slot} << 16U) | 0xFFFFULL);
          EXPECT_EQ(vals[1], pin);
          EXPECT_EQ(vals[2], 0ULL);
          EXPECT_EQ(vals[3], q35_map::kGsiPcieBase + ((slot + pin) & 3U));
        }
      }
    }

    // Verify `_CRS` buffers for PCI0, COM1, and RTC0 end with `{0x79, 0x00}` and
    // contain the expected windows/ports/IRQs.
    auto extract_crs = [&](const std::string& path) {
      std::vector<uint8_t> raw;
      EXPECT_TRUE(aml.names.contains(path));
      if (!aml.names.contains(path)) {
        return raw;
      }
      size_t p = 0U;
      EXPECT_TRUE(ParseBuffer(aml.names.at(path), p, aml.names.at(path).size(), raw));
      EXPECT_GE(raw.size(), 2U);
      if (raw.size() >= 2U) {
        EXPECT_EQ(raw[raw.size() - 2U], 0x79U);
        EXPECT_EQ(raw[raw.size() - 1U], 0x00U);
      }
      return raw;
    };

    const std::vector<uint8_t> pci_crs = extract_crs("\\_SB_.PCI0._CRS");
    // WordBusNumber (16) + DWordIo (26) + DWordIo (26) + DWordMem (26) + QWordMem (46) + End (2).
    ASSERT_EQ(pci_crs.size(), 16U + 26U + 26U + 26U + 46U + 2U);
    // WordBusNumber (0..255)
    EXPECT_EQ(pci_crs[0], 0x88U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 1U), 13U);
    EXPECT_EQ(pci_crs[3], 0x02U);
    EXPECT_EQ(pci_crs[4], 0x0CU);
    EXPECT_EQ(pci_crs[5], 0x00U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 6U), 0U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 8U), 0U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 10U), 255U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 12U), 0U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 14U), 256U);
    // DWordIo (0x0000..0x0CF7)
    EXPECT_EQ(pci_crs[16], 0x87U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 16U + 1U), 23U);
    EXPECT_EQ(pci_crs[16U + 3U], 0x01U);
    EXPECT_EQ(pci_crs[16U + 4U], 0x0CU);
    EXPECT_EQ(pci_crs[16U + 5U], 0x03U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 16U + 6U), 0U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 16U + 10U), 0x0000U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 16U + 14U), 0x0CF7U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 16U + 18U), 0U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 16U + 22U), 0x0CF8U);
    // DWordIo (0x0D00..0xFFFF)
    EXPECT_EQ(pci_crs[42], 0x87U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 42U + 1U), 23U);
    EXPECT_EQ(pci_crs[42U + 3U], 0x01U);
    EXPECT_EQ(pci_crs[42U + 4U], 0x0CU);
    EXPECT_EQ(pci_crs[42U + 5U], 0x03U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 42U + 6U), 0U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 42U + 10U), 0x0D00U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 42U + 14U), 0xFFFFU);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 42U + 18U), 0U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 42U + 22U), 0xF300U);
    // DWordMemory (MMIO32, non-cacheable, RW)
    EXPECT_EQ(pci_crs[68], 0x87U);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 68U + 1U), 23U);
    EXPECT_EQ(pci_crs[68U + 3U], 0x00U);
    EXPECT_EQ(pci_crs[68U + 4U], 0x0CU);
    EXPECT_EQ(pci_crs[68U + 5U], 0x01U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 68U + 6U), 0U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 68U + 10U), cfg.pcie_mmio32_base);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 68U + 14U),
              cfg.pcie_mmio32_base + cfg.pcie_mmio32_size - 1ULL);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 68U + 18U), 0U);
    EXPECT_EQ(ReadLe32(pci_crs.data() + 68U + 22U), cfg.pcie_mmio32_size);
    // QWordMemory (MMIO64, non-cacheable, RW)
    EXPECT_EQ(pci_crs[94], 0x8AU);
    EXPECT_EQ(ReadLe16(pci_crs.data() + 94U + 1U), 43U);
    EXPECT_EQ(pci_crs[94U + 3U], 0x00U);
    EXPECT_EQ(pci_crs[94U + 4U], 0x0CU);
    EXPECT_EQ(pci_crs[94U + 5U], 0x01U);
    EXPECT_EQ(ReadLe64(pci_crs.data() + 94U + 6U), 0ULL);
    EXPECT_EQ(ReadLe64(pci_crs.data() + 94U + 14U), cfg.pcie_mmio64_base);
    EXPECT_EQ(ReadLe64(pci_crs.data() + 94U + 22U),
              cfg.pcie_mmio64_base + cfg.pcie_mmio64_size - 1ULL);
    EXPECT_EQ(ReadLe64(pci_crs.data() + 94U + 30U), 0ULL);
    EXPECT_EQ(ReadLe64(pci_crs.data() + 94U + 38U), cfg.pcie_mmio64_size);

    const std::vector<uint8_t> com1_crs = extract_crs("\\_SB_.COM1._CRS");
    ASSERT_EQ(com1_crs.size(), 8U + 3U + 2U);
    EXPECT_EQ(com1_crs[0], 0x47U);
    EXPECT_EQ(com1_crs[1], 0x01U);  // 16-bit decode
    EXPECT_EQ(ReadLe16(com1_crs.data() + 2U), q35_map::kCom1Base);
    EXPECT_EQ(ReadLe16(com1_crs.data() + 4U), q35_map::kCom1Base);
    EXPECT_EQ(com1_crs[6], 1U);  // Alignment
    EXPECT_EQ(com1_crs[7], 8U);  // Length
    EXPECT_EQ(com1_crs[8], 0x22U);
    EXPECT_EQ(ReadLe16(com1_crs.data() + 9U), 1U << q35_map::kGsiCom1);

    const std::vector<uint8_t> rtc0_crs = extract_crs("\\_SB_.RTC0._CRS");
    ASSERT_EQ(rtc0_crs.size(), 8U + 3U + 2U);
    EXPECT_EQ(rtc0_crs[0], 0x47U);
    EXPECT_EQ(rtc0_crs[1], 0x01U);  // 16-bit decode
    EXPECT_EQ(ReadLe16(rtc0_crs.data() + 2U), q35_map::kCmosBase);
    EXPECT_EQ(ReadLe16(rtc0_crs.data() + 4U), q35_map::kCmosBase);
    EXPECT_EQ(rtc0_crs[6], 1U);  // Alignment
    EXPECT_EQ(rtc0_crs[7], 2U);  // Length
    EXPECT_EQ(rtc0_crs[8], 0x22U);
    EXPECT_EQ(ReadLe16(rtc0_crs.data() + 9U), 1U << q35_map::kGsiRtc);

    // `\_SB_.MBRD` (`PNP0C02`) reserves the PCIe ECAM window (`0x86` Memory32Fixed).
    EXPECT_EQ(aml.names.at("\\_SB_.MBRD._HID"), AmlBuilder::EncodeEisaId("PNP0C02"));
    const std::vector<uint8_t> mbrd_crs = extract_crs("\\_SB_.MBRD._CRS");
    ASSERT_EQ(mbrd_crs.size(), 12U + 2U);
    EXPECT_EQ(mbrd_crs[0], 0x86U);
    EXPECT_EQ(ReadLe16(mbrd_crs.data() + 1U), 9U);
    EXPECT_EQ(mbrd_crs[3], 0x01U);  // ReadWrite
    EXPECT_EQ(ReadLe32(mbrd_crs.data() + 4U), cfg.pcie_ecam_base);
    EXPECT_EQ(ReadLe32(mbrd_crs.data() + 8U), q35_map::kPcieEcamSize);
  }
}

TEST(X86AcpiTest, RejectsInvalidConfigAndUnbackedDram) {
  AddressSpace bus(q35_map::kLowDramBase, 2U * 1024U * 1024U);
  X86Q35AcpiConfig cfg;

  cfg.num_cpus = 0U;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg.num_cpus = prism::kMaxCpus + 1U;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg.num_cpus = 1U;
  cfg.pcie_mmio32_size = 0ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg.pcie_mmio32_size = q35_map::kPcieMmio32Size;
  cfg.pcie_mmio64_base = std::numeric_limits<uint64_t>::max() - 0xFFULL;
  cfg.pcie_mmio64_size = 0x200ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  // ECAM overflow and alignment failures.
  cfg = X86Q35AcpiConfig{};
  cfg.pcie_ecam_base = std::numeric_limits<uint64_t>::max() - 0x0FFF'0000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_ecam_base = q35_map::kPcieEcamBase + 0x1000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  // Overlapping MMIO32 / ECAM / MMIO64 / IOAPIC / LAPIC windows.
  cfg = X86Q35AcpiConfig{};
  cfg.pcie_mmio32_base = q35_map::kPcieEcamBase + q35_map::kPcieEcamSize - 0x1000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_mmio32_size = (q35_map::kIoapicBase - q35_map::kPcieMmio32Base) + 0x1000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_mmio32_base = q35_map::kLapicBase;
  cfg.pcie_mmio32_size = 0x2000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_mmio64_base = q35_map::kPcieMmio32Base;
  cfg.pcie_mmio64_size = 0x1000'0000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_mmio64_base = q35_map::kPcieEcamBase;
  cfg.pcie_mmio64_size = 0x1000'0000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_ecam_base = q35_map::kIoapicBase & ~(0x0010'0000ULL - 1ULL);
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  cfg = X86Q35AcpiConfig{};
  cfg.pcie_mmio64_base = q35_map::kLapicBase;
  cfg.pcie_mmio64_size = 0x2000ULL;
  EXPECT_FALSE(BuildX86Q35AcpiTables(cfg, bus).IsOk());

  // DRAM that does not cover `0x000E'0000..0x000F'FFFF` must fail cleanly.
  AddressSpace small_bus(q35_map::kLowDramBase, 0x10000U);
  EXPECT_FALSE(BuildX86Q35AcpiTables(X86Q35AcpiConfig{}, small_bus).IsOk());

  // `ComputePcieMmio64Base` alignment and overflow guards.
  EXPECT_EQ(q35_map::ComputePcieMmio64Base(0ULL), q35_map::kPcieMmio64DefaultBase);
  EXPECT_EQ(q35_map::ComputePcieMmio64Base(0x1'0000'0000ULL), 0x1'0000'0000ULL);
  EXPECT_EQ(q35_map::ComputePcieMmio64Base(0x1'0000'0001ULL), 0x1'4000'0000ULL);
  EXPECT_EQ(q35_map::ComputePcieMmio64Base(std::numeric_limits<uint64_t>::max()),
            q35_map::kPcieMmio64DefaultBase);
}

// =============================================================================
// X86BootLoaderTest — Linux 64-bit bzImage & Bare-Metal EM_X86_64 Boot Loader
// =============================================================================

void WriteLe16(std::vector<uint8_t>& buf, size_t off, uint16_t val) {
  buf[off] = static_cast<uint8_t>(val & 0xFFU);
  buf[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
}

void WriteLe32(std::vector<uint8_t>& buf, size_t off, uint32_t val) {
  buf[off] = static_cast<uint8_t>(val & 0xFFU);
  buf[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
  buf[off + 2U] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
  buf[off + 3U] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
}

void WriteLe64(std::vector<uint8_t>& buf, size_t off, uint64_t val) {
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

std::vector<uint8_t> MakeSyntheticBzImage(const SyntheticBzImageOptions& opt) {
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

std::string WriteSyntheticElf64(const TempDir& dir, const std::string& name, uint16_t machine,
                                uint64_t load_addr, uint64_t entry_addr,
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

E820EntryView ReadE820Entry(const uint8_t* bp, size_t idx) {
  const uint8_t* p = bp + 0x2D0U + (idx * 20U);
  return E820EntryView{
      .addr = ReadLe64(p),
      .size = ReadLe64(p + 8U),
      .type = ReadLe32(p + 16U),
  };
}

TEST(X86BootLoaderTest, LoadsSyntheticBzImageWithInitrdCmdlineAcpiGdtAndPageTables) {
  TempDir dir("bzimage_full");
  constexpr size_t kLowRamSize = 32ULL * 1024ULL * 1024ULL;  // 32 MiB

  SyntheticBzImageOptions opt;
  opt.payload.resize(0x600U);
  for (size_t i = 0U; i < opt.payload.size(); ++i) {
    opt.payload[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
  }
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  std::vector<uint8_t> initrd(5000U);  // Deliberately non-4K-multiple size.
  for (size_t i = 0U; i < initrd.size(); ++i) {
    initrd[i] = static_cast<uint8_t>((i ^ 0xA5U) & 0xFFU);
  }
  const std::string initrd_path = dir.WriteFile("initrd.img", initrd);

  AddressSpace bus(q35_map::kLowDramBase, kLowRamSize);
  // Poison boot PTs, boot_params, kernel tail & cmdline slot so warm-reload zeroing is proven.
  std::memset(bus.DramHostPtr(q35_map::kBootPtBase, q35_map::kBootPtSize), 0xAA,
              q35_map::kBootPtSize);
  std::memset(bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U), 0xBB, 0x1000U);
  std::memset(bus.DramHostPtr(q35_map::kKernelLoadBase, 0x0040'0000U), 0xCC, 0x0040'0000U);
  std::memset(bus.DramHostPtr(q35_map::kCmdlineAddr, q35_map::kCmdlineMaxSize), 0xEE,
              q35_map::kCmdlineMaxSize);

  const std::string cmdline = "console=ttyS0 earlyprintk=serial";
  X86BootLoadRequest req{
      .kernel_path = kernel_path,
      .initrd_path = initrd_path,
      .cmdline = cmdline,
      .num_cpus = 2U,
  };

  const auto loaded = LoadX86BootImages(req, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
  const X86BootLoadResult& res = loaded.Value();

  EXPECT_TRUE(res.is_bzimage);
  EXPECT_EQ(res.kernel_load_addr, q35_map::kKernelLoadBase);
  EXPECT_EQ(res.entry_pc, q35_map::kKernelLoadBase + 0x200ULL);
  EXPECT_EQ(res.boot_params_addr, q35_map::kBootParamsAddr);
  EXPECT_EQ(res.boot_cr3, q35_map::kBootPtBase);
  EXPECT_EQ(res.boot_gdt_base, q35_map::kBootGdtAddr);
  EXPECT_EQ(res.acpi_rsdp_addr, q35_map::kAcpiBaseAddr);

  ASSERT_TRUE(res.initrd_range.has_value());
  const uint64_t expected_initrd_start = (kLowRamSize - initrd.size()) & ~0xFFFULL;
  EXPECT_EQ(res.initrd_range->first, expected_initrd_start);
  EXPECT_EQ(res.initrd_range->second, expected_initrd_start + initrd.size());

  // 1. Verify boot_params offsets, header copy, and E820 table.
  const uint8_t* bp = bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
  ASSERT_NE(bp, nullptr);
  EXPECT_EQ(bp[0x000U], 0U);
  EXPECT_EQ(bp[0x290U], 0U);
  EXPECT_EQ(bp[0x2CFU], 0U);
  EXPECT_EQ(bp[0xFFFU], 0U);
  EXPECT_EQ(ReadLe64(bp + 0x070U), q35_map::kAcpiBaseAddr);
  EXPECT_EQ(ReadLe32(bp + 0x0C0U), 0U);  // ext_ramdisk_image
  EXPECT_EQ(ReadLe32(bp + 0x0C4U), 0U);  // ext_ramdisk_size
  EXPECT_EQ(ReadLe32(bp + 0x0C8U), 0U);  // ext_cmd_line_ptr
  EXPECT_EQ(bp[0x1E8U], 5U);             // e820_entries
  EXPECT_EQ(ReadLe16(bp + 0x206U), opt.version);
  EXPECT_EQ(bp[0x210U], 0xFFU);          // type_of_loader
  EXPECT_EQ(bp[0x211U], 0x41U);          // LOADED_HIGH | KEEP_SEGMENTS
  EXPECT_EQ(ReadLe32(bp + 0x218U), expected_initrd_start);
  EXPECT_EQ(ReadLe32(bp + 0x21CU), initrd.size());
  EXPECT_EQ(ReadLe32(bp + 0x228U), q35_map::kCmdlineAddr);
  EXPECT_EQ(ReadLe64(bp + 0x258U), opt.pref_address);
  EXPECT_EQ(ReadLe32(bp + 0x260U), opt.init_size);

  const E820EntryView e0 = ReadE820Entry(bp, 0U);
  const E820EntryView e1 = ReadE820Entry(bp, 1U);
  const E820EntryView e2 = ReadE820Entry(bp, 2U);
  const E820EntryView e3 = ReadE820Entry(bp, 3U);
  const E820EntryView e4 = ReadE820Entry(bp, 4U);
  EXPECT_EQ(e0.addr, 0x0000'0000ULL);
  EXPECT_EQ(e0.size, 0x0009'FC00ULL);
  EXPECT_EQ(e0.type, 1U);
  EXPECT_EQ(e1.addr, 0x0009'FC00ULL);
  EXPECT_EQ(e1.size, 0x0000'0400ULL);
  EXPECT_EQ(e1.type, 2U);
  EXPECT_EQ(e2.addr, 0x000A'0000ULL);
  EXPECT_EQ(e2.size, 0x0004'0000ULL);
  EXPECT_EQ(e2.type, 2U);
  EXPECT_EQ(e3.addr, q35_map::kAcpiBaseAddr);
  EXPECT_EQ(e3.size, q35_map::kAcpiSize);
  EXPECT_EQ(e3.type, 3U);
  EXPECT_EQ(e4.addr, 0x0010'0000ULL);
  EXPECT_EQ(e4.size, kLowRamSize - 0x0010'0000ULL);
  EXPECT_EQ(e4.type, 1U);

  // 2. Verify payload bytes, zero-filled init_size tail, initrd, and cmdline.
  const uint8_t* kptr = bus.DramHostPtr(q35_map::kKernelLoadBase, opt.init_size);
  ASSERT_NE(kptr, nullptr);
  EXPECT_EQ(std::memcmp(kptr, opt.payload.data(), opt.payload.size()), 0);
  EXPECT_EQ(kptr[opt.payload.size()], 0U);
  EXPECT_EQ(kptr[opt.init_size - 1U], 0U);

  const uint8_t* rptr = bus.DramHostPtr(expected_initrd_start, initrd.size());
  ASSERT_NE(rptr, nullptr);
  EXPECT_EQ(std::memcmp(rptr, initrd.data(), initrd.size()), 0);

  const uint8_t* cptr = bus.DramHostPtr(q35_map::kCmdlineAddr, q35_map::kCmdlineMaxSize);
  ASSERT_NE(cptr, nullptr);
  EXPECT_EQ(ReadAscii(cptr, cmdline.size()), cmdline);
  EXPECT_EQ(cptr[cmdline.size()], 0U);
  EXPECT_EQ(cptr[q35_map::kCmdlineMaxSize - 1U], 0U);

  // 3. Verify ACPI RSDP v2 signature and checksums at `acpi_rsdp_addr`.
  const uint8_t* rsdp = bus.DramHostPtr(res.acpi_rsdp_addr, kAcpiRsdpV2Size);
  ASSERT_NE(rsdp, nullptr);
  EXPECT_EQ(ReadAscii(rsdp, 8U), "RSD PTR ");
  EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp, kAcpiRsdpV1Size)), 0U);
  EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp, kAcpiRsdpV2Size)), 0U);

  // 4. Verify 4-entry 64-bit boot GDT descriptors (`0x00`, `0x08`, `0x10`, `0x18`).
  const uint8_t* gdt = bus.DramHostPtr(q35_map::kBootGdtAddr, 32U);
  ASSERT_NE(gdt, nullptr);
  EXPECT_EQ(ReadLe64(gdt + 0x00U), 0x0000'0000'0000'0000ULL);
  EXPECT_EQ(ReadLe64(gdt + 0x08U), 0x0000'0000'0000'0000ULL);
  EXPECT_EQ(ReadLe64(gdt + 0x10U), 0x00AF'9A00'0000'FFFFULL);
  EXPECT_EQ(ReadLe64(gdt + 0x18U), 0x00CF'9200'0000'FFFFULL);

  // 5. Walk 4-level identity page tables via `WalkX86PageTable`.
  X86SysRegBank sysregs(0U, X86CpuFeatures::X86_64V2(), 2U);
  prism::CpuState cpu{};
  sysregs.ResetToLongMode(cpu, res.entry_pc, res.boot_cr3, res.boot_gdt_base);

  for (uint64_t va : {0x0001'0000ULL, 0x0100'0000ULL, 0xFEE0'0000ULL, 0xFFFF'F000ULL}) {
    const auto walk =
        WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, va, X86AccessType::READ, false);
    EXPECT_TRUE(walk.ok) << "va=0x" << std::hex << va;
    EXPECT_EQ(walk.paddr, va);
    EXPECT_EQ(walk.page_shift, 21U);
    EXPECT_TRUE(walk.writable);
    EXPECT_TRUE(walk.executable);
  }
  const auto unmapped_high = WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags,
                                              0x1'0000'0000ULL, X86AccessType::READ, false);
  EXPECT_FALSE(unmapped_high.ok);
  EXPECT_EQ(unmapped_high.pf_error_code, 0U);
}

TEST(X86BootLoaderTest, SplitHighDramPopulatesE820AndOneGiBPdptLeaves) {
  TempDir dir("bzimage_split_ram");
  SyntheticBzImageOptions opt;
  opt.payload.assign(0x300U, 0x90U);
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  constexpr size_t kLowRamSize = 32ULL * 1024ULL * 1024ULL;
  constexpr size_t kHighSeg1Size = 16ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kHighSeg2Base = 0x1'8000'0000ULL;  // 6 GiB (leaves 5 GiB gap unmapped)
  constexpr size_t kHighSeg2Size = 4ULL * 1024ULL * 1024ULL;

  // Register secondary DRAM segments out of order to verify E820 sorting.
  AddressSpace bus(q35_map::kLowDramBase, kLowRamSize);
  ASSERT_TRUE(bus.AddDramSegment(kHighSeg2Base, kHighSeg2Size).IsOk());
  ASSERT_TRUE(bus.AddDramSegment(q35_map::kHighDramBase, kHighSeg1Size).IsOk());

  X86BootLoadRequest req{
      .kernel_path = kernel_path,
      .pcie_mmio64_base = q35_map::ComputePcieMmio64Base(kHighSeg2Base + kHighSeg2Size),
  };
  const auto loaded = LoadX86BootImages(req, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();

  const uint8_t* bp = bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
  ASSERT_NE(bp, nullptr);
  ASSERT_EQ(bp[0x1E8U], 7U);

  const E820EntryView high1 = ReadE820Entry(bp, 5U);
  EXPECT_EQ(high1.addr, q35_map::kHighDramBase);
  EXPECT_EQ(high1.size, kHighSeg1Size);
  EXPECT_EQ(high1.type, 1U);

  const E820EntryView high2 = ReadE820Entry(bp, 6U);
  EXPECT_EQ(high2.addr, kHighSeg2Base);
  EXPECT_EQ(high2.size, kHighSeg2Size);
  EXPECT_EQ(high2.type, 1U);
  EXPECT_LT(high1.addr, high2.addr);

  X86SysRegBank sysregs(0U, X86CpuFeatures::X86_64V2());
  prism::CpuState cpu{};
  sysregs.ResetToLongMode(cpu, loaded.Value().entry_pc, loaded.Value().boot_cr3,
                          loaded.Value().boot_gdt_base);

  for (uint64_t va : {0x0001'0000ULL, 0x0100'0000ULL, 0xFEE0'0000ULL}) {
    const auto walk =
        WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, va, X86AccessType::READ, false);
    EXPECT_TRUE(walk.ok);
    EXPECT_EQ(walk.paddr, va);
    EXPECT_EQ(walk.page_shift, 21U);
  }
  for (uint64_t va : {0x1'0000'0000ULL, 0x1'00FF'F000ULL, 0x1'8000'0000ULL}) {
    const auto walk =
        WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, va, X86AccessType::READ, false);
    EXPECT_TRUE(walk.ok) << "va=0x" << std::hex << va;
    EXPECT_EQ(walk.paddr, va);
    EXPECT_EQ(walk.page_shift, 30U);
    EXPECT_TRUE(walk.writable);
  }
  const auto gap = WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, 0x1'4000'0000ULL,
                                    X86AccessType::READ, false);
  EXPECT_FALSE(gap.ok);
  EXPECT_EQ(gap.pf_error_code, 0U);
}

TEST(X86BootLoaderTest, HonorsProtocol208NonRelocatableKernelAndInitrdAddrMax) {
  TempDir dir("bzimage_208");
  SyntheticBzImageOptions opt;
  opt.setup_sects = 2U;  // Payload offset = 3 * 512 = 0x600
  opt.jump_rel = 0x4EU;  // Header ends at 0x250 (protocol 2.08)
  opt.version = 0x0208U;
  opt.xloadflags = 0U;   // Absent prior to protocol 2.12
  opt.relocatable_kernel = 0U;
  opt.pref_address = 0x0020'0000ULL;
  opt.initrd_addr_max = 0x01BF'FFFFU;
  opt.init_size = 0U;
  opt.payload.assign(0x400U, 0x5AU);

  const std::string kernel_path = dir.WriteFile("bzImage208", MakeSyntheticBzImage(opt));
  const std::string initrd_path = dir.WriteFile("initrd", std::vector<uint8_t>(0x2000U, 0x77U));

  AddressSpace bus(q35_map::kLowDramBase, 32ULL * 1024ULL * 1024ULL);
  const auto loaded = LoadX86BootImages(
      X86BootLoadRequest{.kernel_path = kernel_path, .initrd_path = initrd_path}, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
  EXPECT_EQ(loaded.Value().kernel_load_addr, q35_map::kKernelLoadBase);
  EXPECT_EQ(loaded.Value().entry_pc, q35_map::kKernelLoadBase + 0x200ULL);
  ASSERT_TRUE(loaded.Value().initrd_range.has_value());
  EXPECT_EQ(loaded.Value().initrd_range->first, 0x01BF'E000ULL);
  EXPECT_EQ(loaded.Value().initrd_range->second, 0x01C0'0000ULL);
}

TEST(X86BootLoaderTest, RejectsInvalidBzImageAndInitrdOverlap) {
  TempDir dir("bzimage_errors");
  AddressSpace bus(q35_map::kLowDramBase, 32ULL * 1024ULL * 1024ULL);

  // Empty kernel_path.
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{}, bus).IsOk());

  // Truncated bzImage.
  const std::string trunc_path = dir.WriteFile("trunc", std::vector<uint8_t>(0x200U, 0U));
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = trunc_path}, bus).IsOk());

  // Invalid boot_flag.
  {
    SyntheticBzImageOptions opt;
    opt.boot_flag = 0x1234U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("bad_flag", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Invalid "HdrS" magic.
  {
    SyntheticBzImageOptions opt;
    opt.magic = 0xDEADBEEFU;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("bad_magic", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Protocol < 2.08.
  {
    SyntheticBzImageOptions opt;
    opt.version = 0x0207U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("old_proto", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Missing LOADED_HIGH.
  {
    SyntheticBzImageOptions opt;
    opt.loadflags = 0U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("not_high", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Missing XLF_KERNEL_64 when protocol >= 2.12.
  {
    SyntheticBzImageOptions opt;
    opt.version = 0x020CU;
    opt.xloadflags = 0U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("not_64bit", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // setup_header truncated before xloadflags when protocol >= 2.12.
  {
    SyntheticBzImageOptions opt;
    opt.version = 0x020CU;
    opt.jump_rel = 0x34U;  // Ends at 0x236 (< 0x238)
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("trunc_xload", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Payload offset >= file size, and payload_size <= startup_64 offset (0x200).
  {
    SyntheticBzImageOptions opt;
    opt.setup_sects = 4U;
    opt.payload.clear();
    const std::string p = dir.WriteFile("no_payload", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }
  {
    SyntheticBzImageOptions opt;
    opt.payload.assign(0x200U, 0x90U);
    const std::string p = dir.WriteFile("exact_200_payload", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }
  {
    SyntheticBzImageOptions opt;
    opt.payload.assign(0x201U, 0x90U);
    const std::string p = dir.WriteFile("min_ok_payload", MakeSyntheticBzImage(opt));
    EXPECT_TRUE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Malformed setup_header end offset < 0x235 must be rejected.
  {
    SyntheticBzImageOptions opt;
    opt.jump_rel = 0x32U;  // Ends at 0x234 (< 0x235)
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("hdr_too_short", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Valid kernel used to verify initrd/cmdline/ACPI rejection paths.
  SyntheticBzImageOptions valid;
  valid.init_size = 0x0080'0000U;  // Reserves [16 MiB, 24 MiB)
  valid.cmdline_size = 16U;
  valid.payload.assign(0x400U, 0x90U);
  const std::string valid_path = dir.WriteFile("valid", MakeSyntheticBzImage(valid));

  // Cmdline exceeding kernel cmdline_size and exceeding Q35 4 KiB slot.
  EXPECT_FALSE(
      LoadX86BootImages(
          X86BootLoadRequest{.kernel_path = valid_path, .cmdline = std::string(17U, 'a')}, bus)
          .IsOk());
  EXPECT_FALSE(
      LoadX86BootImages(X86BootLoadRequest{.kernel_path = valid_path,
                                           .cmdline = std::string(q35_map::kCmdlineMaxSize, 'a')},
                        bus)
          .IsOk());

  // Empty initrd file.
  const std::string empty_initrd = dir.WriteFile("empty_initrd", {});
  EXPECT_FALSE(LoadX86BootImages(
                   X86BootLoadRequest{.kernel_path = valid_path, .initrd_path = empty_initrd}, bus)
                   .IsOk());

  // Initrd overlapping kernel_load_addr + init_size (8 MiB + 4 KiB > 8 MiB free tail).
  const std::string big_initrd =
      dir.WriteFile("big_initrd", std::vector<uint8_t>(0x0080'1000U, 0x11U));
  EXPECT_FALSE(LoadX86BootImages(
                   X86BootLoadRequest{.kernel_path = valid_path, .initrd_path = big_initrd}, bus)
                   .IsOk());

  // Invalid ACPI configuration (num_cpus = 0).
  EXPECT_FALSE(
      LoadX86BootImages(X86BootLoadRequest{.kernel_path = valid_path, .num_cpus = 0U}, bus).IsOk());

  // Non-relocatable kernel overlapping reserved low RAM (< 1 MiB).
  {
    SyntheticBzImageOptions low_k;
    low_k.relocatable_kernel = 0U;
    low_k.pref_address = 0x000E'0000ULL;
    low_k.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("low_pref", MakeSyntheticBzImage(low_k));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Kernel exceeding low DRAM size.
  {
    SyntheticBzImageOptions huge_k;
    huge_k.init_size = 0x0200'0000U;  // 16 MiB + 32 MiB > 32 MiB
    huge_k.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("huge_init", MakeSyntheticBzImage(huge_k));
    const auto res = LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus);
    EXPECT_FALSE(res.IsOk());
    EXPECT_NE(res.GetStatus().Message().find("--ram-mb"), std::string::npos);
  }

  // initrd_addr_max alone triggering overlap even though low DRAM has plenty of free space.
  {
    SyntheticBzImageOptions capped_k;
    capped_k.init_size = 0x0040'0000U;        // [16 MiB, 20 MiB)
    capped_k.initrd_addr_max = 0x014F'FFFFU;  // Ceiling = 21 MiB (only 1 MiB above kernel)
    capped_k.payload.assign(0x300U, 0x90U);
    const std::string p = dir.WriteFile("capped_initrd", MakeSyntheticBzImage(capped_k));
    const std::string rd = dir.WriteFile("rd_2m", std::vector<uint8_t>(0x0020'0000U, 0x33U));
    EXPECT_FALSE(
        LoadX86BootImages(X86BootLoadRequest{.kernel_path = p, .initrd_path = rd}, bus).IsOk());
  }

  // Secondary DRAM segment below 4 GiB must be rejected.
  AddressSpace bad_split(q35_map::kLowDramBase, 2ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bad_split.AddDramSegment(0x8000'0000ULL, 1ULL * 1024ULL * 1024ULL).IsOk());
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = valid_path}, bad_split).IsOk());
}

TEST(X86BootLoaderTest, ClampsLongSetupHeaderAndHandlesRelocatableAlignment) {
  TempDir dir("bzimage_align_clamp");
  AddressSpace bus(q35_map::kLowDramBase, 64ULL * 1024ULL * 1024ULL);  // 64 MiB

  // Oversized setup_header (`0x202 + 0xFE = 0x300 > 0x290`) must clamp at 0x290 so
  // `0x290..0x2CF` remain zero and `e820_table` at `0x2D0` is never overwritten.
  {
    SyntheticBzImageOptions opt;
    opt.jump_rel = 0xFEU;                 // Ends at 0x300
    opt.pref_address = 0x0110'0000ULL;
    opt.kernel_alignment = 0x0040'0000U;  // 4 MiB power-of-two -> rounds to 0x0140'0000
    opt.relocatable_kernel = 1U;
    opt.payload.assign(0x300U, 0x90U);
    std::vector<uint8_t> img = MakeSyntheticBzImage(opt);
    for (size_t off = 0x290U; off < 0x300U; ++off) {
      img[off] = 0xEEU;
    }
    const std::string p = dir.WriteFile("long_hdr", img);
    const auto loaded = LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus);
    ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
    EXPECT_EQ(loaded.Value().kernel_load_addr, 0x0140'0000ULL);
    EXPECT_EQ(loaded.Value().entry_pc, 0x0140'0200ULL);

    const uint8_t* bp = bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
    ASSERT_NE(bp, nullptr);
    for (size_t off = 0x290U; off < 0x2D0U; ++off) {
      EXPECT_EQ(bp[off], 0U) << "off=0x" << std::hex << off;
    }
    EXPECT_EQ(bp[0x1E8U], 5U);
    EXPECT_EQ(ReadE820Entry(bp, 0U).type, 1U);
    EXPECT_EQ(ReadE820Entry(bp, 4U).size, (64ULL * 1024ULL * 1024ULL) - 0x0010'0000ULL);
  }

  // Non-power-of-two `kernel_alignment` falls back to default 2 MiB alignment.
  {
    SyntheticBzImageOptions opt;
    opt.pref_address = 0x0110'0000ULL;
    opt.kernel_alignment = 0x0030'0000U;  // Not a power of two -> fallback to 2 MiB
    opt.relocatable_kernel = 1U;
    opt.payload.assign(0x300U, 0x90U);
    const std::string p = dir.WriteFile("non_pow2_align", MakeSyntheticBzImage(opt));
    const auto loaded = LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus);
    ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
    EXPECT_EQ(loaded.Value().kernel_load_addr, 0x0120'0000ULL);
    EXPECT_EQ(loaded.Value().entry_pc, 0x0120'0200ULL);
  }
}

TEST(X86BootLoaderTest, AutoDetectsValidX86Elf64AndRejectsWrongMachineOrInitrd) {
  TempDir dir("elf64");
  const std::vector<uint8_t> code = {0xF4U, 0x90U, 0x90U, 0x90U};  // HLT; NOP; NOP; NOP
  constexpr uint64_t kLoadAddr = 0x0020'0000ULL;
  const std::string x86_elf =
      WriteSyntheticElf64(dir, "x86.elf", ELFIO::EM_X86_64, kLoadAddr, kLoadAddr, code);
  const std::string rv_elf =
      WriteSyntheticElf64(dir, "rv.elf", ELFIO::EM_RISCV, kLoadAddr, kLoadAddr, code);
  const std::string initrd_path = dir.WriteFile("initrd", std::vector<uint8_t>(64U, 0x42U));

  AddressSpace bus(q35_map::kLowDramBase, 4ULL * 1024ULL * 1024ULL);
  const auto loaded = LoadX86BootImages(X86BootLoadRequest{.kernel_path = x86_elf}, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
  EXPECT_FALSE(loaded.Value().is_bzimage);
  EXPECT_EQ(loaded.Value().entry_pc, kLoadAddr);
  EXPECT_EQ(loaded.Value().kernel_load_addr, kLoadAddr);
  EXPECT_EQ(loaded.Value().boot_params_addr, 0ULL);
  EXPECT_EQ(loaded.Value().boot_cr3, 0ULL);
  EXPECT_EQ(loaded.Value().boot_gdt_base, 0ULL);
  EXPECT_EQ(loaded.Value().acpi_rsdp_addr, 0ULL);
  EXPECT_FALSE(loaded.Value().initrd_range.has_value());

  const uint8_t* loaded_code = bus.DramHostPtr(kLoadAddr, code.size());
  ASSERT_NE(loaded_code, nullptr);
  EXPECT_EQ(std::memcmp(loaded_code, code.data(), code.size()), 0);
  // Low RAM boot_params slot must remain untouched for bare-metal ELF64.
  EXPECT_EQ(*bus.DramHostPtr(q35_map::kBootParamsAddr + 0x210U, 1U), 0U);

  // Initrd is rejected for bare-metal ELF64.
  EXPECT_FALSE(
      LoadX86BootImages(X86BootLoadRequest{.kernel_path = x86_elf, .initrd_path = initrd_path}, bus)
          .IsOk());

  // Non-EM_X86_64 ELF64 is rejected.
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = rv_elf}, bus).IsOk());
}

// =============================================================================
// X86Q35MachineTest — Full-Machine End-to-End Q35 Integration Tests
// =============================================================================

namespace {

using prism::Machine;
using prism::MachineConfig;
using prism::X86Gpr;
using prism::test_asm::X86Asm;

constexpr uint64_t kTestResultAddr = 0x0003'0000ULL;
constexpr uint64_t kTestIdtrAddr = 0x0003'0100ULL;
constexpr uint64_t kTestIdtBase = 0x0003'1000ULL;
constexpr uint64_t kTestPayloadStartupOff = 0x0200ULL;
constexpr uint64_t kTestStartup64Addr = q35_map::kKernelLoadBase + kTestPayloadStartupOff;
constexpr uint8_t kTestCom1Vec = 0x24U;
constexpr uint8_t kTestTimerVec = 0x40U;
constexpr uint64_t kTestStageDone = 0xCAFE'BABE'1234'5678ULL;

std::vector<MachineConfig::ExecMode> ActiveX86ExecModes() {
  std::vector<MachineConfig::ExecMode> modes = {MachineConfig::ExecMode::IR_INTERP};
  if (prism::HostHasJitBackend()) {
    modes.push_back(MachineConfig::ExecMode::JIT);
  }
  return modes;
}

const char* ExecModeName(MachineConfig::ExecMode mode) {
  return (mode == MachineConfig::ExecMode::JIT) ? "jit" : "ir-interp";
}

void EmitWriteIdtGate64(X86Asm& a, uint8_t vec, uint64_t handler_addr) {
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
void EmitLidtRax(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x18U);
}

// Builds the synthetic 64-bit `bzImage` payload verifying ACPI, IDT/IOAPIC/COM1
// RX IRQ, CMOS RTC, `PM_TMR`, LAPIC TSC-Deadline `HLT` wake, legacy+ECAM PCI
// `00:00.0` ID match, and ACPI S5 poweroff (`OUT 0x604, 0x3400`).
std::vector<uint8_t> BuildEndToEndQ35Payload() {
  // Emit a first pass to measure exact ISR offsets relative to `startup_64`.
  auto build_pass = [](uint64_t com1_isr_addr, uint64_t timer_isr_addr, size_t& out_com1_off,
                       size_t& out_timer_off) {
    X86Asm a;
    const auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
      const int8_t rel =
          static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
      const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
    };

    a.Cli();
    a.MovRegImm64(X86Gpr::R15, kTestResultAddr);
    a.StoreMem(8U, X86Gpr::R15, 0x00, X86Gpr::RSI);

    // 1. Walk `boot_params.acpi_rsdp_addr` -> RSDP -> XSDT -> FADT/MADT/MCFG.
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSI, 0x70);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RAX, 0x00).StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RBX, X86Gpr::RAX, 24);
    a.LoadMem(4U, X86Gpr::RCX, X86Gpr::RBX, 0).StoreMem(4U, X86Gpr::R15, 0x10, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RBX, 36)
        .LoadMem(4U, X86Gpr::RCX, X86Gpr::RCX, 0)
        .StoreMem(4U, X86Gpr::R15, 0x14, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RBX, 44)
        .LoadMem(4U, X86Gpr::RCX, X86Gpr::RCX, 0)
        .StoreMem(4U, X86Gpr::R15, 0x18, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RBX, 52)
        .LoadMem(4U, X86Gpr::RCX, X86Gpr::RCX, 0)
        .StoreMem(4U, X86Gpr::R15, 0x1C, X86Gpr::RCX);

    // 2. Install minimal 64-bit IDT gates for COM1 (0x24) and LAPIC timer (0x40).
    EmitWriteIdtGate64(a, kTestCom1Vec, com1_isr_addr);
    EmitWriteIdtGate64(a, kTestTimerVec, timer_isr_addr);
    a.MovRegImm64(X86Gpr::RAX, kTestIdtrAddr);
    a.MovRegImm32(X86Gpr::RCX, 0x0FFFU).StoreMem(2U, X86Gpr::RAX, 0, X86Gpr::RCX);
    a.MovRegImm64(X86Gpr::RCX, kTestIdtBase).StoreMem(8U, X86Gpr::RAX, 2, X86Gpr::RCX);
    EmitLidtRax(a);

    // 3. Enable LAPIC (`SVR = 0x1FF`) and program `LVT_TIMER` (TSC-Deadline, vec 0x40).
    a.MovRegImm64(X86Gpr::R14, q35_map::kLapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::R14, 0x0F0, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, (2U << 17U) | kTestTimerVec)
        .StoreMem(4U, X86Gpr::R14, 0x320, X86Gpr::RAX);

    // 4. Route IOAPIC GSI 4 (COM1, edge-triggered, physical dest CPU 0) -> vec 0x24.
    a.MovRegImm64(X86Gpr::R13, q35_map::kIoapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x10U + q35_map::kGsiCom1 * 2U + 1U)
        .StoreMem(4U, X86Gpr::R13, 0x00, X86Gpr::RAX);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::R13, 0x10, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x10U + q35_map::kGsiCom1 * 2U)
        .StoreMem(4U, X86Gpr::R13, 0x00, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, kTestCom1Vec).StoreMem(4U, X86Gpr::R13, 0x10, X86Gpr::RAX);

    // 5. Enable COM1 RX interrupt (`IER = 1`) and emit `"Q35OK\n"` banner.
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base + 1U).MovRegImm32(X86Gpr::RAX, 0x01U).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base);
    for (char ch : std::string_view("Q35OK\n")) {
      a.MovRegImm32(X86Gpr::RAX, static_cast<uint8_t>(ch)).OutDx(1U);
    }

    // 6. Wait in `STI; HLT` until host injects a byte on COM1 and GSI 4 ISR
    // fires. Arm a generous 2 s TSC-Deadline watchdog solely so `SmpCoordinator`
    // keeps headless `--enable-stdin=false` execution live while the host thread
    // posts `PushRxByte('Z')`. Using the canonical Linux `cli; check; jnz; sti;
    // hlt` loop relies on Intel's 1-instruction `STI` interrupt shadow so the
    // COM1 IRQ can never slip between `STI` and `HLT` and stall on the watchdog.
    a.Rdtsc();
    a.ShlImm(8U, X86Gpr::RDX, 32U).Or(8U, X86Gpr::RAX, X86Gpr::RDX);
    a.AddImm(8U, X86Gpr::RAX, 2'000'000'000);  // 2 s at 1,000 MHz TSC
    a.MovRegReg(8U, X86Gpr::RDX, X86Gpr::RAX).ShrImm(8U, X86Gpr::RDX, 32U);
    a.MovRegImm32(X86Gpr::RCX, prism::kX86MsrTscDeadline).Wrmsr();

    const size_t com1_loop = a.Size();
    a.Cli();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x38);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    const size_t com1_jnz = a.Size();
    a.JccRel8(5U, 0);  // JNZ done_com1
    a.Sti();
    a.Hlt();
    a.JmpRel8(static_cast<int8_t>(static_cast<int>(com1_loop) - static_cast<int>(a.Size() + 2U)));
    const size_t com1_done = a.Size();
    patch_rel8(com1_jnz, com1_done);

    // Disarm watchdog and reset `timer_irq_count` before the dedicated timer test.
    a.Cli();
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
        .Xor(4U, X86Gpr::RDX, X86Gpr::RDX)
        .MovRegImm32(X86Gpr::RCX, prism::kX86MsrTscDeadline)
        .Wrmsr();
    a.StoreMem(8U, X86Gpr::R15, 0x48, X86Gpr::RAX);

    // 7. Read CMOS RTC RegD (0x0D) and Century (0x32).
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase).MovRegImm32(X86Gpr::RAX, 0x0DU).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase + 1U).InDx(1U);
    a.MovZx(4U, 1U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::R15, 0x28, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase).MovRegImm32(X86Gpr::RAX, 0x32U).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase + 1U).InDx(1U);
    a.MovZx(4U, 1U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::R15, 0x2C, X86Gpr::RAX);

    // 8. Sample PM_TMR (t1), arm LAPIC TSC-Deadline for +2 ms, wake via `HLT`, sample PM_TMR (t2).
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPmTmr).InDx(4U);
    a.StoreMem(4U, X86Gpr::R15, 0x30, X86Gpr::RAX);

    a.Rdtsc();
    a.ShlImm(8U, X86Gpr::RDX, 32U).Or(8U, X86Gpr::RAX, X86Gpr::RDX);
    a.AddImm(8U, X86Gpr::RAX, 2'000'000);  // 2 ms at 1,000 MHz TSC
    a.MovRegReg(8U, X86Gpr::RDX, X86Gpr::RAX).ShrImm(8U, X86Gpr::RDX, 32U);
    a.MovRegImm32(X86Gpr::RCX, prism::kX86MsrTscDeadline).Wrmsr();

    const size_t tmr_loop = a.Size();
    a.Cli();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x48);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    const size_t tmr_jnz = a.Size();
    a.JccRel8(5U, 0);
    a.Sti();
    a.Hlt();
    a.JmpRel8(static_cast<int8_t>(static_cast<int>(tmr_loop) - static_cast<int>(a.Size() + 2U)));
    const size_t tmr_done = a.Size();
    patch_rel8(tmr_jnz, tmr_done);

    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPmTmr).InDx(4U);
    a.StoreMem(4U, X86Gpr::R15, 0x34, X86Gpr::RAX);

    // 9. Probe PCI 00:00.0 Vendor/Device ID via both `0xCF8`/`0xCFC` and ECAM `0xB000'0000`.
    a.MovRegImm32(X86Gpr::RDX, q35_map::kPciIoBase)
        .MovRegImm32(X86Gpr::RAX, 0x8000'0000U)
        .OutDx(4U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kPciIoBase + 4U).InDx(4U);
    a.StoreMem(4U, X86Gpr::R15, 0x20, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, q35_map::kPcieEcamBase);
    a.LoadMem(4U, X86Gpr::RCX, X86Gpr::RAX, 0).StoreMem(4U, X86Gpr::R15, 0x24, X86Gpr::RCX);

    // 10. Mark completion and trigger ACPI S5 poweroff (`OUT 0x604, 0x3400`).
    a.MovRegImm64(X86Gpr::RAX, kTestStageDone).StoreMem(8U, X86Gpr::R15, 0x50, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
    a.Cli().Hlt().JmpRel8(-3);

    // COM1 RX IRQ handler (vector 0x24).
    out_com1_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RCX).Push(X86Gpr::RDX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, kTestResultAddr);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).InDx(1U);
    a.MovZx(8U, 1U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::RDI, 0x40, X86Gpr::RAX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0x38)
        .AddImm(8U, X86Gpr::RCX, 1)
        .StoreMem(8U, X86Gpr::RDI, 0x38, X86Gpr::RCX);
    a.MovRegImm64(X86Gpr::RCX, q35_map::kLapicBase)
        .Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(4U, X86Gpr::RCX, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RDX).Pop(X86Gpr::RCX).Pop(X86Gpr::RAX).Iretq();

    // LAPIC TSC-Deadline IRQ handler (vector 0x40).
    out_timer_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RCX);
    a.MovRegImm64(X86Gpr::RCX, kTestResultAddr);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RCX, 0x48)
        .AddImm(8U, X86Gpr::RAX, 1)
        .StoreMem(8U, X86Gpr::RCX, 0x48, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RCX, q35_map::kLapicBase)
        .Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(4U, X86Gpr::RCX, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RCX).Pop(X86Gpr::RAX).Iretq();

    return a.Bytes();
  };

  size_t com1_off = 0U;
  size_t timer_off = 0U;
  (void)build_pass(kTestStartup64Addr, kTestStartup64Addr, com1_off, timer_off);

  size_t com1_off2 = 0U;
  size_t timer_off2 = 0U;
  std::vector<uint8_t> code = build_pass(kTestStartup64Addr + com1_off,
                                         kTestStartup64Addr + timer_off, com1_off2, timer_off2);
  EXPECT_EQ(com1_off, com1_off2);
  EXPECT_EQ(timer_off, timer_off2);

  std::vector<uint8_t> payload(static_cast<size_t>(kTestPayloadStartupOff) + code.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  return payload;
}

// Builds a synthetic payload for testing `0x0CF9` reset & DRAM reload:
//   - Writes `'B'` to COM1, waits for LSR.DR and reads command byte from `0x3F8`.
//   - `'1'`: dirties `[0x30000] = 0xDEADBEEF`, emits `'R'`, writes `0x06` to `0x0CF9`.
//   - `'2'`: verifies `[0x30000] == 0` (`'C'` clean, `'F'` dirty), emits `'P'`,
//            triggers ACPI S5 poweroff (`OUT 0x604, 0x3400`).
std::vector<uint8_t> BuildRebootTestPayload() {
  X86Asm a;
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // Emit `'B'`.
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'B').OutDx(1U);

  // Poll LSR (`0x3FD`) bit 0 until RX byte arrives.
  const size_t poll_lsr = a.Size();
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base + 5U).InDx(1U);
  a.AndImm(1U, X86Gpr::RAX, 1);
  a.JccRel8(4U, 0);  // JZ poll_lsr
  patch_rel8(a.Size() - 2U, poll_lsr);

  // Read command byte from `0x3F8`.
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).InDx(1U);
  a.CmpImm(1U, X86Gpr::RAX, '1');
  const size_t jne_boot2 = a.Size();
  a.JccRel8(5U, 0);  // JNE boot2

  // Boot 1 path: dirty DRAM sentinel, emit `'R'`, trigger `0x0CF9` reset.
  a.MovRegImm64(X86Gpr::R15, kTestResultAddr);
  a.MovRegImm32(X86Gpr::RCX, 0xDEAD'BEEFU).StoreMem(4U, X86Gpr::R15, 0, X86Gpr::RCX);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'R').OutDx(1U);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kResetCtrlPort).MovRegImm32(X86Gpr::RAX, 0x06U).OutDx(1U);
  a.Cli().Hlt().JmpRel8(-3);

  // Boot 2 path: verify DRAM sentinel was cleared by warm reboot reload.
  const size_t boot2_off = a.Size();
  patch_rel8(jne_boot2, boot2_off);
  a.MovRegImm64(X86Gpr::R15, kTestResultAddr);
  a.LoadMem(4U, X86Gpr::RCX, X86Gpr::R15, 0);
  a.Test(4U, X86Gpr::RCX, X86Gpr::RCX);
  const size_t jnz_dirty = a.Size();
  a.JccRel8(5U, 0);
  a.MovRegImm32(X86Gpr::RAX, 'C');
  const size_t jmp_emit = a.Size();
  a.JmpRel8(0);
  const size_t dirty_off = a.Size();
  patch_rel8(jnz_dirty, dirty_off);
  a.MovRegImm32(X86Gpr::RAX, 'F');
  const size_t emit_off = a.Size();
  patch_rel8(jmp_emit, emit_off);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).OutDx(1U);
  a.MovRegImm32(X86Gpr::RAX, 'P').OutDx(1U);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
  a.Cli().Hlt().JmpRel8(-3);

  const std::vector<uint8_t>& code = a.Bytes();
  std::vector<uint8_t> payload(static_cast<size_t>(kTestPayloadStartupOff) + code.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  return payload;
}

}  // namespace

TEST(X86Q35MachineTest, SyntheticBzImageEndToEndIrAndJit) {
  TempDir dir("q35_e2e");
  SyntheticBzImageOptions opt;
  opt.payload = BuildEndToEndQ35Payload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    SCOPED_TRACE(::testing::Message() << "exec_mode=" << ExecModeName(mode));

    std::mutex out_mu;
    std::condition_variable out_cv;
    std::string serial_out;
    bool banner_seen = false;
    bool done = false;

    MachineConfig cfg{};
    cfg.platform.arch = prism::GuestArch::X86_64;
    cfg.platform.board_kind = prism::BoardKind::Q35;
    cfg.platform.exec_mode = mode;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 1U;
    cfg.boot.kernel_path = kernel_path;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 5'000'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) {
      std::lock_guard<std::mutex> lock(out_mu);
      serial_out.push_back(static_cast<char>(b));
      if (!banner_seen && serial_out.find("Q35OK\n") != std::string::npos) {
        banner_seen = true;
        out_cv.notify_all();
      }
    };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    // Inject one COM1 RX byte from a sibling host thread strictly outside
    // `Uart16550::mu_` to test real cross-thread GSI 4 `HLT` wakeup.
    std::thread rx_injector([&]() {
      std::unique_lock<std::mutex> lock(out_mu);
      out_cv.wait(lock, [&]() { return banner_seen || done; });
      if (!done && machine.PrimaryConsole() != nullptr) {
        lock.unlock();
        machine.PrimaryConsole()->PushRxByte('Z');
      }
    });

    const auto run_res = machine.Run();
    {
      std::lock_guard<std::mutex> lock(out_mu);
      done = true;
    }
    out_cv.notify_all();
    rx_injector.join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(serial_out, "Q35OK\n");

    const uint8_t* res = machine.Bus().DramHostPtr(kTestResultAddr, 0x60U);
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(ReadLe64(res + 0x00U), q35_map::kBootParamsAddr);
    EXPECT_EQ(ReadAscii(res + 0x08U, 8U), "RSD PTR ");
    EXPECT_EQ(ReadAscii(res + 0x10U, 4U), "XSDT");
    EXPECT_EQ(ReadAscii(res + 0x14U, 4U), "FACP");
    EXPECT_EQ(ReadAscii(res + 0x18U, 4U), "APIC");
    EXPECT_EQ(ReadAscii(res + 0x1CU, 4U), "MCFG");

    const uint32_t expected_pci_id =
        static_cast<uint32_t>(prism::PciHostBridge::kRootBridgeVendorId) |
        (static_cast<uint32_t>(prism::PciHostBridge::kRootBridgeDeviceId) << 16U);
    EXPECT_EQ(ReadLe32(res + 0x20U), expected_pci_id);
    EXPECT_EQ(ReadLe32(res + 0x24U), expected_pci_id);

    EXPECT_EQ(ReadLe32(res + 0x28U), 0x80U);                  // CMOS RegD `VRT = 1`
    EXPECT_GE(ReadLe32(res + 0x2CU), 0x20U);                  // CMOS BCD century
    EXPECT_GT(ReadLe32(res + 0x34U), ReadLe32(res + 0x30U));  // PM_TMR advanced

    EXPECT_EQ(ReadLe64(res + 0x38U), 1ULL);
    EXPECT_EQ(ReadLe64(res + 0x40U), static_cast<uint64_t>('Z'));
    EXPECT_EQ(ReadLe64(res + 0x48U), 1ULL);
    EXPECT_EQ(ReadLe64(res + 0x50U), kTestStageDone);
  }
}

TEST(X86Q35MachineTest, ResetPort0Cf9NoRebootAndWarmRebootCycle) {
  TempDir dir("q35_reset");
  SyntheticBzImageOptions opt;
  opt.payload = BuildRebootTestPayload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    for (bool no_reboot : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "exec_mode=" << ExecModeName(mode) << " no_reboot=" << no_reboot);

      std::mutex out_mu;
      std::condition_variable out_cv;
      std::string serial_out;
      int boot_count = 0;
      int injected_count = 0;
      bool done = false;

      MachineConfig cfg{};
      cfg.platform.arch = prism::GuestArch::X86_64;
      cfg.platform.board_kind = prism::BoardKind::Q35;
      cfg.platform.exec_mode = mode;
      cfg.platform.ram_mb = 32U;
      cfg.platform.num_cpus = 1U;
      cfg.platform.no_reboot = no_reboot;
      cfg.boot.kernel_path = kernel_path;
      cfg.runtime.enable_stdin = false;
      cfg.runtime.max_insns = 50'000'000ULL;
      cfg.runtime.uart_tx_callback = [&](uint8_t b) {
        std::lock_guard<std::mutex> lock(out_mu);
        serial_out.push_back(static_cast<char>(b));
        if (b == 'B') {
          ++boot_count;
          out_cv.notify_all();
        }
      };

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      Machine& machine = *machine_res.Value();

      const int target_boots = no_reboot ? 1 : 2;
      std::thread rx_injector([&]() {
        while (injected_count < target_boots) {
          std::unique_lock<std::mutex> lock(out_mu);
          out_cv.wait(lock, [&]() { return boot_count > injected_count || done; });
          if (done) {
            return;
          }
          const uint8_t cmd = (injected_count == 0) ? '1' : '2';
          ++injected_count;
          lock.unlock();
          if (machine.PrimaryConsole() != nullptr) {
            machine.PrimaryConsole()->PushRxByte(cmd);
          }
        }
      });

      const auto run_res = machine.Run();
      {
        std::lock_guard<std::mutex> lock(out_mu);
        done = true;
      }
      out_cv.notify_all();
      rx_injector.join();

      ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
      EXPECT_EQ(run_res.Value(), 0);
      EXPECT_EQ(serial_out, no_reboot ? "BR" : "BRBCP");
    }
  }
}

TEST(X86Q35MachineTest, RejectsInvalidBoardConfigAndSupportsSplitDramAboveTwoGiB) {
  // Reject invalid CPU count, zero RAM, and VirtIO-MMIO transport on Q35.
  {
    prism::PlatformBoardConfig bad{};
    bad.ram_mb = 0U;
    bad.num_cpus = 1U;
    EXPECT_FALSE(prism::X86Q35Board::Create(bad).IsOk());

    bad.ram_mb = 32U;
    bad.num_cpus = 0U;
    EXPECT_FALSE(prism::X86Q35Board::Create(bad).IsOk());

    bad.num_cpus = 1U;
    bad.virtio_transport = prism::VirtioTransportMode::MMIO;
    EXPECT_FALSE(prism::X86Q35Board::Create(bad).IsOk());

    bad.virtio_transport = prism::VirtioTransportMode::PCI;
    bad.ram_mb = 2'000'000U;  // Exceeds 40-bit (1 TiB) guest PA space with PCIe MMIO64
    const auto oob = prism::X86Q35Board::Create(bad);
    EXPECT_FALSE(oob.IsOk());
    EXPECT_EQ(oob.GetStatus().Code(), prism::ErrorCode::OUT_OF_RANGE);
  }

  // `AlignedDramBuffer` uses demand-paged `mmap` outside ASan, so a 2560 MiB
  // board uses ~0 RSS on default/TSan builds. Under ASan it eagerly `memset`s
  // the buffer, so guard the live 2.5 GiB allocation cleanly.
#if !defined(__SANITIZE_ADDRESS__)
  bool asan_enabled = false;
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
  asan_enabled = true;
#endif
#endif
  if (!asan_enabled) {
    TempDir dir("q35_split_dram");
    SyntheticBzImageOptions opt;
    opt.payload.assign(0x300U, 0x90U);
    const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

    prism::PlatformBoardConfig cfg{};
    cfg.arch = prism::GuestArch::X86_64;
    cfg.kind = prism::BoardKind::Q35;
    cfg.ram_mb = 2560U;  // 2 GiB low DRAM + 512 MiB high DRAM above 4 GiB
    cfg.num_cpus = 1U;
    cfg.kernel_path = kernel_path;

    auto board_res = prism::X86Q35Board::Create(cfg);
    ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
    const prism::X86Q35Board& board = *board_res.Value();

    ASSERT_EQ(board.Bus().DramSegmentCount(), 2U);
    EXPECT_EQ(board.Bus().DramSegmentAt(0U).base, q35_map::kLowDramBase);
    EXPECT_EQ(board.Bus().DramSegmentAt(0U).size, q35_map::kLowDramMaxSize);
    EXPECT_EQ(board.Bus().DramSegmentAt(1U).base, q35_map::kHighDramBase);
    EXPECT_EQ(board.Bus().DramSegmentAt(1U).size, 512ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(board.PcieMmio64Base(), 0x1'4000'0000ULL);
    EXPECT_TRUE(board.TimerIsWallClock());
    EXPECT_EQ(board.TimerFreqHz(), q35_map::kTscFreqHz);

    const uint8_t* bp = board.Bus().DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
    ASSERT_NE(bp, nullptr);
    ASSERT_EQ(bp[0x1E8U], 6U);
    const E820EntryView high_entry = ReadE820Entry(bp, 5U);
    EXPECT_EQ(high_entry.addr, q35_map::kHighDramBase);
    EXPECT_EQ(high_entry.size, 512ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(high_entry.type, 1U);
  }
#endif
}

TEST(X86Q35MachineTest, CliHltGatesMaskableTimersAndWakesOnLockFreeNmi) {
  prism::PlatformBoardConfig cfg{};
  cfg.arch = prism::GuestArch::X86_64;
  cfg.kind = prism::BoardKind::Q35;
  cfg.ram_mb = 4U;
  cfg.num_cpus = 1U;

  auto board_res = prism::X86Q35Board::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::X86Q35Board& board = *board_res.Value();

  prism::CpuContext ctx(0U);
  ctx.arch = board.CreateArchCpu(0U, ctx.tlb, {}, /*smp_mode=*/false);
  prism::CpuRuntimeHooks hooks{};
  hooks.bus = &board.Bus();
  ctx.arch->BindRuntimeHooks(ctx, hooks);
  ctx.ResetToBoot(prism::CpuBootParams{}, /*is_warm_reboot=*/false);

  auto* const apic_target = board.Apic().CpuApicTarget(0U);
  ASSERT_NE(apic_target, nullptr);

  // Enable LAPIC and arm a TSC-Deadline timer at tick 500.
  board.Apic().WriteLapic(0U, 0x0F0ULL, 4U, 0x1FFULL);
  board.Apic().WriteLapic(0U, 0x320ULL, 4U, (2ULL << 17U) | 0x40ULL);
  apic_target->WriteTscDeadline(500ULL);
  EXPECT_EQ(board.Apic().TimerDeadline(0U), 500ULL);

  // `STI; HLT` exposes both NMI and maskable wake bits plus the timer deadline.
  uint64_t wake_deadline = 0ULL;
  EXPECT_EQ(ctx.arch->SnapshotWfiWakeMask(wake_deadline),
            prism::kX86WfiWakeNmi | prism::kX86WfiWakeMaskable);
  EXPECT_EQ(wake_deadline, 500ULL);

  // Execute `CLI; HLT`: latched `hlt_if_enabled == false` suppresses timers and
  // maskable wakeups while preserving `kX86WfiWakeNmi`.
  prism::X86Rflags(ctx.cpu) &= ~prism::kX86RflagsIf;
  (void)prism::HelperX86Hlt(&ctx.cpu, 0x1001ULL, 0x1000ULL, 1ULL, 0ULL);
  const uint64_t cli_wake_mask = ctx.arch->SnapshotWfiWakeMask(wake_deadline);
  EXPECT_EQ(cli_wake_mask, prism::kX86WfiWakeNmi);
  EXPECT_EQ(wake_deadline, std::numeric_limits<uint64_t>::max());

  uint64_t next_deadline = 0ULL;
  EXPECT_FALSE(ctx.arch->ComputeNextTimerDeadline(1000ULL, 5ULL, true, next_deadline));
  EXPECT_EQ(next_deadline, std::numeric_limits<uint64_t>::max());

  // Assert a maskable IRQ on GSI 4: must NOT wake `CLI; HLT`.
  board.Apic().WriteIoapic(0x00ULL, 4U, 0x10U + q35_map::kGsiCom1 * 2U + 1U);
  board.Apic().WriteIoapic(0x10ULL, 4U, 0U);
  board.Apic().WriteIoapic(0x00ULL, 4U, 0x10U + q35_map::kGsiCom1 * 2U);
  board.Apic().WriteIoapic(0x10ULL, 4U, 0x24U);
  board.Apic().SetIrq(q35_map::kGsiCom1, true);
  EXPECT_TRUE(board.Apic().HasPendingWake(0U));
  EXPECT_FALSE(board.Apic().HasPendingNmiAtomic(0U));
  EXPECT_FALSE(board.HasPendingWfiIrq(0U, cli_wake_mask, UINT64_MAX));
  EXPECT_TRUE(
      board.HasPendingWfiIrq(0U, prism::kX86WfiWakeNmi | prism::kX86WfiWakeMaskable, UINT64_MAX));

  // Deliver a self-NMI via ICR: lock-free NMI atomic wakes `CLI; HLT`.
  board.Apic().WriteLapic(0U, 0x300ULL, 4U, (4ULL << 8U) | (1ULL << 18U));
  EXPECT_TRUE(board.Apic().HasPendingNmiAtomic(0U));
  EXPECT_TRUE(board.HasPendingWfiIrq(0U, cli_wake_mask, UINT64_MAX));

  // Triple fault clears the wake mask to `0ULL` so even a pending NMI cannot
  // busy-spin a shutdown vCPU in SMP.
  ctx.arch->DeliverPendingTrap(ctx, prism::MakeX86Exception(prism::X86Exception::GP, true, 0U),
                               /*trace_trap=*/false, /*logger=*/nullptr);
  ASSERT_TRUE(static_cast<prism::X86Cpu&>(*ctx.arch).IsTripleFaulted());
  const uint64_t tf_wake_mask = ctx.arch->SnapshotWfiWakeMask(wake_deadline);
  EXPECT_EQ(tf_wake_mask, 0ULL);
  EXPECT_EQ(wake_deadline, std::numeric_limits<uint64_t>::max());
  EXPECT_FALSE(board.HasPendingWfiIrq(0U, tf_wake_mask, UINT64_MAX));

  // Consuming the NMI clears `nmi_pending_atomic_` while maskable IRQ stays gated.
  apic_target->ConsumePendingNmi();
  EXPECT_FALSE(board.Apic().HasPendingNmiAtomic(0U));
  EXPECT_FALSE(board.HasPendingWfiIrq(0U, cli_wake_mask, UINT64_MAX));

  // Resetting devices clears any latched NMI atomic cleanly.
  board.Apic().WriteLapic(0U, 0x300ULL, 4U, (4ULL << 8U) | (1ULL << 18U));
  EXPECT_TRUE(board.Apic().HasPendingNmiAtomic(0U));
  board.ResetDevices();
  EXPECT_FALSE(board.Apic().HasPendingNmiAtomic(0U));
}

namespace {

constexpr uint64_t kSmpTrampolineBase = 0x0000'8000ULL;
constexpr uint64_t kSmpPm32Off = 0x0100ULL;
constexpr uint64_t kSmpLm64Off = 0x0200ULL;
constexpr uint64_t kSmpGdtPtrOff = 0x0300ULL;
constexpr uint64_t kSmpFarPtrOff = 0x0310ULL;
constexpr uint64_t kSmpIdtrOff = 0x0320ULL;
constexpr uint64_t kSmpBlobSize = 0x0400ULL;
constexpr uint64_t kSmpGdtAddr = 0x0000'9000ULL;
constexpr uint64_t kSmpStateAddr = 0x0003'0000ULL;
constexpr uint64_t kSmpIdtAddr = 0x0003'1000ULL;
constexpr uint64_t kSmpApStacksBase = 0x0004'0000ULL;
constexpr uint8_t kSmpIpiVec = 0x50U;
constexpr uint32_t kSmpAtomicsPerCpu = 1000U;

// Layout within `kSmpStateAddr` (`0x30000`):
//   +0x00: online_count (u64, expected 4)
//   +0x08: go_flag (u64, BSP releases all 4 CPUs to contend together)
//   +0x10: shared_counter (u64, expected 4 * kSmpAtomicsPerCpu = 4000)
//   +0x18: done_count (u64, expected 4)
//   +0x20: ap_halted_count (u64, expected 3)
//   +0x28: ipi_ack_count (u64, expected 3)
//   +0x40 + id*8: ap_ipi_seen[id] (u64, expected 1 for ids 1..3)
//   +0x60 + id:   ap_seen[id] (u8, expected 1 for ids 1..3)

std::vector<uint8_t> AssembleApTrampolineBlob(const std::vector<uint8_t>& lm64_code) {
  auto emit_u16 = [](std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFU));
  };
  auto emit_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) {
      v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFU));
    }
  };
  auto emit_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) {
      v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFU));
    }
  };

  std::vector<uint8_t> blob(static_cast<size_t>(kSmpBlobSize), 0U);
  const uint32_t pm32_addr = static_cast<uint32_t>(kSmpTrampolineBase + kSmpPm32Off);
  const uint32_t lm64_addr = static_cast<uint32_t>(kSmpTrampolineBase + kSmpLm64Off);
  const uint32_t far_ptr_addr = static_cast<uint32_t>(kSmpTrampolineBase + kSmpFarPtrOff);

  // 16-bit Real Mode entry (`CS = 0x0800, IP = 0 -> linear 0x8000`).
  std::vector<uint8_t> rm = {
      0xFA, 0xFC,        // cli; cld
      0x0F, 0x09,        // wbinvd
      0x8C, 0xC8,        // mov %cs, %ax
      0x8E, 0xD8,        // mov %ax, %ds
      0x8E, 0xD0,        // mov %ax, %ss
      0xBC, 0x00, 0x0F,  // mov $0x0F00, %sp
      0xBB,              // mov $kSmpGdtPtrOff, %bx
  };
  emit_u16(rm, static_cast<uint16_t>(kSmpGdtPtrOff));
  rm.insert(rm.end(), {
                          0x66,
                          0x0F,
                          0x01,
                          0x17,  // 66 lgdtl (%bx)
                          0x0F,
                          0x01,
                          0xE0,  // smsw %ax
                          0x0C,
                          0x01,  // or $1, %al
                          0x0F,
                          0x01,
                          0xF0,  // lmsw %ax (CR0.PE = 1)
                          0x66,
                          0xEA,  // ljmpl $0x0008, $pm32_addr
                      });
  emit_u32(rm, pm32_addr);
  emit_u16(rm, 0x0008U);
  std::memcpy(blob.data(), rm.data(), rm.size());

  // 32-bit Protected Mode -> IA-32e Compatibility Mode -> 64-bit Long Mode.
  std::vector<uint8_t> pm32 = {
      0x66, 0xB8, 0x18, 0x00,  // mov $0x18, %ax
      0x8E, 0xD8,              // mov %ax, %ds
      0x8E, 0xC0,              // mov %ax, %es
      0x8E, 0xD0,              // mov %ax, %ss
      0xBC,                    // mov $0x0000E000, %esp
  };
  emit_u32(pm32, 0x0000'E000U);
  pm32.insert(pm32.end(), {
                              0x0F,
                              0x20,
                              0xE0,  // mov %cr4, %eax
                              0x0C,
                              0x20,  // or $0x20, %al (PAE)
                              0x0F,
                              0x22,
                              0xE0,  // mov %eax, %cr4
                              0xB8,  // mov $kBootPtBase, %eax (4 GiB identity map)
                          });
  emit_u32(pm32, static_cast<uint32_t>(q35_map::kBootPtBase));
  pm32.insert(pm32.end(), {
                              0x0F, 0x22, 0xD8,              // mov %eax, %cr3
                              0xB9, 0x80, 0x00, 0x00, 0xC0,  // mov $0xC0000080, %ecx
                              0x0F, 0x32,                    // rdmsr
                              0x0D, 0x00, 0x09, 0x00, 0x00,  // or $0x900, %eax (LME | NXE)
                              0x0F, 0x30,                    // wrmsr
                              0x0F, 0x20, 0xC0,              // mov %cr0, %eax
                              0x0D, 0x01, 0x00, 0x00, 0x80,  // or $0x80000001, %eax (PG | PE)
                              0x0F, 0x22, 0xC0,              // mov %eax, %cr0
                              0xFF, 0x2D,                    // ljmpl *far_ptr_addr
                          });
  emit_u32(pm32, far_ptr_addr);
  std::memcpy(blob.data() + kSmpPm32Off, pm32.data(), pm32.size());

  // 64-bit Long Mode AP entry (`CS = 0x10`).
  EXPECT_LE(lm64_code.size(), static_cast<size_t>(kSmpGdtPtrOff - kSmpLm64Off));
  std::memcpy(blob.data() + kSmpLm64Off, lm64_code.data(), lm64_code.size());

  // 6-byte `lgdtl` pseudo-descriptor (`limit = 0x001F, base = kSmpGdtAddr`).
  std::vector<uint8_t> gdt_ptr;
  emit_u16(gdt_ptr, 0x001FU);
  emit_u32(gdt_ptr, static_cast<uint32_t>(kSmpGdtAddr));
  std::memcpy(blob.data() + kSmpGdtPtrOff, gdt_ptr.data(), gdt_ptr.size());

  // 6-byte `m16:32` far pointer targeting `CS = 0x0010, EIP = lm64_addr`.
  std::vector<uint8_t> far_ptr;
  emit_u32(far_ptr, lm64_addr);
  emit_u16(far_ptr, 0x0010U);
  std::memcpy(blob.data() + kSmpFarPtrOff, far_ptr.data(), far_ptr.size());

  // 10-byte 64-bit `IDTR` pseudo-descriptor (`limit = 0x0FFF, base = kSmpIdtAddr`).
  std::vector<uint8_t> idtr;
  emit_u16(idtr, 0x0FFFU);
  emit_u64(idtr, kSmpIdtAddr);
  std::memcpy(blob.data() + kSmpIdtrOff, idtr.data(), idtr.size());

  return blob;
}

std::vector<uint8_t> BuildSmpApTrampolineBlob() {
  // 64-bit Long Mode AP entry (`CS = 0x10`).
  X86Asm lm;
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(lm.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // Read APIC ID (`0xFEE0'0020 >> 24`) into RBX.
  lm.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
  lm.LoadMem(4U, X86Gpr::RBX, X86Gpr::RDI, 0x020);
  lm.ShrImm(4U, X86Gpr::RBX, 24U);

  // Set per-CPU 64-bit stack `RSP = kSmpApStacksBase + (apic_id << 12) + 0xFF0`.
  lm.MovRegReg(4U, X86Gpr::RAX, X86Gpr::RBX);
  lm.ShlImm(8U, X86Gpr::RAX, 12U);
  lm.AddImm(8U, X86Gpr::RAX, static_cast<int32_t>(kSmpApStacksBase + 0xFF0ULL));
  lm.MovRegReg(8U, X86Gpr::RSP, X86Gpr::RAX);

  // Load shared 64-bit IDTR and software-enable LAPIC (`SVR = 0x1FF`).
  lm.MovRegImm64(X86Gpr::RAX, kSmpTrampolineBase + kSmpIdtrOff);
  EmitLidtRax(lm);
  lm.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::RDI, 0x0F0, X86Gpr::RAX);

  // Mark `ap_seen[apic_id] = 1` and increment `online_count`.
  lm.MovRegImm64(X86Gpr::R15, kSmpStateAddr);
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMemSib(1U, X86Gpr::R15, X86Gpr::RBX, 1U, 0x60, X86Gpr::RAX);
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x00, X86Gpr::RAX);

  // Wait until BSP releases `go_flag` (`[0x30008] != 0`).
  const size_t wait_go = lm.Size();
  lm.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x08);
  lm.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
  lm.JccRel8(4U, 0);
  patch_rel8(lm.Size() - 2U, wait_go);

  // Execute `kSmpAtomicsPerCpu` cross-CPU `LOCK XADD` increments on `shared_counter`.
  lm.MovRegImm32(X86Gpr::RCX, kSmpAtomicsPerCpu);
  const size_t xadd_loop = lm.Size();
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x10, X86Gpr::RAX);
  lm.Dec(4U, X86Gpr::RCX);
  lm.JccRel8(5U, 0);
  patch_rel8(lm.Size() - 2U, xadd_loop);

  // Signal completion and announce entry to `STI; HLT` wait loop.
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x18, X86Gpr::RAX);
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x20, X86Gpr::RAX);

  const size_t ipi_wait = lm.Size();
  lm.Cli();
  lm.LoadMemSib(8U, X86Gpr::RAX, X86Gpr::R15, X86Gpr::RBX, 8U, 0x40);
  lm.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
  const size_t jnz_done = lm.Size();
  lm.JccRel8(5U, 0);
  lm.Sti();
  lm.Hlt();
  lm.JmpRel8(static_cast<int8_t>(static_cast<int>(ipi_wait) - static_cast<int>(lm.Size() + 2U)));
  const size_t ipi_done = lm.Size();
  patch_rel8(jnz_done, ipi_done);
  lm.Cli().Hlt().JmpRel8(-3);

  return AssembleApTrampolineBlob(lm.Bytes());
}

std::vector<uint8_t> BuildSmpFourCpuPayload() {
  const std::vector<uint8_t> tramp_blob = BuildSmpApTrampolineBlob();

  auto build_pass = [&](uint64_t ipi_isr_addr, uint64_t tramp_src_addr, size_t& out_ipi_off,
                        size_t& out_tramp_off) {
    X86Asm a;
    auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
      const int8_t rel =
          static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
      const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
    };

    a.Cli().Cld();
    a.MovRegImm64(X86Gpr::R15, kSmpStateAddr);

    // 1. Copy AP trampoline blob (`0x400` bytes) to physical `0x8000`.
    a.MovRegImm64(X86Gpr::RSI, tramp_src_addr);
    a.MovRegImm64(X86Gpr::RDI, kSmpTrampolineBase);
    a.MovRegImm32(X86Gpr::RCX, static_cast<uint32_t>(kSmpBlobSize));
    a.Rep().Movs(1U);

    // 2. Write AP GDT at `kSmpGdtAddr` (`0x08`=code32, `0x10`=code64, `0x18`=data32).
    a.MovRegImm64(X86Gpr::RDI, kSmpGdtAddr);
    a.Xor(8U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00AF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9200'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x18, X86Gpr::RAX);

    // 3. Install IDT64 vector `0x50` gate (selector `0x10`, interrupt gate `0x8E`).
    EmitWriteIdtGate64(a, kSmpIpiVec, ipi_isr_addr);

    // 4. Enable BSP LAPIC (`SVR = 0x1FF`).
    a.MovRegImm64(X86Gpr::R14, q35_map::kLapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::R14, 0x0F0, X86Gpr::RAX);

    // 5. Issue INIT assert + INIT de-assert + SIPI(0x08) + duplicate SIPI(0x08) to APs 1..3.
    for (uint32_t ap = 1U; ap <= 3U; ++ap) {
      a.MovRegImm32(X86Gpr::RAX, ap << 24U).StoreMem(4U, X86Gpr::R14, 0x310, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'4500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'8500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    }

    // 6. Mark BSP online and wait for all 4 CPUs to reach 64-bit Long Mode.
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x00, X86Gpr::RAX);
    const size_t wait_online = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x00);
    a.CmpImm(8U, X86Gpr::RAX, 4);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_online);

    // 7. Release all 4 CPUs for concurrent `LOCK XADD` contention.
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RCX, kSmpAtomicsPerCpu);
    const size_t xadd_loop = a.Size();
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x10, X86Gpr::RAX);
    a.Dec(4U, X86Gpr::RCX);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, xadd_loop);

    // 8. Finish BSP atomics and wait for all 4 CPUs + all 3 APs entering `STI; HLT`.
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x18, X86Gpr::RAX);
    const size_t wait_done = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x18);
    a.CmpImm(8U, X86Gpr::RAX, 4);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_done);

    const size_t wait_halted = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x20);
    a.CmpImm(8U, X86Gpr::RAX, 3);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_halted);

    // Pause briefly so APs settle inside `HLT` before broadcast wake IPI.
    a.MovRegImm32(X86Gpr::RCX, 1000U);
    const size_t pause_loop = a.Size();
    a.EmitByte(0xF3U).EmitByte(0x90U);  // pause
    a.Dec(4U, X86Gpr::RCX);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, pause_loop);

    // 9. Broadcast Fixed IPI (vector 0x50, All Excluding Self) and wait for all 3 acks.
    a.MovRegImm32(X86Gpr::RAX, (3U << 18U) | kSmpIpiVec)
        .StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    const size_t wait_ack = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x28);
    a.CmpImm(8U, X86Gpr::RAX, 3);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_ack);
    // Strict acquire fence on weakly-ordered hosts (ARM64) before reading per-AP flags.
    a.Mfence();

    // 10. Validate all counts & per-AP flags; emit `'A'` on pass, `'F'` on failure.
    std::vector<size_t> fail_jumps;
    auto expect_u64 = [&](int32_t off, int32_t expected) {
      a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, off);
      a.CmpImm(8U, X86Gpr::RAX, expected);
      fail_jumps.push_back(a.Size());
      a.JccRel8(5U, 0);  // JNE fail
    };
    auto expect_u8 = [&](int32_t off, int32_t expected) {
      a.LoadMem(1U, X86Gpr::RAX, X86Gpr::R15, off);
      a.CmpImm(1U, X86Gpr::RAX, expected);
      fail_jumps.push_back(a.Size());
      a.JccRel8(5U, 0);  // JNE fail
    };
    expect_u64(0x00, 4);
    expect_u64(0x10, 4 * static_cast<int32_t>(kSmpAtomicsPerCpu));
    expect_u64(0x18, 4);
    expect_u64(0x28, 3);
    for (int32_t ap = 1; ap <= 3; ++ap) {
      expect_u8(0x60 + ap, 1);
      expect_u64(0x40 + ap * 8, 1);
    }

    a.MovRegImm32(X86Gpr::RAX, 'A');
    const size_t jmp_emit = a.Size();
    a.JmpRel8(0);
    const size_t fail_off = a.Size();
    for (size_t j : fail_jumps) {
      patch_rel8(j, fail_off);
    }
    a.MovRegImm32(X86Gpr::RAX, 'F');
    const size_t emit_off = a.Size();
    patch_rel8(jmp_emit, emit_off);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).OutDx(1U);

    // 11. Wait for host command byte (`'1'` -> 0x0CF9 warm reboot, `'2'` -> S5 poweroff).
    const size_t poll_lsr = a.Size();
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base + 5U).InDx(1U);
    a.AndImm(1U, X86Gpr::RAX, 1);
    a.JccRel8(4U, 0);
    patch_rel8(a.Size() - 2U, poll_lsr);

    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).InDx(1U);
    a.CmpImm(1U, X86Gpr::RAX, '1');
    const size_t jne_poweroff = a.Size();
    a.JccRel8(5U, 0);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'R').OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kResetCtrlPort).MovRegImm32(X86Gpr::RAX, 0x06U).OutDx(1U);
    a.Cli().Hlt().JmpRel8(-3);

    const size_t poweroff_off = a.Size();
    patch_rel8(jne_poweroff, poweroff_off);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'P').OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
    a.Cli().Hlt().JmpRel8(-3);

    // Fixed IPI handler (vector 0x50) shared by APs 1..3.
    out_ipi_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RCX).Push(X86Gpr::RDX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
    a.LoadMem(4U, X86Gpr::RCX, X86Gpr::RDI, 0x020);
    a.ShrImm(4U, X86Gpr::RCX, 24U);
    a.MovRegImm64(X86Gpr::RDX, kSmpStateAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMemSib(8U, X86Gpr::RDX, X86Gpr::RCX, 8U, 0x40, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::RDX, 0x28, X86Gpr::RAX);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RDX).Pop(X86Gpr::RCX).Pop(X86Gpr::RAX).Iretq();

    out_tramp_off = (a.Size() + 15U) & ~size_t{15U};
    return a.Bytes();
  };

  size_t ipi_off = 0U;
  size_t tramp_off = 0U;
  (void)build_pass(kTestStartup64Addr, kTestStartup64Addr, ipi_off, tramp_off);

  size_t ipi_off2 = 0U;
  size_t tramp_off2 = 0U;
  std::vector<uint8_t> code = build_pass(kTestStartup64Addr + ipi_off,
                                         kTestStartup64Addr + tramp_off, ipi_off2, tramp_off2);
  EXPECT_EQ(ipi_off, ipi_off2);
  EXPECT_EQ(tramp_off, tramp_off2);

  std::vector<uint8_t> payload(
      static_cast<size_t>(kTestPayloadStartupOff) + tramp_off + tramp_blob.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  std::memcpy(payload.data() + kTestPayloadStartupOff + tramp_off, tramp_blob.data(),
              tramp_blob.size());
  return payload;
}

}  // namespace

TEST(X86Q35MachineTest, SmpFourCpuInitSipiTrampolineAtomicsIpiAndWarmReboot) {
  TempDir dir("q35_smp4");
  SyntheticBzImageOptions opt;
  opt.payload = BuildSmpFourCpuPayload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    SCOPED_TRACE(::testing::Message() << "exec_mode=" << ExecModeName(mode));

    std::mutex out_mu;
    std::condition_variable out_cv;
    std::string serial_out;
    int boot_count = 0;
    int injected_count = 0;
    bool done = false;

    MachineConfig cfg{};
    cfg.platform.arch = prism::GuestArch::X86_64;
    cfg.platform.board_kind = prism::BoardKind::Q35;
    cfg.platform.exec_mode = mode;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 4U;
    cfg.platform.no_reboot = false;
    cfg.boot.kernel_path = kernel_path;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 50'000'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) {
      std::lock_guard<std::mutex> lock(out_mu);
      serial_out.push_back(static_cast<char>(b));
      if (b == 'A' || b == 'F') {
        ++boot_count;
        out_cv.notify_all();
      }
    };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    std::thread rx_injector([&]() {
      while (injected_count < 2) {
        std::unique_lock<std::mutex> lock(out_mu);
        out_cv.wait(lock, [&]() { return boot_count > injected_count || done; });
        if (done) {
          return;
        }
        const uint8_t cmd = (injected_count == 0) ? '1' : '2';
        ++injected_count;
        lock.unlock();
        if (machine.PrimaryConsole() != nullptr) {
          machine.PrimaryConsole()->PushRxByte(cmd);
        }
      }
    });

    const auto run_res = machine.Run();
    {
      std::lock_guard<std::mutex> lock(out_mu);
      done = true;
    }
    out_cv.notify_all();
    rx_injector.join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    // Boot #1 passes and triggers 0x0CF9 warm reboot ('AR'); Boot #2 passes and powers off ('AP').
    EXPECT_EQ(serial_out, "ARAP");

    const uint8_t* state = machine.Bus().DramHostPtr(kSmpStateAddr, 0x80U);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(ReadLe64(state + 0x00U), 4ULL);
    EXPECT_EQ(ReadLe64(state + 0x10U), 4ULL * kSmpAtomicsPerCpu);
    EXPECT_EQ(ReadLe64(state + 0x18U), 4ULL);
    EXPECT_EQ(ReadLe64(state + 0x20U), 3ULL);
    EXPECT_EQ(ReadLe64(state + 0x28U), 3ULL);
    for (uint32_t ap = 1U; ap <= 3U; ++ap) {
      EXPECT_EQ(state[0x60U + ap], 1U) << "ap=" << ap;
      EXPECT_EQ(ReadLe64(state + 0x40U + ap * 8U), 1ULL) << "ap=" << ap;
    }
  }
}

namespace {

// Minimal headless stubs verifying all 8 VirtIO 1.2 PCIe device classes attach
// to `X86Q35Board` without binding host sockets or audio devices.
class StubNetBackend final : public prism::NetBackend {
 public:
  void SetRxCallback(RxFrameCallback) override {}
  void SendFrame(std::span<const uint8_t>) override {}
  void Reset() override {}
};

class StubDisplaySink final : public prism::DisplaySink {
 public:
  uint32_t PreferredWidth() const noexcept override { return 640U; }
  uint32_t PreferredHeight() const noexcept override { return 480U; }
  void PresentFrame(uint32_t, uint32_t, uint32_t, std::span<const uint8_t>,
                    const prism::DisplayRect&) override {}
  void BlankDisplay() override {}
  void SetKeyboardCallback(InputEventCallback) override {}
  void SetPointerCallback(InputEventCallback) override {}
  void Reset() override {}
};

class StubAudioSink final : public prism::AudioSink {
 public:
  void SetControlCompleteCallback(prism::AudioControlCompleteCallback) override {}
  void SetPcmCompleteCallback(prism::AudioPcmCompleteCallback) override {}
  void Prepare(uint32_t, uint64_t, const prism::AudioStreamParams&) override {}
  void Start(uint32_t, uint64_t) override {}
  void Stop(uint32_t, uint64_t) override {}
  void Release(uint32_t, uint64_t) override {}
  void SubmitPcm(uint32_t, uint64_t, std::vector<uint8_t>) override {}
  void Reset() override {}
};

constexpr uint64_t kVirtioStateAddr = 0x0003'0000ULL;
constexpr uint64_t kVirtioBlkBar0 = 0x1'0000'0000ULL;
constexpr uint64_t kVirtioBlkBar2 = 0x1'0001'0000ULL;
constexpr uint64_t kVirtioRngBar0 = 0x1'0002'0000ULL;
constexpr uint64_t kVirtioRngBar2 = 0x1'0003'0000ULL;

constexpr uint64_t kBlkDescAddr = 0x0005'0000ULL;
constexpr uint64_t kBlkAvailAddr = 0x0005'0100ULL;
constexpr uint64_t kBlkUsedAddr = 0x0005'0200ULL;
constexpr uint64_t kBlkReqAddr = 0x0005'0300ULL;
constexpr uint64_t kBlkDataAddr = 0x0005'0400ULL;
constexpr uint64_t kBlkStatusAddr = 0x0005'0700ULL;

constexpr uint64_t kRngDescAddr = 0x0005'1000ULL;
constexpr uint64_t kRngAvailAddr = 0x0005'1100ULL;
constexpr uint64_t kRngUsedAddr = 0x0005'1200ULL;
constexpr uint64_t kRngDataAddr = 0x0005'1300ULL;

constexpr uint8_t kBlkMsixVec = 0x50U;
constexpr uint8_t kRngMsixVec = 0x51U;
constexpr uint32_t kVirtioFsDaxMb = 4U;
constexpr uint64_t kVirtioFsDaxBytes = uint64_t{kVirtioFsDaxMb} << 20U;
constexpr uint32_t kRngReadBytes = 32U;
constexpr char kBlkSector0Magic[] = "PRISM_Q35_BLK_OK";  // 16 bytes
static_assert(sizeof(kBlkSector0Magic) - 1U == 16U);

// Result layout at `kVirtioStateAddr` (`0x30000`):
//   +0x00: ap_online       +0x08: ap_halted       +0x10: blk_irq_seen
//   +0x18: rng_irq_seen    +0x20: cpu1_done       +0x28: blk_slot
//   +0x30: rng_slot        +0x38: con_slot        +0x40: fs_slot
//   +0x48: snd_slot        +0x50: fs_bar4_lo_mask +0x58: fs_bar4_hi_mask
//   +0x60: blk_used_idx    +0x68: blk_used_len    +0x70: rng_used_idx
//   +0x78: rng_used_len    +0x80: blk_status      +0x88: magic_ok
//   +0x90: devices_mask (bit 0=blk, 1=rng, 2=con, 3=fs, 4=snd)

// Verifies all 8 VirtIO 1.2 PCIe device classes (`blk`, `rng`, `console`, `net`,
// `gpu`, `input` kbd+tablet, `snd`, `fs`+BAR4 DAX) attach to `X86Q35Board` with
// valid 64-bit BARs, MSI-X capabilities, and BAR4 DAX inside MMIO64.
void VerifyAllEightVirtioDevicesOnQ35Board(const std::string& disk_path,
                                           const std::string& share_dir) {
  StubNetBackend stub_net;
  StubDisplaySink stub_display;
  StubAudioSink stub_audio;

  prism::PlatformBoardConfig cfg{};
  cfg.arch = prism::GuestArch::X86_64;
  cfg.kind = prism::BoardKind::Q35;
  cfg.ram_mb = 32U;
  cfg.num_cpus = 2U;
  cfg.disk_path = disk_path;
  cfg.enable_virtio_rng = true;
  cfg.enable_virtio_console = true;
  cfg.net_backend = &stub_net;
  cfg.display_sink = &stub_display;
  cfg.audio_sink = &stub_audio;
  cfg.shares = {prism::ShareConfig{share_dir, "hostshare", false}};
  cfg.virtio_fs_dax_mb = kVirtioFsDaxMb;

  auto board_res = prism::X86Q35Board::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::X86Q35Board& board = *board_res.Value();
  AddressSpace& bus = board.Bus();

  auto ecam_addr = [](uint8_t slot, uint16_t reg) {
    return q35_map::kPcieEcamBase + (static_cast<uint64_t>(slot) << 15U) + reg;
  };
  auto read_cfg = [&](uint8_t slot, uint16_t reg, uint8_t size) {
    uint64_t v = 0ULL;
    EXPECT_TRUE(bus.ReadPhys(ecam_addr(slot, reg), size, v));
    return v;
  };
  auto write_cfg = [&](uint8_t slot, uint16_t reg, uint8_t size, uint64_t val) {
    EXPECT_TRUE(bus.WritePhys(ecam_addr(slot, reg), size, val));
  };

  std::vector<uint16_t> found_dev_ids;
  bool verified_fs_dax = false;
  for (uint8_t slot = 1U; slot <= 15U; ++slot) {
    const uint32_t id = static_cast<uint32_t>(read_cfg(slot, 0x00U, 4U));
    const uint16_t vendor = static_cast<uint16_t>(id & 0xFFFFU);
    if (vendor == 0xFFFFU) {
      continue;
    }
    ASSERT_EQ(vendor, prism::VirtioPciDevice::kVendorIdVirtio) << "slot=" << unsigned(slot);
    const uint16_t dev_id = static_cast<uint16_t>(id >> 16U);
    found_dev_ids.push_back(dev_id);

    // Probe 64-bit BAR0 (16 KiB) and BAR2 (8 KiB).
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 0U, 4U, 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 4U, 4U, 0xFFFF'FFFFULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 0U, 4U), 0xFFFF'C004ULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 4U, 4U), 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 0U, 4U, 0ULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 4U, 4U, 0ULL);

    write_cfg(slot, prism::PciDevice::kCfgBar0 + 8U, 4U, 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 12U, 4U, 0xFFFF'FFFFULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 8U, 4U), 0xFFFF'E004ULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 12U, 4U), 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 8U, 4U, 0ULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 12U, 4U, 0ULL);

    // Walk capability list: expect MSI-X (0x11) targeting BAR2 plus SHM64 on virtio-fs.
    bool saw_msix = false;
    bool saw_shm64 = false;
    uint16_t cap_ptr = static_cast<uint16_t>(read_cfg(slot, prism::PciDevice::kCfgCapPtr, 1U));
    while (cap_ptr != 0U) {
      const uint8_t cap_id = static_cast<uint8_t>(read_cfg(slot, cap_ptr, 1U));
      if (cap_id == prism::PciDevice::kPciCapIdMsix) {
        saw_msix = true;
        EXPECT_EQ(read_cfg(slot, cap_ptr + 4U, 4U),
                  prism::VirtioPciDevice::kMsixTableOffset | prism::VirtioPciDevice::kMsixBarIndex);
        EXPECT_EQ(read_cfg(slot, cap_ptr + 8U, 4U),
                  prism::VirtioPciDevice::kMsixPbaOffset | prism::VirtioPciDevice::kMsixBarIndex);
      } else if (cap_id == prism::VirtioPciDevice::kPciCapIdVendor) {
        const uint8_t cap_len = static_cast<uint8_t>(read_cfg(slot, cap_ptr + 2U, 1U));
        const uint8_t cfg_type = static_cast<uint8_t>(read_cfg(slot, cap_ptr + 3U, 1U));
        if (cfg_type == prism::VirtioPciDevice::kCapTypeSharedMemoryCfg) {
          saw_shm64 = true;
          EXPECT_EQ(cap_len, 24U);
          EXPECT_EQ(read_cfg(slot, cap_ptr + 4U, 1U), prism::VirtioPciDevice::kShmBarIndex);
          const uint64_t shm_len =
              read_cfg(slot, cap_ptr + 12U, 4U) | (read_cfg(slot, cap_ptr + 20U, 4U) << 32U);
          EXPECT_EQ(shm_len, kVirtioFsDaxBytes);
        }
      }
      cap_ptr = static_cast<uint16_t>(read_cfg(slot, cap_ptr + 1U, 1U));
    }
    EXPECT_TRUE(saw_msix) << "dev_id=0x" << std::hex << dev_id;

    if (dev_id == 0x105AU) {
      EXPECT_TRUE(saw_shm64);
      write_cfg(slot, prism::PciDevice::kCfgBar0 + 16U, 4U, 0xFFFF'FFFFULL);
      write_cfg(slot, prism::PciDevice::kCfgBar0 + 20U, 4U, 0xFFFF'FFFFULL);
      const uint32_t bar4_lo =
          static_cast<uint32_t>(read_cfg(slot, prism::PciDevice::kCfgBar0 + 16U, 4U));
      const uint32_t bar4_hi =
          static_cast<uint32_t>(read_cfg(slot, prism::PciDevice::kCfgBar0 + 20U, 4U));
      const uint64_t bar4_mask = (static_cast<uint64_t>(bar4_hi) << 32U) | (bar4_lo & ~0xFULL);
      EXPECT_EQ(bar4_lo & 0xFU,
                prism::PciDevice::kBarFlag64Bit | prism::PciDevice::kBarFlagPrefetchable);
      EXPECT_EQ(~bar4_mask + 1ULL, kVirtioFsDaxBytes);
      EXPECT_GE(board.PcieMmio64Base(), q35_map::kHighDramBase);
      EXPECT_LE(kVirtioFsDaxBytes, q35_map::kPcieMmio64Size);
      verified_fs_dax = true;
    }
  }

  std::sort(found_dev_ids.begin(), found_dev_ids.end());
  const std::vector<uint16_t> expected_ids = {
      0x1041U,  // virtio-net
      0x1042U,  // virtio-blk
      0x1043U,  // virtio-console
      0x1044U,  // virtio-rng
      0x1050U,  // virtio-gpu
      0x1052U,  // virtio-input (keyboard)
      0x1052U,  // virtio-input (tablet)
      0x1059U,  // virtio-snd
      0x105AU,  // virtio-fs (+ BAR4 DAX)
  };
  EXPECT_EQ(found_dev_ids, expected_ids);
  EXPECT_TRUE(verified_fs_dax);
}

std::vector<uint8_t> BuildVirtioApTrampolineBlob() {
  X86Asm lm;
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(lm.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // Set CPU 1 stack, load shared 64-bit IDT, and enable LAPIC (`SVR = 0x1FF`).
  lm.MovRegImm64(X86Gpr::RSP, 0x0004'1FF0ULL);
  lm.MovRegImm64(X86Gpr::RAX, kSmpTrampolineBase + kSmpIdtrOff);
  EmitLidtRax(lm);
  lm.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
  lm.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::RDI, 0x0F0, X86Gpr::RAX);

  // Announce AP online and entering `STI; HLT` loop waiting for `virtio-rng` MSI-X vec 0x51.
  lm.MovRegImm64(X86Gpr::R15, kVirtioStateAddr);
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x00, X86Gpr::RAX);
  lm.Sfence();
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RAX);

  const size_t wait_rng = lm.Size();
  lm.Cli();
  lm.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x18);
  lm.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
  const size_t jnz_woke = lm.Size();
  lm.JccRel8(5U, 0);
  lm.Sti();
  lm.Hlt();
  lm.JmpRel8(static_cast<int8_t>(static_cast<int>(wait_rng) - static_cast<int>(lm.Size() + 2U)));

  patch_rel8(jnz_woke, lm.Size());
  // Read `rng_used.idx` and `rng_used.ring[0].len` from CPU 1 and publish `cpu1_done = 1`.
  lm.MovRegImm64(X86Gpr::RSI, kRngUsedAddr);
  lm.LoadMem(2U, X86Gpr::RAX, X86Gpr::RSI, 2);
  lm.MovZx(8U, 2U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::R15, 0x70, X86Gpr::RAX);
  lm.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 8);
  lm.StoreMem(8U, X86Gpr::R15, 0x78, X86Gpr::RAX);
  lm.Sfence();
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x20, X86Gpr::RAX);
  lm.Cli().Hlt().JmpRel8(-3);

  return AssembleApTrampolineBlob(lm.Bytes());
}

// Emits a minimal VirtIO 1.2 PCIe Modern driver initialization sequence assigning
// BAR0 & BAR2 into MMIO64, enabling Memory + Bus Master + MSI-X, routing queue 0
// MSI-X entry 0 to `lapic_target_addr` / `vector`, and entering `DRIVER_OK`.
void EmitInitVirtioPciQueue0Msix(X86Asm& a, int32_t slot_state_off, uint64_t bar0_addr,
                                 uint64_t bar2_addr, uint32_t lapic_target_addr, uint8_t vector,
                                 uint64_t desc_addr, uint64_t avail_addr, uint64_t used_addr,
                                 std::vector<size_t>& fail_jumps) {
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // RSI = ECAM base `0xB000'0000 + (slot << 15)`.
  a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, slot_state_off);
  a.ShlImm(8U, X86Gpr::RAX, 15U);
  a.MovRegImm64(X86Gpr::RSI, q35_map::kPcieEcamBase).Add(8U, X86Gpr::RSI, X86Gpr::RAX);

  // Program 64-bit BAR0 (`0x10..0x17`) and BAR2 (`0x18..0x1F`) into MMIO64.
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar0_addr & 0xFFFF'FFFFULL))
      .StoreMem(4U, X86Gpr::RSI, 0x10, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar0_addr >> 32U))
      .StoreMem(4U, X86Gpr::RSI, 0x14, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar2_addr & 0xFFFF'FFFFULL))
      .StoreMem(4U, X86Gpr::RSI, 0x18, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar2_addr >> 32U))
      .StoreMem(4U, X86Gpr::RSI, 0x1C, X86Gpr::RAX);

  // Enable PCI `Memory Space | Bus Master` (`0x0006`).
  a.MovRegImm32(X86Gpr::RAX, prism::PciDevice::kCmdMemorySpace | prism::PciDevice::kCmdBusMaster)
      .StoreMem(2U, X86Gpr::RSI, prism::PciDevice::kCfgCommand, X86Gpr::RAX);

  // Walk PCI capability list from `0x34` until `cap_id == 0x11` (MSI-X).
  a.LoadMem(1U, X86Gpr::RCX, X86Gpr::RSI, prism::PciDevice::kCfgCapPtr);
  a.MovZx(4U, 1U, X86Gpr::RCX, X86Gpr::RCX);
  const size_t cap_loop = a.Size();
  a.Test(4U, X86Gpr::RCX, X86Gpr::RCX);
  fail_jumps.push_back(a.Size());
  a.JccRel32(4U, 0);  // JZ fail
  a.LoadMemSib(1U, X86Gpr::RAX, X86Gpr::RSI, X86Gpr::RCX, 1U, 0);
  a.CmpImm(1U, X86Gpr::RAX, prism::PciDevice::kPciCapIdMsix);
  const size_t je_found_msix = a.Size();
  a.JccRel8(4U, 0);  // JE found_msix
  a.LoadMemSib(1U, X86Gpr::RCX, X86Gpr::RSI, X86Gpr::RCX, 1U, 1);
  a.MovZx(4U, 1U, X86Gpr::RCX, X86Gpr::RCX);
  a.JmpRel8(static_cast<int8_t>(static_cast<int>(cap_loop) - static_cast<int>(a.Size() + 2U)));

  patch_rel8(je_found_msix, a.Size());
  // Enable MSI-X (Function Mask = 0, Enable = 1).
  a.MovRegImm32(X86Gpr::RAX, prism::PciDevice::kMsixCtrlEnable)
      .StoreMemSib(2U, X86Gpr::RSI, X86Gpr::RCX, 1U, 2, X86Gpr::RAX);

  // Program BAR2 MSI-X Table entry 0 (`addr_lo`, `addr_hi = 0`, `data = vector`, `ctrl = 0`).
  a.MovRegImm64(X86Gpr::RDI, bar2_addr);
  a.MovRegImm32(X86Gpr::RAX, lapic_target_addr).StoreMem(4U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x04, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, vector).StoreMem(4U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0C, X86Gpr::RAX);

  // Reset & initialize VirtIO 1.2 common_cfg in BAR0.
  a.MovRegImm64(X86Gpr::RDI, bar0_addr);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 0x03U)  // ACKNOWLEDGE | DRIVER
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 1U)     // driver_feature_sel = 1 (VIRTIO_F_VERSION_1)
      .StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeatureSel, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 1U)
      .StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeature, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeatureSel, X86Gpr::RAX);
  a.StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeature, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 0x0BU)  // ACKNOWLEDGE | DRIVER | FEATURES_OK
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, prism::VirtioPciDevice::kMsixNoVector)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonConfigMsixVector, X86Gpr::RAX);

  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueSelect, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 8U)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueSize, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueMsixVector, X86Gpr::RAX);
  a.MovRegImm64(X86Gpr::RAX, desc_addr)
      .StoreMem(8U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueDescLow, X86Gpr::RAX);
  a.MovRegImm64(X86Gpr::RAX, avail_addr)
      .StoreMem(8U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueDriverLow, X86Gpr::RAX);
  a.MovRegImm64(X86Gpr::RAX, used_addr)
      .StoreMem(8U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueDeviceLow, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 1U)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueEnable, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 0x0FU)  // ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
}

std::vector<uint8_t> BuildVirtioPcieMsixPayload() {
  const std::vector<uint8_t> tramp_blob = BuildVirtioApTrampolineBlob();

  auto build_pass = [&](uint64_t blk_isr_addr, uint64_t rng_isr_addr, uint64_t tramp_src_addr,
                        size_t& out_blk_isr_off, size_t& out_rng_isr_off, size_t& out_tramp_off) {
    X86Asm a;
    std::vector<size_t> fail_jumps;
    auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
      const int8_t rel =
          static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
      const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
    };
    auto patch_rel32 = [&](size_t jcc_off, size_t target_off) {
      const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target_off) -
                                               static_cast<int64_t>(jcc_off + 6U));
      a.PatchI32(jcc_off + 2U, rel);
    };

    a.Cli().Cld();
    a.MovRegImm64(X86Gpr::R15, kVirtioStateAddr);

    // 1. Map `[0x1'0000'0000, 0x1'4000'0000)` via 1 GiB leaf `PDPT[4]` (`0x3020`)
    //    so guest accesses 64-bit MMIO64 BAR0/BAR2 directly, and flush TLB.
    a.MovRegImm64(X86Gpr::RAX, q35_map::kBootPtBase + 0x1020ULL);
    a.MovRegImm64(X86Gpr::RCX, 0x1'0000'0083ULL).StoreMem(8U, X86Gpr::RAX, 0, X86Gpr::RCX);
    a.MovFromCr(X86Gpr::RAX, 3U).MovToCr(3U, X86Gpr::RAX);

    // 2. Copy AP trampoline blob to `0x8000` and populate AP GDT at `0x9000`.
    a.MovRegImm64(X86Gpr::RSI, tramp_src_addr);
    a.MovRegImm64(X86Gpr::RDI, kSmpTrampolineBase);
    a.MovRegImm32(X86Gpr::RCX, static_cast<uint32_t>(kSmpBlobSize));
    a.Rep().Movs(1U);

    a.MovRegImm64(X86Gpr::RDI, kSmpGdtAddr);
    a.Xor(8U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00AF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9200'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x18, X86Gpr::RAX);

    // 3. Install IDT64 gates for vectors `0x50` (CPU 0 blk) and `0x51` (CPU 1 rng),
    //    load IDTR on BSP, and enable BSP LAPIC (`SVR = 0x1FF`).
    EmitWriteIdtGate64(a, kBlkMsixVec, blk_isr_addr);
    EmitWriteIdtGate64(a, kRngMsixVec, rng_isr_addr);
    a.MovRegImm64(X86Gpr::RAX, kSmpTrampolineBase + kSmpIdtrOff);
    EmitLidtRax(a);
    a.MovRegImm64(X86Gpr::R14, q35_map::kLapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::R14, 0x0F0, X86Gpr::RAX);

    // 4. Scan ECAM (`0xB000'0000`) Bus 0 slots `1..15` for modern VirtIO devices.
    a.MovRegImm32(X86Gpr::RCX, 1U);
    const size_t scan_loop = a.Size();
    a.MovRegReg(8U, X86Gpr::RAX, X86Gpr::RCX).ShlImm(8U, X86Gpr::RAX, 15U);
    a.MovRegImm64(X86Gpr::RSI, q35_map::kPcieEcamBase).Add(8U, X86Gpr::RSI, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 0);
    a.MovRegReg(4U, X86Gpr::RDX, X86Gpr::RAX).AndImm(4U, X86Gpr::RDX, 0xFFFF);
    a.CmpImm(4U, X86Gpr::RDX, prism::VirtioPciDevice::kVendorIdVirtio);
    const size_t jne_next_slot = a.Size();
    a.JccRel32(5U, 0);
    a.ShrImm(4U, X86Gpr::RAX, 16U);

    auto match_dev = [&](uint32_t dev_id, int32_t slot_off, uint32_t mask_bit) {
      a.CmpImm(4U, X86Gpr::RAX, static_cast<int32_t>(dev_id));
      const size_t jne_skip = a.Size();
      a.JccRel8(5U, 0);
      a.StoreMem(8U, X86Gpr::R15, slot_off, X86Gpr::RCX);
      a.LoadMem(8U, X86Gpr::RDX, X86Gpr::R15, 0x90)
          .OrImm(8U, X86Gpr::RDX, static_cast<int32_t>(mask_bit))
          .StoreMem(8U, X86Gpr::R15, 0x90, X86Gpr::RDX);
      patch_rel8(jne_skip, a.Size());
    };
    match_dev(0x1042U, 0x28, 1U << 0U);  // virtio-blk
    match_dev(0x1044U, 0x30, 1U << 1U);  // virtio-rng
    match_dev(0x1043U, 0x38, 1U << 2U);  // virtio-console
    match_dev(0x105AU, 0x40, 1U << 3U);  // virtio-fs
    match_dev(0x1059U, 0x48, 1U << 4U);  // virtio-snd

    patch_rel32(jne_next_slot, a.Size());
    a.Inc(4U, X86Gpr::RCX);
    a.CmpImm(4U, X86Gpr::RCX, 16);
    a.JccRel32(4U, 0);  // JZ scan_done
    const size_t jz_scan_done = a.Size() - 6U;
    a.JmpRel32(static_cast<int32_t>(static_cast<int64_t>(scan_loop) -
                                    static_cast<int64_t>(a.Size() + 5U)));
    patch_rel32(jz_scan_done, a.Size());

    // Require all 5 attached PCIe devices (`blk`, `rng`, `console`, `fs`, `snd`).
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x90);
    a.CmpImm(8U, X86Gpr::RAX, 0x1F);
    fail_jumps.push_back(a.Size());
    a.JccRel32(5U, 0);

    // 5. Probe `virtio-fs` BAR4 sizing mask (expect 64-bit prefetchable 4 MiB).
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x40).ShlImm(8U, X86Gpr::RAX, 15U);
    a.MovRegImm64(X86Gpr::RSI, q35_map::kPcieEcamBase).Add(8U, X86Gpr::RSI, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0xFFFF'FFFFU);
    a.StoreMem(4U, X86Gpr::RSI, 0x20, X86Gpr::RAX).StoreMem(4U, X86Gpr::RSI, 0x24, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 0x20).StoreMem(8U, X86Gpr::R15, 0x50, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 0x24).StoreMem(8U, X86Gpr::R15, 0x58, X86Gpr::RAX);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX);
    a.StoreMem(4U, X86Gpr::RSI, 0x20, X86Gpr::RAX).StoreMem(4U, X86Gpr::RSI, 0x24, X86Gpr::RAX);

    // 6. Boot CPU 1 via `INIT-SIPI-SIPI` and wait until it enters `STI; HLT`.
    a.MovRegImm32(X86Gpr::RAX, 1U << 24U).StoreMem(4U, X86Gpr::R14, 0x310, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'4500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'8500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);

    const size_t wait_ap_halted = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x08);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    a.JccRel8(4U, 0);
    patch_rel8(a.Size() - 2U, wait_ap_halted);

    // 7. Configure `virtio-blk` in MMIO64 with MSI-X entry 0 -> CPU 0 (`0xFEE0'0000`, 0x50).
    EmitInitVirtioPciQueue0Msix(a, 0x28, kVirtioBlkBar0, kVirtioBlkBar2, 0xFEE0'0000U, kBlkMsixVec,
                                kBlkDescAddr, kBlkAvailAddr, kBlkUsedAddr, fail_jumps);

    // Build `VIRTIO_BLK_T_IN` sector-0 read chain (`hdr -> 512B data -> 1B status`).
    a.MovRegImm64(X86Gpr::RDI, kBlkDescAddr);
    a.MovRegImm64(X86Gpr::RAX, kBlkReqAddr).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 16U).StoreMem(4U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0001'0001U).StoreMem(4U, X86Gpr::RDI, 0x0C, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, kBlkDataAddr).StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 512U).StoreMem(4U, X86Gpr::RDI, 0x18, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0002'0003U).StoreMem(4U, X86Gpr::RDI, 0x1C, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, kBlkStatusAddr).StoreMem(8U, X86Gpr::RDI, 0x20, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(4U, X86Gpr::RDI, 0x28, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'0002U).StoreMem(4U, X86Gpr::RDI, 0x2C, X86Gpr::RAX);

    // Pre-poison status byte to `0xAA` and submit header (`type=0, sector=0`).
    a.MovRegImm64(X86Gpr::RDI, kBlkStatusAddr);
    a.MovRegImm32(X86Gpr::RAX, 0xAAU).StoreMem(1U, X86Gpr::RDI, 0, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, kBlkAvailAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(2U, X86Gpr::RDI, 2, X86Gpr::RAX);
    a.Sfence();

    // Notify `virtio-blk` queue 0 and wait in `STI; HLT` for CPU 0 MSI-X vector `0x50`.
    a.MovRegImm64(X86Gpr::RDI, kVirtioBlkBar0 + prism::VirtioPciDevice::kNotifyCfgOffset);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(2U, X86Gpr::RDI, 0, X86Gpr::RAX);

    const size_t wait_blk = a.Size();
    a.Cli();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x10);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    const size_t jnz_blk_done = a.Size();
    a.JccRel8(5U, 0);
    a.Sti();
    a.Hlt();
    a.JmpRel8(static_cast<int8_t>(static_cast<int>(wait_blk) - static_cast<int>(a.Size() + 2U)));
    patch_rel8(jnz_blk_done, a.Size());
    a.Cli();

    // Capture `virtio-blk` used ring, status byte, and 16-byte sector-0 magic match.
    a.MovRegImm64(X86Gpr::RSI, kBlkUsedAddr);
    a.LoadMem(2U, X86Gpr::RAX, X86Gpr::RSI, 2)
        .MovZx(8U, 2U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(8U, X86Gpr::R15, 0x60, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 8).StoreMem(8U, X86Gpr::R15, 0x68, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RSI, kBlkStatusAddr);
    a.LoadMem(1U, X86Gpr::RAX, X86Gpr::RSI, 0)
        .MovZx(8U, 1U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(8U, X86Gpr::R15, 0x80, X86Gpr::RAX);

    uint64_t magic_lo = 0ULL;
    uint64_t magic_hi = 0ULL;
    std::memcpy(&magic_lo, kBlkSector0Magic, 8U);
    std::memcpy(&magic_hi, kBlkSector0Magic + 8U, 8U);
    a.MovRegImm64(X86Gpr::RSI, kBlkDataAddr);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSI, 0);
    a.MovRegImm64(X86Gpr::RCX, magic_lo).Cmp(8U, X86Gpr::RAX, X86Gpr::RCX);
    const size_t jne_bad_magic0 = a.Size();
    a.JccRel8(5U, 0);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSI, 8);
    a.MovRegImm64(X86Gpr::RCX, magic_hi).Cmp(8U, X86Gpr::RAX, X86Gpr::RCX);
    const size_t jne_bad_magic1 = a.Size();
    a.JccRel8(5U, 0);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x88, X86Gpr::RAX);
    patch_rel8(jne_bad_magic0, a.Size());
    patch_rel8(jne_bad_magic1, a.Size());

    // 8. Configure `virtio-rng` in MMIO64 with MSI-X entry 0 -> CPU 1 (`0xFEE0'1000`, 0x51).
    EmitInitVirtioPciQueue0Msix(a, 0x30, kVirtioRngBar0, kVirtioRngBar2, 0xFEE0'1000U, kRngMsixVec,
                                kRngDescAddr, kRngAvailAddr, kRngUsedAddr, fail_jumps);
    a.MovRegImm64(X86Gpr::RDI, kRngDescAddr);
    a.MovRegImm64(X86Gpr::RAX, kRngDataAddr).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, kRngReadBytes).StoreMem(4U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'0002U).StoreMem(4U, X86Gpr::RDI, 0x0C, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, kRngAvailAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(2U, X86Gpr::RDI, 2, X86Gpr::RAX);
    a.Sfence();

    // Pause briefly so CPU 1 settles in `HLT`, then kick `virtio-rng` queue 0.
    a.MovRegImm32(X86Gpr::RCX, 1000U);
    const size_t pause_loop = a.Size();
    a.Pause().Dec(4U, X86Gpr::RCX).JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, pause_loop);

    a.MovRegImm64(X86Gpr::RDI, kVirtioRngBar0 + prism::VirtioPciDevice::kNotifyCfgOffset);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(2U, X86Gpr::RDI, 0, X86Gpr::RAX);

    // Wait for CPU 1 to wake via MSI-X vector `0x51` and publish `cpu1_done = 1`.
    const size_t wait_cpu1 = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x20);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    a.JccRel8(4U, 0);
    patch_rel8(a.Size() - 2U, wait_cpu1);
    a.Mfence();

    // Emit `'V'` on COM1 and power off via ACPI S5 (`'F'` on any check failure).
    auto expect_u64 = [&](int32_t off, uint64_t expected) {
      a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, off);
      a.MovRegImm64(X86Gpr::RCX, expected).Cmp(8U, X86Gpr::RAX, X86Gpr::RCX);
      fail_jumps.push_back(a.Size());
      a.JccRel32(5U, 0);
    };
    expect_u64(0x00, 1ULL);
    expect_u64(0x10, 1ULL);
    expect_u64(0x18, 1ULL);
    expect_u64(0x20, 1ULL);
    expect_u64(0x50, 0xFFFF'FFFF'FFC0'000CULL & 0xFFFF'FFFFULL);
    expect_u64(0x58, 0xFFFF'FFFFULL);
    expect_u64(0x60, 1ULL);
    expect_u64(0x68, 513ULL);
    expect_u64(0x70, 1ULL);
    expect_u64(0x78, kRngReadBytes);
    expect_u64(0x80, 0ULL);
    expect_u64(0x88, 1ULL);

    a.MovRegImm32(X86Gpr::RAX, 'V');
    const size_t jmp_emit = a.Size();
    a.JmpRel8(0);
    const size_t fail_off = a.Size();
    for (size_t j : fail_jumps) {
      patch_rel32(j, fail_off);
    }
    a.MovRegImm32(X86Gpr::RAX, 'F');
    patch_rel8(jmp_emit, a.Size());
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
    a.Cli().Hlt().JmpRel8(-3);

    // CPU 0 MSI-X ISR (vector `0x50`, `virtio-blk`).
    out_blk_isr_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, kVirtioStateAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RAX).Iretq();

    // CPU 1 MSI-X ISR (vector `0x51`, `virtio-rng`).
    out_rng_isr_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, kVirtioStateAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::RDI, 0x18, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RAX).Iretq();

    out_tramp_off = (a.Size() + 15U) & ~size_t{15U};
    return a.Bytes();
  };

  size_t blk_isr_off = 0U;
  size_t rng_isr_off = 0U;
  size_t tramp_off = 0U;
  (void)build_pass(kTestStartup64Addr, kTestStartup64Addr, kTestStartup64Addr, blk_isr_off,
                   rng_isr_off, tramp_off);

  size_t blk_isr_off2 = 0U;
  size_t rng_isr_off2 = 0U;
  size_t tramp_off2 = 0U;
  const std::vector<uint8_t> code =
      build_pass(kTestStartup64Addr + blk_isr_off, kTestStartup64Addr + rng_isr_off,
                 kTestStartup64Addr + tramp_off, blk_isr_off2, rng_isr_off2, tramp_off2);
  EXPECT_EQ(blk_isr_off, blk_isr_off2);
  EXPECT_EQ(rng_isr_off, rng_isr_off2);
  EXPECT_EQ(tramp_off, tramp_off2);

  std::vector<uint8_t> payload(
      static_cast<size_t>(kTestPayloadStartupOff) + tramp_off + tramp_blob.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  std::memcpy(payload.data() + kTestPayloadStartupOff + tramp_off, tramp_blob.data(),
              tramp_blob.size());
  return payload;
}

}  // namespace

TEST(X86Q35MachineTest, VirtioPcieMsixDaxAndMultiCpuAffinity) {
  TempDir dir("q35_virtio_msix");
  std::vector<uint8_t> disk_bytes(4096U, 0U);
  std::memcpy(disk_bytes.data(), kBlkSector0Magic, sizeof(kBlkSector0Magic) - 1U);
  const std::string disk_path = dir.WriteFile("disk.img", disk_bytes);

  const std::filesystem::path share_path = dir.path / "hostshare";
  ASSERT_TRUE(std::filesystem::create_directory(share_path));

  // First audit that all 8 VirtIO 1.2 PCIe device classes attach cleanly to Q35.
  VerifyAllEightVirtioDevicesOnQ35Board(disk_path, share_path.string());

  SyntheticBzImageOptions opt;
  opt.payload = BuildVirtioPcieMsixPayload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    SCOPED_TRACE(::testing::Message() << "exec_mode=" << ExecModeName(mode));

    std::string serial_out;
    MachineConfig cfg{};
    cfg.platform.arch = prism::GuestArch::X86_64;
    cfg.platform.board_kind = prism::BoardKind::Q35;
    cfg.platform.exec_mode = mode;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 2U;
    cfg.platform.enable_virtio_rng = true;
    cfg.platform.console_mode = MachineConfig::ConsoleMode::AUTO;
    cfg.platform.net_mode = MachineConfig::NetMode::NONE;
    cfg.platform.audio = prism::AudioConfig{.kind = prism::AudioBackendKind::NULL_SINK};
    cfg.platform.shares = {prism::ShareConfig{share_path.string(), "hostshare", false}};
    cfg.platform.virtio_fs_dax_mb = kVirtioFsDaxMb;
    cfg.boot.kernel_path = kernel_path;
    cfg.boot.disk_path = disk_path;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 50'000'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) { serial_out.push_back(static_cast<char>(b)); };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(serial_out, "V");

    const uint8_t* state = machine.Bus().DramHostPtr(kVirtioStateAddr, 0xA0U);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(ReadLe64(state + 0x00U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x08U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x10U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x18U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x20U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x50U), 0xFFC0'000CULL);
    EXPECT_EQ(ReadLe64(state + 0x58U), 0xFFFF'FFFFULL);
    EXPECT_EQ(ReadLe64(state + 0x60U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x68U), 513ULL);
    EXPECT_EQ(ReadLe64(state + 0x70U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x78U), kRngReadBytes);
    EXPECT_EQ(ReadLe64(state + 0x80U), 0ULL);
    EXPECT_EQ(ReadLe64(state + 0x88U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x90U), 0x1FULL);

    const uint8_t* blk_buf = machine.Bus().DramHostPtr(kBlkDataAddr, 16U);
    ASSERT_NE(blk_buf, nullptr);
    EXPECT_EQ(ReadAscii(blk_buf, 16U), kBlkSector0Magic);

    const uint8_t* rng_buf = machine.Bus().DramHostPtr(kRngDataAddr, kRngReadBytes);
    ASSERT_NE(rng_buf, nullptr);
    bool any_nonzero = false;
    for (uint32_t i = 0U; i < kRngReadBytes; ++i) {
      any_nonzero |= (rng_buf[i] != 0U);
    }
    EXPECT_TRUE(any_nonzero);
  }
}

}  // namespace
