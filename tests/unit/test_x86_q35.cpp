// =============================================================================
// tests/unit/test_x86_q35.cpp — Unit Tests for ACPI/AML Builder & Q35 Tables
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "machine/boards/x86_q35/x86_acpi.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"
#include "machine/boot/acpi_builder.hpp"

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
using prism::X86Q35AcpiConfig;
using prism::X86Q35AcpiResult;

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

}  // namespace
