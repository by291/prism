// =============================================================================
// machine/boot/acpi_builder.cpp — Arch-Neutral ACPI Table & AML Encoder
// =============================================================================

#include "machine/boot/acpi_builder.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace prism {
namespace {

// AML opcode constants (ACPI 6.4 §20.3).
constexpr uint8_t kAmlZeroOp = 0x00U;
constexpr uint8_t kAmlOneOp = 0x01U;
constexpr uint8_t kAmlNameOp = 0x08U;
constexpr uint8_t kAmlBytePrefix = 0x0AU;
constexpr uint8_t kAmlWordPrefix = 0x0BU;
constexpr uint8_t kAmlDWordPrefix = 0x0CU;
constexpr uint8_t kAmlStringPrefix = 0x0DU;
constexpr uint8_t kAmlQWordPrefix = 0x0EU;
constexpr uint8_t kAmlScopeOp = 0x10U;
constexpr uint8_t kAmlBufferOp = 0x11U;
constexpr uint8_t kAmlPackageOp = 0x12U;
constexpr uint8_t kAmlVarPackageOp = 0x13U;
constexpr uint8_t kAmlMethodOp = 0x14U;
constexpr uint8_t kAmlDualNamePrefix = 0x2EU;
constexpr uint8_t kAmlMultiNamePrefix = 0x2FU;
constexpr uint8_t kAmlExtOpPrefix = 0x5BU;
constexpr uint8_t kAmlRootChar = 0x5CU;
constexpr uint8_t kAmlArg0Op = 0x68U;
constexpr uint8_t kAmlArg1Op = 0x69U;
constexpr uint8_t kAmlArg3Op = 0x6BU;
constexpr uint8_t kAmlOrOp = 0x7DU;
constexpr uint8_t kAmlDeviceOp = 0x82U;
constexpr uint8_t kAmlCreateDWordFieldOp = 0x8AU;
constexpr uint8_t kAmlLNotOp = 0x92U;
constexpr uint8_t kAmlLEqualOp = 0x93U;
constexpr uint8_t kAmlIfOp = 0xA0U;
constexpr uint8_t kAmlElseOp = 0xA1U;
constexpr uint8_t kAmlReturnOp = 0xA4U;

// ACPI 6.4 §6.2.11 PCI Host Bridge `_OSC` UUID in mixed-endian wire order:
// `33DB4D5B-1FF7-401C-9657-7441C03DD766`.
constexpr uint8_t kPciOscUuid[16] = {
    0x5BU, 0x4DU, 0xDBU, 0x33U, 0xF7U, 0x1FU, 0x1CU, 0x40U,
    0x96U, 0x57U, 0x74U, 0x41U, 0xC0U, 0x3DU, 0xD7U, 0x66U,
};
constexpr uint8_t kOscInvalidUuidErr = 0x04U;
constexpr uint8_t kOscInvalidRevErr = 0x08U;

// ACPI 6.4 §6.4 Resource Descriptor tags.
constexpr uint8_t kResIrqNoFlags = 0x22U;
constexpr uint8_t kResIoPort = 0x47U;
constexpr uint8_t kResEndTag = 0x79U;
constexpr uint8_t kResMemory32Fixed = 0x86U;
constexpr uint8_t kResDWordAddrSpace = 0x87U;
constexpr uint8_t kResWordAddrSpace = 0x88U;
constexpr uint8_t kResExtendedIrq = 0x89U;
constexpr uint8_t kResQWordAddrSpace = 0x8AU;

// ACPI 6.4 §6.4.3.5 Address Space Resource Type and General Flags.
constexpr uint8_t kAddrSpaceMemory = 0x00U;
constexpr uint8_t kAddrSpaceIo = 0x01U;
constexpr uint8_t kAddrSpaceBusNum = 0x02U;
constexpr uint8_t kAddrFlagsFixedMinMax = 0x0CU;  // MinFixed (bit 2) | MaxFixed (bit 3)

// Appends fixed-width ASCII text padded on the right with spaces (`' '`).
void AppendFixedAscii(std::vector<uint8_t>& out, std::string_view text, size_t width) {
  for (size_t i = 0U; i < width; ++i) {
    out.push_back((i < text.size()) ? static_cast<uint8_t>(text[i]) : static_cast<uint8_t>(' '));
  }
}

void AppendBytes(std::vector<uint8_t>& out, std::span<const uint8_t> bytes) {
  out.insert(out.end(), bytes.begin(), bytes.end());
}

void WriteLe32At(std::vector<uint8_t>& out, size_t offset, uint32_t value) {
  out[offset + 0U] = static_cast<uint8_t>(value & 0xFFU);
  out[offset + 1U] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
  out[offset + 2U] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
  out[offset + 3U] = static_cast<uint8_t>((value >> 24U) & 0xFFU);
}

void AppendNameSeg(std::vector<uint8_t>& out, std::string_view seg) {
  for (size_t i = 0U; i < 4U; ++i) {
    out.push_back((i < seg.size()) ? static_cast<uint8_t>(seg[i]) : static_cast<uint8_t>('_'));
  }
}

int ParseHexNibble(char ch) noexcept {
  if (ch >= '0' && ch <= '9') {
    return ch - '0';
  }
  if (ch >= 'A' && ch <= 'F') {
    return 10 + (ch - 'A');
  }
  if (ch >= 'a' && ch <= 'f') {
    return 10 + (ch - 'a');
  }
  return -1;
}

uint8_t MakeMemoryTypeFlags(bool cacheable, bool rw) noexcept {
  uint8_t flags = rw ? 0x01U : 0x00U;
  if (cacheable) {
    // ACPI 6.4 Table 6.44: bits [2:1] = 01 (Cacheable).
    flags = static_cast<uint8_t>(flags | 0x02U);
  }
  return flags;
}

std::vector<uint8_t> WrapPrefixedPayload(std::span<const uint8_t> opcode,
                                         std::span<const uint8_t> payload) {
  std::vector<uint8_t> out;
  out.reserve(opcode.size() + 4U + payload.size());
  AppendBytes(out, opcode);
  AmlBuilder::AppendPkgLength(out, payload.size());
  AppendBytes(out, payload);
  return out;
}

}  // namespace

// =============================================================================
// SDT & RSDP Serialization Primitives
// =============================================================================

void AppendLe16(std::vector<uint8_t>& out, uint16_t value) {
  out.push_back(static_cast<uint8_t>(value & 0xFFU));
  out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
}

void AppendLe32(std::vector<uint8_t>& out, uint32_t value) {
  out.push_back(static_cast<uint8_t>(value & 0xFFU));
  out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((value >> 16U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((value >> 24U) & 0xFFU));
}

void AppendLe64(std::vector<uint8_t>& out, uint64_t value) {
  AppendLe32(out, static_cast<uint32_t>(value & 0xFFFF'FFFFULL));
  AppendLe32(out, static_cast<uint32_t>(value >> 32U));
}

void AppendAcpiGas(std::vector<uint8_t>& out, const AcpiGas& gas) {
  out.push_back(gas.addr_space);
  out.push_back(gas.bit_width);
  out.push_back(gas.bit_offset);
  out.push_back(gas.access_size);
  AppendLe64(out, gas.address);
}

uint8_t ComputeAcpiChecksum(std::span<const uint8_t> bytes) noexcept {
  uint8_t sum = 0U;
  for (uint8_t b : bytes) {
    sum = static_cast<uint8_t>(sum + b);
  }
  return static_cast<uint8_t>(0U - sum);
}

void InitAcpiSdtHeader(std::vector<uint8_t>& out, std::string_view sig, uint8_t revision,
                       std::string_view oem_id, std::string_view oem_table_id, uint32_t oem_rev,
                       std::string_view creator_id, uint32_t creator_rev) {
  out.reserve(out.size() + kAcpiSdtHeaderSize);
  AppendFixedAscii(out, sig, 4U);           // [0..3]   Signature
  AppendLe32(out, 0U);                      // [4..7]   Length (patched by FinalizeAcpiSdt)
  out.push_back(revision);                  // [8]      Revision
  out.push_back(0U);                        // [9]      Checksum (patched by FinalizeAcpiSdt)
  AppendFixedAscii(out, oem_id, 6U);        // [10..15] OEMID
  AppendFixedAscii(out, oem_table_id, 8U);  // [16..23] OEM Table ID
  AppendLe32(out, oem_rev);                 // [24..27] OEM Revision
  AppendFixedAscii(out, creator_id, 4U);    // [28..31] Creator ID
  AppendLe32(out, creator_rev);             // [32..35] Creator Revision
}

void FinalizeAcpiSdt(std::vector<uint8_t>& table) {
  if (table.size() < kAcpiSdtHeaderSize ||
      table.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return;
  }

  WriteLe32At(table, 4U, static_cast<uint32_t>(table.size()));
  table[9U] = 0U;
  table[9U] = ComputeAcpiChecksum(table);
}

std::vector<uint8_t> BuildAcpiRsdpV2(std::string_view oem_id, uint64_t xsdt_addr) {
  std::vector<uint8_t> rsdp;
  rsdp.reserve(kAcpiRsdpV2Size);

  AppendFixedAscii(rsdp, "RSD PTR ", 8U);                    // [0..7]   Signature
  rsdp.push_back(0U);                                        // [8]      Checksum (v1)
  AppendFixedAscii(rsdp, oem_id, 6U);                        // [9..14]  OEMID
  rsdp.push_back(2U);                                        // [15]     Revision (ACPI 2.0+)
  AppendLe32(rsdp, 0U);                                      // [16..19] RsdtAddress (unused)
  AppendLe32(rsdp, static_cast<uint32_t>(kAcpiRsdpV2Size));  // [20..23] Length (36)
  AppendLe64(rsdp, xsdt_addr);                               // [24..31] XsdtAddress
  rsdp.push_back(0U);                                        // [32]     Extended Checksum
  rsdp.insert(rsdp.end(), 3U, 0U);                           // [33..35] Reserved

  // Compute v1 checksum over [0..19] before extended checksum over [0..35].
  rsdp[8U] = ComputeAcpiChecksum(std::span<const uint8_t>(rsdp.data(), kAcpiRsdpV1Size));
  rsdp[32U] = ComputeAcpiChecksum(rsdp);
  return rsdp;
}

std::vector<uint8_t> BuildAcpiXsdt(std::string_view oem_id, std::string_view oem_table_id,
                                   std::span<const uint64_t> table_addrs) {
  std::vector<uint8_t> xsdt;
  xsdt.reserve(kAcpiSdtHeaderSize + table_addrs.size() * sizeof(uint64_t));
  InitAcpiSdtHeader(xsdt, "XSDT", 1U, oem_id, oem_table_id);

  for (uint64_t addr : table_addrs) {
    AppendLe64(xsdt, addr);
  }

  FinalizeAcpiSdt(xsdt);
  return xsdt;
}

// =============================================================================
// AmlBuilder (ACPI 6.4 §20)
// =============================================================================

void AmlBuilder::AppendPkgLength(std::vector<uint8_t>& out, size_t payload_len) {
  // ACPI 6.4 §20.2.4: `PkgLength` includes the byte length of the `PkgLength`
  // field itself. Lead byte bits [7:6] encode additional byte count (0..3);
  // for multi-byte forms bits [5:4] must remain 0 and bits [3:0] hold the low
  // 4 bits of the total length.
  if (payload_len <= 62U) {
    out.push_back(static_cast<uint8_t>(payload_len + 1U));
    return;
  }

  if (payload_len <= 4093U) {
    const size_t total = payload_len + 2U;
    out.push_back(static_cast<uint8_t>(0x40U | (total & 0x0FU)));
    out.push_back(static_cast<uint8_t>((total >> 4U) & 0xFFU));
    return;
  }

  if (payload_len <= 1'048'572U) {
    const size_t total = payload_len + 3U;
    out.push_back(static_cast<uint8_t>(0x80U | (total & 0x0FU)));
    out.push_back(static_cast<uint8_t>((total >> 4U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((total >> 12U) & 0xFFU));
    return;
  }

  assert(payload_len <= 268'435'451U && "AML PkgLength exceeds 28-bit maximum");
  const size_t total = payload_len + 4U;
  out.push_back(static_cast<uint8_t>(0xC0U | (total & 0x0FU)));
  out.push_back(static_cast<uint8_t>((total >> 4U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((total >> 12U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((total >> 20U) & 0xFFU));
}

std::vector<uint8_t> AmlBuilder::EncodeNameString(std::string_view name) {
  std::vector<uint8_t> out;
  if (!name.empty() && name.front() == '\\') {
    out.push_back(kAmlRootChar);
    name.remove_prefix(1U);
  }

  if (name.empty()) {
    out.push_back(0x00U);  // NullName
    return out;
  }

  std::vector<std::string_view> segs;
  while (true) {
    const size_t dot = name.find('.');
    if (dot == std::string_view::npos) {
      segs.push_back(name);
      break;
    }
    segs.push_back(name.substr(0U, dot));
    name.remove_prefix(dot + 1U);
  }

  assert(segs.size() <= 255U && "AML MultiNamePath supports at most 255 segments");
  if (segs.size() == 2U) {
    out.push_back(kAmlDualNamePrefix);
  } else if (segs.size() >= 3U) {
    out.push_back(kAmlMultiNamePrefix);
    out.push_back(static_cast<uint8_t>(segs.size()));
  }

  for (std::string_view seg : segs) {
    AppendNameSeg(out, seg);
  }
  return out;
}

std::vector<uint8_t> AmlBuilder::EncodeInteger(uint64_t val) {
  if (val == 0ULL) {
    return {kAmlZeroOp};
  }
  if (val == 1ULL) {
    return {kAmlOneOp};
  }

  std::vector<uint8_t> out;
  if (val <= 0xFFULL) {
    out.push_back(kAmlBytePrefix);
    out.push_back(static_cast<uint8_t>(val));
  } else if (val <= 0xFFFFULL) {
    out.push_back(kAmlWordPrefix);
    AppendLe16(out, static_cast<uint16_t>(val));
  } else if (val <= 0xFFFF'FFFFULL) {
    out.push_back(kAmlDWordPrefix);
    AppendLe32(out, static_cast<uint32_t>(val));
  } else {
    out.push_back(kAmlQWordPrefix);
    AppendLe64(out, val);
  }
  return out;
}

std::vector<uint8_t> AmlBuilder::EncodeString(std::string_view s) {
  std::vector<uint8_t> out;
  out.reserve(s.size() + 2U);
  out.push_back(kAmlStringPrefix);
  for (char ch : s) {
    out.push_back(static_cast<uint8_t>(ch));
  }
  out.push_back(0x00U);
  return out;
}

std::vector<uint8_t> AmlBuilder::EncodeEisaId(std::string_view id) {
  if (id.size() != 7U) {
    return {};
  }

  // Validate 3 uppercase ASCII vendor letters ('A'..'Z') and 4 hex digits.
  for (size_t i = 0U; i < 3U; ++i) {
    if (id[i] < 'A' || id[i] > 'Z') {
      return {};
    }
  }
  const int h0 = ParseHexNibble(id[3U]);
  const int h1 = ParseHexNibble(id[4U]);
  const int h2 = ParseHexNibble(id[5U]);
  const int h3 = ParseHexNibble(id[6U]);
  if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) {
    return {};
  }

  // Pack big-endian EISAID bytes (ACPI 6.4 §19.3.4) and emit as DWordPrefix + LE32.
  const uint32_t c0 = static_cast<uint32_t>(id[0U] - 0x40);
  const uint32_t c1 = static_cast<uint32_t>(id[1U] - 0x40);
  const uint32_t c2 = static_cast<uint32_t>(id[2U] - 0x40);

  const uint8_t b0 = static_cast<uint8_t>((c0 << 2U) | (c1 >> 3U));
  const uint8_t b1 = static_cast<uint8_t>(((c1 & 0x07U) << 5U) | c2);
  const uint8_t b2 = static_cast<uint8_t>((h0 << 4) | h1);
  const uint8_t b3 = static_cast<uint8_t>((h2 << 4) | h3);

  const uint32_t compressed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8U) |
                              (static_cast<uint32_t>(b2) << 16U) |
                              (static_cast<uint32_t>(b3) << 24U);

  std::vector<uint8_t> out;
  out.reserve(5U);
  out.push_back(kAmlDWordPrefix);
  AppendLe32(out, compressed);
  return out;
}

std::vector<uint8_t> AmlBuilder::EncodeName(std::string_view name,
                                            std::span<const uint8_t> value_bytes) {
  const std::vector<uint8_t> encoded_name = EncodeNameString(name);
  std::vector<uint8_t> out;
  out.reserve(1U + encoded_name.size() + value_bytes.size());
  out.push_back(kAmlNameOp);
  AppendBytes(out, encoded_name);
  AppendBytes(out, value_bytes);
  return out;
}

std::vector<uint8_t> AmlBuilder::EncodePackage(std::span<const std::vector<uint8_t>> elements) {
  std::vector<uint8_t> payload;
  const bool use_var = (elements.size() > 255U);
  if (use_var) {
    const std::vector<uint8_t> count_expr = EncodeInteger(elements.size());
    AppendBytes(payload, count_expr);
  } else {
    payload.push_back(static_cast<uint8_t>(elements.size()));
  }

  for (const auto& elem : elements) {
    AppendBytes(payload, elem);
  }

  const uint8_t op = use_var ? kAmlVarPackageOp : kAmlPackageOp;
  return WrapPrefixedPayload(std::span<const uint8_t>(&op, 1U), payload);
}

std::vector<uint8_t> AmlBuilder::EncodeBuffer(std::span<const uint8_t> raw) {
  const std::vector<uint8_t> len_expr = EncodeInteger(raw.size());
  std::vector<uint8_t> payload;
  payload.reserve(len_expr.size() + raw.size());
  AppendBytes(payload, len_expr);
  AppendBytes(payload, raw);

  return WrapPrefixedPayload(std::span<const uint8_t>(&kAmlBufferOp, 1U), payload);
}

std::vector<uint8_t> AmlBuilder::EncodeScope(std::string_view name, std::span<const uint8_t> body) {
  const std::vector<uint8_t> encoded_name = EncodeNameString(name);
  std::vector<uint8_t> payload;
  payload.reserve(encoded_name.size() + body.size());
  AppendBytes(payload, encoded_name);
  AppendBytes(payload, body);

  return WrapPrefixedPayload(std::span<const uint8_t>(&kAmlScopeOp, 1U), payload);
}

std::vector<uint8_t> AmlBuilder::EncodeDevice(std::string_view name,
                                              std::span<const uint8_t> body) {
  const std::vector<uint8_t> encoded_name = EncodeNameString(name);
  std::vector<uint8_t> payload;
  payload.reserve(encoded_name.size() + body.size());
  AppendBytes(payload, encoded_name);
  AppendBytes(payload, body);

  const uint8_t op[2] = {kAmlExtOpPrefix, kAmlDeviceOp};
  return WrapPrefixedPayload(op, payload);
}

std::vector<uint8_t> AmlBuilder::EncodeMethod(std::string_view name, uint8_t flags,
                                              std::span<const uint8_t> body) {
  const std::vector<uint8_t> encoded_name = EncodeNameString(name);
  std::vector<uint8_t> payload;
  payload.reserve(encoded_name.size() + 1U + body.size());
  AppendBytes(payload, encoded_name);
  payload.push_back(flags);
  AppendBytes(payload, body);

  return WrapPrefixedPayload(std::span<const uint8_t>(&kAmlMethodOp, 1U), payload);
}

std::vector<uint8_t> AmlBuilder::EncodeReturn(std::span<const uint8_t> expr) {
  std::vector<uint8_t> out;
  out.reserve(1U + expr.size());
  out.push_back(kAmlReturnOp);
  AppendBytes(out, expr);
  return out;
}

std::vector<uint8_t> AmlBuilder::EncodePciOscMethod() {
  // ACPI 6.4 §6.2.11 PCI Host Bridge `_OSC(UUID, Rev, Count, CapBuf)`:
  //   CreateDWordField(Arg3, 0, CDW1)
  //   If (LEqual(Arg0, ToUUID("33DB4D5B-1FF7-401C-9657-7441C03DD766"))) {
  //     If (LNotEqual(Arg1, One)) { Or(CDW1, 0x08, CDW1) }
  //   } Else {
  //     Or(CDW1, 0x04, CDW1)
  //   }
  //   Return(Arg3)
  auto make_set_cdw1_bit = [](uint8_t bit_mask) {
    std::vector<uint8_t> op = {kAmlOrOp, 'C', 'D', 'W', '1'};
    const std::vector<uint8_t> mask_expr = EncodeInteger(bit_mask);
    AppendBytes(op, mask_expr);
    AppendNameSeg(op, "CDW1");
    return op;
  };

  std::vector<uint8_t> body;
  // CreateDWordField(Arg3, Zero, CDW1)
  body.push_back(kAmlCreateDWordFieldOp);
  body.push_back(kAmlArg3Op);
  body.push_back(kAmlZeroOp);
  AppendNameSeg(body, "CDW1");

  // Inner `If (LNotEqual(Arg1, One)) { Or(CDW1, 0x08, CDW1) }`.
  std::vector<uint8_t> rev_if_payload = {kAmlLNotOp, kAmlLEqualOp, kAmlArg1Op, kAmlOneOp};
  AppendBytes(rev_if_payload, make_set_cdw1_bit(kOscInvalidRevErr));
  const std::vector<uint8_t> rev_if =
      WrapPrefixedPayload(std::span<const uint8_t>(&kAmlIfOp, 1U), rev_if_payload);

  // Outer `If (LEqual(Arg0, kPciOscUuid)) { <rev_if> }`.
  std::vector<uint8_t> uuid_if_payload = {kAmlLEqualOp, kAmlArg0Op};
  AppendBytes(uuid_if_payload, EncodeBuffer(kPciOscUuid));
  AppendBytes(uuid_if_payload, rev_if);
  AppendBytes(body, WrapPrefixedPayload(std::span<const uint8_t>(&kAmlIfOp, 1U), uuid_if_payload));

  // `Else { Or(CDW1, 0x04, CDW1) }` rejects unknown UUIDs (e.g., CXL).
  const std::vector<uint8_t> else_payload = make_set_cdw1_bit(kOscInvalidUuidErr);
  AppendBytes(body, WrapPrefixedPayload(std::span<const uint8_t>(&kAmlElseOp, 1U), else_payload));

  // Return(Arg3)
  const uint8_t arg3 = kAmlArg3Op;
  AppendBytes(body, EncodeReturn(std::span<const uint8_t>(&arg3, 1U)));

  return EncodeMethod("_OSC", 0x04U, body);
}

// =============================================================================
// AmlResourceBuilder (ACPI 6.4 §6.4)
// =============================================================================

void AmlResourceBuilder::AddIoPort(uint16_t min, uint16_t max, uint8_t align, uint8_t len) {
  bytes_.push_back(kResIoPort);
  bytes_.push_back(0x01U);  // 16-bit I/O address decode
  AppendLe16(bytes_, min);
  AppendLe16(bytes_, max);
  bytes_.push_back(align);
  bytes_.push_back(len);
}

void AmlResourceBuilder::AddIrqNoFlags(uint8_t irq) {
  const uint16_t mask = (irq < 16U) ? static_cast<uint16_t>(uint16_t{1} << irq) : uint16_t{0};
  bytes_.push_back(kResIrqNoFlags);
  AppendLe16(bytes_, mask);
}

void AmlResourceBuilder::AddExtendedIrq(uint32_t gsi, bool edge_triggered, bool active_low) {
  uint8_t flags = 0x01U;  // Resource Consumer
  if (edge_triggered) {
    flags = static_cast<uint8_t>(flags | 0x02U);
  }
  if (active_low) {
    flags = static_cast<uint8_t>(flags | 0x04U);
  }

  bytes_.push_back(kResExtendedIrq);
  AppendLe16(bytes_, 6U);  // flags (1) + count (1) + gsi (4)
  bytes_.push_back(flags);
  bytes_.push_back(1U);    // 1 interrupt number entry
  AppendLe32(bytes_, gsi);
}

void AmlResourceBuilder::AddMemory32Fixed(uint32_t base, uint32_t length, bool rw) {
  bytes_.push_back(kResMemory32Fixed);
  AppendLe16(bytes_, 9U);  // ACPI 6.4 §6.4.3.4 payload: info (1) + base (4) + length (4)
  bytes_.push_back(rw ? 0x01U : 0x00U);
  AppendLe32(bytes_, base);
  AppendLe32(bytes_, length);
}

void AmlResourceBuilder::AddWordBusNumber(uint16_t min, uint16_t max) {
  const uint16_t len = (max >= min) ? static_cast<uint16_t>(max - min + 1U) : uint16_t{0};
  bytes_.push_back(kResWordAddrSpace);
  AppendLe16(bytes_, 13U);  // ACPI 6.4 §6.4.3.5.3 Word Address Space payload
  bytes_.push_back(kAddrSpaceBusNum);
  bytes_.push_back(kAddrFlagsFixedMinMax);
  bytes_.push_back(0x00U);  // Type-specific flags
  AppendLe16(bytes_, 0U);   // Granularity
  AppendLe16(bytes_, min);
  AppendLe16(bytes_, max);
  AppendLe16(bytes_, 0U);  // Translation offset
  AppendLe16(bytes_, len);
}

void AmlResourceBuilder::AddDWordIo(uint32_t min, uint32_t max) {
  const uint32_t len = (max >= min) ? (max - min + 1U) : 0U;
  bytes_.push_back(kResDWordAddrSpace);
  AppendLe16(bytes_, 23U);  // ACPI 6.4 §6.4.3.5.2 DWord Address Space payload
  bytes_.push_back(kAddrSpaceIo);
  bytes_.push_back(kAddrFlagsFixedMinMax);
  bytes_.push_back(0x03U);  // EntireRange (ISA + non-ISA I/O ports)
  AppendLe32(bytes_, 0U);   // Granularity
  AppendLe32(bytes_, min);
  AppendLe32(bytes_, max);
  AppendLe32(bytes_, 0U);  // Translation offset
  AppendLe32(bytes_, len);
}

void AmlResourceBuilder::AddDWordMemory(uint32_t min, uint32_t max, bool cacheable, bool rw) {
  const uint32_t len = (max >= min) ? (max - min + 1U) : 0U;
  bytes_.push_back(kResDWordAddrSpace);
  AppendLe16(bytes_, 23U);  // ACPI 6.4 §6.4.3.5.2 DWord Address Space payload
  bytes_.push_back(kAddrSpaceMemory);
  bytes_.push_back(kAddrFlagsFixedMinMax);
  bytes_.push_back(MakeMemoryTypeFlags(cacheable, rw));
  AppendLe32(bytes_, 0U);  // Granularity
  AppendLe32(bytes_, min);
  AppendLe32(bytes_, max);
  AppendLe32(bytes_, 0U);  // Translation offset
  AppendLe32(bytes_, len);
}

void AmlResourceBuilder::AddQWordMemory(uint64_t min, uint64_t max, bool cacheable, bool rw) {
  const uint64_t len = (max >= min) ? (max - min + 1ULL) : 0ULL;
  bytes_.push_back(kResQWordAddrSpace);
  AppendLe16(bytes_, 43U);  // ACPI 6.4 §6.4.3.5.1 QWord Address Space payload
  bytes_.push_back(kAddrSpaceMemory);
  bytes_.push_back(kAddrFlagsFixedMinMax);
  bytes_.push_back(MakeMemoryTypeFlags(cacheable, rw));
  AppendLe64(bytes_, 0ULL);  // Granularity
  AppendLe64(bytes_, min);
  AppendLe64(bytes_, max);
  AppendLe64(bytes_, 0ULL);  // Translation offset
  AppendLe64(bytes_, len);
}

std::vector<uint8_t> AmlResourceBuilder::Finish() const {
  std::vector<uint8_t> raw = bytes_;
  raw.push_back(kResEndTag);
  raw.push_back(0x00U);  // Checksum 0 (unchecked per ACPI 6.4 §6.4.2.9)
  return AmlBuilder::EncodeBuffer(raw);
}

}  // namespace prism
