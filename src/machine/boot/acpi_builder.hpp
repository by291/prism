#pragma once

// =============================================================================
// machine/boot/acpi_builder.hpp — Arch-Neutral ACPI Table & AML Bytecode Builder
// =============================================================================
//
// Zero-dependency, architecture-neutral ACPI 6.4 table serializer and minimal
// AML bytecode encoder (counterpart to `FdtBuilder` for ACPI-based platforms
// such as x86_64 `q35` and future AArch64 SBSA).
//
// ARCHITECTURAL INVARIANTS:
// 1. Strictly arch- and board-neutral: never includes `core/arch/*`,
//    `jit/frontend/*`, `hw/intc/*`, `machine/arch/*`, or `machine/boards/*`.
// 2. Zero third-party dependencies: pure C++20 standard library only.
// 3. Every SDT produced via `InitAcpiSdtHeader` + `FinalizeAcpiSdt` and every
//    RSDP v2 produced via `BuildAcpiRsdpV2` guarantees exact ACPI length and
//    zero-sum modulo-256 checksum invariants.
// 4. `AmlBuilder::AppendPkgLength` implements ACPI 6.4 §20.2.4 1/2/3/4-byte
//    `PkgLength` encoding where the encoded length includes its own byte width
//    and 2/3/4-byte lead bytes keep bits `[5:4] == 0`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace prism {

// Standard ACPI header and structure byte sizes (ACPI 6.4 §5.2).
inline constexpr size_t kAcpiSdtHeaderSize = 36U;
inline constexpr size_t kAcpiRsdpV1Size = 20U;
inline constexpr size_t kAcpiRsdpV2Size = 36U;
inline constexpr size_t kAcpiGasSize = 12U;

// ACPI Generic Address Structure (`GAS`) address space IDs (ACPI 6.4 Table 5.1).
inline constexpr uint8_t kAcpiGasSystemMemory = 0x00U;
inline constexpr uint8_t kAcpiGasSystemIo = 0x01U;

// ACPI Generic Address Structure (`GAS`) access size codes (ACPI 6.4 §5.2.3.2).
inline constexpr uint8_t kAcpiGasAccessUndefined = 0U;
inline constexpr uint8_t kAcpiGasAccessByte = 1U;
inline constexpr uint8_t kAcpiGasAccessWord = 2U;
inline constexpr uint8_t kAcpiGasAccessDword = 3U;
inline constexpr uint8_t kAcpiGasAccessQword = 4U;

// ACPI 6.4 Generic Address Structure (12 bytes serialized little-endian).
struct AcpiGas {
  uint8_t addr_space = kAcpiGasSystemMemory;
  uint8_t bit_width = 0U;
  uint8_t bit_offset = 0U;
  uint8_t access_size = kAcpiGasAccessUndefined;
  uint64_t address = 0ULL;
};

// Little-endian serialization helpers shared by ACPI table generators.
void AppendLe16(std::vector<uint8_t>& out, uint16_t value);
void AppendLe32(std::vector<uint8_t>& out, uint32_t value);
void AppendLe64(std::vector<uint8_t>& out, uint64_t value);
void AppendAcpiGas(std::vector<uint8_t>& out, const AcpiGas& gas);

// Returns the byte `c` such that `(sum(bytes) + c) % 256 == 0`.
uint8_t ComputeAcpiChecksum(std::span<const uint8_t> bytes) noexcept;

// Appends a 36-byte ACPI SDT header (ACPI 6.4 §5.2.6) to `out`.
// `sig` (4 B), `oem_id` (6 B), `oem_table_id` (8 B), and `creator_id` (4 B) are
// ASCII space-padded on the right or truncated to their fixed field width.
void InitAcpiSdtHeader(std::vector<uint8_t>& out, std::string_view sig, uint8_t revision,
                       std::string_view oem_id, std::string_view oem_table_id,
                       uint32_t oem_rev = 1U, std::string_view creator_id = "PRSM",
                       uint32_t creator_rev = 1U);

// Writes the LE32 `length` field at offset 4 and updates the 1-byte checksum
// at offset 9 so the sum of all bytes in `table` is 0 modulo 256.
// No-op if `table.size() < kAcpiSdtHeaderSize` or exceeds `UINT32_MAX`.
void FinalizeAcpiSdt(std::vector<uint8_t>& table);

// Builds a validated 36-byte ACPI 2.0+ RSDP (`"RSD PTR "`, revision 2) pointing
// at `xsdt_addr`, with both v1 (`[0..19]`) and extended (`[0..35]`) checksums.
std::vector<uint8_t> BuildAcpiRsdpV2(std::string_view oem_id, uint64_t xsdt_addr);

// Builds a finalized ACPI XSDT referencing each 64-bit table address in order.
std::vector<uint8_t> BuildAcpiXsdt(std::string_view oem_id, std::string_view oem_table_id,
                                   std::span<const uint64_t> table_addrs);

// Deterministic ACPI 6.4 §20 AML bytecode encoder helpers.
class AmlBuilder {
 public:
  // Appends an ACPI 6.4 §20.2.4 1/2/3/4-byte `PkgLength` encoding
  // `payload_len + pkg_length_byte_count` to `out`.
  static void AppendPkgLength(std::vector<uint8_t>& out, size_t payload_len);

  // Encodes an ACPI `NameString` (optional leading `\`, `.`-separated segments,
  // each right-padded with `_` to 4 bytes, using `DualNamePrefix` `0x2E` for 2
  // segments and `MultiNamePrefix` `0x2F` + count for 3+ segments).
  static std::vector<uint8_t> EncodeNameString(std::string_view name);

  // Encodes a minimal integer term (`ZeroOp`, `OneOp`, `Byte`, `Word`, `DWord`,
  // or `QWord` prefix).
  static std::vector<uint8_t> EncodeInteger(uint64_t val);

  // Encodes a NUL-terminated ASCII string (`StringPrefix` `0x0D`).
  static std::vector<uint8_t> EncodeString(std::string_view s);

  // Encodes a 7-character PNP/ACPI ID (e.g., `"PNP0A08"`) as a compressed
  // big-endian EISA DWORD emitted with `DWordPrefix` (`0x0C` + LE32).
  // Returns an empty vector if `id` is not 3 uppercase letters + 4 hex digits.
  static std::vector<uint8_t> EncodeEisaId(std::string_view id);

  // Encodes `Name(name, value_bytes)` (`NameOp` `0x08`).
  static std::vector<uint8_t> EncodeName(std::string_view name,
                                         std::span<const uint8_t> value_bytes);

  // Encodes `Package { elements... }` (`PackageOp` `0x12` up to 255 elements,
  // or `VarPackageOp` `0x13` for larger element lists).
  static std::vector<uint8_t> EncodePackage(std::span<const std::vector<uint8_t>> elements);

  // Encodes `Buffer { raw... }` (`BufferOp` `0x11`).
  static std::vector<uint8_t> EncodeBuffer(std::span<const uint8_t> raw);

  // Encodes `Scope(name) { body... }` (`ScopeOp` `0x10`).
  static std::vector<uint8_t> EncodeScope(std::string_view name, std::span<const uint8_t> body);

  // Encodes `Device(name) { body... }` (`ExtOpPrefix` `0x5B`, `DeviceOp` `0x82`).
  static std::vector<uint8_t> EncodeDevice(std::string_view name, std::span<const uint8_t> body);

  // Encodes `Method(name, flags) { body... }` (`MethodOp` `0x14`).
  static std::vector<uint8_t> EncodeMethod(std::string_view name, uint8_t flags,
                                           std::span<const uint8_t> body);

  // Encodes `Return(expr)` (`ReturnOp` `0xA4`).
  static std::vector<uint8_t> EncodeReturn(std::span<const uint8_t> expr);

  // Encodes standard PCIe host bridge `Method(_OSC, 4)` validating the PCI
  // Host Bridge UUID (`33DB4D5B-1FF7-401C-9657-7441C03DD766`) and revision `1`,
  // setting `CDW1` error bits `0x04` (invalid UUID) or `0x08` (invalid
  // revision) before returning `Arg3`.
  static std::vector<uint8_t> EncodePciOscMethod();
};

// Streaming ACPI 6.4 §6.4 `ResourceTemplate` builder that automatically appends
// the mandatory End Tag (`{0x79, 0x00}`) and wraps the buffer in `BufferOp`.
class AmlResourceBuilder {
 public:
  // Appends a small I/O Port Descriptor (`0x47`, 16-bit decode).
  void AddIoPort(uint16_t min, uint16_t max, uint8_t align, uint8_t len);

  // Appends a small IRQ Descriptor without flags (`0x22`, 16-bit mask).
  void AddIrqNoFlags(uint8_t irq);

  // Appends a large Extended Interrupt Descriptor (`0x89`, consumer bit set).
  void AddExtendedIrq(uint32_t gsi, bool edge_triggered, bool active_low);

  // Appends a large 32-Bit Fixed Memory Range Descriptor (`0x86`, ACPI 6.4 §6.4.3.4).
  void AddMemory32Fixed(uint32_t base, uint32_t length, bool rw);

  // Appends a large Word Bus Number Range Descriptor (`0x88`, Type 2).
  void AddWordBusNumber(uint16_t min, uint16_t max);

  // Appends a large DWord I/O Range Descriptor (`0x87`, Type 1, entire range).
  void AddDWordIo(uint32_t min, uint32_t max);

  // Appends a large DWord Memory Range Descriptor (`0x87`, Type 0).
  void AddDWordMemory(uint32_t min, uint32_t max, bool cacheable, bool rw);

  // Appends a large QWord Memory Range Descriptor (`0x8A`, Type 0).
  void AddQWordMemory(uint64_t min, uint64_t max, bool cacheable, bool rw);

  // Returns an immutable AML `Buffer` wrapping all appended descriptors plus
  // the terminating End Tag (`0x79, 0x00`). Repeated calls are idempotent.
  std::vector<uint8_t> Finish() const;

 private:
  std::vector<uint8_t> bytes_;
};

}  // namespace prism
