#pragma once

// =============================================================================
// core/endian.hpp — Portable Byte-Buffer Endianness Serialization Helpers
// =============================================================================
//
// Provides `constexpr`, alignment-independent little-endian and big-endian
// load, store, and vector-append primitives over raw `uint8_t` byte buffers:
//   - `LoadLe16` / `LoadLe32` / `LoadLe64` and `StoreLe16` / `StoreLe32` / `StoreLe64`
//   - `LoadBe16` / `LoadBe32` / `LoadBe64` and `StoreBe16` / `StoreBe32` / `StoreBe64`
//   - `AppendLe16` / `AppendLe32` / `AppendLe64` and `AppendBe16` / `AppendBe32` / `AppendBe64`
//
// Implemented strictly with portable unsigned byte shifts so callers incur zero
// strict-aliasing or unaligned-pointer UB, work identically in `constexpr`
// contexts, and remain independent of host endianness.
// =============================================================================

#include <cstdint>
#include <vector>

namespace prism {

// -----------------------------------------------------------------------------
// Little-Endian Byte-Buffer Loads & Stores
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr uint16_t LoadLe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

[[nodiscard]] constexpr uint32_t LoadLe32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

[[nodiscard]] constexpr uint64_t LoadLe64(const uint8_t* p) noexcept {
  return static_cast<uint64_t>(LoadLe32(p)) | (static_cast<uint64_t>(LoadLe32(p + 4U)) << 32U);
}

constexpr void StoreLe16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

constexpr void StoreLe32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
  p[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

constexpr void StoreLe64(uint8_t* p, uint64_t v) noexcept {
  StoreLe32(p, static_cast<uint32_t>(v & 0xFFFF'FFFFULL));
  StoreLe32(p + 4U, static_cast<uint32_t>((v >> 32U) & 0xFFFF'FFFFULL));
}

// -----------------------------------------------------------------------------
// Big-Endian Byte-Buffer Loads & Stores
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr uint16_t LoadBe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8U) | static_cast<uint16_t>(p[1]));
}

[[nodiscard]] constexpr uint32_t LoadBe32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24U) | (static_cast<uint32_t>(p[1]) << 16U) |
         (static_cast<uint32_t>(p[2]) << 8U) | static_cast<uint32_t>(p[3]);
}

[[nodiscard]] constexpr uint64_t LoadBe64(const uint8_t* p) noexcept {
  return (static_cast<uint64_t>(LoadBe32(p)) << 32U) | static_cast<uint64_t>(LoadBe32(p + 4U));
}

constexpr void StoreBe16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
  p[1] = static_cast<uint8_t>(v & 0xFFU);
}

constexpr void StoreBe32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
  p[3] = static_cast<uint8_t>(v & 0xFFU);
}

constexpr void StoreBe64(uint8_t* p, uint64_t v) noexcept {
  StoreBe32(p, static_cast<uint32_t>((v >> 32U) & 0xFFFF'FFFFULL));
  StoreBe32(p + 4U, static_cast<uint32_t>(v & 0xFFFF'FFFFULL));
}

// -----------------------------------------------------------------------------
// Byte-Vector Append Helpers
// -----------------------------------------------------------------------------

inline void AppendLe16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
}

inline void AppendLe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
}

inline void AppendLe64(std::vector<uint8_t>& out, uint64_t v) {
  AppendLe32(out, static_cast<uint32_t>(v & 0xFFFF'FFFFULL));
  AppendLe32(out, static_cast<uint32_t>((v >> 32U) & 0xFFFF'FFFFULL));
}

inline void AppendBe16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
}

inline void AppendBe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
}

inline void AppendBe64(std::vector<uint8_t>& out, uint64_t v) {
  AppendBe32(out, static_cast<uint32_t>((v >> 32U) & 0xFFFF'FFFFULL));
  AppendBe32(out, static_cast<uint32_t>(v & 0xFFFF'FFFFULL));
}

}  // namespace prism
