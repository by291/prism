// =============================================================================
// core/mmu/io_port_space.cpp — 16-Bit x86 I/O Port Bus & Range Dispatch
// =============================================================================

#include "core/mmu/io_port_space.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr bool IsValidPortSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U;
}

}  // namespace

Status IoPortSpace::RegisterPortRange(uint16_t base, uint32_t count, IoPortDevice* dev) {
  if (dev == nullptr || count == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "I/O port device must be non-null with non-zero port count");
  }

  // Subtract `base` from `kPortSpaceSize` rather than adding `base + count` so
  // huge `count` values near `UINT32_MAX` cannot overflow 32-bit arithmetic.
  if (count > kPortSpaceSize - static_cast<uint32_t>(base)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "I/O port range exceeds 16-bit port space (0x10000)");
  }

  // Maintain `port_ranges_` sorted by ascending `base` and pairwise disjoint so
  // `FindPortRange` resolves hits via O(log N) binary search.
  const auto insert_pos =
      std::lower_bound(port_ranges_.begin(), port_ranges_.end(), base,
                       [](const IoPortRange& range, uint16_t key) { return range.base < key; });

  if (insert_pos != port_ranges_.begin()) {
    const IoPortRange& prev = *std::prev(insert_pos);
    if (RangesOverlap(prev.base, prev.count, base, count)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "I/O port range overlaps existing port range");
    }
  }

  if (insert_pos != port_ranges_.end()) {
    if (RangesOverlap(base, count, insert_pos->base, insert_pos->count)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "I/O port range overlaps existing port range");
    }
  }

  port_ranges_.insert(insert_pos, IoPortRange{base, count, dev});
  return Status::Ok();
}

const IoPortRange* IoPortSpace::FindPortRange(uint16_t port, uint8_t size) const noexcept {
  if (!IsValidPortSize(size) || port_ranges_.empty()) {
    return nullptr;
  }

  // Because `port_ranges_` is strictly sorted and pairwise disjoint by `base`,
  // only the predecessor of the first range with `base > port` can contain it.
  const auto it =
      std::upper_bound(port_ranges_.begin(), port_ranges_.end(), port,
                       [](uint16_t key, const IoPortRange& range) { return key < range.base; });
  if (it == port_ranges_.begin()) {
    return nullptr;
  }

  const IoPortRange& candidate = *std::prev(it);
  const uint32_t offset = static_cast<uint32_t>(port) - static_cast<uint32_t>(candidate.base);

  // Overflow-safe check also rejects 16-bit wraparound past `0xFFFF` because
  // `candidate.base + candidate.count <= kPortSpaceSize` was enforced at registration.
  if (offset < candidate.count && static_cast<uint32_t>(size) <= candidate.count - offset) {
    return &candidate;
  }

  return nullptr;
}

uint32_t IoPortSpace::ReadCore(uint16_t port, uint8_t size, bool peek) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  const uint32_t mask = static_cast<uint32_t>(WidthMask(size));
  if (const IoPortRange* range = FindPortRange(port, size)) {
    const uint16_t offset = static_cast<uint16_t>(port - range->base);
    const uint32_t raw =
        peek ? range->dev->PeekPort(offset, size) : range->dev->ReadPort(offset, size);
    return raw & mask;
  }

  // Standard x86 floating-bus semantics: unmapped, straddling, and wrapping
  // port reads return all-ones (`0xFF`, `0xFFFF`, or `0xFFFF'FFFF`).
  return mask;
}

uint32_t IoPortSpace::Read(uint16_t port, uint8_t size) {
  return ReadCore(port, size, /*peek=*/false);
}

uint32_t IoPortSpace::Peek(uint16_t port, uint8_t size) {
  return ReadCore(port, size, /*peek=*/true);
}

void IoPortSpace::Write(uint16_t port, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size)) {
    return;
  }

  if (const IoPortRange* range = FindPortRange(port, size)) {
    const uint16_t offset = static_cast<uint16_t>(port - range->base);
    range->dev->WritePort(offset, size, value & static_cast<uint32_t>(WidthMask(size)));
  }
}

bool IoPortSpace::IsPortMapped(uint16_t port, uint8_t size) const noexcept {
  return FindPortRange(port, size) != nullptr;
}

void IoPortSpace::ResetAll() {
  // Deduplicate devices registered across multiple disjoint port ranges so each
  // peripheral is reset exactly once in ascending port-range order.
  std::vector<IoPortDevice*> reset_devices;
  reset_devices.reserve(port_ranges_.size());
  for (const IoPortRange& range : port_ranges_) {
    if (std::find(reset_devices.begin(), reset_devices.end(), range.dev) == reset_devices.end()) {
      reset_devices.push_back(range.dev);
      range.dev->Reset();
    }
  }
}

}  // namespace prism
