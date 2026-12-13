// =============================================================================
// machine/boot/fdt_builder.cpp — `libfdt`-Backed Flattened Device Tree (DTB v17)
// =============================================================================

#include "machine/boot/fdt_builder.hpp"

#include <libfdt.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace prism {
namespace {

// Doubles a sequential-write `libfdt` buffer via `fdt_resize` up to `max_bytes`.
// `libfdt`'s sequential-write format packs structure tokens from the front and
// strings backwards from the tail, so `fdt_resize` must relocate the strings
// block into the new larger allocation before swapping buffers.
bool ResizeFdtBuffer(std::vector<uint8_t>& buf, size_t max_bytes) {
  if (buf.empty() || buf.size() >= max_bytes) {
    return false;
  }

  const size_t next_size = (buf.size() > (max_bytes / 2U)) ? max_bytes : (buf.size() * 2U);
  if (next_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }

  std::vector<uint8_t> resized(next_size, 0U);
  const int rc = fdt_resize(buf.data(), resized.data(), static_cast<int>(resized.size()));
  if (rc != 0) {
    return false;
  }

  buf.swap(resized);
  return true;
}

// Executes a `libfdt` sequential-write operation (`fn()`), growing `buf`
// exponentially on `-FDT_ERR_NOSPACE` until it succeeds or hits `max_bytes`.
// `fn` must dereference `buf.data()` freshly on each invocation because
// `ResizeFdtBuffer` replaces the underlying allocation.
template <typename Fn>
bool WithGrowth(std::vector<uint8_t>& buf, size_t max_bytes, Fn&& fn) {
  while (true) {
    const int rc = fn();
    if (rc == 0) {
      return true;
    }

    if (rc != -FDT_ERR_NOSPACE || !ResizeFdtBuffer(buf, max_bytes)) {
      return false;
    }
  }
}

}  // namespace

FdtBuilder::FdtBuilder() : buf_(kInitialBufferBytes, 0U) {
  // Initialize the sequential-write blob header and immediately finalize an
  // empty memory reservation map so callers start directly at `BeginNode("")`.
  const int create_rc = fdt_create(buf_.data(), static_cast<int>(buf_.size()));
  if (create_rc != 0) {
    invalid_ = true;
    return;
  }

  const int rsv_rc = fdt_finish_reservemap(buf_.data());
  if (rsv_rc != 0) {
    invalid_ = true;
  }
}

void FdtBuilder::AppendProperty(std::string_view name, const void* data, size_t len) {
  if (invalid_ || depth_ <= 0) {
    invalid_ = true;
    return;
  }

  if (name.empty() || name.find('\0') != std::string_view::npos ||
      len > static_cast<size_t>(std::numeric_limits<int>::max())) {
    invalid_ = true;
    return;
  }

  // Never pass `nullptr` as `val` to `fdt_property(..., 0)` because `libfdt`
  // forwards `val` directly to `memcpy(dst, val, 0)`, which triggers UBSan's
  // nonnull-attribute diagnostic even for zero-length copies.
  static constexpr uint8_t kEmptyPropSentinel = 0U;
  const void* safe_data = (len == 0U) ? static_cast<const void*>(&kEmptyPropSentinel) : data;
  if (safe_data == nullptr) {
    invalid_ = true;
    return;
  }

  const std::string name_z(name);
  const int int_len = static_cast<int>(len);
  if (!WithGrowth(buf_, kMaxBufferBytes, [&]() {
        return fdt_property(buf_.data(), name_z.c_str(), safe_data, int_len);
      })) {
    invalid_ = true;
  }
}

void FdtBuilder::BeginNode(std::string_view name) {
  if (invalid_) {
    return;
  }

  // Reject embedded NUL bytes before converting to a C string for `libfdt`.
  if (name.find('\0') != std::string_view::npos) {
    invalid_ = true;
    return;
  }

  // `libfdt`'s sequential-write API does not track nesting depth or reject a
  // second top-level node, so enforce single empty-named root invariants here.
  if (depth_ == 0) {
    if (saw_root_ || !name.empty()) {
      invalid_ = true;
      return;
    }
    saw_root_ = true;
  }

  const std::string name_z(name);
  if (!WithGrowth(buf_, kMaxBufferBytes,
                  [&]() { return fdt_begin_node(buf_.data(), name_z.c_str()); })) {
    invalid_ = true;
    return;
  }

  ++depth_;
}

void FdtBuilder::EndNode() {
  if (invalid_ || depth_ <= 0) {
    invalid_ = true;
    return;
  }

  if (!WithGrowth(buf_, kMaxBufferBytes, [&]() { return fdt_end_node(buf_.data()); })) {
    invalid_ = true;
    return;
  }

  --depth_;
}

void FdtBuilder::PropEmpty(std::string_view name) {
  AppendProperty(name, nullptr, 0U);
}

void FdtBuilder::PropU32(std::string_view name, uint32_t value) {
  const fdt32_t be = cpu_to_fdt32(value);
  AppendProperty(name, &be, sizeof(be));
}

void FdtBuilder::PropU64(std::string_view name, uint64_t value) {
  const fdt64_t be = cpu_to_fdt64(value);
  AppendProperty(name, &be, sizeof(be));
}

void FdtBuilder::PropU32Array(std::string_view name, std::span<const uint32_t> values) {
  std::vector<fdt32_t> cells;
  cells.reserve(values.size());
  for (uint32_t value : values) {
    cells.push_back(cpu_to_fdt32(value));
  }

  AppendProperty(name, cells.data(), cells.size() * sizeof(fdt32_t));
}

void FdtBuilder::PropU64Array(std::string_view name, std::span<const uint64_t> values) {
  std::vector<fdt64_t> cells;
  cells.reserve(values.size());
  for (uint64_t value : values) {
    cells.push_back(cpu_to_fdt64(value));
  }

  AppendProperty(name, cells.data(), cells.size() * sizeof(fdt64_t));
}

void FdtBuilder::PropString(std::string_view name, std::string_view value) {
  // Avoid `fdt_property_string` because `std::string_view` is not guaranteed
  // NUL-terminated and the macro passes `strlen(str) + 1` as `size_t` -> `int`.
  std::string encoded;
  encoded.reserve(value.size() + 1U);
  encoded.append(value.data(), value.size());
  encoded.push_back('\0');

  AppendProperty(name, encoded.data(), encoded.size());
}

void FdtBuilder::PropStringList(std::string_view name, std::span<const std::string_view> values) {
  size_t total_len = 0U;
  for (std::string_view item : values) {
    total_len += item.size() + 1U;
  }

  std::vector<char> encoded;
  encoded.reserve(total_len);
  for (std::string_view item : values) {
    encoded.insert(encoded.end(), item.begin(), item.end());
    encoded.push_back('\0');
  }

  AppendProperty(name, encoded.data(), encoded.size());
}

void FdtBuilder::PropBytes(std::string_view name, std::span<const uint8_t> bytes) {
  AppendProperty(name, bytes.data(), bytes.size());
}

Result<std::vector<uint8_t>> FdtBuilder::Finish() const {
  if (invalid_ || !saw_root_ || depth_ != 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "FdtBuilder: unbalanced or empty Devicetree structure");
  }

  // Finalize on a copy of the sequential-write staging buffer so `Finish() const`
  // remains strictly non-mutating and idempotent across repeated invocations.
  std::vector<uint8_t> out = buf_;

  if (!WithGrowth(out, kMaxBufferBytes, [&]() { return fdt_finish(out.data()); })) {
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "FdtBuilder: libfdt failed to finalize Devicetree blob");
  }

  const size_t total_size = static_cast<size_t>(fdt_totalsize(out.data()));
  if (total_size > out.size()) {
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "FdtBuilder: finalized DTB totalsize exceeds staging buffer");
  }
  out.resize(total_size);

  // Run full structural and bounds validation on the finalized DTB before
  // handing it off to firmware/kernel loaders.
  const int check_rc = fdt_check_full(out.data(), out.size());
  if (check_rc != 0) {
    return Status::Errorf(ErrorCode::INTERNAL_ERROR,
                          "FdtBuilder: libfdt validation failed (error {})", check_rc);
  }

  return out;
}

}  // namespace prism
