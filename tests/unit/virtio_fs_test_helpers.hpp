#pragma once

// =============================================================================
// tests/unit/virtio_fs_test_helpers.hpp — Shared VirtIO-fs & FUSE Test Helpers
// =============================================================================

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "host/fs/fuse_protocol.hpp"

namespace prism::test_virtio_fs {

namespace fs = std::filesystem;

inline constexpr uint64_t kTestDramBase = 0x8000'0000ULL;
inline constexpr uint32_t kTestFsIrq = 5U;

// RAII temporary directory automatically cleaned up at test teardown.
class TempDir {
 public:
  explicit TempDir(std::string_view prefix) {
    const fs::path base = fs::temp_directory_path();
    std::string tmpl = (base / (std::string(prefix) + "_XXXXXX")).string();
    char* const created = ::mkdtemp(tmpl.data());
    EXPECT_NE(created, nullptr);
    path_ = fs::path(tmpl);
  }

  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  const fs::path& Path() const noexcept { return path_; }
  std::string Str() const { return path_.string(); }

 private:
  fs::path path_;
};

// Serializes a FUSE request (`FuseInHeader` + raw body bytes).
inline std::vector<uint8_t> BuildFuseReq(uint32_t opcode, uint64_t unique, uint64_t nodeid,
                                         std::span<const uint8_t> body = {}) {
  fuse::FuseInHeader hdr{};
  hdr.len = static_cast<uint32_t>(sizeof(fuse::FuseInHeader) + body.size());
  hdr.opcode = opcode;
  hdr.unique = unique;
  hdr.nodeid = nodeid;

  std::vector<uint8_t> buf(hdr.len);
  std::memcpy(buf.data(), &hdr, sizeof(hdr));
  if (!body.empty()) {
    std::memcpy(buf.data() + sizeof(hdr), body.data(), body.size());
  }
  return buf;
}

template <typename T>
void AppendPod(std::vector<uint8_t>& buf, const T& val) {
  const size_t off = buf.size();
  buf.resize(off + sizeof(T));
  std::memcpy(buf.data() + off, &val, sizeof(T));
}

inline void AppendCString(std::vector<uint8_t>& buf, std::string_view str) {
  buf.insert(buf.end(), str.begin(), str.end());
  buf.push_back(0U);
}

inline fuse::FuseOutHeader ParseOutHeader(const std::vector<uint8_t>& out) {
  EXPECT_GE(out.size(), sizeof(fuse::FuseOutHeader));
  fuse::FuseOutHeader hdr{};
  std::memcpy(&hdr, out.data(), sizeof(hdr));
  EXPECT_EQ(hdr.len, out.size());
  return hdr;
}

template <typename T>
T ParseOutBody(const std::vector<uint8_t>& out, size_t payload_offset = 0U) {
  EXPECT_GE(out.size(), sizeof(fuse::FuseOutHeader) + payload_offset + sizeof(T));
  T val{};
  std::memcpy(&val, out.data() + sizeof(fuse::FuseOutHeader) + payload_offset, sizeof(T));
  return val;
}

inline std::string ReadHostFile(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

inline void WriteHostFile(const fs::path& p, std::string_view content) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

}  // namespace prism::test_virtio_fs
