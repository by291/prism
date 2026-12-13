// =============================================================================
// host/display/vnc_auth.cpp — RFC 6143 §7.2.2 VNC Authentication (DES Challenge)
// =============================================================================

#include "host/display/vnc_auth.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace prism {
namespace {

// Standard FIPS 46-3 DES permutation and substitution tables (1-based indices).
constexpr std::array<uint8_t, 64> kIp = {
    58, 50, 42, 34, 26, 18, 10, 2,  60, 52, 44, 36, 28, 20, 12, 4,  62, 54, 46, 38, 30, 22,
    14, 6,  64, 56, 48, 40, 32, 24, 16, 8,  57, 49, 41, 33, 25, 17, 9,  1,  59, 51, 43, 35,
    27, 19, 11, 3,  61, 53, 45, 37, 29, 21, 13, 5,  63, 55, 47, 39, 31, 23, 15, 7,
};

constexpr std::array<uint8_t, 64> kFp = {
    40, 8,  48, 16, 56, 24, 64, 32, 39, 7,  47, 15, 55, 23, 63, 31, 38, 6,  46, 14, 54, 22,
    62, 30, 37, 5,  45, 13, 53, 21, 61, 29, 36, 4,  44, 12, 52, 20, 60, 28, 35, 3,  43, 11,
    51, 19, 59, 27, 34, 2,  42, 10, 50, 18, 58, 26, 33, 1,  41, 9,  49, 17, 57, 25,
};

constexpr std::array<uint8_t, 48> kExpand = {
    32, 1,  2,  3,  4,  5,  4,  5,  6,  7,  8,  9,  8,  9,  10, 11, 12, 13, 12, 13, 14, 15, 16, 17,
    16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25, 24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1,
};

constexpr std::array<uint8_t, 32> kPerm = {
    16, 7, 20, 21, 29, 12, 28, 17, 1,  15, 23, 26, 5,  18, 31, 10,
    2,  8, 24, 14, 32, 27, 3,  9,  19, 13, 30, 6,  22, 11, 4,  25,
};

constexpr std::array<uint8_t, 56> kPc1 = {
    57, 49, 41, 33, 25, 17, 9,  1,  58, 50, 42, 34, 26, 18, 10, 2,  59, 51, 43,
    35, 27, 19, 11, 3,  60, 52, 44, 36, 63, 55, 47, 39, 31, 23, 15, 7,  62, 54,
    46, 38, 30, 22, 14, 6,  61, 53, 45, 37, 29, 21, 13, 5,  28, 20, 12, 4,
};

constexpr std::array<uint8_t, 48> kPc2 = {
    14, 17, 11, 24, 1,  5,  3,  28, 15, 6,  21, 10, 23, 19, 12, 4,  26, 8,  16, 7,  27, 20, 13, 2,
    41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48, 44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32,
};

constexpr std::array<uint8_t, 16> kKeyShifts = {
    1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1,
};

constexpr std::array<std::array<uint8_t, 64>, 8> kSBox = {{
    // S1
    {14, 4,  13, 1, 2,  15, 11, 8, 3, 10, 6, 12, 5,  9,  0,  7,  0,  15, 7,  4,  14, 2,
     13, 1,  10, 6, 12, 11, 9,  5, 3, 8,  4, 1,  14, 8,  13, 6,  2,  11, 15, 12, 9,  7,
     3,  10, 5,  0, 15, 12, 8,  2, 4, 9,  1, 7,  5,  11, 3,  14, 10, 0,  6,  13},
    // S2
    {15, 1,  8,  14, 6,  11, 3,  4, 9,  7,  2, 13, 12, 0,  5,  10, 3,  13, 4,  7, 15, 2,
     8,  14, 12, 0,  1,  10, 6,  9, 11, 5,  0, 14, 7,  11, 10, 4,  13, 1,  5,  8, 12, 6,
     9,  3,  2,  15, 13, 8,  10, 1, 3,  15, 4, 2,  11, 6,  7,  12, 0,  5,  14, 9},
    // S3
    {10, 0,  9,  14, 6, 3,  15, 5,  1,  13, 12, 7, 11, 4,  2,  8,  13, 7, 0,  9, 3, 4,
     6,  10, 2,  8,  5, 14, 12, 11, 15, 1,  13, 6, 4,  9,  8,  15, 3,  0, 11, 1, 2, 12,
     5,  10, 14, 7,  1, 10, 13, 0,  6,  9,  8,  7, 4,  15, 14, 3,  11, 5, 2,  12},
    // S4
    {7, 13, 14, 3, 0, 6,  9, 10, 1,  2, 8,  5, 11, 12, 4,  15, 13, 8,  11, 5, 6, 15,
     0, 3,  4,  7, 2, 12, 1, 10, 14, 9, 10, 6, 9,  0,  12, 11, 7,  13, 15, 1, 3, 14,
     5, 2,  8,  4, 3, 15, 0, 6,  10, 1, 13, 8, 9,  4,  5,  11, 12, 7,  2,  14},
    // S5
    {2,  12, 4, 1,  7,  10, 11, 6, 8, 5,  3, 15, 13, 0,  14, 9,  14, 11, 2,  12, 4,  7,
     13, 1,  5, 0,  15, 10, 3,  9, 8, 6,  4, 2,  1,  11, 10, 13, 7,  8,  15, 9,  12, 5,
     6,  3,  0, 14, 11, 8,  12, 7, 1, 14, 2, 13, 6,  15, 0,  9,  10, 4,  5,  3},
    // S6
    {12, 1,  10, 15, 9,  2,  6, 8,  0, 13, 3,  4,  14, 7,  5, 11, 10, 15, 4, 2, 7, 12,
     9,  5,  6,  1,  13, 14, 0, 11, 3, 8,  9,  14, 15, 5,  2, 8,  12, 3,  7, 0, 4, 10,
     1,  13, 11, 6,  4,  3,  2, 12, 9, 5,  15, 10, 11, 14, 1, 7,  6,  0,  8, 13},
    // S7
    {4, 11, 2,  14, 15, 0,  8,  13, 3, 12, 9,  7, 5,  10, 6,  1,  13, 0,  11, 7,  4, 9,
     1, 10, 14, 3,  5,  12, 2,  15, 8, 6,  1,  4, 11, 13, 12, 3,  7,  14, 10, 15, 6, 8,
     0, 5,  9,  2,  6,  11, 13, 8,  1, 4,  10, 7, 9,  5,  0,  15, 14, 2,  3,  12},
    // S8
    {13, 2, 8,  4, 6, 15, 11, 1,  10, 9,  3, 14, 5,  0,  12, 7,  1,  15, 13, 8, 10, 3,
     7,  4, 12, 5, 6, 11, 0,  14, 9,  2,  7, 11, 4,  1,  9,  12, 14, 2,  0,  6, 10, 13,
     15, 3, 5,  8, 2, 1,  14, 7,  4,  10, 8, 13, 15, 12, 9,  0,  3,  5,  6,  11},
}};

template <size_t N>
uint64_t PermuteBits(uint64_t input, unsigned input_bits,
                     const std::array<uint8_t, N>& table) noexcept {
  uint64_t out = 0ULL;
  for (size_t i = 0U; i < N; ++i) {
    const unsigned src_shift = input_bits - static_cast<unsigned>(table[i]);
    out = (out << 1U) | ((input >> src_shift) & 1ULL);
  }
  return out;
}

uint32_t RotateLeft28(uint32_t val, uint8_t shift) noexcept {
  return ((val << shift) | (val >> (28U - shift))) & 0x0FFFFFFFU;
}

uint64_t LoadBe64(std::span<const uint8_t, 8> bytes) noexcept {
  uint64_t v = 0ULL;
  for (size_t i = 0U; i < 8U; ++i) {
    v = (v << 8U) | static_cast<uint64_t>(bytes[i]);
  }
  return v;
}

std::array<uint8_t, 8> StoreBe64(uint64_t v) noexcept {
  std::array<uint8_t, 8> out{};
  for (size_t i = 0U; i < 8U; ++i) {
    out[7U - i] = static_cast<uint8_t>(v & 0xFFULL);
    v >>= 8U;
  }
  return out;
}

uint8_t ReverseByteBits(uint8_t b) noexcept {
  b = static_cast<uint8_t>(((b & 0xF0U) >> 4U) | ((b & 0x0FU) << 4U));
  b = static_cast<uint8_t>(((b & 0xCCU) >> 2U) | ((b & 0x33U) << 2U));
  b = static_cast<uint8_t>(((b & 0xAAU) >> 1U) | ((b & 0x55U) << 1U));
  return b;
}

uint32_t Feistel(uint32_t r, uint64_t subkey) noexcept {
  const uint64_t expanded = PermuteBits(static_cast<uint64_t>(r), 32U, kExpand) ^ subkey;

  uint32_t s_out = 0U;
  for (size_t i = 0U; i < 8U; ++i) {
    const uint8_t chunk = static_cast<uint8_t>((expanded >> (42U - i * 6U)) & 0x3FU);
    const uint8_t row = static_cast<uint8_t>(((chunk & 0x20U) >> 4U) | (chunk & 0x01U));
    const uint8_t col = static_cast<uint8_t>((chunk >> 1U) & 0x0FU);
    s_out = (s_out << 4U) | static_cast<uint32_t>(kSBox[i][row * 16U + col]);
  }

  return static_cast<uint32_t>(PermuteBits(static_cast<uint64_t>(s_out), 32U, kPerm));
}

}  // namespace

std::array<uint8_t, 8> DesEncryptBlock(std::span<const uint8_t, 8> key,
                                       std::span<const uint8_t, 8> plaintext) noexcept {
  const uint64_t key56 = PermuteBits(LoadBe64(key), 64U, kPc1);
  uint32_t c = static_cast<uint32_t>((key56 >> 28U) & 0x0FFFFFFFULL);
  uint32_t d = static_cast<uint32_t>(key56 & 0x0FFFFFFFULL);

  std::array<uint64_t, 16> subkeys{};
  for (size_t round = 0U; round < 16U; ++round) {
    c = RotateLeft28(c, kKeyShifts[round]);
    d = RotateLeft28(d, kKeyShifts[round]);
    const uint64_t cd = (static_cast<uint64_t>(c) << 28U) | static_cast<uint64_t>(d);
    subkeys[round] = PermuteBits(cd, 56U, kPc2);
  }

  const uint64_t permuted = PermuteBits(LoadBe64(plaintext), 64U, kIp);
  uint32_t l = static_cast<uint32_t>(permuted >> 32U);
  uint32_t r = static_cast<uint32_t>(permuted & 0xFFFFFFFFULL);

  for (size_t round = 0U; round < 16U; ++round) {
    const uint32_t next_r = l ^ Feistel(r, subkeys[round]);
    l = r;
    r = next_r;
  }

  // Note the standard final swap (`R16 || L16`) prior to `FP`.
  const uint64_t pre_fp = (static_cast<uint64_t>(r) << 32U) | static_cast<uint64_t>(l);
  return StoreBe64(PermuteBits(pre_fp, 64U, kFp));
}

std::array<uint8_t, 16> VncEncryptChallenge(std::string_view password,
                                            std::span<const uint8_t, 16> challenge) noexcept {
  // RFC 6143 §7.2.2 VNC key derivation: truncate or zero-pad password to 8
  // bytes and reverse the bit order of every byte before standard DES.
  std::array<uint8_t, 8> vnc_key{};
  const size_t n = std::min<size_t>(password.size(), vnc_key.size());
  for (size_t i = 0U; i < n; ++i) {
    vnc_key[i] = ReverseByteBits(static_cast<uint8_t>(password[i]));
  }

  const std::array<uint8_t, 8> blk0 = DesEncryptBlock(vnc_key, challenge.first<8>());
  const std::array<uint8_t, 8> blk1 = DesEncryptBlock(vnc_key, challenge.last<8>());

  std::array<uint8_t, 16> response{};
  std::copy(blk0.begin(), blk0.end(), response.begin());
  std::copy(blk1.begin(), blk1.end(), response.begin() + 8);
  return response;
}

bool ConstantTimeEquals16(std::span<const uint8_t, 16> a, std::span<const uint8_t, 16> b) noexcept {
  uint8_t diff = 0U;
  for (size_t i = 0U; i < 16U; ++i) {
    diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(a[i] ^ b[i]));
  }
  return diff == 0U;
}

}  // namespace prism
