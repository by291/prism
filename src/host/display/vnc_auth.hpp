#pragma once

// =============================================================================
// host/display/vnc_auth.hpp — RFC 6143 §7.2.2 VNC Authentication (DES Challenge)
// =============================================================================
//
// Pure C++20 implementation of standard single-block DES (FIPS 46-3) and the
// RFC 6143 §7.2.2 VNC Authentication (`SecurityType = 2`) challenge-response
// transform (bit-reversed 8-byte password key encrypting a 16-byte random
// challenge across two independent 8-byte ECB blocks).
//
// Zero external cryptographic dependencies; used exclusively for RFB 3.8
// `VncAuth` compatibility (required by macOS built-in Screen Sharing.app).
// =============================================================================

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace prism {

// Encrypts a single 8-byte plaintext block with a standard 8-byte DES key
// (FIPS 46-3 bit numbering, exposed for NIST known-answer unit testing).
std::array<uint8_t, 8> DesEncryptBlock(std::span<const uint8_t, 8> key,
                                       std::span<const uint8_t, 8> plaintext) noexcept;

// Computes the 16-byte RFC 6143 §7.2.2 VNC Authentication response for
// `password` (truncated or zero-padded to 8 bytes with per-byte bit reversal)
// and a 16-byte server challenge.
std::array<uint8_t, 16> VncEncryptChallenge(std::string_view password,
                                            std::span<const uint8_t, 16> challenge) noexcept;

// Constant-time equality comparison over two 16-byte authentication buffers.
bool ConstantTimeEquals16(std::span<const uint8_t, 16> a, std::span<const uint8_t, 16> b) noexcept;

}  // namespace prism
