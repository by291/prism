#pragma once

// =============================================================================
// host/display/vnc_config.hpp — VNC Server & Display Resolution CLI Parsing
// =============================================================================
//
// Parses and validates `--vnc <port|host:port>` (including ephemeral `:0` /
// `127.0.0.1:0` for conflict-free tests) and `--display <WxH>` (default
// `1024x768`, bounded to `320x200..3840x2160` with even dimensions).
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>

#include "core/status.hpp"

namespace prism {

// Parsed host VNC server and initial scanout configuration.
struct VncConfig {
  static constexpr uint32_t kDefaultWidth = 1024U;
  static constexpr uint32_t kDefaultHeight = 768U;
  static constexpr uint32_t kMinWidth = 320U;
  static constexpr uint32_t kMinHeight = 200U;
  static constexpr uint32_t kMaxWidth = 3840U;
  static constexpr uint32_t kMaxHeight = 2160U;

  std::string bind_host = "127.0.0.1";
  uint16_t port = 5900U;
  uint32_t width = kDefaultWidth;
  uint32_t height = kDefaultHeight;
  // Optional RFC 6143 §7.2.2 `VncAuth` password (empty = `SecurityType::None`).
  // Standard VNC DES auth uses up to 8 bytes (truncated/zero-padded if needed).
  std::string password;
};

// Parses `--vnc` listen spec (`<port|host:port>[,password=<pwd>]`).
// Bare port or `:<port>` binds `127.0.0.1`; port `0` selects an ephemeral OS port.
Result<VncConfig> ParseVncOption(std::string_view spec);

// Parses `--display <WxH>` into validated even dimensions within `320x200..3840x2160`.
Status ParseDisplayResolution(std::string_view spec, uint32_t& out_width, uint32_t& out_height);

}  // namespace prism
