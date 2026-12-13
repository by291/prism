// =============================================================================
// host/display/vnc_config.cpp — VNC Server & Display Resolution CLI Parsing
// =============================================================================

#include "host/display/vnc_config.hpp"

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

namespace prism {
namespace {

bool ParseUnsignedU32(std::string_view text, uint32_t& out) noexcept {
  if (text.empty()) {
    return false;
  }

  uint32_t val = 0U;
  const char* const begin = text.data();
  const char* const end = text.data() + text.size();
  const auto res = std::from_chars(begin, end, val);
  if (res.ec != std::errc{} || res.ptr != end) {
    return false;
  }

  out = val;
  return true;
}

}  // namespace

Result<VncConfig> ParseVncOption(std::string_view spec) {
  if (spec.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "empty --vnc specification (expected <port|host:port>[,password=<pwd>])");
  }

  VncConfig cfg{};

  // Split optional comma-separated options (e.g. `5901,password=prism`).
  const size_t first_comma = spec.find(',');
  const std::string_view addr_part =
      (first_comma == std::string_view::npos) ? spec : spec.substr(0U, first_comma);
  if (addr_part.empty()) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "missing listen address in --vnc '{}'",
                          spec);
  }

  std::string_view port_str = addr_part;
  const size_t colon = addr_part.rfind(':');
  if (colon != std::string_view::npos) {
    const std::string_view host_part = addr_part.substr(0U, colon);
    port_str = addr_part.substr(colon + 1U);
    if (!host_part.empty()) {
      cfg.bind_host = std::string(host_part);
    }
  }

  uint32_t port_u32 = 0U;
  if (!ParseUnsignedU32(port_str, port_u32) || port_u32 > 65535U) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --vnc port in '{}': expected 0..65535", spec);
  }
  cfg.port = static_cast<uint16_t>(port_u32);

  if (first_comma != std::string_view::npos) {
    size_t pos = first_comma + 1U;
    while (pos <= spec.size()) {
      const size_t next = spec.find(',', pos);
      const std::string_view opt =
          (next == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, next - pos);
      if (opt.starts_with("password=")) {
        const std::string_view pwd = opt.substr(9U);
        if (pwd.empty()) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "invalid --vnc option: password must not be empty");
        }
        cfg.password = std::string(pwd);
      } else {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "unknown --vnc option '{}' (supported: password=<pwd>)", opt);
      }

      if (next == std::string_view::npos) {
        break;
      }
      pos = next + 1U;
    }
  }

  return cfg;
}

Status ParseDisplayResolution(std::string_view spec, uint32_t& out_width, uint32_t& out_height) {
  const size_t sep = spec.find_first_of("xX");
  if (sep == std::string_view::npos || sep == 0U || sep + 1U >= spec.size()) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --display '{}': expected <width>x<height> (e.g. 1024x768)",
                          spec);
  }

  uint32_t w = 0U;
  uint32_t h = 0U;
  if (!ParseUnsignedU32(spec.substr(0U, sep), w) || !ParseUnsignedU32(spec.substr(sep + 1U), h)) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --display '{}': width and height must be positive integers",
                          spec);
  }

  if (w < VncConfig::kMinWidth || w > VncConfig::kMaxWidth || h < VncConfig::kMinHeight ||
      h > VncConfig::kMaxHeight) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --display '{}': dimensions must lie within {}x{}..{}x{}", spec,
                          VncConfig::kMinWidth, VncConfig::kMinHeight, VncConfig::kMaxWidth,
                          VncConfig::kMaxHeight);
  }

  if ((w & 1U) != 0U || (h & 1U) != 0U) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --display '{}': width and height must be even", spec);
  }

  out_width = w;
  out_height = h;
  return Status::Ok();
}

}  // namespace prism
