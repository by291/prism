// =============================================================================
// host/net/net_config.cpp — User-Mode Networking & Port Forwarding Config Parsers
// =============================================================================

#include "host/net/net_config.hpp"

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

#include <fmt/format.h>

namespace prism {
namespace {

bool ParsePort(std::string_view text, uint16_t& out_port) noexcept {
  if (text.empty()) {
    return false;
  }

  unsigned int value = 0U;
  const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || ptr != text.data() + text.size() || value > 65535U) {
    return false;
  }

  out_port = static_cast<uint16_t>(value);
  return true;
}

}  // namespace

bool ParseIpv4(std::string_view text, uint32_t& out_ip) noexcept {
  uint32_t result = 0U;
  size_t pos = 0U;

  for (int octet = 0; octet < 4; ++octet) {
    const size_t dot = (octet < 3) ? text.find('.', pos) : text.size();
    if (octet < 3 && dot == std::string_view::npos) {
      return false;
    }

    const std::string_view part = text.substr(pos, dot - pos);
    if (part.empty() || part.size() > 3U) {
      return false;
    }

    unsigned int val = 0U;
    const auto [ptr, ec] = std::from_chars(part.data(), part.data() + part.size(), val);
    if (ec != std::errc{} || ptr != part.data() + part.size() || val > 255U) {
      return false;
    }

    result = (result << 8) | static_cast<uint32_t>(val);
    pos = dot + 1U;
  }

  out_ip = result;
  return true;
}

std::string FormatIpv4(uint32_t ip) {
  return fmt::format("{}.{}.{}.{}", (ip >> 24) & 0xFFU, (ip >> 16) & 0xFFU, (ip >> 8) & 0xFFU,
                     ip & 0xFFU);
}

Result<HostFwdRule> ParseHostFwdRule(std::string_view spec) {
  // Expected syntax: `tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>`.
  const size_t proto_sep = spec.find(':');
  if (proto_sep == std::string_view::npos) {
    return Status::Errorf(
        ErrorCode::INVALID_ARGUMENT,
        "Invalid hostfwd '{}' (expected tcp:[bind_addr]:host_port-[guest_ip]:guest_port)", spec);
  }

  const std::string_view proto = spec.substr(0U, proto_sep);
  if (proto != "tcp") {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Unsupported hostfwd protocol '{}' (only 'tcp' is currently supported)",
                          proto);
  }

  const std::string_view rest = spec.substr(proto_sep + 1U);
  const size_t dash = rest.find('-');
  if (dash == std::string_view::npos) {
    return Status::Errorf(
        ErrorCode::INVALID_ARGUMENT,
        "Invalid hostfwd '{}': missing '-' separator between host and guest endpoints", spec);
  }

  const std::string_view host_part = rest.substr(0U, dash);
  const std::string_view guest_part = rest.substr(dash + 1U);

  const size_t host_colon = host_part.rfind(':');
  const size_t guest_colon = guest_part.rfind(':');
  if (host_colon == std::string_view::npos || guest_colon == std::string_view::npos) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Invalid hostfwd '{}': missing ':' before port number", spec);
  }

  HostFwdRule rule{};
  const std::string_view bind_addr = host_part.substr(0U, host_colon);
  if (!bind_addr.empty()) {
    uint32_t parsed_ip = 0U;
    if (!ParseIpv4(bind_addr, parsed_ip)) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Invalid hostfwd bind IPv4 address '{}'",
                            bind_addr);
    }
    rule.bind_addr = std::string(bind_addr);
  }

  if (!ParsePort(host_part.substr(host_colon + 1U), rule.host_port)) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Invalid hostfwd host port in '{}'", spec);
  }

  const std::string_view guest_ip = guest_part.substr(0U, guest_colon);
  if (!guest_ip.empty()) {
    uint32_t parsed_ip = 0U;
    if (!ParseIpv4(guest_ip, parsed_ip)) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Invalid hostfwd guest IPv4 address '{}'",
                            guest_ip);
    }
    rule.guest_ip = std::string(guest_ip);
  }

  if (!ParsePort(guest_part.substr(guest_colon + 1U), rule.guest_port) || rule.guest_port == 0U) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Invalid hostfwd guest port in '{}' (must be 1..65535)", spec);
  }

  return rule;
}

Status ParseNetOption(std::string_view spec, bool& enable_user_net_out) {
  if (spec.empty() || spec == "none") {
    enable_user_net_out = false;
    return Status::Ok();
  }

  if (spec == "user") {
    enable_user_net_out = true;
    return Status::Ok();
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                        "Invalid --net value '{}' (expected 'none' or 'user'; pass port forwards "
                        "via repeatable --hostfwd <spec>)",
                        spec);
}

}  // namespace prism
