#pragma once

// =============================================================================
// host/fs/share_config.hpp — VirtIO-fs Host Share Configuration & CLI Parser
// =============================================================================
//
// Parses and validates repeatable `--share <host_dir>[:<tag>][:ro|:rw]` specs:
//   - `<host_dir>`              -> tag = "host", read_only = false
//   - `<host_dir>:ro` / `:rw`   -> tag = "host", read_only = true / false
//   - `<host_dir>:<tag>`        -> tag = <tag>,  read_only = false
//   - `<host_dir>:<tag>:ro|rw`  -> tag = <tag>,  read_only = true / false
//
// Enforces VirtIO-fs tag constraints (`1..36` bytes, no NUL/slash/whitespace),
// duplicate tag rejection, maximum share count (`4`, Slots `4..7`), and host
// directory existence checks.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace prism {

// Maximum number of concurrent VirtIO-fs shares on VirtIO-MMIO (Slots 4..7)
// vs. VirtIO-PCI (Bus 0 endpoint slots).
inline constexpr size_t kMaxVirtioFsShares = 4U;
inline constexpr size_t kMaxVirtioFsSharesPci = 16U;

// VirtIO-fs multi-queue and PCI DAX cache window sizing limits shared between
// `VirtioFsBackend`, host share configuration, board wiring, and CLI parsing.
inline constexpr uint32_t kVirtioFsMaxRequestQueues = 16U;
inline constexpr uint32_t kVirtioFsAutoMaxQueues = 4U;
inline constexpr uint32_t kVirtioFsDefaultDaxMb = 64U;
inline constexpr uint32_t kVirtioFsMinDaxMb = 2U;
inline constexpr uint32_t kVirtioFsMaxDaxMb = 1024U;

// Parsed configuration for a single VirtIO-fs host shared directory.
struct ShareConfig {
  std::string host_path;
  std::string tag = "host";
  bool read_only = false;
};

// Parses one `--share` CLI specification into a `ShareConfig` without touching
// the host filesystem yet (existence is validated in `ValidateShareConfigs`).
Result<ShareConfig> ParseShareOption(std::string_view spec);

// Validates a list of `ShareConfig` entries: checks count <= `max_shares`,
// tag validity and uniqueness, and that every `host_path` exists and is a directory.
Status ValidateShareConfigs(const std::vector<ShareConfig>& shares,
                            size_t max_shares = kMaxVirtioFsShares);

}  // namespace prism
