// =============================================================================
// machine/board_factory.cpp — Multi-Arch Board Validation & Instantiation
// =============================================================================

#include "machine/board_factory.hpp"

#include <memory>
#include <string_view>
#include <utility>

#include "core/arch/riscv/isa_config.hpp"
#include "machine/boards/arm_virt/arm_virt_board.hpp"
#include "machine/boards/sifive_u/sifive_u_board.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"
#include "machine/boards/virt/virt_board.hpp"
#include "machine/machine.hpp"
#include "machine/platform_config.hpp"

namespace prism {

uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept {
  if (arch == GuestArch::RISCV64 && kind == BoardKind::SIFIVE_U) {
    return sifive_u_map::kDefaultHarts;
  }

  return 1U;
}

Status ValidateBoardConfig(const MachineConfig& cfg) {
  if (cfg.platform.arch == GuestArch::AARCH64) {
    switch (cfg.platform.board_kind) {
      case BoardKind::SIFIVE_U:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "aarch64: board 'sifive_u' is only supported for --arch riscv64");
      case BoardKind::VIRT: {
        if (cfg.platform.num_cpus == 0U || cfg.platform.num_cpus > kMaxCpus) {
          return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                                "aarch64 virt: --smp must be in range 1..{} (got {})", kMaxCpus,
                                cfg.platform.num_cpus);
        }
        if (!cfg.boot.bios_path.empty()) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --bios is not supported (built-in PSCI 1.1 boots --kernel directly)");
        }
        if (cfg.platform.aia_mode != AiaMode::NONE) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "aarch64 virt: --aia is RISC-V only (board uses ARM GICv3)");
        }
        if (!cfg.boot.disk_path.empty()) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --drive (VirtIO-blk) is not yet enabled on ARM64 virt");
        }
        if (cfg.platform.net_mode != MachineConfig::NetMode::NONE) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "aarch64 virt: --net (VirtIO-net) is not yet enabled on ARM64 virt");
        }
        if (!cfg.platform.vnc_listen.empty()) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --vnc (VirtIO-GPU/Input) is not yet enabled on ARM64 virt");
        }
        if (!cfg.platform.audio_spec.empty() && cfg.platform.audio_spec != "none") {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --audio (VirtIO-snd) is not yet enabled on ARM64 virt");
        }
        if (!cfg.platform.shares.empty()) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --share (VirtIO-fs) is not yet enabled on ARM64 virt");
        }
        if (cfg.platform.console_mode == MachineConfig::ConsoleMode::VIRTIO ||
            cfg.platform.console_virtio_explicit) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --console virtio is not yet enabled (use PL011 UART)");
        }
        if (cfg.platform.virtio_transport_explicit) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "aarch64 virt: --virtio-transport is not yet enabled on ARM64 virt");
        }
        return Status::Ok();
      }
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                          static_cast<int>(cfg.platform.board_kind));
  }

  if (cfg.platform.arch != GuestArch::RISCV64) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown guest architecture ({})",
                          static_cast<int>(cfg.platform.arch));
  }

  // Validate RV64 board constraints before parsing ISA or allocating host I/O.
  switch (cfg.platform.board_kind) {
    case BoardKind::VIRT: {
      if (cfg.platform.num_cpus == 0U || cfg.platform.num_cpus > kMaxCpus) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "MachineConfig::platform.num_cpus must be in range 1..{} (got {})",
                              kMaxCpus, cfg.platform.num_cpus);
      }
      break;
    }

    case BoardKind::SIFIVE_U: {
      if (cfg.platform.num_cpus < sifive_u_map::kMinHarts ||
          cfg.platform.num_cpus > sifive_u_map::kMaxHarts) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "sifive_u: invalid --smp {} (supported range is {}..{}, "
                              "Hart 0 = E51 monitor, Harts 1..N-1 = U54)",
                              cfg.platform.num_cpus, sifive_u_map::kMinHarts,
                              sifive_u_map::kMaxHarts);
      }
      if (cfg.platform.aia_mode != AiaMode::NONE) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --aia is not supported (FU540 uses a 53-source PLIC)");
      }
      if (!cfg.platform.vnc_listen.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --vnc (VirtIO-GPU/Input) is not supported on this board");
      }
      if (!cfg.platform.shares.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --share (VirtIO-fs) is not supported on this board");
      }
      if (!cfg.platform.audio_spec.empty() && cfg.platform.audio_spec != "none") {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --audio (VirtIO-snd) is not supported on this board");
      }
      if (cfg.platform.console_mode == MachineConfig::ConsoleMode::VIRTIO ||
          cfg.platform.console_virtio_explicit) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --console virtio is not supported (use SiFive UART0)");
      }
      if (cfg.platform.virtio_transport_explicit) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --virtio-transport is not supported on this board");
      }
      break;
    }

    default:
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                            static_cast<int>(cfg.platform.board_kind));
  }

  // Validate RV64 ISA string upfront so invalid or unimplemented extensions
  // (e.g. `V`) fail fast before creating host sockets/VNC/audio backends.
  const std::string_view isa_text =
      cfg.platform.isa_str.empty() ? kDefaultRiscv64Isa : std::string_view(cfg.platform.isa_str);
  auto isa_res = IsaConfig::Parse(isa_text);
  if (!isa_res.IsOk()) {
    return isa_res.GetStatus();
  }
  if (isa_res.Value().UnimplementedMask() != 0ULL) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Machine: unimplemented RV64 ISA extension(s) requested: {}",
                          isa_res.Value().FormatUnimplemented());
  }

  return Status::Ok();
}

Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg) {
  if (cfg.arch == GuestArch::AARCH64) {
    switch (cfg.kind) {
      case BoardKind::SIFIVE_U:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "aarch64: board 'sifive_u' is only supported for --arch riscv64");
      case BoardKind::VIRT: {
        auto res = ArmVirtBoard::Create(cfg);
        if (!res.IsOk()) {
          return res.GetStatus();
        }
        return std::unique_ptr<PlatformBoard>(std::move(res).Value());
      }
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                          static_cast<int>(cfg.kind));
  }

  if (cfg.arch != GuestArch::RISCV64) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown guest architecture ({})",
                          static_cast<int>(cfg.arch));
  }

  switch (cfg.kind) {
    case BoardKind::VIRT: {
      auto res = VirtBoard::Create(cfg);
      if (!res.IsOk()) {
        return res.GetStatus();
      }
      return std::unique_ptr<PlatformBoard>(std::move(res).Value());
    }

    case BoardKind::SIFIVE_U: {
      auto res = SifiveUBoard::Create(cfg);
      if (!res.IsOk()) {
        return res.GetStatus();
      }
      return std::unique_ptr<PlatformBoard>(std::move(res).Value());
    }
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                        static_cast<int>(cfg.kind));
}

}  // namespace prism
