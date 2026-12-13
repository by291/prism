// =============================================================================
// machine/board_factory.cpp — Board Validation & Polymorphic Instantiation
// =============================================================================

#include "machine/board_factory.hpp"

#include <memory>
#include <utility>

#include "core/platform_config.hpp"
#include "core/sifive_u_map.hpp"
#include "machine/machine.hpp"
#include "machine/sifive_u_board.hpp"
#include "machine/virt_board.hpp"

namespace prism {

Status ValidateBoardConfig(const MachineConfig& cfg) {
  switch (cfg.platform.board_kind) {
    case BoardKind::VIRT: {
      if (cfg.platform.num_harts == 0U || cfg.platform.num_harts > kMaxHarts) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "MachineConfig::platform.num_harts must be in range 1..{} (got {})",
                              kMaxHarts, cfg.platform.num_harts);
      }
      return Status::Ok();
    }

    case BoardKind::SIFIVE_U: {
      if (cfg.platform.num_harts < sifive_u_map::kMinHarts ||
          cfg.platform.num_harts > sifive_u_map::kMaxHarts) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "sifive_u: invalid --smp {} (supported range is {}..{}, "
                              "Hart 0 = E51 monitor, Harts 1..N-1 = U54)",
                              cfg.platform.num_harts, sifive_u_map::kMinHarts,
                              sifive_u_map::kMaxHarts);
      }
      if (cfg.platform.aia_mode != AiaMode::NONE) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --aia is not supported (FU540 uses a 53-source PLIC)");
      }
      if (!cfg.boot.disk_path.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --disk (VirtIO-blk) is not supported on this board");
      }
      if (cfg.platform.net_mode != MachineConfig::NetMode::NONE ||
          !cfg.platform.hostfwd_rules.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --net user (VirtIO-net) is not supported on this board");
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
      return Status::Ok();
    }
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                        static_cast<int>(cfg.platform.board_kind));
}

Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg) {
  switch (cfg.kind) {
    case BoardKind::VIRT: {
      auto res = VirtBoard::CreateFromPlatformConfig(cfg);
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
