// =============================================================================
// machine/board_factory.cpp — Multi-Arch Board Validation & Instantiation
// =============================================================================

#include "machine/board_factory.hpp"

#include <array>
#include <memory>
#include <string_view>
#include <utility>

#include "core/arch/riscv/isa_config.hpp"
#include "host/audio/audio_config.hpp"
#include "machine/accel/hypervisor_irq_controller.hpp"
#include "machine/boards/arm_virt/arm_virt_board.hpp"
#include "machine/boards/arm_virt/arm_virt_map.hpp"
#include "machine/boards/sifive_u/sifive_u_board.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"
#include "machine/boards/virt/virt_board.hpp"
#include "machine/boards/x86_q35/x86_q35_board.hpp"
#include "machine/machine_config.hpp"
#include "machine/platform_config.hpp"

namespace prism {
namespace {

template <typename BoardT>
Result<std::unique_ptr<PlatformBoard>> CreateConcreteBoard(const PlatformBoardConfig& cfg) {
  auto res = BoardT::Create(cfg);
  if (!res.IsOk()) {
    return res.GetStatus();
  }
  return std::unique_ptr<PlatformBoard>(std::move(res).Value());
}

// Single authoritative registry of supported `(GuestArch, BoardKind)` boards.
constexpr std::array<BoardDescriptor, 4> kBoardDescriptors{{
    BoardDescriptor{
        .arch = GuestArch::RISCV64,
        .kind = BoardKind::VIRT,
        .name = "virt",
        .min_cpus = 1U,
        .max_cpus = kMaxCpus,
        .default_cpus = 1U,
        .supports_pci_virtio = true,
        .supports_mmio_virtio = true,
        .supports_virtio_console = true,
        .supports_virtio_gpu = true,
        .supports_virtio_fs = true,
        .supports_virtio_snd = true,
        .supports_aia = true,
        .supports_bios = true,
        .supports_dtb = true,
        .supports_htif = true,
        .supports_hvf = false,
        .supports_kvm = false,
        .create_fn = &CreateConcreteBoard<VirtBoard>,
    },
    BoardDescriptor{
        .arch = GuestArch::RISCV64,
        .kind = BoardKind::SIFIVE_U,
        .name = "sifive_u",
        .min_cpus = sifive_u_map::kMinHarts,
        .max_cpus = sifive_u_map::kMaxHarts,
        .default_cpus = sifive_u_map::kDefaultHarts,
        .supports_pci_virtio = false,
        .supports_mmio_virtio = false,
        .supports_virtio_console = false,
        .supports_virtio_gpu = false,
        .supports_virtio_fs = false,
        .supports_virtio_snd = false,
        .supports_aia = false,
        .supports_bios = true,
        .supports_dtb = true,
        .supports_htif = true,
        .supports_hvf = false,
        .supports_kvm = false,
        .create_fn = &CreateConcreteBoard<SifiveUBoard>,
    },
    BoardDescriptor{
        .arch = GuestArch::AARCH64,
        .kind = BoardKind::VIRT,
        .name = "virt",
        .min_cpus = 1U,
        .max_cpus = kMaxCpus,
        .default_cpus = 1U,
        .supports_pci_virtio = true,
        .supports_mmio_virtio = true,
        .supports_virtio_console = true,
        .supports_virtio_gpu = true,
        .supports_virtio_fs = true,
        .supports_virtio_snd = true,
        .supports_aia = false,
        .supports_bios = false,
        .supports_dtb = true,
        .supports_htif = false,
        .supports_hvf = true,
        .supports_kvm = true,
        .create_fn = &CreateConcreteBoard<ArmVirtBoard>,
    },
    BoardDescriptor{
        .arch = GuestArch::X86_64,
        .kind = BoardKind::Q35,
        .name = "q35",
        .min_cpus = 1U,
        .max_cpus = kMaxCpus,
        .default_cpus = 1U,
        .supports_pci_virtio = true,
        .supports_mmio_virtio = false,
        .supports_virtio_console = true,
        .supports_virtio_gpu = true,
        .supports_virtio_fs = true,
        .supports_virtio_snd = true,
        .supports_aia = false,
        .supports_bios = false,
        .supports_dtb = false,
        .supports_htif = false,
        .supports_hvf = false,
        .supports_kvm = false,
        .create_fn = &CreateConcreteBoard<X86Q35Board>,
    },
}};

}  // namespace

const BoardDescriptor* FindBoardDescriptor(GuestArch arch, BoardKind kind) noexcept {
  for (const BoardDescriptor& desc : kBoardDescriptors) {
    if (desc.arch == arch && desc.kind == kind) {
      return &desc;
    }
  }
  return nullptr;
}

uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept {
  if (const BoardDescriptor* desc = FindBoardDescriptor(arch, kind); desc != nullptr) {
    return desc->default_cpus;
  }
  return 1U;
}

Status ValidateBoardConfig(const MachineConfig& cfg) {
  const bool is_hvf = (cfg.platform.exec_mode == MachineConfig::ExecMode::HVF);
  const bool is_kvm = (cfg.platform.exec_mode == MachineConfig::ExecMode::KVM);
  const bool is_hw_accel = is_hvf || is_kvm;
  const std::string_view exec_name = is_kvm ? "kvm" : "hvf";

  // Resolve the declarative descriptor first so unsupported arch/board pairs
  // fail cleanly before checking per-board capabilities.
  const BoardDescriptor* desc = FindBoardDescriptor(cfg.platform.arch, cfg.platform.board_kind);
  if (desc == nullptr) {
    if (is_hw_accel) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} is only supported with --arch aarch64 --machine virt",
                            exec_name);
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{}: board '{}' is not supported for --arch {}",
                          GuestArchName(cfg.platform.arch), BoardKindName(cfg.platform.board_kind),
                          GuestArchName(cfg.platform.arch));
  }

  if (is_hw_accel) {
    const bool accel_supported = is_kvm ? desc->supports_kvm : desc->supports_hvf;
    if (!accel_supported) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} is only supported with --arch aarch64 --machine virt",
                            exec_name);
    }
    if (cfg.runtime.enable_htif) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "--exec {} does not support --htif",
                            exec_name);
    }
    if (cfg.debug.dump_ir || cfg.debug.dump_asm) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} does not support --dump-ir or --dump-asm", exec_name);
    }
    if (cfg.runtime.max_insns > 0ULL) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} does not support --max-insns instruction budgets",
                            exec_name);
    }
    if (cfg.platform.virtio_fs_dax_mb.has_value() && *cfg.platform.virtio_fs_dax_mb > 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} does not support --virtio-fs-dax-mb > 0 yet (omit or pass "
                            "--virtio-fs-dax-mb 0 to use standard DMA VirtIO-fs)",
                            exec_name);
    }
  }

  if (cfg.runtime.enable_htif && !desc->supports_htif) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "{} {}: --htif is only supported on riscv64",
                          GuestArchName(cfg.platform.arch), desc->name);
  }

  if (cfg.platform.num_cpus < desc->min_cpus || cfg.platform.num_cpus > desc->max_cpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{} {}: --smp must be in range {}..{} (got {})",
                          GuestArchName(cfg.platform.arch), desc->name, desc->min_cpus,
                          desc->max_cpus, cfg.platform.num_cpus);
  }

  if (!cfg.boot.bios_path.empty() && !desc->supports_bios) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{} {}: --bios is not supported on this board",
                          GuestArchName(cfg.platform.arch), desc->name);
  }

  if (!cfg.boot.dtb_dump_path.empty() && !desc->supports_dtb) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{} {}: --dtb-dump is not supported on this board",
                          GuestArchName(cfg.platform.arch), desc->name);
  }

  if (cfg.platform.aia_mode != AiaMode::NONE && !desc->supports_aia) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{} {}: --aia is not supported on this board",
                          GuestArchName(cfg.platform.arch), desc->name);
  }

  if (cfg.platform.vnc.has_value() && !desc->supports_virtio_gpu) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{}: --vnc (VirtIO-GPU/Input) is not supported on this board",
                          desc->name);
  }

  if (!cfg.platform.shares.empty() && !desc->supports_virtio_fs) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{}: --share (VirtIO-fs) is not supported on this board", desc->name);
  }

  if (cfg.platform.audio.kind != AudioBackendKind::NONE && !desc->supports_virtio_snd) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{}: --audio (VirtIO-snd) is not supported on this board", desc->name);
  }

  if (cfg.platform.console_mode == MachineConfig::ConsoleMode::VIRTIO &&
      !desc->supports_virtio_console) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{}: --console virtio is not supported on this board", desc->name);
  }

  if (cfg.platform.virtio_transport.has_value()) {
    if (!desc->supports_pci_virtio && !desc->supports_mmio_virtio) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "{}: --virtio-transport is not supported on this board", desc->name);
    }
    const VirtioTransportMode vt = *cfg.platform.virtio_transport;
    if (vt == VirtioTransportMode::PCI && !desc->supports_pci_virtio) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "{}: --virtio-transport pci is not supported on this board",
                            desc->name);
    }
    if (vt == VirtioTransportMode::MMIO && !desc->supports_mmio_virtio) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "{}: --virtio-transport mmio is not supported (use pci)", desc->name);
    }
  }

  // Validate RV64 ISA string upfront so invalid or unimplemented extensions
  // (e.g. `V`) fail fast before creating host sockets/VNC/audio backends.
  if (cfg.platform.arch == GuestArch::RISCV64) {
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
  }

  return Status::Ok();
}

Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg) {
  const BoardDescriptor* desc = FindBoardDescriptor(cfg.arch, cfg.kind);
  if (desc == nullptr || desc->create_fn == nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "{}: board '{}' is not supported for --arch {}", GuestArchName(cfg.arch),
                          BoardKindName(cfg.kind), GuestArchName(cfg.arch));
  }
  return desc->create_fn(cfg);
}

Result<HypervisorIrqChipConfig> BuildHypervisorIrqChipConfig(GuestArch arch, BoardKind kind,
                                                             const HypervisorCapabilities& caps,
                                                             uint32_t num_cpus) {
  if (arch != GuestArch::AARCH64 || kind != BoardKind::VIRT) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Hardware virtualization (--exec hvf/kvm) is only supported for --arch "
                         "aarch64 --machine virt");
  }

  if (caps.in_kernel_gic.msi_kind == HypervisorMsiKind::ITS) {
    // Linux ARM64 KVM (`VGIC_V3 + VGIC_ITS`) matches the standard QEMU `virt`
    // GICD / GITS / GICR physical address layout.
    return HypervisorIrqChipConfig{
        .msi_kind = HypervisorMsiKind::ITS,
        .gicd_base = arm_virt_map::kGicdBase,
        .gicr_base = arm_virt_map::kGicrBase,
        .gicr_size = static_cast<uint64_t>(num_cpus) * arm_virt_map::kGicrStride,
        .msi_base = arm_virt_map::kGitsBase,
        .msi_spi_base = 0U,
        .msi_spi_count = 0U,
    };
  }

  return HypervisorIrqChipConfig{
      .msi_kind = HypervisorMsiKind::GICV2M,
      .gicd_base = arm_virt_map::kGicdBase,
      .gicr_base = arm_virt_map::kHvfGicrBase,
      .gicr_size = arm_virt_map::kHvfGicrSize,
      .msi_base = arm_virt_map::kGicv2mBase,
      .msi_spi_base = arm_virt_map::kGicv2mSpiBase,
      .msi_spi_count = arm_virt_map::kGicv2mSpiCount,
  };
}

Status ValidateHypervisorIpaBounds(GuestArch arch, BoardKind kind, size_t ram_mb,
                                   uint32_t ipa_bits) {
  if (arch != GuestArch::AARCH64 || kind != BoardKind::VIRT) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Hardware virtualization (--exec hvf/kvm) is only supported for --arch "
                         "aarch64 --machine virt");
  }

  const uint64_t ipa_limit = (ipa_bits >= 64U) ? ~uint64_t{0} : (1ULL << ipa_bits);
  const uint64_t dram_bytes = static_cast<uint64_t>(ram_mb) * 1024ULL * 1024ULL;
  const uint64_t mmio64_base =
      arm_virt_map::ComputePcieMmio64Base(arm_virt_map::kDramBase, dram_bytes);
  if (mmio64_base > ipa_limit || arm_virt_map::kPcieMmio64Size > ipa_limit - mmio64_base) {
    return Status::Errorf(ErrorCode::OUT_OF_RANGE,
                          "Hypervisor: --ram-mb {} pushes PCIe MMIO64 end (0x{:x}) past host "
                          "{}-bit IPA limit (0x{:x})",
                          ram_mb, mmio64_base + arm_virt_map::kPcieMmio64Size, ipa_bits, ipa_limit);
  }

  return Status::Ok();
}

std::shared_ptr<PlatformIrqController> CreateHypervisorIrqController(
    HypervisorVm& vm, const HypervisorIrqChipConfig& cfg) {
  return std::make_shared<HypervisorIrqController>(vm, cfg);
}

}  // namespace prism
