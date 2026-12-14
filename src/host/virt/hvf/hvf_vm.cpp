// =============================================================================
// host/virt/hvf/hvf_vm.cpp — Apple Silicon `Hypervisor.framework` VM & `hv_gic`
// =============================================================================

#include "host/virt/hvf/hvf_vm.hpp"

#include <Hypervisor/Hypervisor.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

namespace prism {
namespace {

// Apple's `Hypervisor.framework` allows at most one active VM per process.
std::atomic<bool> g_hvf_vm_active{false};

// Formats an `hv_return_t` error code with actionable diagnostics for `HV_DENIED`.
Status MakeHvfError(ErrorCode code, std::string_view op, hv_return_t rc) {
  if (rc == HV_DENIED) {
    return Status::Errorf(
        ErrorCode::IO_ERROR,
        "HVF: {} failed (HV_DENIED): binary requires the 'com.apple.security.hypervisor' "
        "entitlement (codesign --entitlements packaging/prism.entitlements --force -s - <bin>)",
        op);
  }
  return Status::Errorf(code, "HVF: {} failed (hv_return_t=0x{:x})", op, static_cast<uint32_t>(rc));
}

// Queries host in-kernel `hv_gic` geometry when running on macOS 15.0+.
void PopulateHvfGicCaps(HypervisorGicCaps& gic_caps) {
  gic_caps = HypervisorGicCaps{};
  if (__builtin_available(macOS 15.0, *)) {
    size_t dist_size = 0U;
    size_t dist_align = 0U;
    size_t redist_region_size = 0U;
    size_t redist_single_size = 0U;
    size_t redist_align = 0U;
    size_t msi_region_size = 0U;
    size_t msi_align = 0U;
    uint32_t spi_base = 0U;
    uint32_t spi_count = 0U;

    const bool ok = (hv_gic_get_distributor_size(&dist_size) == HV_SUCCESS) &&
                    (hv_gic_get_distributor_base_alignment(&dist_align) == HV_SUCCESS) &&
                    (hv_gic_get_redistributor_region_size(&redist_region_size) == HV_SUCCESS) &&
                    (hv_gic_get_redistributor_size(&redist_single_size) == HV_SUCCESS) &&
                    (hv_gic_get_redistributor_base_alignment(&redist_align) == HV_SUCCESS) &&
                    (hv_gic_get_msi_region_size(&msi_region_size) == HV_SUCCESS) &&
                    (hv_gic_get_msi_region_base_alignment(&msi_align) == HV_SUCCESS) &&
                    (hv_gic_get_spi_interrupt_range(&spi_base, &spi_count) == HV_SUCCESS);
    if (ok) {
      gic_caps.supported = true;
      gic_caps.msi_kind = HypervisorMsiKind::GICV2M;
      gic_caps.dist_size = static_cast<uint64_t>(dist_size);
      gic_caps.dist_align = static_cast<uint64_t>(dist_align);
      gic_caps.redist_region_size = static_cast<uint64_t>(redist_region_size);
      gic_caps.redist_single_size = static_cast<uint64_t>(redist_single_size);
      gic_caps.redist_align = static_cast<uint64_t>(redist_align);
      gic_caps.msi_region_size = static_cast<uint64_t>(msi_region_size);
      gic_caps.msi_align = static_cast<uint64_t>(msi_align);
      gic_caps.spi_base = spi_base;
      gic_caps.spi_count = spi_count;
    }
  }
}

// Concrete Apple Silicon `HypervisorVm` owning the process-wide HVF VM,
// host-page-aligned memory mappings, in-kernel `hv_gic`, and live vCPU table.
class HvfVm final : public HypervisorVm, public HvfVcpuRegistry {
 public:
  HvfVm(const HypervisorVmConfig& cfg, HypervisorCapabilities caps, uint32_t configured_ipa_bits)
      : cfg_(cfg), caps_(caps), configured_ipa_bits_(configured_ipa_bits) {}

  ~HvfVm() override {
    if (vm_created_) {
      (void)hv_vm_destroy();
      vm_created_ = false;
    }
    g_hvf_vm_active.store(false, std::memory_order_release);
  }

  Status InitUnderlyingVm() {
    hv_vm_config_t vm_cfg = nullptr;
    if (__builtin_available(macOS 13.0, *)) {
      vm_cfg = hv_vm_config_create();
      if (vm_cfg == nullptr) {
        return Status::Error(ErrorCode::IO_ERROR, "HVF: hv_vm_config_create() returned null");
      }

      const hv_return_t ipa_rc = hv_vm_config_set_ipa_size(vm_cfg, configured_ipa_bits_);
      if (ipa_rc != HV_SUCCESS) {
        os_release(vm_cfg);
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_vm_config_set_ipa_size", ipa_rc);
      }
    }

    const hv_return_t rc = hv_vm_create(vm_cfg);
    if (vm_cfg != nullptr) {
      os_release(vm_cfg);
    }
    if (rc != HV_SUCCESS) {
      return MakeHvfError(ErrorCode::IO_ERROR, "hv_vm_create", rc);
    }

    vm_created_ = true;
    // Refresh in-kernel GIC capabilities now that a VM exists (some macOS
    // releases only report `hv_gic_get_*` after `hv_vm_create`).
    PopulateHvfGicCaps(caps_.in_kernel_gic);
    return Status::Ok();
  }

  HypervisorBackendKind Backend() const noexcept override { return HypervisorBackendKind::HVF; }
  const HypervisorCapabilities& Capabilities() const noexcept override { return caps_; }
  uint32_t ConfiguredIpaBits() const noexcept override { return configured_ipa_bits_; }

  Status MapMemory(void* host_ptr, uint64_t guest_ipa, size_t size, bool writable,
                   bool executable) override {
    if (host_ptr == nullptr || size == 0U) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "HVF: MapMemory requires non-null host_ptr and non-zero size");
    }

    const size_t page = caps_.host_page_size;
    if ((reinterpret_cast<uintptr_t>(host_ptr) % page) != 0U || (guest_ipa % page) != 0ULL ||
        (size % page) != 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "HVF: MapMemory requires {}-byte alignment (host={}, ipa=0x{:x}, "
                            "size=0x{:x})",
                            page, host_ptr, guest_ipa, size);
    }

    std::lock_guard<std::mutex> lock(vm_mu_);
    const hv_memory_flags_t flags = BuildMemoryFlags(writable, executable);
    const hv_return_t rc = hv_vm_map(host_ptr, static_cast<hv_ipa_t>(guest_ipa), size, flags);
    if (rc != HV_SUCCESS) {
      return MakeHvfError(ErrorCode::IO_ERROR, "hv_vm_map", rc);
    }

    mapped_slots_.push_back(MappedSlot{
        .host_ptr = host_ptr,
        .guest_ipa = guest_ipa,
        .size = size,
        .writable = writable,
        .executable = executable,
    });
    return Status::Ok();
  }

  Status UnmapMemory(uint64_t guest_ipa, size_t size) override {
    if (size == 0U) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT, "HVF: UnmapMemory requires non-zero size");
    }

    std::lock_guard<std::mutex> lock(vm_mu_);
    const hv_return_t rc = hv_vm_unmap(static_cast<hv_ipa_t>(guest_ipa), size);
    if (rc != HV_SUCCESS) {
      return MakeHvfError(ErrorCode::IO_ERROR, "hv_vm_unmap", rc);
    }

    std::erase_if(mapped_slots_, [&](const MappedSlot& slot) {
      return slot.guest_ipa == guest_ipa && slot.size == size;
    });
    return Status::Ok();
  }

  Status CreateIrqChip(const HypervisorIrqChipConfig& cfg) override {
    std::lock_guard<std::mutex> lock(vm_mu_);
    if (active_vcpu_count_.load(std::memory_order_acquire) != 0U) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "HVF: CreateIrqChip must be called strictly before creating any vCPU");
    }

    const Status st = CreateUnderlyingGic(cfg);
    if (!st.IsOk()) {
      return st;
    }

    irq_chip_cfg_ = cfg;
    has_irq_chip_ = true;
    return Status::Ok();
  }

  Status SetSpi(uint32_t intid, bool level) override {
    if (!has_irq_chip_) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT, "HVF: SetSpi called without in-kernel GIC");
    }
    if (__builtin_available(macOS 15.0, *)) {
      const hv_return_t rc = hv_gic_set_spi(intid, level);
      if (rc != HV_SUCCESS) {
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_gic_set_spi", rc);
      }
      return Status::Ok();
    }
    return Status::Error(ErrorCode::UNIMPLEMENTED, "HVF: hv_gic requires macOS 15.0+");
  }

  Status SendMsi(uint64_t msi_addr, uint32_t intid, uint32_t /*dev_id*/) override {
    if (!has_irq_chip_) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "HVF: SendMsi called without in-kernel GIC");
    }
    if (__builtin_available(macOS 15.0, *)) {
      const hv_return_t rc = hv_gic_send_msi(static_cast<hv_ipa_t>(msi_addr), intid);
      if (rc != HV_SUCCESS) {
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_gic_send_msi", rc);
      }
      return Status::Ok();
    }
    return Status::Error(ErrorCode::UNIMPLEMENTED, "HVF: hv_gic requires macOS 15.0+");
  }

  Status ResetIrqChip() override {
    if (!has_irq_chip_) {
      return Status::Ok();
    }
    if (__builtin_available(macOS 15.0, *)) {
      const hv_return_t rc = hv_gic_reset();
      if (rc != HV_SUCCESS) {
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_gic_reset", rc);
      }
      return Status::Ok();
    }
    return Status::Error(ErrorCode::UNIMPLEMENTED, "HVF: hv_gic requires macOS 15.0+");
  }

  Result<std::unique_ptr<HypervisorVcpu>> CreateVcpu(uint32_t cpu_id) override {
    if (cpu_id >= kMaxCpus) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "HVF: cpu_id {} exceeds kMaxCpus ({})",
                            cpu_id, kMaxCpus);
    }

    return CreateHvfVcpu(*this, cpu_id, caps_, has_irq_chip_);
  }

  void RegisterVcpuHandle(uint32_t cpu_id, uint64_t handle) override {
    std::unique_lock<std::shared_mutex> lock(vcpu_mu_);
    vcpu_handles_[cpu_id] = handle;
    vcpu_present_[cpu_id] = true;
    active_vcpu_count_.fetch_add(1U, std::memory_order_acq_rel);
  }

  void DestroyVcpuHandle(uint32_t cpu_id, uint64_t handle) noexcept override {
    // Hold exclusive lock so no concurrent `KickVcpu` / `KickAllVcpus` can pass
    // a stale `hv_vcpu_t` into `hv_vcpus_exit` while destroying this handle.
    std::unique_lock<std::shared_mutex> lock(vcpu_mu_);
    if (cpu_id < kMaxCpus && vcpu_present_[cpu_id] && vcpu_handles_[cpu_id] == handle) {
      vcpu_present_[cpu_id] = false;
      vcpu_handles_[cpu_id] = 0ULL;
      active_vcpu_count_.fetch_sub(1U, std::memory_order_acq_rel);
    }
    (void)hv_vcpu_destroy(static_cast<hv_vcpu_t>(handle));
  }

  void KickVcpu(uint32_t cpu_id) noexcept override {
    if (cpu_id >= kMaxCpus) {
      return;
    }

    std::shared_lock<std::shared_mutex> lock(vcpu_mu_);
    if (!vcpu_present_[cpu_id]) {
      return;
    }

    hv_vcpu_t handle = static_cast<hv_vcpu_t>(vcpu_handles_[cpu_id]);
    (void)hv_vcpus_exit(&handle, 1U);
  }

  void KickAllVcpus() noexcept override {
    std::shared_lock<std::shared_mutex> lock(vcpu_mu_);
    std::array<hv_vcpu_t, kMaxCpus> active{};
    uint32_t count = 0U;
    for (uint32_t c = 0U; c < kMaxCpus; ++c) {
      if (vcpu_present_[c]) {
        active[count++] = static_cast<hv_vcpu_t>(vcpu_handles_[c]);
      }
    }

    if (count > 0U) {
      (void)hv_vcpus_exit(active.data(), count);
    }
  }

  Status ResetVm() override {
    std::lock_guard<std::mutex> lock(vm_mu_);
    if (active_vcpu_count_.load(std::memory_order_acquire) != 0U) {
      return Status::Error(
          ErrorCode::INVALID_ARGUMENT,
          "HVF: ResetVm requires all HypervisorVcpu instances to be destroyed first");
    }

    // Apple's `hv_gic` finalizes vCPU topology once vCPUs run; tearing down and
    // recreating the VM + GIC + memory mappings guarantees a clean warm reboot.
    if (vm_created_) {
      const hv_return_t destroy_rc = hv_vm_destroy();
      vm_created_ = false;
      if (destroy_rc != HV_SUCCESS) {
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_vm_destroy", destroy_rc);
      }
    }

    if (const Status vm_st = InitUnderlyingVm(); !vm_st.IsOk()) {
      return vm_st;
    }

    if (has_irq_chip_) {
      if (const Status gic_st = CreateUnderlyingGic(irq_chip_cfg_); !gic_st.IsOk()) {
        return gic_st;
      }
    }

    for (const MappedSlot& slot : mapped_slots_) {
      const hv_memory_flags_t flags = BuildMemoryFlags(slot.writable, slot.executable);
      const hv_return_t map_rc =
          hv_vm_map(slot.host_ptr, static_cast<hv_ipa_t>(slot.guest_ipa), slot.size, flags);
      if (map_rc != HV_SUCCESS) {
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_vm_map(ResetVm)", map_rc);
      }
    }

    return Status::Ok();
  }

 private:
  struct MappedSlot {
    void* host_ptr = nullptr;
    uint64_t guest_ipa = 0ULL;
    size_t size = 0U;
    bool writable = false;
    bool executable = false;
  };

  static hv_memory_flags_t BuildMemoryFlags(bool writable, bool executable) noexcept {
    hv_memory_flags_t flags = HV_MEMORY_READ;
    if (writable) {
      flags |= HV_MEMORY_WRITE;
    }
    if (executable) {
      flags |= HV_MEMORY_EXEC;
    }
    return flags;
  }

  Status CreateUnderlyingGic(const HypervisorIrqChipConfig& cfg) {
    if (__builtin_available(macOS 15.0, *)) {
      hv_gic_config_t gic_cfg = hv_gic_config_create();
      if (gic_cfg == nullptr) {
        return Status::Error(ErrorCode::IO_ERROR, "HVF: hv_gic_config_create() returned null");
      }

      auto release_cfg = [&]() { os_release(gic_cfg); };

      hv_return_t rc =
          hv_gic_config_set_distributor_base(gic_cfg, static_cast<hv_ipa_t>(cfg.gicd_base));
      if (rc != HV_SUCCESS) {
        release_cfg();
        return MakeHvfError(ErrorCode::INVALID_ARGUMENT, "hv_gic_config_set_distributor_base", rc);
      }

      rc = hv_gic_config_set_redistributor_base(gic_cfg, static_cast<hv_ipa_t>(cfg.gicr_base));
      if (rc != HV_SUCCESS) {
        release_cfg();
        return MakeHvfError(ErrorCode::INVALID_ARGUMENT, "hv_gic_config_set_redistributor_base",
                            rc);
      }

      if (cfg.msi_base != 0ULL && cfg.msi_spi_count > 0U) {
        rc = hv_gic_config_set_msi_region_base(gic_cfg, static_cast<hv_ipa_t>(cfg.msi_base));
        if (rc != HV_SUCCESS) {
          release_cfg();
          return MakeHvfError(ErrorCode::INVALID_ARGUMENT, "hv_gic_config_set_msi_region_base", rc);
        }

        rc = hv_gic_config_set_msi_interrupt_range(gic_cfg, cfg.msi_spi_base, cfg.msi_spi_count);
        if (rc != HV_SUCCESS) {
          release_cfg();
          return MakeHvfError(ErrorCode::INVALID_ARGUMENT, "hv_gic_config_set_msi_interrupt_range",
                              rc);
        }
      }

      rc = hv_gic_create(gic_cfg);
      release_cfg();
      if (rc != HV_SUCCESS) {
        return MakeHvfError(ErrorCode::IO_ERROR, "hv_gic_create", rc);
      }

      return Status::Ok();
    }

    return Status::Error(ErrorCode::UNIMPLEMENTED,
                         "HVF: in-kernel hv_gic requires macOS 15.0 or newer");
  }

  HypervisorVmConfig cfg_{};
  HypervisorCapabilities caps_{};
  uint32_t configured_ipa_bits_ = 36U;

  std::mutex vm_mu_;
  bool vm_created_ = false;
  bool has_irq_chip_ = false;
  HypervisorIrqChipConfig irq_chip_cfg_{};
  std::vector<MappedSlot> mapped_slots_;

  std::shared_mutex vcpu_mu_;
  std::array<uint64_t, kMaxCpus> vcpu_handles_{};
  std::array<bool, kMaxCpus> vcpu_present_{};
  std::atomic<uint32_t> active_vcpu_count_{0U};
};

}  // namespace

HypervisorCapabilities QueryHvfCapabilities() {
  HypervisorCapabilities caps{};
  caps.backend = HypervisorBackendKind::HVF;

  const long page_sz = ::sysconf(_SC_PAGESIZE);
  caps.host_page_size = (page_sz > 0) ? static_cast<size_t>(page_sz) : 16384U;

  uint32_t max_vcpus = 0U;
  if (hv_vm_get_max_vcpu_count(&max_vcpus) != HV_SUCCESS || max_vcpus == 0U) {
    return caps;
  }

  caps.available = true;
  caps.max_vcpus = max_vcpus;

  if (__builtin_available(macOS 13.0, *)) {
    uint32_t max_ipa = 0U;
    uint32_t default_ipa = 0U;
    if (hv_vm_config_get_max_ipa_size(&max_ipa) == HV_SUCCESS) {
      caps.max_ipa_bits = max_ipa;
    }
    if (hv_vm_config_get_default_ipa_size(&default_ipa) == HV_SUCCESS) {
      caps.default_ipa_bits = default_ipa;
    }
  }
  if (caps.default_ipa_bits == 0U) {
    caps.default_ipa_bits = 36U;
  }
  if (caps.max_ipa_bits == 0U) {
    caps.max_ipa_bits = caps.default_ipa_bits;
  }

  // Probe hardware breakpoint and watchpoint counts via `hv_vcpu_config_t`
  // without needing a live VM or vCPU instance.
  hv_vcpu_config_t vcpu_cfg = hv_vcpu_config_create();
  if (vcpu_cfg != nullptr) {
    uint64_t dfr0 = 0ULL;
    if (hv_vcpu_config_get_feature_reg(vcpu_cfg, HV_FEATURE_REG_ID_AA64DFR0_EL1, &dfr0) ==
        HV_SUCCESS) {
      caps.hw_breakpoints = static_cast<uint32_t>(((dfr0 >> 12) & 0xFULL) + 1ULL);
      caps.hw_watchpoints = static_cast<uint32_t>(((dfr0 >> 20) & 0xFULL) + 1ULL);
    }
    os_release(vcpu_cfg);
  }

  PopulateHvfGicCaps(caps.in_kernel_gic);
  return caps;
}

Result<std::unique_ptr<HypervisorVm>> CreateHvfVm(const HypervisorVmConfig& cfg) {
  if (cfg.arch != GuestArch::AARCH64) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "HVF: Apple Silicon Hypervisor.framework only supports --arch aarch64");
  }

  const HypervisorCapabilities caps = QueryHvfCapabilities();
  if (!caps.available) {
    return Status::Error(ErrorCode::IO_ERROR,
                         "HVF: Apple Silicon Hypervisor.framework is unavailable on this host");
  }

  if (cfg.num_cpus == 0U || cfg.num_cpus > caps.max_vcpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "HVF: requested {} vCPUs outside supported range 1..{}", cfg.num_cpus,
                          caps.max_vcpus);
  }

  bool expected = false;
  if (!g_hvf_vm_active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return Status::Error(ErrorCode::IO_ERROR,
                         "HVF: another Hypervisor.framework VM is already active in this process");
  }

  const uint32_t requested_ipa = (cfg.ipa_bits > 0U) ? cfg.ipa_bits : caps.default_ipa_bits;
  const uint32_t configured_ipa =
      std::clamp(requested_ipa, caps.default_ipa_bits, caps.max_ipa_bits);

  auto vm = std::make_unique<HvfVm>(cfg, caps, configured_ipa);
  if (const Status st = vm->InitUnderlyingVm(); !st.IsOk()) {
    return st;
  }

  return std::unique_ptr<HypervisorVm>(std::move(vm));
}

}  // namespace prism
