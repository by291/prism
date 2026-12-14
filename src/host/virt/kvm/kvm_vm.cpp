// =============================================================================
// host/virt/kvm/kvm_vm.cpp — Linux ARM64 `/dev/kvm` VM & In-Kernel vGICv3/ITS
// =============================================================================
//
// Implements `HypervisorVm` on top of Linux ARM64 `/dev/kvm`:
//   - IPA-sized VM creation (`KVM_CREATE_VM` + `KVM_CAP_ARM_VM_IPA_SIZE`) and
//     opportunistic `KVM_CAP_ARM_NISV_TO_USER` for `ISV=0` MMIO fallbacks.
//   - Host-page-aligned guest memory slot management (`KVM_SET_USER_MEMORY_REGION`).
//   - In-kernel `KVM_DEV_TYPE_ARM_VGIC_V3` + `KVM_DEV_TYPE_ARM_VGIC_ITS` setup,
//     deferred post-vCPU `FinalizeIrqChip()` (`KVM_DEV_ARM_VGIC_CTRL_INIT`),
//     SPI level control (`KVM_IRQ_LINE`), and PCIe MSI-X injection
//     (`KVM_SIGNAL_MSI` with `KVM_MSI_VALID_DEVID`).
//   - Race-free thread-directed async kicks (`kvm_run->immediate_exit = 1` +
//     `pthread_kill(owner_thread, SIGUSR1)` with non-restarting signal handler).
//   - Clean warm-reboot `ResetVm()` tearing down and recreating VM, memory
//     slots, and unfinalized vGICv3/ITS descriptors while keeping `/dev/kvm` open.
// =============================================================================

#include "host/virt/kvm/kvm_vm.hpp"

#include <asm/kvm.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <pthread.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

namespace prism {
namespace {

// Total interrupt lines configured on KVM vGICv3 (`32` SGI/PPI + `224` SPI,
// matching `arm_virt`'s SPI range and QEMU `virt`'s standard layout).
constexpr uint32_t kKvmVgicNrIrqs = 256U;

// Architectural GICv3 Distributor, Redistributor (per-CPU), and ITS sizes.
constexpr uint64_t kKvmGicdSize = 0x10000ULL;        // 64 KiB
constexpr uint64_t kKvmGicrSingleSize = 0x20000ULL;  // 128 KiB per vCPU
constexpr uint64_t kKvmGitsSize = 0x20000ULL;        // 128 KiB (control + translation)
constexpr uint64_t kKvmGicAlign = 0x10000ULL;        // 64 KiB

// Async-signal-safe empty `SIGUSR1` handler installed without `SA_RESTART` so
// `pthread_kill(vcpu_thread, SIGUSR1)` interrupts `ioctl(vcpu_fd, KVM_RUN, 0)`
// with `-EINTR`.
void OnKvmKickSignal(int /*signum*/) noexcept {}

// Installs the process-wide `SIGUSR1` kick handler exactly once.
void EnsureKvmKickSignalHandlerInstalled() {
  static std::once_flag g_sigusr1_once;
  std::call_once(g_sigusr1_once, []() {
    struct sigaction sa{};
    sa.sa_handler = &OnKvmKickSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // Critically omit SA_RESTART so KVM_RUN returns EINTR.
    (void)::sigaction(SIGUSR1, &sa, nullptr);
  });
}

// Formats a Linux `errno` failure from a KVM `ioctl` or syscall.
Status MakeKvmError(ErrorCode code, std::string_view op, int err_num) {
  return Status::Errorf(code, "KVM: {} failed (errno={}: {})", op, err_num, std::strerror(err_num));
}

// Computes the ARM64 `KVM_CREATE_VM` machine type encoding `ipa_bits`.
unsigned long EncodeKvmArmVmType(uint32_t ipa_bits, bool has_ipa_cap) noexcept {
  if (!has_ipa_cap) {
    return 0UL;
  }
#ifdef KVM_VM_TYPE_ARM_IPA_SIZE
  return static_cast<unsigned long>(KVM_VM_TYPE_ARM_IPA_SIZE(ipa_bits));
#else
  return static_cast<unsigned long>(ipa_bits & 0xFFU);
#endif
}

// Safely closes a file descriptor if open and resets it to `-1`.
void CloseFd(int& fd) noexcept {
  if (fd >= 0) {
    (void)::close(fd);
    fd = -1;
  }
}

// Executes `KVM_SET_DEVICE_ATTR` for a single device attribute.
Status SetKvmDeviceAttr(int dev_fd, uint32_t group, uint64_t attr, const void* addr,
                        std::string_view op_name) {
  struct kvm_device_attr dev_attr{};
  dev_attr.flags = 0U;
  dev_attr.group = group;
  dev_attr.attr = attr;
  dev_attr.addr = reinterpret_cast<uint64_t>(addr);

  if (::ioctl(dev_fd, KVM_SET_DEVICE_ATTR, &dev_attr) < 0) {
    return MakeKvmError(ErrorCode::IO_ERROR, op_name, errno);
  }
  return Status::Ok();
}

// Tests whether a probe VM supports creating a specific KVM in-kernel device type.
bool ProbeKvmDeviceType(int probe_vm_fd, uint32_t dev_type) noexcept {
  struct kvm_create_device cd{};
  cd.type = dev_type;
  cd.fd = 0U;
  cd.flags = KVM_CREATE_DEVICE_TEST;
  return ::ioctl(probe_vm_fd, KVM_CREATE_DEVICE, &cd) == 0;
}

// Concrete Linux ARM64 `HypervisorVm` owning `/dev/kvm`, VM, vGICv3/ITS fds,
// guest memory slots, and live vCPU kick slots.
class KvmVm final : public HypervisorVm, public KvmVcpuRegistry {
 public:
  KvmVm(int kvm_fd, size_t vcpu_mmap_size, bool has_ipa_cap, bool has_nisv_cap,
        const HypervisorVmConfig& cfg, HypervisorCapabilities caps, uint32_t configured_ipa_bits)
      : kvm_fd_(kvm_fd),
        vcpu_mmap_size_(vcpu_mmap_size),
        has_ipa_cap_(has_ipa_cap),
        has_nisv_cap_(has_nisv_cap),
        cfg_(cfg),
        caps_(caps),
        configured_ipa_bits_(configured_ipa_bits) {}

  ~KvmVm() override {
    CloseFd(its_fd_);
    CloseFd(vgic_fd_);
    CloseFd(vm_fd_);
    CloseFd(kvm_fd_);
  }

  Status InitUnderlyingVm() {
    EnsureKvmKickSignalHandlerInstalled();

    const unsigned long vm_type = EncodeKvmArmVmType(configured_ipa_bits_, has_ipa_cap_);
    const int fd = ::ioctl(kvm_fd_, KVM_CREATE_VM, vm_type);
    if (fd < 0) {
      return MakeKvmError(ErrorCode::IO_ERROR, "KVM_CREATE_VM", errno);
    }
    vm_fd_ = fd;

#ifdef KVM_CAP_ARM_NISV_TO_USER
    // Opportunistically forward `ISV=0` MMIO faults (`LDR`/`STR` writeback,
    // `LDP`/`STP`) to userspace as `KVM_EXIT_ARM_NISV` so `AccelExecutionEngine`
    // can emulate them via `HandleMmioNonIsvFallback` instead of injecting an
    // External Data Abort into guest EL1.
    if (has_nisv_cap_) {
      struct kvm_enable_cap cap{};
      cap.cap = KVM_CAP_ARM_NISV_TO_USER;
      (void)::ioctl(vm_fd_, KVM_ENABLE_CAP, &cap);
    }
#endif

    return Status::Ok();
  }

  HypervisorBackendKind Backend() const noexcept override { return HypervisorBackendKind::KVM; }
  const HypervisorCapabilities& Capabilities() const noexcept override { return caps_; }
  uint32_t ConfiguredIpaBits() const noexcept override { return configured_ipa_bits_; }

  Status MapMemory(void* host_ptr, uint64_t guest_ipa, size_t size, bool writable,
                   bool executable) override {
    if (host_ptr == nullptr || size == 0U) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "KVM: MapMemory requires non-null host_ptr and non-zero size");
    }

    const size_t align = caps_.host_page_size;
    if ((reinterpret_cast<uintptr_t>(host_ptr) % align) != 0U || (guest_ipa % align) != 0U ||
        (size % align) != 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "KVM: MapMemory requires {}-byte alignment (host={}, ipa=0x{:x}, "
                            "size=0x{:x})",
                            align, host_ptr, guest_ipa, size);
    }

    std::lock_guard<std::mutex> lock(vm_mu_);

    const uint32_t slot_id = AllocateSlotIdLocked();
    const Status st = ApplyMemoryRegionLocked(slot_id, host_ptr, guest_ipa, size, writable);
    if (!st.IsOk()) {
      return st;
    }

    mapped_slots_.push_back(MappedSlot{
        .slot_id = slot_id,
        .host_ptr = host_ptr,
        .guest_ipa = guest_ipa,
        .size = size,
        .writable = writable,
        .executable = executable,
        .active = true,
    });
    return Status::Ok();
  }

  Status UnmapMemory(uint64_t guest_ipa, size_t size) override {
    if (size == 0U) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT, "KVM: UnmapMemory requires non-zero size");
    }

    std::lock_guard<std::mutex> lock(vm_mu_);
    for (MappedSlot& slot : mapped_slots_) {
      if (slot.active && slot.guest_ipa == guest_ipa && slot.size == size) {
        const Status st =
            ApplyMemoryRegionLocked(slot.slot_id, slot.host_ptr, slot.guest_ipa, 0U, slot.writable);
        if (!st.IsOk()) {
          return st;
        }
        slot.active = false;
        return Status::Ok();
      }
    }

    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "KVM: UnmapMemory found no active slot for ipa=0x{:x} size=0x{:x}",
                          guest_ipa, size);
  }

  Status CreateIrqChip(const HypervisorIrqChipConfig& cfg) override {
    std::lock_guard<std::mutex> lock(vm_mu_);
    if (active_vcpu_count_.load(std::memory_order_acquire) != 0U) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "KVM: CreateIrqChip must be called strictly before creating any vCPU");
    }
    if (cfg.msi_kind != HypervisorMsiKind::ITS) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "KVM: ARM64 KVM backend requires HypervisorMsiKind::ITS");
    }

    const Status st = CreateUnderlyingVgicAndItsLocked(cfg);
    if (!st.IsOk()) {
      return st;
    }

    irq_chip_cfg_ = cfg;
    has_irq_chip_ = true;
    irq_chip_finalized_ = false;
    return Status::Ok();
  }

  Status FinalizeIrqChip() override {
    std::lock_guard<std::mutex> lock(vm_mu_);
    if (!has_irq_chip_ || irq_chip_finalized_) {
      return Status::Ok();
    }

    // Linux ARM64 KVM requires finalizing `VGIC_V3` strictly after all vCPUs
    // have completed `KVM_ARM_VCPU_INIT`, and finalizing `VGIC_ITS` strictly
    // after `VGIC_V3`.
    if (const Status st =
            SetKvmDeviceAttr(vgic_fd_, KVM_DEV_ARM_VGIC_GRP_CTRL, KVM_DEV_ARM_VGIC_CTRL_INIT,
                             nullptr, "VGIC_V3 CTRL_INIT");
        !st.IsOk()) {
      return st;
    }

    if (const Status st =
            SetKvmDeviceAttr(its_fd_, KVM_DEV_ARM_VGIC_GRP_CTRL, KVM_DEV_ARM_VGIC_CTRL_INIT,
                             nullptr, "VGIC_ITS CTRL_INIT");
        !st.IsOk()) {
      return st;
    }

    irq_chip_finalized_ = true;
    return Status::Ok();
  }

  Status SetSpi(uint32_t intid, bool level) override {
    if (!has_irq_chip_ || !irq_chip_finalized_) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "KVM: SetSpi called before in-kernel vGICv3 was finalized");
    }
    if (intid < 32U || intid >= kKvmVgicNrIrqs) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "KVM: SPI intid {} outside supported range 32..{}", intid,
                            kKvmVgicNrIrqs - 1U);
    }

    struct kvm_irq_level irq_lvl{};
    irq_lvl.irq = (static_cast<uint32_t>(KVM_ARM_IRQ_TYPE_SPI) << KVM_ARM_IRQ_TYPE_SHIFT) |
                  (intid & KVM_ARM_IRQ_NUM_MASK);
    irq_lvl.level = level ? 1U : 0U;

    if (::ioctl(vm_fd_, KVM_IRQ_LINE, &irq_lvl) < 0) {
      return MakeKvmError(ErrorCode::IO_ERROR, "KVM_IRQ_LINE", errno);
    }
    return Status::Ok();
  }

  Status SendMsi(uint64_t msi_addr, uint32_t data, uint32_t dev_id) override {
    if (!has_irq_chip_ || !irq_chip_finalized_) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "KVM: SendMsi called before in-kernel vGIC-ITS was finalized");
    }

    struct kvm_msi msi{};
    msi.address_lo = static_cast<uint32_t>(msi_addr & 0xFFFF'FFFFULL);
    msi.address_hi = static_cast<uint32_t>(msi_addr >> 32);
    msi.data = data;
    msi.flags = KVM_MSI_VALID_DEVID;
    msi.devid = dev_id;

    // `KVM_SIGNAL_MSI` returns `> 0` when delivered, `0` when the guest ITS
    // device/event table does not yet have a mapping for `(dev_id, data)`, and
    // `-EBUSY` when the guest has not enabled `GITS_CTLR.Enabled` yet. All
    // three are valid non-error outcomes matching `PlatformIrqController::WriteMsi`.
    const int rc = ::ioctl(vm_fd_, KVM_SIGNAL_MSI, &msi);
    if (rc < 0 && errno != EBUSY) {
      return MakeKvmError(ErrorCode::IO_ERROR, "KVM_SIGNAL_MSI", errno);
    }
    return Status::Ok();
  }

  Status ResetIrqChip() override {
    std::lock_guard<std::mutex> lock(vm_mu_);
    if (!has_irq_chip_ || !irq_chip_finalized_) {
      // Already recreated cleanly during `ResetVm()`.
      return Status::Ok();
    }

#ifdef KVM_DEV_ARM_ITS_CTRL_RESET
    if (its_fd_ >= 0) {
      struct kvm_device_attr attr{};
      attr.group = KVM_DEV_ARM_VGIC_GRP_CTRL;
      attr.attr = KVM_DEV_ARM_ITS_CTRL_RESET;
      (void)::ioctl(its_fd_, KVM_SET_DEVICE_ATTR, &attr);
    }
#endif
    return Status::Ok();
  }

  Result<std::unique_ptr<HypervisorVcpu>> CreateVcpu(uint32_t cpu_id) override {
    if (cpu_id >= kMaxCpus) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "KVM: cpu_id {} exceeds kMaxCpus ({})",
                            cpu_id, kMaxCpus);
    }

    return CreateKvmVcpu(*this, vm_fd_, vcpu_mmap_size_, cpu_id, caps_);
  }

  KvmVcpuSlot* RegisterVcpuSlot(uint32_t cpu_id, int vcpu_fd, void* kvm_run_ptr) override {
    std::unique_lock<std::shared_mutex> lock(vcpu_mu_);
    KvmVcpuSlot& slot = vcpu_slots_[cpu_id];
    slot.kick_pending.store(false, std::memory_order_relaxed);
    slot.kvm_run_ptr = kvm_run_ptr;
    slot.vcpu_fd = vcpu_fd;
    vcpu_threads_[cpu_id] = ::pthread_self();
    vcpu_present_[cpu_id] = true;
    active_vcpu_count_.fetch_add(1U, std::memory_order_acq_rel);
    return &slot;
  }

  void DeregisterVcpuSlot(uint32_t cpu_id, int vcpu_fd) noexcept override {
    // Hold exclusive lock so no concurrent `KickVcpu` / `KickAllVcpus` can
    // touch `kvm_run*` or signal the owning thread while tearing down this vCPU.
    std::unique_lock<std::shared_mutex> lock(vcpu_mu_);
    if (cpu_id < kMaxCpus && vcpu_present_[cpu_id] && vcpu_slots_[cpu_id].vcpu_fd == vcpu_fd) {
      vcpu_present_[cpu_id] = false;
      vcpu_slots_[cpu_id].kvm_run_ptr = nullptr;
      vcpu_slots_[cpu_id].vcpu_fd = -1;
      vcpu_slots_[cpu_id].kick_pending.store(false, std::memory_order_release);
      active_vcpu_count_.fetch_sub(1U, std::memory_order_acq_rel);
    }
  }

  void KickVcpu(uint32_t cpu_id) noexcept override {
    if (cpu_id >= kMaxCpus) {
      return;
    }

    std::shared_lock<std::shared_mutex> lock(vcpu_mu_);
    if (!vcpu_present_[cpu_id]) {
      return;
    }
    KickSlotLocked(cpu_id);
  }

  void KickAllVcpus() noexcept override {
    std::shared_lock<std::shared_mutex> lock(vcpu_mu_);
    for (uint32_t i = 0U; i < kMaxCpus; ++i) {
      if (vcpu_present_[i]) {
        KickSlotLocked(i);
      }
    }
  }

  Status ResetVm() override {
    std::lock_guard<std::mutex> lock(vm_mu_);
    if (active_vcpu_count_.load(std::memory_order_acquire) != 0U) {
      return Status::Error(
          ErrorCode::INVALID_ARGUMENT,
          "KVM: ResetVm requires all HypervisorVcpu instances to be destroyed first");
    }

    CloseFd(its_fd_);
    CloseFd(vgic_fd_);
    CloseFd(vm_fd_);
    irq_chip_finalized_ = false;

    if (const Status st = InitUnderlyingVm(); !st.IsOk()) {
      return st;
    }

    // Replay all active guest physical memory regions onto the fresh VM fd.
    for (const MappedSlot& slot : mapped_slots_) {
      if (!slot.active) {
        continue;
      }
      if (const Status st = ApplyMemoryRegionLocked(slot.slot_id, slot.host_ptr, slot.guest_ipa,
                                                    slot.size, slot.writable);
          !st.IsOk()) {
        return st;
      }
    }

    // Recreate unfinalized vGICv3 + ITS devices; the next boot pass's
    // `AccelStartupBarrier` will call `FinalizeIrqChip()` once all vCPUs exist.
    if (has_irq_chip_) {
      if (const Status st = CreateUnderlyingVgicAndItsLocked(irq_chip_cfg_); !st.IsOk()) {
        return st;
      }
    }

    return Status::Ok();
  }

 private:
  struct MappedSlot {
    uint32_t slot_id = 0U;
    void* host_ptr = nullptr;
    uint64_t guest_ipa = 0ULL;
    size_t size = 0U;
    bool writable = true;
    bool executable = true;
    bool active = false;
  };

  uint32_t AllocateSlotIdLocked() const noexcept {
    uint32_t next_id = 0U;
    for (const MappedSlot& slot : mapped_slots_) {
      if (slot.slot_id >= next_id) {
        next_id = slot.slot_id + 1U;
      }
    }
    return next_id;
  }

  Status ApplyMemoryRegionLocked(uint32_t slot_id, void* host_ptr, uint64_t guest_ipa, size_t size,
                                 bool writable) {
    struct kvm_userspace_memory_region region{};
    region.slot = slot_id;
    region.flags = writable ? 0U : KVM_MEM_READONLY;
    region.guest_phys_addr = guest_ipa;
    region.memory_size = static_cast<uint64_t>(size);
    region.userspace_addr = reinterpret_cast<uint64_t>(host_ptr);

    if (::ioctl(vm_fd_, KVM_SET_USER_MEMORY_REGION, &region) < 0) {
      return MakeKvmError(ErrorCode::IO_ERROR, "KVM_SET_USER_MEMORY_REGION", errno);
    }
    return Status::Ok();
  }

  Status CreateUnderlyingVgicAndItsLocked(const HypervisorIrqChipConfig& cfg) {
    struct kvm_create_device vgic_dev{};
    vgic_dev.type = KVM_DEV_TYPE_ARM_VGIC_V3;
    vgic_dev.flags = 0U;
    if (::ioctl(vm_fd_, KVM_CREATE_DEVICE, &vgic_dev) < 0) {
      return MakeKvmError(ErrorCode::IO_ERROR, "KVM_CREATE_DEVICE(VGIC_V3)", errno);
    }
    vgic_fd_ = static_cast<int>(vgic_dev.fd);

    const uint64_t dist_addr = cfg.gicd_base;
    if (const Status st =
            SetKvmDeviceAttr(vgic_fd_, KVM_DEV_ARM_VGIC_GRP_ADDR, KVM_VGIC_V3_ADDR_TYPE_DIST,
                             &dist_addr, "VGIC_V3 DIST_ADDR");
        !st.IsOk()) {
      CloseFd(vgic_fd_);
      return st;
    }

    const uint64_t redist_addr = cfg.gicr_base;
    if (const Status st =
            SetKvmDeviceAttr(vgic_fd_, KVM_DEV_ARM_VGIC_GRP_ADDR, KVM_VGIC_V3_ADDR_TYPE_REDIST,
                             &redist_addr, "VGIC_V3 REDIST_ADDR");
        !st.IsOk()) {
      CloseFd(vgic_fd_);
      return st;
    }

    const uint32_t nr_irqs = kKvmVgicNrIrqs;
    if (const Status st = SetKvmDeviceAttr(vgic_fd_, KVM_DEV_ARM_VGIC_GRP_NR_IRQS, 0ULL, &nr_irqs,
                                           "VGIC_V3 NR_IRQS");
        !st.IsOk()) {
      CloseFd(vgic_fd_);
      return st;
    }

    struct kvm_create_device its_dev{};
    its_dev.type = KVM_DEV_TYPE_ARM_VGIC_ITS;
    its_dev.flags = 0U;
    if (::ioctl(vm_fd_, KVM_CREATE_DEVICE, &its_dev) < 0) {
      const int err = errno;
      CloseFd(vgic_fd_);
      return MakeKvmError(ErrorCode::IO_ERROR, "KVM_CREATE_DEVICE(VGIC_ITS)", err);
    }
    its_fd_ = static_cast<int>(its_dev.fd);

    const uint64_t its_addr = cfg.msi_base;
    if (const Status st = SetKvmDeviceAttr(its_fd_, KVM_DEV_ARM_VGIC_GRP_ADDR,
                                           KVM_VGIC_ITS_ADDR_TYPE, &its_addr, "VGIC_ITS ADDR");
        !st.IsOk()) {
      CloseFd(its_fd_);
      CloseFd(vgic_fd_);
      return st;
    }

    return Status::Ok();
  }

  void KickSlotLocked(uint32_t cpu_id) noexcept {
    KvmVcpuSlot& slot = vcpu_slots_[cpu_id];
    slot.kick_pending.store(true, std::memory_order_seq_cst);
    if (slot.kvm_run_ptr != nullptr) {
      auto* const run = static_cast<struct kvm_run*>(slot.kvm_run_ptr);
      run->immediate_exit = 1U;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)::pthread_kill(vcpu_threads_[cpu_id], SIGUSR1);
  }

  int kvm_fd_ = -1;
  int vm_fd_ = -1;
  int vgic_fd_ = -1;
  int its_fd_ = -1;
  size_t vcpu_mmap_size_ = 0U;
  bool has_ipa_cap_ = false;
  bool has_nisv_cap_ = false;
  HypervisorVmConfig cfg_{};
  HypervisorCapabilities caps_{};
  uint32_t configured_ipa_bits_ = 40U;

  std::mutex vm_mu_;
  bool has_irq_chip_ = false;
  bool irq_chip_finalized_ = false;
  HypervisorIrqChipConfig irq_chip_cfg_{};
  std::vector<MappedSlot> mapped_slots_;

  std::shared_mutex vcpu_mu_;
  std::array<KvmVcpuSlot, kMaxCpus> vcpu_slots_{};
  std::array<pthread_t, kMaxCpus> vcpu_threads_{};
  std::array<bool, kMaxCpus> vcpu_present_{};
  std::atomic<uint32_t> active_vcpu_count_{0U};
};

}  // namespace

HypervisorCapabilities QueryKvmCapabilities() {
  HypervisorCapabilities caps{};
  caps.backend = HypervisorBackendKind::KVM;

  const long page_sz = ::sysconf(_SC_PAGESIZE);
  caps.host_page_size = (page_sz > 0) ? static_cast<size_t>(page_sz) : 4096U;

  int kvm_fd = ::open("/dev/kvm", O_RDWR | O_CLOEXEC);
  if (kvm_fd < 0) {
    return caps;
  }

  const int api_ver = ::ioctl(kvm_fd, KVM_GET_API_VERSION, 0);
  if (api_ver != KVM_API_VERSION) {
    CloseFd(kvm_fd);
    return caps;
  }

  const bool has_required_caps = (::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_ONE_REG) > 0) &&
                                 (::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_MP_STATE) > 0) &&
                                 (::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_ARM_PSCI_0_2) > 0) &&
                                 (::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_SIGNAL_MSI) > 0) &&
                                 (::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_IMMEDIATE_EXIT) > 0);
  if (!has_required_caps) {
    CloseFd(kvm_fd);
    return caps;
  }

  const int max_vcpus_cap = ::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_MAX_VCPUS);
  const int nr_vcpus_cap = ::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_NR_VCPUS);
  const int best_vcpus = std::max(max_vcpus_cap, nr_vcpus_cap);
  caps.max_vcpus = (best_vcpus > 0) ? static_cast<uint32_t>(std::min(best_vcpus, 512)) : 1U;

  const int ipa_cap = ::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_ARM_VM_IPA_SIZE);
  const bool has_ipa_cap = (ipa_cap > 0);
  caps.default_ipa_bits = 40U;
  caps.max_ipa_bits = has_ipa_cap ? static_cast<uint32_t>(ipa_cap) : 40U;

  const int hw_bps = ::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_GUEST_DEBUG_HW_BPS);
  const int hw_wps = ::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_GUEST_DEBUG_HW_WPS);
  caps.hw_breakpoints = (hw_bps > 0) ? static_cast<uint32_t>(std::min(hw_bps, 16)) : 0U;
  caps.hw_watchpoints = (hw_wps > 0) ? static_cast<uint32_t>(std::min(hw_wps, 16)) : 0U;
  caps.in_kernel_psci = true;

  // Probe in-kernel `VGIC_V3` + `VGIC_ITS` via a throwaway probe VM fd using
  // `KVM_CREATE_DEVICE_TEST` (zero lasting kernel resource allocation).
  const uint32_t probe_ipa = std::min<uint32_t>(caps.max_ipa_bits, 40U);
  int probe_vm_fd = ::ioctl(kvm_fd, KVM_CREATE_VM, EncodeKvmArmVmType(probe_ipa, has_ipa_cap));
  if (probe_vm_fd >= 0) {
    const bool has_vgic_v3 = ProbeKvmDeviceType(probe_vm_fd, KVM_DEV_TYPE_ARM_VGIC_V3);
    const bool has_vgic_its = ProbeKvmDeviceType(probe_vm_fd, KVM_DEV_TYPE_ARM_VGIC_ITS);
    CloseFd(probe_vm_fd);

    if (has_vgic_v3 && has_vgic_its) {
      caps.in_kernel_gic.supported = true;
      caps.in_kernel_gic.msi_kind = HypervisorMsiKind::ITS;
      caps.in_kernel_gic.dist_size = kKvmGicdSize;
      caps.in_kernel_gic.dist_align = kKvmGicAlign;
      caps.in_kernel_gic.redist_single_size = kKvmGicrSingleSize;
      caps.in_kernel_gic.redist_region_size = kKvmGicrSingleSize * static_cast<uint64_t>(kMaxCpus);
      caps.in_kernel_gic.redist_align = kKvmGicAlign;
      caps.in_kernel_gic.msi_region_size = kKvmGitsSize;
      caps.in_kernel_gic.msi_align = kKvmGicAlign;
      caps.in_kernel_gic.spi_base = 32U;
      caps.in_kernel_gic.spi_count = kKvmVgicNrIrqs - 32U;
    }
  }

  CloseFd(kvm_fd);
  caps.available = caps.in_kernel_gic.supported;
  return caps;
}

Result<std::unique_ptr<HypervisorVm>> CreateKvmVm(const HypervisorVmConfig& cfg) {
  if (cfg.arch != GuestArch::AARCH64) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "KVM: Linux ARM64 KVM backend only supports --arch aarch64");
  }

  const HypervisorCapabilities caps = QueryKvmCapabilities();
  if (!caps.available) {
    return Status::Error(
        ErrorCode::IO_ERROR,
        "KVM: /dev/kvm with ARM64 vGICv3 + ITS is unavailable or inaccessible on this host");
  }

  if (cfg.num_cpus == 0U || cfg.num_cpus > caps.max_vcpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "KVM: requested {} vCPUs outside supported range 1..{}", cfg.num_cpus,
                          caps.max_vcpus);
  }

  int kvm_fd = ::open("/dev/kvm", O_RDWR | O_CLOEXEC);
  if (kvm_fd < 0) {
    return MakeKvmError(ErrorCode::IO_ERROR, "open(/dev/kvm)", errno);
  }

  const int mmap_size = ::ioctl(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
  if (mmap_size <= 0) {
    const int err = errno;
    CloseFd(kvm_fd);
    return MakeKvmError(ErrorCode::IO_ERROR, "KVM_GET_VCPU_MMAP_SIZE", err);
  }

  const int ipa_cap = ::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_ARM_VM_IPA_SIZE);
  const bool has_ipa_cap = (ipa_cap > 0);
#ifdef KVM_CAP_ARM_NISV_TO_USER
  const bool has_nisv_cap = (::ioctl(kvm_fd, KVM_CHECK_EXTENSION, KVM_CAP_ARM_NISV_TO_USER) > 0);
#else
  const bool has_nisv_cap = false;
#endif

  const uint32_t requested_ipa = (cfg.ipa_bits > 0U) ? cfg.ipa_bits : caps.default_ipa_bits;
  const uint32_t configured_ipa = std::clamp<uint32_t>(requested_ipa, 32U, caps.max_ipa_bits);

  auto vm = std::make_unique<KvmVm>(kvm_fd, static_cast<size_t>(mmap_size), has_ipa_cap,
                                    has_nisv_cap, cfg, caps, configured_ipa);
  if (const Status st = vm->InitUnderlyingVm(); !st.IsOk()) {
    return st;
  }

  return std::unique_ptr<HypervisorVm>(std::move(vm));
}

}  // namespace prism
