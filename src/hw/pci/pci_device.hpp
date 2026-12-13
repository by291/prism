#pragma once

// =============================================================================
// hw/pci/pci_device.hpp — Type 0 PCIe Function Base & Config Space Model
// =============================================================================
//
// Provides the abstract `PciDevice` base class shared by all Bus 0 PCIe
// functions attached to `PciHostBridge` (e.g., `VirtioPciDevice` and the
// built-in Root Bridge at `00:00.0`):
//   - Standard 256-byte Type 0 PCI configuration header (zero-extended across
//     the 4 KiB ECAM window) with 1/2/4-byte little-endian accesses.
//   - Standard 32-bit and 64-bit MMIO BAR registration and PCI BAR sizing
//     protocol (writing `0xFFFF_FFFF` returns `~(size - 1) | type_bits`).
//   - Declarative PCI Capability list builder (`AddCapability`, starting at
//     offset `0x40`, automatically maintaining `Capabilities Pointer`, `next`
//     links, and `Status.CAP_LIST`).
//   - Spec-compliant `Command` (`MSE`, `BME`, `INTX_DISABLE`), live
//     `Status.INTX_STATUS` (bit 3), and `Interrupt Line` scratchpad.
//
// Lives in `src/pci/` (Layer 1, depending strictly on `core`) so PCIe bus
// mechanics stay completely decoupled from `Plic`, `AddressSpace`, and VirtIO.
// =============================================================================

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <vector>

namespace prism {

// Static PCI Type 0 identity fields programmed into config offsets `0x00..0x3D`.
struct PciDeviceId {
  uint16_t vendor_id = 0xFFFFU;
  uint16_t device_id = 0xFFFFU;
  uint8_t revision_id = 0U;
  // 24-bit PCI class code packed as `[base_class:8][subclass:8][prog_if:8]`.
  uint32_t class_code = 0U;
  uint16_t subsystem_vendor_id = 0U;
  uint16_t subsystem_id = 0U;
  // PCI interrupt pin (`0` = none, `1` = INTA, `2` = INTB, `3` = INTC, `4` = INTD).
  uint8_t interrupt_pin = 0U;
};

// Snapshot of one configured PCI MMIO Base Address Register (BAR `0..5`).
struct PciBarInfo {
  bool implemented = false;
  bool is_64bit = false;
  bool prefetchable = false;
  bool is_high_half = false;  // True for the upper 32-bit slot of a 64-bit BAR.
  uint64_t size = 0ULL;       // Power-of-two byte size (`>= 4096`).
  uint64_t base = 0ULL;       // Current guest-programmed physical base address.
};

// Abstract Type 0 PCIe function hosted in a `PciHostBridge` Bus 0 slot.
class PciDevice {
 public:
  static constexpr size_t kConfigSpaceBytes = 256U;
  static constexpr size_t kEcamFunctionBytes = 4096U;
  static constexpr size_t kMaxBars = 6U;
  static constexpr uint64_t kMinBarSize = 4096ULL;

  // Standard PCI Type 0 configuration header offsets.
  static constexpr uint16_t kCfgVendorId = 0x00U;
  static constexpr uint16_t kCfgDeviceId = 0x02U;
  static constexpr uint16_t kCfgCommand = 0x04U;
  static constexpr uint16_t kCfgStatus = 0x06U;
  static constexpr uint16_t kCfgRevisionId = 0x08U;
  static constexpr uint16_t kCfgProgIf = 0x09U;
  static constexpr uint16_t kCfgSubclass = 0x0AU;
  static constexpr uint16_t kCfgBaseClass = 0x0BU;
  static constexpr uint16_t kCfgHeaderType = 0x0EU;
  static constexpr uint16_t kCfgBar0 = 0x10U;
  static constexpr uint16_t kCfgSubsysVendorId = 0x2CU;
  static constexpr uint16_t kCfgSubsysId = 0x2EU;
  static constexpr uint16_t kCfgCapPtr = 0x34U;
  static constexpr uint16_t kCfgInterruptLine = 0x3CU;
  static constexpr uint16_t kCfgInterruptPin = 0x3DU;
  static constexpr uint16_t kCfgCapStart = 0x40U;

  // `Command` register (`0x04`) bitmasks.
  static constexpr uint16_t kCmdMemorySpace = 1U << 1;
  static constexpr uint16_t kCmdBusMaster = 1U << 2;
  static constexpr uint16_t kCmdIntxDisable = 1U << 10;
  static constexpr uint16_t kCmdWritableMask = kCmdMemorySpace | kCmdBusMaster | kCmdIntxDisable;

  // `Status` register (`0x06`) bitmasks.
  static constexpr uint16_t kStatusIntx = 1U << 3;
  static constexpr uint16_t kStatusCapList = 1U << 4;

  // MMIO BAR low-nibble type flags.
  static constexpr uint32_t kBarFlag64Bit = 0x04U;
  static constexpr uint32_t kBarFlagPrefetchable = 0x08U;

  // Standard PCI MSI-X Capability constants (PCIe Base Spec §6.8.2).
  static constexpr uint8_t kPciCapIdMsix = 0x11U;
  static constexpr uint16_t kMsixCtrlEnable = 1U << 15;
  static constexpr uint16_t kMsixCtrlFunctionMask = 1U << 14;
  static constexpr uint16_t kMsixCtrlWritableMask = kMsixCtrlEnable | kMsixCtrlFunctionMask;
  static constexpr uint16_t kMaxMsixVectors = 64U;

  explicit PciDevice(const PciDeviceId& id);
  virtual ~PciDevice() = default;

  PciDevice(const PciDevice&) = delete;
  PciDevice& operator=(const PciDevice&) = delete;

  // Host-bridge attachment hooks invoked once by `PciHostBridge::AttachDevice()`.
  void BindHostCallbacks(std::function<void()> on_bar_change,
                         std::function<void(bool raw_asserted, bool intx_disabled)> on_intx_change,
                         std::function<void(uint64_t addr, uint32_t data)> on_msi_write = {});

  uint8_t InterruptPin() const noexcept { return id_.interrupt_pin; }
  uint16_t Command() const noexcept { return command_; }
  bool MemorySpaceEnabled() const noexcept { return (command_ & kCmdMemorySpace) != 0U; }
  bool IntxDisabled() const noexcept { return (command_ & kCmdIntxDisable) != 0U; }
  bool MsixEnabled() const noexcept { return msix_enabled_.load(std::memory_order_acquire); }
  uint16_t MsixVectorCount() const noexcept { return msix_num_vectors_; }
  bool RawIntxAsserted() const noexcept {
    return raw_intx_asserted_.load(std::memory_order_acquire);
  }

  const std::array<PciBarInfo, kMaxBars>& Bars() const noexcept { return bars_; }

  // ECAM configuration space accessors (serialized by `PciHostBridge::config_mu_`).
  uint32_t ConfigRead(uint16_t offset, uint8_t size) const;
  uint32_t ConfigPeek(uint16_t offset, uint8_t size) const { return ConfigRead(offset, size); }
  void ConfigWrite(uint16_t offset, uint8_t size, uint32_t value);

  // Resets PCI configuration state (`Command`, BAR bases, `Interrupt Line`,
  // INTx) and delegates device-specific teardown/drain to `OnReset()`.
  void Reset();

  // Two-step reset hooks used by `PciHostBridge::Reset()` so device backend
  // draining (`ResetBackend()`) executes outside `config_mu_` while PCI config
  // register clearing (`ResetConfigState()`) executes strictly under `config_mu_`.
  void ResetBackend() { OnReset(); }
  void ResetConfigState();

  // MMIO BAR accessors invoked by `PciHostBridge` OUTSIDE `bar_mu_`.
  virtual uint64_t BarRead(uint8_t bar_idx, uint64_t offset, uint8_t size) = 0;
  virtual uint64_t BarPeek(uint8_t bar_idx, uint64_t offset, uint8_t size) = 0;
  virtual void BarWrite(uint8_t bar_idx, uint64_t offset, uint8_t size, uint64_t value) = 0;

  // Optional cache-block zero (`cbo.zero`) hook for memory-like PCI BARs
  // (e.g., VirtIO-fs DAX BAR4). Regular register BARs inherit `false`.
  virtual bool BarZeroBlock(uint8_t bar_idx, uint64_t offset, size_t len) {
    (void)bar_idx;
    (void)offset;
    (void)len;
    return false;
  }

 protected:
  // Registers an MMIO BAR at `bar_idx` (`0..5`). `size` must be a power of two
  // `>= 4096`. For `is_64bit == true`, `bar_idx` must be `<= 4` and consumes
  // both `bar_idx` (low 32 bits) and `bar_idx + 1` (high 32 bits).
  bool RegisterBar(uint8_t bar_idx, uint64_t size, bool is_64bit, bool prefetchable);

  // Appends a PCI Capability (`[cap_id, next_ptr, body...]`) into config space
  // (`0x40..0xFF`), aligning each capability on a 4-byte boundary.
  bool AddCapability(uint8_t cap_id, std::span<const uint8_t> body);

  // Registers standard 12-byte PCI MSI-X Capability (`cap_id = 0x11`) with
  // `num_vectors` entries (`1..kMaxMsixVectors`) mapped in `table_bar`/`pba_bar`.
  bool EnableMsix(uint16_t num_vectors, uint8_t table_bar, uint32_t table_offset, uint8_t pba_bar,
                  uint32_t pba_offset);

  // Delivers MSI-X vector `vector` (or latches PBA bit if Function Mask or
  // per-entry Mask is set). Safe to invoke under `VirtioTransport::mu_`;
  // `msix_mu_` is released strictly before invoking `on_msi_write_`.
  void TriggerMsix(uint16_t vector);

  // Standard 4-byte / 8-byte MSI-X Table and read-only PBA BAR helpers.
  uint64_t ReadMsixTable(uint64_t offset, uint8_t size) const;
  void WriteMsixTable(uint64_t offset, uint8_t size, uint64_t value);
  uint64_t ReadMsixPba(uint64_t offset, uint8_t size) const;

  // Updates the device's raw INTx assertion state and forwards it to the host
  // bridge aggregator (thread-safe; callable under `VirtioTransport::mu_`).
  void SetIntxLevel(bool asserted);

  // Device-specific reset hook invoked by `Reset()` / `ResetBackend()`.
  virtual void OnReset() {}

 private:
  struct MsixEntry {
    uint32_t addr_lo = 0U;
    uint32_t addr_hi = 0U;
    uint32_t data = 0U;
    uint32_t ctrl = 1U;  // Bit 0: Vector Mask (resets to 1 = masked per PCIe §6.8.2.9).
  };

  struct PendingMsiWrite {
    uint64_t addr = 0ULL;
    uint32_t data = 0U;
  };

  uint8_t ReadConfigByte(uint16_t offset) const noexcept;
  uint32_t ReadBarDword(uint8_t bar_idx) const noexcept;
  bool WriteBarDword(uint8_t bar_idx, uint32_t value) noexcept;
  void CollectUnmaskedPbaLocked(std::vector<PendingMsiWrite>& out);
  void DispatchMsiWrites(const std::vector<PendingMsiWrite>& writes) const;

  PciDeviceId id_{};
  std::array<uint8_t, kConfigSpaceBytes> config_{};
  std::array<PciBarInfo, kMaxBars> bars_{};

  uint16_t command_ = 0U;
  uint8_t interrupt_line_ = 0U;
  uint16_t next_cap_offset_ = kCfgCapStart;
  uint16_t last_cap_offset_ = 0U;
  bool has_capabilities_ = false;

  // MSI-X capability layout & table/PBA state guarded by leaf lock `msix_mu_`.
  uint16_t msix_cap_offset_ = 0U;
  uint16_t msix_num_vectors_ = 0U;
  mutable std::mutex msix_mu_;
  uint16_t msix_msg_ctrl_ = 0U;
  std::vector<MsixEntry> msix_table_;
  uint64_t msix_pba_ = 0ULL;

  std::atomic<bool> raw_intx_asserted_{false};
  std::atomic<bool> intx_disabled_{false};
  std::atomic<bool> msix_enabled_{false};

  std::function<void()> on_bar_change_;
  std::function<void(bool raw_asserted, bool intx_disabled)> on_intx_change_;
  std::function<void(uint64_t addr, uint32_t data)> on_msi_write_;
};

}  // namespace prism
