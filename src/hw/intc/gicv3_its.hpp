#pragma once

// =============================================================================
// hw/intc/gicv3_its.hpp — ARM GICv3 Interrupt Translation Service (`GICv3 ITS`)
// =============================================================================
//
// Implements the QEMU `aarch64 -M virt,gic-version=3` GICv3 ITS (`arm,gic-v3-its`,
// ARM IHI 0069) mapped at `0x0808'0000` (128 KiB: 64 KiB control frame +
// 64 KiB translation frame with `GITS_TRANSLATER` at `+0x10040`):
//   - Translates PCIe MSI-X writes `(DeviceID = PCI BDF, EventID = MSI data)`
//     into Physical LPIs (`INTID 8192..65535`) targeting a specific CPU's
//     Redistributor (`PTA = 0`, target address = `GICR_TYPER.Processor_Number`).
//   - Processes the 32-byte guest DRAM command queue (`GITS_CBASER`,
//     `GITS_CWRITER`, `GITS_CREADR`) synchronously for all standard Linux 6.12
//     ITS commands (`MAPD`, `MAPC`, `MAPTI`, `MAPI`, `INV`, `INVALL`, `SYNC`,
//     `DISCARD`, `CLEAR`, `INT`, `MOVI`, `MOVALL`).
//   - Exposes `GITS_BASER0` (Devices) and `GITS_BASER1` (Collections) with full
//     64-bit and split 32-bit MMIO support while maintaining exact internal C++
//     Device/Collection/ITT translation tables.
//
// CONCURRENCY:
// All `*Locked` methods are invoked strictly while the owning `Gicv3::mu_` is
// held; `Gicv3Its` holds no mutex of its own, preventing lock-order cycles.
// Guest DRAM reads use lock-free `AddressSpace::DramHostPtr()`.
// =============================================================================

#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

namespace prism {

class AddressSpace;

// Lock-held LPI delivery callbacks implemented by the owning `Gicv3` controller.
class Gicv3LpiSink {
 public:
  virtual ~Gicv3LpiSink() = default;

  virtual bool SetLpiPendingLocked(uint32_t cpu_id, uint32_t intid, bool pending) = 0;
  virtual bool RefreshLpiConfigLocked(uint32_t cpu_id, uint32_t intid) = 0;
  virtual bool RefreshAllLpiConfigsLocked(uint32_t cpu_id) = 0;
  virtual bool DiscardLpiLocked(uint32_t cpu_id, uint32_t intid) = 0;
  virtual bool MoveLpiLocked(uint32_t old_cpu, uint32_t new_cpu, uint32_t intid) = 0;
};

class Gicv3Its final {
 public:
  static constexpr uint64_t kDefaultBase = 0x0808'0000ULL;
  static constexpr uint64_t kSize = 0x0002'0000ULL;              // 128 KiB (control + translation)
  static constexpr uint64_t kTranslaterOffset = 0x0001'0040ULL;  // `GITS_TRANSLATER`

  static constexpr uint32_t kFirstLpi = 8192U;
  static constexpr uint32_t kMaxIntidExclusive = 65536U;
  static constexpr uint32_t kMaxCommandsPerDrain = 4096U;

  // Register offsets within the 64 KiB ITS control frame.
  static constexpr uint64_t kRegCtlr = 0x0000ULL;
  static constexpr uint64_t kRegIidr = 0x0004ULL;
  static constexpr uint64_t kRegTyper = 0x0008ULL;
  static constexpr uint64_t kRegCbaser = 0x0080ULL;
  static constexpr uint64_t kRegCwriter = 0x0088ULL;
  static constexpr uint64_t kRegCreadr = 0x0090ULL;
  static constexpr uint64_t kRegBaser0 = 0x0100ULL;
  static constexpr uint64_t kRegPidr2 = 0xFFE8ULL;

  // ITS command opcodes (`dw0 & 0xFF`, ARM IHI 0069 §6.3).
  static constexpr uint8_t kCmdMovi = 0x01U;
  static constexpr uint8_t kCmdInt = 0x03U;
  static constexpr uint8_t kCmdClear = 0x04U;
  static constexpr uint8_t kCmdSync = 0x05U;
  static constexpr uint8_t kCmdMapd = 0x08U;
  static constexpr uint8_t kCmdMapc = 0x09U;
  static constexpr uint8_t kCmdMapti = 0x0AU;
  static constexpr uint8_t kCmdMapi = 0x0BU;
  static constexpr uint8_t kCmdInv = 0x0CU;
  static constexpr uint8_t kCmdInvall = 0x0DU;
  static constexpr uint8_t kCmdMovall = 0x0EU;
  static constexpr uint8_t kCmdDiscard = 0x0FU;

  Gicv3Its(uint32_t num_cpus, Gicv3LpiSink& sink);

  void ResetLocked() noexcept;

  uint64_t ReadMmioLocked(uint64_t offset, uint8_t size) const noexcept;

  // Processes an ITS MMIO write and returns `true` iff any CPU gained a newly
  // deliverable interrupt (caller notifies wakeups strictly outside `mu_`).
  bool WriteMmioLocked(uint64_t offset, uint8_t size, uint64_t value, const AddressSpace* bus);

  // Translates a posted MSI write `(device_id, event_id)` to a pending LPI.
  // Returns `true` iff the target CPU should be woken from `WFI`.
  bool TranslateMsiLocked(uint32_t device_id, uint32_t event_id);

 private:
  struct IttEntry {
    uint32_t pintid = 0U;
    uint16_t icid = 0U;
  };

  static constexpr uint64_t MakeIttKey(uint32_t dev_id, uint32_t event_id) noexcept {
    return (static_cast<uint64_t>(dev_id) << 32) | static_cast<uint64_t>(event_id);
  }

  static uint64_t ReadReg64Slice(uint64_t reg, uint64_t offset, uint8_t size) noexcept;
  static void WriteReg64Slice(uint64_t& reg, uint64_t offset, uint8_t size,
                              uint64_t value) noexcept;

  bool ProcessCommandsLocked(const AddressSpace* bus);
  bool ExecuteCommandLocked(uint64_t dw0, uint64_t dw1, uint64_t dw2, uint64_t dw3);
  bool ResolveCollectionCpuLocked(uint16_t icid, uint32_t& cpu_out) const noexcept;

  uint32_t num_cpus_ = 1U;
  Gicv3LpiSink& sink_;

  bool enabled_ = false;
  uint64_t cbaser_ = 0ULL;
  uint64_t cwriter_ = 0ULL;
  uint64_t creadr_ = 0ULL;
  std::array<uint64_t, 8> baser_{};

  // Internal host-side translation tables maintained strictly via ITS commands.
  std::unordered_set<uint32_t> mapped_devices_;
  std::unordered_map<uint16_t, uint32_t> collections_;  // `ICID -> target cpu_id`
  std::unordered_map<uint64_t, IttEntry> itt_;          // `(dev_id, event_id) -> {pintid, icid}`
};

}  // namespace prism
