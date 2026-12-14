// =============================================================================
// tests/unit/test_arm_virt_machine.cpp — ARM64 `virt` Board, FDT, Boot & SMP Tests
// =============================================================================
//
// End-to-end verification of `ArmVirtBoard`, `BuildArmVirtFdt`,
// `LoadArm64BootImages`, `board_factory.cpp`, and full `Machine` `--smp 2`
// execution under BOTH `ExecMode::IR_INTERP` and `ExecMode::JIT`:
//   1. `BuildArmVirtFdt`: validates DTB v17 structure (`libfdt`) and all QEMU
//      `virt` core nodes (`/cpus`, `/psci`, `/intc`, `/timer`, `/pl011`,
//      `/pl031`, `/apb-pclk`, `/memory`, `/chosen`).
//   2. `LoadArm64BootImages`: verifies 64-byte `ARM\x64` Linux `Image` header
//      loading, `.bss` zero-fill, 2 MiB-aligned DTB placement within the first
//      512 MiB, initrd placement + `/chosen` range, `--dtb-dump`, and invalid-
//      magic rejection.
//   3. `ValidateBoardConfig`: verifies valid `aarch64 virt` (`--smp 1..8`) and
//      explicit rejection of unsupported Project-4 / RV64-only CLI flags.
//   4. Full `Machine` `--smp 2` integration (IR & JIT): synthesized ARM64
//      `Image` exercising `PL011` TX, `PL031` UTC read, `PSCI_VERSION` +
//      `PSCI CPU_ON`, `GICv3` Distributor/Redistributor + `ICC_*_EL1` SGI IPI,
//      cross-CPU `TLBI VMALLE1IS` + `IC IALLUIS`, Generic Timer PPI 27 `WFI`
//      wake, `PSCI CPU_OFF`, and `PSCI SYSTEM_OFF`.
//   5. `PSCI SYSTEM_RESET` warm reboot & `--no-reboot` tests (IR & JIT).
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <libfdt.h>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/mmu/address_space.hpp"
#include "core/types.hpp"
#include "host/virt/hypervisor.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/board_factory.hpp"
#include "machine/boards/arm_virt/arm_virt_board.hpp"
#include "machine/boards/arm_virt/arm_virt_fdt.hpp"
#include "machine/boards/arm_virt/arm_virt_map.hpp"
#include "machine/boot/boot_loader.hpp"
#include "machine/cpu_context.hpp"
#include "machine/machine.hpp"
#include "tests/a64_asm_gen.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::Arm64BootLoadRequest;
using prism::ArmVirtBoard;
using prism::ArmVirtFdtConfig;
using prism::BoardKind;
using prism::ErrorCode;
using prism::GuestArch;
using prism::Machine;
using prism::MachineConfig;
using prism::Status;

namespace asm64 = prism::a64_asm;
namespace sys = prism::a64_sysreg;
namespace vmap = prism::arm_virt_map;

constexpr uint16_t kIccPmrEl1 = prism::EncodeA64SysRegKey(3, 0, 4, 6, 0);
constexpr uint16_t kIccSgi1rEl1 = prism::EncodeA64SysRegKey(3, 0, 12, 11, 5);
constexpr uint16_t kIccIar1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 0);
constexpr uint16_t kIccEoir1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 1);
constexpr uint16_t kIccIgrpen1El1 = prism::EncodeA64SysRegKey(3, 0, 12, 12, 7);

// RAII temporary directory cleaned up automatically after each test.
class TempDir {
 public:
  explicit TempDir(const std::string& tag) {
    path_ = std::filesystem::temp_directory_path() / ("prism_arm_virt_" + tag);
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  const std::filesystem::path& Path() const { return path_; }

 private:
  std::filesystem::path path_;
};

void WriteLe32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
  buf[off + 0U] = static_cast<uint8_t>(v & 0xFFU);
  buf[off + 1U] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  buf[off + 2U] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  buf[off + 3U] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

void WriteLe64(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
  WriteLe32(buf, off, static_cast<uint32_t>(v & 0xFFFF'FFFFULL));
  WriteLe32(buf, off + 4U, static_cast<uint32_t>(v >> 32));
}

void WriteBinaryFile(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.is_open());
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  ASSERT_TRUE(out.good());
}

void EmitLoadImm64(std::vector<uint32_t>& out, uint8_t rd, uint64_t val) {
  out.push_back(asm64::Movz(true, rd, static_cast<uint16_t>(val & 0xFFFFU), 0U));
  for (uint8_t hw = 1U; hw < 4U; ++hw) {
    const uint16_t chunk = static_cast<uint16_t>((val >> (hw * 16U)) & 0xFFFFU);
    if (chunk != 0U) {
      out.push_back(asm64::Movk(true, rd, chunk, hw));
    }
  }
}

void EmitPrintChar(std::vector<uint32_t>& out, uint8_t uart_reg, uint8_t tmp_reg, char ch) {
  out.push_back(asm64::Movz(false, tmp_reg, static_cast<uint16_t>(static_cast<uint8_t>(ch)), 0U));
  // STRB Wtmp, [Xuart, #0]
  out.push_back(asm64::LdrStrUimm(/*size=*/0U, /*opc=*/0U, tmp_reg, uart_reg, 0U));
}

void EmitCheckOrFail(std::vector<uint32_t>& out, uint8_t pass_cond, uint8_t uart_reg,
                     uint8_t tmp_reg, char code) {
  const size_t br_idx = out.size();
  out.push_back(0U);  // Patched below with exact skip distance.
  EmitPrintChar(out, uart_reg, tmp_reg, '!');
  EmitPrintChar(out, uart_reg, tmp_reg, code);
  EmitLoadImm64(out, 0U, 0x8400'0008ULL);  // PSCI SYSTEM_OFF
  out.push_back(asm64::Hvc(0U));
  out[br_idx] = asm64::BCond(pass_cond, static_cast<int32_t>((out.size() - br_idx) * 4U));
}

void EmitCheckZeroOrFail(std::vector<uint32_t>& out, uint8_t reg, uint8_t uart_reg, uint8_t tmp_reg,
                         char code) {
  const size_t br_idx = out.size();
  out.push_back(0U);
  EmitPrintChar(out, uart_reg, tmp_reg, '!');
  EmitPrintChar(out, uart_reg, tmp_reg, code);
  EmitLoadImm64(out, 0U, 0x8400'0008ULL);  // PSCI SYSTEM_OFF
  out.push_back(asm64::Hvc(0U));
  out[br_idx] =
      asm64::Cbz(true, /*nz=*/false, reg, static_cast<int32_t>((out.size() - br_idx) * 4U));
}

void CopyInsns(std::vector<uint8_t>& img, size_t byte_off, const std::vector<uint32_t>& insns) {
  ASSERT_LE(byte_off + insns.size() * 4U, img.size());
  for (size_t i = 0U; i < insns.size(); ++i) {
    WriteLe32(img, byte_off + i * 4U, insns[i]);
  }
}

// Synthesizes a valid 64-byte `ARM\x64` Linux `Image` whose first instruction
// branches to `0x0080` (`cpu0_entry`), with CPU 1 entry at `0x1000`, EL1 vector
// table at `0x2000` (2 KiB aligned), and shared scratch DRAM at `0x4000`.
void BuildSmpHardwareTestImage(const std::filesystem::path& img_path) {
  constexpr uint64_t kTextOffset = 0x80000ULL;
  constexpr uint64_t kImageBase = vmap::kDramBase + kTextOffset;  // 0x4008'0000
  constexpr uint64_t kCpu0Off = 0x0080ULL;
  constexpr uint64_t kCpu1Off = 0x1000ULL;
  constexpr uint64_t kVecOff = 0x2000ULL;
  constexpr uint64_t kSharedOff = 0x4000ULL;
  constexpr uint64_t kStack0Top = kImageBase + 0x7000ULL;
  constexpr uint64_t kStack1Top = kImageBase + 0x8000ULL;

  constexpr uint64_t kCpu1Entry = kImageBase + kCpu1Off;
  constexpr uint64_t kVecBase = kImageBase + kVecOff;
  constexpr uint64_t kSharedBase = kImageBase + kSharedOff;
  // Shared memory offsets (64-bit slots):
  //   +0x00: cpu1_ready (0 -> 1)
  //   +0x08: irq_seen_mask (bit 3 = SGI 3, bit 27 = PPI 27)
  //   +0x10: cpu1_done (0 -> 1)

  std::vector<uint8_t> img(0x9000U, 0U);

  // 64-byte ARM64 Linux `Image` header:
  //   +0x00: `B +0x80` (branch over 64-byte header to `cpu0_entry`)
  //   +0x08: text_offset = 0x80000
  //   +0x10: image_size  = 0x9000
  //   +0x38: magic       = "ARM\x64" (0x644D5241)
  WriteLe32(img, 0x00U, asm64::B(static_cast<int32_t>(kCpu0Off)));
  WriteLe64(img, 0x08U, kTextOffset);
  WriteLe64(img, 0x10U, img.size());
  WriteLe32(img, 0x38U, 0x644D5241U);

  // --- CPU 0 entry (`+0x0080`) ---
  std::vector<uint32_t> c0;
  // Keep `X0` (DTB physical address) in `X19`.
  c0.push_back(asm64::AddImm(true, 19U, 0U, 0U));
  EmitLoadImm64(c0, 20U, vmap::kPl011Base);
  EmitLoadImm64(c0, 21U, kSharedBase);
  EmitLoadImm64(c0, 1U, kStack0Top);
  c0.push_back(asm64::AddImm(true, 31U, 1U, 0U));  // MOV SP, X1

  // 1. Verify DTB header magic (`0xD00DFEED` big-endian == `0xEDFE0DD0` LE).
  c0.push_back(asm64::LdrStrUimm(/*size=*/2U, /*opc=*/1U, 1U, 19U, 0U));  // LDR W1, [X19]
  EmitLoadImm64(c0, 2U, 0xEDFE'0DD0ULL);
  c0.push_back(asm64::AddSubShifted(false, /*is_sub=*/true, /*set_flags=*/true, 31U, 1U, 2U));
  EmitCheckOrFail(c0, /*EQ=*/0U, 20U, 3U, 'D');

  // 2. Verify PL031 RTC returns a sane UTC epoch timestamp (> 1,700,000,000).
  EmitLoadImm64(c0, 1U, vmap::kPl031Base);
  c0.push_back(asm64::LdrStrUimm(/*size=*/2U, /*opc=*/1U, 2U, 1U, 0U));  // LDR W2, [PL031_DR]
  EmitLoadImm64(c0, 3U, 1'700'000'000ULL);
  c0.push_back(asm64::AddSubShifted(true, /*is_sub=*/true, /*set_flags=*/true, 31U, 2U, 3U));
  EmitCheckOrFail(c0, /*HI=*/8U, 20U, 4U, 'T');

  // 3. Query `PSCI_VERSION` (`0x8400'0000`) -> expect `0x0001'0001`.
  EmitLoadImm64(c0, 0U, 0x8400'0000ULL);
  c0.push_back(asm64::Hvc(0U));
  EmitLoadImm64(c0, 1U, 0x0001'0001ULL);
  c0.push_back(asm64::AddSubShifted(false, /*is_sub=*/true, /*set_flags=*/true, 31U, 0U, 1U));
  EmitCheckOrFail(c0, /*EQ=*/0U, 20U, 4U, 'V');

  // 4. Enable GICv3 Distributor (`GICD_CTLR = EnableGrp1NS | ARE_NS = 0x12`)
  //    and wake CPU 0 Redistributor (`GICR_WAKER = 0`).
  EmitLoadImm64(c0, 1U, vmap::kGicdBase);
  c0.push_back(asm64::Movz(false, 2U, 0x12U, 0U));
  c0.push_back(asm64::LdrStrUimm(/*size=*/2U, /*opc=*/0U, 2U, 1U, 0U));

  EmitLoadImm64(c0, 1U, vmap::kGicrBase + 0x14ULL);
  c0.push_back(asm64::LdrStrUimm(/*size=*/2U, /*opc=*/0U, 31U, 1U, 0U));  // STR WZR, [GICR_WAKER]

  EmitPrintChar(c0, 20U, 3U, 'C');
  EmitPrintChar(c0, 20U, 3U, '0');
  EmitPrintChar(c0, 20U, 3U, ':');

  // 5. Boot CPU 1 via `PSCI CPU_ON` (`0xC400'0003`, mpidr=1, entry=kCpu1Entry, ctx=0x1234'5678).
  EmitLoadImm64(c0, 0U, 0xC400'0003ULL);
  c0.push_back(asm64::Movz(true, 1U, 1U, 0U));
  EmitLoadImm64(c0, 2U, kCpu1Entry);
  EmitLoadImm64(c0, 3U, 0x1234'5678ULL);
  c0.push_back(asm64::Hvc(0U));
  EmitCheckZeroOrFail(c0, 0U, 20U, 4U, 'P');

  // 6. Spin-wait until CPU 1 signals `shared[0] != 0` (`cpu1_ready`).
  const size_t wait_ready_idx = c0.size();
  c0.push_back(asm64::Ldar(/*size=*/3U, 1U, 21U));  // LDAR X1, [X21]
  c0.push_back(
      asm64::Cbz(true, /*nz=*/false, 1U, -static_cast<int32_t>((c0.size() - wait_ready_idx) * 4U)));

  // 7. Broadcast `TLBI VMALLE1IS` and `IC IALLUIS` across SMP CPUs to exercise
  //    safepoint-synchronized cross-CPU TLB/I-cache invalidation.
  c0.push_back(asm64::Sys(/*op1=*/0U, /*crn=*/8U, /*crm=*/3U, /*op2=*/0U, 31U));  // TLBI VMALLE1IS
  c0.push_back(asm64::Sys(/*op1=*/0U, /*crn=*/7U, /*crm=*/1U, /*op2=*/0U, 31U));  // IC IALLUIS
  c0.push_back(asm64::DsbSy());
  c0.push_back(asm64::Isb());

  // 8. Send SGI #3 to CPU 1 via `MSR ICC_SGI1R_EL1` (`INTID = 3 << 24 | TargetList = 1 << 1`).
  EmitLoadImm64(c0, 1U, (uint64_t{3} << 24) | (uint64_t{1} << 1));
  c0.push_back(asm64::Msr(kIccSgi1rEl1, 1U));
  c0.push_back(asm64::Isb());

  // 9. Spin-wait until CPU 1 signals `shared[2] != 0` (`cpu1_done`).
  c0.push_back(asm64::AddImm(true, 22U, 21U, 16U));  // X22 = &shared[2]
  const size_t wait_done_idx = c0.size();
  c0.push_back(asm64::Ldar(/*size=*/3U, 1U, 22U));
  c0.push_back(
      asm64::Cbz(true, /*nz=*/false, 1U, -static_cast<int32_t>((c0.size() - wait_done_idx) * 4U)));

  // 10. Print `"OK\n"` and shut down via `PSCI SYSTEM_OFF` (`0x8400'0008`).
  EmitPrintChar(c0, 20U, 3U, 'O');
  EmitPrintChar(c0, 20U, 3U, 'K');
  EmitPrintChar(c0, 20U, 3U, '\n');

  EmitLoadImm64(c0, 0U, 0x8400'0008ULL);
  c0.push_back(asm64::Hvc(0U));
  c0.push_back(asm64::B(0));

  CopyInsns(img, kCpu0Off, c0);

  // --- CPU 1 entry (`+0x1000`) ---
  std::vector<uint32_t> c1;
  EmitLoadImm64(c1, 20U, vmap::kPl011Base);
  EmitLoadImm64(c1, 21U, kSharedBase);
  EmitLoadImm64(c1, 1U, kStack1Top);
  c1.push_back(asm64::AddImm(true, 31U, 1U, 0U));  // MOV SP, X1

  // 1. Verify `X0 == 0x1234'5678` (`context_id` from `PSCI CPU_ON`).
  EmitLoadImm64(c1, 1U, 0x1234'5678ULL);
  c1.push_back(asm64::AddSubShifted(true, /*is_sub=*/true, /*set_flags=*/true, 31U, 0U, 1U));
  EmitCheckOrFail(c1, /*EQ=*/0U, 20U, 3U, 'X');

  // 2. Verify `MPIDR_EL1 & 0xFF == 1`.
  c1.push_back(asm64::Mrs(1U, sys::kMpidrEl1));
  c1.push_back(
      asm64::LogicalImm(true, /*AND=*/0U, 1U, 1U, /*N=*/true, 0U, 7U));  // AND X1, X1, #0xFF
  c1.push_back(asm64::SubsImm(true, 31U, 1U, 1U));
  EmitCheckOrFail(c1, /*EQ=*/0U, 20U, 3U, 'M');

  // 3. Install `VBAR_EL1 = kVecBase`.
  EmitLoadImm64(c1, 1U, kVecBase);
  c1.push_back(asm64::Msr(sys::kVbarEl1, 1U));
  c1.push_back(asm64::Isb());

  // 4. Configure CPU 1 GICR (`kGicrBase + 0x20000`) & CPU Interface:
  //    - Clear `GICR_WAKER.ProcessorSleep` (`+0x14 = 0`).
  //    - Enable SGI 3 and PPI 27 (`GICR_SGI + 0x100 = (1<<3) | (1<<27)`).
  //    - `ICC_PMR_EL1 = 0xFF`, `ICC_IGRPEN1_EL1 = 1`.
  EmitLoadImm64(c1, 1U, vmap::kGicrBase + vmap::kGicrStride + 0x14ULL);
  c1.push_back(asm64::LdrStrUimm(/*size=*/2U, /*opc=*/0U, 31U, 1U, 0U));

  EmitLoadImm64(c1, 1U, vmap::kGicrBase + vmap::kGicrStride + 0x10100ULL);
  EmitLoadImm64(c1, 2U, (uint64_t{1} << 3) | (uint64_t{1} << 27));
  c1.push_back(asm64::LdrStrUimm(/*size=*/2U, /*opc=*/0U, 2U, 1U, 0U));

  c1.push_back(asm64::Movz(true, 1U, 0xFFU, 0U));
  c1.push_back(asm64::Msr(kIccPmrEl1, 1U));
  c1.push_back(asm64::Movz(true, 1U, 1U, 0U));
  c1.push_back(asm64::Msr(kIccIgrpen1El1, 1U));
  c1.push_back(asm64::Isb());

  // Unmask IRQs (`MSR DAIFClr, #2`).
  c1.push_back(asm64::MsrPstateImm(/*op1=*/3U, /*crm=*/2U, /*op2=*/7U));

  // 5. Signal `cpu1_ready = 1` (`shared[0]`) and sleep in `WFI` waiting for SGI #3.
  c1.push_back(asm64::Movz(true, 1U, 1U, 0U));
  c1.push_back(asm64::Stlr(/*size=*/3U, 1U, 21U));  // STLR X1, [X21]

  c1.push_back(asm64::AddImm(true, 23U, 21U, 8U));  // X23 = &shared[1] (`irq_seen_mask`)
  const size_t wait_sgi_idx = c1.size();
  c1.push_back(asm64::Ldar(/*size=*/3U, 1U, 23U));
  c1.push_back(asm64::Tbz(/*nz=*/true, 1U, 3U, 12));  // if bit 3 set -> exit loop (+3 insns)
  c1.push_back(asm64::Wfi());
  c1.push_back(asm64::B(-static_cast<int32_t>((c1.size() - wait_sgi_idx) * 4U)));

  // 6. Arm Generic Timer Virtual Timer (`CNTV_TVAL_EL0 = 5000`, `CNTV_CTL_EL0 = 1`)
  //    and sleep in `WFI` until PPI 27 fires (~80 us at 62.5 MHz wall clock).
  c1.push_back(asm64::Movz(true, 1U, 5000U, 0U));
  c1.push_back(asm64::Msr(sys::kCntvTvalEl0, 1U));
  c1.push_back(asm64::Movz(true, 1U, 1U, 0U));
  c1.push_back(asm64::Msr(sys::kCntvCtlEl0, 1U));
  c1.push_back(asm64::Isb());

  const size_t wait_timer_idx = c1.size();
  c1.push_back(asm64::Ldar(/*size=*/3U, 1U, 23U));
  c1.push_back(asm64::Tbz(/*nz=*/true, 1U, 27U, 12));  // if bit 27 set -> exit loop
  c1.push_back(asm64::Wfi());
  c1.push_back(asm64::B(-static_cast<int32_t>((c1.size() - wait_timer_idx) * 4U)));

  // 7. Print `"C1+"`, signal `cpu1_done = 1`, and power off via `PSCI CPU_OFF`.
  EmitPrintChar(c1, 20U, 3U, 'C');
  EmitPrintChar(c1, 20U, 3U, '1');
  EmitPrintChar(c1, 20U, 3U, '+');

  c1.push_back(asm64::AddImm(true, 22U, 21U, 16U));
  c1.push_back(asm64::Movz(true, 1U, 1U, 0U));
  c1.push_back(asm64::Stlr(/*size=*/3U, 1U, 22U));

  EmitLoadImm64(c1, 0U, 0x8400'0002ULL);  // PSCI CPU_OFF
  c1.push_back(asm64::Hvc(0U));
  c1.push_back(asm64::B(0));

  CopyInsns(img, kCpu1Off, c1);

  // --- EL1h IRQ Vector (`VBAR_EL1 + 0x280`) ---
  // Uses X9..X13 (caller-free scratch in our test), claims `ICC_IAR1_EL1`,
  // masks `CNTV_CTL_EL0` if `INTID == 27`, sets bit `INTID` in `shared[1]`,
  // acknowledges via `ICC_EOIR1_EL1`, and returns via `ERET`.
  std::vector<uint32_t> irq_vec;
  irq_vec.push_back(asm64::Mrs(9U, kIccIar1El1));         // X9 = INTID
  irq_vec.push_back(asm64::SubsImm(true, 31U, 9U, 27U));  // CMP X9, #27
  irq_vec.push_back(asm64::BCond(/*NE=*/1U, 12));         // B.NE +3 insns
  irq_vec.push_back(asm64::Msr(sys::kCntvCtlEl0, 31U));   // Disable virtual timer
  irq_vec.push_back(asm64::Isb());
  // Set `(1 << X9)` in `shared[1]` (`X21 + 8`):
  irq_vec.push_back(asm64::Movz(true, 10U, 1U, 0U));
  irq_vec.push_back(asm64::DataProc2(true, /*LSLV=*/8U, 10U, 10U, 9U));         // LSL X10, X10, X9
  irq_vec.push_back(asm64::LdrStrUimm(/*size=*/3U, /*opc=*/1U, 11U, 21U, 1U));  // LDR X11, [X21,#8]
  irq_vec.push_back(asm64::LogicalShifted(true, /*ORR=*/1U, false, 11U, 11U, 10U));
  irq_vec.push_back(asm64::LdrStrUimm(/*size=*/3U, /*opc=*/0U, 11U, 21U, 1U));  // STR X11, [X21,#8]
  irq_vec.push_back(asm64::DsbSy());
  irq_vec.push_back(asm64::Msr(kIccEoir1El1, 9U));
  irq_vec.push_back(asm64::Isb());
  irq_vec.push_back(asm64::Eret());

  CopyInsns(img, kVecOff + 0x280U, irq_vec);
  WriteBinaryFile(img_path, img);
}

// Synthesizes a minimal ARM64 Linux `Image` that prints `'R'` to PL011 and
// invokes `PSCI SYSTEM_RESET` (`0x8400'0009`).
void BuildSystemResetImage(const std::filesystem::path& img_path) {
  constexpr uint64_t kTextOffset = 0x80000ULL;
  constexpr uint64_t kEntryOff = 0x0080ULL;

  std::vector<uint8_t> img(0x1000U, 0U);
  WriteLe32(img, 0x00U, asm64::B(static_cast<int32_t>(kEntryOff)));
  WriteLe64(img, 0x08U, kTextOffset);
  WriteLe64(img, 0x10U, img.size());
  WriteLe32(img, 0x38U, 0x644D5241U);

  std::vector<uint32_t> code;
  EmitLoadImm64(code, 1U, vmap::kPl011Base);
  EmitPrintChar(code, 1U, 2U, 'R');
  EmitLoadImm64(code, 0U, 0x8400'0009ULL);  // PSCI SYSTEM_RESET
  code.push_back(asm64::Hvc(0U));
  code.push_back(asm64::B(0));

  CopyInsns(img, kEntryOff, code);
  WriteBinaryFile(img_path, img);
}

// -----------------------------------------------------------------------------
// 1. `BuildArmVirtFdt` Devicetree v17 Verification
// -----------------------------------------------------------------------------

TEST(ArmVirtMachineTest, BuildArmVirtFdtValidatesAndDescribesQemuVirt) {
  ArmVirtFdtConfig cfg{};
  cfg.num_cpus = 2U;
  cfg.dram_base = vmap::kDramBase;
  cfg.dram_size = 128ULL * 1024ULL * 1024ULL;
  cfg.bootargs = "console=ttyAMA0 earlycon=pl011,0x09000000";
  cfg.initrd_range = std::make_pair(0x4400'0000ULL, 0x4410'0000ULL);
  cfg.enable_its = true;
  cfg.virtio_mmio_slots.push_back(prism::VirtioMmioSlotDesc{
      .slot = 0U,
      .base = vmap::kVirtioMmioBase,
      .size = vmap::kVirtioMmioStride,
      .irq = vmap::kIntidVirtioBase,
  });
  cfg.pcie_host = prism::PcieHostDesc{
      .ecam_base = vmap::kPcieEcamBase,
      .ecam_size = vmap::kPcieEcamSize,
      .mmio32_base = vmap::kPcieMmio32Base,
      .mmio32_size = vmap::kPcieMmio32Size,
      .mmio64_base = vmap::kPcieMmio64DefaultBase,
      .mmio64_size = vmap::kPcieMmio64Size,
      .irq_base = vmap::kIntidPcieBase,
  };

  auto fdt_res = prism::BuildArmVirtFdt(cfg);
  ASSERT_TRUE(fdt_res.IsOk()) << fdt_res.GetStatus().Message();
  const void* fdt = fdt_res.Value().data();
  ASSERT_EQ(fdt_check_header(fdt), 0);

  // Root compatible & core nodes.
  int len = 0;
  const char* root_compat = static_cast<const char*>(fdt_getprop(fdt, 0, "compatible", &len));
  ASSERT_NE(root_compat, nullptr);
  EXPECT_STREQ(root_compat, "linux,dummy-virt");

  const int chosen = fdt_path_offset(fdt, "/chosen");
  ASSERT_GE(chosen, 0);
  const char* bootargs = static_cast<const char*>(fdt_getprop(fdt, chosen, "bootargs", &len));
  ASSERT_NE(bootargs, nullptr);
  EXPECT_STREQ(bootargs, cfg.bootargs.c_str());

  const char* stdout_path = static_cast<const char*>(fdt_getprop(fdt, chosen, "stdout-path", &len));
  ASSERT_NE(stdout_path, nullptr);
  EXPECT_STREQ(stdout_path, "/pl011@9000000");

  int seed_len = 0;
  ASSERT_NE(fdt_getprop(fdt, chosen, "rng-seed", &seed_len), nullptr);
  EXPECT_EQ(seed_len, 32);

  EXPECT_NE(fdt_getprop(fdt, chosen, "linux,initrd-start", &len), nullptr);
  EXPECT_NE(fdt_getprop(fdt, chosen, "linux,initrd-end", &len), nullptr);

  // SMP CPUs & PSCI node.
  EXPECT_GE(fdt_path_offset(fdt, "/cpus/cpu@0"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/cpus/cpu@1"), 0);
  const int cpu1 = fdt_path_offset(fdt, "/cpus/cpu@1");
  const char* enable_method =
      static_cast<const char*>(fdt_getprop(fdt, cpu1, "enable-method", &len));
  ASSERT_NE(enable_method, nullptr);
  EXPECT_STREQ(enable_method, "psci");

  const int psci = fdt_path_offset(fdt, "/psci");
  ASSERT_GE(psci, 0);
  const char* method = static_cast<const char*>(fdt_getprop(fdt, psci, "method", &len));
  ASSERT_NE(method, nullptr);
  EXPECT_STREQ(method, "hvc");

  // GICv3, ITS child node, Generic Timer, PL011, PL031, VirtIO-MMIO, PCIe, APB clock, and Memory.
  EXPECT_GE(fdt_path_offset(fdt, "/intc@8000000"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/intc@8000000/its@8080000"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/timer"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/pl011@9000000"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/pl031@9010000"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/virtio_mmio@a000000"), 0);
  const int pcie = fdt_path_offset(fdt, "/pcie@3f000000");
  ASSERT_GE(pcie, 0);
  EXPECT_NE(fdt_getprop(fdt, pcie, "msi-map", &len), nullptr);
  EXPECT_EQ(len, 16);           // 4 u32 cells
  EXPECT_NE(fdt_getprop(fdt, pcie, "interrupt-map", &len), nullptr);
  EXPECT_EQ(len, 16 * 10 * 4);  // 16 entries x 10 u32 cells (incl. 2 parent address cells)
  EXPECT_GE(fdt_path_offset(fdt, "/apb-pclk"), 0);
  EXPECT_GE(fdt_path_offset(fdt, "/memory@40000000"), 0);
}

TEST(ArmVirtMachineTest, BuildArmVirtFdtGicv2mModeForHvf) {
  prism::ArmVirtFdtConfig cfg{};
  cfg.num_cpus = 4U;
  cfg.dram_base = vmap::kDramBase;
  cfg.dram_size = 256ULL * 1024ULL * 1024ULL;
  cfg.bootargs = "console=ttyAMA0";
  cfg.enable_its = false;
  cfg.msi_mode = prism::ArmMsiMode::GICV2M;
  cfg.gicr_base = vmap::kHvfGicrBase;
  cfg.gicr_size = vmap::kHvfGicrSize;
  cfg.cpu_compatible = "arm,armv8";
  cfg.pcie_host = prism::PcieHostDesc{
      .ecam_base = vmap::kPcieEcamBase,
      .ecam_size = vmap::kPcieEcamSize,
      .mmio32_base = vmap::kPcieMmio32Base,
      .mmio32_size = vmap::kPcieMmio32Size,
      .mmio64_base = vmap::kPcieMmio64DefaultBase,
      .mmio64_size = vmap::kPcieMmio64Size,
      .irq_base = vmap::kIntidPcieBase,
  };

  auto fdt_res = prism::BuildArmVirtFdt(cfg);
  ASSERT_TRUE(fdt_res.IsOk()) << fdt_res.GetStatus().Message();
  const void* fdt = fdt_res.Value().data();
  ASSERT_EQ(fdt_check_header(fdt), 0);

  int len = 0;
  const int cpu0 = fdt_path_offset(fdt, "/cpus/cpu@0");
  ASSERT_GE(cpu0, 0);
  const char* cpu_compat = static_cast<const char*>(fdt_getprop(fdt, cpu0, "compatible", &len));
  ASSERT_NE(cpu_compat, nullptr);
  EXPECT_STREQ(cpu_compat, "arm,armv8");

  // GICv3 node must advertise the 32 MiB HVF GICR region and GICv2m frame (no ITS).
  const int intc = fdt_path_offset(fdt, "/intc@8000000");
  ASSERT_GE(intc, 0);
  const auto* reg_be = static_cast<const uint64_t*>(fdt_getprop(fdt, intc, "reg", &len));
  ASSERT_NE(reg_be, nullptr);
  ASSERT_EQ(len, 32);
  EXPECT_EQ(fdt64_to_cpu(reg_be[2]), vmap::kHvfGicrBase);
  EXPECT_EQ(fdt64_to_cpu(reg_be[3]), vmap::kHvfGicrSize);

  EXPECT_LT(fdt_path_offset(fdt, "/intc@8000000/its@8080000"), 0);
  const int v2m = fdt_path_offset(fdt, "/intc@8000000/v2m@8020000");
  ASSERT_GE(v2m, 0);
  const char* v2m_compat = static_cast<const char*>(fdt_getprop(fdt, v2m, "compatible", &len));
  ASSERT_NE(v2m_compat, nullptr);
  EXPECT_STREQ(v2m_compat, "arm,gic-v2m-frame");
  EXPECT_NE(fdt_getprop(fdt, v2m, "msi-controller", &len), nullptr);

  // PCIe node must use `msi-parent` pointing at `v2m@8020000` (not `msi-map`).
  const int pcie = fdt_path_offset(fdt, "/pcie@3f000000");
  ASSERT_GE(pcie, 0);
  EXPECT_EQ(fdt_getprop(fdt, pcie, "msi-map", &len), nullptr);
  const auto* msi_parent = static_cast<const uint32_t*>(fdt_getprop(fdt, pcie, "msi-parent", &len));
  ASSERT_NE(msi_parent, nullptr);
  ASSERT_EQ(len, 4);
  const auto* v2m_phandle = static_cast<const uint32_t*>(fdt_getprop(fdt, v2m, "phandle", &len));
  ASSERT_NE(v2m_phandle, nullptr);
  EXPECT_EQ(fdt32_to_cpu(*msi_parent), fdt32_to_cpu(*v2m_phandle));
}

// -----------------------------------------------------------------------------
// 2. `LoadArm64BootImages` Header, `.bss`, DTB Alignment & Initrd Verification
// -----------------------------------------------------------------------------

TEST(ArmVirtMachineTest, LoadArm64BootImagesHandlesImageHeaderBssDtbInitrd) {
  TempDir tmp("boot_loader");
  const auto img_path = tmp.Path() / "Image";
  const auto initrd_path = tmp.Path() / "initrd.cpio";
  const auto dtb_dump_path = tmp.Path() / "dump.dtb";

  // Build an ARM64 `Image` whose declared `image_size` (`0x10000`) exceeds the
  // on-disk file size (`0x2000`) so we can verify `.bss` tail zero-fill.
  std::vector<uint8_t> img(0x2000U, 0x5AU);
  WriteLe32(img, 0x00U, asm64::Nop());
  WriteLe64(img, 0x08U, 0x80000ULL);
  WriteLe64(img, 0x10U, 0x10000ULL);
  WriteLe32(img, 0x38U, 0x644D5241U);
  WriteBinaryFile(img_path, img);

  std::vector<uint8_t> initrd(0x1234U, 0x3CU);
  WriteBinaryFile(initrd_path, initrd);

  auto bus_res = AddressSpace::Create(vmap::kDramBase, 64ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace bus = std::move(bus_res).Value();

  // Poison DRAM with `0xAA` to prove `.bss` tail is explicitly zeroed.
  uint8_t* const dram_base_ptr = bus.DramHostPtr(vmap::kDramBase, bus.DramSize());
  ASSERT_NE(dram_base_ptr, nullptr);
  std::memset(dram_base_ptr, 0xAA, bus.DramSize());

  Arm64BootLoadRequest req{};
  req.kernel_path = img_path.string();
  req.initrd_path = initrd_path.string();
  req.dtb_dump_path = dtb_dump_path.string();
  req.build_fdt = [](uint64_t dram_base, uint64_t dram_size,
                     std::optional<std::pair<uint64_t, uint64_t>> initrd_range) {
    ArmVirtFdtConfig fdt_cfg{};
    fdt_cfg.num_cpus = 2U;
    fdt_cfg.dram_base = dram_base;
    fdt_cfg.dram_size = dram_size;
    fdt_cfg.bootargs = "console=ttyAMA0";
    fdt_cfg.initrd_range = initrd_range;
    return prism::BuildArmVirtFdt(fdt_cfg);
  };

  auto res = prism::LoadArm64BootImages(req, bus);
  ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
  EXPECT_TRUE(res.Value().is_linux_image);
  EXPECT_EQ(res.Value().entry_pc, vmap::kDramBase + 0x80000ULL);

  // DTB must be 2 MiB-aligned within the first 512 MiB of DRAM.
  const Addr dtb_addr = res.Value().dtb_addr;
  EXPECT_EQ(dtb_addr % (2ULL * 1024ULL * 1024ULL), 0ULL);
  EXPECT_LT(dtb_addr - vmap::kDramBase, 512ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(fdt_check_header(dram_base_ptr + (dtb_addr - vmap::kDramBase)), 0);

  // Verify `.bss` tail `[0x2000, 0x10000)` was zeroed while payload remained intact.
  const uint8_t* loaded_kernel = dram_base_ptr + 0x80000ULL;
  EXPECT_EQ(loaded_kernel[0x1FFFU], 0x5AU);
  EXPECT_EQ(loaded_kernel[0x2000U], 0x00U);
  EXPECT_EQ(loaded_kernel[0xFFFFU], 0x00U);

  // Verify initrd placement and `--dtb-dump` file output.
  ASSERT_TRUE(res.Value().initrd_range.has_value());
  EXPECT_EQ(res.Value().initrd_range->second - res.Value().initrd_range->first, initrd.size());
  EXPECT_TRUE(std::filesystem::exists(dtb_dump_path));

  // Verify an invalid-magic flat binary is rejected with `ELF_ERROR`.
  const auto bad_path = tmp.Path() / "bad.bin";
  WriteBinaryFile(bad_path, std::vector<uint8_t>(128U, 0x00U));
  req.kernel_path = bad_path.string();
  auto bad_res = prism::LoadArm64BootImages(req, bus);
  ASSERT_FALSE(bad_res.IsOk());
  EXPECT_EQ(bad_res.GetStatus().Code(), ErrorCode::ELF_ERROR);
}

// -----------------------------------------------------------------------------
// 3. `ValidateBoardConfig` Flag Validation for `aarch64 virt`
// -----------------------------------------------------------------------------

TEST(ArmVirtMachineTest, ValidateBoardConfigRejectsUnsupportedArmVirtFlags) {
  MachineConfig base{};
  base.platform.arch = GuestArch::AARCH64;
  base.platform.board_kind = BoardKind::VIRT;
  base.platform.num_cpus = 2U;
  EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

  auto expect_invalid = [](const MachineConfig& cfg) {
    const Status st = prism::ValidateBoardConfig(cfg);
    EXPECT_FALSE(st.IsOk());
    EXPECT_EQ(st.Code(), ErrorCode::INVALID_ARGUMENT);
  };

  auto bad_smp0 = base;
  bad_smp0.platform.num_cpus = 0U;
  expect_invalid(bad_smp0);

  auto bad_smp9 = base;
  bad_smp9.platform.num_cpus = prism::kMaxCpus + 1U;
  expect_invalid(bad_smp9);

  auto bad_bios = base;
  bad_bios.boot.bios_path = "/tmp/fw.bin";
  expect_invalid(bad_bios);

  auto bad_aia = base;
  bad_aia.platform.aia_mode = prism::AiaMode::APLIC;
  expect_invalid(bad_aia);

  // Full VirtIO/PCIe parity flags are now accepted on `aarch64 virt`.
  auto full_virtio = base;
  full_virtio.boot.disk_path = "/tmp/disk.img";
  full_virtio.platform.net_mode = MachineConfig::NetMode::USER;
  full_virtio.platform.vnc_listen = "127.0.0.1:5900";
  full_virtio.platform.audio_spec = "null";
  full_virtio.platform.shares.push_back(prism::ShareConfig{.host_path = "/tmp", .tag = "host"});
  full_virtio.platform.console_mode = MachineConfig::ConsoleMode::VIRTIO;
  full_virtio.platform.virtio_transport_explicit = true;
  EXPECT_TRUE(prism::ValidateBoardConfig(full_virtio).IsOk());
}

// -----------------------------------------------------------------------------
// 4. Full `Machine` `--smp 2` End-to-End Integration (IR_INTERP & JIT)
// -----------------------------------------------------------------------------

void RunSmpHardwareIntegration(MachineConfig::ExecMode mode, const std::string& tag) {
  TempDir tmp(tag);
  const auto img_path = tmp.Path() / "Image";
  BuildSmpHardwareTestImage(img_path);

  std::mutex tx_mu;
  std::string tx_out;

  MachineConfig cfg{};
  cfg.platform.arch = GuestArch::AARCH64;
  cfg.platform.board_kind = BoardKind::VIRT;
  cfg.platform.ram_mb = 32U;
  cfg.platform.num_cpus = 2U;
  cfg.platform.exec_mode = mode;
  cfg.boot.kernel_path = img_path.string();
  cfg.runtime.enable_stdin = false;
  cfg.runtime.max_insns = 5'000'000ULL;
  cfg.runtime.uart_tx_callback = [&](uint8_t byte) {
    std::lock_guard<std::mutex> lock(tx_mu);
    tx_out.push_back(static_cast<char>(byte));
  };

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();

  auto run_res = machine_res.Value()->Run();
  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(tx_out, "C0:C1+OK\n");
}

TEST(ArmVirtMachineTest, FullSmp2MachineIrInterpExercisesGicPl011Pl031TimerPsci) {
  RunSmpHardwareIntegration(MachineConfig::ExecMode::IR_INTERP, "smp2_ir");
}

TEST(ArmVirtMachineTest, FullSmp2MachineJitExercisesGicPl011Pl031TimerPsci) {
  RunSmpHardwareIntegration(MachineConfig::ExecMode::JIT, "smp2_jit");
}

// -----------------------------------------------------------------------------
// 5. `PSCI SYSTEM_RESET` Warm Reboot & `--no-reboot` (IR_INTERP & JIT)
// -----------------------------------------------------------------------------

void RunWarmRebootChecks(MachineConfig::ExecMode mode, const std::string& tag) {
  TempDir tmp(tag);
  const auto img_path = tmp.Path() / "Image";
  BuildSystemResetImage(img_path);

  // 5a. `--no-reboot` converts `PSCI SYSTEM_RESET` into a clean single-boot exit.
  {
    std::string tx_out;
    MachineConfig cfg{};
    cfg.platform.arch = GuestArch::AARCH64;
    cfg.platform.board_kind = BoardKind::VIRT;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 2U;
    cfg.platform.exec_mode = mode;
    cfg.platform.no_reboot = true;
    cfg.boot.kernel_path = img_path.string();
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 100'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t byte) { tx_out.push_back(static_cast<char>(byte)); };

    auto m = Machine::Create(cfg);
    ASSERT_TRUE(m.IsOk()) << m.GetStatus().Message();
    auto r = m.Value()->Run();
    ASSERT_TRUE(r.IsOk()) << r.GetStatus().Message();
    EXPECT_EQ(r.Value(), 0);
    EXPECT_EQ(tx_out, "R");
  }

  // 5b. With `no_reboot == false`, `PSCI SYSTEM_RESET` reloads DRAM + resets
  //     devices and boots cleanly repeatedly until `max_insns` halts the run.
  {
    std::string tx_out;
    MachineConfig cfg{};
    cfg.platform.arch = GuestArch::AARCH64;
    cfg.platform.board_kind = BoardKind::VIRT;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 2U;
    cfg.platform.exec_mode = mode;
    cfg.platform.no_reboot = false;
    cfg.boot.kernel_path = img_path.string();
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 200U;
    cfg.runtime.uart_tx_callback = [&](uint8_t byte) { tx_out.push_back(static_cast<char>(byte)); };

    auto m = Machine::Create(cfg);
    ASSERT_TRUE(m.IsOk()) << m.GetStatus().Message();
    auto r = m.Value()->Run();
    ASSERT_TRUE(r.IsOk()) << r.GetStatus().Message();
    EXPECT_EQ(r.Value(), 0);
    EXPECT_GE(tx_out.size(), 3U);
    for (char ch : tx_out) {
      EXPECT_EQ(ch, 'R');
    }
  }
}

TEST(ArmVirtMachineTest, PsciSystemResetWarmRebootAndNoRebootIrInterp) {
  RunWarmRebootChecks(MachineConfig::ExecMode::IR_INTERP, "reboot_ir");
}

TEST(ArmVirtMachineTest, PsciSystemResetWarmRebootAndNoRebootJit) {
  RunWarmRebootChecks(MachineConfig::ExecMode::JIT, "reboot_jit");
}

// -----------------------------------------------------------------------------
// 6. AArch64 GDB Sysreg XML, Active/Shadow SP, Powered-Off Info & MMU-OFF Watchpoints
// -----------------------------------------------------------------------------

TEST(ArmVirtMachineTest, Aarch64GdbSysregsActiveSpAndMmuOffWatchpoints) {
  auto bus_res = AddressSpace::Create(vmap::kDramBase, 2ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace bus = std::move(bus_res).Value();

  prism::CpuContext ctx(1U);
  auto cpu = std::make_unique<prism::Aarch64Cpu>(bus, ctx.tlb, 1U, std::function<void(uint64_t)>{},
                                                 /*smp_mode=*/true, []() { return 0x1234ULL; });
  prism::Aarch64Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);

  prism::CpuBootParams boot{};
  boot.entry_pc = vmap::kDramBase + 0x1000ULL;
  boot.secondary_start_off = true;
  ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);

  // 1. Powered-off secondary CPU reports `(OFF)` in `info threads`.
  EXPECT_TRUE(raw->IsPoweredOff());
  EXPECT_EQ(raw->FormatThreadExtraInfo(ctx), "CPU 1 (OFF)");

  // 2. Target XML includes both `target.xml` (`aarch64v` + `xi:include`) and `aarch64-sysregs.xml`.
  const auto xml = raw->BuildGdbTargetXmlMap();
  ASSERT_TRUE(xml.contains("target.xml"));
  ASSERT_TRUE(xml.contains("aarch64-sysregs.xml"));
  EXPECT_NE(xml.at("target.xml").find("type=\"aarch64v\""), std::string::npos);
  EXPECT_NE(xml.at("target.xml").find("aarch64-sysregs.xml"), std::string::npos);
  EXPECT_NE(xml.at("aarch64-sysregs.xml").find("sctlr_el1"), std::string::npos);
  EXPECT_NE(xml.at("aarch64-sysregs.xml").find("cntvct_el0"), std::string::npos);

  // 3. Active vs shadow `sp_el0`/`sp_el1` and privilege-free sysreg read in EL0t.
  auto read_u64 = [&](uint32_t regnum) -> uint64_t {
    std::vector<uint8_t> bytes;
    EXPECT_TRUE(raw->ReadGdbReg(ctx, regnum, bytes));
    EXPECT_EQ(bytes.size(), 8U);
    uint64_t v = 0ULL;
    std::memcpy(&v, bytes.data(), 8U);
    return v;
  };
  auto write_u64 = [&](uint32_t regnum, uint64_t v) {
    std::array<uint8_t, 8> bytes{};
    std::memcpy(bytes.data(), &v, 8U);
    EXPECT_TRUE(raw->WriteGdbReg(ctx, regnum, bytes));
  };

  // In EL1h (`SPSel = 1`): `sp_el1` (reg 79) routes to `gpr[31]`, `sp_el0` (reg 78) to shadow.
  write_u64(prism::Aarch64Cpu::kGdbRegSysBase + 10U, 0xAAAA'0000ULL);  // sp_el0
  write_u64(prism::Aarch64Cpu::kGdbRegSysBase + 11U, 0xBBBB'0000ULL);  // sp_el1
  EXPECT_EQ(ctx.cpu.gpr[31], 0xBBBB'0000ULL);
  EXPECT_EQ(ctx.cpu.sp_el0, 0xAAAA'0000ULL);
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 10U), 0xAAAA'0000ULL);
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 11U), 0xBBBB'0000ULL);

  // Switch `cpsr` to EL0t -> `gpr[31]` swaps to `0xAAAA'0000`, and reading EL1
  // sysregs (`mpidr_el1`, `sctlr_el1`, `cntvct_el0`, `currentel`) still succeeds!
  std::array<uint8_t, 4> cpsr_el0{0U, 0U, 0U, 0U};
  ASSERT_TRUE(raw->WriteGdbReg(ctx, prism::Aarch64Cpu::kGdbRegCpsr, cpsr_el0));
  EXPECT_EQ(ctx.cpu.gpr[31], 0xAAAA'0000ULL);
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 10U), 0xAAAA'0000ULL);
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 11U), 0xBBBB'0000ULL);
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 14U), 0x8000'0001ULL);  // mpidr_el1
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 15U), 0ULL);            // currentel=EL0
  EXPECT_EQ(read_u64(prism::Aarch64Cpu::kGdbRegSysBase + 16U), 0x1234ULL);       // cntvct_el0

  // 4. MMU-OFF (`SCTLR_EL1.M == 0`) watchpoint regression: installing a watchpoint
  //    must prevent `SoftTlb` caching on the watched page so accesses never bypass it.
  const Addr watch_va = vmap::kDramBase + 0x2000ULL;
  const std::vector<prism::Watchpoint> wps = {
      prism::Watchpoint{.addr = watch_va, .len = 8U, .type = prism::WatchpointType::WRITE},
  };
  raw->SetGdbWatchpoints(&wps);
  ctx.tlb.FlushAll();

  uint64_t val = 0ULL;
  EXPECT_TRUE(raw->MmuDev().Load(ctx.cpu, raw->SysRegs(), watch_va, prism::MemWidth::U64, val));
  // Verify the page was NOT installed into `SoftTlb` while watchpoints are active.
  const size_t tlb_idx = (watch_va >> prism::kPageShift) & prism::SoftTlb::kIndexMask;
  EXPECT_NE(ctx.tlb.Data()[tlb_idx].read_tag, watch_va & ~prism::kPageMask);

  // Store to `watch_va` must hit the write watchpoint without raising a guest trap!
  prism::WatchpointHit hit{};
  EXPECT_FALSE(raw->MmuDev().Store(ctx.cpu, raw->SysRegs(), watch_va, prism::MemWidth::U64,
                                   0xDEADBEEFULL, /*unprivileged=*/false, /*require_aligned=*/false,
                                   &hit));
  EXPECT_FALSE(ctx.cpu.trap_pending);
  EXPECT_EQ(hit.type, prism::WatchpointType::WRITE);
  EXPECT_EQ(hit.addr, watch_va);
  raw->SetGdbWatchpoints(nullptr);
}

// -----------------------------------------------------------------------------
// 7. Full `Machine` HVF SMP2, PSCI (`CPU_ON`/`CPU_SUSPEND`/`SYSTEM_OFF`),
//    `ISV=0` Post-Index MMIO Fallback, and `ValidateBoardConfig` HVF Checks
// -----------------------------------------------------------------------------

TEST(ArmVirtMachineTest, HvfValidationAndFullSmp2MachinePsciIsv0Mmio) {
  // 7a. ValidateBoardConfig rejects unsupported HVF flag combinations.
  {
    MachineConfig bad_arch{};
    bad_arch.platform.arch = GuestArch::RISCV64;
    bad_arch.platform.exec_mode = MachineConfig::ExecMode::HVF;
    EXPECT_FALSE(prism::ValidateBoardConfig(bad_arch).IsOk());

    MachineConfig base{};
    base.platform.arch = GuestArch::AARCH64;
    base.platform.board_kind = BoardKind::VIRT;
    base.platform.exec_mode = MachineConfig::ExecMode::HVF;
    base.platform.virtio_fs_dax_mb = 0U;
    EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

    auto bad_insns = base;
    bad_insns.runtime.max_insns = 100ULL;
    EXPECT_FALSE(prism::ValidateBoardConfig(bad_insns).IsOk());

    auto bad_dax = base;
    bad_dax.platform.virtio_fs_dax_explicit = true;
    bad_dax.platform.virtio_fs_dax_mb = 64U;
    EXPECT_FALSE(prism::ValidateBoardConfig(bad_dax).IsOk());
  }

  const auto caps = prism::QueryHostHypervisorCapabilities();
  if (!caps.available || caps.backend != prism::HypervisorBackendKind::HVF) {
    GTEST_SKIP() << "Apple Silicon HVF unavailable on this host";
  }

  // Build an ARM64 Linux-header image exercising:
  //   - CPU 0 calls `PSCI CPU_ON` to start CPU 1 at `entry + 0x100` with `x0 = 'H'`.
  //   - CPU 0 calls `PSCI CPU_SUSPEND` (must return immediately without hanging!).
  //   - CPU 1 writes `'H'` to PL011 using a POST-INDEX store `str w0, [x1], #4`
  //     (`ISV = 0` Data Abort!) to prove the `ISV=0` fallback + writeback work,
  //     then sets shared flag in DRAM and calls `PSCI CPU_OFF`.
  //   - CPU 0 observes flag + writes `'!'` to PL011 and calls `PSCI SYSTEM_OFF`.
  TempDir tmp("hvf_smp2");
  const auto img_path = tmp.Path() / "Image";
  constexpr uint64_t kTextOffset = 0x80000ULL;
  constexpr uint64_t kEntry = vmap::kDramBase + kTextOffset;
  constexpr uint64_t kCpu1Entry = kEntry + 0x100ULL;
  constexpr uint64_t kFlagAddr = kEntry + 0x200ULL;

  std::vector<uint8_t> img(0x1000U, 0U);
  WriteLe32(img, 0x00U, 0x1400'0010U);  // `b +0x40`
  WriteLe64(img, 0x08U, kTextOffset);
  WriteLe64(img, 0x10U, 0x1000ULL);
  WriteLe32(img, 0x38U, 0x644D5241U);  // `"ARM\x64"`

  auto emit_u64 = [](std::vector<uint32_t>& out, uint8_t reg, uint64_t val) {
    out.push_back(asm64::Movz(true, reg, static_cast<uint16_t>(val & 0xFFFFU), 0U));
    if ((val >> 16) != 0ULL) {
      out.push_back(asm64::Movk(true, reg, static_cast<uint16_t>((val >> 16) & 0xFFFFU), 1U));
    }
    if ((val >> 32) != 0ULL) {
      out.push_back(asm64::Movk(true, reg, static_cast<uint16_t>((val >> 32) & 0xFFFFU), 2U));
    }
  };

  // CPU 0 code at `+0x40`.
  std::vector<uint32_t> cpu0;
  emit_u64(cpu0, 0U, 0xC400'0003ULL);  // `PSCI_CPU_ON_64`
  emit_u64(cpu0, 1U, 1ULL);            // target_cpu = 1
  emit_u64(cpu0, 2U, kCpu1Entry);
  emit_u64(cpu0, 3U, static_cast<uint64_t>('H'));
  cpu0.push_back(0xD400'0002U);  // `hvc #0`

  // Exercise `PSCI_CPU_SUSPEND_64` (must return cleanly under HVF without hanging).
  emit_u64(cpu0, 0U, 0xC400'0001ULL);
  emit_u64(cpu0, 1U, 0ULL);
  emit_u64(cpu0, 2U, 0ULL);
  emit_u64(cpu0, 3U, 0ULL);
  cpu0.push_back(0xD400'0002U);  // `hvc #0`

  // Spin until CPU 1 sets `*(uint64_t*)kFlagAddr == 1`.
  emit_u64(cpu0, 4U, kFlagAddr);
  cpu0.push_back(0xF940'0085U);  // `ldr x5, [x4]`
  cpu0.push_back(0xB4FF'FFE5U);  // `cbz x5, -4`

  // Write `'!'` to PL011 and power off (`PSCI_SYSTEM_OFF`).
  emit_u64(cpu0, 6U, vmap::kPl011Base);
  emit_u64(cpu0, 7U, static_cast<uint64_t>('!'));
  cpu0.push_back(0xB900'00C7U);        // `str w7, [x6]`
  emit_u64(cpu0, 0U, 0x8400'0008ULL);  // `PSCI_SYSTEM_OFF`
  cpu0.push_back(0xD400'0002U);        // `hvc #0`

  for (size_t i = 0U; i < cpu0.size(); ++i) {
    WriteLe32(img, 0x40U + i * 4U, cpu0[i]);
  }

  // CPU 1 code at `+0x100`:
  //   mov x1, kPl011Base
  //   str w0, [x1], #4   ; post-index writeback (`ISV = 0` MMIO fallback!)
  //   mov x2, kFlagAddr
  //   sub x3, x1, x6? -> check writeback: x1 must equal kPl011Base + 4!
  //   mov x3, #1; str x3, [x2]; PSCI_CPU_OFF
  std::vector<uint32_t> cpu1;
  emit_u64(cpu1, 1U, vmap::kPl011Base);
  // `STR W0, [X1], #4`: size=10, V=0, opc=00, imm9=4, idx=01 (post), Rn=1, Rt=0 -> 0xB8004420
  cpu1.push_back(0xB800'4420U);
  emit_u64(cpu1, 2U, kFlagAddr);
  // Store `x1 - kPl011Base` (must be 4 if post-index writeback worked!) to `kFlagAddr`.
  emit_u64(cpu1, 3U, vmap::kPl011Base);
  cpu1.push_back(0xCB03'0024U);        // `sub x4, x1, x3`
  cpu1.push_back(0xF900'0044U);        // `str x4, [x2]`
  emit_u64(cpu1, 0U, 0x8400'0002ULL);  // `PSCI_CPU_OFF`
  cpu1.push_back(0xD400'0002U);        // `hvc #0`

  for (size_t i = 0U; i < cpu1.size(); ++i) {
    WriteLe32(img, 0x100U + i * 4U, cpu1[i]);
  }

  WriteBinaryFile(img_path, img);

  std::string tx_out;
  MachineConfig cfg{};
  cfg.platform.arch = GuestArch::AARCH64;
  cfg.platform.board_kind = BoardKind::VIRT;
  cfg.platform.ram_mb = 32U;
  cfg.platform.num_cpus = 2U;
  cfg.platform.exec_mode = MachineConfig::ExecMode::HVF;
  cfg.platform.virtio_fs_dax_mb = 0U;
  cfg.boot.kernel_path = img_path.string();
  cfg.runtime.enable_stdin = false;
  cfg.runtime.uart_tx_callback = [&](uint8_t byte) { tx_out.push_back(static_cast<char>(byte)); };

  auto m = Machine::Create(cfg);
  ASSERT_TRUE(m.IsOk()) << m.GetStatus().Message();
  auto r = m.Value()->Run();
  ASSERT_TRUE(r.IsOk()) << r.GetStatus().Message();
  EXPECT_EQ(r.Value(), 0);
  EXPECT_EQ(tx_out, "H!");

  // Verify CPU 1's post-index `str w0, [x1], #4` actually wrote back `x1 += 4`!
  uint64_t flag_val = 0ULL;
  ASSERT_TRUE(m.Value()->Bus().ReadPhys(kFlagAddr, 8U, flag_val));
  EXPECT_EQ(flag_val, 4ULL);
  EXPECT_GT(m.Value()->Stats().vm_exits, 0ULL);
  EXPECT_GE(m.Value()->Stats().mmio_exits, 2ULL);
  EXPECT_GE(m.Value()->Stats().hypercall_exits, 4ULL);
}

// -----------------------------------------------------------------------------
// 8. Full `Machine` Linux ARM64 KVM SMP2, In-Kernel PSCI (`CPU_ON`/`CPU_OFF`/
//    `SYSTEM_OFF`), `KVM_CAP_ARM_NISV_TO_USER` (`ISV=0` MMIO), and Validation
// -----------------------------------------------------------------------------

TEST(ArmVirtMachineTest, KvmValidationAndFullSmp2MachinePsciIsv0Mmio) {
  // 8a. ValidateBoardConfig rejects unsupported KVM flag combinations on all hosts.
  {
    MachineConfig bad_arch{};
    bad_arch.platform.arch = GuestArch::RISCV64;
    bad_arch.platform.exec_mode = MachineConfig::ExecMode::KVM;
    EXPECT_FALSE(prism::ValidateBoardConfig(bad_arch).IsOk());

    MachineConfig base{};
    base.platform.arch = GuestArch::AARCH64;
    base.platform.board_kind = BoardKind::VIRT;
    base.platform.exec_mode = MachineConfig::ExecMode::KVM;
    base.platform.virtio_fs_dax_mb = 0U;
    EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

    auto bad_insns = base;
    bad_insns.runtime.max_insns = 100ULL;
    EXPECT_FALSE(prism::ValidateBoardConfig(bad_insns).IsOk());

    auto bad_dax = base;
    bad_dax.platform.virtio_fs_dax_explicit = true;
    bad_dax.platform.virtio_fs_dax_mb = 64U;
    EXPECT_FALSE(prism::ValidateBoardConfig(bad_dax).IsOk());
  }

  const auto caps = prism::QueryHostHypervisorCapabilities(prism::HypervisorBackendKind::KVM);
  if (!caps.available || caps.backend != prism::HypervisorBackendKind::KVM) {
    GTEST_SKIP() << "Linux ARM64 KVM (/dev/kvm) unavailable on this host";
  }

  // Build an ARM64 Linux-header image exercising Linux KVM's in-kernel PSCI
  // (`CPU_ON`, `CPU_OFF`, `SYSTEM_OFF`) + `KVM_EXIT_ARM_NISV` post-index store.
  TempDir tmp("kvm_smp2");
  const auto img_path = tmp.Path() / "Image";
  constexpr uint64_t kTextOffset = 0x80000ULL;
  constexpr uint64_t kEntry = vmap::kDramBase + kTextOffset;
  constexpr uint64_t kCpu1Entry = kEntry + 0x100ULL;
  constexpr uint64_t kFlagAddr = kEntry + 0x200ULL;

  std::vector<uint8_t> img(0x1000U, 0U);
  WriteLe32(img, 0x00U, 0x1400'0010U);  // `b +0x40`
  WriteLe64(img, 0x08U, kTextOffset);
  WriteLe64(img, 0x10U, 0x1000ULL);
  WriteLe32(img, 0x38U, 0x644D5241U);  // `"ARM\x64"`

  auto emit_u64 = [](std::vector<uint32_t>& out, uint8_t reg, uint64_t val) {
    out.push_back(asm64::Movz(true, reg, static_cast<uint16_t>(val & 0xFFFFU), 0U));
    if ((val >> 16) != 0ULL) {
      out.push_back(asm64::Movk(true, reg, static_cast<uint16_t>((val >> 16) & 0xFFFFU), 1U));
    }
    if ((val >> 32) != 0ULL) {
      out.push_back(asm64::Movk(true, reg, static_cast<uint16_t>((val >> 32) & 0xFFFFU), 2U));
    }
  };

  // CPU 0 code at `+0x40`: bring up CPU 1 via in-kernel `PSCI_CPU_ON_64`.
  std::vector<uint32_t> cpu0;
  emit_u64(cpu0, 0U, 0xC400'0003ULL);  // `PSCI_CPU_ON_64`
  emit_u64(cpu0, 1U, 1ULL);            // target_cpu = 1
  emit_u64(cpu0, 2U, kCpu1Entry);
  emit_u64(cpu0, 3U, static_cast<uint64_t>('K'));
  cpu0.push_back(0xD400'0002U);  // `hvc #0`

  // Spin until CPU 1 sets `*(uint64_t*)kFlagAddr != 0`.
  emit_u64(cpu0, 4U, kFlagAddr);
  cpu0.push_back(0xF940'0085U);  // `ldr x5, [x4]`
  cpu0.push_back(0xB4FF'FFE5U);  // `cbz x5, -4`

  // Write `'!'` to PL011 and trigger `PSCI_SYSTEM_OFF` (`KVM_EXIT_SYSTEM_EVENT`).
  emit_u64(cpu0, 6U, vmap::kPl011Base);
  emit_u64(cpu0, 7U, static_cast<uint64_t>('!'));
  cpu0.push_back(0xB900'00C7U);        // `str w7, [x6]`
  emit_u64(cpu0, 0U, 0x8400'0008ULL);  // `PSCI_SYSTEM_OFF`
  cpu0.push_back(0xD400'0002U);        // `hvc #0`

  for (size_t i = 0U; i < cpu0.size(); ++i) {
    WriteLe32(img, 0x40U + i * 4U, cpu0[i]);
  }

  // CPU 1 code at `+0x100`: post-index store `str w0, [x1], #4` (`ISV=0`),
  // record `x1 - kPl011Base` (must equal 4) to `kFlagAddr`, then `PSCI_CPU_OFF`.
  std::vector<uint32_t> cpu1;
  emit_u64(cpu1, 1U, vmap::kPl011Base);
  cpu1.push_back(0xB800'4420U);  // `str w0, [x1], #4`
  emit_u64(cpu1, 2U, kFlagAddr);
  emit_u64(cpu1, 3U, vmap::kPl011Base);
  cpu1.push_back(0xCB03'0024U);        // `sub x4, x1, x3`
  cpu1.push_back(0xF900'0044U);        // `str x4, [x2]`
  emit_u64(cpu1, 0U, 0x8400'0002ULL);  // `PSCI_CPU_OFF`
  cpu1.push_back(0xD400'0002U);        // `hvc #0`

  for (size_t i = 0U; i < cpu1.size(); ++i) {
    WriteLe32(img, 0x100U + i * 4U, cpu1[i]);
  }

  WriteBinaryFile(img_path, img);

  std::string tx_out;
  MachineConfig cfg{};
  cfg.platform.arch = GuestArch::AARCH64;
  cfg.platform.board_kind = BoardKind::VIRT;
  cfg.platform.ram_mb = 32U;
  cfg.platform.num_cpus = 2U;
  cfg.platform.exec_mode = MachineConfig::ExecMode::KVM;
  cfg.platform.virtio_fs_dax_mb = 0U;
  cfg.boot.kernel_path = img_path.string();
  cfg.runtime.enable_stdin = false;
  cfg.runtime.uart_tx_callback = [&](uint8_t byte) { tx_out.push_back(static_cast<char>(byte)); };

  auto m = Machine::Create(cfg);
  ASSERT_TRUE(m.IsOk()) << m.GetStatus().Message();
  auto r = m.Value()->Run();
  ASSERT_TRUE(r.IsOk()) << r.GetStatus().Message();
  EXPECT_EQ(r.Value(), 0);
  EXPECT_EQ(tx_out, "K!");

  uint64_t flag_val = 0ULL;
  ASSERT_TRUE(m.Value()->Bus().ReadPhys(kFlagAddr, 8U, flag_val));
  EXPECT_EQ(flag_val, 4ULL);
  EXPECT_GT(m.Value()->Stats().vm_exits, 0ULL);
  EXPECT_GE(m.Value()->Stats().mmio_exits, 2ULL);
  EXPECT_GE(m.Value()->Stats().hypercall_exits, 1ULL);
}

}  // namespace
