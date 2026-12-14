// =============================================================================
// tests/unit/test_kvm.cpp — Linux ARM64 `/dev/kvm` Backend Unit Tests
// =============================================================================
//
// Exercises `QueryHostHypervisorCapabilities(HypervisorBackendKind::KVM)`,
// `KvmVm`, in-kernel `VGIC_V3 + VGIC_ITS`, `KvmVcpu`, `KVM_EXIT_MMIO` +
// `FlushPendingMmio()`, `KVM_EXIT_SYSTEM_EVENT`, async `SIGUSR1` kicks, and
// `KVM_SET_GUEST_DEBUG` hardware breakpoints/watchpoints/single-step.
// Gracefully skips on non-Linux hosts or environments without `/dev/kvm`.
// =============================================================================

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "core/mmu/address_space.hpp"
#include "host/virt/hypervisor.hpp"

namespace prism {
namespace {

constexpr uint64_t kTestDramBase = 0x4000'0000ULL;
constexpr size_t kTestDramSize = 2ULL * 1024ULL * 1024ULL;  // 2 MiB (16 KiB aligned)
constexpr uint64_t kTestMmioBase = 0x0900'0000ULL;
constexpr uint64_t kTestGicdBase = 0x0800'0000ULL;
constexpr uint64_t kTestGitsBase = 0x0808'0000ULL;
constexpr uint64_t kTestGicrBase = 0x080A'0000ULL;
constexpr uint64_t kTestGicrSize = 0x0002'0000ULL;  // 128 KiB for 1 vCPU
constexpr uint64_t kTestGitsTranslater = kTestGitsBase + 0x1'0040ULL;

// Minimal AArch64 instruction encoders for self-contained guest test snippets.
constexpr uint32_t MovzX(uint8_t rd, uint16_t imm16, uint8_t shift16 = 0U) {
  return 0xD280'0000U | (static_cast<uint32_t>(shift16) << 21) |
         (static_cast<uint32_t>(imm16) << 5) | rd;
}

constexpr uint32_t MovkX(uint8_t rd, uint16_t imm16, uint8_t shift16) {
  return 0xF280'0000U | (static_cast<uint32_t>(shift16) << 21) |
         (static_cast<uint32_t>(imm16) << 5) | rd;
}

constexpr uint32_t AddImmX(uint8_t rd, uint8_t rn, uint16_t imm12) {
  return 0x9100'0000U | (static_cast<uint32_t>(imm12 & 0xFFFU) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rd;
}

constexpr uint32_t Hvc(uint16_t imm16 = 0U) {
  return 0xD400'0002U | (static_cast<uint32_t>(imm16) << 5);
}

constexpr uint32_t Nop() {
  return 0xD503'201FU;
}

constexpr uint32_t Wfi() {
  return 0xD503'207FU;
}

constexpr uint32_t StrW(uint8_t rt, uint8_t rn, uint16_t imm_bytes = 0U) {
  return 0xB900'0000U | (static_cast<uint32_t>((imm_bytes >> 2) & 0xFFFU) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt;
}

constexpr uint32_t StrX(uint8_t rt, uint8_t rn, uint16_t imm_bytes = 0U) {
  return 0xF900'0000U | (static_cast<uint32_t>((imm_bytes >> 3) & 0xFFFU) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt;
}

constexpr uint32_t StrB(uint8_t rt, uint8_t rn, uint16_t imm_bytes = 0U) {
  return 0x3900'0000U | (static_cast<uint32_t>(imm_bytes & 0xFFFU) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt;
}

constexpr uint32_t LdrW(uint8_t rt, uint8_t rn, uint16_t imm_bytes = 0U) {
  return 0xB940'0000U | (static_cast<uint32_t>((imm_bytes >> 2) & 0xFFFU) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt;
}

void WriteCode(AddressSpace& bus, uint64_t ipa, const std::vector<uint32_t>& insns) {
  uint8_t* ptr = bus.DramHostPtr(ipa, insns.size() * sizeof(uint32_t));
  ASSERT_NE(ptr, nullptr);
  std::memcpy(ptr, insns.data(), insns.size() * sizeof(uint32_t));
}

bool RequireKvmOrSkip() {
  const HypervisorCapabilities caps = QueryHostHypervisorCapabilities(HypervisorBackendKind::KVM);
  return caps.available && caps.backend == HypervisorBackendKind::KVM;
}

HypervisorIrqChipConfig MakeTestKvmIrqChipConfig(uint32_t num_cpus = 1U) {
  return HypervisorIrqChipConfig{
      .msi_kind = HypervisorMsiKind::ITS,
      .gicd_base = kTestGicdBase,
      .gicr_base = kTestGicrBase,
      .gicr_size = kTestGicrSize * static_cast<uint64_t>(num_cpus),
      .msi_base = kTestGitsBase,
      .msi_spi_base = 0U,
      .msi_spi_count = 0U,
  };
}

TEST(KvmTest, CapabilitiesProbe) {
  if (!RequireKvmOrSkip()) {
    GTEST_SKIP() << "Linux ARM64 KVM (/dev/kvm) unavailable on this host";
  }

  const HypervisorCapabilities caps = QueryHostHypervisorCapabilities(HypervisorBackendKind::KVM);
  EXPECT_EQ(caps.backend, HypervisorBackendKind::KVM);
  EXPECT_TRUE(caps.available);
  EXPECT_TRUE(caps.in_kernel_psci);
  EXPECT_TRUE(caps.in_kernel_gic.supported);
  EXPECT_EQ(caps.in_kernel_gic.msi_kind, HypervisorMsiKind::ITS);
  EXPECT_GE(caps.max_vcpus, 4U);
  EXPECT_GE(caps.max_ipa_bits, 40U);
  EXPECT_GT(caps.hw_breakpoints, 0U);
  EXPECT_GT(caps.hw_watchpoints, 0U);
}

TEST(KvmTest, VmLifecycleMemoryVgicItsAndReset) {
  if (!RequireKvmOrSkip()) {
    GTEST_SKIP() << "Linux ARM64 KVM (/dev/kvm) unavailable on this host";
  }

  auto bus_res = AddressSpace::Create(kTestDramBase, kTestDramSize);
  ASSERT_TRUE(bus_res.IsOk()) << bus_res.GetStatus().Message();
  AddressSpace& bus = bus_res.Value();

  auto vm_res = CreateHostHypervisorVm(HypervisorVmConfig{
      .backend = HypervisorBackendKind::KVM,
      .arch = GuestArch::AARCH64,
      .num_cpus = 1U,
      .ipa_bits = 40U,
      .enable_in_kernel_gic = true,
  });
  ASSERT_TRUE(vm_res.IsOk()) << vm_res.GetStatus().Message();
  std::unique_ptr<HypervisorVm> vm = std::move(vm_res).Value();

  EXPECT_EQ(vm->Backend(), HypervisorBackendKind::KVM);
  EXPECT_GE(vm->ConfiguredIpaBits(), 40U);

  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, /*writable=*/true, /*executable=*/true)
                  .IsOk());
  ASSERT_TRUE(vm->CreateIrqChip(MakeTestKvmIrqChipConfig(1U)).IsOk());

  {
    auto vcpu_res = vm->CreateVcpu(0U);
    ASSERT_TRUE(vcpu_res.IsOk()) << vcpu_res.GetStatus().Message();
    std::unique_ptr<HypervisorVcpu> vcpu = std::move(vcpu_res).Value();
    ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());
    ASSERT_TRUE(vm->FinalizeIrqChip().IsOk());

    // Verify `IsStopped()` reports `false` for CPU 0, and SPI + ITS MSI ioctls succeed.
    auto stopped = vcpu->IsStopped();
    ASSERT_TRUE(stopped.IsOk());
    EXPECT_FALSE(stopped.Value());
    EXPECT_TRUE(vm->SetSpi(33U, true).IsOk());
    EXPECT_TRUE(vm->SetSpi(33U, false).IsOk());
    EXPECT_TRUE(vm->SendMsi(kTestGitsTranslater, 0U, 0x0008U).IsOk());

    // `ResetVm()` must refuse while any vCPU is still alive.
    EXPECT_FALSE(vm->ResetVm().IsOk());
  }

  // Once all vCPUs are destroyed, `ResetVm()` recreates VM, memory, and unfinalized vGIC+ITS.
  ASSERT_TRUE(vm->ResetVm().IsOk());
  auto vcpu2_res = vm->CreateVcpu(0U);
  ASSERT_TRUE(vcpu2_res.IsOk()) << vcpu2_res.GetStatus().Message();
  ASSERT_TRUE(vcpu2_res.Value()->ResetToBoot(kTestDramBase, 0ULL).IsOk());
  ASSERT_TRUE(vm->FinalizeIrqChip().IsOk());
}

TEST(KvmTest, MmioReadWriteFlushAndSystemShutdown) {
  if (!RequireKvmOrSkip()) {
    GTEST_SKIP() << "Linux ARM64 KVM (/dev/kvm) unavailable on this host";
  }

  auto bus_res = AddressSpace::Create(kTestDramBase, kTestDramSize);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace& bus = bus_res.Value();

  // Guest program:
  //   0: movz x0, #0x0900, lsl #16   (kTestMmioBase)
  //   1: movz x1, #0x0041            ('A')
  //   2: strb w1, [x0, #0]           -> KVM_EXIT_MMIO write 1B
  //   3: ldr  w2, [x0, #4]           -> KVM_EXIT_MMIO read 4B (standard `readl`)
  //   4: movz x0, #0x0008            (PSCI_SYSTEM_OFF = 0x84000008)
  //   5: movk x0, #0x8400, lsl #16
  //   6: hvc  #0                     -> KVM_EXIT_SYSTEM_EVENT (SHUTDOWN)
  const std::vector<uint32_t> code = {
      MovzX(0U, 0x0900U, 1U), MovzX(1U, 0x0041U, 0U), StrB(1U, 0U, 0U), LdrW(2U, 0U, 4U),
      MovzX(0U, 0x0008U, 0U), MovkX(0U, 0x8400U, 1U), Hvc(0U),
  };
  WriteCode(bus, kTestDramBase, code);

  auto vm = CreateHostHypervisorVm(HypervisorVmConfig{
                                       .backend = HypervisorBackendKind::KVM,
                                       .arch = GuestArch::AARCH64,
                                       .num_cpus = 1U,
                                   })
                .Value();
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, /*writable=*/true, /*executable=*/true)
                  .IsOk());
  ASSERT_TRUE(vm->CreateIrqChip(MakeTestKvmIrqChipConfig(1U)).IsOk());

  auto vcpu = vm->CreateVcpu(0U).Value();
  ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());
  ASSERT_TRUE(vm->FinalizeIrqChip().IsOk());

  // 1. Expect 1-byte MMIO write `'A'` to `kTestMmioBase`.
  auto exit1 = vcpu->Run();
  ASSERT_TRUE(exit1.IsOk()) << exit1.GetStatus().Message();
  EXPECT_EQ(exit1.Value().reason, VmExitReason::MMIO);
  EXPECT_TRUE(exit1.Value().mmio_has_data);
  EXPECT_TRUE(exit1.Value().mmio_is_write);
  EXPECT_EQ(exit1.Value().physical_address, kTestMmioBase);
  EXPECT_EQ(exit1.Value().mmio_size, 1U);
  EXPECT_EQ(exit1.Value().mmio_write_data, 0x41ULL);

  // 2. Expect 4-byte MMIO read at `kTestMmioBase + 4`, feed `0x12345678`, and
  //    call `FlushPendingMmio()` to prove `PC += 4` and register writeback into
  //    `X2` commit immediately in-kernel without re-entering guest code.
  auto exit2 = vcpu->Run();
  ASSERT_TRUE(exit2.IsOk()) << exit2.GetStatus().Message();
  EXPECT_EQ(exit2.Value().reason, VmExitReason::MMIO);
  EXPECT_TRUE(exit2.Value().mmio_has_data);
  EXPECT_FALSE(exit2.Value().mmio_is_write);
  EXPECT_EQ(exit2.Value().physical_address, kTestMmioBase + 4ULL);
  EXPECT_EQ(exit2.Value().mmio_size, 4U);
  ASSERT_TRUE(vcpu->CompleteMmioRead(0x1234'5678ULL).IsOk());
  ASSERT_TRUE(vcpu->FlushPendingMmio().IsOk());

  uint64_t pc_after_read = 0ULL;
  uint64_t x2_after_read = 0ULL;
  ASSERT_TRUE(vcpu->GetPc(pc_after_read).IsOk());
  ASSERT_TRUE(vcpu->GetGpr(2U, x2_after_read).IsOk());
  EXPECT_EQ(pc_after_read, kTestDramBase + 16ULL);
  EXPECT_EQ(x2_after_read, 0x1234'5678ULL);

  // 3. Expect in-kernel `PSCI_SYSTEM_OFF` to exit as `SYSTEM_SHUTDOWN`.
  auto exit3 = vcpu->Run();
  ASSERT_TRUE(exit3.IsOk()) << exit3.GetStatus().Message();
  EXPECT_EQ(exit3.Value().reason, VmExitReason::SYSTEM_SHUTDOWN);
}

TEST(KvmTest, AsyncKickBreaksWfi) {
  if (!RequireKvmOrSkip()) {
    GTEST_SKIP() << "Linux ARM64 KVM (/dev/kvm) unavailable on this host";
  }

  auto bus_res = AddressSpace::Create(kTestDramBase, kTestDramSize);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace& bus = bus_res.Value();

  // Guest executes `WFI` indefinitely with interrupts masked until kicked.
  const std::vector<uint32_t> code = {
      Wfi(),
      Nop(),
  };
  WriteCode(bus, kTestDramBase, code);

  auto vm = CreateHostHypervisorVm(HypervisorVmConfig{
                                       .backend = HypervisorBackendKind::KVM,
                                       .arch = GuestArch::AARCH64,
                                       .num_cpus = 1U,
                                   })
                .Value();
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, /*writable=*/true, /*executable=*/true)
                  .IsOk());
  ASSERT_TRUE(vm->CreateIrqChip(MakeTestKvmIrqChipConfig(1U)).IsOk());

  auto vcpu = vm->CreateVcpu(0U).Value();
  ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());
  ASSERT_TRUE(vm->FinalizeIrqChip().IsOk());

  std::atomic<bool> kicked{false};
  std::thread kicker([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    kicked.store(true, std::memory_order_release);
    vm->KickVcpu(0U);
  });

  auto exit_res = vcpu->Run();
  kicker.join();

  ASSERT_TRUE(exit_res.IsOk()) << exit_res.GetStatus().Message();
  EXPECT_TRUE(kicked.load(std::memory_order_acquire));
  EXPECT_EQ(exit_res.Value().reason, VmExitReason::CANCELED);
}

TEST(KvmTest, HardwareDebugStepMmioBreakpointAndWatchpoint) {
  if (!RequireKvmOrSkip()) {
    GTEST_SKIP() << "Linux ARM64 KVM (/dev/kvm) unavailable on this host";
  }

  auto bus_res = AddressSpace::Create(kTestDramBase, kTestDramSize);
  ASSERT_TRUE(bus_res.IsOk());
  AddressSpace& bus = bus_res.Value();

  const uint64_t watch_addr = kTestDramBase + 0x1000ULL;
  // Guest program:
  //   +0x00: movz x1, #0x0900, lsl #16    (kTestMmioBase)
  //   +0x04: str  w1, [x1]                (MMIO write during single-step)
  //   +0x08: add  x0, x0, #1              (HW breakpoint target)
  //   +0x0C: movz x2, #0x1000
  //   +0x10: movk x2, #0x4000, lsl #16    (watch_addr)
  //   +0x14: str  x0, [x2]                (HW write watchpoint target)
  //   +0x18: nop
  const std::vector<uint32_t> code = {
      MovzX(1U, 0x0900U, 1U),
      StrW(1U, 1U, 0U),
      AddImmX(0U, 0U, 1U),
      MovzX(2U, 0x1000U, 0U),
      MovkX(2U, 0x4000U, 1U),
      StrX(0U, 2U, 0U),
      Nop(),
  };
  WriteCode(bus, kTestDramBase, code);

  auto vm = CreateHostHypervisorVm(HypervisorVmConfig{
                                       .backend = HypervisorBackendKind::KVM,
                                       .arch = GuestArch::AARCH64,
                                       .num_cpus = 1U,
                                   })
                .Value();
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, /*writable=*/true, /*executable=*/true)
                  .IsOk());
  ASSERT_TRUE(vm->CreateIrqChip(MakeTestKvmIrqChipConfig(1U)).IsOk());

  auto vcpu = vm->CreateVcpu(0U).Value();
  ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 10ULL).IsOk());
  ASSERT_TRUE(vm->FinalizeIrqChip().IsOk());

  // 1. Single-step `+0x00` (`movz x1, #0x0900, lsl #16`).
  A64DebugConfig step_cfg{};
  step_cfg.trap_debug_exceptions = true;
  step_cfg.single_step = true;
  ASSERT_TRUE(vcpu->ConfigureDebug(step_cfg).IsOk());

  auto step1 = vcpu->Run();
  ASSERT_TRUE(step1.IsOk()) << step1.GetStatus().Message();
  EXPECT_EQ(step1.Value().reason, VmExitReason::DEBUG_STEP);
  uint64_t pc = 0ULL;
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x04ULL);

  // 2. Single-step `+0x04` (`str w1, [x1]` MMIO write): exits with `MMIO`, and
  //    `FlushPendingMmio()` advances `PC` cleanly to `+0x08`.
  auto step2 = vcpu->Run();
  ASSERT_TRUE(step2.IsOk()) << step2.GetStatus().Message();
  EXPECT_EQ(step2.Value().reason, VmExitReason::MMIO);
  ASSERT_TRUE(vcpu->FlushPendingMmio().IsOk());
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x08ULL);

  // 3. Arm hardware breakpoint at `+0x08` and hardware write watchpoint at `watch_addr`.
  A64DebugConfig bp_wp_cfg{};
  bp_wp_cfg.trap_debug_exceptions = true;
  bp_wp_cfg.breakpoints.push_back(
      A64HwBreakpoint{.addr = kTestDramBase + 0x08ULL, .enabled = true});
  bp_wp_cfg.watchpoints.push_back(A64HwWatchpoint{
      .addr = watch_addr,
      .size = 8U,
      .read = false,
      .write = true,
      .enabled = true,
  });
  ASSERT_TRUE(vcpu->ConfigureDebug(bp_wp_cfg).IsOk());

  auto bp_exit = vcpu->Run();
  ASSERT_TRUE(bp_exit.IsOk()) << bp_exit.GetStatus().Message();
  EXPECT_EQ(bp_exit.Value().reason, VmExitReason::DEBUG_BREAKPOINT);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x08ULL);

  // 4. Clear breakpoint, keep watchpoint armed, and run into `str x0, [x2]` at `+0x14`.
  bp_wp_cfg.breakpoints.clear();
  ASSERT_TRUE(vcpu->ConfigureDebug(bp_wp_cfg).IsOk());

  auto wp_exit = vcpu->Run();
  ASSERT_TRUE(wp_exit.IsOk()) << wp_exit.GetStatus().Message();
  EXPECT_EQ(wp_exit.Value().reason, VmExitReason::DEBUG_WATCHPOINT);
  EXPECT_TRUE(wp_exit.Value().watchpoint_is_write);
  EXPECT_EQ(wp_exit.Value().virtual_address, watch_addr);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x14ULL);
}

}  // namespace
}  // namespace prism
