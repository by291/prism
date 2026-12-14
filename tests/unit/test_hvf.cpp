// =============================================================================
// tests/unit/test_hvf.cpp — Apple Silicon `Hypervisor.framework` Backend Tests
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
constexpr uint64_t kTestMsiBase = 0x0802'0000ULL;
constexpr uint64_t kTestGicrBase = 0x0C00'0000ULL;
constexpr uint64_t kTestGicrSize = 0x0200'0000ULL;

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

constexpr uint32_t Smc(uint16_t imm16 = 0U) {
  return 0xD400'0003U | (static_cast<uint32_t>(imm16) << 5);
}

constexpr uint32_t Nop() {
  return 0xD503'201FU;
}

constexpr uint32_t Wfi() {
  return 0xD503'207FU;
}

constexpr uint32_t Eret() {
  return 0xD69F'03E0U;
}

constexpr uint32_t MsrDaifClr(uint8_t imm4) {
  return 0xD503'40FFU | (static_cast<uint32_t>(imm4 & 0xFU) << 8);
}

// `MSR <sysreg>, Xt` where `sysreg` is encoded as `(op0<<14)|(op1<<11)|(crn<<7)|(crm<<3)|op2`.
constexpr uint32_t MsrSys(uint16_t sysreg, uint8_t rt) {
  const uint32_t op0 = (sysreg >> 14) & 0x3U;
  const uint32_t op1 = (sysreg >> 11) & 0x7U;
  const uint32_t crn = (sysreg >> 7) & 0xFU;
  const uint32_t crm = (sysreg >> 3) & 0xFU;
  const uint32_t op2 = sysreg & 0x7U;
  return 0xD510'0000U | ((op0 & 1U) << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) |
         rt;
}

// `MRS Xt, <sysreg>`
constexpr uint32_t MrsSys(uint8_t rt, uint16_t sysreg) {
  return MsrSys(sysreg, rt) | (1U << 21);
}

constexpr uint16_t EncodeSysReg(uint8_t op0, uint8_t op1, uint8_t crn, uint8_t crm, uint8_t op2) {
  return static_cast<uint16_t>((op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2);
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

constexpr uint32_t LdrsbX(uint8_t rt, uint8_t rn, uint16_t imm_bytes = 0U) {
  return 0x3980'0000U | (static_cast<uint32_t>(imm_bytes & 0xFFFU) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt;
}

void WriteCode(AddressSpace& bus, uint64_t ipa, const std::vector<uint32_t>& insns) {
  uint8_t* ptr = bus.DramHostPtr(ipa, insns.size() * sizeof(uint32_t));
  ASSERT_NE(ptr, nullptr);
  std::memcpy(ptr, insns.data(), insns.size() * sizeof(uint32_t));
}

bool RequireHvfOrSkip() {
  const HypervisorCapabilities caps = QueryHostHypervisorCapabilities();
  if (!caps.available || caps.backend != HypervisorBackendKind::HVF) {
    return false;
  }
  return true;
}

TEST(HvfTest, CapabilitiesProbe) {
  if (!RequireHvfOrSkip()) {
    GTEST_SKIP() << "Apple Silicon HVF unavailable on this host";
  }

  const HypervisorCapabilities caps = QueryHostHypervisorCapabilities();
  EXPECT_EQ(caps.backend, HypervisorBackendKind::HVF);
  EXPECT_TRUE(caps.available);
  EXPECT_GE(caps.max_vcpus, 8U);
  EXPECT_GE(caps.max_ipa_bits, 36U);
  EXPECT_EQ(caps.host_page_size, 16384U);
  EXPECT_GT(caps.hw_breakpoints, 0U);
  EXPECT_GT(caps.hw_watchpoints, 0U);
}

TEST(HvfTest, SingleVmGuardAndResetLifecycle) {
  if (!RequireHvfOrSkip()) {
    GTEST_SKIP() << "Apple Silicon HVF unavailable on this host";
  }

  AddressSpace bus(kTestDramBase, kTestDramSize);
  WriteCode(bus, kTestDramBase, {MovzX(0, 0x1234), Hvc(0)});

  auto vm_res = CreateHostHypervisorVm(HypervisorVmConfig{
      .arch = GuestArch::AARCH64,
      .num_cpus = 1U,
      .ipa_bits = 40U,
      .enable_in_kernel_gic = true,
  });
  ASSERT_TRUE(vm_res.IsOk()) << vm_res.GetStatus().Message();
  std::unique_ptr<HypervisorVm> vm = std::move(vm_res).Value();

  EXPECT_TRUE(vm->Capabilities().in_kernel_gic.supported);

  // A second concurrent VM in the same process must fail deterministically.
  auto dup_res = CreateHostHypervisorVm(HypervisorVmConfig{.arch = GuestArch::AARCH64});
  EXPECT_FALSE(dup_res.IsOk());

  ASSERT_TRUE(vm->CreateIrqChip(HypervisorIrqChipConfig{
                                    .gicd_base = kTestGicdBase,
                                    .gicr_base = kTestGicrBase,
                                    .gicr_size = kTestGicrSize,
                                    .msi_base = kTestMsiBase,
                                    .msi_spi_base = 128U,
                                    .msi_spi_count = 128U,
                                })
                  .IsOk());
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, true, true)
                  .IsOk());

  // First boot pass.
  {
    auto vcpu_res = vm->CreateVcpu(0U);
    ASSERT_TRUE(vcpu_res.IsOk()) << vcpu_res.GetStatus().Message();
    auto vcpu = std::move(vcpu_res).Value();
    ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());

    auto exit_res = vcpu->Run();
    ASSERT_TRUE(exit_res.IsOk()) << exit_res.GetStatus().Message();
    EXPECT_EQ(exit_res.Value().reason, VmExitReason::HYPERCALL);

    uint64_t x0 = 0ULL;
    ASSERT_TRUE(vcpu->GetGpr(0U, x0).IsOk());
    EXPECT_EQ(x0, 0x1234ULL);
  }

  // Warm-reboot VM reset (all vCPUs destroyed) must preserve mappings & GIC cleanly.
  ASSERT_TRUE(vm->ResetVm().IsOk());

  WriteCode(bus, kTestDramBase, {MovzX(0, 0x5678), Hvc(0)});
  {
    auto vcpu_res = vm->CreateVcpu(0U);
    ASSERT_TRUE(vcpu_res.IsOk()) << vcpu_res.GetStatus().Message();
    auto vcpu = std::move(vcpu_res).Value();
    ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());

    auto exit_res = vcpu->Run();
    ASSERT_TRUE(exit_res.IsOk()) << exit_res.GetStatus().Message();
    EXPECT_EQ(exit_res.Value().reason, VmExitReason::HYPERCALL);

    uint64_t x0 = 0ULL;
    ASSERT_TRUE(vcpu->GetGpr(0U, x0).IsOk());
    EXPECT_EQ(x0, 0x5678ULL);
  }
}

TEST(HvfTest, MmioDecodingAndHypercallPcSemantics) {
  if (!RequireHvfOrSkip()) {
    GTEST_SKIP() << "Apple Silicon HVF unavailable on this host";
  }

  AddressSpace bus(kTestDramBase, kTestDramSize);
  // Program:
  //   0x00: movz x1, #0x0900, lsl #16   ; kTestMmioBase
  //   0x04: movz x2, #0x00AB
  //   0x08: strb w2, [x1, #4]           ; 1-byte MMIO write
  //   0x0C: ldrsb x3, [x1, #8]          ; 1-byte sign-extending MMIO read into 64-bit x3
  //   0x10: str xzr, [x1, #16]          ; 8-byte MMIO write from XZR (SRT = 31)
  //   0x14: hvc #0x123                  ; HW advances PC to 0x18
  //   0x18: smc #0x456                  ; HW leaves PC at 0x18 (VMM advances to 0x1C)
  //   0x1C: movz x4, #0x7777
  //   0x20: hvc #0x777
  WriteCode(bus, kTestDramBase,
            {
                MovzX(1, 0x0900, 1),
                MovzX(2, 0x00AB, 0),
                StrB(2, 1, 4),
                LdrsbX(3, 1, 8),
                StrX(31, 1, 16),
                Hvc(0x123),
                Smc(0x456),
                MovzX(4, 0x7777, 0),
                Hvc(0x777),
            });

  auto vm_res = CreateHostHypervisorVm(HypervisorVmConfig{.arch = GuestArch::AARCH64});
  ASSERT_TRUE(vm_res.IsOk()) << vm_res.GetStatus().Message();
  auto vm = std::move(vm_res).Value();
  ASSERT_TRUE(vm->CreateIrqChip(HypervisorIrqChipConfig{
                                    .gicd_base = kTestGicdBase,
                                    .gicr_base = kTestGicrBase,
                                    .gicr_size = kTestGicrSize,
                                    .msi_base = kTestMsiBase,
                                    .msi_spi_base = 128U,
                                    .msi_spi_count = 128U,
                                })
                  .IsOk());
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, true, true)
                  .IsOk());

  auto vcpu = vm->CreateVcpu(0U).Value();
  ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());

  // 1. 1-byte MMIO write (`strb w2, [x1, #4]`).
  auto e1 = vcpu->Run().Value();
  EXPECT_EQ(e1.reason, VmExitReason::MMIO);
  EXPECT_TRUE(e1.mmio_isv);
  EXPECT_TRUE(e1.mmio_is_write);
  EXPECT_EQ(e1.mmio_size, 1U);
  EXPECT_EQ(e1.mmio_reg, 2U);
  EXPECT_EQ(e1.physical_address, kTestMmioBase + 4ULL);
  uint64_t val = 0ULL;
  ASSERT_TRUE(vcpu->GetGpr(2U, val).IsOk());
  EXPECT_EQ(val & 0xFFULL, 0xABULL);
  ASSERT_TRUE(vcpu->AdvancePc(4ULL).IsOk());

  // 2. 1-byte sign-extending MMIO read (`ldrsb x3, [x1, #8]`).
  auto e2 = vcpu->Run().Value();
  EXPECT_EQ(e2.reason, VmExitReason::MMIO);
  EXPECT_TRUE(e2.mmio_isv);
  EXPECT_FALSE(e2.mmio_is_write);
  EXPECT_TRUE(e2.mmio_sign_extend);
  EXPECT_TRUE(e2.mmio_sf);
  EXPECT_EQ(e2.mmio_size, 1U);
  EXPECT_EQ(e2.mmio_reg, 3U);
  EXPECT_EQ(e2.physical_address, kTestMmioBase + 8ULL);
  ASSERT_TRUE(vcpu->SetGpr(3U, static_cast<uint64_t>(static_cast<int64_t>(int8_t{-5}))).IsOk());
  ASSERT_TRUE(vcpu->AdvancePc(4ULL).IsOk());

  // 3. 8-byte MMIO write from XZR (`str xzr, [x1, #16]`).
  auto e3 = vcpu->Run().Value();
  EXPECT_EQ(e3.reason, VmExitReason::MMIO);
  EXPECT_TRUE(e3.mmio_isv);
  EXPECT_TRUE(e3.mmio_is_write);
  EXPECT_EQ(e3.mmio_size, 8U);
  EXPECT_EQ(e3.mmio_reg, 31U);
  EXPECT_EQ(e3.physical_address, kTestMmioBase + 16ULL);
  ASSERT_TRUE(vcpu->AdvancePc(4ULL).IsOk());

  // 4. `HVC #0x123`: hardware ALREADY advanced PC to 0x18.
  auto e4 = vcpu->Run().Value();
  EXPECT_EQ(e4.reason, VmExitReason::HYPERCALL);
  EXPECT_FALSE(e4.hypercall_is_smc);
  EXPECT_EQ(e4.hypercall_imm16, 0x123U);
  uint64_t pc = 0ULL;
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x18ULL);

  // 5. `SMC #0x456`: hardware leaves PC at 0x18; VMM must advance PC to 0x1C.
  auto e5 = vcpu->Run().Value();
  EXPECT_EQ(e5.reason, VmExitReason::HYPERCALL);
  EXPECT_TRUE(e5.hypercall_is_smc);
  EXPECT_EQ(e5.hypercall_imm16, 0x456U);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x18ULL);
  ASSERT_TRUE(vcpu->AdvancePc(4ULL).IsOk());

  // 6. Next instructions (`movz x4, #0x7777; hvc #0x777`) must execute cleanly.
  auto e6 = vcpu->Run().Value();
  EXPECT_EQ(e6.reason, VmExitReason::HYPERCALL);
  EXPECT_EQ(e6.hypercall_imm16, 0x777U);
  uint64_t x4 = 0ULL;
  ASSERT_TRUE(vcpu->GetGpr(4U, x4).IsOk());
  EXPECT_EQ(x4, 0x7777ULL);
}

TEST(HvfTest, InKernelGicSpiAndGicv2mMsiDelivery) {
  if (!RequireHvfOrSkip()) {
    GTEST_SKIP() << "Apple Silicon HVF unavailable on this host";
  }

  AddressSpace bus(kTestDramBase, kTestDramSize);

  // System register encodings for GICv3 CPU interface and VBAR_EL1.
  constexpr uint16_t kVbarEl1 = EncodeSysReg(3, 0, 12, 0, 0);
  constexpr uint16_t kIccSreEl1 = EncodeSysReg(3, 0, 12, 12, 5);
  constexpr uint16_t kIccPmrEl1 = EncodeSysReg(3, 0, 4, 6, 0);
  constexpr uint16_t kIccIgrpen1El1 = EncodeSysReg(3, 0, 12, 12, 7);
  constexpr uint16_t kIccIar1El1 = EncodeSysReg(3, 0, 12, 12, 0);
  constexpr uint16_t kIccEoir1El1 = EncodeSysReg(3, 0, 12, 12, 1);

  // Place EL1 vector table at `kTestDramBase + 0x10000` (64 KiB aligned).
  // Current-EL SPx IRQ vector sits at `+0x280`:
  //   mrs x10, ICC_IAR1_EL1
  //   msr ICC_EOIR1_EL1, x10
  //   str w10, [x20], #0  (use unsigned offset: str w10, [x20]; add x20, x20, #4)
  //   add x21, x21, #1
  //   eret
  constexpr uint64_t kVbarAddr = kTestDramBase + 0x10000ULL;
  constexpr uint64_t kLogAddr = kTestDramBase + 0x20000ULL;
  WriteCode(bus, kVbarAddr + 0x280ULL,
            {
                MrsSys(10, kIccIar1El1),
                MsrSys(kIccEoir1El1, 10),
                StrW(10, 20, 0),
                AddImmX(20, 20, 4),
                AddImmX(21, 21, 1),
                Eret(),
            });

  // Main guest entry at `kTestDramBase`:
  // 1. Set VBAR_EL1 = kVbarAddr, x20 = kLogAddr, x21 = 0 (IRQ count).
  // 2. Enable GICD (ARE_NS | EnableGrp1NS = 0x12), enable SPI 33 (ISENABLER1 bit 1)
  //    and SPI 128 (ISENABLER4 bit 0), set GICD_IGROUPR1/4 = ~0 (Group 1 NS),
  //    route SPI 33 & 128 to affinity 0.
  // 3. Wake GICR0 (GICR_WAKER = 0).
  // 4. Enable ICC_SRE_EL1 = 1, ICC_PMR_EL1 = 0xFF, ICC_IGRPEN1_EL1 = 1, unmask IRQ.
  // 5. Signal host ready via `hvc #1`, sleep in `wfi` twice to collect 2 IRQs,
  //    then exit via `hvc #2`.
  WriteCode(bus, kTestDramBase,
            {
                // VBAR_EL1 = 0x40010000
                MovzX(0, 0x4001, 1),
                MsrSys(kVbarEl1, 0),
                // x20 = 0x40020000 (log buffer), x21 = 0
                MovzX(20, 0x4002, 1),
                MovzX(21, 0, 0),

                // x1 = GICD (0x08000000)
                MovzX(1, 0x0800, 1),
                MovzX(2, 0x0012, 0),  // ARE_NS | EnableGrp1NS
                StrW(2, 1, 0x0000),   // GICD_CTLR

                // GICD_IGROUPR1 (+0x84) & GICD_IGROUPR4 (+0x90) = 0xFFFF'FFFF
                MovzX(2, 0xFFFF, 0),
                MovkX(2, 0xFFFF, 1),
                StrW(2, 1, 0x0084),
                StrW(2, 1, 0x0090),

                // Enable SPI 33 (ISENABLER1 +0x104 bit 1) & SPI 128 (ISENABLER4 +0x110 bit 0)
                MovzX(2, 0x0002, 0),
                StrW(2, 1, 0x0104),
                MovzX(2, 0x0001, 0),
                StrW(2, 1, 0x0110),

                // Wake GICR0 (`0x0C000000 + 0x14` = GICR_WAKER)
                MovzX(1, 0x0C00, 1),
                MovzX(2, 0, 0),
                StrW(2, 1, 0x0014),

                // Enable CPU interface (`ICC_SRE_EL1`, `ICC_PMR_EL1`, `ICC_IGRPEN1_EL1`)
                MovzX(2, 1, 0),
                MsrSys(kIccSreEl1, 2),
                MovzX(2, 0xFF, 0),
                MsrSys(kIccPmrEl1, 2),
                MovzX(2, 1, 0),
                MsrSys(kIccIgrpen1El1, 2),

                // Unmask IRQ (`DAIFClr #2`)
                MsrDaifClr(2),

                // Notify host that GIC is armed, then wait for 2 interrupts (SPI 33 + MSI 128).
                Hvc(1),
                Wfi(),
                Hvc(2),
                Wfi(),
                Hvc(3),
            });

  auto vm = CreateHostHypervisorVm(HypervisorVmConfig{.arch = GuestArch::AARCH64}).Value();
  ASSERT_TRUE(vm->CreateIrqChip(HypervisorIrqChipConfig{
                                    .gicd_base = kTestGicdBase,
                                    .gicr_base = kTestGicrBase,
                                    .gicr_size = kTestGicrSize,
                                    .msi_base = kTestMsiBase,
                                    .msi_spi_base = 128U,
                                    .msi_spi_count = 128U,
                                })
                  .IsOk());
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, true, true)
                  .IsOk());

  auto vcpu = vm->CreateVcpu(0U).Value();
  ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());

  // Run until guest signals `hvc #1` (GIC configured & IRQs unmasked).
  auto e1 = vcpu->Run().Value();
  ASSERT_EQ(e1.reason, VmExitReason::HYPERCALL);
  ASSERT_EQ(e1.hypercall_imm16, 1U);

  // Inject SPI 33 asynchronously while guest sleeps in in-kernel `WFI`.
  std::thread spi_sender([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(vm->SetSpi(33U, true).IsOk());
  });
  auto e2 = vcpu->Run().Value();
  spi_sender.join();
  ASSERT_TRUE(vm->SetSpi(33U, false).IsOk());
  ASSERT_EQ(e2.reason, VmExitReason::HYPERCALL);
  ASSERT_EQ(e2.hypercall_imm16, 2U);

  // Inject GICv2m MSI 128 asynchronously while guest sleeps in second `WFI`.
  std::thread msi_sender([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(vm->SendMsi(kTestMsiBase + 0x40ULL, 128U).IsOk());
  });
  auto e3 = vcpu->Run().Value();
  msi_sender.join();
  ASSERT_EQ(e3.reason, VmExitReason::HYPERCALL);
  ASSERT_EQ(e3.hypercall_imm16, 3U);

  // Verify the guest IRQ handler logged exact INTIDs 33 and 128!
  uint64_t irq_count = 0ULL;
  ASSERT_TRUE(vcpu->GetGpr(21U, irq_count).IsOk());
  EXPECT_EQ(irq_count, 2ULL);

  uint64_t first_intid = 0ULL;
  uint64_t second_intid = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kLogAddr, 4U, first_intid));
  ASSERT_TRUE(bus.ReadPhys(kLogAddr + 4ULL, 4U, second_intid));
  EXPECT_EQ(first_intid, 33ULL);
  EXPECT_EQ(second_intid, 128ULL);
}

TEST(HvfTest, HardwareDebugBreakpointWatchpointAndSingleStep) {
  if (!RequireHvfOrSkip()) {
    GTEST_SKIP() << "Apple Silicon HVF unavailable on this host";
  }

  AddressSpace bus(kTestDramBase, kTestDramSize);
  constexpr uint64_t kDataAddr = kTestDramBase + 0x10000ULL;
  constexpr uint16_t kMdscrEl1 = EncodeSysReg(2, 0, 0, 2, 2);

  // Program:
  //   0x00: movz x0, #0x4001, lsl #16   ; kDataAddr
  //   0x04: movz x1, #0x0055
  //   0x08: strb w1, [x0, #3]           ; watched 1-byte store at kDataAddr + 3
  //   0x0C: msr MDSCR_EL1, xzr          ; trapped when trap_debug_reg_accesses == true
  //   0x10: nop                         ; HW breakpoint target
  //   0x14: add x1, x1, #1              ; single-step target
  //   0x18: hvc #0
  WriteCode(bus, kTestDramBase,
            {
                MovzX(0, 0x4001, 1),
                MovzX(1, 0x0055, 0),
                StrB(1, 0, 3),
                MsrSys(kMdscrEl1, 31),
                Nop(),
                AddImmX(1, 1, 1),
                Hvc(0),
            });

  auto vm = CreateHostHypervisorVm(HypervisorVmConfig{.arch = GuestArch::AARCH64}).Value();
  ASSERT_TRUE(vm->CreateIrqChip(HypervisorIrqChipConfig{
                                    .gicd_base = kTestGicdBase,
                                    .gicr_base = kTestGicrBase,
                                    .gicr_size = kTestGicrSize,
                                    .msi_base = kTestMsiBase,
                                    .msi_spi_base = 128U,
                                    .msi_spi_count = 128U,
                                })
                  .IsOk());
  ASSERT_TRUE(vm->MapMemory(bus.DramHostPtr(kTestDramBase, kTestDramSize), kTestDramBase,
                            kTestDramSize, true, true)
                  .IsOk());

  auto vcpu = vm->CreateVcpu(0U).Value();
  ASSERT_TRUE(vcpu->ResetToBoot(kTestDramBase, 0ULL).IsOk());

  // 1. Arm watchpoint at `kDataAddr + 3` (1B write) + breakpoint at `+0x10` + debug-reg trap.
  A64DebugConfig dbg{};
  dbg.trap_debug_exceptions = true;
  dbg.trap_debug_reg_accesses = true;
  dbg.breakpoints.push_back(A64HwBreakpoint{.addr = kTestDramBase + 0x10ULL, .enabled = true});
  dbg.watchpoints.push_back(A64HwWatchpoint{
      .addr = kDataAddr + 3ULL,
      .size = 1U,
      .read = false,
      .write = true,
      .enabled = true,
  });
  ASSERT_TRUE(vcpu->ConfigureDebug(dbg).IsOk());

  // Expect hardware watchpoint exit on `strb w1, [x0, #3]` at PC `+0x08`.
  auto e_wp = vcpu->Run().Value();
  EXPECT_EQ(e_wp.reason, VmExitReason::DEBUG_WATCHPOINT);
  EXPECT_TRUE(e_wp.watchpoint_is_write);
  EXPECT_EQ(e_wp.virtual_address, kDataAddr + 3ULL);
  uint64_t pc = 0ULL;
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x08ULL);

  // 2. Step over the watched store with watchpoints temporarily disabled.
  A64DebugConfig step_over_wp = dbg;
  step_over_wp.watchpoints.clear();
  step_over_wp.single_step = true;
  ASSERT_TRUE(vcpu->ConfigureDebug(step_over_wp).IsOk());
  auto e_step1 = vcpu->Run().Value();
  EXPECT_EQ(e_step1.reason, VmExitReason::DEBUG_STEP);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x0CULL);

  // 3. Re-arm breakpoint (without single-step) and verify guest `msr MDSCR_EL1` traps as SYSREG!
  dbg.watchpoints.clear();
  ASSERT_TRUE(vcpu->ConfigureDebug(dbg).IsOk());
  auto e_mdscr = vcpu->Run().Value();
  EXPECT_EQ(e_mdscr.reason, VmExitReason::SYSREG);
  EXPECT_FALSE(e_mdscr.sysreg_is_read);
  EXPECT_EQ(e_mdscr.sysreg_op0, 2U);
  EXPECT_EQ(e_mdscr.sysreg_crn, 0U);
  EXPECT_EQ(e_mdscr.sysreg_crm, 2U);
  EXPECT_EQ(e_mdscr.sysreg_op2, 2U);
  ASSERT_TRUE(vcpu->AdvancePc(4ULL).IsOk());

  // 4. Expect hardware breakpoint hit at `+0x10` (proving guest `msr MDSCR_EL1` didn't clear it).
  auto e_bp = vcpu->Run().Value();
  EXPECT_EQ(e_bp.reason, VmExitReason::DEBUG_BREAKPOINT);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x10ULL);

  // 5. Single-step past `+0x10` (`nop`) and `+0x14` (`add x1, x1, #1`) with BPs disabled.
  A64DebugConfig step_cfg{};
  step_cfg.trap_debug_exceptions = true;
  step_cfg.trap_debug_reg_accesses = true;
  step_cfg.single_step = true;
  ASSERT_TRUE(vcpu->ConfigureDebug(step_cfg).IsOk());

  auto e_s2 = vcpu->Run().Value();
  EXPECT_EQ(e_s2.reason, VmExitReason::DEBUG_STEP);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x14ULL);

  ASSERT_TRUE(vcpu->ConfigureDebug(step_cfg).IsOk());
  auto e_s3 = vcpu->Run().Value();
  EXPECT_EQ(e_s3.reason, VmExitReason::DEBUG_STEP);
  ASSERT_TRUE(vcpu->GetPc(pc).IsOk());
  EXPECT_EQ(pc, kTestDramBase + 0x18ULL);

  uint64_t x1 = 0ULL;
  ASSERT_TRUE(vcpu->GetGpr(1U, x1).IsOk());
  EXPECT_EQ(x1, 0x56ULL);
}

}  // namespace
}  // namespace prism
