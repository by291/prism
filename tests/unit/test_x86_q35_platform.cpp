// =============================================================================
// tests/unit/test_x86_q35_platform.cpp — Q35 Boot Loader & Single-CPU Tests
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/arch/x86_64/x86_page_table_walker.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/misc/console_device.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/boards/x86_q35/x86_boot_loader.hpp"
#include "machine/boards/x86_q35/x86_q35_board.hpp"
#include "machine/boot/acpi_builder.hpp"
#include "machine/cpu_context.hpp"
#include "x86_q35_test_helpers.hpp"

namespace {

using namespace prism::test_x86_q35;

using prism::AddressSpace;
using prism::kAcpiRsdpV1Size;
using prism::kAcpiRsdpV2Size;
using prism::LoadX86BootImages;
using prism::WalkX86PageTable;
using prism::X86AccessType;
using prism::X86BootLoadRequest;
using prism::X86BootLoadResult;
using prism::X86CpuFeatures;
using prism::X86SysRegBank;

// =============================================================================
// X86BootLoaderTest — Linux 64-bit bzImage & Bare-Metal EM_X86_64 Boot Loader
// =============================================================================

TEST(X86BootLoaderTest, LoadsSyntheticBzImageWithInitrdCmdlineAcpiGdtAndPageTables) {
  TempDir dir("bzimage_full");
  constexpr size_t kLowRamSize = 32ULL * 1024ULL * 1024ULL;  // 32 MiB

  SyntheticBzImageOptions opt;
  opt.payload.resize(0x600U);
  for (size_t i = 0U; i < opt.payload.size(); ++i) {
    opt.payload[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
  }
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  std::vector<uint8_t> initrd(5000U);  // Deliberately non-4K-multiple size.
  for (size_t i = 0U; i < initrd.size(); ++i) {
    initrd[i] = static_cast<uint8_t>((i ^ 0xA5U) & 0xFFU);
  }
  const std::string initrd_path = dir.WriteFile("initrd.img", initrd);

  AddressSpace bus(q35_map::kLowDramBase, kLowRamSize);
  // Poison boot PTs, boot_params, kernel tail & cmdline slot so warm-reload zeroing is proven.
  std::memset(bus.DramHostPtr(q35_map::kBootPtBase, q35_map::kBootPtSize), 0xAA,
              q35_map::kBootPtSize);
  std::memset(bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U), 0xBB, 0x1000U);
  std::memset(bus.DramHostPtr(q35_map::kKernelLoadBase, 0x0040'0000U), 0xCC, 0x0040'0000U);
  std::memset(bus.DramHostPtr(q35_map::kCmdlineAddr, q35_map::kCmdlineMaxSize), 0xEE,
              q35_map::kCmdlineMaxSize);

  const std::string cmdline = "console=ttyS0 earlyprintk=serial";
  X86BootLoadRequest req{
      .kernel_path = kernel_path,
      .initrd_path = initrd_path,
      .cmdline = cmdline,
      .num_cpus = 2U,
  };

  const auto loaded = LoadX86BootImages(req, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
  const X86BootLoadResult& res = loaded.Value();

  EXPECT_TRUE(res.is_bzimage);
  EXPECT_EQ(res.kernel_load_addr, q35_map::kKernelLoadBase);
  EXPECT_EQ(res.entry_pc, q35_map::kKernelLoadBase + 0x200ULL);
  EXPECT_EQ(res.boot_params_addr, q35_map::kBootParamsAddr);
  EXPECT_EQ(res.boot_cr3, q35_map::kBootPtBase);
  EXPECT_EQ(res.boot_gdt_base, q35_map::kBootGdtAddr);
  EXPECT_EQ(res.acpi_rsdp_addr, q35_map::kAcpiBaseAddr);

  ASSERT_TRUE(res.initrd_range.has_value());
  const uint64_t expected_initrd_start = (kLowRamSize - initrd.size()) & ~0xFFFULL;
  EXPECT_EQ(res.initrd_range->first, expected_initrd_start);
  EXPECT_EQ(res.initrd_range->second, expected_initrd_start + initrd.size());

  // 1. Verify boot_params offsets, header copy, and E820 table.
  const uint8_t* bp = bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
  ASSERT_NE(bp, nullptr);
  EXPECT_EQ(bp[0x000U], 0U);
  EXPECT_EQ(bp[0x290U], 0U);
  EXPECT_EQ(bp[0x2CFU], 0U);
  EXPECT_EQ(bp[0xFFFU], 0U);
  EXPECT_EQ(ReadLe64(bp + 0x070U), q35_map::kAcpiBaseAddr);
  EXPECT_EQ(ReadLe32(bp + 0x0C0U), 0U);  // ext_ramdisk_image
  EXPECT_EQ(ReadLe32(bp + 0x0C4U), 0U);  // ext_ramdisk_size
  EXPECT_EQ(ReadLe32(bp + 0x0C8U), 0U);  // ext_cmd_line_ptr
  EXPECT_EQ(bp[0x1E8U], 5U);             // e820_entries
  EXPECT_EQ(ReadLe16(bp + 0x206U), opt.version);
  EXPECT_EQ(bp[0x210U], 0xFFU);          // type_of_loader
  EXPECT_EQ(bp[0x211U], 0x41U);          // LOADED_HIGH | KEEP_SEGMENTS
  EXPECT_EQ(ReadLe32(bp + 0x218U), expected_initrd_start);
  EXPECT_EQ(ReadLe32(bp + 0x21CU), initrd.size());
  EXPECT_EQ(ReadLe32(bp + 0x228U), q35_map::kCmdlineAddr);
  EXPECT_EQ(ReadLe64(bp + 0x258U), opt.pref_address);
  EXPECT_EQ(ReadLe32(bp + 0x260U), opt.init_size);

  const E820EntryView e0 = ReadE820Entry(bp, 0U);
  const E820EntryView e1 = ReadE820Entry(bp, 1U);
  const E820EntryView e2 = ReadE820Entry(bp, 2U);
  const E820EntryView e3 = ReadE820Entry(bp, 3U);
  const E820EntryView e4 = ReadE820Entry(bp, 4U);
  EXPECT_EQ(e0.addr, 0x0000'0000ULL);
  EXPECT_EQ(e0.size, 0x0009'FC00ULL);
  EXPECT_EQ(e0.type, 1U);
  EXPECT_EQ(e1.addr, 0x0009'FC00ULL);
  EXPECT_EQ(e1.size, 0x0000'0400ULL);
  EXPECT_EQ(e1.type, 2U);
  EXPECT_EQ(e2.addr, 0x000A'0000ULL);
  EXPECT_EQ(e2.size, 0x0004'0000ULL);
  EXPECT_EQ(e2.type, 2U);
  EXPECT_EQ(e3.addr, q35_map::kAcpiBaseAddr);
  EXPECT_EQ(e3.size, q35_map::kAcpiSize);
  EXPECT_EQ(e3.type, 3U);
  EXPECT_EQ(e4.addr, 0x0010'0000ULL);
  EXPECT_EQ(e4.size, kLowRamSize - 0x0010'0000ULL);
  EXPECT_EQ(e4.type, 1U);

  // 2. Verify payload bytes, zero-filled init_size tail, initrd, and cmdline.
  const uint8_t* kptr = bus.DramHostPtr(q35_map::kKernelLoadBase, opt.init_size);
  ASSERT_NE(kptr, nullptr);
  EXPECT_EQ(std::memcmp(kptr, opt.payload.data(), opt.payload.size()), 0);
  EXPECT_EQ(kptr[opt.payload.size()], 0U);
  EXPECT_EQ(kptr[opt.init_size - 1U], 0U);

  const uint8_t* rptr = bus.DramHostPtr(expected_initrd_start, initrd.size());
  ASSERT_NE(rptr, nullptr);
  EXPECT_EQ(std::memcmp(rptr, initrd.data(), initrd.size()), 0);

  const uint8_t* cptr = bus.DramHostPtr(q35_map::kCmdlineAddr, q35_map::kCmdlineMaxSize);
  ASSERT_NE(cptr, nullptr);
  EXPECT_EQ(ReadAscii(cptr, cmdline.size()), cmdline);
  EXPECT_EQ(cptr[cmdline.size()], 0U);
  EXPECT_EQ(cptr[q35_map::kCmdlineMaxSize - 1U], 0U);

  // 3. Verify ACPI RSDP v2 signature and checksums at `acpi_rsdp_addr`.
  const uint8_t* rsdp = bus.DramHostPtr(res.acpi_rsdp_addr, kAcpiRsdpV2Size);
  ASSERT_NE(rsdp, nullptr);
  EXPECT_EQ(ReadAscii(rsdp, 8U), "RSD PTR ");
  EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp, kAcpiRsdpV1Size)), 0U);
  EXPECT_EQ(SumMod256(std::span<const uint8_t>(rsdp, kAcpiRsdpV2Size)), 0U);

  // 4. Verify 4-entry 64-bit boot GDT descriptors (`0x00`, `0x08`, `0x10`, `0x18`).
  const uint8_t* gdt = bus.DramHostPtr(q35_map::kBootGdtAddr, 32U);
  ASSERT_NE(gdt, nullptr);
  EXPECT_EQ(ReadLe64(gdt + 0x00U), 0x0000'0000'0000'0000ULL);
  EXPECT_EQ(ReadLe64(gdt + 0x08U), 0x0000'0000'0000'0000ULL);
  EXPECT_EQ(ReadLe64(gdt + 0x10U), 0x00AF'9A00'0000'FFFFULL);
  EXPECT_EQ(ReadLe64(gdt + 0x18U), 0x00CF'9200'0000'FFFFULL);

  // 5. Walk 4-level identity page tables via `WalkX86PageTable`.
  X86SysRegBank sysregs(0U, X86CpuFeatures::X86_64V2(), 2U);
  prism::CpuState cpu{};
  sysregs.ResetToLongMode(cpu, res.entry_pc, res.boot_cr3, res.boot_gdt_base);

  for (uint64_t va : {0x0001'0000ULL, 0x0100'0000ULL, 0xFEE0'0000ULL, 0xFFFF'F000ULL}) {
    const auto walk =
        WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, va, X86AccessType::READ, false);
    EXPECT_TRUE(walk.ok) << "va=0x" << std::hex << va;
    EXPECT_EQ(walk.paddr, va);
    EXPECT_EQ(walk.page_shift, 21U);
    EXPECT_TRUE(walk.writable);
    EXPECT_TRUE(walk.executable);
  }
  const auto unmapped_high = WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags,
                                              0x1'0000'0000ULL, X86AccessType::READ, false);
  EXPECT_FALSE(unmapped_high.ok);
  EXPECT_EQ(unmapped_high.pf_error_code, 0U);
}

TEST(X86BootLoaderTest, SplitHighDramPopulatesE820AndOneGiBPdptLeaves) {
  TempDir dir("bzimage_split_ram");
  SyntheticBzImageOptions opt;
  opt.payload.assign(0x300U, 0x90U);
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  constexpr size_t kLowRamSize = 32ULL * 1024ULL * 1024ULL;
  constexpr size_t kHighSeg1Size = 16ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kHighSeg2Base = 0x1'8000'0000ULL;  // 6 GiB (leaves 5 GiB gap unmapped)
  constexpr size_t kHighSeg2Size = 4ULL * 1024ULL * 1024ULL;

  // Register secondary DRAM segments out of order to verify E820 sorting.
  AddressSpace bus(q35_map::kLowDramBase, kLowRamSize);
  ASSERT_TRUE(bus.AddDramSegment(kHighSeg2Base, kHighSeg2Size).IsOk());
  ASSERT_TRUE(bus.AddDramSegment(q35_map::kHighDramBase, kHighSeg1Size).IsOk());

  X86BootLoadRequest req{
      .kernel_path = kernel_path,
      .pcie_mmio64_base = q35_map::ComputePcieMmio64Base(kHighSeg2Base + kHighSeg2Size),
  };
  const auto loaded = LoadX86BootImages(req, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();

  const uint8_t* bp = bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
  ASSERT_NE(bp, nullptr);
  ASSERT_EQ(bp[0x1E8U], 7U);

  const E820EntryView high1 = ReadE820Entry(bp, 5U);
  EXPECT_EQ(high1.addr, q35_map::kHighDramBase);
  EXPECT_EQ(high1.size, kHighSeg1Size);
  EXPECT_EQ(high1.type, 1U);

  const E820EntryView high2 = ReadE820Entry(bp, 6U);
  EXPECT_EQ(high2.addr, kHighSeg2Base);
  EXPECT_EQ(high2.size, kHighSeg2Size);
  EXPECT_EQ(high2.type, 1U);
  EXPECT_LT(high1.addr, high2.addr);

  X86SysRegBank sysregs(0U, X86CpuFeatures::X86_64V2());
  prism::CpuState cpu{};
  sysregs.ResetToLongMode(cpu, loaded.Value().entry_pc, loaded.Value().boot_cr3,
                          loaded.Value().boot_gdt_base);

  for (uint64_t va : {0x0001'0000ULL, 0x0100'0000ULL, 0xFEE0'0000ULL}) {
    const auto walk =
        WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, va, X86AccessType::READ, false);
    EXPECT_TRUE(walk.ok);
    EXPECT_EQ(walk.paddr, va);
    EXPECT_EQ(walk.page_shift, 21U);
  }
  for (uint64_t va : {0x1'0000'0000ULL, 0x1'00FF'F000ULL, 0x1'8000'0000ULL}) {
    const auto walk =
        WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, va, X86AccessType::READ, false);
    EXPECT_TRUE(walk.ok) << "va=0x" << std::hex << va;
    EXPECT_EQ(walk.paddr, va);
    EXPECT_EQ(walk.page_shift, 30U);
    EXPECT_TRUE(walk.writable);
  }
  const auto gap = WalkX86PageTable(bus, sysregs, prism::kX86DefaultRflags, 0x1'4000'0000ULL,
                                    X86AccessType::READ, false);
  EXPECT_FALSE(gap.ok);
  EXPECT_EQ(gap.pf_error_code, 0U);
}

TEST(X86BootLoaderTest, HonorsProtocol208NonRelocatableKernelAndInitrdAddrMax) {
  TempDir dir("bzimage_208");
  SyntheticBzImageOptions opt;
  opt.setup_sects = 2U;  // Payload offset = 3 * 512 = 0x600
  opt.jump_rel = 0x4EU;  // Header ends at 0x250 (protocol 2.08)
  opt.version = 0x0208U;
  opt.xloadflags = 0U;   // Absent prior to protocol 2.12
  opt.relocatable_kernel = 0U;
  opt.pref_address = 0x0020'0000ULL;
  opt.initrd_addr_max = 0x01BF'FFFFU;
  opt.init_size = 0U;
  opt.payload.assign(0x400U, 0x5AU);

  const std::string kernel_path = dir.WriteFile("bzImage208", MakeSyntheticBzImage(opt));
  const std::string initrd_path = dir.WriteFile("initrd", std::vector<uint8_t>(0x2000U, 0x77U));

  AddressSpace bus(q35_map::kLowDramBase, 32ULL * 1024ULL * 1024ULL);
  const auto loaded = LoadX86BootImages(
      X86BootLoadRequest{.kernel_path = kernel_path, .initrd_path = initrd_path}, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
  EXPECT_EQ(loaded.Value().kernel_load_addr, q35_map::kKernelLoadBase);
  EXPECT_EQ(loaded.Value().entry_pc, q35_map::kKernelLoadBase + 0x200ULL);
  ASSERT_TRUE(loaded.Value().initrd_range.has_value());
  EXPECT_EQ(loaded.Value().initrd_range->first, 0x01BF'E000ULL);
  EXPECT_EQ(loaded.Value().initrd_range->second, 0x01C0'0000ULL);
}

TEST(X86BootLoaderTest, RejectsInvalidBzImageAndInitrdOverlap) {
  TempDir dir("bzimage_errors");
  AddressSpace bus(q35_map::kLowDramBase, 32ULL * 1024ULL * 1024ULL);

  // Empty kernel_path.
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{}, bus).IsOk());

  // Truncated bzImage.
  const std::string trunc_path = dir.WriteFile("trunc", std::vector<uint8_t>(0x200U, 0U));
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = trunc_path}, bus).IsOk());

  // Invalid boot_flag.
  {
    SyntheticBzImageOptions opt;
    opt.boot_flag = 0x1234U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("bad_flag", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Invalid "HdrS" magic.
  {
    SyntheticBzImageOptions opt;
    opt.magic = 0xDEADBEEFU;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("bad_magic", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Protocol < 2.08.
  {
    SyntheticBzImageOptions opt;
    opt.version = 0x0207U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("old_proto", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Missing LOADED_HIGH.
  {
    SyntheticBzImageOptions opt;
    opt.loadflags = 0U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("not_high", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Missing XLF_KERNEL_64 when protocol >= 2.12.
  {
    SyntheticBzImageOptions opt;
    opt.version = 0x020CU;
    opt.xloadflags = 0U;
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("not_64bit", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // setup_header truncated before xloadflags when protocol >= 2.12.
  {
    SyntheticBzImageOptions opt;
    opt.version = 0x020CU;
    opt.jump_rel = 0x34U;  // Ends at 0x236 (< 0x238)
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("trunc_xload", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Payload offset >= file size, and payload_size <= startup_64 offset (0x200).
  {
    SyntheticBzImageOptions opt;
    opt.setup_sects = 4U;
    opt.payload.clear();
    const std::string p = dir.WriteFile("no_payload", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }
  {
    SyntheticBzImageOptions opt;
    opt.payload.assign(0x200U, 0x90U);
    const std::string p = dir.WriteFile("exact_200_payload", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }
  {
    SyntheticBzImageOptions opt;
    opt.payload.assign(0x201U, 0x90U);
    const std::string p = dir.WriteFile("min_ok_payload", MakeSyntheticBzImage(opt));
    EXPECT_TRUE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Malformed setup_header end offset < 0x235 must be rejected.
  {
    SyntheticBzImageOptions opt;
    opt.jump_rel = 0x32U;  // Ends at 0x234 (< 0x235)
    opt.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("hdr_too_short", MakeSyntheticBzImage(opt));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Valid kernel used to verify initrd/cmdline/ACPI rejection paths.
  SyntheticBzImageOptions valid;
  valid.init_size = 0x0080'0000U;  // Reserves [16 MiB, 24 MiB)
  valid.cmdline_size = 16U;
  valid.payload.assign(0x400U, 0x90U);
  const std::string valid_path = dir.WriteFile("valid", MakeSyntheticBzImage(valid));

  // Cmdline exceeding kernel cmdline_size and exceeding Q35 4 KiB slot.
  EXPECT_FALSE(
      LoadX86BootImages(
          X86BootLoadRequest{.kernel_path = valid_path, .cmdline = std::string(17U, 'a')}, bus)
          .IsOk());
  EXPECT_FALSE(
      LoadX86BootImages(X86BootLoadRequest{.kernel_path = valid_path,
                                           .cmdline = std::string(q35_map::kCmdlineMaxSize, 'a')},
                        bus)
          .IsOk());

  // Empty initrd file.
  const std::string empty_initrd = dir.WriteFile("empty_initrd", {});
  EXPECT_FALSE(LoadX86BootImages(
                   X86BootLoadRequest{.kernel_path = valid_path, .initrd_path = empty_initrd}, bus)
                   .IsOk());

  // Initrd overlapping kernel_load_addr + init_size (8 MiB + 4 KiB > 8 MiB free tail).
  const std::string big_initrd =
      dir.WriteFile("big_initrd", std::vector<uint8_t>(0x0080'1000U, 0x11U));
  EXPECT_FALSE(LoadX86BootImages(
                   X86BootLoadRequest{.kernel_path = valid_path, .initrd_path = big_initrd}, bus)
                   .IsOk());

  // Invalid ACPI configuration (num_cpus = 0).
  EXPECT_FALSE(
      LoadX86BootImages(X86BootLoadRequest{.kernel_path = valid_path, .num_cpus = 0U}, bus).IsOk());

  // Non-relocatable kernel overlapping reserved low RAM (< 1 MiB).
  {
    SyntheticBzImageOptions low_k;
    low_k.relocatable_kernel = 0U;
    low_k.pref_address = 0x000E'0000ULL;
    low_k.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("low_pref", MakeSyntheticBzImage(low_k));
    EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus).IsOk());
  }

  // Kernel exceeding low DRAM size.
  {
    SyntheticBzImageOptions huge_k;
    huge_k.init_size = 0x0200'0000U;  // 16 MiB + 32 MiB > 32 MiB
    huge_k.payload.assign(0x300U, 0U);
    const std::string p = dir.WriteFile("huge_init", MakeSyntheticBzImage(huge_k));
    const auto res = LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus);
    EXPECT_FALSE(res.IsOk());
    EXPECT_NE(res.GetStatus().Message().find("--ram-mb"), std::string::npos);
  }

  // initrd_addr_max alone triggering overlap even though low DRAM has plenty of free space.
  {
    SyntheticBzImageOptions capped_k;
    capped_k.init_size = 0x0040'0000U;        // [16 MiB, 20 MiB)
    capped_k.initrd_addr_max = 0x014F'FFFFU;  // Ceiling = 21 MiB (only 1 MiB above kernel)
    capped_k.payload.assign(0x300U, 0x90U);
    const std::string p = dir.WriteFile("capped_initrd", MakeSyntheticBzImage(capped_k));
    const std::string rd = dir.WriteFile("rd_2m", std::vector<uint8_t>(0x0020'0000U, 0x33U));
    EXPECT_FALSE(
        LoadX86BootImages(X86BootLoadRequest{.kernel_path = p, .initrd_path = rd}, bus).IsOk());
  }

  // Secondary DRAM segment below 4 GiB must be rejected.
  AddressSpace bad_split(q35_map::kLowDramBase, 2ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bad_split.AddDramSegment(0x8000'0000ULL, 1ULL * 1024ULL * 1024ULL).IsOk());
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = valid_path}, bad_split).IsOk());
}

TEST(X86BootLoaderTest, ClampsLongSetupHeaderAndHandlesRelocatableAlignment) {
  TempDir dir("bzimage_align_clamp");
  AddressSpace bus(q35_map::kLowDramBase, 64ULL * 1024ULL * 1024ULL);  // 64 MiB

  // Oversized setup_header (`0x202 + 0xFE = 0x300 > 0x290`) must clamp at 0x290 so
  // `0x290..0x2CF` remain zero and `e820_table` at `0x2D0` is never overwritten.
  {
    SyntheticBzImageOptions opt;
    opt.jump_rel = 0xFEU;                 // Ends at 0x300
    opt.pref_address = 0x0110'0000ULL;
    opt.kernel_alignment = 0x0040'0000U;  // 4 MiB power-of-two -> rounds to 0x0140'0000
    opt.relocatable_kernel = 1U;
    opt.payload.assign(0x300U, 0x90U);
    std::vector<uint8_t> img = MakeSyntheticBzImage(opt);
    for (size_t off = 0x290U; off < 0x300U; ++off) {
      img[off] = 0xEEU;
    }
    const std::string p = dir.WriteFile("long_hdr", img);
    const auto loaded = LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus);
    ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
    EXPECT_EQ(loaded.Value().kernel_load_addr, 0x0140'0000ULL);
    EXPECT_EQ(loaded.Value().entry_pc, 0x0140'0200ULL);

    const uint8_t* bp = bus.DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
    ASSERT_NE(bp, nullptr);
    for (size_t off = 0x290U; off < 0x2D0U; ++off) {
      EXPECT_EQ(bp[off], 0U) << "off=0x" << std::hex << off;
    }
    EXPECT_EQ(bp[0x1E8U], 5U);
    EXPECT_EQ(ReadE820Entry(bp, 0U).type, 1U);
    EXPECT_EQ(ReadE820Entry(bp, 4U).size, (64ULL * 1024ULL * 1024ULL) - 0x0010'0000ULL);
  }

  // Non-power-of-two `kernel_alignment` falls back to default 2 MiB alignment.
  {
    SyntheticBzImageOptions opt;
    opt.pref_address = 0x0110'0000ULL;
    opt.kernel_alignment = 0x0030'0000U;  // Not a power of two -> fallback to 2 MiB
    opt.relocatable_kernel = 1U;
    opt.payload.assign(0x300U, 0x90U);
    const std::string p = dir.WriteFile("non_pow2_align", MakeSyntheticBzImage(opt));
    const auto loaded = LoadX86BootImages(X86BootLoadRequest{.kernel_path = p}, bus);
    ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
    EXPECT_EQ(loaded.Value().kernel_load_addr, 0x0120'0000ULL);
    EXPECT_EQ(loaded.Value().entry_pc, 0x0120'0200ULL);
  }
}

TEST(X86BootLoaderTest, AutoDetectsValidX86Elf64AndRejectsWrongMachineOrInitrd) {
  TempDir dir("elf64");
  const std::vector<uint8_t> code = {0xF4U, 0x90U, 0x90U, 0x90U};  // HLT; NOP; NOP; NOP
  constexpr uint64_t kLoadAddr = 0x0020'0000ULL;
  const std::string x86_elf =
      WriteSyntheticElf64(dir, "x86.elf", ELFIO::EM_X86_64, kLoadAddr, kLoadAddr, code);
  const std::string rv_elf =
      WriteSyntheticElf64(dir, "rv.elf", ELFIO::EM_RISCV, kLoadAddr, kLoadAddr, code);
  const std::string initrd_path = dir.WriteFile("initrd", std::vector<uint8_t>(64U, 0x42U));

  AddressSpace bus(q35_map::kLowDramBase, 4ULL * 1024ULL * 1024ULL);
  const auto loaded = LoadX86BootImages(X86BootLoadRequest{.kernel_path = x86_elf}, bus);
  ASSERT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();
  EXPECT_FALSE(loaded.Value().is_bzimage);
  EXPECT_EQ(loaded.Value().entry_pc, kLoadAddr);
  EXPECT_EQ(loaded.Value().kernel_load_addr, kLoadAddr);
  EXPECT_EQ(loaded.Value().boot_params_addr, 0ULL);
  EXPECT_EQ(loaded.Value().boot_cr3, 0ULL);
  EXPECT_EQ(loaded.Value().boot_gdt_base, 0ULL);
  EXPECT_EQ(loaded.Value().acpi_rsdp_addr, 0ULL);
  EXPECT_FALSE(loaded.Value().initrd_range.has_value());

  const uint8_t* loaded_code = bus.DramHostPtr(kLoadAddr, code.size());
  ASSERT_NE(loaded_code, nullptr);
  EXPECT_EQ(std::memcmp(loaded_code, code.data(), code.size()), 0);
  // Low RAM boot_params slot must remain untouched for bare-metal ELF64.
  EXPECT_EQ(*bus.DramHostPtr(q35_map::kBootParamsAddr + 0x210U, 1U), 0U);

  // Initrd is rejected for bare-metal ELF64.
  EXPECT_FALSE(
      LoadX86BootImages(X86BootLoadRequest{.kernel_path = x86_elf, .initrd_path = initrd_path}, bus)
          .IsOk());

  // Non-EM_X86_64 ELF64 is rejected.
  EXPECT_FALSE(LoadX86BootImages(X86BootLoadRequest{.kernel_path = rv_elf}, bus).IsOk());
}

// =============================================================================
// X86Q35MachineTest — Full-Machine End-to-End Q35 Integration Tests
// =============================================================================

// Builds the synthetic 64-bit `bzImage` payload verifying ACPI, IDT/IOAPIC/COM1
// RX IRQ, CMOS RTC, `PM_TMR`, LAPIC TSC-Deadline `HLT` wake, legacy+ECAM PCI
// `00:00.0` ID match, and ACPI S5 poweroff (`OUT 0x604, 0x3400`).
std::vector<uint8_t> BuildEndToEndQ35Payload() {
  // Emit a first pass to measure exact ISR offsets relative to `startup_64`.
  auto build_pass = [](uint64_t com1_isr_addr, uint64_t timer_isr_addr, size_t& out_com1_off,
                       size_t& out_timer_off) {
    X86Asm a;
    const auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
      const int8_t rel =
          static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
      const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
    };

    a.Cli();
    a.MovRegImm64(X86Gpr::R15, kTestResultAddr);
    a.StoreMem(8U, X86Gpr::R15, 0x00, X86Gpr::RSI);

    // 1. Walk `boot_params.acpi_rsdp_addr` -> RSDP -> XSDT -> FADT/MADT/MCFG.
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSI, 0x70);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RAX, 0x00).StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RBX, X86Gpr::RAX, 24);
    a.LoadMem(4U, X86Gpr::RCX, X86Gpr::RBX, 0).StoreMem(4U, X86Gpr::R15, 0x10, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RBX, 36)
        .LoadMem(4U, X86Gpr::RCX, X86Gpr::RCX, 0)
        .StoreMem(4U, X86Gpr::R15, 0x14, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RBX, 44)
        .LoadMem(4U, X86Gpr::RCX, X86Gpr::RCX, 0)
        .StoreMem(4U, X86Gpr::R15, 0x18, X86Gpr::RCX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RBX, 52)
        .LoadMem(4U, X86Gpr::RCX, X86Gpr::RCX, 0)
        .StoreMem(4U, X86Gpr::R15, 0x1C, X86Gpr::RCX);

    // 2. Install minimal 64-bit IDT gates for COM1 (0x24) and LAPIC timer (0x40).
    EmitWriteIdtGate64(a, kTestCom1Vec, com1_isr_addr);
    EmitWriteIdtGate64(a, kTestTimerVec, timer_isr_addr);
    a.MovRegImm64(X86Gpr::RAX, kTestIdtrAddr);
    a.MovRegImm32(X86Gpr::RCX, 0x0FFFU).StoreMem(2U, X86Gpr::RAX, 0, X86Gpr::RCX);
    a.MovRegImm64(X86Gpr::RCX, kTestIdtBase).StoreMem(8U, X86Gpr::RAX, 2, X86Gpr::RCX);
    EmitLidtRax(a);

    // 3. Enable LAPIC (`SVR = 0x1FF`) and program `LVT_TIMER` (TSC-Deadline, vec 0x40).
    a.MovRegImm64(X86Gpr::R14, q35_map::kLapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::R14, 0x0F0, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, (2U << 17U) | kTestTimerVec)
        .StoreMem(4U, X86Gpr::R14, 0x320, X86Gpr::RAX);

    // 4. Route IOAPIC GSI 4 (COM1, edge-triggered, physical dest CPU 0) -> vec 0x24.
    a.MovRegImm64(X86Gpr::R13, q35_map::kIoapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x10U + q35_map::kGsiCom1 * 2U + 1U)
        .StoreMem(4U, X86Gpr::R13, 0x00, X86Gpr::RAX);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::R13, 0x10, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x10U + q35_map::kGsiCom1 * 2U)
        .StoreMem(4U, X86Gpr::R13, 0x00, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, kTestCom1Vec).StoreMem(4U, X86Gpr::R13, 0x10, X86Gpr::RAX);

    // 5. Enable COM1 RX interrupt (`IER = 1`) and emit `"Q35OK\n"` banner.
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base + 1U).MovRegImm32(X86Gpr::RAX, 0x01U).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base);
    for (char ch : std::string_view("Q35OK\n")) {
      a.MovRegImm32(X86Gpr::RAX, static_cast<uint8_t>(ch)).OutDx(1U);
    }

    // 6. Wait in `STI; HLT` until host injects a byte on COM1 and GSI 4 ISR
    // fires. Arm a generous 2 s TSC-Deadline watchdog solely so `SmpCoordinator`
    // keeps headless `--enable-stdin=false` execution live while the host thread
    // posts `PushRxByte('Z')`. Using the canonical Linux `cli; check; jnz; sti;
    // hlt` loop relies on Intel's 1-instruction `STI` interrupt shadow so the
    // COM1 IRQ can never slip between `STI` and `HLT` and stall on the watchdog.
    a.Rdtsc();
    a.ShlImm(8U, X86Gpr::RDX, 32U).Or(8U, X86Gpr::RAX, X86Gpr::RDX);
    a.AddImm(8U, X86Gpr::RAX, 2'000'000'000);  // 2 s at 1,000 MHz TSC
    a.MovRegReg(8U, X86Gpr::RDX, X86Gpr::RAX).ShrImm(8U, X86Gpr::RDX, 32U);
    a.MovRegImm32(X86Gpr::RCX, prism::kX86MsrTscDeadline).Wrmsr();

    const size_t com1_loop = a.Size();
    a.Cli();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x38);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    const size_t com1_jnz = a.Size();
    a.JccRel8(5U, 0);  // JNZ done_com1
    a.Sti();
    a.Hlt();
    a.JmpRel8(static_cast<int8_t>(static_cast<int>(com1_loop) - static_cast<int>(a.Size() + 2U)));
    const size_t com1_done = a.Size();
    patch_rel8(com1_jnz, com1_done);

    // Disarm watchdog and reset `timer_irq_count` before the dedicated timer test.
    a.Cli();
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
        .Xor(4U, X86Gpr::RDX, X86Gpr::RDX)
        .MovRegImm32(X86Gpr::RCX, prism::kX86MsrTscDeadline)
        .Wrmsr();
    a.StoreMem(8U, X86Gpr::R15, 0x48, X86Gpr::RAX);

    // 7. Read CMOS RTC RegD (0x0D) and Century (0x32).
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase).MovRegImm32(X86Gpr::RAX, 0x0DU).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase + 1U).InDx(1U);
    a.MovZx(4U, 1U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::R15, 0x28, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase).MovRegImm32(X86Gpr::RAX, 0x32U).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCmosBase + 1U).InDx(1U);
    a.MovZx(4U, 1U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::R15, 0x2C, X86Gpr::RAX);

    // 8. Sample PM_TMR (t1), arm LAPIC TSC-Deadline for +2 ms, wake via `HLT`, sample PM_TMR (t2).
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPmTmr).InDx(4U);
    a.StoreMem(4U, X86Gpr::R15, 0x30, X86Gpr::RAX);

    a.Rdtsc();
    a.ShlImm(8U, X86Gpr::RDX, 32U).Or(8U, X86Gpr::RAX, X86Gpr::RDX);
    a.AddImm(8U, X86Gpr::RAX, 2'000'000);  // 2 ms at 1,000 MHz TSC
    a.MovRegReg(8U, X86Gpr::RDX, X86Gpr::RAX).ShrImm(8U, X86Gpr::RDX, 32U);
    a.MovRegImm32(X86Gpr::RCX, prism::kX86MsrTscDeadline).Wrmsr();

    const size_t tmr_loop = a.Size();
    a.Cli();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x48);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    const size_t tmr_jnz = a.Size();
    a.JccRel8(5U, 0);
    a.Sti();
    a.Hlt();
    a.JmpRel8(static_cast<int8_t>(static_cast<int>(tmr_loop) - static_cast<int>(a.Size() + 2U)));
    const size_t tmr_done = a.Size();
    patch_rel8(tmr_jnz, tmr_done);

    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPmTmr).InDx(4U);
    a.StoreMem(4U, X86Gpr::R15, 0x34, X86Gpr::RAX);

    // 9. Probe PCI 00:00.0 Vendor/Device ID via both `0xCF8`/`0xCFC` and ECAM `0xB000'0000`.
    a.MovRegImm32(X86Gpr::RDX, q35_map::kPciIoBase)
        .MovRegImm32(X86Gpr::RAX, 0x8000'0000U)
        .OutDx(4U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kPciIoBase + 4U).InDx(4U);
    a.StoreMem(4U, X86Gpr::R15, 0x20, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, q35_map::kPcieEcamBase);
    a.LoadMem(4U, X86Gpr::RCX, X86Gpr::RAX, 0).StoreMem(4U, X86Gpr::R15, 0x24, X86Gpr::RCX);

    // 10. Mark completion and trigger ACPI S5 poweroff (`OUT 0x604, 0x3400`).
    a.MovRegImm64(X86Gpr::RAX, kTestStageDone).StoreMem(8U, X86Gpr::R15, 0x50, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
    a.Cli().Hlt().JmpRel8(-3);

    // COM1 RX IRQ handler (vector 0x24).
    out_com1_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RCX).Push(X86Gpr::RDX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, kTestResultAddr);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).InDx(1U);
    a.MovZx(8U, 1U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::RDI, 0x40, X86Gpr::RAX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0x38)
        .AddImm(8U, X86Gpr::RCX, 1)
        .StoreMem(8U, X86Gpr::RDI, 0x38, X86Gpr::RCX);
    a.MovRegImm64(X86Gpr::RCX, q35_map::kLapicBase)
        .Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(4U, X86Gpr::RCX, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RDX).Pop(X86Gpr::RCX).Pop(X86Gpr::RAX).Iretq();

    // LAPIC TSC-Deadline IRQ handler (vector 0x40).
    out_timer_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RCX);
    a.MovRegImm64(X86Gpr::RCX, kTestResultAddr);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RCX, 0x48)
        .AddImm(8U, X86Gpr::RAX, 1)
        .StoreMem(8U, X86Gpr::RCX, 0x48, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RCX, q35_map::kLapicBase)
        .Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(4U, X86Gpr::RCX, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RCX).Pop(X86Gpr::RAX).Iretq();

    return a.Bytes();
  };

  size_t com1_off = 0U;
  size_t timer_off = 0U;
  (void)build_pass(kTestStartup64Addr, kTestStartup64Addr, com1_off, timer_off);

  size_t com1_off2 = 0U;
  size_t timer_off2 = 0U;
  std::vector<uint8_t> code = build_pass(kTestStartup64Addr + com1_off,
                                         kTestStartup64Addr + timer_off, com1_off2, timer_off2);
  EXPECT_EQ(com1_off, com1_off2);
  EXPECT_EQ(timer_off, timer_off2);

  std::vector<uint8_t> payload(static_cast<size_t>(kTestPayloadStartupOff) + code.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  return payload;
}

// Builds a synthetic payload for testing `0x0CF9` reset & DRAM reload:
//   - Writes `'B'` to COM1, waits for LSR.DR and reads command byte from `0x3F8`.
//   - `'1'`: dirties `[0x30000] = 0xDEADBEEF`, emits `'R'`, writes `0x06` to `0x0CF9`.
//   - `'2'`: verifies `[0x30000] == 0` (`'C'` clean, `'F'` dirty), emits `'P'`,
//            triggers ACPI S5 poweroff (`OUT 0x604, 0x3400`).
std::vector<uint8_t> BuildRebootTestPayload() {
  X86Asm a;
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // Emit `'B'`.
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'B').OutDx(1U);

  // Poll LSR (`0x3FD`) bit 0 until RX byte arrives.
  const size_t poll_lsr = a.Size();
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base + 5U).InDx(1U);
  a.AndImm(1U, X86Gpr::RAX, 1);
  a.JccRel8(4U, 0);  // JZ poll_lsr
  patch_rel8(a.Size() - 2U, poll_lsr);

  // Read command byte from `0x3F8`.
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).InDx(1U);
  a.CmpImm(1U, X86Gpr::RAX, '1');
  const size_t jne_boot2 = a.Size();
  a.JccRel8(5U, 0);  // JNE boot2

  // Boot 1 path: dirty DRAM sentinel, emit `'R'`, trigger `0x0CF9` reset.
  a.MovRegImm64(X86Gpr::R15, kTestResultAddr);
  a.MovRegImm32(X86Gpr::RCX, 0xDEAD'BEEFU).StoreMem(4U, X86Gpr::R15, 0, X86Gpr::RCX);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'R').OutDx(1U);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kResetCtrlPort).MovRegImm32(X86Gpr::RAX, 0x06U).OutDx(1U);
  a.Cli().Hlt().JmpRel8(-3);

  // Boot 2 path: verify DRAM sentinel was cleared by warm reboot reload.
  const size_t boot2_off = a.Size();
  patch_rel8(jne_boot2, boot2_off);
  a.MovRegImm64(X86Gpr::R15, kTestResultAddr);
  a.LoadMem(4U, X86Gpr::RCX, X86Gpr::R15, 0);
  a.Test(4U, X86Gpr::RCX, X86Gpr::RCX);
  const size_t jnz_dirty = a.Size();
  a.JccRel8(5U, 0);
  a.MovRegImm32(X86Gpr::RAX, 'C');
  const size_t jmp_emit = a.Size();
  a.JmpRel8(0);
  const size_t dirty_off = a.Size();
  patch_rel8(jnz_dirty, dirty_off);
  a.MovRegImm32(X86Gpr::RAX, 'F');
  const size_t emit_off = a.Size();
  patch_rel8(jmp_emit, emit_off);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).OutDx(1U);
  a.MovRegImm32(X86Gpr::RAX, 'P').OutDx(1U);
  a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
  a.Cli().Hlt().JmpRel8(-3);

  const std::vector<uint8_t>& code = a.Bytes();
  std::vector<uint8_t> payload(static_cast<size_t>(kTestPayloadStartupOff) + code.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  return payload;
}

TEST(X86Q35MachineTest, SyntheticBzImageEndToEndIrAndJit) {
  TempDir dir("q35_e2e");
  SyntheticBzImageOptions opt;
  opt.payload = BuildEndToEndQ35Payload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    SCOPED_TRACE(::testing::Message() << "exec_mode=" << ExecModeName(mode));

    std::mutex out_mu;
    std::condition_variable out_cv;
    std::string serial_out;
    bool banner_seen = false;
    bool done = false;

    MachineConfig cfg{};
    cfg.platform.arch = prism::GuestArch::X86_64;
    cfg.platform.board_kind = prism::BoardKind::Q35;
    cfg.platform.exec_mode = mode;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 1U;
    cfg.boot.kernel_path = kernel_path;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 5'000'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) {
      std::lock_guard<std::mutex> lock(out_mu);
      serial_out.push_back(static_cast<char>(b));
      if (!banner_seen && serial_out.find("Q35OK\n") != std::string::npos) {
        banner_seen = true;
        out_cv.notify_all();
      }
    };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    // Inject one COM1 RX byte from a sibling host thread strictly outside
    // `Uart16550::mu_` to test real cross-thread GSI 4 `HLT` wakeup.
    std::thread rx_injector([&]() {
      std::unique_lock<std::mutex> lock(out_mu);
      out_cv.wait(lock, [&]() { return banner_seen || done; });
      if (!done && machine.PrimaryConsole() != nullptr) {
        lock.unlock();
        machine.PrimaryConsole()->PushRxByte('Z');
      }
    });

    const auto run_res = machine.Run();
    {
      std::lock_guard<std::mutex> lock(out_mu);
      done = true;
    }
    out_cv.notify_all();
    rx_injector.join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(serial_out, "Q35OK\n");

    const uint8_t* res = machine.Bus().DramHostPtr(kTestResultAddr, 0x60U);
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(ReadLe64(res + 0x00U), q35_map::kBootParamsAddr);
    EXPECT_EQ(ReadAscii(res + 0x08U, 8U), "RSD PTR ");
    EXPECT_EQ(ReadAscii(res + 0x10U, 4U), "XSDT");
    EXPECT_EQ(ReadAscii(res + 0x14U, 4U), "FACP");
    EXPECT_EQ(ReadAscii(res + 0x18U, 4U), "APIC");
    EXPECT_EQ(ReadAscii(res + 0x1CU, 4U), "MCFG");

    const uint32_t expected_pci_id =
        static_cast<uint32_t>(prism::PciHostBridge::kRootBridgeVendorId) |
        (static_cast<uint32_t>(prism::PciHostBridge::kRootBridgeDeviceId) << 16U);
    EXPECT_EQ(ReadLe32(res + 0x20U), expected_pci_id);
    EXPECT_EQ(ReadLe32(res + 0x24U), expected_pci_id);

    EXPECT_EQ(ReadLe32(res + 0x28U), 0x80U);                  // CMOS RegD `VRT = 1`
    EXPECT_GE(ReadLe32(res + 0x2CU), 0x20U);                  // CMOS BCD century
    EXPECT_GT(ReadLe32(res + 0x34U), ReadLe32(res + 0x30U));  // PM_TMR advanced

    EXPECT_EQ(ReadLe64(res + 0x38U), 1ULL);
    EXPECT_EQ(ReadLe64(res + 0x40U), static_cast<uint64_t>('Z'));
    EXPECT_EQ(ReadLe64(res + 0x48U), 1ULL);
    EXPECT_EQ(ReadLe64(res + 0x50U), kTestStageDone);
  }
}

TEST(X86Q35MachineTest, ResetPort0Cf9NoRebootAndWarmRebootCycle) {
  TempDir dir("q35_reset");
  SyntheticBzImageOptions opt;
  opt.payload = BuildRebootTestPayload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    for (bool no_reboot : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "exec_mode=" << ExecModeName(mode) << " no_reboot=" << no_reboot);

      std::mutex out_mu;
      std::condition_variable out_cv;
      std::string serial_out;
      int boot_count = 0;
      int injected_count = 0;
      bool done = false;

      MachineConfig cfg{};
      cfg.platform.arch = prism::GuestArch::X86_64;
      cfg.platform.board_kind = prism::BoardKind::Q35;
      cfg.platform.exec_mode = mode;
      cfg.platform.ram_mb = 32U;
      cfg.platform.num_cpus = 1U;
      cfg.platform.no_reboot = no_reboot;
      cfg.boot.kernel_path = kernel_path;
      cfg.runtime.enable_stdin = false;
      cfg.runtime.max_insns = 50'000'000ULL;
      cfg.runtime.uart_tx_callback = [&](uint8_t b) {
        std::lock_guard<std::mutex> lock(out_mu);
        serial_out.push_back(static_cast<char>(b));
        if (b == 'B') {
          ++boot_count;
          out_cv.notify_all();
        }
      };

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      Machine& machine = *machine_res.Value();

      const int target_boots = no_reboot ? 1 : 2;
      std::thread rx_injector([&]() {
        while (injected_count < target_boots) {
          std::unique_lock<std::mutex> lock(out_mu);
          out_cv.wait(lock, [&]() { return boot_count > injected_count || done; });
          if (done) {
            return;
          }
          const uint8_t cmd = (injected_count == 0) ? '1' : '2';
          ++injected_count;
          lock.unlock();
          if (machine.PrimaryConsole() != nullptr) {
            machine.PrimaryConsole()->PushRxByte(cmd);
          }
        }
      });

      const auto run_res = machine.Run();
      {
        std::lock_guard<std::mutex> lock(out_mu);
        done = true;
      }
      out_cv.notify_all();
      rx_injector.join();

      ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
      EXPECT_EQ(run_res.Value(), 0);
      EXPECT_EQ(serial_out, no_reboot ? "BR" : "BRBCP");
    }
  }
}

TEST(X86Q35MachineTest, RejectsInvalidBoardConfigAndSupportsSplitDramAboveTwoGiB) {
  // Reject invalid CPU count, zero RAM, and VirtIO-MMIO transport on Q35.
  {
    prism::PlatformBoardConfig bad{};
    bad.ram_mb = 0U;
    bad.num_cpus = 1U;
    EXPECT_FALSE(prism::X86Q35Board::Create(bad).IsOk());

    bad.ram_mb = 32U;
    bad.num_cpus = 0U;
    EXPECT_FALSE(prism::X86Q35Board::Create(bad).IsOk());

    bad.num_cpus = 1U;
    bad.virtio_transport = prism::VirtioTransportMode::MMIO;
    EXPECT_FALSE(prism::X86Q35Board::Create(bad).IsOk());

    bad.virtio_transport = prism::VirtioTransportMode::PCI;
    bad.ram_mb = 2'000'000U;  // Exceeds 40-bit (1 TiB) guest PA space with PCIe MMIO64
    const auto oob = prism::X86Q35Board::Create(bad);
    EXPECT_FALSE(oob.IsOk());
    EXPECT_EQ(oob.GetStatus().Code(), prism::ErrorCode::OUT_OF_RANGE);
  }

  // `AlignedDramBuffer` uses demand-paged `mmap` outside ASan, so a 2560 MiB
  // board uses ~0 RSS on default/TSan builds. Under ASan it eagerly `memset`s
  // the buffer, so guard the live 2.5 GiB allocation cleanly.
#if !defined(__SANITIZE_ADDRESS__)
  bool asan_enabled = false;
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
  asan_enabled = true;
#endif
#endif
  if (!asan_enabled) {
    TempDir dir("q35_split_dram");
    SyntheticBzImageOptions opt;
    opt.payload.assign(0x300U, 0x90U);
    const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

    prism::PlatformBoardConfig cfg{};
    cfg.arch = prism::GuestArch::X86_64;
    cfg.kind = prism::BoardKind::Q35;
    cfg.ram_mb = 2560U;  // 2 GiB low DRAM + 512 MiB high DRAM above 4 GiB
    cfg.num_cpus = 1U;
    cfg.kernel_path = kernel_path;

    auto board_res = prism::X86Q35Board::Create(cfg);
    ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
    const prism::X86Q35Board& board = *board_res.Value();

    ASSERT_EQ(board.Bus().DramSegmentCount(), 2U);
    EXPECT_EQ(board.Bus().DramSegmentAt(0U).base, q35_map::kLowDramBase);
    EXPECT_EQ(board.Bus().DramSegmentAt(0U).size, q35_map::kLowDramMaxSize);
    EXPECT_EQ(board.Bus().DramSegmentAt(1U).base, q35_map::kHighDramBase);
    EXPECT_EQ(board.Bus().DramSegmentAt(1U).size, 512ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(board.PcieMmio64Base(), 0x1'4000'0000ULL);
    EXPECT_TRUE(board.TimerIsWallClock());
    EXPECT_EQ(board.TimerFreqHz(), q35_map::kTscFreqHz);

    const uint8_t* bp = board.Bus().DramHostPtr(q35_map::kBootParamsAddr, 0x1000U);
    ASSERT_NE(bp, nullptr);
    ASSERT_EQ(bp[0x1E8U], 6U);
    const E820EntryView high_entry = ReadE820Entry(bp, 5U);
    EXPECT_EQ(high_entry.addr, q35_map::kHighDramBase);
    EXPECT_EQ(high_entry.size, 512ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(high_entry.type, 1U);
  }
#endif
}

TEST(X86Q35MachineTest, CliHltGatesMaskableTimersAndWakesOnLockFreeNmi) {
  prism::PlatformBoardConfig cfg{};
  cfg.arch = prism::GuestArch::X86_64;
  cfg.kind = prism::BoardKind::Q35;
  cfg.ram_mb = 4U;
  cfg.num_cpus = 1U;

  auto board_res = prism::X86Q35Board::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::X86Q35Board& board = *board_res.Value();

  prism::CpuContext ctx(0U);
  ctx.arch = board.CreateArchCpu(0U, ctx.tlb, {}, /*smp_mode=*/false);
  prism::CpuRuntimeHooks hooks{};
  hooks.bus = &board.Bus();
  ctx.arch->BindRuntimeHooks(ctx, hooks);
  ctx.ResetToBoot(prism::CpuBootParams{}, /*is_warm_reboot=*/false);

  auto* const apic_target = board.Apic().CpuApicTarget(0U);
  ASSERT_NE(apic_target, nullptr);

  // Enable LAPIC and arm a TSC-Deadline timer at tick 500.
  board.Apic().WriteLapic(0U, 0x0F0ULL, 4U, 0x1FFULL);
  board.Apic().WriteLapic(0U, 0x320ULL, 4U, (2ULL << 17U) | 0x40ULL);
  apic_target->WriteTscDeadline(500ULL);
  EXPECT_EQ(board.Apic().TimerDeadline(0U), 500ULL);

  // `STI; HLT` exposes both NMI and maskable wake bits plus the timer deadline.
  uint64_t wake_deadline = 0ULL;
  EXPECT_EQ(ctx.arch->SnapshotWfiWakeMask(wake_deadline),
            prism::kX86WfiWakeNmi | prism::kX86WfiWakeMaskable);
  EXPECT_EQ(wake_deadline, 500ULL);

  // Execute `CLI; HLT`: latched `hlt_if_enabled == false` suppresses timers and
  // maskable wakeups while preserving `kX86WfiWakeNmi`.
  prism::X86Rflags(ctx.cpu) &= ~prism::kX86RflagsIf;
  (void)prism::HelperX86Hlt(&ctx.cpu, 0x1001ULL, 0x1000ULL, 1ULL, 0ULL);
  const uint64_t cli_wake_mask = ctx.arch->SnapshotWfiWakeMask(wake_deadline);
  EXPECT_EQ(cli_wake_mask, prism::kX86WfiWakeNmi);
  EXPECT_EQ(wake_deadline, std::numeric_limits<uint64_t>::max());

  uint64_t next_deadline = 0ULL;
  EXPECT_FALSE(ctx.arch->ComputeNextTimerDeadline(1000ULL, 5ULL, true, next_deadline));
  EXPECT_EQ(next_deadline, std::numeric_limits<uint64_t>::max());

  // Assert a maskable IRQ on GSI 4: must NOT wake `CLI; HLT`.
  board.Apic().WriteIoapic(0x00ULL, 4U, 0x10U + q35_map::kGsiCom1 * 2U + 1U);
  board.Apic().WriteIoapic(0x10ULL, 4U, 0U);
  board.Apic().WriteIoapic(0x00ULL, 4U, 0x10U + q35_map::kGsiCom1 * 2U);
  board.Apic().WriteIoapic(0x10ULL, 4U, 0x24U);
  board.Apic().SetIrq(q35_map::kGsiCom1, true);
  EXPECT_TRUE(board.Apic().HasPendingWake(0U));
  EXPECT_FALSE(board.Apic().HasPendingNmiAtomic(0U));
  EXPECT_FALSE(board.HasPendingWfiIrq(0U, cli_wake_mask, UINT64_MAX));
  EXPECT_TRUE(
      board.HasPendingWfiIrq(0U, prism::kX86WfiWakeNmi | prism::kX86WfiWakeMaskable, UINT64_MAX));

  // Deliver a self-NMI via ICR: lock-free NMI atomic wakes `CLI; HLT`.
  board.Apic().WriteLapic(0U, 0x300ULL, 4U, (4ULL << 8U) | (1ULL << 18U));
  EXPECT_TRUE(board.Apic().HasPendingNmiAtomic(0U));
  EXPECT_TRUE(board.HasPendingWfiIrq(0U, cli_wake_mask, UINT64_MAX));

  // Triple fault clears the wake mask to `0ULL` so even a pending NMI cannot
  // busy-spin a shutdown vCPU in SMP.
  ctx.arch->DeliverPendingTrap(ctx, prism::MakeX86Exception(prism::X86Exception::GP, true, 0U),
                               /*trace_trap=*/false, /*logger=*/nullptr);
  ASSERT_TRUE(static_cast<prism::X86Cpu&>(*ctx.arch).IsTripleFaulted());
  const uint64_t tf_wake_mask = ctx.arch->SnapshotWfiWakeMask(wake_deadline);
  EXPECT_EQ(tf_wake_mask, 0ULL);
  EXPECT_EQ(wake_deadline, std::numeric_limits<uint64_t>::max());
  EXPECT_FALSE(board.HasPendingWfiIrq(0U, tf_wake_mask, UINT64_MAX));

  // Consuming the NMI clears `nmi_pending_atomic_` while maskable IRQ stays gated.
  apic_target->ConsumePendingNmi();
  EXPECT_FALSE(board.Apic().HasPendingNmiAtomic(0U));
  EXPECT_FALSE(board.HasPendingWfiIrq(0U, cli_wake_mask, UINT64_MAX));

  // Resetting devices clears any latched NMI atomic cleanly.
  board.Apic().WriteLapic(0U, 0x300ULL, 4U, (4ULL << 8U) | (1ULL << 18U));
  EXPECT_TRUE(board.Apic().HasPendingNmiAtomic(0U));
  board.ResetDevices();
  EXPECT_FALSE(board.Apic().HasPendingNmiAtomic(0U));
}

}  // namespace
