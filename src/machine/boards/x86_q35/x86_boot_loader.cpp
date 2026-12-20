// =============================================================================
// machine/boards/x86_q35/x86_boot_loader.cpp — x86_64 bzImage & ELF64 Boot Loader
// =============================================================================

#include "machine/boards/x86_q35/x86_boot_loader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#include "machine/boards/x86_q35/x86_acpi.hpp"
#include "machine/boot/boot_loader.hpp"
#include "machine/boot/elf_loader.hpp"

namespace prism {
namespace {

// Linux x86 Boot Protocol constants (`Documentation/arch/x86/boot.rst`).
constexpr size_t kSectorSize = 512U;
constexpr size_t kBzImageMinSize = 0x0268U;
constexpr size_t kSetupHeaderStart = 0x01F1U;
constexpr size_t kSetupHeaderMaxEnd = 0x0290U;  // Ends before `edd_mbr_sig_buffer`.
constexpr size_t kBootParamsSize = 0x1000U;
constexpr size_t kBootParamsE820Max = 128U;
constexpr size_t kE820EntrySize = 20U;

constexpr size_t kOffSetupSects = 0x01F1U;
constexpr size_t kOffBootFlag = 0x01FEU;
constexpr size_t kOffJumpRel = 0x0201U;
constexpr size_t kOffHeaderMagic = 0x0202U;
constexpr size_t kOffProtocolVersion = 0x0206U;
constexpr size_t kOffTypeOfLoader = 0x0210U;
constexpr size_t kOffLoadFlags = 0x0211U;
constexpr size_t kOffRamdiskImage = 0x0218U;
constexpr size_t kOffRamdiskSize = 0x021CU;
constexpr size_t kOffCmdLinePtr = 0x0228U;
constexpr size_t kOffInitrdAddrMax = 0x022CU;
constexpr size_t kOffKernelAlignment = 0x0230U;
constexpr size_t kOffRelocatableKernel = 0x0234U;
constexpr size_t kOffXloadFlags = 0x0236U;
constexpr size_t kOffCmdlineSize = 0x0238U;
constexpr size_t kOffPrefAddress = 0x0258U;
constexpr size_t kOffInitSize = 0x0260U;

constexpr size_t kOffBootParamsAcpiRsdp = 0x0070U;
constexpr size_t kOffBootParamsExtRamdiskImage = 0x00C0U;
constexpr size_t kOffBootParamsExtRamdiskSize = 0x00C4U;
constexpr size_t kOffBootParamsExtCmdLinePtr = 0x00C8U;
constexpr size_t kOffBootParamsE820Entries = 0x01E8U;
constexpr size_t kOffBootParamsE820Table = 0x02D0U;

constexpr uint16_t kBootFlagMagic = 0xAA55U;
constexpr uint32_t kHdrSMagic = 0x5372'6448U;  // "HdrS" little-endian
constexpr uint16_t kMinProtocolVersion = 0x0208U;
constexpr uint16_t kProtocolInitSizeVersion = 0x020AU;
constexpr uint16_t kProtocolXloadFlagsVersion = 0x020CU;
constexpr uint8_t kTypeOfLoaderCustom = 0xFFU;
constexpr uint8_t kLoadflagLoadedHigh = 0x01U;
constexpr uint8_t kLoadflagKeepSegments = 0x40U;
constexpr uint16_t kXlfKernel64 = 0x0001U;
constexpr uint32_t kDefaultInitrdAddrMax = 0x37FF'FFFFU;
constexpr uint64_t kDefaultKernelAlign = 0x0020'0000ULL;  // 2 MiB
constexpr uint64_t kStartup64Offset = 0x0200ULL;

// Legacy low-RAM layout boundaries for E820 table construction.
constexpr uint64_t kEbdaStart = 0x0009'FC00ULL;
constexpr uint64_t kLowHoleStart = 0x000A'0000ULL;
constexpr uint64_t kLowRamHighStart = x86_q35_map::kAcpiBaseAddr + x86_q35_map::kAcpiSize;

constexpr uint32_t kE820TypeRam = 1U;
constexpr uint32_t kE820TypeReserved = 2U;
constexpr uint32_t kE820TypeAcpi = 3U;

// 4-entry 64-bit Boot GDT (`0x00` null, `0x08` null, `0x10` `__BOOT_CS`,
// `0x18` `__BOOT_DS`), matching Linux `head_64.S` and `X86Cpu::ResetToBoot`.
constexpr std::array<uint64_t, 4> kBootGdtEntries = {
    0x0000'0000'0000'0000ULL,
    0x0000'0000'0000'0000ULL,
    0x00AF'9A00'0000'FFFFULL,  // 64-bit flat code (`__BOOT_CS = 0x10`)
    0x00CF'9200'0000'FFFFULL,  // 64-bit flat data (`__BOOT_DS = 0x18`)
};

// IA-32e paging-structure flags for identity-mapped boot page tables.
constexpr uint64_t kPtePresent = uint64_t{1} << 0;
constexpr uint64_t kPteWritable = uint64_t{1} << 1;
constexpr uint64_t kPtePageSize = uint64_t{1} << 7;
constexpr uint64_t kPteNonLeaf = kPtePresent | kPteWritable;                   // `0x03`
constexpr uint64_t kPteLargeLeaf = kPtePresent | kPteWritable | kPtePageSize;  // `0x83`
constexpr uint64_t kOneGiB = uint64_t{1} << 30;
constexpr uint64_t kTwoMiB = uint64_t{1} << 21;
// A single PML4 entry (`PML4[0]`) addresses `[0, 512 GiB)`.
constexpr uint64_t kMaxIdentityMapEnd = uint64_t{512} * kOneGiB;

uint16_t ReadLe16(const uint8_t* ptr) noexcept {
  return static_cast<uint16_t>(ptr[0]) | static_cast<uint16_t>(uint16_t{ptr[1]} << 8U);
}

uint32_t ReadLe32(const uint8_t* ptr) noexcept {
  return static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8U) |
         (static_cast<uint32_t>(ptr[2]) << 16U) | (static_cast<uint32_t>(ptr[3]) << 24U);
}

uint64_t ReadLe64(const uint8_t* ptr) noexcept {
  return static_cast<uint64_t>(ReadLe32(ptr)) | (static_cast<uint64_t>(ReadLe32(ptr + 4U)) << 32U);
}

void WriteLe32(uint8_t* ptr, uint32_t value) noexcept {
  ptr[0] = static_cast<uint8_t>(value & 0xFFU);
  ptr[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
  ptr[2] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
  ptr[3] = static_cast<uint8_t>((value >> 24U) & 0xFFU);
}

void WriteLe64(uint8_t* ptr, uint64_t value) noexcept {
  WriteLe32(ptr, static_cast<uint32_t>(value & 0xFFFF'FFFFULL));
  WriteLe32(ptr + 4U, static_cast<uint32_t>((value >> 32U) & 0xFFFF'FFFFULL));
}

constexpr uint64_t AlignDown(uint64_t value, uint64_t align) noexcept {
  return value & ~(align - 1ULL);
}

void AppendE820Entry(std::array<uint8_t, kBootParamsSize>& boot_params, uint8_t& count,
                     uint64_t addr, uint64_t size, uint32_t type) noexcept {
  if (size == 0ULL || count >= kBootParamsE820Max) {
    return;
  }
  uint8_t* const dst = boot_params.data() + kOffBootParamsE820Table + (count * kE820EntrySize);
  WriteLe64(dst, addr);
  WriteLe64(dst + 8U, size);
  WriteLe32(dst + 16U, type);
  ++count;
}

Status WriteBootGdt(AddressSpace& bus) {
  constexpr size_t kGdtBytes = kBootGdtEntries.size() * sizeof(uint64_t);
  uint8_t* const dst = bus.DramHostPtr(x86_q35_map::kBootGdtAddr, kGdtBytes);
  if (dst == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadX86BootImages: boot GDT address is not backed by DRAM");
  }
  for (size_t i = 0U; i < kBootGdtEntries.size(); ++i) {
    WriteLe64(dst + (i * 8U), kBootGdtEntries[i]);
  }
  return Status::Ok();
}

// Writes 4-level identity page tables inside `[0x2000, 0x8000)`:
//   - `0x2000`: PML4 (`PML4[0] -> 0x3003`)
//   - `0x3000`: PDPT (`PDPT[0..3] -> PD0..PD3`, plus 1 GiB leaves for high DRAM)
//   - `0x4000..0x7FFF`: PD0..PD3 (2 MiB `PS=1` leaves covering `[0, 4 GiB)`)
Status WriteBootIdentityPageTables(AddressSpace& bus) {
  uint8_t* const pt_base = bus.DramHostPtr(x86_q35_map::kBootPtBase, x86_q35_map::kBootPtSize);
  if (pt_base == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadX86BootImages: boot page-table window is not backed by DRAM");
  }
  std::memset(pt_base, 0, x86_q35_map::kBootPtSize);

  const uint64_t pdpt_addr = x86_q35_map::kBootPtBase + kPageSize;
  const uint64_t pd0_addr = pdpt_addr + kPageSize;

  uint8_t* const pml4 = pt_base;
  uint8_t* const pdpt = pt_base + kPageSize;
  uint8_t* const pd_base = pt_base + (2U * kPageSize);

  // PML4[0] maps `[0, 512 GiB)` via PDPT.
  WriteLe64(pml4, pdpt_addr | kPteNonLeaf);

  // PDPT[0..3] reference PD0..PD3 covering `[0, 4 GiB)` with 2 MiB pages.
  for (uint64_t g = 0ULL; g < 4ULL; ++g) {
    const uint64_t pd_addr = pd0_addr + (g * kPageSize);
    WriteLe64(pdpt + (g * 8U), pd_addr | kPteNonLeaf);

    uint8_t* const pd = pd_base + (g * kPageSize);
    for (uint64_t i = 0ULL; i < 512ULL; ++i) {
      const uint64_t phys_2m = (g * kOneGiB) | (i * kTwoMiB);
      WriteLe64(pd + (i * 8U), phys_2m | kPteLargeLeaf);
    }
  }

  // Cover every high DRAM segment above 4 GiB with 1 GiB `PS=1` PDPT leaves.
  const size_t seg_count = bus.DramSegmentCount();
  for (size_t s = 1U; s < seg_count; ++s) {
    const auto seg = bus.DramSegmentAt(s);
    if (seg.size == 0U) {
      continue;
    }
    const uint64_t seg_end = seg.base + static_cast<uint64_t>(seg.size);
    const uint64_t start_gib = seg.base >> 30U;
    const uint64_t end_gib_excl = ((seg_end - 1ULL) >> 30U) + 1ULL;
    for (uint64_t gib = start_gib; gib < end_gib_excl; ++gib) {
      WriteLe64(pdpt + (gib * 8U), (gib << 30U) | kPteLargeLeaf);
    }
  }

  return Status::Ok();
}

Result<X86BootLoadResult> LoadBzImage(const X86BootLoadRequest& req, AddressSpace& bus) {
  // 1. Validate guest DRAM geometry before inspecting or mutating guest RAM.
  if (bus.DramSegmentCount() == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadX86BootImages: guest DRAM must not be empty");
  }
  const auto low_seg = bus.DramSegmentAt(0U);
  if (low_seg.base != x86_q35_map::kLowDramBase) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadX86BootImages: low DRAM segment base 0x{:x} must be 0x{:x}",
                          low_seg.base, x86_q35_map::kLowDramBase);
  }
  const uint64_t low_ram_size = static_cast<uint64_t>(low_seg.size);
  if (low_ram_size > x86_q35_map::kLowDramMaxSize) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadX86BootImages: low DRAM size 0x{:x} exceeds Q35 2 GiB cap",
                          low_ram_size);
  }

  for (size_t s = 1U; s < bus.DramSegmentCount(); ++s) {
    const auto seg = bus.DramSegmentAt(s);
    if (seg.size == 0U) {
      continue;
    }
    const uint64_t size_u64 = static_cast<uint64_t>(seg.size);
    if (seg.base < x86_q35_map::kHighDramBase) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadX86BootImages: secondary DRAM segment base 0x{:x} must be >= "
                            "0x{:x}",
                            seg.base, x86_q35_map::kHighDramBase);
    }
    if (seg.base > kMaxIdentityMapEnd || size_u64 > kMaxIdentityMapEnd - seg.base) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadX86BootImages: high DRAM segment [0x{:x}, +0x{:x}) exceeds "
                            "512 GiB boot identity map",
                            seg.base, size_u64);
    }
  }

  // 2. Measure and read the bzImage setup header.
  auto size_res = GetFileSizeBytes(req.kernel_path);
  if (!size_res.IsOk()) {
    return size_res.GetStatus();
  }
  const size_t file_size = size_res.Value();
  if (file_size < kBzImageMinSize) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' ({} bytes) is truncated for a Linux bzImage",
                          req.kernel_path, file_size);
  }

  std::ifstream file(req.kernel_path, std::ios::binary);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadX86BootImages: failed to open '{}'",
                          req.kernel_path);
  }

  std::array<uint8_t, kSetupHeaderMaxEnd> hdr{};
  const size_t hdr_read_len = std::min<size_t>(file_size, hdr.size());
  file.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr_read_len));
  if (!file.good() || static_cast<size_t>(file.gcount()) != hdr_read_len) {
    return Status::Errorf(ErrorCode::IO_ERROR,
                          "LoadX86BootImages: failed to read bzImage header from '{}'",
                          req.kernel_path);
  }

  // 3. Validate boot signature, `"HdrS"` magic, protocol version, and 64-bit capability.
  const uint16_t boot_flag = ReadLe16(hdr.data() + kOffBootFlag);
  if (boot_flag != kBootFlagMagic) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' invalid boot_flag 0x{:04x} (expected 0xaa55)",
                          req.kernel_path, boot_flag);
  }

  const uint32_t magic = ReadLe32(hdr.data() + kOffHeaderMagic);
  if (magic != kHdrSMagic) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' invalid HdrS magic 0x{:08x} (expected 0x{:08x})",
                          req.kernel_path, magic, kHdrSMagic);
  }

  const uint16_t version = ReadLe16(hdr.data() + kOffProtocolVersion);
  if (version < kMinProtocolVersion) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' boot protocol 0x{:04x} < required 0x{:04x}",
                          req.kernel_path, version, kMinProtocolVersion);
  }

  const size_t raw_header_end = 0x0202U + static_cast<size_t>(hdr[kOffJumpRel]);
  if (raw_header_end > file_size || raw_header_end < 0x0235U) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' malformed setup_header end offset 0x{:x}",
                          req.kernel_path, raw_header_end);
  }
  const size_t copy_header_end = std::min<size_t>(raw_header_end, kSetupHeaderMaxEnd);

  const uint8_t loadflags = hdr[kOffLoadFlags];
  if ((loadflags & kLoadflagLoadedHigh) == 0U) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' missing LOADED_HIGH flag (0x{:02x})",
                          req.kernel_path, loadflags);
  }

  if (version >= kProtocolXloadFlagsVersion) {
    if (raw_header_end < 0x0238U) {
      return Status::Errorf(ErrorCode::ELF_ERROR,
                            "LoadX86BootImages: '{}' setup_header truncated before xloadflags",
                            req.kernel_path);
    }
    const uint16_t xloadflags = ReadLe16(hdr.data() + kOffXloadFlags);
    if ((xloadflags & kXlfKernel64) == 0U) {
      return Status::Errorf(ErrorCode::ELF_ERROR,
                            "LoadX86BootImages: '{}' is not a 64-bit kernel (missing "
                            "XLF_KERNEL_64, xloadflags=0x{:04x})",
                            req.kernel_path, xloadflags);
    }
  }

  // 4. Validate cmdline length against both Q35's 4 KiB slot and `setup_header.cmdline_size`.
  if (req.cmdline.size() + 1U > x86_q35_map::kCmdlineMaxSize) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadX86BootImages: cmdline ({} bytes) exceeds {} byte limit",
                          req.cmdline.size(), x86_q35_map::kCmdlineMaxSize - 1U);
  }
  if (raw_header_end >= 0x023CU) {
    const uint32_t kernel_cmdline_max = ReadLe32(hdr.data() + kOffCmdlineSize);
    if (kernel_cmdline_max != 0U && req.cmdline.size() > kernel_cmdline_max) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadX86BootImages: cmdline ({} bytes) exceeds kernel cmdline_size "
                            "({})",
                            req.cmdline.size(), kernel_cmdline_max);
    }
  }

  // 5. Compute protected-mode payload offset, load address, and reserved `init_size` span.
  const uint64_t setup_sects = (hdr[kOffSetupSects] == 0U) ? 4ULL : hdr[kOffSetupSects];
  const uint64_t payload_offset = (setup_sects + 1ULL) * kSectorSize;
  if (payload_offset >= static_cast<uint64_t>(file_size)) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' payload offset 0x{:x} >= file size 0x{:x}",
                          req.kernel_path, payload_offset, file_size);
  }
  const uint64_t payload_size = static_cast<uint64_t>(file_size) - payload_offset;
  if (payload_size <= kStartup64Offset) {
    return Status::Errorf(ErrorCode::ELF_ERROR,
                          "LoadX86BootImages: '{}' payload size 0x{:x} <= startup_64 offset 0x{:x}",
                          req.kernel_path, payload_size, kStartup64Offset);
  }

  const uint32_t kernel_alignment = ReadLe32(hdr.data() + kOffKernelAlignment);
  const uint8_t relocatable = hdr[kOffRelocatableKernel];
  const uint64_t pref_address = (version >= kProtocolInitSizeVersion && raw_header_end >= 0x0260U)
                                    ? ReadLe64(hdr.data() + kOffPrefAddress)
                                    : 0ULL;
  const uint64_t init_size = (version >= kProtocolInitSizeVersion && raw_header_end >= 0x0264U)
                                 ? static_cast<uint64_t>(ReadLe32(hdr.data() + kOffInitSize))
                                 : 0ULL;

  const uint64_t align = (kernel_alignment != 0U && std::has_single_bit(kernel_alignment))
                             ? static_cast<uint64_t>(kernel_alignment)
                             : kDefaultKernelAlign;

  uint64_t kernel_load_addr = x86_q35_map::kKernelLoadBase;
  if (relocatable == 0U) {
    if (pref_address != 0ULL) {
      kernel_load_addr = pref_address;
    }
  } else {
    const uint64_t candidate = std::max<uint64_t>(x86_q35_map::kKernelLoadBase, pref_address);
    const uint64_t align_mask = align - 1ULL;
    if (candidate > std::numeric_limits<uint64_t>::max() - align_mask) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "LoadX86BootImages: kernel load address overflow during alignment");
    }
    kernel_load_addr = (candidate + align_mask) & ~align_mask;
  }

  if (kernel_load_addr < kLowRamHighStart) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadX86BootImages: kernel load address 0x{:x} overlaps reserved low "
                          "memory below 0x{:x}",
                          kernel_load_addr, kLowRamHighStart);
  }

  const uint64_t reserved_kernel_size = std::max<uint64_t>(payload_size, init_size);
  if (kernel_load_addr > low_ram_size || reserved_kernel_size > low_ram_size - kernel_load_addr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadX86BootImages: kernel [0x{:x}, +0x{:x}) exceeds low DRAM size "
                          "0x{:x}; increase --ram-mb",
                          kernel_load_addr, reserved_kernel_size, low_ram_size);
  }
  const uint64_t kernel_reserved_end = kernel_load_addr + reserved_kernel_size;

  // 6. Open, measure, and place optional initrd below `min(low_ram_size, initrd_addr_max + 1)`
  //    without overlapping `[kernel_load_addr, kernel_reserved_end)`. Keep the stream open so
  //    step 9 reads from the same file descriptor without a second stat/open TOCTOU.
  std::ifstream initrd_file;
  uint64_t initrd_addr = 0ULL;
  uint64_t initrd_size = 0ULL;
  std::optional<std::pair<Addr, Addr>> initrd_range;
  if (!req.initrd_path.empty()) {
    initrd_file.open(req.initrd_path, std::ios::binary | std::ios::ate);
    if (!initrd_file.is_open()) {
      return Status::Errorf(ErrorCode::IO_ERROR, "LoadX86BootImages: failed to open initrd '{}'",
                            req.initrd_path);
    }
    const std::streampos end_pos = initrd_file.tellg();
    if (end_pos < 0) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "LoadX86BootImages: failed to query size of initrd '{}'",
                            req.initrd_path);
    }
    initrd_size = static_cast<uint64_t>(end_pos);
    if (initrd_size == 0ULL) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "LoadX86BootImages: initrd '{}' is empty",
                            req.initrd_path);
    }

    const uint32_t raw_initrd_max = ReadLe32(hdr.data() + kOffInitrdAddrMax);
    const uint32_t initrd_addr_max =
        (raw_initrd_max != 0U) ? raw_initrd_max : kDefaultInitrdAddrMax;
    const uint64_t initrd_ceiling =
        std::min<uint64_t>(low_ram_size, static_cast<uint64_t>(initrd_addr_max) + 1ULL);

    if (initrd_size > initrd_ceiling) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadX86BootImages: initrd '{}' ({} bytes) exceeds ceiling 0x{:x}",
                            req.initrd_path, initrd_size, initrd_ceiling);
    }

    initrd_addr = AlignDown(initrd_ceiling - initrd_size, kPageSize);
    if (initrd_addr < kernel_reserved_end) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadX86BootImages: initrd [0x{:x}, 0x{:x}) overlaps kernel reserved "
                            "range [0x{:x}, 0x{:x}); increase --ram-mb",
                            initrd_addr, initrd_addr + initrd_size, kernel_load_addr,
                            kernel_reserved_end);
    }
    initrd_range = std::make_pair(initrd_addr, initrd_addr + initrd_size);
  }

  // Verify fixed low-RAM boot structures are all backed before mutating guest DRAM.
  if (bus.DramHostPtr(x86_q35_map::kBootGdtAddr, kBootGdtEntries.size() * 8U) == nullptr ||
      bus.DramHostPtr(x86_q35_map::kBootPtBase, x86_q35_map::kBootPtSize) == nullptr ||
      bus.DramHostPtr(x86_q35_map::kBootParamsAddr, kBootParamsSize) == nullptr ||
      bus.DramHostPtr(x86_q35_map::kCmdlineAddr, x86_q35_map::kCmdlineMaxSize) == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadX86BootImages: low-RAM boot structures fall outside DRAM");
  }

  // 7. Build and install Q35 static ACPI tables before reading the full kernel payload
  //    so invalid board/ACPI parameters fail fast without redundant disk I/O.
  const X86Q35AcpiConfig acpi_cfg{
      .num_cpus = req.num_cpus,
      .pcie_ecam_base = req.pcie_ecam_base,
      .pcie_mmio32_base = req.pcie_mmio32_base,
      .pcie_mmio32_size = req.pcie_mmio32_size,
      .pcie_mmio64_base = req.pcie_mmio64_base,
      .pcie_mmio64_size = req.pcie_mmio64_size,
  };
  auto acpi_res = BuildX86Q35AcpiTables(acpi_cfg, bus);
  if (!acpi_res.IsOk()) {
    return acpi_res.GetStatus();
  }

  // 8. Load protected-mode kernel payload and zero-fill any `init_size` tail.
  uint8_t* const kernel_dst =
      bus.DramHostPtr(kernel_load_addr, static_cast<size_t>(reserved_kernel_size));
  if (kernel_dst == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadX86BootImages: kernel destination is not backed by DRAM");
  }

  file.seekg(static_cast<std::streamoff>(payload_offset), std::ios::beg);
  if (!file.good()) {
    return Status::Errorf(ErrorCode::IO_ERROR,
                          "LoadX86BootImages: failed to seek to payload in '{}'", req.kernel_path);
  }
  file.read(reinterpret_cast<char*>(kernel_dst), static_cast<std::streamsize>(payload_size));
  if (!file.good() || static_cast<uint64_t>(file.gcount()) != payload_size) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadX86BootImages: short payload read from '{}'",
                          req.kernel_path);
  }
  if (reserved_kernel_size > payload_size) {
    std::memset(kernel_dst + payload_size, 0,
                static_cast<size_t>(reserved_kernel_size - payload_size));
  }

  // 9. Load optional initrd image directly from the already-opened stream.
  if (initrd_size > 0ULL) {
    uint8_t* const initrd_dst = bus.DramHostPtr(initrd_addr, static_cast<size_t>(initrd_size));
    if (initrd_dst == nullptr) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "LoadX86BootImages: initrd destination is not backed by DRAM");
    }
    initrd_file.seekg(0, std::ios::beg);
    if (!initrd_file.good()) {
      return Status::Errorf(ErrorCode::IO_ERROR, "LoadX86BootImages: failed to seek initrd '{}'",
                            req.initrd_path);
    }
    initrd_file.read(reinterpret_cast<char*>(initrd_dst),
                     static_cast<std::streamsize>(initrd_size));
    if (!initrd_file.good() || static_cast<uint64_t>(initrd_file.gcount()) != initrd_size) {
      return Status::Errorf(ErrorCode::IO_ERROR, "LoadX86BootImages: short read from initrd '{}'",
                            req.initrd_path);
    }
  }

  // 10. Write boot GDT, 4-level identity page tables, and NUL-terminated cmdline.
  if (Status st = WriteBootGdt(bus); !st.IsOk()) {
    return st;
  }
  if (Status st = WriteBootIdentityPageTables(bus); !st.IsOk()) {
    return st;
  }

  uint8_t* const cmdline_dst =
      bus.DramHostPtr(x86_q35_map::kCmdlineAddr, x86_q35_map::kCmdlineMaxSize);
  std::memset(cmdline_dst, 0, x86_q35_map::kCmdlineMaxSize);
  if (!req.cmdline.empty()) {
    std::memcpy(cmdline_dst, req.cmdline.data(), req.cmdline.size());
  }

  // 11. Build and install 4 KiB zero page (`boot_params`) and E820 memory map.
  std::array<uint8_t, kBootParamsSize> boot_params{};
  WriteLe64(boot_params.data() + kOffBootParamsAcpiRsdp, acpi_res.Value().rsdp_addr);
  WriteLe32(boot_params.data() + kOffBootParamsExtRamdiskImage,
            static_cast<uint32_t>(initrd_addr >> 32U));
  WriteLe32(boot_params.data() + kOffBootParamsExtRamdiskSize,
            static_cast<uint32_t>(initrd_size >> 32U));
  WriteLe32(boot_params.data() + kOffBootParamsExtCmdLinePtr,
            static_cast<uint32_t>(x86_q35_map::kCmdlineAddr >> 32U));

  std::memcpy(boot_params.data() + kSetupHeaderStart, hdr.data() + kSetupHeaderStart,
              copy_header_end - kSetupHeaderStart);
  boot_params[kOffTypeOfLoader] = kTypeOfLoaderCustom;
  boot_params[kOffLoadFlags] = static_cast<uint8_t>(boot_params[kOffLoadFlags] |
                                                    kLoadflagLoadedHigh | kLoadflagKeepSegments);
  WriteLe32(boot_params.data() + kOffRamdiskImage, static_cast<uint32_t>(initrd_addr));
  WriteLe32(boot_params.data() + kOffRamdiskSize, static_cast<uint32_t>(initrd_size));
  WriteLe32(boot_params.data() + kOffCmdLinePtr, static_cast<uint32_t>(x86_q35_map::kCmdlineAddr));

  uint8_t e820_count = 0U;
  AppendE820Entry(boot_params, e820_count, x86_q35_map::kLowDramBase,
                  std::min<uint64_t>(low_ram_size, kEbdaStart), kE820TypeRam);
  if (low_ram_size >= kLowHoleStart) {
    AppendE820Entry(boot_params, e820_count, kEbdaStart, kLowHoleStart - kEbdaStart,
                    kE820TypeReserved);
  }
  if (low_ram_size >= x86_q35_map::kAcpiBaseAddr) {
    AppendE820Entry(boot_params, e820_count, kLowHoleStart,
                    x86_q35_map::kAcpiBaseAddr - kLowHoleStart, kE820TypeReserved);
  }
  AppendE820Entry(boot_params, e820_count, x86_q35_map::kAcpiBaseAddr, x86_q35_map::kAcpiSize,
                  kE820TypeAcpi);
  if (low_ram_size > kLowRamHighStart) {
    AppendE820Entry(boot_params, e820_count, kLowRamHighStart, low_ram_size - kLowRamHighStart,
                    kE820TypeRam);
  }
  struct HighDramRange {
    uint64_t base = 0ULL;
    uint64_t size = 0ULL;
  };
  std::array<HighDramRange, AddressSpace::kMaxDramSegments> high_ranges{};
  size_t high_range_count = 0U;
  for (size_t s = 1U; s < bus.DramSegmentCount(); ++s) {
    const auto seg = bus.DramSegmentAt(s);
    if (seg.size == 0U) {
      continue;
    }
    high_ranges[high_range_count++] = HighDramRange{seg.base, static_cast<uint64_t>(seg.size)};
  }
  std::sort(high_ranges.begin(),
            high_ranges.begin() + static_cast<std::ptrdiff_t>(high_range_count),
            [](const HighDramRange& a, const HighDramRange& b) { return a.base < b.base; });
  for (size_t i = 0U; i < high_range_count; ++i) {
    AppendE820Entry(boot_params, e820_count, high_ranges[i].base, high_ranges[i].size,
                    kE820TypeRam);
  }
  boot_params[kOffBootParamsE820Entries] = e820_count;

  uint8_t* const bp_dst = bus.DramHostPtr(x86_q35_map::kBootParamsAddr, kBootParamsSize);
  std::memcpy(bp_dst, boot_params.data(), boot_params.size());

  return X86BootLoadResult{
      .entry_pc = kernel_load_addr + kStartup64Offset,
      .boot_params_addr = x86_q35_map::kBootParamsAddr,
      .boot_cr3 = x86_q35_map::kBootPtBase,
      .boot_gdt_base = x86_q35_map::kBootGdtAddr,
      .acpi_rsdp_addr = acpi_res.Value().rsdp_addr,
      .kernel_load_addr = kernel_load_addr,
      .is_bzimage = true,
      .initrd_range = initrd_range,
  };
}

}  // namespace

Result<X86BootLoadResult> LoadX86BootImages(const X86BootLoadRequest& req, AddressSpace& bus) {
  if (req.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadX86BootImages: kernel_path must not be empty");
  }

  auto is_elf_res = IsElfFile(req.kernel_path);
  if (!is_elf_res.IsOk()) {
    return is_elf_res.GetStatus();
  }

  if (is_elf_res.Value()) {
    if (!req.initrd_path.empty()) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "LoadX86BootImages: initrd is not supported for bare-metal ELF64 "
                           "images");
    }

    auto elf_res = LoadElf64(req.kernel_path, bus, GuestArch::X86_64);
    if (!elf_res.IsOk()) {
      return elf_res.GetStatus();
    }

    return X86BootLoadResult{
        .entry_pc = elf_res.Value().entry_pc,
        .boot_params_addr = 0ULL,
        .boot_cr3 = 0ULL,
        .boot_gdt_base = 0ULL,
        .acpi_rsdp_addr = 0ULL,
        .kernel_load_addr = elf_res.Value().min_paddr,
        .is_bzimage = false,
        .initrd_range = std::nullopt,
    };
  }

  return LoadBzImage(req, bus);
}

}  // namespace prism
