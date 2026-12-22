// =============================================================================
// tests/unit/test_machine_config_board.cpp — Board, Factory & Config Tests
// =============================================================================

#include "unit/machine_components_test_helpers.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/mmu.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "host/audio/audio_backend.hpp"
#include "host/display/display_backend.hpp"
#include "host/fs/fuse_protocol.hpp"
#include "host/fs/fuse_server.hpp"
#include "host/io/io_event_loop.hpp"
#include "host/net/net_backend.hpp"
#include "hw/intc/aplic.hpp"
#include "hw/intc/imsic.hpp"
#include "hw/intc/plic.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/pci/pci_host.hpp"
#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_blk.hpp"
#include "hw/virtio/virtio_fs.hpp"
#include "hw/virtio/virtio_gpu.hpp"
#include "hw/virtio/virtio_input.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "hw/virtio/virtio_net.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "hw/virtio/virtio_snd.hpp"
#include "machine/arch/riscv/riscv_gdb.hpp"
#include "machine/board_factory.hpp"
#include "machine/boards/sifive_u/sifive_u_board.hpp"
#include "machine/boards/virt/virt_board.hpp"
#include "machine/boards/virt/virt_map.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/host_io_session.hpp"
#include "machine/machine.hpp"

namespace {

using prism::test_machine_components::MakeTestCpuContext;

TEST(MachineComponentsTest, VirtBoardRegistersVirtMapDevicesAndSyncsIrqLines) {
  std::atomic<bool> stop_flag{false};
  int exit_code = -1;
  std::string uart_out;

  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 2U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.uart_tx_callback = [&](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };
  cfg.on_poweroff = [&](int code) {
    exit_code = code;
    stop_flag.store(true, std::memory_order_release);
  };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  const auto primary = board.Bus().PrimaryDramSegment();
  ASSERT_TRUE(primary.has_value());
  EXPECT_EQ(primary->base, prism::virt_map::kDramBase);
  EXPECT_EQ(primary->size, 4ULL * 1024ULL * 1024ULL);

  // UART TX via physical bus routes to the configured callback.
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kUartBase, 1U, 'Z'));
  EXPECT_EQ(uart_out, "Z");

  // CLINT `msip[1]` and PLIC S-mode IRQ propagate through `SyncHartIrqLines`.
  prism::CsrBank csrs(prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value());
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kClintBase + 4ULL, 4U, 1ULL));
  board.SyncHartIrqLines(1U, csrs);
  EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqMsip, 0ULL);

  // `HelperStoreSlow` writing `SifiveTest` zeros `cpu.exec_budget` via `RuntimeEnv::stop_requested`
  // (without any global thread-local variables).
  prism::SoftTlb tlb;
  prism::Mmu mmu(board.Bus(), tlb);
  prism::CpuState cpu{};
  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &board.Bus();
  env.stop_requested = &stop_flag;
  cpu.machine_ptr = &env;
  cpu.exec_budget = 100;

  (void)prism::HelperStoreSlow(&cpu, prism::virt_map::kSifiveTestBase,
                               prism::virt_map::kSifiveFinisherPass,
                               prism::PackMemArg(prism::MemWidth::U32, 1U), 0x8000'0000ULL);
  EXPECT_TRUE(stop_flag.load(std::memory_order_acquire));
  EXPECT_EQ(exit_code, 0);
  EXPECT_EQ(cpu.exec_budget, 0);
}

TEST(MachineComponentsTest, VirtBoardMultiSlotVirtioRegistryAndResetDevices) {
  class DummyRngBackend final : public prism::VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 4U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const prism::VirtqueueConfig> QueueConfigs() const noexcept override {
      return queues_;
    }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t, prism::VirtioTransportAccess&) override {}
    void OnReset() override { ++reset_count; }

    std::array<prism::VirtqueueConfig, 1> queues_{{prism::VirtqueueConfig{.max_size = 16U}}};
    uint32_t reset_count = 0U;
  };

  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // With no `--drive`, neither PCI nor MMIO mounts a block device (matching QEMU `virt`).
  EXPECT_EQ(board.VirtioBlkDev(), nullptr);
  EXPECT_EQ(board.VirtioSlot(0U), nullptr);
  EXPECT_TRUE(board.ActiveVirtioSlots().empty());

  // Explicitly attaching a memory-backed block device in Slot 0 and an RNG
  // backend in Slot 2 exposes both in `ActiveVirtioSlots()`.
  auto blk_backend = std::make_unique<prism::VirtioBlkBackend>();
  blk_backend->AttachMemoryImage(std::vector<uint8_t>(4096U, 0U));
  ASSERT_TRUE(board.AttachVirtioDevice(0U, std::move(blk_backend)).IsOk());

  auto rng = std::make_unique<DummyRngBackend>();
  DummyRngBackend* rng_ptr = rng.get();
  ASSERT_TRUE(board.AttachVirtioDevice(2U, std::move(rng)).IsOk());
  EXPECT_FALSE(board.AttachVirtioDevice(2U, std::make_unique<DummyRngBackend>()).IsOk());
  EXPECT_FALSE(board
                   .AttachVirtioDevice(prism::virt_map::kVirtioSlotCount,
                                       std::make_unique<DummyRngBackend>())
                   .IsOk());

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 2U);
  EXPECT_EQ(active[0].slot, 0U);
  EXPECT_EQ(active[0].base, prism::virt_map::VirtioSlotBase(0U));
  EXPECT_EQ(active[0].irq, prism::virt_map::VirtioSlotIrq(0U));
  EXPECT_EQ(active[1].slot, 2U);
  EXPECT_EQ(active[1].base, prism::virt_map::VirtioSlotBase(2U));
  EXPECT_EQ(active[1].irq, prism::virt_map::VirtioSlotIrq(2U));

  uint64_t dev_id = 99ULL;
  ASSERT_TRUE(board.Bus().ReadPhys(
      prism::virt_map::VirtioSlotBase(2U) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
  EXPECT_EQ(dev_id, 4ULL);

  // `ResetDevices()` resets all VirtIO slots, UART, PLIC, and CLINT cleanly.
  board.ClintDev().AdvanceTicks(1234ULL);
  board.Uart().Write(prism::Uart16550::kRegScr, 1U, 0x5AU);
  board.VirtioSlot(2U)->Write(prism::VirtioMmioDevice::kRegStatus, 4U, 3U);

  board.ResetDevices();
  EXPECT_EQ(board.ClintDev().Mtime(), 0ULL);
  EXPECT_EQ(board.Uart().Read(prism::Uart16550::kRegScr, 1U), 0ULL);
  EXPECT_EQ(board.VirtioSlot(2U)->Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);
  EXPECT_EQ(rng_ptr->reset_count, 1U);
}

TEST(MachineComponentsTest, VirtBoardPciDefaultMountingWarmResetAndSixShares) {
  namespace vm = prism::virt_map;

  const auto base_dir = std::filesystem::temp_directory_path() /
                        ("prism_pci_board_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(base_dir);
  std::filesystem::create_directories(base_dir);
  const auto disk_path = base_dir / "disk.raw";
  {
    std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(4096U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }

  std::vector<prism::ShareConfig> shares;
  for (int i = 0; i < 6; ++i) {
    const auto dir = base_dir / ("share_" + std::to_string(i));
    std::filesystem::create_directories(dir);
    shares.push_back(prism::ShareConfig{dir.string(), "s" + std::to_string(i), false});
  }

  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{base_dir};

  // Default transport is PCI: empty `disk_path` mounts no block device.
  {
    prism::PlatformBoardConfig empty_cfg{};
    empty_cfg.ram_mb = 4;
    empty_cfg.num_cpus = 1U;
    empty_cfg.isa_str = "rv64gc_zicntr_sstc";
    auto res = prism::VirtBoard::Create(empty_cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_EQ(res.Value()->TransportMode(), vm::VirtioTransportMode::PCI);
    EXPECT_EQ(res.Value()->VirtioBlkDev(), nullptr);
    EXPECT_TRUE(res.Value()->ActiveVirtioSlots().empty());
  }

  // Mount blk + rng + console + 6 VirtIO-fs shares over PCI (exceeding MMIO's 4-share cap).
  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.disk_path = disk_path.string();
  cfg.enable_virtio_rng = true;
  cfg.enable_virtio_console = true;
  cfg.shares = shares;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  EXPECT_NE(board.VirtioBlkDev(), nullptr);
  EXPECT_NE(board.VirtioConsoleDev(), nullptr);
  EXPECT_TRUE(board.ActiveVirtioSlots().empty());
  EXPECT_EQ(board.VirtioTransports().size(), 9U);

  // Verify ECAM exposes Root Bridge at Slot 0 and 9 Modern VirtIO-PCI devices at Slots 1..9.
  const std::array<uint16_t, 9> expected_dev_ids = {
      0x1042U,                                               // blk
      0x1044U,                                               // rng
      0x1043U,                                               // console
      0x105AU, 0x105AU, 0x105AU, 0x105AU, 0x105AU, 0x105AU,  // 6x virtio-fs
  };
  for (uint8_t i = 0U; i < expected_dev_ids.size(); ++i) {
    const uint8_t slot = static_cast<uint8_t>(i + 1U);
    const uint64_t ecam_addr = vm::kPcieEcamBase + (static_cast<uint64_t>(slot) << 15);
    uint64_t id_dword = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(ecam_addr, 4U, id_dword));
    EXPECT_EQ(id_dword & 0xFFFFU, prism::VirtioPciDevice::kVendorIdVirtio);
    EXPECT_EQ(id_dword >> 16, expected_dev_ids[i]);
  }

  // Program BAR0 + `Command.MSE` on Slot 1 and confirm `ResetDevices()` clears PCI state.
  const uint64_t slot1_ecam = vm::kPcieEcamBase + (1ULL << 15);
  ASSERT_TRUE(board.Bus().WritePhys(slot1_ecam + prism::PciDevice::kCfgBar0, 4U,
                                    vm::kPcieMmio32Base + 0x10000ULL));
  ASSERT_TRUE(board.Bus().WritePhys(slot1_ecam + prism::PciDevice::kCfgCommand, 2U,
                                    prism::PciDevice::kCmdMemorySpace));

  board.ResetDevices();
  uint64_t cmd = 99ULL;
  ASSERT_TRUE(board.Bus().ReadPhys(slot1_ecam + prism::PciDevice::kCfgCommand, 2U, cmd));
  EXPECT_EQ(cmd, 0ULL);
  board.ShutdownAsyncIo();
}

TEST(MachineComponentsTest, VirtBoardMountsVirtioNetInSlot3WhenBackendProvided) {
  class StubNetBackend final : public prism::NetBackend {
   public:
    void SetRxCallback(RxFrameCallback) override {}
    void SendFrame(std::span<const uint8_t>) override {}
    void Reset() override {}
  };

  StubNetBackend stub_net;
  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  cfg.net_backend = &stub_net;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  ASSERT_NE(board.VirtioNetDev(), nullptr);
  ASSERT_NE(board.VirtioNet(), nullptr);

  uint64_t dev_id = 0ULL;
  ASSERT_TRUE(
      board.Bus().ReadPhys(prism::virt_map::VirtioSlotBase(prism::virt_map::kVirtioNetSlot) +
                               prism::VirtioMmioDevice::kRegDeviceId,
                           4U, dev_id));
  EXPECT_EQ(dev_id, prism::VirtioNetBackend::kDeviceIdNet);

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 1U);
  EXPECT_EQ(active[0].slot, prism::virt_map::kVirtioNetSlot);
  EXPECT_EQ(active[0].base, prism::virt_map::VirtioSlotBase(prism::virt_map::kVirtioNetSlot));
  EXPECT_EQ(active[0].irq, prism::virt_map::VirtioSlotIrq(prism::virt_map::kVirtioNetSlot));
}

TEST(MachineComponentsTest, VirtBoardMountsVirtioFsInSlots4To7) {
  std::string tmpl1 = (std::filesystem::temp_directory_path() / "prism_vb_fs1_XXXXXX").string();
  std::string tmpl2 = (std::filesystem::temp_directory_path() / "prism_vb_fs2_XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmpl1.data()), nullptr);
  ASSERT_NE(::mkdtemp(tmpl2.data()), nullptr);

  struct DirCleanup {
    std::string p1;
    std::string p2;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p1, ec);
      std::filesystem::remove_all(p2, ec);
    }
  } cleanup{tmpl1, tmpl2};

  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  cfg.shares = {
      prism::ShareConfig{tmpl1, "host", false},
      prism::ShareConfig{tmpl2, "rodata", true},
  };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 2U);
  EXPECT_EQ(active[0].slot, prism::virt_map::kVirtioFsSlotBase);
  EXPECT_EQ(active[1].slot, prism::virt_map::kVirtioFsSlotBase + 1U);

  for (uint32_t i = 0U; i < 2U; ++i) {
    const uint32_t slot = prism::virt_map::kVirtioFsSlotBase + i;
    uint64_t dev_id = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(
        prism::virt_map::VirtioSlotBase(slot) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
    EXPECT_EQ(dev_id, prism::VirtioFsBackend::kDeviceIdFs);
  }
}

TEST(VirtBoardAsyncIoTest, SharedPoolAttachedAndDrainsCleanlyOnResetAndShutdown) {
  std::string share_dir =
      (std::filesystem::temp_directory_path() / "prism_vb_async_XXXXXX").string();
  ASSERT_NE(::mkdtemp(share_dir.data()), nullptr);
  const auto disk_path = std::filesystem::temp_directory_path() / "prism_vb_async_disk_test.img";

  struct Cleanup {
    std::string dir;
    std::filesystem::path disk;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      std::filesystem::remove(disk, ec);
    }
  } cleanup{share_dir, disk_path};

  {
    std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(4096U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }
  {
    std::ofstream f(std::filesystem::path(share_dir) / "probe.txt", std::ios::binary);
    f << "hello-async-board";
  }

  std::atomic<int> wake_count{0};
  prism::PlatformBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_cpus = 1U;
  cfg.isa_str = "rv64gc_zicntr_sstc";
  cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  cfg.disk_path = disk_path.string();
  cfg.shares = {prism::ShareConfig{share_dir, "shared", false}};
  cfg.on_irq_wake = [&]() { wake_count.fetch_add(1, std::memory_order_relaxed); };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  EXPECT_FALSE(board.HasInFlightAsyncIo());

  auto setup_queue = [](prism::VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum,
                        uint64_t desc_pa, uint64_t avail_pa, uint64_t used_pa) {
    dev.Write(prism::VirtioMmioDevice::kRegQueueSel, 4U, qidx);
    dev.Write(prism::VirtioMmioDevice::kRegQueueNum, 4U, qnum);
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverHigh, 4U,
              static_cast<uint32_t>(avail_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceHigh, 4U,
              static_cast<uint32_t>(used_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueReady, 4U, 1U);
    dev.Write(prism::VirtioMmioDevice::kRegStatus, 4U, prism::VirtioMmioDevice::kStatusDriverOk);
  };

  constexpr uint64_t kDram = prism::virt_map::kDramBase;
  prism::AddressSpace& bus = board.Bus();

  // 1. Submit an async VirtIO-blk write + FLUSH on Slot 0.
  prism::VirtioMmioDevice* blk_ptr = board.VirtioSlot(prism::virt_map::kVirtioBlkSlot);
  ASSERT_NE(blk_ptr, nullptr);
  prism::VirtioMmioDevice& blk = *blk_ptr;
  constexpr uint64_t kBlkDesc = kDram + 0x10000ULL;
  constexpr uint64_t kBlkAvail = kDram + 0x11000ULL;
  constexpr uint64_t kBlkUsed = kDram + 0x12000ULL;
  constexpr uint64_t kBlkReq = kDram + 0x13000ULL;
  constexpr uint64_t kBlkData = kDram + 0x14000ULL;
  constexpr uint64_t kBlkStatus = kDram + 0x15000ULL;
  setup_queue(blk, 0U, 16U, kBlkDesc, kBlkAvail, kBlkUsed);

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  const BlkReq write_req{prism::VirtioBlkBackend::kReqOut, 0U, 2ULL};
  const BlkReq flush_req{prism::VirtioBlkBackend::kReqFlush, 0U, 0ULL};
  std::memcpy(bus.DramHostPtr(kBlkReq, sizeof(write_req)), &write_req, sizeof(write_req));
  std::memcpy(bus.DramHostPtr(kBlkReq + 32ULL, sizeof(flush_req)), &flush_req, sizeof(flush_req));
  std::memset(bus.DramHostPtr(kBlkData, 512U), 0x7E, 512U);
  std::memset(bus.DramHostPtr(kBlkStatus, 16U), 0xFF, 16U);

  const std::array<prism::VirtqDesc, 5> blk_descs = {{
      {kBlkReq, 16U, prism::VirtioMmioDevice::kDescFlagNext, 1U},
      {kBlkData, 512U, prism::VirtioMmioDevice::kDescFlagNext, 2U},
      {kBlkStatus, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
      {kBlkReq + 32ULL, 16U, prism::VirtioMmioDevice::kDescFlagNext, 4U},
      {kBlkStatus + 8ULL, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kBlkDesc, sizeof(blk_descs)), blk_descs.data(), sizeof(blk_descs));
  const uint16_t blk_ring[2] = {0U, 3U};
  const uint16_t blk_avail_idx = 2U;
  std::memcpy(bus.DramHostPtr(kBlkAvail + 4ULL, sizeof(blk_ring)), blk_ring, sizeof(blk_ring));
  std::memcpy(bus.DramHostPtr(kBlkAvail + 2ULL, sizeof(blk_avail_idx)), &blk_avail_idx,
              sizeof(blk_avail_idx));

  // 2. Submit an async VirtIO-fs `FUSE_LOOKUP` on Slot 4 simultaneously.
  prism::VirtioMmioDevice* fs_dev = board.VirtioSlot(prism::virt_map::kVirtioFsSlotBase);
  ASSERT_NE(fs_dev, nullptr);
  constexpr uint64_t kFsDesc = kDram + 0x20000ULL;
  constexpr uint64_t kFsAvail = kDram + 0x21000ULL;
  constexpr uint64_t kFsUsed = kDram + 0x22000ULL;
  constexpr uint64_t kFsIn = kDram + 0x23000ULL;
  constexpr uint64_t kFsOut = kDram + 0x24000ULL;
  setup_queue(*fs_dev, prism::VirtioFsBackend::kQueueRequest, 16U, kFsDesc, kFsAvail, kFsUsed);

  const std::string fname = "probe.txt";
  prism::fuse::FuseInHeader hdr{};
  hdr.len = static_cast<uint32_t>(sizeof(hdr) + fname.size() + 1U);
  hdr.opcode = prism::fuse::kOpLookup;
  hdr.unique = 7ULL;
  hdr.nodeid = prism::fuse::kRootNodeId;
  std::memcpy(bus.DramHostPtr(kFsIn, sizeof(hdr)), &hdr, sizeof(hdr));
  std::memcpy(bus.DramHostPtr(kFsIn + sizeof(hdr), fname.size() + 1U), fname.c_str(),
              fname.size() + 1U);

  const std::array<prism::VirtqDesc, 2> fs_descs = {{
      {kFsIn, hdr.len, prism::VirtioMmioDevice::kDescFlagNext, 1U},
      {kFsOut, 256U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kFsDesc, sizeof(fs_descs)), fs_descs.data(), sizeof(fs_descs));
  const uint16_t fs_head = 0U;
  const uint16_t fs_avail_idx = 1U;
  std::memcpy(bus.DramHostPtr(kFsAvail + 4ULL, 2U), &fs_head, 2U);
  std::memcpy(bus.DramHostPtr(kFsAvail + 2ULL, 2U), &fs_avail_idx, 2U);

  blk.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, 0U);
  fs_dev->Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U,
                prism::VirtioFsBackend::kQueueRequest);

  // Non-destructive `DrainAsyncIo()` must wait for both devices cleanly without
  // discarding the disk write or resetting device state.
  board.DrainAsyncIo();

  uint16_t blk_used_idx = 0U;
  uint16_t fs_used_idx = 0U;
  std::memcpy(&blk_used_idx, bus.DramHostPtr(kBlkUsed + 2ULL, 2U), 2U);
  std::memcpy(&fs_used_idx, bus.DramHostPtr(kFsUsed + 2ULL, 2U), 2U);
  EXPECT_EQ(blk_used_idx, 2U);
  EXPECT_EQ(fs_used_idx, 1U);
  EXPECT_EQ(*bus.DramHostPtr(kBlkStatus, 1U), prism::VirtioBlkBackend::kStatusOk);
  EXPECT_EQ(*bus.DramHostPtr(kBlkStatus + 8ULL, 1U), prism::VirtioBlkBackend::kStatusOk);

  prism::fuse::FuseOutHeader out_hdr{};
  std::memcpy(&out_hdr, bus.DramHostPtr(kFsOut, sizeof(out_hdr)), sizeof(out_hdr));
  EXPECT_EQ(out_hdr.error, 0);
  EXPECT_TRUE(
      prism::test::WaitUntil([&]() { return wake_count.load(std::memory_order_acquire) >= 1; }));

  // Verify the written sector persisted cleanly on disk.
  {
    std::ifstream in(disk_path, std::ios::binary);
    in.seekg(2 * 512);
    char b = 0;
    in.read(&b, 1);
    EXPECT_EQ(static_cast<uint8_t>(b), 0x7EU);
  }

  board.ResetDevices();
  EXPECT_EQ(blk.Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);
  EXPECT_EQ(fs_dev->Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);

  board.ShutdownAsyncIo();
  board.ShutdownAsyncIo();  // Must be idempotent.
  EXPECT_FALSE(board.HasInFlightAsyncIo());
}

TEST(VirtBoardAsyncIoTest, CrossDeviceBackpressureDoesNotStallSiblingDevice) {
  std::string share_dir =
      (std::filesystem::temp_directory_path() / "prism_vb_cross_bp_XXXXXX").string();
  ASSERT_NE(::mkdtemp(share_dir.data()), nullptr);
  struct DirCleanup {
    std::string dir;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{share_dir};
  {
    std::ofstream f(std::filesystem::path(share_dir) / "item.txt", std::ios::binary);
    f << "cross-device";
  }

  prism::AddressSpace bus(prism::virt_map::kDramBase, 512ULL * 1024ULL);
  prism::Plic plic(1U);

  auto blk_backend = std::make_unique<prism::VirtioBlkBackend>();
  prism::VirtioBlkBackend* blk_raw = blk_backend.get();
  blk_raw->AttachMemoryImage(std::vector<uint8_t>(8U * 512U, 0x4DU));
  prism::VirtioMmioDevice blk_dev(bus, plic, 1U, std::move(blk_backend));

  auto srv_res = prism::FuseServer::Create(prism::ShareConfig{share_dir, "xshare", false});
  ASSERT_TRUE(srv_res.IsOk());
  auto fs_backend = std::make_unique<prism::VirtioFsBackend>(std::move(srv_res).Value());
  prism::VirtioFsBackend* fs_raw = fs_backend.get();
  prism::VirtioMmioDevice fs_dev(bus, plic, 5U, std::move(fs_backend));

  // Share a 1-worker, 1-slot `AsyncIoPool` between BOTH devices: Device A fills
  // the pool while Device B starts with `in_flight == 0` and hits backpressure.
  prism::AsyncIoPool tiny_pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
  blk_raw->AttachAsyncIo(&tiny_pool, &blk_dev.Transport());
  fs_raw->AttachAsyncIo(&tiny_pool, &fs_dev.Transport());

  auto setup_queue = [](prism::VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum,
                        uint64_t desc_pa, uint64_t avail_pa, uint64_t used_pa) {
    dev.Write(prism::VirtioMmioDevice::kRegQueueSel, 4U, qidx);
    dev.Write(prism::VirtioMmioDevice::kRegQueueNum, 4U, qnum);
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverHigh, 4U,
              static_cast<uint32_t>(avail_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceHigh, 4U,
              static_cast<uint32_t>(used_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueReady, 4U, 1U);
    dev.Write(prism::VirtioMmioDevice::kRegStatus, 4U, prism::VirtioMmioDevice::kStatusDriverOk);
  };

  constexpr uint64_t kDram = prism::virt_map::kDramBase;
  constexpr uint64_t kBlkDesc = kDram + 0x10000ULL;
  constexpr uint64_t kBlkAvail = kDram + 0x11000ULL;
  constexpr uint64_t kBlkUsed = kDram + 0x12000ULL;
  constexpr uint64_t kFsDesc = kDram + 0x20000ULL;
  constexpr uint64_t kFsAvail = kDram + 0x21000ULL;
  constexpr uint64_t kFsUsed = kDram + 0x22000ULL;
  setup_queue(blk_dev, 0U, 16U, kBlkDesc, kBlkAvail, kBlkUsed);
  setup_queue(fs_dev, prism::VirtioFsBackend::kQueueRequest, 16U, kFsDesc, kFsAvail, kFsUsed);

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  constexpr uint16_t kN = 4U;
  for (uint16_t i = 0U; i < kN; ++i) {
    const uint64_t req_pa = kDram + 0x30000ULL + i * 32ULL;
    const uint64_t data_pa = kDram + 0x34000ULL + i * 512ULL;
    const uint64_t st_pa = kDram + 0x38000ULL + i * 16ULL;
    const BlkReq req{prism::VirtioBlkBackend::kReqIn, 0U, static_cast<uint64_t>(i)};
    std::memcpy(bus.DramHostPtr(req_pa, sizeof(req)), &req, sizeof(req));
    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    const std::array<prism::VirtqDesc, 3> descs = {{
        {req_pa, 16U, prism::VirtioMmioDevice::kDescFlagNext, static_cast<uint16_t>(d0 + 1U)},
        {data_pa, 512U,
         prism::VirtioMmioDevice::kDescFlagNext | prism::VirtioMmioDevice::kDescFlagWrite,
         static_cast<uint16_t>(d0 + 2U)},
        {st_pa, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kBlkDesc + d0 * sizeof(prism::VirtqDesc), sizeof(descs)),
                descs.data(), sizeof(descs));
    std::memcpy(bus.DramHostPtr(kBlkAvail + 4ULL + i * 2ULL, 2U), &d0, 2U);

    const std::string fname = "item.txt";
    prism::fuse::FuseInHeader hdr{};
    hdr.len = static_cast<uint32_t>(sizeof(hdr) + fname.size() + 1U);
    hdr.opcode = prism::fuse::kOpLookup;
    hdr.unique = 10U + i;
    hdr.nodeid = prism::fuse::kRootNodeId;
    const uint64_t in_pa = kDram + 0x40000ULL + i * 256ULL;
    const uint64_t out_pa = kDram + 0x44000ULL + i * 256ULL;
    std::memcpy(bus.DramHostPtr(in_pa, sizeof(hdr)), &hdr, sizeof(hdr));
    std::memcpy(bus.DramHostPtr(in_pa + sizeof(hdr), fname.size() + 1U), fname.c_str(),
                fname.size() + 1U);
    const uint16_t fd0 = static_cast<uint16_t>(i * 2U);
    const std::array<prism::VirtqDesc, 2> fdescs = {{
        {in_pa, hdr.len, prism::VirtioMmioDevice::kDescFlagNext, static_cast<uint16_t>(fd0 + 1U)},
        {out_pa, 256U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kFsDesc + fd0 * sizeof(prism::VirtqDesc), sizeof(fdescs)),
                fdescs.data(), sizeof(fdescs));
    std::memcpy(bus.DramHostPtr(kFsAvail + 4ULL + i * 2ULL, 2U), &fd0, 2U);
  }
  std::memcpy(bus.DramHostPtr(kBlkAvail + 2ULL, 2U), &kN, 2U);
  std::memcpy(bus.DramHostPtr(kFsAvail + 2ULL, 2U), &kN, 2U);

  // Blast Device A (blk) then immediately Device B (fs) onto the 1-slot pool.
  blk_dev.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, 0U);
  fs_dev.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, prism::VirtioFsBackend::kQueueRequest);

  uint16_t blk_used = 0U;
  uint16_t fs_used = 0U;
  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    blk_used = prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kBlkUsed + 2ULL, 2U));
    fs_used = prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kFsUsed + 2ULL, 2U));
    return blk_used == kN && fs_used == kN;
  }));

  EXPECT_EQ(blk_used, kN);
  EXPECT_EQ(fs_used, kN);

  blk_raw->AttachAsyncIo(nullptr, nullptr);
  fs_raw->AttachAsyncIo(nullptr, nullptr);
  tiny_pool.Shutdown();
}

TEST(VirtBoardTest, MountsVirtioGpuAndInputOnlyWhenDisplaySinkProvided) {
  class StubDisplaySink final : public prism::DisplaySink {
   public:
    uint32_t PreferredWidth() const noexcept override { return 800U; }
    uint32_t PreferredHeight() const noexcept override { return 600U; }
    void PresentFrame(uint32_t, uint32_t, uint32_t, std::span<const uint8_t>,
                      const prism::DisplayRect&) override {}
    void BlankDisplay() override { ++blank_calls; }
    void SetKeyboardCallback(InputEventCallback) override {}
    void SetPointerCallback(InputEventCallback) override {}
    void Reset() override {}

    int blank_calls = 0;
  };

  // 1. Default board with no display sink must mount zero GPU/input devices.
  prism::PlatformBoardConfig headless_cfg{};
  headless_cfg.ram_mb = 16;
  headless_cfg.num_cpus = 1U;
  auto headless_res = prism::VirtBoard::Create(headless_cfg);
  ASSERT_TRUE(headless_res.IsOk()) << headless_res.GetStatus().Message();
  EXPECT_EQ(headless_res.Value()->VirtioGpuDev(), nullptr);
  EXPECT_EQ(headless_res.Value()->VirtioKeyboardDev(), nullptr);
  EXPECT_EQ(headless_res.Value()->VirtioTabletDev(), nullptr);

  // 2. PCI board with a `DisplaySink` mounts VirtIO-GPU (`0x1050`) + Keyboard + Tablet (`0x1052`).
  StubDisplaySink sink;
  prism::PlatformBoardConfig pci_cfg{};
  pci_cfg.ram_mb = 16;
  pci_cfg.num_cpus = 1U;
  pci_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::PCI;
  pci_cfg.display_sink = &sink;
  auto pci_res = prism::VirtBoard::Create(pci_cfg);
  ASSERT_TRUE(pci_res.IsOk()) << pci_res.GetStatus().Message();
  prism::VirtBoard& pci_board = *pci_res.Value();

  ASSERT_NE(pci_board.VirtioGpuDev(), nullptr);
  ASSERT_NE(pci_board.VirtioKeyboardDev(), nullptr);
  ASSERT_NE(pci_board.VirtioTabletDev(), nullptr);
  EXPECT_EQ(pci_board.VirtioGpuDev()->DeviceId(), prism::VirtioGpuBackend::kDeviceIdGpu);
  EXPECT_EQ(pci_board.VirtioKeyboardDev()->DeviceId(), prism::VirtioInputBackend::kDeviceIdInput);
  EXPECT_EQ(pci_board.VirtioTabletDev()->DeviceId(), prism::VirtioInputBackend::kDeviceIdInput);
  EXPECT_EQ(pci_board.VirtioKeyboard()->Kind(), prism::VirtioInputKind::KEYBOARD);
  EXPECT_EQ(pci_board.VirtioTablet()->Kind(), prism::VirtioInputKind::TABLET);

  // Verify PCIe ECAM exposes Vendor `0x1AF4` with Device IDs `0x1050` (GPU) and 2x `0x1052`
  // (Input).
  int gpu_pci_count = 0;
  int input_pci_count = 0;
  for (uint32_t dev = 1U; dev < 32U; ++dev) {
    const uint64_t ecam_addr = prism::virt_map::kPcieEcamBase + (static_cast<uint64_t>(dev) << 15U);
    uint64_t vid_did = 0ULL;
    ASSERT_TRUE(pci_board.Bus().ReadPhys(ecam_addr, 4U, vid_did));
    if (static_cast<uint32_t>(vid_did) == 0xFFFFFFFFU) {
      continue;
    }
    const uint16_t vendor = static_cast<uint16_t>(vid_did & 0xFFFFU);
    const uint16_t device = static_cast<uint16_t>((vid_did >> 16U) & 0xFFFFU);
    if (vendor == 0x1AF4U && device == 0x1050U) {
      ++gpu_pci_count;
    } else if (vendor == 0x1AF4U && device == 0x1052U) {
      ++input_pci_count;
    }
  }
  EXPECT_EQ(gpu_pci_count, 1);
  EXPECT_EQ(input_pci_count, 2);

  // `ResetDevices()` must reset VirtIO-GPU and blank the attached `DisplaySink`.
  pci_board.ResetDevices();
  EXPECT_GE(sink.blank_calls, 1);

  // 3. MMIO board with a `DisplaySink` also mounts GPU + Keyboard + Tablet uniformly.
  prism::PlatformBoardConfig mmio_cfg{};
  mmio_cfg.ram_mb = 16;
  mmio_cfg.num_cpus = 1U;
  mmio_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  mmio_cfg.display_sink = &sink;
  auto mmio_res = prism::VirtBoard::Create(mmio_cfg);
  ASSERT_TRUE(mmio_res.IsOk()) << mmio_res.GetStatus().Message();
  EXPECT_NE(mmio_res.Value()->VirtioGpuDev(), nullptr);
  EXPECT_NE(mmio_res.Value()->VirtioKeyboardDev(), nullptr);
  EXPECT_NE(mmio_res.Value()->VirtioTabletDev(), nullptr);
  EXPECT_EQ(mmio_res.Value()->ActiveVirtioSlots().size(), 3U);
}

TEST(VirtBoardTest, MountsVirtioSndOnlyWhenAudioSinkProvided) {
  class StubAudioSink final : public prism::AudioSink {
   public:
    void SetControlCompleteCallback(prism::AudioControlCompleteCallback) override {}
    void SetPcmCompleteCallback(prism::AudioPcmCompleteCallback) override {}
    void Prepare(uint32_t, uint64_t, const prism::AudioStreamParams&) override {}
    void Start(uint32_t, uint64_t) override {}
    void Stop(uint32_t, uint64_t) override {}
    void Release(uint32_t, uint64_t) override {}
    void SubmitPcm(uint32_t, uint64_t, std::vector<uint8_t>) override {}
    void Reset() override { ++reset_calls; }

    int reset_calls = 0;
  };

  // 1. Headless board with no audio sink omits VirtIO-snd completely.
  prism::PlatformBoardConfig headless_cfg{};
  headless_cfg.ram_mb = 16;
  headless_cfg.num_cpus = 1U;
  auto headless_res = prism::VirtBoard::Create(headless_cfg);
  ASSERT_TRUE(headless_res.IsOk()) << headless_res.GetStatus().Message();
  EXPECT_EQ(headless_res.Value()->VirtioSndDev(), nullptr);
  EXPECT_EQ(headless_res.Value()->VirtioSnd(), nullptr);

  // 2. PCI board with an `AudioSink` mounts VirtIO-snd (`0x1AF4:0x1059`, class `0x040100`).
  StubAudioSink sink;
  prism::PlatformBoardConfig pci_cfg{};
  pci_cfg.ram_mb = 16;
  pci_cfg.num_cpus = 1U;
  pci_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::PCI;
  pci_cfg.audio_sink = &sink;
  auto pci_res = prism::VirtBoard::Create(pci_cfg);
  ASSERT_TRUE(pci_res.IsOk()) << pci_res.GetStatus().Message();
  prism::VirtBoard& pci_board = *pci_res.Value();

  ASSERT_NE(pci_board.VirtioSndDev(), nullptr);
  ASSERT_NE(pci_board.VirtioSnd(), nullptr);
  EXPECT_EQ(pci_board.VirtioSndDev()->DeviceId(), prism::VirtioSndBackend::kDeviceIdSnd);

  int snd_pci_count = 0;
  uint32_t snd_class_code = 0U;
  for (uint32_t dev = 1U; dev < 32U; ++dev) {
    const uint64_t ecam_addr = prism::virt_map::kPcieEcamBase + (static_cast<uint64_t>(dev) << 15U);
    uint64_t vid_did = 0ULL;
    ASSERT_TRUE(pci_board.Bus().ReadPhys(ecam_addr, 4U, vid_did));
    if (static_cast<uint32_t>(vid_did) == 0xFFFFFFFFU) {
      continue;
    }
    const uint16_t vendor = static_cast<uint16_t>(vid_did & 0xFFFFU);
    const uint16_t device = static_cast<uint16_t>((vid_did >> 16U) & 0xFFFFU);
    if (vendor == 0x1AF4U && device == 0x1059U) {
      ++snd_pci_count;
      uint64_t rev_class = 0ULL;
      ASSERT_TRUE(pci_board.Bus().ReadPhys(ecam_addr + 8ULL, 4U, rev_class));
      snd_class_code = static_cast<uint32_t>(rev_class >> 8U);
    }
  }
  EXPECT_EQ(snd_pci_count, 1);
  EXPECT_EQ(snd_class_code, 0x040100U);

  // `DrainAsyncIo()` without a reset must be non-destructive; `ResetDevices()`
  // resets the sink exactly once.
  pci_board.DrainAsyncIo();
  EXPECT_EQ(sink.reset_calls, 0);
  pci_board.ResetDevices();
  EXPECT_EQ(sink.reset_calls, 1);
  pci_board.DrainAsyncIo();
  EXPECT_EQ(sink.reset_calls, 1);

  // 3. MMIO board with an `AudioSink` also mounts VirtIO-snd uniformly.
  prism::PlatformBoardConfig mmio_cfg{};
  mmio_cfg.ram_mb = 16;
  mmio_cfg.num_cpus = 1U;
  mmio_cfg.virtio_transport = prism::virt_map::VirtioTransportMode::MMIO;
  mmio_cfg.audio_sink = &sink;
  auto mmio_res = prism::VirtBoard::Create(mmio_cfg);
  ASSERT_TRUE(mmio_res.IsOk()) << mmio_res.GetStatus().Message();
  ASSERT_NE(mmio_res.Value()->VirtioSndDev(), nullptr);
  EXPECT_EQ(mmio_res.Value()->VirtioSndDev()->DeviceId(), prism::VirtioSndBackend::kDeviceIdSnd);
  EXPECT_EQ(mmio_res.Value()->ActiveVirtioSlots().size(), 1U);
}

TEST(VirtBoardTest, MountsPlicAplicAndAplicImsicPerAiaMode) {
  namespace vm = prism::virt_map;

  // 1. Default `AiaMode::NONE` mounts legacy PLIC and exposes no IMSIC target.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.aia_mode = vm::AiaMode::NONE;
    auto res = prism::VirtBoard::Create(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_NE(res.Value()->PlicDev(), nullptr);
    EXPECT_EQ(res.Value()->IrqCtrl().HartImsicTarget(0U), nullptr);
  }

  // 2. `AiaMode::APLIC` mounts M/S APLIC in Direct Delivery mode and routes
  //    delegated UART IRQ 10 to S-mode `SEIP` on hart 0.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.aia_mode = vm::AiaMode::APLIC;
    auto res = prism::VirtBoard::Create(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    prism::VirtBoard& board = *res.Value();

    EXPECT_EQ(board.PlicDev(), nullptr);
    EXPECT_EQ(board.IrqCtrl().HartImsicTarget(0U), nullptr);

    // Enable M-APLIC, delegate source 10 (UART) to child S-APLIC, configure
    // S-APLIC Direct Delivery for level-high source 10 -> hart 0, enable IDC 0.
    ASSERT_TRUE(board.Bus().WritePhys(vm::kAplicMBase + prism::Aplic::kRegDomainCfg, 4U,
                                      prism::Aplic::kDomainCfgIe));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicMBase + prism::Aplic::kRegSourceCfgBase + (vm::kUartIrq - 1U) * 4ULL, 4U,
        prism::Aplic::kSourceCfgDelegate));
    ASSERT_TRUE(board.Bus().WritePhys(vm::kAplicSBase + prism::Aplic::kRegDomainCfg, 4U,
                                      prism::Aplic::kDomainCfgIe));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicSBase + prism::Aplic::kRegSourceCfgBase + (vm::kUartIrq - 1U) * 4ULL, 4U,
        prism::Aplic::kSmLevel1));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicSBase + prism::Aplic::kRegTargetBase + (vm::kUartIrq - 1U) * 4ULL, 4U, 1U));
    ASSERT_TRUE(
        board.Bus().WritePhys(vm::kAplicSBase + prism::Aplic::kRegSetIeNum, 4U, vm::kUartIrq));
    ASSERT_TRUE(board.Bus().WritePhys(
        vm::kAplicSBase + prism::Aplic::kRegIdcBase + prism::Aplic::kIdcDelivery, 4U, 1U));

    // Trigger UART RX IRQ and verify it reaches S-mode `SEIP` via `SyncHartIrqLines`.
    ASSERT_TRUE(board.Bus().WritePhys(vm::kUartBase + 1ULL, 1U, 1U));  // IER.RX_ENABLE
    board.Uart().PushRxByte('A');

    prism::CsrBank csrs(prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value());
    board.SyncHartIrqLines(0U, csrs);
    EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqSeip, 0ULL);

    // Claiming from S-APLIC IDC0 returns source 10.
    uint64_t claimi = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(
        vm::kAplicSBase + prism::Aplic::kRegIdcBase + prism::Aplic::kIdcClaimi, 4U, claimi));
    EXPECT_EQ(claimi >> 16, vm::kUartIrq);
  }

  // 3. `AiaMode::APLIC_IMSIC` mounts M/S APLIC + M/S IMSIC and delivers posted
  //    PCIe MSI-X writes directly into the target hart's S-IMSIC file.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.aia_mode = vm::AiaMode::APLIC_IMSIC;
    auto res = prism::VirtBoard::Create(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    prism::VirtBoard& board = *res.Value();

    EXPECT_EQ(board.PlicDev(), nullptr);
    prism::ImsicCsrTarget* const hart1_imsic = board.IrqCtrl().HartImsicTarget(1U);
    ASSERT_NE(hart1_imsic, nullptr);

    // Enable S-IMSIC delivery and EIID 7 on hart 1.
    hart1_imsic->WriteIndirect(/*is_machine=*/false, prism::Imsic::kSelEiDelivery, 1ULL);
    hart1_imsic->WriteIndirect(/*is_machine=*/false, prism::Imsic::kSelEieBase, 1ULL << 7);

    // Simulate a posted PCIe MSI-X write targeting hart 1's S-IMSIC `seteipnum_le`.
    board.IrqCtrl().WriteMsi(vm::kImsicSBase + vm::kImsicHartStride, 7U);
    EXPECT_TRUE(board.IrqCtrl().SeipPending(1U));
    EXPECT_FALSE(board.IrqCtrl().SeipPending(0U));

    const uint64_t topei = hart1_imsic->ClaimTopei(/*is_machine=*/false);
    EXPECT_EQ(topei, (7ULL << 16) | 7ULL);
    EXPECT_FALSE(board.IrqCtrl().SeipPending(1U));
  }
}

TEST(BoardFactoryTest, CreatesVirtAndSifiveUAndRejectsInvalidOptions) {
  // 0. Default CPU counts per `(GuestArch, BoardKind)`.
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::RISCV64, prism::BoardKind::VIRT), 1U);
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::RISCV64, prism::BoardKind::SIFIVE_U),
            2U);
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::AARCH64, prism::BoardKind::VIRT), 1U);

  // 1. `CreateBoard(BoardKind::VIRT)` produces a homogeneous `virt` board.
  {
    prism::PlatformBoardConfig cfg{};
    cfg.arch = prism::GuestArch::RISCV64;
    cfg.kind = prism::BoardKind::VIRT;
    cfg.ram_mb = 16;
    cfg.num_cpus = 2U;
    cfg.isa_str = "rv64gc_zicntr_sstc";
    auto res = prism::CreateBoard(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    const prism::PlatformBoard& board = *res.Value();
    EXPECT_EQ(board.Arch(), prism::GuestArch::RISCV64);
    EXPECT_EQ(board.Kind(), prism::BoardKind::VIRT);
    EXPECT_EQ(board.Name(), "virt");
    EXPECT_EQ(board.CpuCount(), 2U);
    EXPECT_EQ(board.PrimaryAppCpuId(), 0U);
    EXPECT_EQ(board.CpuIsaProfile(0U), 0U);
    EXPECT_EQ(board.CpuIsaProfile(1U), 0U);
    const auto& virt_board = static_cast<const prism::VirtBoard&>(board);
    EXPECT_TRUE(virt_board.HartIsa(0U).HasSupervisor());
    EXPECT_EQ(virt_board.HartIsa(0U).MaxSatpMode(), 10U);
    EXPECT_NE(board.PrimaryConsole(), nullptr);
  }

  // 2. `CreateBoard(BoardKind::SIFIVE_U)` produces a heterogeneous FU540 board
  //    with E51 Hart 0 (M-only, no F/D, `satp` capped at 0) and U54 Harts 1..2
  //    (Sv39 ceiling = 8, `isa_profile = 1`), plus working GPIO reset/poweroff.
  {
    int reset_count = 0;
    int poweroff_code = -1;
    std::string uart_out;

    prism::PlatformBoardConfig cfg{};
    cfg.arch = prism::GuestArch::RISCV64;
    cfg.kind = prism::BoardKind::SIFIVE_U;
    cfg.ram_mb = 16;
    cfg.num_cpus = 3U;
    cfg.isa_str = "rv64gc_zicntr_sstc";
    cfg.uart_tx_callback = [&](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };
    cfg.on_reset = [&]() { ++reset_count; };
    cfg.on_poweroff = [&](int code) { poweroff_code = code; };

    auto res = prism::CreateBoard(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    prism::PlatformBoard& board = *res.Value();

    EXPECT_EQ(board.Arch(), prism::GuestArch::RISCV64);
    EXPECT_EQ(board.Kind(), prism::BoardKind::SIFIVE_U);
    EXPECT_EQ(board.Name(), "sifive_u");
    EXPECT_EQ(board.CpuCount(), 3U);
    EXPECT_EQ(board.PrimaryAppCpuId(), 1U);
    EXPECT_EQ(board.DefaultBootCmdline(), "console=ttySIF0 earlycon=sbi");
    EXPECT_NE(board.PrimaryConsole(), nullptr);

    // Heterogeneous ISA profiles: Hart 0 = E51, Harts 1..2 = U54.
    EXPECT_EQ(board.CpuIsaProfile(0U), 0U);
    EXPECT_EQ(board.CpuIsaProfile(1U), 1U);
    EXPECT_EQ(board.CpuIsaProfile(2U), 1U);
    const auto& fu540 = static_cast<const prism::SifiveUBoard&>(board);
    EXPECT_FALSE(fu540.HartIsa(0U).HasSupervisor());
    EXPECT_FALSE(fu540.HartIsa(0U).Has(prism::IsaExt::F));
    EXPECT_EQ(fu540.HartIsa(0U).MaxSatpMode(), 0U);
    EXPECT_TRUE(fu540.HartIsa(1U).HasSupervisor());
    EXPECT_TRUE(fu540.HartIsa(1U).Has(prism::IsaExt::D));
    EXPECT_EQ(fu540.HartIsa(1U).MaxSatpMode(), 8U);  // Sv39 cap.

    // Verify MMIO routing to SiFive UART0, CCache, PRCI, and GPIO pin 10/11.
    namespace sm = prism::sifive_u_map;
    ASSERT_TRUE(board.Bus().WritePhys(sm::kUart0Base + prism::SifiveUart::kRegTxData, 4U, 'U'));
    EXPECT_EQ(uart_out, "U");

    uint64_t ccache_cfg = 0ULL;
    ASSERT_TRUE(
        board.Bus().ReadPhys(sm::kCCacheBase + prism::SifiveCCache::kRegConfig, 4U, ccache_cfg));
    EXPECT_EQ(ccache_cfg, prism::SifiveCCache::kConfigValue);

    // Driving GPIO pin 10 LOW fires warm reset; pin 11 LOW fires poweroff(0).
    const uint32_t pin10 = 1U << sm::kGpioResetPin;
    const uint32_t pin11 = 1U << sm::kGpioPoweroffPin;
    ASSERT_TRUE(
        board.Bus().WritePhys(sm::kGpioBase + prism::SifiveGpio::kRegOutputEn, 4U, pin10 | pin11));
    EXPECT_EQ(reset_count, 0);
    EXPECT_EQ(poweroff_code, -1);

    ASSERT_TRUE(board.Bus().WritePhys(sm::kGpioBase + prism::SifiveGpio::kRegOutputVal, 4U, pin11));
    EXPECT_EQ(reset_count, 1);
    EXPECT_EQ(poweroff_code, -1);

    ASSERT_TRUE(board.Bus().WritePhys(sm::kGpioBase + prism::SifiveGpio::kRegOutputVal, 4U, pin10));
    EXPECT_EQ(poweroff_code, 0);

    // Heterogeneous GDB adapter: enumerates U54 CPU 1 CSRs and returns 0 on
    // E51 CPU 0 FPR/S-mode reads while rejecting writes to E51-unimplemented regs.
    std::vector<std::unique_ptr<prism::CpuContext>> harts;
    for (uint32_t h = 0U; h < board.CpuCount(); ++h) {
      harts.push_back(MakeTestCpuContext(board, h, /*smp_mode=*/true));
    }
    prism::MachineGdbAdapter gdb_adapter(harts, nullptr, nullptr, board.PrimaryAppCpuId());
    std::vector<uint8_t> reg_bytes;
    EXPECT_TRUE(gdb_adapter.ReadReg(/*cpu_id=*/0U, prism::kGdbRegFprBase, reg_bytes));
    EXPECT_EQ(reg_bytes, std::vector<uint8_t>(8U, 0U));
    EXPECT_FALSE(gdb_adapter.WriteReg(/*cpu_id=*/0U, prism::kGdbRegFprBase, reg_bytes));
    EXPECT_TRUE(
        gdb_adapter.ReadReg(/*cpu_id=*/0U, prism::kGdbRegCsrBase + prism::csr::kSatp, reg_bytes));
    EXPECT_EQ(reg_bytes, std::vector<uint8_t>(8U, 0U));
    EXPECT_FALSE(
        gdb_adapter.WriteReg(/*cpu_id=*/0U, prism::kGdbRegCsrBase + prism::csr::kSatp, reg_bytes));
  }

  // 3. `ValidateBoardConfig` accepts `--drive`/`--net` on `sifive_u` (wired to
  //    QSPI2 SD card and Cadence GEM), while rejecting invalid CPU counts and
  //    `virt`-only flags (`--aia`, `--vnc`, `--share`, `--audio`,
  //    `--console virtio`, explicit `--virtio-transport`).
  {
    prism::MachineConfig base{};
    base.platform.board_kind = prism::BoardKind::SIFIVE_U;
    base.platform.num_cpus = 2U;
    EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

    auto with_disk_and_net = base;
    with_disk_and_net.boot.disk_path = "disk.img";
    with_disk_and_net.platform.net_mode = prism::MachineConfig::NetMode::USER;
    EXPECT_TRUE(prism::ValidateBoardConfig(with_disk_and_net).IsOk());

    auto expect_invalid = [](const prism::MachineConfig& bad) {
      const prism::Status st = prism::ValidateBoardConfig(bad);
      EXPECT_FALSE(st.IsOk());
      EXPECT_EQ(st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
    };

    auto bad_smp1 = base;
    bad_smp1.platform.num_cpus = 1U;
    expect_invalid(bad_smp1);

    auto bad_smp6 = base;
    bad_smp6.platform.num_cpus = 6U;
    expect_invalid(bad_smp6);

    auto bad_aia = base;
    bad_aia.platform.aia_mode = prism::AiaMode::APLIC;
    expect_invalid(bad_aia);

    auto bad_vnc = base;
    bad_vnc.platform.vnc = prism::VncConfig{.port = 5900U};
    expect_invalid(bad_vnc);

    auto bad_audio = base;
    bad_audio.platform.audio = prism::AudioConfig{.kind = prism::AudioBackendKind::NULL_SINK};
    expect_invalid(bad_audio);

    auto bad_con = base;
    bad_con.platform.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
    expect_invalid(bad_con);

    auto bad_vt = base;
    bad_vt.platform.virtio_transport = prism::VirtioTransportMode::PCI;
    expect_invalid(bad_vt);
  }

  // 4. Multi-arch `(GuestArch, BoardKind)` routing for `AARCH64`:
  //    `(AARCH64, VIRT)` succeeds and builds `ArmVirtBoard`, while
  //    `(AARCH64, SIFIVE_U)` returns `INVALID_ARGUMENT` in both helpers.
  {
    prism::MachineConfig arm_virt{};
    arm_virt.platform.arch = prism::GuestArch::AARCH64;
    arm_virt.platform.board_kind = prism::BoardKind::VIRT;
    arm_virt.platform.num_cpus = 2U;
    EXPECT_TRUE(prism::ValidateBoardConfig(arm_virt).IsOk());

    prism::PlatformBoardConfig bcfg_virt{};
    bcfg_virt.arch = prism::GuestArch::AARCH64;
    bcfg_virt.kind = prism::BoardKind::VIRT;
    bcfg_virt.ram_mb = 32U;
    bcfg_virt.num_cpus = 2U;
    auto res_virt = prism::CreateBoard(bcfg_virt);
    ASSERT_TRUE(res_virt.IsOk());
    EXPECT_EQ(res_virt.Value()->Arch(), prism::GuestArch::AARCH64);
    EXPECT_EQ(res_virt.Value()->Kind(), prism::BoardKind::VIRT);
    EXPECT_EQ(res_virt.Value()->CpuCount(), 2U);

    prism::MachineConfig arm_fu540{};
    arm_fu540.platform.arch = prism::GuestArch::AARCH64;
    arm_fu540.platform.board_kind = prism::BoardKind::SIFIVE_U;
    arm_fu540.platform.num_cpus = 2U;
    const prism::Status st_fu540 = prism::ValidateBoardConfig(arm_fu540);
    EXPECT_FALSE(st_fu540.IsOk());
    EXPECT_EQ(st_fu540.Code(), prism::ErrorCode::INVALID_ARGUMENT);

    prism::PlatformBoardConfig bcfg_fu540{};
    bcfg_fu540.arch = prism::GuestArch::AARCH64;
    bcfg_fu540.kind = prism::BoardKind::SIFIVE_U;
    bcfg_fu540.num_cpus = 2U;
    auto res_fu540 = prism::CreateBoard(bcfg_fu540);
    EXPECT_FALSE(res_fu540.IsOk());
    EXPECT_EQ(res_fu540.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
}

TEST(MachineComponentsTest, X86Q35BoardDefaultsValidationAndBootArgs) {
  // 1. `BoardKind::Q35` identity and per-arch CLI defaults.
  EXPECT_EQ(prism::BoardKindName(prism::BoardKind::Q35), "q35");
  EXPECT_EQ(prism::ParseBoardKind("q35"), prism::BoardKind::Q35);
  EXPECT_EQ(prism::DefaultBoardKindForArch(prism::GuestArch::X86_64), prism::BoardKind::Q35);
  EXPECT_EQ(prism::DefaultBoardKindForArch(prism::GuestArch::RISCV64), prism::BoardKind::VIRT);
  EXPECT_EQ(prism::DefaultBoardKindForArch(prism::GuestArch::AARCH64), prism::BoardKind::VIRT);
  EXPECT_EQ(prism::DefaultIsaForArch(prism::GuestArch::RISCV64), prism::kDefaultRiscv64Isa);
  EXPECT_TRUE(prism::DefaultIsaForArch(prism::GuestArch::AARCH64).empty());
  EXPECT_TRUE(prism::DefaultIsaForArch(prism::GuestArch::X86_64).empty());
  EXPECT_EQ(prism::DefaultCpuCountForBoard(prism::GuestArch::X86_64, prism::BoardKind::Q35), 1U);

  // 2. Valid `X86_64 + Q35` configs (`jit` and `ir-interp`, SMP `1..kMaxCpus`,
  //    default or explicit PCI VirtIO).
  prism::MachineConfig base{};
  base.platform.arch = prism::GuestArch::X86_64;
  base.platform.board_kind = prism::BoardKind::Q35;
  base.platform.isa_str.clear();
  base.platform.num_cpus = 1U;
  base.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  EXPECT_TRUE(prism::ValidateBoardConfig(base).IsOk());

  auto valid_ir = base;
  valid_ir.platform.exec_mode = prism::MachineConfig::ExecMode::IR_INTERP;
  valid_ir.platform.num_cpus = prism::kMaxCpus;
  valid_ir.platform.virtio_transport = prism::VirtioTransportMode::PCI;
  EXPECT_TRUE(prism::ValidateBoardConfig(valid_ir).IsOk());

  // 3. Disallowed arch/board pairs and feature flags.
  auto expect_invalid = [](const prism::MachineConfig& bad) {
    const prism::Status st = prism::ValidateBoardConfig(bad);
    EXPECT_FALSE(st.IsOk());
    EXPECT_EQ(st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
  };

  auto x86_virt = base;
  x86_virt.platform.board_kind = prism::BoardKind::VIRT;
  expect_invalid(x86_virt);

  auto x86_fu540 = base;
  x86_fu540.platform.board_kind = prism::BoardKind::SIFIVE_U;
  expect_invalid(x86_fu540);

  auto rv_q35 = base;
  rv_q35.platform.arch = prism::GuestArch::RISCV64;
  expect_invalid(rv_q35);

  auto arm_q35 = base;
  arm_q35.platform.arch = prism::GuestArch::AARCH64;
  expect_invalid(arm_q35);

  auto bad_smp0 = base;
  bad_smp0.platform.num_cpus = 0U;
  expect_invalid(bad_smp0);

  auto bad_smp_hi = base;
  bad_smp_hi.platform.num_cpus = prism::kMaxCpus + 1U;
  expect_invalid(bad_smp_hi);

  auto with_bios = base;
  with_bios.boot.bios_path = "bios.bin";
  expect_invalid(with_bios);

  auto with_aia_aplic = base;
  with_aia_aplic.platform.aia_mode = prism::AiaMode::APLIC;
  expect_invalid(with_aia_aplic);

  auto with_aia_imsic = base;
  with_aia_imsic.platform.aia_mode = prism::AiaMode::APLIC_IMSIC;
  expect_invalid(with_aia_imsic);

  auto with_mmio = base;
  with_mmio.platform.virtio_transport = prism::VirtioTransportMode::MMIO;
  expect_invalid(with_mmio);

  auto with_hvf = base;
  with_hvf.platform.exec_mode = prism::MachineConfig::ExecMode::HVF;
  expect_invalid(with_hvf);

  auto with_kvm = base;
  with_kvm.platform.exec_mode = prism::MachineConfig::ExecMode::KVM;
  expect_invalid(with_kvm);

  // 4. `CreateBoard` instantiates `X86Q35Board` for `X86_64 + Q35` and returns
  //    `INVALID_ARGUMENT` for mismatched `(arch, kind)` pairs.
  prism::PlatformBoardConfig bcfg{};
  bcfg.arch = prism::GuestArch::X86_64;
  bcfg.kind = prism::BoardKind::Q35;
  bcfg.ram_mb = 4U;
  bcfg.num_cpus = 1U;
  auto q35_res = prism::CreateBoard(bcfg);
  ASSERT_TRUE(q35_res.IsOk()) << q35_res.GetStatus().Message();
  EXPECT_EQ(q35_res.Value()->Arch(), prism::GuestArch::X86_64);
  EXPECT_EQ(q35_res.Value()->Kind(), prism::BoardKind::Q35);
  EXPECT_EQ(q35_res.Value()->Name(), "q35");
  EXPECT_NE(q35_res.Value()->PrimaryConsole(), nullptr);

  auto expect_create_invalid = [](prism::GuestArch arch, prism::BoardKind kind) {
    prism::PlatformBoardConfig cfg{};
    cfg.arch = arch;
    cfg.kind = kind;
    cfg.num_cpus = 1U;
    auto res = prism::CreateBoard(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  };
  expect_create_invalid(prism::GuestArch::X86_64, prism::BoardKind::VIRT);
  expect_create_invalid(prism::GuestArch::X86_64, prism::BoardKind::SIFIVE_U);
  expect_create_invalid(prism::GuestArch::RISCV64, prism::BoardKind::Q35);
  expect_create_invalid(prism::GuestArch::AARCH64, prism::BoardKind::Q35);

  // 5. Arch-neutral `arch_boot_args` defaults to all zeros and carries 4
  //    independent 64-bit handoff values.
  const prism::PlatformBootInfo default_plat_boot{};
  EXPECT_EQ(default_plat_boot.arch_boot_args, (std::array<uint64_t, 4>{0ULL, 0ULL, 0ULL, 0ULL}));

  prism::CpuBootParams cpu_boot{};
  EXPECT_EQ(cpu_boot.arch_boot_args, (std::array<uint64_t, 4>{0ULL, 0ULL, 0ULL, 0ULL}));
  cpu_boot.arch_boot_args = {
      0x0001'0000ULL,
      0x0002'0000ULL,
      0x0003'0000ULL,
      0xDEAD'BEEF'CAFE'BABEULL,
  };
  EXPECT_EQ(cpu_boot.arch_boot_args[0], 0x0001'0000ULL);
  EXPECT_EQ(cpu_boot.arch_boot_args[1], 0x0002'0000ULL);
  EXPECT_EQ(cpu_boot.arch_boot_args[2], 0x0003'0000ULL);
  EXPECT_EQ(cpu_boot.arch_boot_args[3], 0xDEAD'BEEF'CAFE'BABEULL);
}

TEST(MachineComponentsTest, BoardDescriptorLookupAndValidationRules) {
  using ExecMode = prism::MachineConfig::ExecMode;
  using Transport = prism::VirtioTransportMode;

  // 1. Valid `(GuestArch, BoardKind)` descriptors exist with non-null
  //    board-owned validation and factory hooks.
  const prism::BoardDescriptor* rv_virt =
      prism::FindBoardDescriptor(prism::GuestArch::RISCV64, prism::BoardKind::VIRT);
  ASSERT_NE(rv_virt, nullptr);
  EXPECT_EQ(rv_virt->name, "virt");
  EXPECT_EQ(rv_virt->default_cpus, 1U);
  EXPECT_TRUE(rv_virt->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(rv_virt->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_FALSE(rv_virt->SupportsExecMode(ExecMode::HVF));
  EXPECT_FALSE(rv_virt->SupportsExecMode(ExecMode::KVM));
  EXPECT_TRUE(rv_virt->SupportsVirtio());
  EXPECT_TRUE(rv_virt->SupportsVirtioTransport(Transport::PCI));
  EXPECT_TRUE(rv_virt->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(rv_virt->validate_fn, nullptr);
  EXPECT_NE(rv_virt->create_fn, nullptr);

  const prism::BoardDescriptor* rv_fu540 =
      prism::FindBoardDescriptor(prism::GuestArch::RISCV64, prism::BoardKind::SIFIVE_U);
  ASSERT_NE(rv_fu540, nullptr);
  EXPECT_EQ(rv_fu540->name, "sifive_u");
  EXPECT_EQ(rv_fu540->min_cpus, 2U);
  EXPECT_EQ(rv_fu540->max_cpus, 5U);
  EXPECT_EQ(rv_fu540->default_cpus, 2U);
  EXPECT_TRUE(rv_fu540->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(rv_fu540->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_FALSE(rv_fu540->SupportsExecMode(ExecMode::HVF));
  EXPECT_FALSE(rv_fu540->SupportsVirtio());
  EXPECT_FALSE(rv_fu540->SupportsVirtioTransport(Transport::PCI));
  EXPECT_FALSE(rv_fu540->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(rv_fu540->validate_fn, nullptr);
  EXPECT_NE(rv_fu540->create_fn, nullptr);

  const prism::BoardDescriptor* arm_virt =
      prism::FindBoardDescriptor(prism::GuestArch::AARCH64, prism::BoardKind::VIRT);
  ASSERT_NE(arm_virt, nullptr);
  EXPECT_EQ(arm_virt->name, "virt");
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::HVF));
  EXPECT_TRUE(arm_virt->SupportsExecMode(ExecMode::KVM));
  EXPECT_TRUE(arm_virt->SupportsVirtio());
  EXPECT_TRUE(arm_virt->SupportsVirtioTransport(Transport::PCI));
  EXPECT_TRUE(arm_virt->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(arm_virt->validate_fn, nullptr);
  EXPECT_NE(arm_virt->create_fn, nullptr);

  const prism::BoardDescriptor* x86_q35 =
      prism::FindBoardDescriptor(prism::GuestArch::X86_64, prism::BoardKind::Q35);
  ASSERT_NE(x86_q35, nullptr);
  EXPECT_EQ(x86_q35->name, "q35");
  EXPECT_TRUE(x86_q35->SupportsExecMode(ExecMode::JIT));
  EXPECT_TRUE(x86_q35->SupportsExecMode(ExecMode::IR_INTERP));
  EXPECT_FALSE(x86_q35->SupportsExecMode(ExecMode::HVF));
  EXPECT_FALSE(x86_q35->SupportsExecMode(ExecMode::KVM));
  EXPECT_TRUE(x86_q35->SupportsVirtio());
  EXPECT_TRUE(x86_q35->SupportsVirtioTransport(Transport::PCI));
  EXPECT_FALSE(x86_q35->SupportsVirtioTransport(Transport::MMIO));
  EXPECT_NE(x86_q35->validate_fn, nullptr);
  EXPECT_NE(x86_q35->create_fn, nullptr);

  // Invalid pairs return `nullptr`.
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::X86_64, prism::BoardKind::VIRT), nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::AARCH64, prism::BoardKind::Q35), nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::RISCV64, prism::BoardKind::Q35), nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::X86_64, prism::BoardKind::SIFIVE_U),
            nullptr);
  EXPECT_EQ(prism::FindBoardDescriptor(prism::GuestArch::AARCH64, prism::BoardKind::SIFIVE_U),
            nullptr);

  // 2. Board-owned validators reject board-incompatible options (`--htif`,
  //    `--bios`, `--dtb-dump`, `--aia`).
  auto expect_invalid = [](const prism::MachineConfig& cfg) {
    const prism::Status st = prism::ValidateBoardConfig(cfg);
    EXPECT_FALSE(st.IsOk());
    EXPECT_EQ(st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
  };

  prism::MachineConfig arm_htif{};
  arm_htif.platform.arch = prism::GuestArch::AARCH64;
  arm_htif.platform.board_kind = prism::BoardKind::VIRT;
  arm_htif.runtime.enable_htif = true;
  expect_invalid(arm_htif);

  prism::MachineConfig x86_htif{};
  x86_htif.platform.arch = prism::GuestArch::X86_64;
  x86_htif.platform.board_kind = prism::BoardKind::Q35;
  x86_htif.runtime.enable_htif = true;
  expect_invalid(x86_htif);

  prism::MachineConfig x86_dtb{};
  x86_dtb.platform.arch = prism::GuestArch::X86_64;
  x86_dtb.platform.board_kind = prism::BoardKind::Q35;
  x86_dtb.boot.dtb_dump_path = "/tmp/q35.dtb";
  expect_invalid(x86_dtb);

  prism::MachineConfig x86_mmio{};
  x86_mmio.platform.arch = prism::GuestArch::X86_64;
  x86_mmio.platform.board_kind = prism::BoardKind::Q35;
  x86_mmio.platform.virtio_transport = Transport::MMIO;
  expect_invalid(x86_mmio);

  // 3. `sifive_u` rejects explicit `virtio_transport`, `ConsoleMode::VIRTIO`,
  //    `vnc`, `shares`, `audio`, and `aia`, while allowing `AUTO`/`UART` and `std::nullopt`.
  prism::MachineConfig fu_base{};
  fu_base.platform.arch = prism::GuestArch::RISCV64;
  fu_base.platform.board_kind = prism::BoardKind::SIFIVE_U;
  fu_base.platform.num_cpus = 2U;
  fu_base.platform.console_mode = prism::MachineConfig::ConsoleMode::AUTO;
  EXPECT_TRUE(prism::ValidateBoardConfig(fu_base).IsOk());

  auto fu_uart = fu_base;
  fu_uart.platform.console_mode = prism::MachineConfig::ConsoleMode::UART;
  EXPECT_TRUE(prism::ValidateBoardConfig(fu_uart).IsOk());

  auto fu_vt_pci = fu_base;
  fu_vt_pci.platform.virtio_transport = Transport::PCI;
  expect_invalid(fu_vt_pci);

  auto fu_con_virtio = fu_base;
  fu_con_virtio.platform.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
  expect_invalid(fu_con_virtio);

  auto fu_share = fu_base;
  fu_share.platform.shares.push_back(prism::ShareConfig{.host_path = "/tmp", .tag = "host"});
  expect_invalid(fu_share);

  auto fu_aia = fu_base;
  fu_aia.platform.aia_mode = prism::AiaMode::APLIC;
  expect_invalid(fu_aia);

  // 4. `EffectiveVirtioTransport()` and `EffectiveVirtioFsDaxMb()` single-point defaults.
  prism::MachineConfig jit_cfg{};
  jit_cfg.platform.arch = prism::GuestArch::AARCH64;
  jit_cfg.platform.board_kind = prism::BoardKind::VIRT;
  jit_cfg.platform.exec_mode = ExecMode::JIT;
  EXPECT_EQ(jit_cfg.platform.EffectiveVirtioTransport(), Transport::PCI);
  EXPECT_EQ(jit_cfg.platform.EffectiveVirtioFsDaxMb(), prism::kVirtioFsDefaultDaxMb);

  jit_cfg.platform.virtio_transport = Transport::MMIO;
  EXPECT_EQ(jit_cfg.platform.EffectiveVirtioTransport(), Transport::MMIO);

  for (auto accel_mode : {ExecMode::HVF, ExecMode::KVM}) {
    prism::MachineConfig accel_cfg{};
    accel_cfg.platform.arch = prism::GuestArch::AARCH64;
    accel_cfg.platform.board_kind = prism::BoardKind::VIRT;
    accel_cfg.platform.exec_mode = accel_mode;
    EXPECT_FALSE(accel_cfg.platform.virtio_fs_dax_mb.has_value());
    EXPECT_EQ(accel_cfg.platform.EffectiveVirtioFsDaxMb(), 0U);
    EXPECT_TRUE(prism::ValidateBoardConfig(accel_cfg).IsOk());

    accel_cfg.platform.virtio_fs_dax_mb = 64U;
    EXPECT_EQ(accel_cfg.platform.EffectiveVirtioFsDaxMb(), 64U);
    expect_invalid(accel_cfg);

    accel_cfg.platform.virtio_fs_dax_mb = 0U;
    EXPECT_TRUE(prism::ValidateBoardConfig(accel_cfg).IsOk());
  }
}

TEST(MachineComponentsTest, ComputeDramBytesBoundsAndOverflow) {
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;

  auto ok_res = prism::ComputeDramBytes(16U, 64ULL * kMiB, "TestBoard");
  ASSERT_TRUE(ok_res.IsOk()) << ok_res.GetStatus().Message();
  EXPECT_EQ(ok_res.Value(), 16ULL * kMiB);

  auto exact_res = prism::ComputeDramBytes(64U, 64ULL * kMiB, "TestBoard");
  ASSERT_TRUE(exact_res.IsOk()) << exact_res.GetStatus().Message();
  EXPECT_EQ(exact_res.Value(), 64ULL * kMiB);

  auto zero_res = prism::ComputeDramBytes(0U, 64ULL * kMiB, "TestBoard");
  ASSERT_FALSE(zero_res.IsOk());
  EXPECT_EQ(zero_res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);

  auto over_max_res = prism::ComputeDramBytes(65U, 64ULL * kMiB, "TestBoard");
  ASSERT_FALSE(over_max_res.IsOk());
  EXPECT_EQ(over_max_res.GetStatus().Code(), prism::ErrorCode::OUT_OF_RANGE);

  auto overflow_res =
      prism::ComputeDramBytes(std::numeric_limits<size_t>::max(), ~uint64_t{0}, "TestBoard");
  ASSERT_FALSE(overflow_res.IsOk());
  EXPECT_EQ(overflow_res.GetStatus().Code(), prism::ErrorCode::OVERFLOW_ERROR);
}

TEST(MachineComponentsTest, HostIoSessionLifecycleAndIdempotentStop) {
  prism::HostIoSession session(/*enable_stdin=*/false);
  ASSERT_NE(session.Console(), nullptr);
  EXPECT_EQ(session.IoLoop(), nullptr);
  EXPECT_EQ(session.UserNet(), nullptr);
  EXPECT_EQ(session.Vnc(), nullptr);
  EXPECT_EQ(session.Audio(), nullptr);
  EXPECT_TRUE(session.BoundHostFwdPorts().empty());
  EXPECT_EQ(session.VncBoundPort(), 0U);

  const prism::Status loop_st = session.CreateEventLoop();
  ASSERT_TRUE(loop_st.IsOk()) << loop_st.Message();
  ASSERT_NE(session.IoLoop(), nullptr);
  ASSERT_TRUE(session.IoLoop()->Start().IsOk());

  // Verify strict teardown ordering: `ShutdownAsyncIo()` -> `DetachEventLoop()`
  // (while `io_loop` is still running) -> `io_loop->Stop()` -> `DrainAsyncIo()`.
  class RecordingBoard final : public prism::PlatformBoard {
   public:
    explicit RecordingBoard(prism::AddressSpace bus, prism::IoEventLoop& loop)
        : bus_(std::move(bus)), loop_(loop) {}

    prism::GuestArch Arch() const noexcept override { return prism::GuestArch::RISCV64; }
    prism::BoardKind Kind() const noexcept override { return prism::BoardKind::VIRT; }
    std::string_view Name() const noexcept override { return "recording"; }
    uint32_t CpuCount() const noexcept override { return 1U; }
    uint8_t CpuIsaProfile(uint32_t) const noexcept override { return 0U; }
    uint32_t PrimaryAppCpuId() const noexcept override { return 0U; }
    std::string_view DefaultBootCmdline() const noexcept override { return ""; }
    prism::AddressSpace& Bus() noexcept override { return bus_; }
    const prism::AddressSpace& Bus() const noexcept override { return bus_; }
    prism::ConsoleDevice* PrimaryConsole() noexcept override { return nullptr; }
    const prism::ConsoleDevice* PrimaryConsole() const noexcept override { return nullptr; }
    std::unique_ptr<prism::ArchCpu> CreateArchCpu(uint32_t, prism::SoftTlb&,
                                                  std::function<void(uint64_t)>, bool) override {
      return nullptr;
    }
    void SyncCpuIrqLines(uint32_t, prism::ArchCpu&) const noexcept override {}
    uint64_t TimerNow() const noexcept override { return 0ULL; }
    uint64_t TimerFreqHz() const noexcept override { return 1ULL; }
    bool TimerIsWallClock() const noexcept override { return false; }
    void AdvanceTimerTicks(uint64_t) noexcept override {}
    void AdvanceTimerTo(uint64_t) noexcept override {}
    bool CpuTimerCompare(uint32_t, uint64_t&) const noexcept override { return false; }
    bool HasPendingWfiIrq(uint32_t, uint64_t, uint64_t) const noexcept override { return false; }
    void DetachEventLoop() override {
      events.push_back(loop_.IsRunning() ? "detach_running" : "detach_stopped");
    }
    void ResetDevices() override {}
    void DrainAsyncIo() override {
      events.push_back(loop_.IsRunning() ? "drain_running" : "drain_stopped");
    }
    void ShutdownAsyncIo() override {
      events.push_back(loop_.IsRunning() ? "shutdown_running" : "shutdown_stopped");
    }
    prism::Status ReloadBootImages() override { return prism::Status::Ok(); }
    const prism::PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

    std::vector<std::string> events;

   private:
    prism::AddressSpace bus_;
    prism::IoEventLoop& loop_;
    prism::PlatformBootInfo boot_info_{};
  };

  auto bus_res = prism::AddressSpace::Create(prism::virt_map::kDramBase, 4096U);
  ASSERT_TRUE(bus_res.IsOk()) << bus_res.GetStatus().Message();
  RecordingBoard board(std::move(bus_res).Value(), *session.IoLoop());

  session.DetachAndStop(&board, /*gdb=*/nullptr, /*drain_async_io=*/true,
                        /*shutdown_async_io=*/true);
  EXPECT_FALSE(session.IoLoop()->IsRunning());
  EXPECT_EQ(board.events,
            (std::vector<std::string>{"shutdown_running", "detach_running", "drain_stopped"}));

  // Repeated `DetachAndStop()` calls (plus destructor teardown) must be safe
  // and deadlock-free even without an attached board or GDB controller.
  session.DetachAndStop(/*board=*/nullptr, /*gdb=*/nullptr, /*drain_async_io=*/false,
                        /*shutdown_async_io=*/false);
  session.DetachAndStop(/*board=*/nullptr, /*gdb=*/nullptr, /*drain_async_io=*/true,
                        /*shutdown_async_io=*/true);
}

}  // namespace
