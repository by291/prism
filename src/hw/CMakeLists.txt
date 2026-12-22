# =============================================================================
# src/hw/CMakeLists.txt — Layer 2 Emulated Hardware Peripherals & Buses
# =============================================================================
#
# Builds `prism_hw`, grouped by hardware family:
#   - `intc/`:   CLINT, PLIC, APLIC, IMSIC, and composite AIA controller.
#   - `pci/`:    PCIe ECAM host bridge, Type 0 config space, BAR & MSI-X router.
#   - `virtio/`: VirtIO transports (PCI/MMIO), async I/O pool, and 8 backends.
#   - `sifive/`: SiFive FU540 SoC peripherals, SPI NOR/SD, and Cadence GEM.
#   - `misc/`:   NS16550A UART and Goldfish RTC.
# =============================================================================

add_library(prism_hw STATIC
  # Interrupt controllers & core timers.
  intc/aia_controller.cpp
  intc/aplic.cpp
  intc/clint.cpp
  intc/gicv3.cpp
  intc/gicv3_its.cpp
  intc/imsic.cpp
  intc/plic.cpp
  intc/x86_apic.cpp

  # PCIe ECAM host bridge & Type 0 device infrastructure.
  pci/pci_device.cpp
  pci/pci_host.cpp

  # VirtIO transports, async I/O worker pool, and device backends.
  virtio/async_io_pool.cpp
  virtio/virtio_async_dispatcher.cpp
  virtio/virtio_blk.cpp
  virtio/virtio_console.cpp
  virtio/virtio_fs.cpp
  virtio/virtio_gpu.cpp
  virtio/virtio_input.cpp
  virtio/virtio_mmio.cpp
  virtio/virtio_net.cpp
  virtio/virtio_pci.cpp
  virtio/virtio_rng.cpp
  virtio/virtio_snd.cpp
  virtio/virtio_transport.cpp

  # SiFive FU540 SoC peripherals, SPI storage slaves, and Cadence GEM Ethernet.
  sifive/cadence_gem.cpp
  sifive/sd_spi_card.cpp
  sifive/sifive_ccache.cpp
  sifive/sifive_gpio.cpp
  sifive/sifive_lim_sram.cpp
  sifive/sifive_otp.cpp
  sifive/sifive_pdma.cpp
  sifive/sifive_prci.cpp
  sifive/sifive_pwm.cpp
  sifive/sifive_qspi.cpp
  sifive/sifive_test.cpp
  sifive/sifive_uart.cpp
  sifive/spi_nor_flash.cpp

  # Generic platform peripherals.
  misc/goldfish_rtc.cpp
  misc/pl011.cpp
  misc/pl031.cpp
  misc/rtc_alarm_timer.cpp
  misc/system_counter.cpp
  misc/uart16550.cpp

  # x86_64 Q35 I/O port peripherals.
  x86/x86_acpi_pm.cpp
  x86/x86_cmos_rtc.cpp
  x86/x86_pci_io.cpp
  x86/x86_uart_port.cpp
)

target_link_libraries(prism_hw
  PUBLIC
    prism_core
    prism_host
  PRIVATE
    prism_warnings
)

# VirtIO split-queue ring indices and DMA helpers use `std::atomic_ref<uint16_t>`
# over `uint8_t`-backed guest DRAM.
target_compile_options(prism_hw PRIVATE -fno-strict-aliasing)
