# `PlatformBoard` Abstraction, `sifive_u` (HiFive Unleashed) Board & Unified Debian 6.12 Multi-Board Kernel Design

**Date:** 2026-12-13  
**Status:** Implemented (404/404 CTest unit tests, 31/31 script tests, 14/14 Linux system tests across `virt` + `sifive_u`, ASan/UBSan, and 20× TSan stress passing)

---

## 1. Intent, Goals, Non-Goals & Constraints

### Why Now
Up to now, `prism-rv` has hardcoded the QEMU `virt` platform across four layers:
1. **Layer 0 (`src/core/virt_map.hpp`):** Mixes emulator-wide limits/enums (`kMaxHarts`, `VirtioTransportMode`, `AiaMode`) with `virt`-specific physical addresses and IRQ numbers, causing 11+ headers across `devices/`, `pci/`, `loader/`, and `machine/` to include `virt_map.hpp`.
2. **Layer 2 (`src/loader/fdt_builder.{hpp,cpp}`, `boot_loader.{hpp,cpp}`):** `BuildVirtFdt` hardcodes QEMU `virt` Devicetree nodes and `LoadFirmwareBootImages` invokes `BuildVirtFdt` directly instead of requesting a DTB from the active board.
3. **Layer 2 (`src/devices/` & `src/pci/`):** `Clint`, `Plic`, `AiaController`, `Aplic`, `Imsic`, and `PciHostBridge` bake `virt_map` base addresses/sizes or symmetric `2*h`/`2*h+1` PLIC context layouts into their headers and `.cpp` implementations.
4. **Layer 4 (`src/machine/`):** `Machine` and `SmpCoordinator` depend directly on the concrete `VirtBoard` class, hardcode calls to `board_->Uart()`, `board_->Rtc()`, and `Virtio*` accessors, and assume a single homogeneous `IsaConfig` across all harts.

Meanwhile, our Linux helper toolchain (`scripts/linux_tools/fetch.py`) pulls Alpine `linux-lts` (which disables `CONFIG_ARCH_SIFIVE` / `CONFIG_SERIAL_SIFIVE`) and hand-maintains 25 hardcoded `VIRTIO_MODULES` plus 25 hardcoded `insmod` lines in `scripts/linux_assets/initramfs/init`.

Adding **`sifive_u`** (SiFive HiFive Unleashed / FU540) alongside **`virt`** stress-tests every real multi-board boundary: heterogeneous cores (E51 M-mode monitor + U54 Sv39 application cores), asymmetric PLIC contexts, a non-16550A UART (`SiFive UART`), a 1 MHz CLINT, PRCI/GPIO/OTP/CCache SoC peripherals, GPIO-driven OpenSBI poweroff/reboot, and a completely different Devicetree topology—proving the `PlatformBoard` abstraction holds up in practice.

### Goals
1. **Clean Multi-Board `PlatformBoard` Architecture (`--machine` / `-M virt|sifive_u`, default `virt`):**
   - Eliminate all four layers of `virt` hardcoding so `Machine`, `SmpCoordinator`, `BootLoader`, generic `FdtBuilder`, generic `devices/`, and `pci/` have zero board-specific dependencies.
   - Preserve 100% functional and performance parity on `--machine virt` (all 395 unit tests and all 13 `virt` Linux system tests pass with zero regressions).
2. **`sifive_u` (HiFive Unleashed / FU540) Interactive Linux Closed Loop:**
   - Implement heterogeneous FU540 topology (`2..5` harts, matching QEMU `sifive_u`: Hart 0 = E51 `rv64imac` without S-mode/MMU/F/D, Hart `1..N-1` = U54 `rv64imafdc` with Sv39).
   - Implement FU540 SoC peripherals: `SifiveUart` (UART0/UART1), `SifivePrci`, `SifiveGpio` (`gpio-restart` on pin 10 + `gpio-poweroff` on pin 11), `SifiveOtp`, `SifiveCCache`, 1 MHz `Clint`, and 53-source asymmetric `Plic`.
   - Boot upstream OpenSBI `fw_dynamic.bin` + Linux 6.12 interactive `ttySIF0` shell on `SifiveUBoard` across `--smp 2..3`, warm reboot (`reboot -f`), and clean shutdown (`poweroff -f`).
3. **Single Unified Multi-Board Linux 6.12 Kernel + `modules.dep`/`modules.softdep` Auto-Resolution:**
   - Upgrade `scripts/linux_tools/fetch.py`'s `Image` + `initramfs.cpio.gz` base pipeline to **Debian Trixie (Linux 6.12 LTS `linux-image-6.12.*-riscv64.deb`, `busybox-static`, `e2fsprogs`)**, extracting with host-native `ar` + `tar`.
   - Replace the 25-entry hardcoded `VIRTIO_MODULES` list and 25 `insmod` lines in `initramfs/init` with automatic topological dependency resolution from `.deb`'s `modules.dep` + `modules.softdep` into `/lib/modules/load.list`, keeping `virt` (`rootfs.ext4` / `desktop.ext4` / all 13 `virt` tests) and `sifive_u` booting from **one single `tmp/linux/Image` + `tmp/linux/initramfs.cpio.gz`**.
4. **Zero New C++ Dependencies & Strict 6-Layer Include DAG:**
   - Pure C++20 across Layers 0–5, zero additions to `vcpkg.json`, `scripts/check_include_dag.py --verbose` passes with 0 violations.

### Non-Goals (Deferred to Follow-Up Phases)
- **`sifive_u` Storage & Networking Peripherals:** `SiFive QSPI` + `MMC-SPI` (SD card) and `Cadence GEM` Ethernet are deferred until after the core `PlatformBoard` + interactive `sifive_u` Linux milestone lands.
- **Migrating `rootfs.ext4` / `desktop.ext4` from Alpine to Debian `nocloud`:** Agreed as the immediate follow-up phase so this project stays focused; existing Alpine `rootfs.ext4` and `desktop.ext4` continue to boot unchanged on the new unified Debian 6.12 kernel.
- **Additional Boards (`spike`, `xiangshan-kunminghu`, `sifive_e`):** Out of scope here, though `PlatformBoard` + `BoardFactory` make adding them straightforward.

### Anti-Goals
- Do **not** build an over-engineered dynamic plugin / JSON-driven `GenericBoard` schema that forces unrelated boards through leaky conditionals.
- Do **not** maintain two separate Linux `Image` binaries for `virt` and `sifive_u`.
- Do **not** regress SMP JIT SMC coherence or safepoint safety on heterogeneous boards (keep `SharedTbStore` active via `TbSpecFlags::isa_profile`, rather than falling back to single-hart `PrivateTbPolicy`).

---

## 2. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Polymorphic `PlatformBoard` + `ConsoleDevice` + FDT Callback Injection** | Split `platform_config.hpp` from `virt_map.hpp`; make devices address-parameterized; inject `BuildFdtFn` into `BootLoader`; put `VirtBoard` and `SifiveUBoard` behind `PlatformBoard` + `BoardFactory`. | Eliminates all 4 layers of `virt` hardcoding cleanly; preserves 6-layer DAG; adding future boards is 1 class + factory entry; touches ~25 files across 7 clean commits. | **Selected** |
| **B. Declarative `BoardSpec` + `GenericBoard`** | Table/struct-driven board assembler auto-instantiating peripherals and synthesizing FDT. | Works for homogeneous variants, but `virt` (sliding 64-bit PCIe BARs, AIA/PLIC dual FDT, VirtIO mounting) and `sifive_u` (`hfclk`/`rtcclk` phandles, PRCI, E51/U54 asymmetric PLIC, GPIO reset) diverge too deeply; degrades into `if (is_virt)` spaghetti. | Rejected |
| **C. Thin Wrapper in `Machine` Only** | Wrap `VirtBoard` in a base class while keeping `virt_map.hpp` inside `devices/` and adding `BuildSifiveUFdt` inside `fdt_builder.cpp`. | Fastest initial diff, but leaves `virt` hardcoding embedded across `devices/` and `loader/`, violating the core goal of clean multi-board modularity. | Rejected |

---

## 3. Detailed Architectural Design

### 3.1 Layer 0: Platform Configuration, Board Maps, Paging Mode Cap & Heterogeneous TB Tag (`src/core/`)

1. **New `src/core/platform_config.hpp` (board-agnostic platform types & limits):**
   - `inline constexpr uint32_t kMaxHarts = 8U;`
   - `enum class BoardKind : uint8_t { VIRT = 0, SIFIVE_U = 1 };`
   - `enum class VirtioTransportMode : uint8_t { PCI = 0, MMIO = 1 };`
   - `enum class AiaMode : uint8_t { NONE = 0, APLIC = 1, APLIC_IMSIC = 2 };`
   - Helpers `BoardKindName(BoardKind)` and `ParseBoardKind(std::string_view)`.
2. **`src/core/virt_map.hpp` (pure QEMU `virt` board constants):**
   - Includes `core/platform_config.hpp` and aliases `kMaxHarts`, `VirtioTransportMode`, `AiaMode` into `prism::virt_map` for source compatibility in `virt`-specific code & tests.
   - Keeps all QEMU `virt` physical addresses, sizes, IRQs, `VirtioMmioSlotDesc`, and `PcieHostFdtDesc`.
3. **New `src/core/sifive_u_map.hpp` (pure SiFive FU540 / `sifive_u` board constants):**
   - `kMinHarts = 2U`, `kMaxHarts = 5U` (1 E51 monitor hart + 1..4 U54 application harts, matching QEMU `sifive_u`).
   - `kDramBase = 0x8000'0000ULL`
   - `kTimebaseHz = 1'000'000U` (1 MHz `rtcclk` / CLINT timebase)
   - `kHfclkHz = 33'333'333U` (`0x1fca055`, FU540 external crystal)
   - `kClintBase = 0x0200'0000ULL`, `kClintSize = 0x0001'0000ULL`
   - `kCCacheBase = 0x0201'0000ULL`, `kCCacheSize = 0x0000'1000ULL`, `kCCacheIrqs = {1U, 2U, 3U}`
   - `kPlicBase = 0x0C00'0000ULL`, `kPlicSize = 0x0400'0000ULL`, `kPlicNumSources = 53U` (`0x35`)
   - `kPrciBase = 0x1000'0000ULL`, `kPrciSize = 0x0000'1000ULL`
   - `kUart0Base = 0x1001'0000ULL`, `kUart0Size = 0x0000'1000ULL`, `kUart0Irq = 4U`
   - `kUart1Base = 0x1001'1000ULL`, `kUart1Size = 0x0000'1000ULL`, `kUart1Irq = 5U`
   - `kGpioBase = 0x1006'0000ULL`, `kGpioSize = 0x0000'1000ULL`, `kGpioIrqBase = 7U`, `kGpioNumPins = 16U`, `kGpioResetPin = 10U`, `kGpioPoweroffPin = 11U`
   - `kOtpBase = 0x1007'0000ULL`, `kOtpSize = 0x0000'1000ULL`
4. **Architectural Paging Mode Ceiling (`src/core/isa_config.hpp`, `src/core/csr.cpp`):**
   - Add `uint8_t max_satp_mode_ = 10U` (`Sv57` default; `8U` for `Sv39` on FU540 U54 harts, `0U` when `!HasSupervisor()`) with `MaxSatpMode()` / `SetMaxSatpMode(uint8_t)`.
   - `CsrBank::WriteSatp()` accepts `mode == 0` or `mode ∈ {8, 9, 10}` iff `mode <= isa_.MaxSatpMode()`. This ensures Linux 6.12's `set_satp_mode()` probe settles cleanly on **Sv39** on `sifive_u` U54 harts, matching `mmu-type = "riscv,sv39"` in the DTB.
5. **Heterogeneous ISA Profile Tag in `TbSpecFlags` (`src/core/tb_spec_flags.hpp`):**
   - Pack an 8-bit `uint8_t isa_profile = 0U` into unused bits `[15:8]` of `TbKey::flags` (`uint32_t`, bits `0..6` currently used).
   - Homogeneous boards (`VirtBoard`) keep `isa_profile = 0U` on every hart; `SifiveUBoard` assigns `isa_profile = 0U` to E51 (Hart 0) and `isa_profile = 1U` to U54 (Harts `1..4`).
   - This allows **`SharedTbStore` and `SharedTbPolicy` to remain enabled for all SMP boards** (including `sifive_u`), preserving full SMP Dekker SMC coherence, post-translate `RETRY_STALE` validation, `kAbortOnSafepoint = true`, and TB sharing across all U54 harts—with zero cross-ISA TB collision between E51 and U54.

### 3.2 Layer 1 & Layer 2: Board-Agnostic Devices & `ConsoleDevice`

#### 1. `ConsoleDevice` (`src/devices/console_device.hpp`)
Minimal abstract serial console contract decoupling `Machine` and `HostConsole` from `Uart16550`:
```cpp
class ConsoleDevice {
 public:
  virtual ~ConsoleDevice() = default;
  virtual void SetTxCallback(std::function<void(uint8_t)> cb) = 0;
  virtual void PushRxByte(uint8_t byte) = 0;
};
```
Both `Uart16550` and `SifiveUart` inherit `public Device, public ConsoleDevice`.

#### 2. Removing `core/virt_map.hpp` from Generic `devices/` & `pci/` Headers
To genuinely eliminate Layer 2/1 `virt` coupling (not merely wrap it):
- Replace `#include "core/virt_map.hpp"` with `#include "core/platform_config.hpp"` in generic device/PCI headers (`clint.hpp`, `plic.hpp`, `aplic.hpp`, `imsic.hpp`, `aia_controller.hpp`, `uart16550.hpp`, `goldfish_rtc.hpp`, `sifive_test.hpp`, `virtio_mmio.hpp`, `pci_host.hpp`), using self-contained hardware-specification default constants (e.g., `kDefaultBaseAddr`, `kDefaultSize`, `kDefaultEcamSize = 0x1000'0000ULL`, `kDefaultNumSources`) rather than referencing `virt_map::*`. Existing unit tests that construct devices with default args remain 100% source-compatible!
- **`Clint` (`src/devices/clint.{hpp,cpp}`):** Store `size_` (default `0x10000ULL`) and validate `offset < size_` instead of a hardcoded `virt_map` size.
- **`Plic` (`src/devices/plic.{hpp,cpp}`):**
  - Introduce `enum class PlicContextLayout : uint8_t { SYMMETRIC_MS, HART0_M_ONLY };`.
  - Parameterize constructor with optional `base_addr` (default `0x0C00'0000ULL`), `size` (default `0x0060'0000ULL`), and `layout` (default `SYMMETRIC_MS`).
  - Under `SYMMETRIC_MS`: `num_contexts = 2 * num_harts`; Hart `h` -> `M = 2*h`, `S = 2*h + 1`.
  - Under `HART0_M_ONLY` (`sifive_u`): `num_contexts = 2 * num_harts - 1`; Hart `0` (E51) -> `M = 0`, `S = kNoContext` (`SeipPending(0)` always `false`); Hart `h >= 1` (U54) -> `M = 2*h - 1`, `S = 2*h`.
  - `RegisterMmio(AddressSpace& bus)` registers `[base_addr_, size_]` and `Read`/`Write` validate `offset < size_`.
- **`Imsic`, `Aplic`, `AiaController`:** Store configured MMIO base addresses (`m_base_`, `s_base_`, `hart_stride_`, `aplic_m_base_`, `aplic_s_base_`, `aplic_size_`) initialized from constructor parameters (defaulting to standard QEMU `virt` values) instead of hardcoding `virt_map::*` in `.cpp`.
- **`PciHostBridge` (`src/pci/pci_host.{hpp,cpp}`):** Accept `ecam_size` in constructor (default `0x1000'0000ULL`) and bounds-check `EcamDevice::Read/Write` against `ecam_size_`.

#### 3. New SiFive FU540 Peripherals (`src/devices/`)
All 5 devices are Layer 2 pure C++20 (`Device` subclasses, zero external dependencies, strict leaf/acyclic locking, side-effect-free `Peek()`):

1. **`SifiveUart` (`src/devices/sifive_uart.{hpp,cpp}`):**
   - Registers (32-bit aligned, 4 KiB aperture; matches FU540-C000 manual §18, QEMU `hw/char/sifive_uart.c`, Linux `drivers/tty/serial/sifive.c`, OpenSBI `fdt_serial_sifive.c`):
     - `0x00` `txdata`: Read returns `0` (TX FIFO never full because TX delivers synchronously to `tx_callback_` outside `mu_`); Write delivers `val & 0xFF` to `tx_callback_` (matching QEMU `sifive_uart.c`).
     - `0x04` `rxdata`: Read pops front of bounded `rx_fifo_` (`kMaxRxFifoBytes = 4096`) or returns `0x8000'0000U` (`EMPTY`) when empty; `Peek()` inspects front without popping.
     - `0x08` `txctrl`: R/W (`bit 0 = TXEN`, `bits [18:16] = TXCNT`).
     - `0x0C` `rxctrl`: R/W (`bit 0 = RXEN`, `bits [18:16] = RXCNT`).
     - `0x10` `ie`: R/W (`bit 0 = TXWM`, `bit 1 = RXWM`).
     - `0x14` `ip`: RO (`bit 0 = (txcnt > 0)`, `bit 1 = (rx_fifo_.size() > rxcnt)`).
     - `0x18` `div`: R/W (`bits [15:0]`, reset `0`).
   - IRQ line: `irq_ctrl_.SetIrq(irq_, (ie_ & ComputeIpLocked()) != 0U)`.
   - Lock order: `SifiveUart::mu_ -> PlatformIrqController` (`tx_callback_` copied under `mu_` and invoked strictly outside `mu_`).

2. **`SifivePrci` (`src/devices/sifive_prci.{hpp,cpp}`):**
   - FU540-C000 PRCI (`0x1000_0000`, 4 KiB, matches QEMU `hw/misc/sifive_u_prci.c` and Linux `drivers/clk/sifive/fu540-prci.c`):
     - `0x00` `hfxosccfg` (reset `0xC000'0000U`: `EN=1`, `RDY=1`; reads always OR `RDY` bit 31 when `EN=1`).
     - `0x04` `corepllcfg0` (reset `0x8211'0EC0U`: `LOCK=1`, valid FU540 1 GHz PLL defaults; reads always OR `LOCK` bit 31).
     - `0x0C` `ddrpllcfg0` (reset `0x8211'0EC0U`, `LOCK=1`).
     - `0x10` `ddrpllcfg1` (reset `0x0000'0000U`, R/W).
     - `0x1C` `gemgxlpllcfg0` (reset `0x8211'0EC0U`, `LOCK=1`).
     - `0x20` `gemgxlpllcfg1` (reset `0x0000'0000U`, R/W).
     - `0x24` `coreclksel` (reset `0x0000'0000U`, R/W).
     - `0x28` `devicesresetreg` (reset `0x0000'0000U`, R/W).
     - `0x2C` `clkmuxstatus` (reset `0x0000'0000U`, R/W).
     - `0xF0` `procmondbg` (reset `0x0000'0000U`, R/W).

3. **`SifiveGpio` (`src/devices/sifive_gpio.{hpp,cpp}`):**
   - FU540-C000 16-pin GPIO (`0x1006_0000`, 4 KiB, matches QEMU `hw/gpio/sifive_gpio.c`, OpenSBI `fdt_gpio_sifive.c` + `fdt_reset_gpio.c`, and Linux `drivers/gpio/gpio-sifive.c`):
     - Standard 32-bit registers: `input_val` (`0x00`), `input_en` (`0x04`), `output_en` (`0x08`), `output_val` (`0x0C`), `pue` (`0x10`), `ds` (`0x14`), `rise_ie` (`0x18`), `rise_ip` (`0x1C`, W1C), `fall_ie` (`0x20`), `fall_ip` (`0x24`, W1C), `high_ie` (`0x28`), `high_ip` (`0x2C`, W1C), `low_ie` (`0x30`), `low_ip` (`0x34`, W1C), `iof_en` (`0x38`), `iof_sel` (`0x3C`), `out_xor` (`0x40`).
     - **Reset pull-up state & safe active-low triggering (preventing `OUTEN`-before-`OUTVAL` races):**
       - OpenSBI's `fdt_gpio_sifive.c` (`sifive_gpio_direction_output`) writes `OUTEN` before `OUTVAL`. To prevent configuring an active-low reset/poweroff pin as an inactive output (`HIGH`) from transiently asserting `LOW`, `SifiveGpio` accepts an optional `reset_output_high_mask` (set to `(1U << 10) | (1U << 11)` by `SifiveUBoard`, matching the HiFive Unleashed external pull-ups on reset/poweroff lines!) so `output_val_` resets to `reset_output_high_mask` (and `input_val` reflects pull-ups when undriven).
       - Effective pin state: when `output_en[pin] == 1`, pin level is `(output_val ^ out_xor)[pin]`. A registered `SetPinOutputCallback(pin, cb)` fires strictly **outside** `mu_` on edges where the pin transitions from inactive (`!output_en || effective_level == true`) into active-low driven (`output_en == 1 && effective_level == false`).
       - Therefore, setting `OUTEN = 1` followed by `OUTVAL = 1` (inactive) NEVER misfires, while OpenSBI's `OUTEN = 1` followed by `OUTVAL = 0` (assert reset/poweroff) fires cleanly and deterministically once!
     - Drives PLIC IRQs `irq_base + pin` (`7..22`) when `(*_ie & *_ip) != 0`.

4. **`SifiveOtp` (`src/devices/sifive_otp.{hpp,cpp}`):**
   - FU540-C000 OTP (`0x1007_0000`, 4 KiB, matches QEMU `hw/misc/sifive_u_otp.c`):
     - Registers `pa` (`0x00`), `paio` (`0x04`), `pas` (`0x08`), `pce` (`0x0C`), `pprog` (`0x10`), `ptrim` (`0x14`), `pwe` (`0x18`), `pdin` (`0x1C`), `pdout` (`0x20`), `rsctrl` (`0x24`).
     - 1024-word (`4 KiB`) fuse array pre-initialized to `0xFFFF'FFFFU` with board serial `0x1U` at fuse words `0xFC`/`0xFD`, returning `fuse_[pa]` on `pdout` when `pce != 0 && pwe == 0`.

5. **`SifiveCCache` (`src/devices/sifive_ccache.{hpp,cpp}`):**
   - FU540-C000 L2 Composable Cache controller (`0x0201_0000`, 4 KiB, matches Linux `drivers/cache/sifive_ccache.c`):
     - `0x00` `config` (RO): **`0x060A'1004U`** (`banks = 4` `[7:0]`, `ways = 16` `[15:8]`, `lgSets = 10` `[23:16]`, `lgBlockBytes = 6` `[31:24]` -> 2 MiB unified L2, 64B line).
     - `0x08` `wayenable` (R/W, low 8 bits, reset `0`, clamped to `<= 15`).
     - `0x100..0x17F` ECC error counters/addresses (RO-0), `0x200` `flush64` / `0x240` `flush32` (WO no-op).

### 3.3 Layer 2: Board-Agnostic `BootLoader` & Per-Board FDT Builders (`src/loader/`)

1. **`FdtBuilder` (`src/loader/fdt_builder.{hpp,cpp}`):**
   - Pure generic `libfdt` sequential-write wrapper (`BeginNode`, `EndNode`, `Prop*`, `Finish`). Zero board-specific code or `virt_map.hpp` dependency.
2. **Per-board FDT builders (`src/loader/virt_fdt.{hpp,cpp}`, `src/loader/sifive_u_fdt.{hpp,cpp}`):**
   - `BuildVirtFdt(const VirtFdtConfig&)` moves cleanly into `src/loader/virt_fdt.{hpp,cpp}` (keeping exact byte-for-byte compatible output; `fdt_builder.hpp` can be included cleanly by both).
   - `BuildSifiveUFdt(const SifiveUFdtConfig&)` in `src/loader/sifive_u_fdt.{hpp,cpp}` synthesizes a complete FU540 DTB v17 matching QEMU `sifive_u` + OpenSBI `platform/generic/sifive/fu540.c` + Linux 6.12 bindings:
     - `/` (`compatible = "sifive,hifive-unleashed-a00", "sifive,fu540-c000"`, `model = "SiFive HiFive Unleashed A00"`).
     - `/chosen` (`stdout-path = "/soc/serial@10010000"`, `bootargs`, optional `linux,initrd-start`/`end`, 32-byte `rng-seed`).
     - `/aliases` (`serial0 = "/soc/serial@10010000"`, `serial1 = "/soc/serial@10011000"`).
     - `/gpio-restart` (`compatible = "gpio-restart"`, `gpios = <kGpioPhandle 10 1>`).
     - `/gpio-poweroff` (`compatible = "gpio-poweroff"`, `gpios = <kGpioPhandle 11 1>`; note: `input;` is intentionally omitted because OpenSBI v1.8.1's `fdt_reset_gpio` rejects `input;` with `-1001` and aborts `aclint-mswi` init, while `SifiveGpio`'s reset pull-up mask keeps pin 11 physically HIGH across OpenSBI/Linux probe).
     - `/hfclk` (`fixed-clock`, `33333333 Hz`), `/rtcclk` (`fixed-clock`, `1000000 Hz`).
     - `/memory@80000000`.
     - `/cpus` (`timebase-frequency = <1000000>`):
       - `cpu@0` (E51): `riscv,isa` & `riscv,isa-extensions` from `hart_isas[0]`, **no `mmu-type`**, `next-level-cache = <kCCachePhandle>`, `riscv,cpu-intc`.
       - `cpu@1..N-1` (U54): `riscv,isa` & `riscv,isa-extensions` from `hart_isas[h]`, `mmu-type = "riscv,sv39"`, `next-level-cache = <kCCachePhandle>`, `riscv,cpu-intc`.
       - `cpu-map/cluster0/core0..N-1`.
     - `/soc` (`simple-bus`):
       - `clint@2000000` (`sifive,clint0`, `riscv,clint0`, M-soft 3 & M-timer 7 for all harts `0..N-1`).
       - `cache-controller@2010000` (`phandle = kCCachePhandle`, `compatible = "sifive,fu540-c000-ccache", "cache"`, `cache-block-size = <64>`, `cache-level = <2>`, `cache-sets = <1024>`, `cache-size = <0x200000>`, `cache-unified`, `interrupt-parent = <kPlicPhandle>`, `interrupts = <1 2 3>`).
       - `interrupt-controller@c000000` (`phandle = kPlicPhandle`, `sifive,plic-1.0.0`, `riscv,plic0`, `reg = <0 0xc000000 0 0x4000000>`, `riscv,ndev = <53>`, `interrupts-extended = <intc0 11, intc1 11, intc1 9, ...>`).
       - `clock-controller@10000000` (`phandle = kPrciPhandle`, `compatible = "sifive,fu540-c000-prci"`, `clocks = <kHfclkPhandle kRtcclkPhandle>`, `#clock-cells = <1>`).
       - `serial@10010000` (`compatible = "sifive,fu540-c000-uart", "sifive,uart0"`, `clocks = <kPrciPhandle 3>`, `interrupt-parent = <kPlicPhandle>`, `interrupts = <4>`) & `serial@10011000` (IRQ `5`).
       - `gpio@10060000` (`phandle = kGpioPhandle`, `compatible = "sifive,fu540-c000-gpio", "sifive,gpio0"`, `gpio-controller`, `#gpio-cells = <2>`, `ngpios = <16>`, `interrupt-controller`, `#interrupt-cells = <2>`, `interrupt-parent = <kPlicPhandle>`, `interrupts = <7..22>`, `clocks = <kPrciPhandle 3>`).
       - `otp@10070000` (`compatible = "sifive,fu540-c000-otp"`, `fuse-count = <0x1000>`).
     - Intentionally omits unimplemented `ethernet@10090000`, `spi@10040000`, `spi@10050000`, `pwm@10020000/10021000`, and `dma@3000000` nodes in this phase.
3. **Board-Agnostic `BootLoader` (`src/loader/boot_loader.{hpp,cpp}`):**
   - `BootLoadRequest` becomes strictly board-independent and supports board-controlled `boot_hart`:
     ```cpp
     using BuildFdtFn = std::function<Result<std::vector<uint8_t>>(
         uint64_t dram_base, uint64_t dram_size,
         std::optional<std::pair<uint64_t, uint64_t>> initrd_range)>;

     struct BootLoadRequest {
       std::string bios_path;
       std::string kernel_path;
       std::string initrd_path;
       std::string dtb_dump_path;
       uint64_t boot_hart = kFwDynamicBootHartAny;  // `1ULL` on `sifive_u` (first U54 S-mode hart).
       BuildFdtFn build_fdt;
     };
     ```
   - `LoadFirmwareBootImages` writes `fw_info.boot_hart = req.boot_hart` (guaranteeing OpenSBI cold-boots on U54 Hart 1 on `sifive_u` instead of E51 Hart 0 which lacks S-mode!) and calls `req.build_fdt(...)` for sizing and final DTB emission.

### 3.4 Layer 4: `PlatformBoard`, `VirtBoard`, `SifiveUBoard`, `BoardFactory`, `Machine` & `SmpCoordinator` (`src/machine/`)

#### 1. `PlatformBoard` (`src/machine/platform_board.hpp`)
Clean board contract consumed by `Machine` and `SmpCoordinator`:
- Identity & topology: `Kind()`, `Name()`, `HartCount()`, `const IsaConfig& HartIsa(uint32_t hart_id) const noexcept` (returns stable reference to persistent per-board member so `JitExecutionEngine::isa_` is never dangling), `uint8_t HartIsaProfile(uint32_t hart_id) const noexcept`, `uint32_t PrimaryAppHartId() const noexcept` (`0U` on `virt`, `1U` on `sifive_u`), `DefaultBootCmdline()`.
- Core hardware handles: `Bus()`, `ClintDev()`, `IrqCtrl()`, `ConsoleDevice* PrimaryConsole()`.
- Per-hart interrupt routing: `SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept`.
- Event-loop & optional host backend hooks:
  - `AttachEventLoop(IoEventLoop& loop)` / `DetachEventLoop()` (default no-op; `VirtBoard` attaches/detaches `GoldfishRtc` alarm timers).
  - `BindHostBackends(UserNetBackend* net, VncServer* vnc)` (default no-op; `VirtBoard` registers RX/keyboard/pointer callbacks).
  - `VirtioConsoleBackend* VirtioConsole()` / `VirtioTransport* VirtioConsoleDev()` (default `nullptr`; overridden by `VirtBoard`).
- Lifecycle: `ResetDevices()`, `HasInFlightAsyncIo()`, `DrainAsyncIo()`, `ShutdownAsyncIo()`, `ReloadBootImages()`, `const PlatformBootInfo& BootInfo() const`.

#### 2. `VirtBoard` (`src/machine/virt_board.{hpp,cpp}`)
- Inherits `PlatformBoard`.
- Keeps `VirtBoardConfig` & `VirtBoard::Create(const VirtBoardConfig&)` intact for existing `VirtBoardTest` tests while also implementing `CreateFromPlatformConfig(const PlatformBoardConfig&)`.
- `HartIsa(h)` returns `isa_`, `HartIsaProfile(h)` returns `0U`, `PrimaryAppHartId()` returns `0U`, `PrimaryConsole()` returns `&uart_`.

#### 3. `SifiveUBoard` (`src/machine/sifive_u_board.{hpp,cpp}`)
- Inherits `PlatformBoard`.
- Static `ValidateConfig(const PlatformBoardConfig&)` (also called early in `Machine::Create()` before allocating host net/VNC/audio backends!):
  - Enforces `num_harts ∈ [2, 5]` (`sifive_u_map::kMinHarts..kMaxHarts`).
  - Rejects `virt`-only options with clear `INVALID_ARGUMENT` errors: `aia_mode != NONE`, `!disk_path.empty()`, `net_mode == USER` / `!hostfwd_rules.empty()`, `!vnc_listen.empty()`, `audio_spec != "none"`, `!shares.empty()`, `console_virtio_explicit`, `virtio_transport_explicit`.
- Constructs two persistent `IsaConfig` profiles:
  - `e51_isa_` (Hart 0): `rv64imac_zicsr_zifencei_zicntr`, `SetSupervisor(false)`, `SetUser(true)`, `SetMaxSatpMode(0U)`.
  - `u54_isa_` (Harts `1..N-1`): starts from user `--isa` (default `rv64gc_...`), `SetSupervisor(true)`, `SetUser(true)`, `SetMaxSatpMode(8U)` (`Sv39`).
  - `HartIsa(0)` -> `e51_isa_`, `HartIsa(h >= 1)` -> `u54_isa_`; `HartIsaProfile(0)` -> `0U`, `HartIsaProfile(h >= 1)` -> `1U`; `PrimaryAppHartId()` -> `1U`.
- Mounts peripherals at exact `sifive_u_map` addresses (`Clint` 1 MHz, `SifiveCCache`, `Plic` 53 sources `HART0_M_ONLY`, `SifivePrci`, `SifiveUart` UART0/UART1, `SifiveGpio` with pull-ups on pins 10/11 + reset/poweroff callbacks, `SifiveOtp`).
- Firmware boot passes `boot_req.boot_hart = 1ULL` and `DefaultBootCmdline() = "console=ttySIF0 earlycon=sbi"`.
- `ResetDevices()` resets `uart1_`, `uart0_`, `gpio_`, `prci_`, `otp_`, `ccache_`, `plic_`, `clint_` cleanly for warm reboot (`reboot -f` via GPIO pin 10).

#### 4. `BoardFactory` (`src/machine/board_factory.{hpp,cpp}`)
Provides `ValidateBoardConfig(const MachineConfig&)` (called early in `Machine::Create()` before binding any host sockets/backends!) and `CreateBoard(const PlatformBoardConfig&)`.

#### 5. `Machine`, `SmpCoordinator`, & `GdbSessionController` Updates
- **`Machine::Create()` ordering:**
  1. Validate `cfg` and call `ValidateBoardConfig(cfg)` **first** (so `--machine sifive_u --vnc 5900` or `--aia aplic` fails immediately without binding sockets or enabling `SMAIA`/`SSAIA`).
  2. Only auto-enable `SMAIA`/`SSAIA` when `board_kind == VIRT && aia_mode == APLIC_IMSIC`.
  3. Create optional host backends, call `CreateBoard(board_cfg)`, then call `board_->BindHostBackends(...)`.
  4. Construct per-hart `HartContext` & `ExecutionEngine` using `board_->HartIsa(h)` and `board_->HartIsaProfile(h)` (passed into `TbSpecFlags::Capture` so `SharedTbStore` stays active for all SMP boards including `sifive_u`!).
  5. Wire `board_->AttachEventLoop(*io_loop_)` / `board_->DetachEventLoop()` during `Run()` and `~Machine()`.
  6. Replace `Machine::Uart()` with `ConsoleDevice* PrimaryConsole()` (updating the single test caller `tests/unit/test_machine_elf.cpp:581`).
- **`SmpCoordinator`:** Accepts `PlatformBoard&` (drops `VirtBoard` and single `isa_` dependency; checks `hart.csrs.Isa().Has(IsaExt::SSTC)` per hart).
- **`MachineGdbAdapter` & `GdbSessionController`:**
  - Pass `board_->HartIsa(board_->PrimaryAppHartId())` as Target XML ISA and enumerate `InitCsrList()` from `HartAt(primary_app_hart_id)->csrs.ImplementedCsrs()` so `riscv-64bit-csr.xml` includes S-mode & FP CSRs on `sifive_u`.
  - When `ReadReg()` is queried on a hart lacking F/D or an S-mode CSR (e.g., E51 Hart 0 on `sifive_u`), return `0` (unavailable-as-zero, matching QEMU GDB stub behavior so `info all-registers` never fails), while `WriteReg()` on unimplemented registers returns `false` (`E00`).

### 3.5 Layer 5: CLI (`src/main.cpp`)

- Add `-M` / `--machine` (`virt` default, `sifive_u`).
- When `--machine sifive_u` and `--smp` was not explicitly passed (`smp_opt->count() == 0`), default `cfg.platform.num_harts = 2U` (matching QEMU `sifive_u`'s minimum 2-hart E51+U54 topology); for `virt`, keep default `1U`.
- Record `virtio_transport_explicit` and `console_virtio_explicit` from CLI option counts so `SifiveUBoard` rejects only explicitly requested `virt`-only flags.

### 3.6 Unified Debian 6.12 Kernel + `modules.dep`/`modules.softdep` Pipeline (`scripts/linux_tools/` & `scripts/linux_assets/`)

#### 1. `scripts/linux_tools/fetch.py`
Upgrade `Image` + `initramfs.cpio.gz` base assembly to **Debian Trixie (`riscv64`, Linux 6.12 LTS)** while keeping existing Alpine `rootfs.ext4` / `desktop.ext4` staging compatible until Phase 2:
- Fetch Debian Trixie `main/binary-riscv64/Packages.gz` (configurable via `--debian-mirror`, default `https://deb.debian.org/debian`, `--debian-suite`, default `trixie`), resolving:
  - Latest `linux-image-6.12.*-riscv64` `.deb` (matched dynamically via regex).
  - `busybox-static` `.deb` (verified: Debian `busybox-static` enables `nc -e`, `mdev`, `udhcpc`, `switch_root`, `wget`, `insmod`; binary lives at `usr/bin/busybox` or `bin/busybox`).
  - Curated `e2fsprogs` runtime library closure (`e2fsprogs`, `libc6`, `libext2fs2t64`, `libblkid1`, `libuuid1`, `libcom-err2`, `libss2`)—avoiding noisy Debian `debconf`/`logsave`/`gcc-14-base` transitive pulls while staying resilient by resolving exact package versions from `Packages.gz`.
- Extract `.deb` archives with host-native `ar x` + `tar -xf data.tar.*` (zero new host tools; Python stdlib `lzma` handles `.ko.xz`).
- Locate kernel image inside `<kernel_stage>/boot/vmlinuz-6.12.*` or `vmlinux-6.12.*` and run `_decompress_or_copy` (handles gzipped `Image.gz` or raw uncompressed `Image` transparently) -> `out_dir / "Image"`.
- **Automatic `modules.dep` + `modules.softdep` topological resolution:**
  - Root feature module list:
    ```python
    ROOT_KERNEL_MODULES = (
        "ext4",
        "crc32c",
        "af_packet",
        "virtio_mmio",
        "virtio_pci",
        "virtio_blk",
        "virtio_rng",
        "virtio_console",
        "virtio_net",
        "virtiofs",
        "virtio_gpu",
        "evdev",
        "virtio_input",
        "virtio_snd",
        "sifive",        # SiFive UART (if modular; skipped automatically if built-in)
        "gpio_sifive",   # SiFive GPIO (if modular; skipped automatically if built-in)
    )
    ```
  - Parse `modules.dep` + `modules.softdep` + `modules.alias` when present, or fall back to direct ELF64 `.modinfo` section parsing on Debian `linux-image-*.deb` `.ko.xz` files (since Debian generates `modules.dep` only in `postinst`), combined with `modules.builtin` under `{usr/,}lib/modules/<kver>/`:
    1. Any module listed in `modules.builtin` (such as `virtio_pci`, `virtio_console`, `virtiofs`, `af_packet`, `sifive`, `gpio_sifive` when `=y`) is silently skipped.
    2. All `modules.dep` prerequisites and `pre:` entries from `modules.softdep` (e.g., `crc32c` for `ext4`) are resolved in DFS post-order, decompressed (`.ko.xz`/`.ko.gz` -> `.ko`) into `initramfs_root/lib/modules/`, and recorded in exact topological order in `initramfs_root/lib/modules/load.list`.
- **Debian `usrmerge` layout inside `initramfs_root`:**
  - Extract `e2fsprogs` and library `.deb`s into a staging dir and copy `usr/lib/riscv64-linux-gnu/*` -> `initramfs_root/lib/` (plus `initramfs_root/usr/lib/riscv64-linux-gnu/`), `usr/lib/ld-linux-riscv64-lp64d.so.1` -> `initramfs_root/lib/ld-linux-riscv64-lp64d.so.1`, and `usr/sbin/{e2fsck,mke2fs}` -> `initramfs_root/sbin/`, keeping `initramfs_root/lib/modules/` as a clean directory compatible with existing `rootfs.ext4`/`desktop.ext4` staging (`fetch.py:453`).
- Keep `--rebuild-initramfs` offline mode working cleanly from cached `.deb` files in `tmp/linux/debs/`.

#### 2. `scripts/linux_assets/initramfs/init`
- Replace all 25 hardcoded `insmod` lines with a 4-line loop over `/lib/modules/load.list` (preserving fallback if empty).
- Update console selection to support `hvc0` -> `ttySIF0` -> `ttyS0` automatically:
  ```sh
  CONSOLE_DEV="ttyS0"
  if [ -c /dev/hvc0 ]; then
    CONSOLE_DEV="hvc0"
  elif [ -c /dev/ttySIF0 ]; then
    CONSOLE_DEV="ttySIF0"
  fi
  ```

#### 3. `scripts/linux_tools/{env,run}.py`
- Add `machine: str | None = None` (`--machine virt|sifive_u`, default `virt`) to `build_prism_cmd`, `build_qemu_cmd`, and `run.py`.
- When `--machine sifive_u`: default `smp = 2`, `cmdline = "console=ttySIF0 earlycon=sbi"`, and disable VirtIO disk/net (`--no-disk`, `--no-net`) unless explicitly overridden.

---

## 4. Verification & Testing Plan

1. **Unit Tests (C++ GTest, Release + ASan/UBSan + TSan):**
   - `tests/unit/test_sifive_u.cpp`:
     - `PlicTest`: asymmetric `HART0_M_ONLY` context layout + custom base/size registration.
     - `SifiveUartTest`: `txdata`, `rxdata` `EMPTY` bit + 4096B FIFO cap, `Peek()` side-effect-free, `txwm`/`rxwm` IRQ transitions.
     - `SifivePrciTest`: PLL `LOCK` & `HFXOSCRDY` persistence, R/W registers, reset.
     - `SifiveGpioTest`: `OUTEN`-before-`OUTVAL` inactive high sequence does NOT misfire; active-low pin 10 `on_reset` & pin 11 `on_poweroff` fire strictly outside `mu_`; PLIC IRQ signaling.
     - `SifiveOtpAndCCacheTest`: OTP fuse read state machine & serial, CCache `config == 0x060A1004U`, `wayenable`, `flush64`.
   - `tests/unit/test_csr_trap.cpp`: `IsaConfig::MaxSatpMode()` (`Sv39` cap rejects `Sv48`/`Sv57` writes cleanly).
   - `tests/unit/test_fdt_boot.cpp`: `FdtBootTest.SifiveUFdtEmitsFu540HeterogeneousTopology` validated via `dtc`.
   - `tests/unit/test_machine_components.cpp`: `BoardFactoryTest.CreatesVirtAndSifiveUAndRejectsInvalidOptions` + heterogeneous `TbSpecFlags::isa_profile` isolation test in `SharedTbStore`.
2. **Script Tests (`tests/scripts/test_linux_tools.py`):**
   - Unit tests for Debian `Packages.gz` parser, `modules.dep` + `modules.softdep` + `modules.builtin` topological resolver, and `--machine sifive_u` CLI builders.
3. **End-to-End Linux 6.12 System Tests (`tests/system/test_linux_boot.py`):**
   - Re-fetch unified Debian 6.12 `Image` + `initramfs.cpio.gz` via `./scripts/linux.py fetch --force`.
   - Re-run **all 13 existing `virt` tests** (including `rootfs.ext4`, `desktop.ext4` VNC + ALSA WAV, and AIA APLIC/IMSIC MSI-X) on the new unified Debian 6.12 kernel to prove 100% zero regression.
   - Add **`test_linux_sifive_u_boot_smp_warm_reboot_and_poweroff`**:
     - Boots `--machine sifive_u --smp 3` (1 E51 + 2 U54 cores) using the **exact same `Image` + `initramfs.cpio.gz`**.
     - Verifies OpenSBI banner over `SiFive UART`, Linux `ttySIF0` interactive shell (`TTY=/dev/ttySIF0`), `nproc == 2` (2 online U54 cores), Sv39 active, `/proc/interrupts` showing `SiFive PLIC` & `10010000.serial`, `reboot -f` warm reboot via `gpio-restart` (pin 10), and clean `poweroff -f` exit `0` via `gpio-poweroff` (pin 11).
4. **Static & Sanitizer Gates:**
   - `scripts/check_include_dag.py --verbose` (0 violations).
   - `clang-format --dry-run --Werror` across all C++ files.
   - `build-asan` and `build-tsan` stress runs on `Plic`, `SifiveU*`, `BoardFactory`, `SharedTbStore`, and `SmpCoordinator`.

---

## 5. Planned Commit Sequence (7 Semantic Groups)

1. `refactor(core,pci,devices): split platform_config, add ConsoleDevice, satp cap, isa_profile, and decouple virt_map`
2. `feat(devices): add SiFive FU540 peripherals (UART, PRCI, GPIO, OTP, CCache) and asymmetric PLIC layout`
3. `refactor(loader): decouple BootLoader via BuildFdtFn/boot_hart and add BuildSifiveUFdt`
4. `refactor(machine): introduce PlatformBoard, BoardFactory, and heterogeneous per-hart ISA/GDB support`
5. `feat(machine,cli): implement SifiveUBoard and add --machine virt|sifive_u CLI option`
6. `feat(scripts,test): switch Linux Image/initramfs to unified Debian 6.12 with modules.dep and add sifive_u tests`
7. `docs: document PlatformBoard architecture, sifive_u board, and unified Debian 6.12 kernel workflow`
