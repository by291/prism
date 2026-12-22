# `prism` System Tests & QEMU Benchmarks

Automated Python `pytest` suites verifying `prism` end-to-end across **`riscv64`**, **`aarch64`**, and **`x86_64`** guests and all four execution engines (`jit`, `ir-interp`, `hvf`, `kvm`):

- Official `riscv-tests` (`--exec jit` & `--exec ir-interp`) and upstream MIT `xv6-riscv` (1-CPU & 3-CPU SMP)
- Upstream RISC-V Linux 6.12 LTS (`test_riscv_linux_boot.py`, `test_riscv_virtio.py`, `test_riscv_sifive_u.py`: Alpine `virt` covering ext4, RTC, RNG, interactive TTY/resize, warm reboot, VirtIO-net DHCP/`hostfwd`, VirtIO-fs + DAX, persistent Alpine ext4 `switch_root`, VirtIO-GPU/VNC, VirtIO-snd/ALSA, RISC-V AIA/MSI-X, plus Debian 6.12 `Image-sifive` for heterogeneous `sifive_u` covering Cadence GEM, QSPI2 SD SPI `/dev/mmcblk0`, QSPI0 SPI NOR `mtd0`, and PWM0/1)
- Upstream ARM64 Linux 6.12 LTS (`test_arm64_linux_boot.py` on JIT/IR and parametrized `test_arm64_accel.py` covering macOS Apple Silicon HVF and Linux ARM64 `/dev/kvm`: SMP4, GICv3+ITS / GICv2m MSI-X, PL011/PL031, VirtIO-blk/rng/console/net/fs, warm reboot, `--no-reboot`, and hardware-accelerated GDB)
- Upstream `x86_64` Linux 6.12 LTS (`test_x86_64_linux_boot.py` on Q35 JIT, covering SMP4 `INIT-SIPI-SIPI`, LAPIC/IOAPIC + PCIe MSI-X, VirtIO-blk/rng/console (`hvc0` `SIGWINCH` + `Ctrl+C`), VirtIO-net DHCP/HTTP/`hostfwd`, VirtIO-fs PCIe BAR4 DAX multi-queue, VirtIO-GPU/VNC + VirtIO-input + VirtIO-snd WAV, ICH9 `0x0CF9` warm reboot, ACPI S5 poweroff, and `--no-reboot`)
- Multi-CPU `riscv64-elf-gdb`, `aarch64-elf-gdb`, and `i386:x86-64` (`gdb` / `x86_64-elf-gdb`) remote debugging (`test_gdb_riscv.py`, `test_gdb_aarch64.py`, `test_gdb_x86_64.py` sharing `gdb_helpers.py`: Target XML, canonical registers, x87/SSE/sysregs, breakpoints, pre-/post-access watchpoints, SMP, `Ctrl-C`, and detach)
- Head-to-head benchmarks against upstream QEMU (`scripts/bench.py`: Linux 6.12 `JIT`/`HVF`/`KVM`, freestanding RV64 `compute_bench`, `xv6-riscv`, and standalone HTIF ELFs with JSON `--save`/`--compare` baselines)

## 1. Build `prism` and Python Virtual Environment Setup

From the repository root (with `VCPKG_ROOT` set; use `RelWithDebInfo` via CMake presets for JIT/accel performance):

```bash
make build                      # or: cmake --preset default && cmake --build --preset default --parallel
python3 -m venv .venv
.venv/bin/pip install -r tests/system/requirements.txt
```

## 2. Building / Fetching Guest Workloads

Keep third-party guest clones in `/tmp/prism-workloads/` (never inside this repository). Linux workloads are cached under `tmp/linux/` (`LINUX_WORKLOAD_DIR`), `tmp/linux-arm64/` (`LINUX_ARM64_WORKLOAD_DIR`), and `tmp/linux-x86_64/` (`LINUX_X86_64_WORKLOAD_DIR`).

### Upstream Linux 6.12 LTS (`riscv64`, `aarch64` & `x86_64`)

```bash
# RISC-V QEMU virt (Alpine 6.12 Image, initramfs.cpio.gz, disk.ext4 -> tmp/linux/)
make fetch ARCH=riscv64                       # or: ./scripts/linux.py fetch --arch riscv64
make fetch ARCH=riscv64 ROOTFS=1              # Optional: persistent CLI Alpine ext4 rootfs.ext4
make fetch ARCH=riscv64 DESKTOP=1             # Optional: standalone Alpine X11/JWM desktop.ext4
make fetch ARCH=riscv64 SIFIVE=1              # Optional: Debian 6.12 Image-sifive for --machine sifive_u

# ARM64 QEMU virt (Alpine 6.12 aarch64 Image, initramfs.cpio.gz, disk.ext4 -> tmp/linux-arm64/)
make fetch ARCH=aarch64

# x86_64 QEMU q35 (Alpine 6.12 x86_64 bzImage as Image, initramfs.cpio.gz, disk.ext4 -> tmp/linux-x86_64/)
make fetch ARCH=x86_64
```

### Official `riscv-tests` (`isa/`)

```bash
mkdir -p /tmp/prism-workloads
git clone --depth 1 https://github.com/riscv-software-src/riscv-tests.git /tmp/prism-workloads/riscv-tests
git -C /tmp/prism-workloads/riscv-tests submodule update --init --recursive --depth 1
```

Build the RV64 ISA suites (`rv64ui`, `rv64uc`, `rv64um`, `rv64ua`, `rv64uf`, `rv64ud`, `rv64si`, `rv64mi`). On toolchains with newlib (`riscv64-unknown-elf-gcc`):

```bash
cd /tmp/prism-workloads/riscv-tests
autoconf
./configure --prefix=/tmp/prism-workloads/riscv-tests-install --with-xlen=64
make -C isa -j"$(sysctl -n hw.ncpu)" XLEN=64 rv64ui rv64uc rv64um rv64ua rv64uf rv64ud rv64si rv64mi
```

On macOS Homebrew bare-metal `riscv64-elf-gcc` (which omits newlib headers needed by `env/v/*.c` for `rv64ui-v-*`), provide minimal freestanding stub headers:

```bash
mkdir -p /tmp/prism-workloads/stub-inc
printf '#pragma once\n#include <stddef.h>\nvoid* memcpy(void*, const void*, size_t);\nvoid* memset(void*, int, size_t);\nsize_t strlen(const char*);\nint strcmp(const char*, const char*);\nint memcmp(const void*, const void*, size_t);\nchar* strcpy(char*, const char*);\nlong atol(const char*);\n' > /tmp/prism-workloads/stub-inc/string.h
touch /tmp/prism-workloads/stub-inc/ctype.h /tmp/prism-workloads/stub-inc/stdio.h
make -C /tmp/prism-workloads/riscv-tests/isa -j"$(sysctl -n hw.ncpu)" \
  XLEN=64 RISCV_PREFIX=riscv64-elf- \
  RISCV_GCC_OPTS="-static -mcmodel=medany -fvisibility=hidden -nostdlib -nostartfiles -ffreestanding -isystem /tmp/prism-workloads/stub-inc" \
  rv64ui rv64uc rv64um rv64ua rv64uf rv64ud rv64si rv64mi
```

### Upstream MIT `xv6-riscv` (`CPUS=1` and `CPUS=3` SMP)

```bash
git clone --depth 1 https://github.com/mit-pdos/xv6-riscv.git /tmp/prism-workloads/xv6-riscv
make -C /tmp/prism-workloads/xv6-riscv -j"$(sysctl -n hw.ncpu)" TOOLPREFIX=riscv64-elf- CPUS=1 fs.img kernel/kernel
```

## 3. Running the Suites

Missing optional workloads or host hypervisors (`HVF` on non-macOS, `KVM` on non-Linux) skip cleanly with setup instructions:

```bash
make test-system   # or: .venv/bin/pytest tests/system -v
```

Run individual suites or filter by registered `pytest.ini` markers (`riscv64`, `aarch64`, `x86_64`, `accel`, `gdb`, `virtio`, `sifive_u`, `xv6`, `riscv_tests`):

```bash
# Filter by architecture or subsystem marker
make test-system PYTEST_ARGS='-m x86_64'
make test-system PYTEST_ARGS='-m "aarch64 and accel"'
make test-system PYTEST_ARGS='-m gdb'

# Official riscv-tests (parallel across CPU cores, both jit and ir-interp)
RISCV_TESTS_DIR=/tmp/prism-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -v

# RISC-V Linux 6.12 LTS (virt boot/AIA/rootfs, VirtIO suite, and sifive_u SoC)
.venv/bin/pytest tests/system/test_riscv_linux_boot.py tests/system/test_riscv_virtio.py tests/system/test_riscv_sifive_u.py -v

# ARM64 Linux 6.12 LTS (JIT/IR and parametrized HVF/KVM hardware acceleration)
.venv/bin/pytest tests/system/test_arm64_linux_boot.py tests/system/test_arm64_accel.py -v

# x86_64 Linux 6.12 LTS on Q35 (override workload dir via LINUX_X86_64_WORKLOAD_DIR if needed)
.venv/bin/pytest tests/system/test_x86_64_linux_boot.py -v

# Multi-CPU GDB stub suites (per guest architecture)
.venv/bin/pytest tests/system/test_gdb_riscv.py tests/system/test_gdb_aarch64.py tests/system/test_gdb_x86_64.py -v

# Headless xv6-riscv (1-CPU and 3-CPU SMP; copies fs.img to a temp file per run)
XV6_DIR=/tmp/prism-workloads/xv6-riscv .venv/bin/pytest tests/system/test_xv6.py tests/system/test_xv6_smp.py -v
```

## 4. Benchmarking vs. QEMU (`scripts/bench.py`)

Run head-to-head Linux 6.12 benchmarks (`boot1`, `boot3`, `e2fsck`, `sha256`, `200x /bin/true`), freestanding `compute_bench`, `xv6-riscv`, or standalone HTIF ELFs with JSON baseline save/compare (`build/bench-baselines/`):

```bash
make bench ARCH=riscv64 RUNS=3                        # RV64 JIT vs qemu-system-riscv64 TCG
make bench ARCH=aarch64 EXEC=jit RUNS=3               # ARM64 JIT vs qemu-system-aarch64 TCG
make bench ARCH=aarch64 EXEC=auto RUNS=3 SAVE=arm-hv  # macOS HVF / Linux KVM + save JSON baseline
make bench ARCH=aarch64 EXEC=auto RUNS=3 COMPARE=arm-hv
make bench ARCH=x86_64 RUNS=3                         # x86_64 JIT vs qemu-system-x86_64 TCG
make bench-compute                                    # freestanding RV64 compute_bench vs QEMU
XV6_DIR=/tmp/prism-workloads/xv6-riscv make bench-xv6 # xv6-riscv vs QEMU (VirtIO-MMIO)
./scripts/bench.py elf path/to/workload.elf           # standalone HTIF ELF under prism --stats
```
