"""Unit tests for `scripts/linux.py`, `scripts/linux_tools/`, and `scripts/linux_assets/`."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import linux
from linux_tools import env, fetch


class TestLinuxAssets(unittest.TestCase):
    """Verify required guest templates exist with expected executable permissions."""

    def test_required_assets_exist_and_scripts_are_executable(self) -> None:
        required = (
            ("initramfs/init", True),
            ("initramfs/etc/udhcpc.script", True),
            ("rootfs/etc/fstab", False),
            ("rootfs/etc/hostname", False),
            ("rootfs/etc/hosts", False),
            ("rootfs/etc/inittab", False),
            ("rootfs/etc/profile", False),
            ("rootfs/etc/init.d/rcS", True),
            ("desktop/etc/hostname", False),
            ("desktop/etc/inittab", False),
            ("desktop/etc/init.d/rcS", True),
            ("desktop/etc/X11/xorg.conf", False),
            ("desktop/usr/local/bin/start-desktop", True),
            ("desktop/root/.xinitrc", True),
            ("desktop/root/.jwmrc", False),
        )
        for rel, expect_exec in required:
            path = env.ASSETS_DIR / rel
            self.assertTrue(path.is_file(), f"Missing guest asset: {path}")
            is_exec = bool(path.stat().st_mode & stat.S_IXUSR)
            self.assertEqual(is_exec, expect_exec, f"Unexpected exec bit on {rel}")


class TestFetchParsers(unittest.TestCase):
    """Verify pure-Python Debian index, dependency closure, and module resolvers."""

    def test_parse_debian_index_and_resolve_closure(self) -> None:
        sample = (
            "Package: base-files\n"
            "Essential: yes\n"
            "Priority: required\n"
            "Pre-Depends: awk\n"
            "Filename: pool/main/b/base-files/base-files_13.8_riscv64.deb\n"
            "\n"
            "Package: mawk\n"
            "Priority: required\n"
            "Provides: awk\n"
            "Depends: libc6 (>= 2.38)\n"
            "Filename: pool/main/m/mawk/mawk_1.3.4_riscv64.deb\n"
            "\n"
            "Package: gawk\n"
            "Priority: optional\n"
            "Provides: awk\n"
            "Depends: libc6, libmpfr6\n"
            "Filename: pool/main/g/gawk/gawk_5.2.1_riscv64.deb\n"
            "\n"
            "Package: mount\n"
            "Priority: required\n"
            "Depends: libc6 (>= 2.38)\n"
            "Filename: pool/main/u/util-linux/mount_2.41_riscv64.deb\n"
            "\n"
            "Package: libc6\n"
            "Priority: required\n"
            "Filename: pool/main/g/glibc/libc6_2.41_riscv64.deb\n"
            "\n"
            "Package: apt\n"
            "Priority: important\n"
            "Depends: systemd | busybox-static, debconf | debconf-2.0\n"
            "Filename: pool/main/a/apt/apt_3.0.3_riscv64.deb\n"
            "\n"
            "Package: systemd\n"
            "Priority: important\n"
            "Filename: pool/main/s/systemd/systemd_257_riscv64.deb\n"
            "\n"
            "Package: busybox-static\n"
            "Priority: optional\n"
            "Filename: pool/main/b/busybox/busybox-static_1.37_riscv64.deb\n"
            "\n"
            "Package: debconf\n"
            "Priority: important\n"
            "Provides: debconf-2.0\n"
            "Filename: pool/main/d/debconf/debconf_1.5.91_all.deb\n"
        )
        entries = fetch.parse_debian_index(sample)
        closure = fetch.resolve_debian_closure(entries, seeds=("apt",))
        self.assertEqual(
            set(closure.keys()),
            {"base-files", "mawk", "mount", "libc6", "apt", "busybox-static", "debconf"},
        )
        # Non-systemd alternative and `Priority: required` awk (`mawk`) must win.
        self.assertNotIn("systemd", closure)
        self.assertNotIn("gawk", closure)

    def test_resolve_debian_closure_raises_on_missing_seed(self) -> None:
        entries = fetch.parse_debian_index(
            "Package: libc6\nFilename: pool/main/g/glibc/libc6_2.41_riscv64.deb\n"
        )
        with self.assertRaises(RuntimeError) as ctx:
            fetch.resolve_debian_closure(entries, seeds=("nonexistent-pkg",))
        self.assertIn("nonexistent-pkg", str(ctx.exception))

    def test_parse_debian_packages_resolves_kernel_and_tools(self) -> None:
        sample = (
            "Package: linux-image-riscv64\n"
            "Version: 6.12.117-1\n"
            "Depends: linux-image-6.12.117+deb13-riscv64 (= 6.12.117-1)\n"
            "Filename: pool/main/l/linux/linux-image-riscv64_6.12.117-1_riscv64.deb\n"
            "\n"
            "Package: linux-image-6.12.117+deb13-riscv64\n"
            "Version: 6.12.117-1\n"
            "Filename: pool/main/l/linux/linux-image-6.12.117+deb13-riscv64_6.12.117-1_riscv64.deb\n"
            "\n"
            "Package: busybox-static\n"
            "Version: 1:1.37.0-6+b9\n"
            "Filename: pool/main/b/busybox/busybox-static_1.37.0-6+b9_riscv64.deb\n"
            "\n"
            "Package: e2fsprogs\n"
            "Version: 1.47.2-3+b12\n"
            "Filename: pool/main/e/e2fsprogs/e2fsprogs_1.47.2-3+b12_riscv64.deb\n"
        )
        resolved = fetch.parse_debian_packages(sample, ("busybox-static", "e2fsprogs"))
        self.assertEqual(
            resolved,
            {
                "linux-image": "pool/main/l/linux/linux-image-6.12.117+deb13-riscv64_6.12.117-1_riscv64.deb",
                "busybox-static": "pool/main/b/busybox/busybox-static_1.37.0-6+b9_riscv64.deb",
                "e2fsprogs": "pool/main/e/e2fsprogs/e2fsprogs_1.47.2-3+b12_riscv64.deb",
            },
        )

    def test_resolve_kernel_modules_handles_dep_softdep_alias_and_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mod_dir = Path(td)
            (mod_dir / "modules.builtin").write_text(
                "kernel/drivers/tty/serial/sifive.ko\n"
                "kernel/drivers/virtio/virtio_pci.ko\n",
                encoding="utf-8",
            )
            (mod_dir / "modules.dep").write_text(
                "kernel/crypto/crc32c_generic.ko.xz:\n"
                "kernel/fs/mbcache.ko.xz:\n"
                "kernel/fs/jbd2/jbd2.ko.xz:\n"
                "kernel/fs/ext4/ext4.ko.xz: kernel/fs/jbd2/jbd2.ko.xz kernel/fs/mbcache.ko.xz\n"
                "kernel/drivers/block/virtio_blk.ko.xz:\n",
                encoding="utf-8",
            )
            (mod_dir / "modules.softdep").write_text(
                "softdep ext4 pre: crc32c\n",
                encoding="utf-8",
            )
            (mod_dir / "modules.alias").write_text(
                "alias crc32c crc32c_generic\n",
                encoding="utf-8",
            )

            ordered = fetch.resolve_kernel_modules(
                mod_dir, ("ext4", "virtio_pci", "virtio-blk", "sifive")
            )
            names = [p.name for p in ordered]
            self.assertEqual(
                names,
                [
                    "crc32c_generic.ko.xz",
                    "jbd2.ko.xz",
                    "mbcache.ko.xz",
                    "ext4.ko.xz",
                    "virtio_blk.ko.xz",
                ],
            )

    def test_write_modprobe_index_emits_modules_dep_and_alias(self) -> None:
        import struct

        def make_fake_elf_ko(modinfo_entries: list[str]) -> bytes:
            shstr = b"\x00.shstrtab\x00.modinfo\x00"
            modinfo = b"\x00".join(s.encode("utf-8") for s in modinfo_entries) + b"\x00"
            ehdr_sz = 64
            shdr_sz = 64
            shstr_off = ehdr_sz
            modinfo_off = shstr_off + len(shstr)
            shoff = modinfo_off + len(modinfo)
            ehdr = bytearray(ehdr_sz)
            ehdr[0:4] = b"\x7fELF"
            ehdr[4] = 2  # ELFCLASS64
            ehdr[5] = 1  # ELFDATA2LSB
            struct.pack_into("<Q", ehdr, 40, shoff)
            struct.pack_into("<HHH", ehdr, 58, shdr_sz, 3, 1)
            sh0 = bytes(shdr_sz)
            sh1 = struct.pack(
                "<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0
            )
            sh2 = struct.pack(
                "<IIQQQQIIQQ", 11, 1, 0, 0, modinfo_off, len(modinfo), 0, 0, 1, 0
            )
            return bytes(ehdr) + shstr + modinfo + sh0 + sh1 + sh2

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src"
            dst_dir = Path(td) / "dst"
            src_dir.mkdir()
            crc = src_dir / "crc32c_generic.ko"
            jbd2 = src_dir / "jbd2.ko"
            ext4 = src_dir / "ext4.ko"
            crc.write_bytes(make_fake_elf_ko(["alias=crypto-crc32c", "depends="]))
            jbd2.write_bytes(make_fake_elf_ko(["softdep=pre: crypto-crc32c", "depends="]))
            ext4.write_bytes(
                make_fake_elf_ko(
                    ["alias=fs-ext4", "softdep=pre: crypto-crc32c", "depends=jbd2"]
                )
            )

            count = fetch.write_modprobe_index(dst_dir, [crc, jbd2, ext4])
            self.assertEqual(count, 3)
            dep_text = (dst_dir / "modules.dep").read_text(encoding="utf-8")
            alias_text = (dst_dir / "modules.alias").read_text(encoding="utf-8")
            self.assertIn("ext4.ko: jbd2.ko crc32c_generic.ko", dep_text)
            self.assertIn("jbd2.ko: crc32c_generic.ko", dep_text)
            self.assertIn("alias fs-ext4 ext4", alias_text)
            self.assertIn("alias crypto-crc32c crc32c_generic", alias_text)


class TestEnvAndCommandBuilders(unittest.TestCase):
    """Verify OpenSBI resolution and prism-rv / QEMU command assembly."""

    def test_resolve_bios_prefers_explicit_then_env_then_linux_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            linux_dir = Path(td)
            local_bios = linux_dir / "fw_dynamic.bin"
            local_bios.write_bytes(b"bios")
            explicit = linux_dir / "custom.bin"

            self.assertEqual(env.resolve_bios(explicit, linux_dir), explicit)

            with mock.patch.dict(os.environ, {"OPENSBI_BIOS": "/env/bios.bin"}):
                self.assertEqual(
                    env.resolve_bios(None, linux_dir), Path("/env/bios.bin")
                )

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OPENSBI_BIOS", None)
                self.assertEqual(env.resolve_bios(None, linux_dir), local_bios)

    def test_build_prism_cmd_includes_all_flags(self) -> None:
        cmd = env.build_prism_cmd(
            prism_bin=Path("/bin/prism-rv"),
            bios=Path("/fw.bin"),
            kernel=Path("/Image"),
            initrd=Path("/initrd.gz"),
            smp=3,
            ram_mb=512,
            disk=Path("/disk.ext4"),
            net_mode="user",
            hostfwd=["tcp::8080-:80"],
            shares=["/src:src:ro"],
            console="uart",
            aia="aplic-imsic",
            vnc="127.0.0.1:5900",
            display="800x600",
            audio="wav:/tmp/test.wav",
            stats=True,
            no_reboot=True,
            gdb="1234",
            extra_args=["--exec", "ir-interp"],
        )
        self.assertEqual(cmd[0], "/bin/prism-rv")
        self.assertIn("--smp", cmd)
        self.assertEqual(cmd[cmd.index("--smp") + 1], "3")
        self.assertIn("--drive", cmd)
        self.assertIn("--net", cmd)
        self.assertIn("--hostfwd", cmd)
        self.assertIn("--share", cmd)
        self.assertIn("--console", cmd)
        self.assertIn("--aia", cmd)
        self.assertEqual(cmd[cmd.index("--aia") + 1], "aplic-imsic")
        self.assertIn("--vnc", cmd)
        self.assertEqual(cmd[cmd.index("--vnc") + 1], "127.0.0.1:5900")
        self.assertIn("--display", cmd)
        self.assertEqual(cmd[cmd.index("--display") + 1], "800x600")
        self.assertEqual(cmd[cmd.index("--audio") + 1], "wav:/tmp/test.wav")
        self.assertIn("--stats", cmd)
        self.assertIn("--no-reboot", cmd)
        self.assertIn("--gdb", cmd)
        self.assertEqual(cmd[-2:], ["--exec", "ir-interp"])

    def test_build_qemu_cmd_formats_netdev_and_drive(self) -> None:
        cmd = env.build_qemu_cmd(
            bios=Path("/fw.bin"),
            kernel=Path("/Image"),
            initrd=Path("/initrd.gz"),
            smp=2,
            ram_mb=256,
            disk=Path("/disk.ext4"),
            enable_net=True,
            aia="aplic-imsic",
            hostfwd=["tcp::8080-:80", "tcp::2222-:22"],
        )
        self.assertEqual(cmd[0], "qemu-system-riscv64")
        self.assertEqual(cmd[cmd.index("-machine") + 1], "virt,aia=aplic-imsic")
        self.assertIn("file=/disk.ext4,format=raw,id=hd0,if=none", cmd)
        self.assertIn("user,id=net0,hostfwd=tcp::8080-:80,hostfwd=tcp::2222-:22", cmd)

    def test_build_prism_and_qemu_cmd_for_sifive_u(self) -> None:
        prism_cmd = env.build_prism_cmd(
            prism_bin=Path("/bin/prism-rv"),
            bios=Path("/fw.bin"),
            kernel=Path("/Image"),
            initrd=Path("/initrd.gz"),
            machine="sifive_u",
            cmdline=env.DEFAULT_SIFIVE_U_CMDLINE,
            smp=3,
            net_mode=None,
        )
        self.assertEqual(prism_cmd[prism_cmd.index("--machine") + 1], "sifive_u")
        self.assertEqual(prism_cmd[prism_cmd.index("--smp") + 1], "3")
        self.assertNotIn("--net", prism_cmd)

        qemu_cmd = env.build_qemu_cmd(
            bios=Path("/fw.bin"),
            kernel=Path("/Image"),
            initrd=Path("/initrd.gz"),
            machine="sifive_u",
            cmdline=env.DEFAULT_SIFIVE_U_CMDLINE,
            smp=3,
            enable_net=False,
        )
        self.assertEqual(qemu_cmd[qemu_cmd.index("-machine") + 1], "sifive_u")
        self.assertNotIn("-cpu", qemu_cmd)


class TestCliParsing(unittest.TestCase):
    """Verify subcommand CLI parsing across fetch, run, and bench."""

    def test_run_optional_gdb_rootfs_and_passthrough(self) -> None:
        parser = linux.build_parser()

        args = parser.parse_args(
            [
                "run",
                "--smp",
                "3",
                "--gdb",
                "--rootfs",
                "--share",
                "./src:src:ro",
                "--",
                "--exec",
                "ir-interp",
            ]
        )
        self.assertEqual(args.command, "run")
        self.assertEqual(args.smp, 3)
        self.assertEqual(args.gdb, "1234")
        self.assertEqual(args.rootfs, "")
        self.assertEqual(args.share, ["./src:src:ro"])
        self.assertEqual(args.extra_args, ["--", "--exec", "ir-interp"])

        args2 = parser.parse_args(
            [
                "run",
                "--gdb",
                "9000",
                "--rootfs",
                "custom.ext4",
                "--vnc",
                "--display",
                "640x480",
            ]
        )
        self.assertEqual(args2.gdb, "9000")
        self.assertEqual(args2.rootfs, "custom.ext4")
        self.assertEqual(args2.vnc, "5900")
        self.assertEqual(args2.display, "640x480")

        args3 = parser.parse_args(
            [
                "run",
                "--desktop",
                "--aia",
                "aplic-imsic",
                "--vnc",
                "5900,password=prism",
                "--audio",
                "null",
            ]
        )
        self.assertEqual(args3.desktop, "")
        self.assertEqual(args3.aia, "aplic-imsic")
        self.assertEqual(args3.vnc, "5900,password=prism")
        self.assertEqual(args3.audio, "null")

        args4 = parser.parse_args(["run", "--machine", "sifive_u", "--smp", "3"])
        self.assertEqual(args4.machine, "sifive_u")
        self.assertEqual(args4.smp, 3)

    def test_fetch_and_bench_subcommands(self) -> None:
        parser = linux.build_parser()

        f_args = parser.parse_args(
            [
                "fetch",
                "--rootfs",
                "--rootfs-mb",
                "512",
                "--desktop",
                "--desktop-mb",
                "768",
                "--force",
            ]
        )
        self.assertEqual(f_args.command, "fetch")
        self.assertTrue(f_args.rootfs)
        self.assertEqual(f_args.rootfs_mb, 512)
        self.assertTrue(f_args.desktop)
        self.assertEqual(f_args.desktop_mb, 768)
        self.assertTrue(f_args.force)

        b_args = parser.parse_args(
            ["bench", "--runs", "5", "--only", "boot1,sha256", "--prism-only"]
        )
        self.assertEqual(b_args.command, "bench")
        self.assertEqual(b_args.runs, 5)
        self.assertEqual(b_args.only, "boot1,sha256")
        self.assertTrue(b_args.prism_only)


if __name__ == "__main__":
    unittest.main()
