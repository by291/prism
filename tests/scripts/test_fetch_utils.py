"""Unit tests for `scripts/linux_tools/fetch_utils.py`."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import struct
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from linux_tools import fetch_utils  # noqa: E402


def _make_tar_bytes(entries: list[tuple[str, str, bytes | str | None, int]]) -> bytes:
    """Build an in-memory tar archive from `(name, kind, payload, mode)` tuples."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, kind, payload, mode in entries:
            ti = tarfile.TarInfo(name=name)
            ti.mode = mode
            if kind == "file":
                assert isinstance(payload, bytes)
                ti.type = tarfile.REGTYPE
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            elif kind == "dir":
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            elif kind == "symlink":
                assert isinstance(payload, str)
                ti.type = tarfile.SYMTYPE
                ti.linkname = payload
                tf.addfile(ti)
            elif kind == "hardlink":
                assert isinstance(payload, str)
                ti.type = tarfile.LNKTYPE
                ti.linkname = payload
                tf.addfile(ti)
            elif kind == "chr":
                ti.type = tarfile.CHRTYPE
                ti.devmajor = 1
                ti.devminor = 3
                tf.addfile(ti)
    return buf.getvalue()


def _make_elf64_bytes(e_machine: int, interp: str | None = None) -> bytes:
    """Construct a minimal little-endian ELF64 binary with optional `PT_INTERP`."""
    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    struct.pack_into("<HH", ehdr, 16, 2, e_machine)  # ET_EXEC, e_machine

    if interp is None:
        return bytes(ehdr)

    interp_bytes = interp.encode("ascii") + b"\x00"
    phoff = 64
    interp_off = phoff + 56
    struct.pack_into("<Q", ehdr, 32, phoff)
    struct.pack_into("<HH", ehdr, 54, 56, 1)
    phdr = struct.pack(
        "<IIQQQQQ",
        fetch_utils.PT_INTERP,
        4,
        interp_off,
        0,
        0,
        len(interp_bytes),
        len(interp_bytes),
    )
    return bytes(ehdr) + phdr + interp_bytes


class TestFetchUtils(unittest.TestCase):
    """Verify downloads, SHA-256 parsing, safe archive extraction, ELF64, and stamps."""

    def test_parse_minirootfs_release_extracts_filename_and_sha256(self) -> None:
        digest = "a" * 64
        yaml_text = (
            "-\n"
            "  flavor: alpine-standard\n"
            "  file: alpine-standard-3.21.3-aarch64.iso\n"
            f"  sha256: {'b' * 64}\n"
            "-\n"
            "  flavor: alpine-minirootfs\n"
            "  file: alpine-minirootfs-3.21.3-aarch64.tar.gz\n"
            f"  sha256: {digest.upper()}\n"
        )
        name, got = fetch_utils.parse_minirootfs_release(yaml_text)
        self.assertEqual(name, "alpine-minirootfs-3.21.3-aarch64.tar.gz")
        self.assertEqual(got, digest)

        yaml_missing_sha = (
            "- flavor: alpine-minirootfs\n"
            "  file: alpine-minirootfs-3.21.3-aarch64.tar.gz\n"
        )
        with self.assertRaises(fetch_utils.FetchError):
            fetch_utils.parse_minirootfs_release(yaml_missing_sha, require_sha256=True)

        name_only, empty_sha = fetch_utils.parse_minirootfs_release(
            yaml_missing_sha, require_sha256=False
        )
        self.assertEqual(name_only, "alpine-minirootfs-3.21.3-aarch64.tar.gz")
        self.assertEqual(empty_sha, "")

    def test_fetch_url_cleans_part_and_raises_hint_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "file.apk"
            part = Path(td) / "file.apk.part"

            def fake_fail(cmd, **_kwargs):
                part.write_bytes(b"partial")
                return mock.Mock(returncode=22, stdout="", stderr="404 Not Found")

            with mock.patch("subprocess.run", side_effect=fake_fail):
                with self.assertRaises(fetch_utils.FetchError) as ctx:
                    fetch_utils.fetch_url("https://example.invalid/a.apk", dest)
            self.assertIn("ALPINE_MIRROR", str(ctx.exception))
            self.assertFalse(part.exists())
            self.assertFalse(dest.exists())

            def fake_ok(cmd, **_kwargs):
                part.write_bytes(b"payload")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch("subprocess.run", side_effect=fake_ok):
                out = fetch_utils.fetch_url("https://example.invalid/a.apk", dest)
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), b"payload")
            self.assertEqual(
                fetch_utils.sha256_file(dest), hashlib.sha256(b"payload").hexdigest()
            )

    def test_extract_apk_multistream_skips_control_and_rejects_corruption(self) -> None:
        sig_stream = gzip.compress(
            _make_tar_bytes([(".SIGN.RSA.alpine.pub", "file", b"sig", 0o644)])
        )
        ctrl_stream = gzip.compress(
            _make_tar_bytes(
                [
                    (".PKGINFO", "file", b"pkgname=demo\n", 0o644),
                    (".post-install", "file", b"#!/bin/sh\n", 0o755),
                    (".trigger", "file", b"#!/bin/sh\n", 0o755),
                ]
            )
        )
        data_stream = gzip.compress(
            _make_tar_bytes(
                [
                    ("bin", "dir", None, 0o755),
                    ("bin/busybox", "file", b"ELFDATA", 0o755),
                    ("bin/sh", "symlink", "busybox", 0o777),
                    ("bin/ash", "hardlink", "bin/busybox", 0o755),
                    ("dev/null", "chr", None, 0o666),
                ]
            )
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            apk = td_path / "demo-1.0.apk"
            apk.write_bytes(sig_stream + ctrl_stream + data_stream)
            stage = td_path / "stage"

            fetch_utils.extract_apk_multistream(apk, stage)
            self.assertEqual((stage / "bin" / "busybox").read_bytes(), b"ELFDATA")
            self.assertTrue((stage / "bin" / "sh").is_symlink())
            self.assertEqual(os.readlink(stage / "bin" / "sh"), "busybox")
            self.assertEqual(
                (stage / "bin" / "ash").stat().st_ino,
                (stage / "bin" / "busybox").stat().st_ino,
            )
            self.assertFalse((stage / "dev" / "null").exists())
            self.assertFalse((stage / ".PKGINFO").exists())
            self.assertFalse((stage / ".SIGN.RSA.alpine.pub").exists())
            self.assertFalse((stage / ".post-install").exists())

            corrupt = td_path / "corrupt.apk"
            corrupt.write_bytes(sig_stream + b"\x1f\x8b\x08\x00broken")
            with self.assertRaises(fetch_utils.FetchError):
                fetch_utils.extract_apk_multistream(corrupt, td_path / "corrupt_stage")

    def test_safe_extract_tar_rejects_traversal_and_escaping_symlinks(self) -> None:
        bad_archives = (
            [("../escape.txt", "file", b"x", 0o644)],
            [("/etc/passwd", "file", b"x", 0o644)],
            [("a/b", "symlink", "../../../etc/passwd", 0o777)],
            [("a/b", "symlink", "/foo/../../etc/passwd", 0o777)],
            [
                ("dirlink", "symlink", "real", 0o777),
                ("dirlink/file.txt", "file", b"x", 0o644),
            ],
        )
        for entries in bad_archives:
            with self.subTest(entries=entries), tempfile.TemporaryDirectory() as td:
                raw = _make_tar_bytes(entries)
                with self.assertRaises(fetch_utils.FetchError):
                    fetch_utils.safe_extract_tar(io.BytesIO(raw), Path(td) / "stage")

    def test_extract_apkindex_from_multistream_tar_gz(self) -> None:
        sig = gzip.compress(_make_tar_bytes([(".SIGN.RSA", "file", b"sig", 0o644)]))
        idx = gzip.compress(
            _make_tar_bytes([("APKINDEX", "file", b"P:musl\nV:1.2.5-r0\n\n", 0o644)])
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "APKINDEX.tar.gz"
            p.write_bytes(sig + idx)
            self.assertIn("P:musl", fetch_utils.extract_apkindex_from_tar_gz(p))

    def test_verify_elf64_and_resolve_in_sysroot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bin").mkdir()
            static_arm = root / "bin" / "busybox"
            static_arm.write_bytes(_make_elf64_bytes(183))
            dyn_x86 = root / "bin" / "dyn"
            dyn_x86.write_bytes(_make_elf64_bytes(62, "/lib/ld-musl-x86_64.so.1"))
            os.symlink("busybox", root / "bin" / "sh")
            os.symlink("../../../etc/hosts", root / "bin" / "escape")

            info = fetch_utils.verify_elf64(
                static_arm, expect_machine=183, arch_label="aarch64", forbid_interp=True
            )
            self.assertTrue(info.is_static)
            self.assertEqual(info.e_machine, 183)

            with self.assertRaises(fetch_utils.FetchError):
                fetch_utils.verify_elf64(
                    static_arm, expect_machine=62, arch_label="x86_64"
                )
            with self.assertRaises(fetch_utils.FetchError):
                fetch_utils.verify_elf64(
                    dyn_x86, expect_machine=62, arch_label="x86_64", forbid_interp=True
                )

            self.assertEqual(
                fetch_utils.resolve_in_sysroot(root, "/bin/sh"), static_arm.resolve()
            )
            self.assertIsNone(fetch_utils.resolve_in_sysroot(root, "/bin/escape"))

    def test_content_hash_stamp_detects_asset_and_mode_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            assets = td_path / "assets"
            assets.mkdir()
            init_script = assets / "init"
            init_script.write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
            init_script.chmod(0o755)
            stamp = td_path / ".prism-base.stamp"

            d1 = fetch_utils.compute_inputs_digest(
                "prism-base-v1", kv={"arch": "aarch64"}, dirs=(assets,)
            )
            fetch_utils.write_stamp_fields(stamp, {"branch": "v3.21", "digest": d1})
            self.assertTrue(
                fetch_utils.stamp_matches(stamp, {"branch": "v3.21", "digest": d1})
            )
            self.assertFalse(
                fetch_utils.stamp_matches(stamp, {"branch": "v3.22", "digest": d1})
            )

            init_script.write_text("#!/bin/sh\necho v2\n", encoding="utf-8")
            d2 = fetch_utils.compute_inputs_digest(
                "prism-base-v1", kv={"arch": "aarch64"}, dirs=(assets,)
            )
            self.assertNotEqual(d1, d2)
            self.assertFalse(
                fetch_utils.stamp_matches(stamp, {"branch": "v3.21", "digest": d2})
            )

            init_script.chmod(0o644)
            d3 = fetch_utils.compute_inputs_digest(
                "prism-base-v1", kv={"arch": "aarch64"}, dirs=(assets,)
            )
            self.assertNotEqual(d2, d3)


if __name__ == "__main__":
    unittest.main()
