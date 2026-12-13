"""Unit tests for `scripts/gen_a64_decoder.py` and `src/jit/frontend/aarch64/a64_isa.def`."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_PATH = REPO_ROOT / "scripts" / "gen_a64_decoder.py"
ISA_DEF_PATH = REPO_ROOT / "src" / "jit" / "frontend" / "aarch64" / "a64_isa.def"


def _load_gen_module():
    spec = importlib.util.spec_from_file_location("gen_a64_decoder", GEN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load_gen_module()


class GenA64DecoderTest(unittest.TestCase):
    def test_live_a64_isa_def_validates_cleanly(self) -> None:
        text = ISA_DEF_PATH.read_text(encoding="utf-8")
        entries = gen.parse_isa_def(text, str(ISA_DEF_PATH))
        self.assertGreaterEqual(len(entries), 100)
        gen.validate_entries(entries, str(ISA_DEF_PATH))

    def test_overlap_is_rejected_with_witness(self) -> None:
        bad = """
        DP_IMM a 1_00_100010_-_------------_-----_-----
        DP_IMM b -_00_100010_-_------------_-----_-----
        """
        entries = gen.parse_isa_def(bad, "<test>")
        with self.assertRaises(ValueError) as ctx:
            gen.validate_entries(entries, "<test>")
        self.assertIn("witness word", str(ctx.exception))

    def test_excl_and_priority_resolve_overlap(self) -> None:
        good = """
        DP_IMM a 1_00_100010_-_------------_-----_----- excl(22:22==0)
        DP_IMM b 1_00_100010_0_------------_-----_-----
        DP_IMM c 1_00_100010_1_000000000000_00000_00000 prio=1
        """
        entries = gen.parse_isa_def(good, "<test>")
        gen.validate_entries(entries, "<test>")

    def test_invalid_pattern_length_and_duplicate_mnemonic_rejected(self) -> None:
        with self.assertRaises(ValueError):
            gen.parse_isa_def("DP_IMM short 1010", "<test>")
        with self.assertRaises(ValueError):
            gen.parse_isa_def(
                "DP_IMM dup 0_--_10000_-------------------_-----\n"
                "DP_IMM dup 1_--_10000_-------------------_-----\n",
                "<test>",
            )

    def test_deterministic_generation_and_validate_only_cli(self) -> None:
        self.assertEqual(gen.main(["--input", str(ISA_DEF_PATH), "--validate-only"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            argv = [
                "--input",
                str(ISA_DEF_PATH),
                "--out-opcodes",
                str(p / "op.hpp"),
                "--out-table",
                str(p / "tbl.hpp"),
                "--out-asm",
                str(p / "asm.hpp"),
            ]
            self.assertEqual(gen.main(argv), 0)
            op1 = (p / "op.hpp").read_text(encoding="utf-8")
            tbl1 = (p / "tbl.hpp").read_text(encoding="utf-8")
            self.assertEqual(gen.main(argv), 0)
            self.assertEqual(op1, (p / "op.hpp").read_text(encoding="utf-8"))
            self.assertEqual(tbl1, (p / "tbl.hpp").read_text(encoding="utf-8"))
            self.assertIn("enum class A64Opcode", op1)
            self.assertIn("kA64DecodeBuckets", tbl1)


if __name__ == "__main__":
    unittest.main()
