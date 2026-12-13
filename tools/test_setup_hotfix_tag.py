"""A four-part version (0.1.40.2) cannot break setup: versions compare all four numbers (0.1.40 < 0.1.40.2, so a
0.1.40 engine is updated), the engine zips are looked for under the checkout's own v<project version> tag first and
the latest release second, and a binary that says `engine=0.1.40.2` is read as (0, 1, 40, 2).

    python -m unittest tools.test_setup_hotfix_tag
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


class HotfixTag(unittest.TestCase):
    def test_a_four_part_version_compares_all_four_numbers(self):
        ver = tuple(int(x) for x in "0.1.40.3".split("."))   # a hotfix version has four numbers; MIN_ENGINE may have three
        self.assertEqual(len(ver), 4)
        self.assertLess(ver, setup.MIN_ENGINE)                 # an installed hotfix of the older release is replaced
        self.assertGreaterEqual((0, 1, 42, 1), setup.MIN_ENGINE)   # a later hotfix of the minimum release is accepted
        self.assertLess((0, 1, 41, 1), setup.MIN_ENGINE)    # an engine from before 0.1.42 (the unreleased 0.1.41.1 numbering) is replaced
        self.assertLess((0, 1, 40), setup.MIN_ENGINE)       # an installed 0.1.40 engine is replaced

    def test_server_hotfix_does_not_change_the_flash_engine(self):
        with mock.patch.object(setup, "source_version", return_value="0.52.3.1"):
            for name in setup.DACAN_ASSETS:
                self.assertEqual(setup.prebuilt_bases(setup.PREBUILT_URL, name),
                                 ["https://github.com/tirex999/DACAN/releases/download/v0.46/"])

    def test_an_engine_that_says_four_parts_is_read_as_four(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "dacan.exe"
            exe.write_bytes(b"MZ\x00engine=0.1.40.2\n\x00")
            self.assertEqual(setup.engine_version(exe), (0, 1, 40, 2))
            exe.write_bytes(b"MZ\x00engine=0.1.40\n\x00")
            self.assertEqual(setup.engine_version(exe), (0, 1, 40))


if __name__ == "__main__":
    unittest.main()
