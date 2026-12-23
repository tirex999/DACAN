"""Tests for tools/install_qwen4_35b.py: the engine choice by CPU, SHA-256 checks and an idempotent update.

    python -m unittest tools.test_install_qwen4_35b
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import install_qwen4_35b as inst  # noqa: E402


class CpuTest(unittest.TestCase):
    def test_env_override(self):
        with mock.patch.dict(os.environ, {"DACAN_CPU_AVX2": "0"}):
            self.assertFalse(inst.cpu_has_avx2())
        with mock.patch.dict(os.environ, {"DACAN_CPU_AVX2": "1"}):
            self.assertTrue(inst.cpu_has_avx2())

    def test_pick_engine(self):
        self.assertEqual(inst.pick_engine(True)["name"], inst.ENGINES["avx2"]["name"])
        self.assertEqual(inst.pick_engine(False)["name"], inst.ENGINES["sse42"]["name"])
        self.assertEqual(inst.pick_engine(True, force_sse42=True)["name"], inst.ENGINES["sse42"]["name"])

    def test_release_sha_lengths(self):
        for e in inst.ENGINES.values():
            self.assertEqual(len(e["sha256"]), 64)
            self.assertTrue(e["name"].endswith(".bin"))


class EngineTest(unittest.TestCase):
    def test_download_verify_and_update(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "rel"
            src.mkdir()
            payload = b"fake engine bytes " * 100
            asset = src / inst.ENGINES["sse42"]["name"]
            asset.write_bytes(payload)
            eng = dict(inst.ENGINES["sse42"], sha256=hashlib.sha256(payload).hexdigest())
            with mock.patch.object(inst, "RELEASE_URL", src.as_uri() + "/"):
                out = d / "engine"
                exe = inst.ensure_engine(out, eng)
                self.assertEqual(exe.read_bytes(), payload)
                self.assertEqual(inst.sha256_file(exe), eng["sha256"])
                # second run: the matching engine is kept
                again = inst.ensure_engine(out, eng)
                self.assertEqual(again, exe)
                # a different file is replaced (update)
                exe.write_bytes(b"old or corrupt")
                inst.ensure_engine(out, eng)
                self.assertEqual(exe.read_bytes(), payload)

    def test_sha_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "rel"
            src.mkdir()
            asset = src / inst.ENGINES["sse42"]["name"]
            asset.write_bytes(b"tampered")
            eng = dict(inst.ENGINES["sse42"], sha256="0" * 64)
            with mock.patch.object(inst, "RELEASE_URL", src.as_uri() + "/"):
                with self.assertRaises(SystemExit) as cm:
                    inst.ensure_engine(d / "engine", eng)
                self.assertIn("SHA-256 mismatch", str(cm.exception))
                self.assertFalse((d / "engine" / "dacan").exists())

    def test_local_engine_copy(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "my-dacan"
            src.write_bytes(b"local engine")
            exe = inst.ensure_engine(d / "engine", inst.ENGINES["sse42"], local_engine=src)
            self.assertEqual(exe.read_bytes(), b"local engine")
            self.assertEqual(inst.sha256_file(src), inst.sha256_file(exe))


class WeightsTest(unittest.TestCase):
    def test_required_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)
            need = inst.required_weights(True)
            self.assertIn("mtp-draft-vocab.bin", need)
            self.assertNotIn("mtp-draft-vocab.bin", inst.required_weights(False))
            self.assertEqual(set(inst.missing_weights(w, False)), set(inst.required_weights(False)))
            for f in inst.required_weights(False):
                (w / f).parent.mkdir(parents=True, exist_ok=True)
                (w / f).write_bytes(b"x")
            self.assertEqual(inst.missing_weights(w, False), [])
            self.assertTrue(inst.missing_weights(w, True))

    def test_existing_config_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "run"
            run.mkdir()
            cfg = run / "qwen4.json"
            cfg.write_text("{}")
            out = inst.prepare_config(Path(d) / "w", Path(d) / "e", run, no_mtp=False)
            self.assertEqual(out, cfg)
            self.assertEqual(cfg.read_text(), "{}")


if __name__ == "__main__":
    unittest.main()
