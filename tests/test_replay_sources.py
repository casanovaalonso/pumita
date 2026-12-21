"""Reproduce the exact historical source bytes without changing a checkout."""
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts.replay_sources import LEDGER, PIN, export, restore


def pin(raw, lines):
    return {"sha256": sha256(raw).hexdigest(), "crlf_lines": lines}


class ReplaySources(unittest.TestCase):
    def test_exact_mixed_endings(self):
        data = b"abc\ndef\n\nend"
        for expected, endings in ((b"abc\r\ndef\n\r\nend", [1, 3]),
                                  (data, []), (data.replace(b"\n", b"\r\n"), "all")):
            p = pin(expected, endings)
            self.assertEqual(restore(data, p), expected)
            self.assertEqual(restore(expected, p), expected)
            with self.assertRaises(ValueError):
                restore(b"x"+data, p)

    def test_invalid_breaks(self):
        for bad in ([True], [0], [1, 1], [2], "none", [-1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                restore(b"x\n", pin(b"x\n", bad))

    def test_historical_ledger(self):
        root = Path(__file__).resolve().parents[1]
        raw = (root / LEDGER).read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), PIN)
        pins = json.loads(raw)
        self.assertEqual(len(pins), 21)
        for name, metadata in pins.items():
            with self.subTest(name=name):
                self.assertRegex(metadata["sha256"], "^[a-f0-9]{64}$")
                self.assertTrue(name.startswith(("tools/", "docs/validacion-amd/")))

    def test_ledger_omission_or_substitution(self):
        pins = json.loads((Path(__file__).resolve().parents[1] / LEDGER).read_bytes())
        pins.pop("tools/amd_q2.py")
        for extra in ({}, {"tools/ldlq_bench.py": pin(b"x", [])}):
            buf = io.BytesIO()
            with ZipFile(buf, "w") as z:
                z.writestr(LEDGER, json.dumps(pins | extra))
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "ledger digest"):
                export(buf.getvalue(), Path(tmp)/"new")

    def test_windows_path_collision(self):
        buf = io.BytesIO()
        ledger = json.dumps({"tools/source.py": pin(b"x", [])})
        with ZipFile(buf, "w") as z:
            z.writestr(LEDGER, ledger)
            for name in ("tools/source.py", "tools/SOURCE.py"):
                z.writestr(name, b"x")
        with patch("scripts.replay_sources.PIN", sha256(ledger.encode()).hexdigest(), create=True), \
                tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"new"
            with self.assertRaises(ValueError):
                export(buf.getvalue(), out)
            self.assertFalse(out.exists())

    def test_fresh_output_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"new"
            ledger = json.dumps({"tools/source.py": pin(b"x\r\n", [1])})
            selected = patch("scripts.replay_sources.PIN", sha256(ledger.encode()).hexdigest(), create=True)
            selected.start()
            self.addCleanup(selected.stop)
            for name in ("../outside", "tools/missing.py", "tools/source.py"):
                buf = io.BytesIO()
                with ZipFile(buf, "w") as z:
                    z.writestr(LEDGER, ledger)
                    z.writestr(name, b"x\n")
                if name != "tools/source.py":
                    with self.assertRaises(ValueError):
                        export(buf.getvalue(), out)
                    self.assertFalse(out.exists())
                    self.assertFalse((out.parent/"outside").exists())
                    continue
                export(buf.getvalue(), out)
                self.assertEqual((out / name).read_bytes(), b"x\r\n")
                with self.assertRaises(FileExistsError):
                    export(buf.getvalue(), out)
