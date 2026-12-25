import hashlib
import io
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from pumita.runtime import local


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.dict(os.environ, PUMITA_HOME=str(self.root)))
        self.bytes = b"sample"
        self.sha = hashlib.sha256(self.bytes).hexdigest()
        self.enterContext(patch.dict(local.PACKS, {"2.75": ("d275", 6, self.sha, "revision")}))

    def test_resumable_download(self):
        dest = self.root / "sample.basalt"
        part = dest.with_suffix(".partial")
        part.write_bytes(b"sam")
        for status in (200, 206):
            response = io.BytesIO(b"ple")
            response.status = status
            response.headers = {"Content-Range": "bytes 3-5/6"}
            with patch.object(local, "urlopen", return_value=response) as get:
                if status == 200:
                    with self.assertRaisesRegex(ValueError, "resume"):
                        local.download("2.75", dest)
                    self.assertFalse(dest.exists())
                    self.assertEqual(part.read_bytes(), b"sam")
                else:
                    self.assertEqual(local.download("2.75", dest).read_bytes(), self.bytes)
                self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")

    def test_reuse_and_reject_wrong_file(self):
        model = self.root / "old.basalt"
        args = Namespace(pack="2.75", action="install", caldera=None, device=1, file=model)
        with patch.object(local, "urlopen", side_effect=AssertionError):
            model.write_bytes(self.bytes)
            local.run(args)
            args.file = None
            self.assertEqual(local.run(args)["sha256"], self.sha)
            model.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                local.run(args)

    def test_device_selection(self):
        report = "device# 0\nName: Integrated\ndevice# 1\nName: AMD Radeon RX 9070 XT\n"
        report += "pciBusID: 3\npciDeviceID: 0\npciDomainID: 0\ngcnArchName: gfx1201\n"
        with patch.object(local.subprocess, "check_output", return_value=report):
            self.assertEqual(local.select_device(self.root, None), 1)
            with self.assertRaises(ValueError):
                local.select_device(self.root, 0)
        with patch.object(local, "devices", return_value={0: {}, 1: {}}):
            with self.assertRaises(ValueError):
                local.select_device(self.root, None)
