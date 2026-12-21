"""Offline checks for the native PowerShell relocation probe."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/test-portable.ps1"


@unittest.skipUnless(sys.platform == "win32" and shutil.which("powershell.exe"), "Windows PowerShell")
class Relocate(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())) / "portable test á ñ"
        self.home.mkdir()
        self.archive = self.home/"core.zip"
        self.out = self.home/"nueva carpeta"

    def stage(self, extra=None, omit=None):
        with zipfile.ZipFile(self.archive, "x") as z:
            for name in ("bin/quant-amd.exe", "bin/ggml-base.dll", "bin/msvcp140.dll",
                         "bin/vcruntime140.dll", "bin/vcruntime140_1.dll"):
                if name == omit:
                    continue
                z.writestr(name, name.encode())
            if extra:
                z.writestr(extra, b"unwanted")
        return sha256(self.archive.read_bytes()).hexdigest()

    def invoke(self, pin, success=False):
        result = subprocess.run([shutil.which("pwsh") or "powershell.exe", "-NoProfile", "-NonInteractive", "-File", SCRIPT,
                                 "-Archive", self.archive, "-Sha256", pin, "-OutDir", self.out,
                                 "-VerifyOnly"], capture_output=True, timeout=30)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"portable:", result.stderr)

    def test_external_digest_and_existing_destination(self):
        pin = self.stage()
        self.invoke("0"*64)
        self.assertFalse(self.out.exists())
        self.invoke(pin, True)
        target = self.out/"bin/quant-amd.exe"
        self.assertEqual(target.read_bytes(), b"bin/quant-amd.exe")
        target.write_bytes(b"prior trial")
        self.invoke(pin)
        self.assertEqual(target.read_bytes(), b"prior trial")

    def test_reject_incomplete_runtime(self):
        self.invoke(self.stage(omit="bin/vcruntime140_1.dll"))
        self.assertFalse(self.out.exists())

    def test_reject_soft_hyphen_in_name(self):
        self.invoke(self.stage("bin/msvcp140\u00ad.dll"))
        self.assertFalse(self.out.exists())

    def test_no_traversal(self):
        self.invoke(self.stage("../escape"))
        self.assertFalse((self.home/"escape").exists())
        self.assertFalse(self.out.exists())

    def test_no_shadowing(self):
        self.invoke(self.stage("bin/vulkan-1.dll"))
        self.assertFalse(self.out.exists())

    def test_no_case_collision(self):
        self.invoke(self.stage("bin/GGML-base.dll"))
        self.assertFalse(self.out.exists())
