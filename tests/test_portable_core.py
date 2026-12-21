"""Exercise the local package writer with an isolated, synthetic PE auditor."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/package.ps1"
AUDITOR = """
from hashlib import sha256
VC_RUNTIME = {"msvcp140.dll", "vcruntime140.dll", "concrt140.dll"}

def audit_pe(root, *, redist=None, dumpbin=None):
    names = ["msvcp140.dll", "vcruntime140.dll"]
    ok = not (redist is None and (root/"bin/ggml-base.dll").read_bytes() == b"bad-stage")
    if redist and (root/"bin/ggml-base.dll").read_bytes() == b"hidden":
        ok = False
    files = {}
    for name in ["quant-amd.exe", "ggml-base.dll"] + names:
        path = (redist if redist and name in names else root/"bin") / name
        if not path.is_file():
            ok = False
            continue
        data = path.read_bytes()
        files["bin/"+name] = dict(bytes=len(data), sha256=sha256(data).hexdigest(),
                                   category="vc_runtime" if name in names else "application",
                                   normal=["vcruntime140.dll"] if name=="msvcp140.dll" else [],
                                   delay=[])
    return dict(ok=ok, files=files, errors=[] if ok else ["unresolved test dependency"],
                missing=[], copy_vc=names if redist else [], required_vc_runtime=names,
                external=dict(windows=["kernel32.dll"], driver_runtime=["vulkan-1.dll"]))
"""


@unittest.skipUnless(sys.platform == "win32" and shutil.which("pwsh"),
                     "requires native Windows and PowerShell 7 (pwsh)")
class Portable(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())) / "portable test á ñ"
        self.root = self.base/"install"
        self.vc = self.base/"VC/Redist/MSVC/14.50.35710/x64/Microsoft.VC145.CRT"
        self.out = self.base/"output"
        self.vc.mkdir(parents=True)
        (self.root/"bin").mkdir(parents=True)
        for name in ("quant-amd.exe", "ggml-base.dll"):
            (self.root/"bin"/name).write_bytes(name.encode())
        self.pin_ggml()
        for name in ("msvcp140.dll", "vcruntime140.dll", "concrt140.dll", "kernel32.dll"):
            (self.vc/name).write_bytes(name.encode())
        shutil.copyfile(SCRIPT, self.base/"package.ps1")
        shutil.copyfile(SCRIPT.with_name("package_core.py"), self.base/"package_core.py")
        (self.base/"audit_pe.py").write_text(AUDITOR, encoding="utf-8")

    def pin_ggml(self):
        digest = hashlib.sha256((self.root/"bin/ggml-base.dll").read_bytes()).hexdigest()
        (self.root/"bin/quant-amd.exe").write_bytes(b"synthetic " + digest.encode("ascii"))

    def invoke(self, out=None, *, reject=False):
        result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", self.base/"package.ps1",
                                 "-Root", self.root, "-Redist", self.vc, "-Python", sys.executable,
                                 "-OutDir", out or self.out], capture_output=True, timeout=30)
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.out/"inventory.json").exists())
            self.assertFalse((self.out/"quant-amd-core.zip").exists())
        else:
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_missing_transitive_runtime(self):
        (self.vc/"vcruntime140.dll").unlink()
        self.invoke(reject=True)

    def test_ggml_mismatch(self):
        with (self.root/"bin/ggml-base.dll").open("ab") as stream:
            stream.write(b"x")
        self.invoke(reject=True)

    def test_extra_install_file(self):
        (self.root/"bin/extra.txt").write_bytes(b"developer-only")
        self.invoke(reject=True)

    def test_separate_destination(self):
        redist_files = set(self.vc.iterdir())
        self.invoke(self.root/"output", reject=True)
        self.invoke(self.vc/"output", reject=True)
        self.invoke(self.root/"bin"/"nested"/"trial", reject=True)
        self.assertEqual(list(self.root.iterdir()), [self.root/"bin"])
        self.assertEqual({p.name for p in (self.root/"bin").iterdir()}, {"ggml-base.dll", "quant-amd.exe"})
        self.assertEqual(set(self.vc.iterdir()), redist_files)

    def test_reaudit_staging(self):
        (self.root/"bin/ggml-base.dll").write_bytes(b"bad-stage")
        self.pin_ggml()
        self.invoke(reject=True)
        self.assertFalse(self.out.exists())

    def test_late_process_failure(self):
        (self.base/"audit_pe.py").write_text(
            AUDITOR + "\nimport atexit, os\natexit.register(lambda: os._exit(17))\n", encoding="utf-8")
        self.invoke(reject=True)
        self.assertFalse(self.out.exists())

    def test_wrong_architecture(self):
        x86 = self.base/"x86"/"Microsoft.VC145.CRT"
        shutil.copytree(self.vc, x86)
        self.vc = x86
        self.invoke(reject=True)

    def test_unresolved_import(self):
        (self.root/"bin/ggml-base.dll").write_bytes(b"hidden")
        self.pin_ggml()
        self.invoke(reject=True)

    def test_no_overwrite(self):
        self.out.mkdir()
        (self.out/"keep.txt").write_bytes(b"existing")
        self.invoke(reject=True)
        self.assertEqual((self.out/"keep.txt").read_bytes(), b"existing")

    def test_reproducible_local_archive(self):
        self.invoke()
        second = self.base/"second"
        self.invoke(second)
        for name in ("inventory.json", "quant-amd-core.zip"):
            self.assertEqual((self.out/name).read_bytes(), (second/name).read_bytes())
        raw = (self.out/"inventory.json").read_bytes()
        self.assertNotIn(str(self.base).encode(), raw)
        self.assertNotIn(b":\\\\", raw)
        inv = json.loads(raw)
        self.assertFalse(inv["publishable"])
        self.assertEqual(inv["status"], "local_trial")
        archive = self.out/"quant-amd-core.zip"
        self.assertEqual(inv["zip_sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
        self.assertEqual(inv["zip_bytes"], archive.stat().st_size)
        expected = sorted(["bin/"+n for n in ("quant-amd.exe", "ggml-base.dll",
                                              "msvcp140.dll", "vcruntime140.dll")])
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.namelist(), expected)
            self.assertEqual(sorted(inv["files"]), expected)
            self.assertEqual(inv["installed_bytes"], sum(len(z.read(n)) for n in expected))
            for name in expected:
                data = z.read(name)
                self.assertEqual(data, (self.out/"core"/name).read_bytes())
                self.assertEqual(len(data), inv["files"][name]["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), inv["files"][name]["sha256"])
