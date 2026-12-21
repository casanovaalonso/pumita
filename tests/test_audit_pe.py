from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from scripts import audit_pe


def listing(*imports, delayed=(), dll=False):
    lines = ["File Type: DLL" if dll else "File Type: EXECUTABLE IMAGE",
             "8664 machine (x64)", "20B magic # (PE32+)"]
    for names, kind in ((imports, ""), (delayed, "Delay ")):
        width = 32 if kind else 20
        sizes = f"900 [  {(len(names)+1)*width:X}]" if names else "0 [  0]"
        lines.append(f"{sizes} RVA [size] of {kind}Import Directory")
    for names, kind in ((imports, ""), (delayed, "delay load ")):
        if names:
            lines += [f"  Image has the following {kind}dependencies:", ""]
            lines += ["    " + name for name in names] + [""]
    return "\n".join(lines + ["  Summary", ""])


class PackageImports(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "package with ñ"
        self.root.mkdir()
        self.add("bin/core.exe", listing("Kernel32.DLL", "ggml.dll", "vulkan-1.dll"))
        self.add("bin/GGML.DLL", listing("bcrypt.dll", dll=True, delayed=["msvcp140.DLL"]))
        self.add("bin/msvcp140.dll", listing("VCRUNTIME140.dll", dll=True))
        self.add("bin/vcruntime140.dll", listing("api-ms-win-crt-runtime-l1-1-0.dll", dll=True))

    def add(self, name, text):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def audit(self, **kwargs):
        with patch.object(audit_pe, "_run_dumpbin", side_effect=lambda tool, path: path.read_text("utf-8")):
            return audit_pe.audit_pe(self.root, dumpbin=Path(__file__), **kwargs)

    def test_plan_redist(self):
        redist = self.root.parent / "vc"
        redist.mkdir()
        (self.root / "bin/msvcp140.dll").rename(redist / "msvcp140.dll")
        (self.root / "bin/vcruntime140.dll").rename(redist / "vcruntime140.dll")
        (redist / "unused.dll").write_text("not a PE")
        result = self.audit(redist=redist)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["copy_vc"], ["msvcp140.dll", "vcruntime140.dll"])
        self.assertEqual(result["copy_vc"], result["required_vc_runtime"])
        self.assertEqual(result["files"]["bin/msvcp140.dll"]["category"], "vc_runtime")
        self.assertFalse((self.root / "bin/msvcp140.dll").exists())
        self.assertFalse(self.audit()["ok"])
        self.assertNotIn(str(redist), str(result))
        (redist / "vcruntime140.dll").unlink()
        self.assertFalse(self.audit(redist=redist)["ok"])

    def test_plan_does_not_search_for_non_vc(self):
        redist = self.root.parent / "vc"
        redist.mkdir()
        (self.root / "bin/GGML.DLL").rename(redist / "ggml.dll")
        result = self.audit(redist=redist)
        self.assertFalse(result["ok"])
        self.assertEqual(result["copy_vc"], [])
        self.assertIn("ggml.dll", result["missing"])

    def test_graph(self):
        data = self.audit()
        self.assertTrue(data["ok"], data["errors"])
        self.assertEqual(len(data["files"]), 4)
        self.assertEqual(data["external"]["driver_runtime"], ["vulkan-1.dll"])
        self.assertIn("kernel32.dll", data["external"]["windows"])
        self.assertNotIn("msvcp140.dll", data["external"]["windows"])
        self.assertEqual(data["files"]["bin/GGML.DLL"]["delay"], ["msvcp140.dll"])
        self.assertNotIn(str(self.root), str(data))
        self.assertEqual(json.dumps(data), json.dumps(self.audit()))

    def test_missing_transitive_runtime(self):
        (self.root / "bin/vcruntime140.dll").unlink()
        data = self.audit()
        self.assertFalse(data["ok"])
        self.assertEqual(data["missing"], ["vcruntime140.dll"])

    def test_delay_not_found_in_application_directory(self):
        (self.root / "bin/msvcp140.dll").rename(self.root / "msvcp140.dll")
        data = self.audit()
        self.assertFalse(data["ok"])
        self.assertIn("msvcp140.dll", data["missing"])

    def test_ambiguous_or_shadowed(self):
        for name in ["more/ggml.dll", "bin/KERNEL32.dll", "bin/vulkan-1.dll"]:
            with self.subTest(name=name):
                self.add(name, listing(dll=True))
                self.assertFalse(self.audit()["ok"])
                (self.root / name).unlink()

    def test_unknown_or_suspicious(self):
        for name in ["other.dll", "api-ms-win-crt-fake-l1-1-0.dll", r"C:\evil.dll",
                     "../escape.dll", "missing.pyd", "msvcp140d.dll"]:
            with self.subTest(name=name):
                self.add("bin/GGML.DLL", listing(name, dll=True))
                result = self.audit()
                self.assertFalse(result["ok"])
                self.assertNotIn(r"C:\evil", str(result))

    def test_unrecognized_output(self):
        normal = listing("kernel32.dll", delayed=["a.dll"])
        for bad in ["", normal.replace("8664", "14C"), normal.replace("20B", "10B"),
                    normal.replace("delay load", "unexpected"), normal.replace("    a.dll", ""),
                    normal.replace("EXECUTABLE IMAGE", "DLL"), normal + "\nwarning LNK4003"]:
            with self.subTest(bad=bad):
                self.add("bin/core.exe", bad)
                self.assertFalse(self.audit()["ok"])

    def test_hidden_runtime(self):
        # A partial listing can retain a valid name and still lose the last descriptor.
        for delayed in (True, False):
            with self.subTest(delayed=delayed):
                names = ["kernel32.dll", "omitted.dll"]
                full = listing(delayed=names) if delayed else listing(*names)
                self.add("bin/core.exe", full.replace("    omitted.dll", ""))
                self.assertFalse(self.audit()["ok"])

    def test_reject_empty(self):
        (self.root / "bin/core.exe").unlink()
        self.assertFalse(self.audit()["ok"])


if __name__ == "__main__":
    unittest.main()
