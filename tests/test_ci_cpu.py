"""Regression checks for the narrow Windows PR job. Also runs the explicit CPU suite."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/quant-ci.yml"
SUITES = ("test_ci_cpu", "test_release", "test_release_notices", "test_audit_pe",
          "test_source_lock", "test_package_budget")
CPU_FILES = """
    .github/workflows/quant-ci.yml CMakeLists.txt THIRD_PARTY_NOTICES.md
    deps/sources.lock.json include/quant_amd/quant.h
    scripts/audit_pe.py scripts/check-release.py scripts/ci-cpu.ps1
    scripts/release_gate.py scripts/verify_sources.py
    src/quant/codec.cpp src/quant/codec.hpp src/quant/context.cpp
    src/quant/file_digest.hpp src/quant/range.hpp src/quant/staging.hpp
    tests/gguf_digest.cpp tests/gguf_staging.cpp tests/quant_codec.cpp
    tools/bench_package.py
""".split() + [f"tests/{name}.py" for name in SUITES]


class CpuJob(unittest.TestCase):
    def test_hosted_pr_only(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertRegex(workflow, r"(?m)^on: \[pull_request\]$")
        self.assertEqual(re.findall(r"(?m)^\s*runs-on: (.+)$", workflow), ["windows-2025"])
        self.assertRegex(workflow, r"(?m)^permissions:\n  contents: read$")
        self.assertNotRegex(workflow.lower(), r"pull_request_target|self-hosted|secrets\.|: write|\$\{\{")
        actions = re.findall(r"(?m)^\s*(?:- )?uses: (.+)$", workflow)
        self.assertEqual(actions, ["actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd"])
        self.assertIn("persist-credentials: false", workflow)
        self.assertIn("sparse-checkout-cone-mode: false", workflow)
        self.assertIn("scripts/ci-cpu.ps1", workflow)

    def check_checkout(self, workflow):
        # Compare the entire block, including indentation and unmatched patterns.
        self.assertEqual(workflow.count("with:"), 1)
        settings = workflow.split("        with:\n", 1)[-1].split("\n      - name:", 1)[0]
        expected = ["          " + option for option in (
            "persist-credentials: false", "fetch-depth: 1", "lfs: false", "submodules: false",
            "sparse-checkout-cone-mode: false", "sparse-checkout: |")]
        expected.extend("            /" + path for path in sorted(CPU_FILES))
        self.assertEqual(settings.splitlines(), expected)
        return CPU_FILES

    def test_no_extra_downloads(self):
        source = WORKFLOW.read_text(encoding="utf-8")
        for old, new in (("lfs: false", "lfs: true"), ("submodules: false", "submodules: true"),
                         ("sparse-checkout: |", "sparse-checkout: |\n            relative/*"),
                         ("sparse-checkout: |", "sparse-checkout: |\n            /results/sample.json")):
            with self.subTest(change=new), self.assertRaises(AssertionError):
                self.check_checkout(source.replace(old, new))

    def test_missing_runner_cache_fails_without_path_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(["pwsh", "-NoProfile", "-File", ROOT / "scripts/ci-cpu.ps1",
                                     "-Python", "unavailable-python-for-test.exe"],
                                    env=dict(os.environ, GITHUB_ACTIONS="true", RUNNER_TOOL_CACHE=tmp),
                                    capture_output=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"RUNNER_TOOL_CACHE", result.stderr)

    def test_sparse_cpu_inventory(self):
        paths = self.check_checkout(WORKFLOW.read_text(encoding="utf-8"))
        lock = json.loads((ROOT / "deps/sources.lock.json").read_bytes())["files"]["project"]
        self.assertTrue({f"tests/{name}.py" for name in SUITES} <= set(paths))
        for name in paths:
            with self.subTest(path=name):
                self.assertRegex(name, r"^[A-Za-z0-9._/-]+\.(?:cpp|hpp|h|py|ps1|yml|md|txt|json)$")
                path = ROOT / name
                self.assertTrue(path.resolve().is_relative_to(ROOT))
                data = path.read_bytes()
                if path.suffix in (".cpp", ".hpp", ".h") or name in lock:
                    self.assertEqual(hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(), lock[name])
                if path.suffix == ".py":
                    compile(data, name, "exec")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    suite = unittest.TestSuite()
    for name in SUITES:
        cases = unittest.defaultTestLoader.loadTestsFromName(name)
        if not cases.countTestCases():
            raise SystemExit(f"No CPU tests found in {name}")
        suite.addTests(cases)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(int(not result.wasSuccessful() or bool(result.skipped)))
