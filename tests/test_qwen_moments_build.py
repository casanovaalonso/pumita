"""CPU-only checks of the explicit moments build recipe; never load HIP."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

RECIPE = Path(__file__).resolve().parents[1] / "experiments/trellis_hip/build_qwen_moments.cmake"
CMAKE = shutil.which("cmake") or str(Path("C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"))


@unittest.skipUnless(Path(CMAKE).is_file() and __import__("os").name == "nt", "Windows CMake required")
class MomentsConfigurationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sdk = self.root / "sdk with spaces"
        for name in ("include/hip/hip_version.h", "include/rocblas/rocblas.h", "lib/rocblas.lib",
                     "lib/amdhip64.lib", "bin/amdhip64_7.dll", "bin/rocblas.dll", "bin/clang++.exe"):
            path = self.sdk / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.header = self.sdk / "include/hip/hip_version.h"
        self.header.write_text("#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n")

    def run_check(self):
        return subprocess.run([CMAKE, f"-DHIP_ROOT={self.sdk}", f"-DOUT={self.root / 'out'}",
                               "-DCHECK_ONLY=ON", "-P", str(RECIPE)], capture_output=True, text=True,
                              env={**os.environ, "HIP_PATH": str(self.sdk)})

    def test_check_does_not_build_or_create_output(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CPU-only configuration check passed", result.stdout)
        self.assertFalse((self.root / "out").exists())

    def test_missing_rocblas_rejected(self):
        (self.sdk / "lib/rocblas.lib").unlink()
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing SDK component", result.stderr)

    def test_wrong_hip_rejected(self):
        self.header.write_text("#define HIP_VERSION_MAJOR 6\n#define HIP_VERSION_MINOR 4\n")
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected HIP 7.2", result.stderr)


class StrictBuildVersions(MomentsConfigurationTests):
    def test_reject_preview_and_missing_patch_in_both_recipes(self):
        global RECIPE
        original = RECIPE
        try:
            for name in ("build_qwen_h64.cmake", "build_qwen_moments.cmake"):
                RECIPE = original.with_name(name)
                for patch_value in ("26024", "53212", None):
                    header = "#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n"
                    if patch_value:
                        header += f"#define HIP_VERSION_PATCH {patch_value}\n"
                    self.header.write_text(header)
                    with self.subTest(recipe=name, patch=patch_value):
                        result = self.run_check()
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("Expected HIP 7.2.1", result.stderr)
                self.header.write_text(header + "#define HIP_VERSION_PATCH 53211\n")
                result = self.run_check()
                self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            RECIPE = original


if __name__ == "__main__":
    unittest.main()
