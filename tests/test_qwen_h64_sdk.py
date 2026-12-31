"""Exercise SDK selection and staging without running a compiler or GPU."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from build_qwen_caldera import stage_runtime, toolchain


class ToolchainTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.sdk = self.root/"sdk with spaces"
        self.runtime = self.sdk/"bin/amdhip64_7.dll"
        for path in ("bin/amdhip64_7.dll", "bin/libhipblaslt.dll", "bin/amd_comgr0702.dll", "lib/amdhip64.lib",
                     "lib/llvm/bin/clang.exe", "lib/llvm/bin/clang++.exe",
                     "lib/cmake/hip/hip-config.cmake", "lib/cmake/hipblaslt/hipblaslt-config.cmake",
                     "include/hip/hip_version.h"):
            p = self.sdk/path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"sdk")
        (self.sdk/"lib/llvm/amdgcn/bitcode").mkdir(parents=True)
        (self.sdk/"include/hip/hip_version.h").write_text(
            "#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n")

    def test_isolated_compiler(self):
        before = os.environ.copy()
        env, runtime = toolchain(self.sdk)
        self.assertEqual(os.environ.copy(), before)
        self.assertEqual(self.runtime, runtime)
        self.assertEqual(env["HIP_PLATFORM"], "amd")
        self.assertEqual(Path(env["HIPCXX"]), self.sdk/"lib/llvm/bin/clang++.exe")
        self.assertEqual(Path(env["PATH"].split(os.pathsep)[0]), self.sdk/"bin")
        self.assertIn(f'"--rocm-path={self.sdk.as_posix()}"', env["HIPFLAGS"])
        (self.sdk/"lib/cmake/hipblaslt/hipblaslt-config.cmake").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            toolchain(self.sdk)

    def test_configure_only_stages_the_diagnostic_runtime(self):
        from unittest.mock import patch
        import build_qwen_caldera as builder
        source, build = self.root/"caldera", self.root/"diagnostics"
        (source/"cmake").mkdir(parents=True)
        (source/"cmake/trellis_h64_mode.cmake").touch()
        build.mkdir()
        argv = ["build", "--sdk", str(self.sdk), "--caldera", str(source),
                "--out", str(build), "--configure-only"]
        def configure(command, **kwargs):
            reset = command.index("-UBASALT_H64_PREFILL_EXACT")
            self.assertEqual(command[reset+1], "-DBASALT_H64_PREFILL_EXACT=OFF")
            reset = command.index("-UBASALT_H64_PREFILL_D275")
            self.assertEqual(command[reset+1], "-DBASALT_H64_PREFILL_D275=OFF")
            (build/"CMakeCache.txt").write_text("BASALT_H64_PREFILL_EXACT:BOOL=OFF\nBASALT_H64_PREFILL_D275:BOOL=OFF\n")

        with patch.object(sys, "argv", argv), patch.object(builder.subprocess, "run", side_effect=configure) as invoke:
            builder.main()
            invoke.assert_called_once()
        self.assertEqual((build/self.runtime.name).read_bytes(), self.runtime.read_bytes())
        self.assertFalse((source/"bin").exists())

    def test_do_not_replace_existing_runtime(self):
        stage_runtime(self.runtime, self.root)
        staged = self.root/self.runtime.name
        self.assertEqual(staged.read_bytes(), b"sdk")
        stage_runtime(self.runtime, self.root)
        staged.write_bytes(b"different runtime")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            stage_runtime(self.runtime, self.root)
        self.assertEqual(staged.read_bytes(), b"different runtime")
