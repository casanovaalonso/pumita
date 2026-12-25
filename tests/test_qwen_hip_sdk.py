"""Exact HIP 7.2.1 header and loaded-runtime checks without opening a device."""
import ctypes
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_hip_sdk as sdk


class StrictSdkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.bin / "amdhip64_7.dll").write_bytes(b"fixture")
        self.header = self.root / "include/hip/hip_version.h"
        self.header.parent.mkdir(parents=True)
        self.text = "#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n"
        self.header.write_text(self.text)
        self.module_path = self.enterContext(
            patch.object(sdk, "_loaded_runtime_path", return_value=self.bin / "amdhip64_7.dll"))

    def test_exact_header_only(self):
        self.assertEqual(sdk.check_sdk(self.bin), self.bin / "amdhip64_7.dll")
        for text in (self.text.replace("53211", "26024"), self.text.replace("53211", "53212"),
                     self.text.replace("#define HIP_VERSION_PATCH 53211\n", ""),
                     self.text + "#define HIP_VERSION_PATCH 53211\n"):
            with self.subTest(text=text):
                self.header.write_text(text)
                with self.assertRaisesRegex(ValueError, "7.2.1"):
                    sdk.check_sdk(self.bin)

    def test_loaded_runtime_must_match_exactly(self):
        for code in (70253211, 70226024, 70253212, 60450100):
            hip = Mock()
            def version(out):
                out._obj.value = code
                return 0
            hip.hipRuntimeGetVersion.side_effect = version
            with self.subTest(code=code), patch.object(ctypes, "WinDLL", return_value=hip, create=True):
                if code == 70253211:
                    self.assertEqual(sdk.load_runtime(self.bin), (hip, code))
                else:
                    with self.assertRaisesRegex(ValueError, "7.2.1"):
                        sdk.load_runtime(self.bin)

    def test_same_version_loaded_from_other_sdk_is_rejected(self):
        other = self.root / "amdhip64_7.dll"
        other.write_bytes(b"other")
        self.module_path.return_value = other
        hip = Mock()
        def version(out):
            out._obj.value = 70253211
            return 0
        hip.hipRuntimeGetVersion.side_effect = version
        with patch.object(ctypes, "WinDLL", return_value=hip, create=True):
            with self.assertRaisesRegex(ValueError, "Unexpected loaded"):
                sdk.load_runtime(self.bin)

    def test_runtime_query_error_rejected(self):
        hip = Mock()
        hip.hipRuntimeGetVersion.return_value = 1
        with patch.object(ctypes, "WinDLL", return_value=hip, create=True), self.assertRaises(ValueError):
            sdk.load_runtime(self.bin)
