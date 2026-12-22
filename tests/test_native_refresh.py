"""Incremental native build checks without running the encoder or calibrator."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import call, patch

import quantize as cli


class NativeRefresh(unittest.TestCase):
    def test_existing_binary_still_checks_build_inputs(self):
        for target, filename, folder, options in [
                ("nano_vulkan", "nano_vulkan.dll", "Release", ()),
                ("quant-amd-calibrate", "quant-amd-calibrate.exe", "",
                 ("-DQUANT_GGUF_CALIBRATION=ON",))]:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                build = root / "build" / target
                binary = build / folder / filename
                binary.parent.mkdir(parents=True)
                binary.touch()
                with patch.object(cli, "ROOT", root), patch.object(cli.shutil, "which", return_value="cmake"), \
                        patch.object(cli.subprocess, "run") as run:
                    self.assertEqual(cli.native(target, filename, *options), binary)
                    self.assertEqual(run.call_args_list, [
                        call(["cmake", "-S", root, "-B", build, "-DBUILD_TESTING=OFF",
                              "-DCMAKE_BUILD_TYPE=Release", *options], check=True),
                        call(["cmake", "--build", build, "--config", "Release",
                              "--target", target], check=True),
                    ])
                    run.side_effect = [None, subprocess.CalledProcessError(1, "cmake")]
                    with self.assertRaises(subprocess.CalledProcessError):
                        cli.native(target, filename, *options)
