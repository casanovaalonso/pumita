"""CPU checks for the Caldera launcher with small temporary files."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import serve_qwen_h64 as server


class ServeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Match the canonical paths used by the launcher even with an 8.3 TEMP.
        root = Path(tmp.name).resolve(strict=True)
        self.engine = root / "Caldera local.exe"
        self.model = root / "pack.basalt"
        self.profile = root / "frequency.prof"
        self.hip = root / "HIP SDK" / "bin"
        self.hip.mkdir(parents=True)
        self.header = self.hip.parent / "include/hip/hip_version.h"
        self.header.parent.mkdir(parents=True)
        self.header.write_text("#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n")
        pins = {name: sha256(b"fixture").hexdigest() for name in server.SDK_DLLS}
        self.enterContext(patch.dict(server.SDK_DLLS, pins))
        for dll in server.SDK_DLLS:
            (self.hip / dll).write_bytes(b"fixture")
        (root / "amdhip64_7.dll").write_bytes(b"fixture")
        for path in (self.engine, self.model, self.profile):
            path.write_bytes(path.name.encode())
        self.args = [
            "--local", "--engine", str(self.engine),
            "--engine-sha256", sha256(self.engine.read_bytes()).hexdigest().upper(),
            "--model", str(self.model), "--profile", str(self.profile),
            "--hip-bin", str(self.hip), "--hip-visible-devices", "3,1", "--gpu", "1",
        ]
        self.enterContext(patch.object(server, "MODEL_SIZE", self.model.stat().st_size))
        self.enterContext(patch.dict(server.DIGESTS, {
            server.MODEL: sha256(self.model.read_bytes()).hexdigest(),
            server.FREQUENCY: sha256(self.profile.read_bytes()).hexdigest(),
        }))
        self.launch = self.enterContext(patch.object(server.subprocess, "call", return_value=7))
        self.enterContext(redirect_stderr(StringIO()))

    def invoke(self, args):
        with patch.object(sys, "argv", ["serve_qwen_h64.py", *args]):
            return server.main()

    def test_archive_only_applies_to_smoke(self):
        with self.assertRaises(SystemExit):
            self.invoke([*self.args, "--historical-stdout", "archive"])
        with patch("qwen_h64_smoke.smoke", return_value=0) as regression:
            self.assertEqual(self.invoke([*self.args, "--smoke", "report",
                                          "--historical-stdout", "archive"]), 0)
            self.assertEqual(regression.call_args.kwargs["historical_stdout"], Path("archive"))
        self.launch.assert_not_called()

    def test_pack_names_are_explicit_paths_with_unchanged_integrity_checks(self):
        for pack, old, new in (
                ("uniform", "Qwen4-35B-A3B-Trellis-H64.basalt", "Qwen4-35B-A3B-Pumita-2.25bpw.basalt"),
                ("d275", "Qwen4-H64-Mixed-3x275.basalt", "Qwen4-35B-A3B-Pumita-2.75bpw.basalt")):
            with self.subTest(pack=pack), patch.object(server, "D275_SIZE", self.model.stat().st_size), \
                    patch.dict(server.DIGESTS, {server.D275: server.DIGESTS[server.MODEL]}):
                for name in (old, new):
                    path = self.model.with_name(name)
                    path.write_bytes(self.model.read_bytes())
                    args = self.args.copy()
                    args[args.index("--model")+1] = str(path)
                    self.assertEqual(self.invoke([*args, "--pack", pack, "--check-only"]), 0)
                    path.write_bytes(b"x" * path.stat().st_size)
                    with self.assertRaisesRegex(ValueError, "Unverified"):
                        self.invoke([*args, "--pack", pack, "--check-only"])

    def test_d275_verifies_separate_size_and_digest(self):
        args = [*self.args, "--pack", "d275"]
        with self.assertRaisesRegex(ValueError, "size"):
            self.invoke(args)
        with patch.object(server, "D275_SIZE", self.model.stat().st_size):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                self.invoke(args)
            with patch.dict(server.DIGESTS, {server.D275: server.DIGESTS[server.MODEL]}):
                self.assertEqual(self.invoke([*args, "--check-only"]), 0)
                self.launch.assert_not_called()
                self.assertEqual(self.invoke(args), 7)
                argv, = self.launch.call_args.args
                self.assertEqual(argv[argv.index("--eos-ids")+1], "248046")
                self.assertEqual(argv[argv.index("--ple-io")+1], "direct")
                self.assertEqual(argv[argv.index("--prefill")+1], "256")

    def test_d275_rejects_uniform_regression(self):
        with self.assertRaises(SystemExit):
            self.invoke([*self.args, "--pack", "d275", "--smoke", "new"])
        self.launch.assert_not_called()

    def test_d275_control_smoke_uses_fixed_stop_and_separate_fixture(self):
        with patch.object(server, "D275_SIZE", self.model.stat().st_size), \
             patch.dict(server.DIGESTS, {server.D275: server.DIGESTS[server.MODEL],
                                         server.CONTROL: server.DIGESTS[server.FREQUENCY]}), \
             patch("qwen_h64_smoke.smoke", return_value=0) as regression:
            args = [*self.args, "--pack", "d275", "--control", "--smoke", "report"]
            self.assertEqual(self.invoke(args), 0)
            argv = regression.call_args.args[0]
            self.assertEqual(argv[argv.index("--eos-ids")+1], "248319")
            self.assertEqual(argv[argv.index("--prefill")+1], "256")
            self.assertEqual(regression.call_args.kwargs["pack"], "d275")
            self.assertEqual(self.invoke([*args, "--historical-stdout", "archive"]), 0)
            self.assertEqual(regression.call_args.kwargs["historical_stdout"], Path("archive"))
            self.assertEqual(regression.call_args.kwargs["pack"], "d275")
            self.launch.assert_not_called()

    def test_check_only(self):
        self.assertEqual(self.invoke([*self.args, "--check-only"]), 0)
        self.launch.assert_not_called()

    def test_local_command_and_visibility(self):
        self.assertEqual(self.invoke(self.args), 7)
        argv, = self.launch.call_args.args
        self.assertEqual(argv, [
            str(self.engine), "--serve", "--model", str(self.model), "--gpu", "1",
            "--expert-profile", str(self.profile), *server.serve_command(self.engine, self.model, self.profile, 1)[8:],
        ])
        self.assertEqual(self.launch.call_args.kwargs["cwd"], self.engine.parent)
        env = self.launch.call_args.kwargs["env"]
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "3,1")
        self.assertEqual(env["PATH"].split(server.os.pathsep)[0], str(self.hip))

    def test_reject_modified_inputs(self):
        for path in (self.engine, self.profile, self.model):
            original = path.read_bytes()
            path.write_bytes(b"x" * len(original))
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Unverified"):
                self.invoke(self.args)
            path.write_bytes(original)
        self.model.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "size"):
            self.invoke(self.args)
        self.launch.assert_not_called()

    def test_invalid_options(self):
        for args in (self.args[1:], self.args[:-2], [*self.args, "--check-only", "--smoke", "new"]):
            with self.assertRaises(SystemExit):
                self.invoke(args)
        for option, value in (("--gpu", "2"), ("--gpu", "-1"),
                              ("--hip-visible-devices", "1,1"), ("--engine-sha256", "bad")):
            args = self.args.copy()
            args[args.index(option) + 1] = value
            with self.assertRaises(ValueError):
                self.invoke(args)
        self.launch.assert_not_called()

    def test_reject_wrong_sdk_version(self):
        for major, minor in ((6, 4), (7, 1), (7, 20), (8, 2)):
            self.header.write_text(f"#define HIP_VERSION_MAJOR {major}\n#define HIP_VERSION_MINOR {minor}\n")
            with self.subTest(major=major, minor=minor), self.assertRaises(ValueError):
                self.invoke([*self.args, "--check-only"])
        self.header.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.invoke(self.args)
        self.launch.assert_not_called()

    def test_reject_missing_or_conflicting_blas(self):
        library = self.hip / "libhipblaslt.dll"
        library.unlink()
        with self.assertRaisesRegex(ValueError, "libhipblaslt"):
            self.invoke(self.args)
        library.write_bytes(b"fixture")
        (self.engine.parent / library.name).write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.invoke(self.args)
        self.launch.assert_not_called()

    def test_evaluator_checks_same_runtime_and_accepts_explicit_device_zero(self):
        with patch.dict(os.environ, HIP_PATH=str(self.hip.parent), HIP_VISIBLE_DEVICES="0"):
            env = server.evaluation_environment(self.engine)
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(self.hip))
            for device in ("", "0,1", "-1", "٣"):
                with patch.dict(os.environ, HIP_VISIBLE_DEVICES=device), self.assertRaises(ValueError):
                    server.evaluation_environment(self.engine)
            (self.hip/"libhipblaslt.dll").write_bytes(b"preview")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                server.evaluation_environment(self.engine)

    def test_reject_conflicting_runtime(self):
        adjacent = self.engine.parent / "amdhip64_7.dll"
        adjacent.unlink()
        with self.assertRaisesRegex(ValueError, "beside"):
            self.invoke([*self.args, "--check-only"])
        adjacent.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.invoke([*self.args, "--check-only"])
        adjacent.write_bytes(b"fixture")
        self.assertEqual(self.invoke([*self.args, "--check-only"]), 0)
        self.launch.assert_not_called()

    def test_local_control_uses_separate_pin(self):
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.invoke([*self.args, "--control"])
        self.launch.assert_not_called()
        with patch.dict(server.DIGESTS, {server.CONTROL: server.DIGESTS[server.FREQUENCY]}):
            self.assertEqual(self.invoke([*self.args, "--control"]), 7)

    def test_no_legacy_launch(self):
        for args in ([], ["--legacy-64"], [*self.args, "--legacy-64"]):
            with self.assertRaises(SystemExit):
                self.invoke(args)
        self.launch.assert_not_called()

    def test_reject_swapped_sdk_libraries(self):
        for name in server.SDK_DLLS:
            path = self.hip / name
            path.write_bytes(b"preview")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unverified"):
                self.invoke([*self.args, "--check-only"])
            path.write_bytes(b"fixture")
        self.launch.assert_not_called()
