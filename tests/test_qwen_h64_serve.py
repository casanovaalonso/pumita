"""CPU checks for the Caldera launcher with small temporary files."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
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
        root = Path(tmp.name)
        self.engine = root / "Caldera local.exe"
        self.model = root / "pack.basalt"
        self.profile = root / "frequency.prof"
        self.hip = root / "HIP bin"
        self.hip.mkdir()
        for dll in ("amdhip64_6.dll", "hipblaslt.dll"):
            (self.hip / dll).write_bytes(b"fixture")
        (root / "amdhip64_6.dll").write_bytes(b"fixture")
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

    def test_check_only(self):
        self.assertEqual(self.invoke([*self.args, "--check-only"]), 0)
        self.launch.assert_not_called()

    def test_local_command_and_visibility(self):
        self.assertEqual(self.invoke(self.args), 7)
        argv, = self.launch.call_args.args
        self.assertEqual(argv, [
            str(self.engine), "--serve", "--model", str(self.model), "--gpu", "1",
            "--expert-profile", str(self.profile), *server.command()[8:],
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

    def test_reject_conflicting_runtime(self):
        adjacent = self.engine.parent / "amdhip64_6.dll"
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

    def test_pinned_defaults_and_full_check(self):
        with patch.object(server, "verify") as verify:
            self.assertEqual(self.invoke([]), 7)
            verify.assert_called_once_with(False, False)
            self.assertEqual(self.launch.call_args.args[0], server.command())
            self.assertEqual(self.launch.call_args.kwargs["env"]["HIP_VISIBLE_DEVICES"], "1")
            self.launch.reset_mock()
            self.assertEqual(self.invoke(["--control", "--check-only"]), 0)
            verify.assert_called_with(True, True)
            self.launch.assert_not_called()
