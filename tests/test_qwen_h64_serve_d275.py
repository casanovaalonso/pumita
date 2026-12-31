"""Profile invariants and fail-closed checks without a compiler, model or GPU."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import serve_d275 as launch


class Profiles(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(gpu=2, port=8080, caldera=Path("Caldera"), sdk=Path("sdk"),
                                    model=Path("weights/example.basalt"), profile="plain")

    def test_inherited_settings_do_not_change_model_or_device(self):
        unwanted = {"BASALT_QWEN4_MTP_BANK": "wrong", "LAB_MTP_TEST": "on", "PYTHONPATH": "x",
                    "ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3", "GPU_DEVICE_ORDINAL": "4"}
        with patch.dict(os.environ, dict(unwanted, HIP_VISIBLE_DEVICES="4")):
            env = launch.environment(self.args)
        self.assertFalse(unwanted.keys() & env.keys())
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "2")

    def test_every_profile_requires_all_experts_and_correct_bank(self):
        common = {"--expert-cache": "auto", "--adapt-swaps": "0", "--adapt-every": "0",
                  "--kv": "fp16", "--gpu": "0", "--host": "127.0.0.1", "--prefill": "256"}
        modes = {"mtp": "4", "plain": "0", "64k": "0", "dflash2": "8"}
        self.assertEqual(launch.LIMITS.keys(), modes.keys())
        original = launch.environment(self.args)
        for profile, spec in modes.items():
            self.args.profile = profile
            with self.subTest(profile=profile), patch.object(launch, "verify") as verify:
                flags, env = launch.prepare(self.args, Path("engine"), original)
                self.assertEqual(flags.count("--require-full-experts"), 1)
                self.assertEqual(flags.count("--mmap-experts"), 1)
                values = {**common, "--spec": spec, "--max-context": "70144" if profile == "64k" else "1024",
                          "--prompt-cache": "1" if profile == "64k" else "0"}
                if profile == "64k":
                    values.update({"--turn-token": "-1", "--prompt-cache-root": "0",
                                   "--checkpoint-pool-mib": "200", "--conversation-cache-min-tokens": "1048576"})
                for flag, value in values.items():
                    self.assertEqual(flags.count(flag), 1)
                    self.assertEqual(flags[flags.index(flag) + 1], value)
                verify.assert_any_call(self.args.model, launch.MODEL, 27337869990)
                if profile == "mtp":
                    verify.assert_any_call(self.args.model.with_name("cal.bin"), launch.BANK, 226492416)
                    self.assertIn("BASALT_QWEN4_MTP_BANK", env)
                else:
                    self.assertNotIn("BASALT_QWEN4_MTP_BANK", env)
        self.assertNotIn("BASALT_QWEN4_MTP_BANK", original)

    def test_incompatible_reader_stops_before_server(self):
        for rc, text in [(0, "--require-full-experts-other"), (1, "--require-full-experts"), (0, "")]:
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], rc, text)):
                with self.assertRaisesRegex(ValueError, "Rebuild Caldera"):
                    launch.require_strict_reader(Path("engine"), {})
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "--kv\n--require-full-experts\n")):
            launch.require_strict_reader(Path("engine"), {})

    def test_mismatched_hash_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "artifact"
            p.write_bytes(b"good")
            expected = hashlib.sha256(b"good").hexdigest()
            launch.verify(p, expected, 4)
            with self.assertRaisesRegex(ValueError, "size"):
                launch.verify(p, expected, 5)
            p.write_bytes(b"oops")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                launch.verify(p, expected, 4)

    def test_stale_build_records_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "h64-build.json").write_text(json.dumps({str(p / "bin/basalt.exe"): "aaa"}))
            for enabled, message in [(False, "Rebuild"), (True, "disagree")]:
                (p / "h64-config.json").write_text(json.dumps(dict(d275_prefill=enabled, cpu_avx2=False, engine_sha256="bbb")))
                with self.assertRaisesRegex(ValueError, message):
                    launch.verify_build(p, p, p)

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_recheck_before_server_and_never_serve_on_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "serve").mkdir()
            (root / "serve/server.py").touch()
            model = root / "example.basalt"
            model.touch()
            args = ["serve_d275", "--caldera", tmp, "--model", str(model), "--gpu", "2", "--build", tmp]
            guard = Mock(SYSTEM=root)
            guard.exclusive_job.side_effect = lambda: nullcontext("job")
            guard.telemetry.side_effect = lambda *_: nullcontext("read")
            self.enterContext(patch.dict(sys.modules, {"qwen_radeon_guard": guard}))
            self.enterContext(patch.dict(os.environ, HIP_PATH=tmp))
            self.enterContext(patch.object(launch, "verify_build", return_value=root / "engine"))
            self.enterContext(patch.object(launch, "require_strict_reader"))
            prepare = self.enterContext(patch.object(launch, "prepare", return_value=([], {})))
            self.enterContext(patch.object(launch.socket, "socket"))
            guard.admit.side_effect = [None, RuntimeError("low commit")]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(RuntimeError, "low commit"):
                launch.main()
            prepare.assert_called_once()
            self.assertEqual(guard.admit.call_count, 2)
            guard.supervise.assert_not_called()
            guard.admit.side_effect = None
            with patch.object(sys, "argv", args + ["--check-only"]):
                self.assertEqual(launch.main(), 0)
            guard.supervise.assert_not_called()
            with patch.object(sys, "argv", args + ["--check-files"]):
                self.assertEqual(launch.main(), 0)
            self.assertEqual(guard.telemetry.call_count, 2)
            guard.supervise.assert_not_called()


if __name__ == "__main__":
    unittest.main()
