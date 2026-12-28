import errno
import hashlib
import io
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from pumita.runtime import local


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.dict(os.environ, PUMITA_HOME=str(self.root)))
        self.bytes = b"sample"
        self.sha = hashlib.sha256(self.bytes).hexdigest()
        self.enterContext(patch.dict(local.PACKS, {"2.75": ("d275", 6, self.sha, "revision")}))

    def test_resumable_download(self):
        dest = self.root / "sample.basalt"
        part = dest.with_suffix(".partial")
        part.write_bytes(b"sam")
        for status in (200, 206):
            response = io.BytesIO(b"ple")
            response.status = status
            response.headers = {"Content-Range": "bytes 3-5/6"}
            with patch.object(local, "urlopen", return_value=response) as get:
                if status == 200:
                    with self.assertRaisesRegex(ValueError, "resume"):
                        local.download("2.75", dest)
                    self.assertFalse(dest.exists())
                    self.assertEqual(part.read_bytes(), b"sam")
                else:
                    self.assertEqual(local.download("2.75", dest).read_bytes(), self.bytes)
                self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")

    def test_reuse_and_reject_wrong_file(self):
        model = self.root / "old.basalt"
        args = Namespace(pack="2.75", action="install", caldera=None, device=1, file=model)
        with patch.object(local, "urlopen", side_effect=AssertionError):
            model.write_bytes(self.bytes)
            local.run(args)
            args.file = None
            self.assertEqual(local.run(args)["sha256"], self.sha)
            model.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                local.run(args)

    def test_device_selection(self):
        report = "device# 0\nName: Integrated\ndevice# 1\nName: AMD Radeon RX 9070 XT\n"
        report += "pciBusID: 3\npciDeviceID: 0\npciDomainID: 0\ngcnArchName: gfx1201\n"
        with patch.object(local.subprocess, "check_output", return_value=report):
            self.assertEqual(local.select_device(self.root, None), 1)
            with self.assertRaises(ValueError):
                local.select_device(self.root, 0)
        with patch.object(local, "devices", return_value={0: {}, 1: {}}):
            with self.assertRaises(ValueError):
                local.select_device(self.root, None)

    def local_args(self, model=None, sha=None):
        return Namespace(
            pack="local", action="install", caldera=None, sdk=None, device=None, file=model, sha256=sha
        )

    def register_local(self):
        model = self.root / "reencoded-with-meta.basalt"
        model.write_bytes(b"local Qwen4 pack with its own meta section")
        expected = hashlib.sha256(model.read_bytes()).hexdigest()
        local.run(self.local_args(model, expected))
        # Windows runners may expose TEMP through an 8.3 alias. Registration
        # stores the canonical path even when the caller supplied that alias.
        return model.resolve(strict=True), expected

    def test_explicit_local_registration_preserves_existing_configuration(self):
        config = dict(
            models={"2.75": "official.basalt"},
            sdk="existing-sdk",
            caldera="existing-caldera",
            engine_sha256="existing-engine",
            device=1,
        )
        local.atomic(self.root / "config.json", local.canonical(config))
        with (
            patch.object(local, "download", side_effect=AssertionError("No local download")),
            patch.object(local, "urlopen", side_effect=AssertionError("No local network")),
        ):
            model, sha = self.register_local()
        actual = local.read(self.root / "config.json")
        for field in ("sdk", "caldera", "engine_sha256", "device"):
            self.assertEqual(actual[field], config[field])
        self.assertEqual(actual["models"]["2.75"], "official.basalt")
        self.assertEqual(actual["active"], "local")
        self.assertEqual(
            actual["models"]["local"],
            dict(file=str(model), bytes=model.stat().st_size, sha256=sha, origin="local", pack="d275"),
        )
        listing = local.run(Namespace(action="models"))
        self.assertFalse(listing["local"]["official"])
        self.assertEqual(listing["local"]["origin"], "local")
        self.assertIn("Custom", listing["local"]["label"])
        self.assertTrue(listing["2.75"]["official"])

    def test_local_registration_requires_file_and_digest_without_fallback(self):
        model = self.root / "local.basalt"
        model.write_bytes(self.bytes)
        for source, sha in ((None, self.sha), (model, None), (model, "xyz"), (model, "a" * 63)):
            with (
                self.subTest(source=source, sha=sha),
                patch.object(local, "download", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "requires --file"),
            ):
                local.run(self.local_args(source, sha))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            local.run(self.local_args(model, "0" * 64))
        self.assertFalse((self.root / "config.json").exists())
        local.run(self.local_args(model, self.sha.upper()))
        self.assertEqual(local.read(self.root / "config.json")["models"]["local"]["sha256"], self.sha)

    def test_official_install_cannot_override_pinned_digest(self):
        model = self.root / "different.basalt"
        model.write_bytes(b"local!")
        args = Namespace(
            pack="2.75",
            action="install",
            caldera=None,
            sdk=None,
            device=None,
            file=model,
            sha256=hashlib.sha256(b"local!").hexdigest(),
        )
        with self.assertRaisesRegex(ValueError, "official pack hashes are pinned"):
            local.run(args)
        args.sha256 = None
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            local.run(args)

    def local_launcher(self):
        model, sha = self.register_local()
        caldera = self.root / "caldera"
        engine = caldera / "bin/basalt.exe"
        profile = caldera / "data/profiles/qwen4exp-40x256.prof"
        engine.parent.mkdir(parents=True)
        profile.parent.mkdir(parents=True)
        engine.write_bytes(b"trusted engine")
        profile.write_bytes(b"control profile")
        cfg = local.read(self.root / "config.json")
        cfg.update(caldera=str(caldera), engine_sha256=local.digest(engine), sdk="existing-sdk")
        local.atomic(self.root / "config.json", local.canonical(cfg))
        self.enterContext(patch.object(local, "hip_root", return_value=self.root / "sdk"))
        select = self.enterContext(patch.object(local, "select_device", return_value=0))
        self.enterContext(patch.object(local, "engine_env", return_value={"test": "environment"}))
        self.enterContext(patch.object(local.reader, "verify_libraries"))
        self.enterContext(patch.dict(local.reader.DIGESTS, {local.reader.CONTROL: local.digest(profile)}))
        launch = self.enterContext(patch.object(local.subprocess, "run"))
        return model, sha, select, launch

    def test_local_chat_and_serve_use_existing_launcher(self):
        model, _, _, launch = self.local_launcher()
        self.enterContext(patch("socket.socket"))
        for action in ("chat", "serve"):
            local.run(Namespace(action=action, pack=None, device=None, port=8083))
            command = launch.call_args.args[0]
            self.assertEqual(command[1:3], ["serve", str(model)])
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
            self.assertEqual(command[command.index("--port") + 1], "8083")
            self.assertEqual(command[command.index("--alias") + 1], "qwen4")
            self.assertEqual("--open" in command, action == "chat")
            self.assertEqual(launch.call_args.kwargs["env"], {"test": "environment"})

    def test_bad_port_fails_before_sdk_probe_or_weight_verification(self):
        with (
            patch.object(local, "hip_root", side_effect=AssertionError("unexpected SDK probe")),
            patch.object(local, "_verified_model", side_effect=AssertionError("unexpected hash")),
            patch("socket.socket") as make_socket,
        ):
            for action in ("serve", "chat"):
                for port in (0, -1, 65536):
                    with self.assertRaisesRegex(ValueError, "1..65535"):
                        local.run(Namespace(action=action, port=port))
            make_socket.assert_not_called()
            probe = make_socket.return_value.__enter__.return_value
            for action, code, message in (("chat", errno.EADDRINUSE, "in use"), ("serve", errno.EACCES, "denied")):
                probe.bind.side_effect = OSError(code, message)
                with self.assertRaisesRegex(ValueError, rf"8081.*{message}.*--port"):
                    local.run(Namespace(action=action, port=8081))
                probe.bind.assert_called_with(("127.0.0.1", 8081))
                probe.connect.assert_not_called()
            self.assertEqual(make_socket.return_value.__exit__.call_count, 2)

    def test_local_digest_checked_before_each_launch(self):
        model, _, select, launch = self.local_launcher()
        self.enterContext(patch("socket.socket"))
        args = Namespace(action="serve", pack="local", device=None, port=8080)
        local.run(args)
        self.assertEqual(launch.call_count, 1)
        model.write_bytes(b"X" * model.stat().st_size)
        with self.assertRaisesRegex(ValueError, "Unverified H64 input"):
            local.run(args)
        self.assertEqual(launch.call_count, 1)
        self.assertEqual(select.call_count, 1)
        model.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "Invalid pack length"):
            local.run(args)

    def test_local_verify_and_benchmark_never_claim_official_parity(self):
        self.register_local()
        with (
            patch.object(local, "hip_root", side_effect=AssertionError("No runtime needed")),
            patch.object(local, "smoke", side_effect=AssertionError("No official oracle")),
        ):
            for action in ("verify", "benchmark"):
                for pack in (None, "local"):
                    with self.assertRaisesRegex(ValueError, "Local packs have no pinned regression oracle"):
                        local.run(Namespace(action=action, pack=pack, device=None))

    def test_explicit_local_load_does_not_run_regression(self):
        _, sha, _, _ = self.local_launcher()
        with patch.object(local, "smoke") as smoke:
            result = local.run(Namespace(action="verify", pack="local", device=None, mode="load"))
        self.assertTrue(smoke.call_args.kwargs["load_only"])
        self.assertEqual(result["sha256"], sha)
        self.assertTrue(result["loaded"])
        self.assertFalse(result["regression"] or result["official"])

    def test_benchmark_excludes_warmup_and_requires_a_complete_panel(self):
        model, sha, _, _ = self.local_launcher()
        cfg = local.read(self.root / "config.json")
        cfg["models"]["2.75"] = str(model)
        local.atomic(self.root / "config.json", local.canonical(cfg))
        rows = [dict(count=9999, decode_seconds=50)]
        rows.extend(dict(count=10, decode_seconds=0.25, response_seconds=0.5,
                         prefill_seconds=0.2, first_token_seconds=0.21) for _ in range(4))

        def fake_panel(command, cwd, env, out, *, pack, load_only):
            self.assertFalse(load_only)
            self.assertEqual(pack, "d275")
            out.mkdir(parents=True)
            report = dict(startup_seconds=5, requests=rows, passed=True, mode="regression")
            local.atomic(out / "result.json", local.canonical(report))

        args = Namespace(action="benchmark", pack="qwen4:2.75", device=None)
        with (
            patch.dict(local.PACKS, {"2.75": ("d275", model.stat().st_size, sha, "revision")}),
            patch.object(local, "smoke", side_effect=fake_panel),
        ):
            result = local.run(args)
            self.assertEqual(local.read(Path(result["evidence"]) / "timing.json"), result)
            self.assertEqual(result["requests"], rows[1:])
            self.assertEqual(result["tokens_per_second"], 40)
            self.assertEqual(result["startup_seconds"], 5)
            self.assertEqual(result["decode_seconds"], 1)
            self.assertFalse(result["comparison"])
            rows.pop()
            with self.assertRaisesRegex(ValueError, "four timed responses"):
                local.run(args)

    def test_parser_exposes_local_registration_and_selection(self):
        from pumita.cli import parser

        parsed = parser().parse_args(["install", "local", "--file", "custom.basalt", "--sha256", self.sha])
        self.assertEqual(
            (parsed.pack, parsed.file, parsed.sha256), ("local", Path("custom.basalt"), self.sha)
        )
        for action in ("chat", "serve", "verify", "benchmark"):
            self.assertEqual(parser().parse_args([action, "--pack", "local"]).pack, "local")
