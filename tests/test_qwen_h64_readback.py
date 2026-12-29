"""Synthetic CPU-only coverage for serial physical H64 readback orchestration."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_h64_readback as readback
from qwen_bf16_run import BASE_HEADER, TABLE_SHA256

GOOD = ("real_layer experts=256 inputs=unit prompt_bitwise_fp16=805306368\n"
        "SwiGLU count=131072 max_abs=4e-7 max_rel=1.3 relative_l2=1.2e-7\n"
        "down count=524288 max_abs=1e-7 max_rel=0.7 relative_l2=1.5e-7\nPASS\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ReadbackTests(unittest.TestCase):
    def fixture(self, root, *, text=GOOD, fail=None):
        # Windows runners may give tempfile an 8.3 alias for the user profile.
        root = root.resolve(strict=True)
        caldera, build, banks, out = (root/name for name in ("caldera", "build", "banks", "out"))
        convert = caldera/"tools/convert"
        for folder in (convert, build, banks):
            folder.mkdir(parents=True)
        (convert/"trellis_h64_fixture.py").write_bytes(b"synthetic converter")
        (convert/"helper.py").write_bytes(b"synthetic helper")
        reader = build/"trellis_h64_grouped.exe"
        reader.write_bytes(b"synthetic amdhip64_7.dll")
        receipt = {str(reader): readback.digest(reader)}
        receipt.update({str(root/name): value for name, value in readback.SDK_DLLS.items()})
        (build/"h64-build.json").write_text(json.dumps(receipt))
        manifest = dict(format="trellis-h64-circular-v1", table_sha256=TABLE_SHA256,
                        base_header_sha256=BASE_HEADER, layers={})
        for layer in range(40):
            raw = layer.to_bytes(4, "little")
            (banks/f"layer-{layer:02}.bin").write_bytes(raw)
            manifest["layers"][str(layer)] = sha(raw)
        (banks/"manifest.json").write_text(json.dumps(manifest))
        args = SimpleNamespace(caldera=caldera, build=build, banks=banks, out=out)
        self.enterContext(patch.object(readback, "BANK_BYTES", 4))
        env = self.enterContext(patch.object(readback, "evaluation_environment",
                                            return_value={"HIP_VISIBLE_DEVICES": "0", "HIP_PATH": "synthetic721"}))
        calls = []

        def run(argv, **kwargs):
            calls.append(argv)
            if argv[0] == sys.executable:
                self.assertEqual(argv[1], "-EBs")
                self.assertEqual(kwargs["cwd"], convert)
                fixture = Path(argv[-1])
                fixture.write_bytes(b"synthetic fixture")
                kwargs["stdout"].write(b"fixture created\n")
                if fail == "convert":
                    fixture.with_name(".fixture.basalt."+"a"*32+".partial").write_bytes(b"partial")
                    return SimpleNamespace(returncode=1)
                if fail == "mutate_reader":
                    reader.write_bytes(b"changed")
                if fail == "mutate_helper":
                    (convert/"helper.py").write_bytes(b"changed")
                if fail == "timeout":
                    raise subprocess.TimeoutExpired(argv, 600)
            else:
                self.assertEqual(argv[0], str(reader))
                self.assertEqual(argv[1], "--real-layer")
                self.assertEqual(len(argv), 3)
                self.assertEqual(kwargs["cwd"], build)
                kwargs["stdout"].write(text.encode())
                if fail == "reader":
                    return SimpleNamespace(returncode=2)
            return SimpleNamespace(returncode=0)

        self.enterContext(patch.object(readback.subprocess, "run", side_effect=run))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        return args, calls, env

    def test_metrics_and_default_inputs_contract(self):
        result = readback.checked_output(GOOD)
        self.assertEqual(result["experts"], 256)
        self.assertEqual(result["prompt_bitwise_fp16"], 805306368)
        self.assertEqual(result["metrics"]["down"]["relative_l2"], 1.5e-7)

    def test_rejects_bad_readback(self):
        for text in ("", GOOD.replace("PASS", "FAIL"), GOOD+"PASS\n", GOOD+"ERROR\n",
                     GOOD.replace("experts=256", "experts=255"), GOOD.replace("inputs=unit", "inputs=provided"),
                     "real_layer experts=255 inputs=unit prompt_bitwise_fp16=805306368\n"+GOOD,
                     GOOD.replace("805306368", "805306367"), GOOD.replace("131072", "1"),
                     GOOD.replace("1.5e-7", "nan"), GOOD.replace("1.5e-7", "inf"),
                     GOOD.replace("1.5e-7", "-1"), GOOD.replace("1.5e-7", "oops"),
                     GOOD.replace("down count=524288", "other count=524288")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                readback.checked_output(text)

    def test_all_40_are_serial_with_receipts_and_no_temporary_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, calls, env = self.fixture(Path(tmp))
            report = readback.run(args)
            self.assertTrue(report["passed"])
            self.assertEqual(len(calls), 80)
            self.assertEqual(len(report["layers"]), 40)
            self.assertEqual(env.call_count, 41)
            self.assertEqual(json.loads((args.out/"run.json").read_bytes()), report)
            for i, rec in enumerate(report["layers"]):
                self.assertTrue(rec["passed"])
                self.assertEqual(rec["layer"], i)
                self.assertEqual(calls[i*2][calls[i*2].index("--layer")+1], str(i))
                self.assertEqual(json.loads((args.out/f"layer-{i:02}.json").read_bytes()), rec)
                self.assertEqual(rec["readback"]["log_sha256"], sha(GOOD.encode()))
                self.assertTrue(rec["fixture_sha256"])
            self.assertEqual(list(args.out.glob("fixture-*")), [])
            self.assertEqual(len(list(args.banks.glob("layer-*.bin"))), 40)

    def test_stops_and_keeps_failed_evidence(self):
        for failure in ("convert", "reader", "mutate_reader", "mutate_helper", "timeout", "bad_output"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                args, calls, _ = self.fixture(Path(tmp), text=GOOD if failure != "bad_output" else "FAIL\n",
                                               fail=failure)
                with self.assertRaises((ValueError, RuntimeError, subprocess.TimeoutExpired)):
                    readback.run(args)
                report = json.loads((args.out/"run.json").read_bytes())
                self.assertFalse(report["passed"])
                self.assertEqual(len(report["layers"]), 1)
                self.assertFalse(report["layers"][0]["passed"])
                self.assertIn("error", report["layers"][0])
                self.assertIn("log_sha256", report["layers"][0]["convert"])
                self.assertLessEqual(len(calls), 2)
                self.assertFalse((args.out/"layer-01.json").exists())
                self.assertEqual(list(args.out.glob("fixture-*")), [])
                self.assertEqual(len(list(args.banks.glob("layer-*.bin"))), 40)

    def test_rejects_bank_or_manifest_tampering_before_commands(self):
        for corrupt in ("bank", "manifest", "size"):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as tmp:
                args, calls, _ = self.fixture(Path(tmp))
                if corrupt == "manifest":
                    (args.banks/"manifest.json").write_text("{}")
                else:
                    (args.banks/"layer-00.bin").write_bytes(b"oops" if corrupt == "bank" else b"x")
                with self.assertRaises(ValueError):
                    readback.run(args)
                self.assertEqual(calls, [])
                self.assertFalse(json.loads((args.out/"run.json").read_bytes())["passed"])

    def test_rejects_wrong_reader_build_or_sdk(self):
        for corrupt in ("reader", "sdk", "old_import", "missing_receipt"):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as tmp:
                args, calls, _ = self.fixture(Path(tmp))
                receipt_path = args.build/"h64-build.json"
                receipt = json.loads(receipt_path.read_bytes())
                reader = args.build/"trellis_h64_grouped.exe"
                if corrupt == "reader":
                    reader.write_bytes(b"changed")
                elif corrupt == "sdk":
                    key = next(key for key in receipt if key.endswith("amdhip64_7.dll"))
                    receipt[key] = "0"*64
                elif corrupt == "old_import":
                    reader.write_bytes(b"amdhip64_6.dll amdhip64_7.dll")
                    receipt[str(reader)] = readback.digest(reader)
                if corrupt == "missing_receipt":
                    receipt_path.unlink()
                else:
                    receipt_path.write_text(json.dumps(receipt))
                with self.assertRaises((ValueError, FileNotFoundError)):
                    readback.run(args)
                self.assertEqual(calls, [])
                self.assertFalse(json.loads((args.out/"run.json").read_bytes())["passed"])

    def test_sdk_environment_failure_keeps_evidence_and_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, calls, _ = self.fixture(Path(tmp))
            with patch.object(readback, "evaluation_environment", side_effect=ValueError("SDK mismatch")):
                with self.assertRaisesRegex(ValueError, "SDK mismatch"):
                    readback.run(args)
            self.assertEqual(calls, [])
            self.assertIn("SDK mismatch", json.loads((args.out/"run.json").read_bytes())["error"])

    def test_refuses_existing_or_overlapping_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, calls, _ = self.fixture(Path(tmp))
            for out in (args.banks, args.build/"readback", args.caldera/"readback"):
                args.out = out
                with self.assertRaises(ValueError):
                    readback.run(args)
            args.out = Path(tmp)/"existing"
            args.out.mkdir()
            marker = args.out/"keep.txt"
            marker.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError):
                readback.run(args)
            self.assertEqual(marker.read_bytes(), b"preserve")
            self.assertEqual(calls, [])

    def test_cleanup_refuses_unrelated_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"owned"
            folder.mkdir()
            unrelated = folder/"keep.txt"
            unrelated.write_bytes(b"preserve")
            with self.assertRaises(ValueError):
                readback.clean_fixture(folder)
            self.assertEqual(unrelated.read_bytes(), b"preserve")
