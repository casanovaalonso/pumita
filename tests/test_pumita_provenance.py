"""CPU-only publication contracts, with content receipts and tiny test doubles."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from pumita.adapters.arrays import ArrayAdapter, example
from pumita.calibration import calibrate, load_stats
from pumita.core import ModelSpec, QuantizationConfig
from pumita.exporters.caldera import export
from pumita.pipeline import quantize, verify_export
from pumita.provenance import TABLE_SHA256, encoder_receipt
from pumita.storage import canonical, digest, fingerprint, loads


class Encoder:
    table_sha256 = TABLE_SHA256

    def encode(self, w, gram, count, codec):
        return (b"\x00\x3c" + bytes(16)) * (w.size // 64)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source = self.root / "source"
        example(source, ModelSpec(1, 1, 64, 64, 1))
        self.adapter = ArrayAdapter(source, source)
        self.stats_path = self.root / "stats.json"
        self.stats = calibrate(self.adapter, self.stats_path)
        self.encoder_file = self.root / "encoder.bin"
        self.encoder_file.write_bytes(b"CPU test double; never a production encoder")
        self.files = {"test-double": self.encoder_file}
        self.identity = fingerprint(
            dict(artifacts={"test-double": digest(self.encoder_file)}, recipe="pumita-ldlq-v1")
        )
        self.out = self.root / "out"

    def publishable_fixture(self):
        # A protocol test double can provide receipts. Real arrays cannot claim a router.
        self.adapter.router_sha256 = "a" * 64
        self.adapter.provenance = dict(
            checkpoint={"expert.npz": digest(self.adapter._weights(next(self.adapter.spec.keys())))},
            router_sha256=self.adapter.router_sha256,
            capture_identity=self.adapter.identity,
        )
        return replace(self.stats, usage="publishable", provenance=self.adapter.provenance)

    def encode(self, stats=None, **kwargs):
        return quantize(
            self.adapter,
            stats or self.stats,
            QuantizationConfig(),
            Encoder(),
            self.out,
            encoder_identity=self.identity,
            **kwargs,
        )

    def test_strict_json_rejects_nonfinite_and_overflow_anywhere(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                loads('{"ignored":[{"value":' + token + "}]}")
        self.assertEqual(loads('{"finite":1e308}')["finite"], 1e308)

    def test_cli_rejects_wrong_json_shapes_without_tracebacks(self):
        from pumita.cli import main

        self.out.mkdir()
        for value in (None, [], {"spec": []}):
            with self.subTest(value=value), redirect_stderr(io.StringIO()) as err:
                (self.out / "manifest.json").write_bytes(canonical(value))
                self.assertEqual(
                    main(
                        [
                            "export",
                            str(self.out),
                            "--caldera",
                            str(self.root),
                            "--base",
                            str(self.root),
                            "--output",
                            str(self.root / "bad"),
                        ]
                    ),
                    1,
                )
                self.assertIn("pumita export", err.getvalue())
                self.stats_path.write_bytes(canonical(value))
                self.assertEqual(main(["plan", str(self.stats_path)]), 1)
                self.assertIn("pumita plan", err.getvalue())

    def test_arrays_cannot_publish_without_real_router_provenance(self):
        with self.assertRaisesRegex(ValueError, "checkpoint, router"):
            calibrate(self.adapter, self.root / "publishable.json", publishable=True)
        self.assertFalse((self.root / "publishable.json").exists())

    def test_cli_rejects_experimental_source_before_loading_a_device(self):
        from pumita.cli import main

        with patch("pumita.cli.local.hip_root") as device, redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "quantize",
                        str(self.adapter.source),
                        "--calibration",
                        str(self.stats_path),
                        "--encoder-dir",
                        str(self.root),
                        "--output",
                        str(self.out),
                        "--publishable",
                    ]
                ),
                1,
            )
            device.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_bundled_qwen_receipt_uses_verified_files_and_captures(self):
        from test_pumita_qwen4 import Qwen4AdapterTests

        from pumita.adapters.qwen4 import Qwen4Adapter, _shards

        fixture = Qwen4AdapterTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        adapter = Qwen4Adapter(fixture.source, fixture.inventory, fixture.capture)
        # The existing tiny fixture patches the shard router constant, not the class constant.
        adapter.router_sha256 = fixture.inv["router_sha256"]
        checkpoint = {
            name: digest(fixture.source / name)
            for name in (*fixture.inv["shards"], "config.json", _shards.INDEX)
        }
        pin = patch.object(_shards, "CHECKPOINT_SHA256", fingerprint(checkpoint))
        pin.start()
        self.addCleanup(pin.stop)
        stats = calibrate(adapter, self.root / "qwen-stats.json", publishable=True)
        self.assertEqual(stats.provenance["capture_identity"], adapter.identity)
        for name, checksum in stats.provenance["checkpoint"].items():
            self.assertEqual(checksum, digest(fixture.source / name))
        self.assertEqual(load_stats(self.root / "qwen-stats.json"), stats)
        for path, offset in (
            (fixture.source / "config.json", 0),
            (fixture.source / _shards.INDEX, 0),
            (
                fixture.source / next(iter(fixture.inv["shards"])),
                fixture.inv["tensors"][fixture.gu]["offset"],
            ),
            (fixture.capture / "layer-00.bf16", 0),
        ):
            with self.subTest(path=path.name):
                stamp = path.stat()
                with path.open("r+b") as stream:
                    stream.seek(offset)
                    original = stream.read(1)
                    stream.seek(offset)
                    stream.write(bytes([original[0] ^ 1]))
                os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                with self.assertRaises(ValueError):
                    _ = adapter.provenance
                with path.open("r+b") as stream:
                    stream.seek(offset)
                    stream.write(original)
                os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    def test_experimental_history_is_readable_but_not_publishable(self):
        document = json.loads(self.stats_path.read_bytes())
        document.pop("usage")
        document.pop("provenance")
        self.stats_path.write_bytes(canonical(document))
        self.assertEqual(load_stats(self.stats_path).usage, "experimental")
        self.encode()
        self.assertEqual(verify_export(self.out)["usage"], "experimental")
        with self.assertRaisesRegex(ValueError, "Experimental artifact"):
            verify_export(self.out, publishable=True)

    def test_resume_9eb030a_run_and_receipt_schema(self):
        self.encode()
        marker = self.out / "run.json"
        legacy = json.loads(marker.read_bytes())
        # Exact pre-provenance run schema emitted by revision 9eb030a.
        legacy.pop("usage")
        legacy["calibration"].pop("usage")
        legacy["calibration"].pop("provenance")
        signature = fingerprint(legacy)
        marker.write_bytes(canonical(legacy))
        for path in self.out.rglob("receipt.json"):
            receipt = json.loads(path.read_bytes())
            receipt["fingerprint"] = signature
            path.write_bytes(canonical(receipt))
        (self.out / "manifest.json").unlink()
        manifest = self.encode()
        self.assertEqual(manifest.fingerprint, signature)
        self.assertEqual(json.loads(marker.read_bytes()), legacy)
        self.assertEqual(verify_export(self.out)["usage"], "experimental")
        with self.assertRaises(ValueError):
            self.encode(publishable=True, encoder_files=self.files)

    def test_publication_requires_publishable_calibration(self):
        with self.assertRaises(ValueError):
            self.encode(publishable=True, encoder_files=self.files)
        self.assertFalse(self.out.exists())

    def test_encoder_label_or_fake_digest_is_insufficient(self):
        for identity in ("encoder-v1", "b" * 64):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                encoder_receipt(self.files, identity)

    def test_publishable_roundtrip_and_router_tamper(self):
        stats = self.publishable_fixture()
        self.encode(stats, publishable=True, encoder_files=self.files)
        self.assertEqual(verify_export(self.out, publishable=True)["usage"], "publishable")
        run = json.loads((self.out / "run.json").read_bytes())
        run["router_sha256"] = "b" * 64
        (self.out / "run.json").write_bytes(canonical(run))
        with self.assertRaisesRegex(ValueError, "Router identity"):
            verify_export(self.out, publishable=True)

    def test_changed_encoder_file_prevents_resume(self):
        stats = self.publishable_fixture()
        self.encode(stats, publishable=True, encoder_files=self.files)
        self.encoder_file.write_bytes(b"different binary")
        with self.assertRaisesRegex(ValueError, "Encoder identity"):
            self.encode(stats, publishable=True, encoder_files=self.files)

    def test_python_export_rejects_experimental_before_converter(self):
        self.encode()
        converter = self.root / "tools/convert/pumita_moe.py"
        converter.parent.mkdir(parents=True)
        converter.write_text("# must not execute")
        base, table = self.root / "base", self.root / "table"
        base.write_bytes(b"base")
        table.write_bytes(b"table")
        with patch("pumita.exporters.caldera.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Experimental artifact"):
                export(self.out, self.root / "pack", caldera=self.root, base=base, table=table)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
