"""Synthetic V03 artifacts. No model or dataset is opened."""
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evaluation import matrix as m
from evaluation import overlays as o
from evaluation.manifest import digest, file_digest


class Overlay(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "A0.gguf"
        self.dest = self.root / "E.gguf"
        layout = {}
        original = b"\x00\x3c" + bytes(16)
        alt = original[:-1] + b"\x08"
        self.image = bytearray(b"tokenizer".ljust(32))
        for layer in range(36):
            for p in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{p}.weight"
                fixed = name in m.REF["fixed_q4_0"]
                size = 2048 * (36 if fixed else 18)
                layout[name] = ("Q4_0" if fixed else "TRELLIS2", len(self.image), size)
                self.image.extend(bytes(size) if fixed else original*2048)
        ffn = len(self.image)-32
        self.image.extend(b"trailer")
        self.source.write_bytes(self.image)
        self.sha = file_digest(self.source)
        self.enterContext(patch.multiple(m, WIDTH=64, INTERMEDIATE=2048))
        self.enterContext(patch.dict(m.REF, control_sha256=self.sha,
                                     control_bytes=len(self.image), ffn_bytes=ffn))
        self.enterContext(patch.object(m, "_open_parent",
                                       side_effect=lambda path: (path.read_bytes(), layout)))
        units = []
        for layer in (0, 1, 3, 18, 33):
            for i in range(32):
                b = dict(row=i, block=0)
                units.append(dict(layer=layer, gate=b, up=b, down=dict(row=0, block=i)))
        self.mask = dict(schema="m04-h64-v1", units=units,
                         calibration=dict(fit_sha256="b"*64, traces_sha256="a"*64, n=16, seed=11))
        logs = (alt+original*2, original*3, None)
        bank = original+logs[0]+original*8
        self.pins = m.AuditPins(11, 64, 8, "c"*64, "d"*64, "e"*64, "b"*64,
                                digest(self.mask), (32,)*160, dict(D=logs*160, E=logs*160),
                                dict(D=((0, 0, 0),)*160, E=((1, 0, 0),)*160))
        pins = dict(seed=11, n=64, rank=8, fit_sha256="c"*64, draws_sha256="d"*64,
                    calibration_fit_sha256="b"*64, parent_sha256=self.sha,
                    bf16_sha256=m.REF["bf16_sha256"], dev_sha256="e"*64,
                    eligible_units_sha256=digest(self.mask))
        family = dict(codes_hex=bank.hex(), outputs_hex=[logs[0].hex(), logs[1].hex(), None])
        arms = dict(A0=dict(payload_hex=(original*3).hex(), searches=0, tuples=0, accepted=False))
        for arm, choice in (("D", 0), ("E", 1)):
            payload = (alt if choice else original) + original*2
            costs = [1.0]*64
            costs[16*choice] = 0.0
            arms[arm] = dict(family="predictive", indices=[choice, 0, 0], rank=8,
                             scale_hash=sha256(original[:2]*3).hexdigest(),
                             evaluations=64, tuples=64, searches=6, fallback_blocks=1,
                             candidate_count=4, mask_hash=digest(self.mask), prefix_hash="d"*64,
                             payload_hex=payload.hex(), changed_bytes=choice, accepted=bool(choice),
                             cost=0.0, costs=costs)
        self.records = [dict(schema="m05-unit-v1", status="scored", pins=pins, unit=u,
                             recipe_sha256=o.RECIPE, table_sha256=o.TABLE, numerical_rank=32,
                             physical_searches=24, signs=[1, -1, 1],
                             families=dict.fromkeys(("direct", "predictive", "random", "activation"), family),
                             arms=arms, payload_bytes=54)
                        for u in units]

    def make(self, arm="E", dest=None):
        return o.materialize(self.source, self.mask, self.records, arm, dest or self.dest, pins=self.pins)

    def test_roundtrip(self):
        d = self.make("D", self.root / "D.gguf")
        e = self.make()
        self.assertEqual(file_digest(self.source), self.sha)
        self.assertEqual(d.sha256, self.sha)
        self.assertEqual(file_digest(self.dest), e.sha256)
        self.assertEqual(e.changed_bytes, 160)
        cost = m.Cost(.1, 380, 100000000, 9000000)
        o.compare_products(d, e, pins=self.pins, left_cost=cost, right_cost=cost)
        with self.assertRaises(ValueError):
            o.compare_products(d, e, pins=self.pins, left_cost=None, right_cost=cost)
        with self.dest.open("r+b") as f:
            f.write(b"altered")
        with self.assertRaises(ValueError):
            o.compare_products(d, e, pins=self.pins, left_cost=cost, right_cost=cost)

    def test_no_overwrite(self):
        self.dest.write_bytes(b"existing")
        for path in (self.source, self.dest):
            with self.assertRaises(FileExistsError):
                self.make(dest=path)
        self.assertEqual(self.dest.read_bytes(), b"existing")
        self.assertEqual(file_digest(self.source), self.sha)

    def test_invalid_evidence(self):
        rec = self.records[0]
        for target, key, value in ((rec, "status", "no_signal_keep_Q"), (rec, "unit", self.records[1]["unit"]),
                                   (rec["pins"], "seed", 29), (rec["arms"]["E"], "searches", 9),
                                   (rec["arms"]["E"], "indices", [0, 0, 0]),
                                   (rec["arms"]["E"], "costs", [0.0]*64),
                                   (rec["arms"]["E"], "payload_hex", "00"*54),
                                   (rec["families"]["predictive"], "codes_hex", "00"*216),
                                   (rec["families"]["predictive"], "outputs_hex", [None]*3)):
            with self.subTest(key=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                self.make()
        self.records.pop()
        with self.assertRaises(ValueError):
            self.make()
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_corrupt_source(self):
        self.source.write_bytes(self.image[:-1])
        with self.assertRaises(ValueError):
            self.make()
        self.assertFalse(self.dest.exists())

    def test_change_during_copy(self):
        source = self.image.copy()
        source[-1] ^= 1
        with self.assertRaisesRegex(ValueError, "changed during copy"):
            o._publish(memoryview(source), [], self.dest)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_no_signal(self):
        self.records[0].update(status="no_signal_keep_Q", numerical_rank=0, families={}, arms={})
        with self.assertRaisesRegex(ValueError, "no_signal_keep_Q"):
            self.make()
        self.assertFalse(self.dest.exists())

    def test_malformed_record_types(self):
        run = self.records[0]["arms"]["E"]
        for target, key, value in ((run, "cost", False), (self.records[0], "payload_bytes", 54.0)):
            with self.subTest(key=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                self.make()

    def test_inconsistent_search_metadata(self):
        record = self.records[0]
        for target, key, value in ((record, "physical_searches", 25), (record, "signs", [1, 1, 1]),
                                   (record["arms"]["A0"], "searches", 3),
                                   (record["arms"]["E"], "scale_hash", "0"*64)):
            with self.subTest(key=key), patch.dict(target, {key: value}), self.assertRaises(ValueError):
                self.make(dest=self.root / f"{key}.gguf")

    def test_recreated_temp_survives(self):
        if os.name != "nt":
            self.skipTest("Windows rename only")
        rename = os.rename
        reused = []

        def race(temp, target):
            rename(temp, target)
            temp.write_bytes(b"belongs to another process")
            reused.append(temp)

        with patch.object(o.os, "rename", race):
            self.make()
        self.assertTrue(reused[0].exists())
        self.assertEqual(reused[0].read_bytes(), b"belongs to another process")

    def test_publication_tamper(self):
        operation = "rename" if os.name == "nt" else "link"
        publish = getattr(os, operation)

        def race(temp, target):
            with temp.open("r+b") as f:
                f.write(b"altered")
            publish(temp, target)

        with patch.object(o.os, operation, race), self.assertRaises(ValueError):
            self.make()
        self.assertEqual(file_digest(self.source), self.sha)

    def test_publication_race(self):
        operation = "rename" if os.name == "nt" else "link"
        publish = getattr(os, operation)

        def race(temp, target):
            target.write_bytes(b"racer")
            publish(temp, target)

        with patch.object(o.os, operation, race), self.assertRaises(FileExistsError):
            self.make()
        self.assertEqual(self.dest.read_bytes(), b"racer")
        self.assertEqual(set(self.root.iterdir()), {self.source, self.dest})

    def test_failed_readback(self):
        with patch("evaluation.overlays.file_digest", return_value="0"*64), self.assertRaises(ValueError):
            self.make()
        self.assertEqual(list(self.root.iterdir()), [self.source])
