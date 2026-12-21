"""M05 product storage tests. All artifacts are synthetic and disposable."""

from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evaluation import product_delta as d
from evaluation.manifest import file_digest


class ProductDelta(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.parent = self.root / "A0.gguf"
        self.product = self.root / "D.gguf"
        self.delta = self.root / "changes-ñ.delta"
        self.out = self.root / "recuperado.gguf"
        self.parent.write_bytes(bytes(64))
        self.product.write_bytes(b"abc" + bytes(60) + b"x")

    def pins(self):
        return dict(parent_sha256=file_digest(self.parent), candidate_sha256=file_digest(self.product))

    def create(self):
        pins = self.pins()
        h = d.create(self.parent, self.product, out=self.delta, **pins)
        self.assertEqual(h, file_digest(self.delta))
        return dict(pins, delta_sha256=h)

    def test_roundtrip_and_wire_format(self):
        pins = self.create()
        raw = self.delta.read_bytes()
        header = struct.pack("<8sQ32s32s", b"M05DEv1\0", 64,
                             bytes.fromhex(pins["parent_sha256"]), bytes.fromhex(pins["candidate_sha256"]))
        self.assertEqual(raw, header + struct.pack("<QH", 0, 3) + b"abc" + struct.pack("<QH", 63, 1) + b"x")
        copy = self.root / "E.delta"
        self.assertEqual(d.create(self.parent, self.product, out=copy, **self.pins()), pins["delta_sha256"])
        candidate = self.product.read_bytes()
        self.product.unlink()
        self.assertIsNone(d.verify(self.parent, self.delta, **pins))
        self.assertFalse(self.out.exists())
        self.assertIsNone(d.restore(self.parent, self.delta, out=self.out, **pins))
        self.assertEqual(self.out.read_bytes(), candidate)
        self.assertEqual(file_digest(self.parent), pins["parent_sha256"])

    def test_chunk_boundary(self):
        # Runs crossing both page and I/O chunk boundaries remain canonical.
        self.parent.write_bytes(bytes(8199))
        self.product.write_bytes(bytes(4094) + b"abcdef" + bytes(4099))
        with patch.object(d, "_CHUNK", 4096):
            pins = self.create()
        self.assertEqual(self.delta.stat().st_size, 80 + 10 + 6)
        with patch.object(d, "_CHUNK", 4097):
            d.restore(self.parent, self.delta, out=self.out, **pins)
        self.assertEqual(file_digest(self.out), pins["candidate_sha256"])

    def test_no_change(self):
        self.product.write_bytes(self.parent.read_bytes())
        pins = self.create()
        self.assertEqual(self.delta.stat().st_size, 80)
        d.verify(self.parent, self.delta, **pins)

    def test_budget_and_size(self):
        for a, b in ((b"x", b"xx"), (b"", b""), (bytes(7681), b"x"*7681)):
            self.parent.write_bytes(a)
            self.product.write_bytes(b)
            with self.assertRaises(ValueError):
                self.create()
            self.assertFalse(self.delta.exists())
        self.parent.write_bytes(bytes(15360))
        self.product.write_bytes(b"x\0"*7680)
        pins = self.create()
        d.verify(self.parent, self.delta, **pins)

    def test_reject_bad_pins_and_preserve_sources(self):
        for field in self.pins():
            for value in (None, "0"*64, "a"*63, "G"*64):
                with self.assertRaises(ValueError):
                    d.create(self.parent, self.product, out=self.delta, **{**self.pins(), field: value})
                self.assertFalse(self.delta.exists())
        pins = self.create()
        for field in pins:
            bad = {**pins, field: "a"*64}
            with self.assertRaises(ValueError):
                d.verify(self.parent, self.delta, **bad)
            with self.assertRaises(ValueError):
                d.restore(self.parent, self.delta, out=self.out, **bad)
        self.parent.write_bytes(b"P" + bytes(63))
        with self.assertRaises(ValueError):
            d.restore(self.parent, self.delta, out=self.out, **pins)
        self.assertEqual(set(self.root.iterdir()), {self.parent, self.product, self.delta})

    def test_reject_noncanonical_even_when_repinned(self):
        pins = self.create()
        raw = self.delta.read_bytes()
        header, tail = raw[:80], raw[80:]
        def entry(off, payload):
            return struct.pack("<QH", off, len(payload)) + payload
        for changes in (tail + b"x", tail[:-1], entry(0, b""), entry(64, b"a"),
                        entry(2**32+1, b"x"), entry(0, b"ab") + entry(1, b"bc") + tail[-11:],
                        tail[-11:] + tail[:-11], entry(0, b"a") + entry(1, b"bc") + tail[-11:],
                        entry(0, b"abc\0") + tail[-11:], entry(0, b"abd") + tail[-11:],
                        entry(0, bytes(7681)), bytes(85000)):
            self.delta.write_bytes(header + changes)
            pins["delta_sha256"] = file_digest(self.delta)
            with self.subTest(length=len(changes)), self.assertRaises(ValueError):
                d.restore(self.parent, self.delta, out=self.out, **pins)
            self.assertFalse(self.out.exists())
        for pos in (0, 8, 16, 48):
            changed = bytearray(raw)
            changed[pos] ^= 1
            self.delta.write_bytes(changed)
            pins["delta_sha256"] = file_digest(self.delta)
            with self.assertRaises(ValueError):
                d.verify(self.parent, self.delta, **pins)

    def test_exclusive_publication(self):
        pins = self.create()
        for path in (self.parent, self.product, self.delta):
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                d.create(self.parent, self.product, out=path, **self.pins())
            with self.assertRaises(FileExistsError):
                d.restore(self.parent, self.delta, out=path, **pins)
            self.assertEqual(path.read_bytes(), before)
        with patch.object(d, "file_digest", return_value=sha256(b"bad write").hexdigest()):
            with self.assertRaises(ValueError):
                d.restore(self.parent, self.delta, out=self.out, **pins)
        self.assertEqual(set(self.root.iterdir()), {self.parent, self.product, self.delta})

    def test_racing_destination(self):
        pins = self.create()

        def claim_destination(path):
            self.out.write_bytes(b"other writer")
            return file_digest(path)

        with patch.object(d, "file_digest", side_effect=claim_destination):
            with self.assertRaises(FileExistsError):
                d.restore(self.parent, self.delta, out=self.out, **pins)
        self.assertEqual(self.out.read_bytes(), b"other writer")
        self.assertEqual(set(self.root.iterdir()), {self.parent, self.product, self.delta, self.out})

    def test_uint64_offset(self):
        offset = 2**32 + 17
        header = struct.pack("<8sQ32s32s", b"M05DEv1\0", offset + 1,
                             bytes.fromhex("a"*64), bytes.fromhex("b"*64))
        self.delta.write_bytes(header + struct.pack("<QH", offset, 1) + b"x")
        self.assertEqual(d._load(self.delta, file_digest(self.delta), "a"*64, "b"*64),
                         (offset + 1, [(offset, b"x")]))
        self.assertEqual(list(d._differences(2**32, bytes(18), bytes(17) + b"x")),
                         [(offset, ord("x"))])
