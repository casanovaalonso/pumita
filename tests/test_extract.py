"""Offline extraction tests with an injectable transport.

Fake responses track every read, requested limit and close. Tests cover ignored
ranges, invalid 206 responses, missing or impossible totals, bank and codebook
integrity, offline reuse, all nine explicit inputs and original source bytes.
"""
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import extract  # noqa: E402

TEST_SPEC = [
    ("gate.weight", "BF16", [8, 6]),
    ("router_biases", "F32", [8]),
    ("routed_expert_down_proj.weight", "BF16", [4, 6]),
    ("routed_expert_norm.weight", "BF16", [4]),
    ("routed_expert_up_proj.weight", "BF16", [6, 4]),
    ("shared_experts.w1.weight.codes", "U8", [4, 6]),
    ("shared_experts.w1.weight.scales", "F16", [4]),
    ("shared_experts.w2.weight.codes", "U8", [6, 4]),
    ("shared_experts.w2.weight.scales", "F16", [6]),
]
ITEMSIZE_FAKE = {"BF16": 2, "F32": 4, "F16": 2, "U8": 1}


class FakeResponse:
    def __init__(self, status, headers, body):
        self.status = status
        self.headers = headers
        self._body = body
        self._pos = 0
        self.read_calls = []
        self.closed = False
    def read(self, n=-1):
        self.read_calls.append(n)
        if n is None or n < 0:
            chunk, self._pos = self._body[self._pos:], len(self._body)
        else:
            chunk = self._body[self._pos:self._pos + n]
            self._pos += len(chunk)
        return chunk
    def close(self):
        self.closed = True


class FakeHF:
    def __init__(self):
        self.files = {}
        self.faults = {}
        self.requests = []
        self.attention_offset = None
    def add(self, name, data):
        self.files[name] = data
    def __call__(self, url, headers, timeout=120):
        name = url.rsplit("/", 1)[-1]
        rng = headers.get("Range")
        self.requests.append((name, rng))
        if name in self.faults:
            return self.faults[name](name, rng)
        data = self.files[name]
        if rng:
            start, end = rng.split("=", 1)[1].split("-")
            start, end = int(start), int(end)
            if not (0 <= start <= end < len(data)):
                return FakeResponse(416, {"Content-Range": f"bytes */{len(data)}"}, b"")
            return FakeResponse(206, {
                "Content-Range": f"bytes {start}-{end}/{len(data)}",
                "Content-Length": str(end - start + 1)}, data[start:end + 1])
        return FakeResponse(200, {"Content-Length": str(len(data))}, data)


def _prod(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def build_repo():
    repo = FakeHF()
    tensors = dict((s, (dt, sh)) for s, dt, sh in TEST_SPEC)
    header_obj = {"__metadata__": {"format": "safetensors"}}
    blob_parts, cursor = [], 0
    for suffix, (dtype, shape) in tensors.items():
        name = f"layers.5.{suffix}"
        need = _prod(shape) * ITEMSIZE_FAKE[dtype]
        data = (bytes(range(256)) * ((need + 255) // 256))[:need]
        blob_parts.append(data)
        header_obj[name] = {"dtype": dtype, "shape": shape,
                            "data_offsets": [cursor, cursor + need]}
        cursor += need
    # Never request the range of this extra attention key.
    repo.attention_offset = cursor
    attn_data = (bytes(range(256)) * 2)[:24]
    blob_parts.append(attn_data)
    header_obj["layers.5.attention.wq.weight"] = {
        "dtype": "BF16", "shape": [2, 6], "data_offsets": [cursor, cursor + len(attn_data)]}
    header_json = json.dumps(header_obj).encode()
    blob = struct.pack("<Q", len(header_json)) + header_json + b"".join(blob_parts)
    repo.add("spine.safetensors", blob)
    num_experts, record_bytes = 4, 100
    bank = bytes(num_experts * record_bytes)
    repo.add("experts_layer_05.bin", bank)
    params_bytes = json.dumps({"moe": {"num_experts": num_experts}}).encode()
    repo.add("params.json", params_bytes)
    import torch
    buf = io.BytesIO()
    torch.save({"rtr2": torch.arange(4096, dtype=torch.float32).to(torch.float16),
                "lm8": torch.arange(256, dtype=torch.float32).to(torch.float16)}, buf)
    cb_body = buf.getvalue()
    repo.add("codebooks.pt", cb_body)
    manifest = {
        "format": "mistral5-nano-lamq-v1",
        "layers": {"5": {"rate": "rtr2", "record_bytes": record_bytes, "signature": "x" * 16}},
        "spine": {"format": "safetensors", "bytes": len(blob),
                  "sha256": hashlib.sha256(blob).hexdigest(), "matrices": {}},
        "files": {
            "spine.safetensors": {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()},
            "experts_layer_05.bin": {"bytes": len(bank), "sha256": hashlib.sha256(bank).hexdigest()},
            "params.json": {"bytes": len(params_bytes), "sha256": hashlib.sha256(params_bytes).hexdigest()},
            "codebooks.pt": {"bytes": len(cb_body), "sha256": hashlib.sha256(cb_body).hexdigest()},
        },
    }
    repo.add("manifest.json", json.dumps(manifest).encode())
    return repo, manifest


def replace_spine_header(repo, mutator):
    blob = repo.files["spine.safetensors"]
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    mutator(header)
    new_json = json.dumps(header).encode()
    new_blob = struct.pack("<Q", len(new_json)) + new_json + blob[8 + hlen:]
    repo.add("spine.safetensors", new_blob)
    # Keep the manifest in sync with the mutated blob.
    def _fix(m):
        m["spine"]["bytes"] = len(new_blob)
        m["spine"]["sha256"] = hashlib.sha256(new_blob).hexdigest()
        m["files"]["spine.safetensors"] = {
            "bytes": len(new_blob), "sha256": hashlib.sha256(new_blob).hexdigest()}
    update_manifest(repo, _fix)


def update_manifest(repo, mutator):
    m = json.loads(repo.files["manifest.json"])
    mutator(m)
    repo.add("manifest.json", json.dumps(m).encode())
    return m


class TestExtractLayer7(unittest.TestCase):
    def setUp(self):
        import torch
        self.repo, _ = build_repo()
        replace_spine_header(self.repo, lambda h: h.update({
            k.replace("layers.5.", "layers.7."): v
            for k, v in list(h.items()) if k.startswith("layers.5.")
        }))
        bank = self.repo.files["experts_layer_05.bin"]
        self.repo.add("experts_layer_07.bin", bank)
        buf = io.BytesIO()
        torch.save({"rtr2": torch.zeros(4096, dtype=torch.float16),
                    "rtr2p25": torch.zeros(4096, dtype=torch.float16),
                    "lm8": torch.zeros(256, dtype=torch.float16)}, buf)
        self.set_codebooks(buf.getvalue())
        def setup(m):
            m["layers"]["7"] = {"rate": "rtr2p25", "record_bytes": 100}
            m["files"]["experts_layer_07.bin"] = m["files"]["experts_layer_05.bin"]
            m["spine"]["matrices"].update({
                k: {"rate": "lm8", "seed": v}
                for k, v in extract.SHARED_SEEDS.items() if k.startswith("layers.7.")
            })
        update_manifest(self.repo, setup)

    def set_codebooks(self, body):
        self.repo.add("codebooks.pt", body)
        update_manifest(self.repo, lambda m: m["files"].update({
            "codebooks.pt": {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}}))

    def run_extract(self, out, **kw):
        return extract.extract_layer("https://hf.test/repo/resolve/rev1", [7],
            fetch=self.repo, out=out, block_spec=TEST_SPEC, **kw)

    def test_extracts_layer7(self):
        with tempfile.TemporaryDirectory() as td:
            index = self.run_extract(td)[7]
            self.assertEqual(index["rate"], "rtr2p25")
            self.assertTrue((Path(td) / "l7" / "codebooks" / "rtr2p25.f16.bin").is_file())

    def test_rejects_wrong_rate(self):
        update_manifest(self.repo, lambda m: m["layers"]["7"].update(rate="rtr2"))
        with tempfile.TemporaryDirectory() as td, self.assertRaises(extract.ExtractError):
            self.run_extract(td)

    def test_rejects_wrong_bank_dimensions(self):
        update_manifest(self.repo, lambda m: m["layers"]["7"].update(record_bytes=101))
        with tempfile.TemporaryDirectory() as td, self.assertRaises(extract.ExtractError):
            self.run_extract(td)

    def test_rejects_wrong_seed(self):
        update_manifest(self.repo, lambda m: m["spine"]["matrices"][
            "layers.7.shared_experts.w1.weight"].update(seed=1))
        with tempfile.TemporaryDirectory() as td, self.assertRaises(extract.ExtractError):
            self.run_extract(td)

    def test_rejects_malformed_table(self):
        import torch
        for table in (torch.zeros(4095, dtype=torch.float16),
                      torch.zeros(4096, dtype=torch.float32)):
            with self.subTest(shape=table.shape, dtype=table.dtype):
                buf = io.BytesIO()
                torch.save({"rtr2": torch.zeros(4096, dtype=torch.float16),
                            "rtr2p25": table, "lm8": torch.zeros(256, dtype=torch.float16)}, buf)
                self.set_codebooks(buf.getvalue())
                with tempfile.TemporaryDirectory() as td, self.assertRaises(extract.ExtractError):
                    self.run_extract(td)


class TestReadRange(unittest.TestCase):
    def setUp(self):
        self.repo, _ = build_repo()
        self.url = "https://hf.test/repo/resolve/rev1/spine.safetensors"
    def test_accepts_valid_206(self):
        blob = self.repo.files["spine.safetensors"]
        self.assertEqual(extract.read_range(self.url, 16, 64, fetch=self.repo), blob[16:80])
    def test_200_skips_body(self):
        resp = FakeResponse(200, {"Content-Length": "1000000"}, b"x" * 1000000)
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            with self.assertRaises(extract.ExtractError):
                extract.read_range(self.url, 0, 8)  # default transport
        finally:
            extract._open_url = orig
        self.assertEqual(resp.read_calls, [])
        self.assertTrue(resp.closed)
    def test_default_fetch_skips_body(self):
        resp = FakeResponse(200, {}, b"abc")
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            self.assertIs(extract._default_fetch(self.url, {}), resp)
        finally:
            extract._open_url = orig
        self.assertEqual(resp.read_calls, [])
    def test_206_exact_large_start(self):
        start = 2357846462
        resp = FakeResponse(206, {
            "Content-Range": f"bytes {start}-{start + 8}/4138473302",
            "Content-Length": "9"}, b"123456789")
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            self.assertEqual(extract.read_range(self.url, start, 9), b"123456789")
        finally:
            extract._open_url = orig
        self.assertEqual(resp.read_calls, [10])  # size + 1 at most
    def test_206_truncated(self):
        full = self.repo.files["spine.safetensors"]
        self.repo.faults["spine.safetensors"] = lambda n, r: FakeResponse(
            206, {"Content-Range": f"bytes 0-{len(full) - 1}/{len(full)}"}, full[:len(full) // 2])
        with self.assertRaises(extract.ExtractError):
            extract.read_range(self.url, 0, len(full), fetch=self.repo)
    def test_206_oversized(self):
        resp = FakeResponse(206, {"Content-Range": "bytes 0-7/1000",
                                  "Content-Length": "8"}, b"123456789")
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            with self.assertRaises(extract.ExtractError):
                extract.read_range(self.url, 0, 8)
        finally:
            extract._open_url = orig
        self.assertTrue(resp.closed)
    def test_shifted_range(self):
        full = self.repo.files["spine.safetensors"]
        self.repo.faults["spine.safetensors"] = lambda n, r: FakeResponse(
            206, {"Content-Range": f"bytes 8-{len(full) - 9}/{len(full)}"}, full[8:len(full) - 8])
        with self.assertRaises(extract.ExtractError):
            extract.read_range(self.url, 0, len(full) - 8, fetch=self.repo)
    def test_missing_total(self):
        resp = FakeResponse(206, {"Content-Range": "bytes 0-7/*"}, b"12345678")
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            with self.assertRaises(extract.ExtractError):
                extract.read_range(self.url, 0, 8)
        finally:
            extract._open_url = orig
        self.assertEqual(resp.read_calls, [])
    def test_impossible_total(self):
        resp = FakeResponse(206, {"Content-Range": "bytes 0-7/7"}, b"12345678")
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            with self.assertRaises(extract.ExtractError):
                extract.read_range(self.url, 0, 8)
        finally:
            extract._open_url = orig
    def test_unexpected_total(self):
        full = self.repo.files["spine.safetensors"]
        self.repo.faults["spine.safetensors"] = lambda n, r: FakeResponse(
            206, {"Content-Range": f"bytes 0-{len(full) - 1}/{len(full) - 1}"}, full)
        with self.assertRaises(extract.ExtractError):
            extract.read_range(self.url, 0, len(full), fetch=self.repo, total=len(full))
    def test_mismatched_content_length(self):
        resp = FakeResponse(206, {"Content-Range": "bytes 0-7/1000",
                                  "Content-Length": "7"}, b"1234567")
        orig = extract._open_url
        extract._open_url = lambda url, headers, timeout=120: resp
        try:
            with self.assertRaises(extract.ExtractError):
                extract.read_range(self.url, 0, 8)
        finally:
            extract._open_url = orig
        self.assertEqual(resp.read_calls, [])


class TestExtractLayer(unittest.TestCase):
    def setUp(self):
        self.repo, self.manifest = build_repo()
    def _run(self, out, record0=None, ids=(5,), **kw):
        kw.setdefault("block_spec", TEST_SPEC)
        kw.setdefault("strict_seeds", False)
        return extract.extract_layer("https://hf.test/repo/resolve/rev1", ids,
                                     fetch=self.repo, out=out,
                                     record0_sha256=record0, **kw)
    def test_rejects_unknown_rate(self):
        update_manifest(self.repo, lambda m: m["layers"]["5"].__setitem__("rate", "rtr2p25"))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(extract.ExtractError):
                self._run(out=td)
    def test_rejects_corrupt_record(self):
        bank = self.repo.files["experts_layer_05.bin"]
        self.repo.add("experts_layer_05.bin", b"\xff" + bank[1:])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(extract.ExtractError):
                self._run(out=td, record0={5: hashlib.sha256(bank[:100]).hexdigest()})
    def test_rejects_corruption_in_second_expert_without_record0(self):
        bank = bytearray(self.repo.files["experts_layer_05.bin"])
        bank[100] ^= 0xFF  # second record, leaving record 0 intact
        self.repo.add("experts_layer_05.bin", bytes(bank))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(extract.ExtractError):
                self._run(out=td)
    def test_rejects_corrupt_codebooks(self):
        cb = bytearray(self.repo.files["codebooks.pt"])
        cb[10] ^= 0xFF
        self.repo.add("codebooks.pt", bytes(cb))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(extract.ExtractError):
                self._run(out=td)
    def test_rejects_missing_id(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(extract.ExtractError):
                self._run(out=td, ids=(999,))
    def test_happy_path(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            record0 = {5: hashlib.sha256(self.repo.files["experts_layer_05.bin"][:100]).hexdigest()}
            summary = self._run(out=out, record0=record0)
            l5 = out / "l5"
            index = json.loads((l5 / "index.json").read_text())
            self.assertEqual(set(index["shapes"]),
                             {f"layers.5.{s}" for s, _, _ in TEST_SPEC})
            self.assertEqual(index["revision"], "rev1")
            self.assertEqual(index["bank_sha256"], self.manifest["files"]["experts_layer_05.bin"]["sha256"])
            # The extracted bytes must match the source blob at
            # 8 + header_length + data_offsets.
            blob = self.repo.files["spine.safetensors"]
            (hdr_len,) = struct.unpack("<Q", blob[:8])
            base = 8 + hdr_len
            for e in index["tensors"]:
                self.assertEqual(e["bytes"], _prod(e["shape"]) * ITEMSIZE_FAKE[e["dtype"]])
                self.assertEqual(e["spine_absolute_offsets"],
                                 [base + e["spine_offsets"][0], base + e["spine_offsets"][1]])
                expected = blob[base + e["spine_offsets"][0]:base + e["spine_offsets"][1]]
                self.assertEqual((l5 / e["file"]).read_bytes(), expected,
                                 f"bytes for {e['name']} differ from the blob")
            self.assertEqual((l5 / "experts_layer_05.bin").stat().st_size, 400)
            self.assertEqual((l5 / "codebooks" / "rtr2.f16.bin").stat().st_size, 8192)
            self.assertEqual((l5 / "codebooks" / "lm8.f16.bin").stat().st_size, 512)
            # Preserve original bytes.
            self.assertEqual((l5 / "manifest.json").read_bytes(), self.repo.files["manifest.json"])
            self.assertEqual((l5 / "params.json").read_bytes(), self.repo.files["params.json"])
            # The attention key was never requested (absolute offset).
            attn_start = base + self.repo.attention_offset
            self.assertFalse(any(rng and rng.startswith(f"bytes={attn_start}-")
                                 for name, rng in self.repo.requests if name == "spine.safetensors"))
    def test_original_bytes_with_whitespace(self):
        pretty = json.dumps(self.manifest, indent=4) + "\n"
        self.repo.add("manifest.json", pretty.encode())
        with tempfile.TemporaryDirectory() as td:
            self._run(out=td)
            self.assertEqual((Path(td) / "l5" / "manifest.json").read_bytes(), pretty.encode())
    def test_failure_preserves_previous_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            self._run(out=td)
            before = {str(p.relative_to(td)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in Path(td).rglob("*") if p.is_file()}
            replace_spine_header(self.repo, lambda h: h.pop("layers.5.gate.weight"))
            with self.assertRaises(extract.ExtractError):
                self._run(out=td)
            after = {str(p.relative_to(td)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in Path(td).rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            self.assertFalse(list(Path(td).glob(".extract-*")))
    def test_reuse_bank_without_requests(self):
        with tempfile.TemporaryDirectory() as td:
            self._run(out=td)
            self.repo.requests.clear()
            self._run(out=td)
            self.assertNotIn("experts_layer_05.bin", [n for n, _ in self.repo.requests])
    def test_rejects_manifest_without_bank(self):
        update_manifest(self.repo, lambda m: m["files"].pop("experts_layer_05.bin"))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "experts_layer_05.bin"):
                self._run(out=td)

    def test_preserves_existing_corrupt_bank(self):
        with tempfile.TemporaryDirectory() as td:
            self._run(out=td)
            path = Path(td) / "l5" / "experts_layer_05.bin"
            corrupt = b"X" + path.read_bytes()[1:]
            path.write_bytes(corrupt)
            self.repo.requests.clear()
            with self.assertRaisesRegex(extract.ExtractError, "corrupt"):
                self._run(out=td)
            self.assertEqual(path.read_bytes(), corrupt)
            self.assertNotIn("experts_layer_05.bin", [n for n, _ in self.repo.requests])

    def test_checks_record_zero_on_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            self._run(out=td)
            with self.assertRaisesRegex(extract.ExtractError, "record 0"):
                self._run(out=td, record0={5: "0" * 64})

    def test_header_rejects_fractional_numbers_and_overlaps(self):
        for field, value in (("shape", [8.0, 6]), ("data_offsets", [0.0, 96]),
                             ("data_offsets", [96, 192])):
            with self.subTest(field=field, value=value):
                self.repo, self.manifest = build_repo()
                replace_spine_header(self.repo, lambda h: h["layers.5.gate.weight"].__setitem__(field, value))
                with tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(extract.ExtractError):
                        self._run(out=td)

    def test_rejects_fractional_seed(self):
        def set_matrices(m):
            m["spine"]["matrices"] = {
                "layers.5.shared_experts.w1.weight": {"rate": "lm8", "seed": 4189132692.0},
                "layers.5.shared_experts.w2.weight": {"rate": "lm8", "seed": 970585288}}
        update_manifest(self.repo, set_matrices)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "seed"):
                self._run(out=td, strict_seeds=True)

    def test_missing_header_key(self):
        replace_spine_header(self.repo, lambda h: h.pop("layers.5.gate.weight"))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "gate.weight"):
                self._run(out=td)
    def test_transposed_header_shape(self):
        replace_spine_header(self.repo, lambda h: h["layers.5.gate.weight"].__setitem__("shape", [6, 8]))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "gate.weight"):
                self._run(out=td)
    def test_wrong_header_dtype(self):
        replace_spine_header(self.repo, lambda h: h["layers.5.gate.weight"].__setitem__("dtype", "F16"))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "gate.weight"):
                self._run(out=td)
    def test_header_offsets_out_of_bounds(self):
        blob_len = len(self.repo.files["spine.safetensors"])
        replace_spine_header(self.repo, lambda h: h["layers.5.gate.weight"].__setitem__("data_offsets", [blob_len, blob_len + 48]))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "gate.weight"):
                self._run(out=td)
    def test_shortened_table(self):
        import torch
        buf = io.BytesIO()
        torch.save({"rtr2": torch.arange(4096, dtype=torch.float32).to(torch.float16),
                    "lm8": torch.arange(255, dtype=torch.float32).to(torch.float16)}, buf)
        cb = buf.getvalue()
        self.repo.add("codebooks.pt", cb)
        update_manifest(self.repo, lambda m: m["files"].__setitem__(
            "codebooks.pt", {"bytes": len(cb), "sha256": hashlib.sha256(cb).hexdigest()}))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "lm8"):
                self._run(out=td)
    def test_incorrect_shared_seed(self):
        def set_matrices(m):
            m["spine"]["matrices"] = {
                "layers.5.shared_experts.w1.weight": {"rate": "lm8", "seed": 123},
                "layers.5.shared_experts.w2.weight": {"rate": "lm8", "seed": 970585288}}
        update_manifest(self.repo, set_matrices)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "seed"):
                self._run(out=td, strict_seeds=True)
    def test_incorrect_shared_rate(self):
        def set_matrices(m):
            m["spine"]["matrices"] = {
                "layers.5.shared_experts.w1.weight": {"rate": "lm6", "seed": 4189132692},
                "layers.5.shared_experts.w2.weight": {"rate": "lm8", "seed": 970585288}}
        update_manifest(self.repo, set_matrices)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(extract.ExtractError, "lm8"):
                self._run(out=td, strict_seeds=True)


class TestRealSpineHeader(unittest.TestCase):
    def test_real_header_and_data_base(self):
        # The pinned header contains 8 bytes followed by 144784 bytes of JSON.
        # Data offsets are relative to 8 + 144784.
        head = (ROOT / "refs" / "spine_head.bin").read_bytes()
        (hdr_len,) = struct.unpack("<Q", head[:8])
        self.assertEqual(hdr_len, 144784)
        header = json.loads(head[8:8 + hdr_len])
        self.assertEqual(header, json.loads(
            (ROOT / "refs" / "hf-pinned" / "spine_header.json").read_text()))
        validated = extract._validate_block_header(
            header, 5, extract.BLOCK_TENSORS, 4138473302, 8 + hdr_len)
        self.assertEqual(len(validated), 9)
        gate = next(v for v in validated if v[0] == "layers.5.gate.weight")
        self.assertEqual(gate[3:], (274781474, 277927202))
        # Starting at 8 + offset would put the first tensor inside the header.
        self.assertGreater(8 + hdr_len + gate[3], 8 + gate[3])


if __name__ == "__main__":
    unittest.main()
