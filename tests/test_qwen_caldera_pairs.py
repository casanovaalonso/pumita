"""Aggregation must weight positions and keep each KL direction explicit."""
import math
import json
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256

import numpy as np
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_caldera_pairs as pairs
from qwen_caldera_pairs import aggregate, run, validate_metric_coverage


class PairTests(unittest.TestCase):
    def test_ppl_from_mean_nll_not_mean_ppl(self):
        def item(n, ref, cand, kl):
            return dict(positions=n, nll_reference=ref, nll_candidate=cand,
                        kl_reference_to_candidate=kl, top1_agreement=.5)
        pair = aggregate([item(2, 0, math.log(4), .3), item(1, math.log(8), math.log(4), 0)])
        self.assertAlmostEqual(pair["ppl_reference"], 2)
        self.assertAlmostEqual(pair["ppl_candidate"], 4)
        self.assertAlmostEqual(pair["kl_reference_to_candidate"], .2)
        self.assertEqual(pair["positions"], 3)
        with self.assertRaises(ValueError):
            aggregate([])
        with self.assertRaises(ValueError):
            aggregate([item(3, 0, float("nan"), .1)])

    def test_segment_coverage(self):
        tokens = np.arange(512, dtype="<i4").reshape(2, 256)
        metric = dict(positions=254, windows=[{}, {}], first=128, window_size=256,
                      vocab=248320, tokens_sha256=sha256(tokens.tobytes()).hexdigest())
        validate_metric_coverage(metric, tokens, 2)
        for changed in (dict(metric, positions=127), dict(metric, windows=[{}]),
                        dict(metric, tokens_sha256="bad"), dict(metric, first=0)):
            with self.assertRaises(ValueError):
                validate_metric_coverage(changed, tokens, 2)

    def test_reject_invalid_geometry_before_reading_real_data(self):
        for stop, size in ((3, 2), (2049, 1), (64, 3)):
            with self.assertRaises(ValueError):
                run(stop, chunk_size=size)
        with self.assertRaises(ValueError):
            run(64, transition=Path("unused"), chunk_size=2)

    def test_resume_segments_and_identity_in_temporary_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name in ("corpus", "reference", "banks"):
                (work/name).mkdir()
            tokens = np.arange(4*256, dtype="<i4").reshape(4, 256)
            eval_file = work/"corpus/eval.i32"
            eval_file.write_bytes(tokens.tobytes())
            hidden = work/"reference/hidden.bf16"
            hidden.write_bytes(bytes(4*256*2048*2))
            stage = work/"reference/stage-39.json"
            receipt = dict(hip_runtime=70253211, hip_sha256="hip", torch="2.9.1+rocm7.2.1",
                           sha256=pairs.digest(hidden))
            stage.write_text(json.dumps(receipt))
            (work/"banks/manifest.json").write_bytes(b"banks")
            engine = work/"engine"; engine.write_bytes(b"engine")
            models = {n: work/n for n in ("h64", "stq")}
            for name, path in models.items():
                path.write_bytes(name.encode())
            calls = []
            def fake_execute(name, folder, start, switch, chunk_size):
                calls.append((name, start, chunk_size))
                path = folder/(name+".bin")
                path.write_bytes(name.encode())
                return path
            def fake_compare(a, b, segment):
                return dict(positions=len(segment)*127, windows=[{} for _ in segment], first=128,
                            window_size=256, vocab=248320,
                            tokens_sha256=sha256(segment.astype("<i4").tobytes()).hexdigest(),
                            nll_reference=1., nll_candidate=1., kl_reference_to_candidate=0.,
                            top1_agreement=1.)
            fake_sdk = SimpleNamespace(SDK_DLLS={"amdhip64_7.dll": "hip"},
                                       evaluation_environment=lambda _: {"HIP_VISIBLE_DEVICES": "0"})
            with ExitStack() as stack:
                for name, value in (("WORK", work), ("DATA", work/"paired"), ("TOTAL", 4),
                                    ("ENGINE", engine), ("MODELS", models),
                                    ("EVAL", pairs.digest(eval_file)), ("execute", fake_execute),
                                    ("compare", fake_compare)):
                    stack.enter_context(patch.object(pairs, name, value))
                stack.enter_context(patch.dict(sys.modules, {"serve_qwen_h64": fake_sdk}))
                stack.enter_context(patch.object(pairs.shutil, "disk_usage", return_value=SimpleNamespace(free=100*2**30)))
                pairs.run(2, chunk_size=2)
                self.assertEqual(len(calls), 3)
                pairs.run(4, chunk_size=2)
                self.assertEqual(len(calls), 6)
                pairs.run(4, chunk_size=2)
                self.assertEqual(len(calls), 6)
                pairs.run(4, chunk_size=4)
                self.assertEqual(len(calls), 9)
                checkpoint = work/"paired/chunks-02/chunk-0000.json"
                record = json.loads(checkpoint.read_text())
                record["chunk_size"] = 4
                checkpoint.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    pairs.run(4, chunk_size=2)
                record["chunk_size"] = 2
                checkpoint.write_text(json.dumps(record))
                models["h64"].write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    pairs.run(4, chunk_size=2)
                models["h64"].write_bytes(b"h64")
                stage.write_text(json.dumps(dict(receipt, probe_start=0)))
                with self.assertRaises(ValueError):
                    pairs.run(2, chunk_size=2)
                stage.write_text(json.dumps(receipt))
                with hidden.open("r+b") as f:
                    f.write(b"X")
                with self.assertRaises(ValueError):
                    pairs.run(2, chunk_size=2)
