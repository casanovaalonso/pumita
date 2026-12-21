"""M03 runner tests use only generated token sequences and a CPU teacher."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from test_sensitivity import Teacher, UNIT
import qwen3_transfer as runner
from qwen3_transfer import UNITS, capture, prepare, shard_seed
from quant_amd.device import DeviceReport
from quant_amd.sensitivity import Prefix, collect
from evaluation.manifest import digest


def sample(i):
    tokens = np.random.default_rng(i).integers(5, size=256).tolist()
    return dict(id=str(i), origin=f"doc-{i}", tokens=tokens, tokens_sha256=digest(tokens))


class Runner(unittest.TestCase):
    def test_resume_probe_after_budget_change(self):
        rows = [sample(i) for i in range(768)]
        api = SimpleNamespace(load_view=lambda path: dict(fit=rows[:512], dev=rows[512:]))
        gguf = runner.ROOT / "docs/validacion-amd/protocolo-v0.json"
        import json
        teacher_sha = json.loads(gguf.read_bytes())["local_reference"]["bf16_sha256"]
        report = DeviceReport("uuid:synthetic", 0, "fake", {"budget_bytes": 100}, {}, {})
        original_digest = runner.file_digest
        with (tempfile.TemporaryDirectory() as folder,
              patch.dict(sys.modules, {"evaluation.development": api}),
              patch.object(runner, "certify_device", return_value=report),
              patch.object(runner, "file_digest", lambda p: teacher_sha if p == gguf else original_digest(p)),
              patch.object(runner, "Model", side_effect=lambda *a, **k: Teacher()),
              patch.object(runner, "UNITS", (UNIT,)),
              patch.object(runner.torch.cuda, "synchronize"),
              patch.object(runner.torch.cuda, "empty_cache"),
              patch.object(sys, "argv", ["runner", "--gguf", str(gguf), "--view", "fake",
                                         "--out", str(Path(folder)/"run"), "--first-shard"])):
            runner.main()
            report.vulkan["budget_bytes"] = 101
            runner.main()
            self.assertFalse((Path(folder)/"run/transfer.json").exists())
            budgets = [json.loads(p.read_bytes())["budget_bytes"]
                       for p in (Path(folder)/"run").glob("vulkan-*.json")]
            self.assertEqual(sorted(budgets), [100, 101])
            report.hip_ids["pci"] = "other"
            with self.assertRaises(ValueError):
                runner.main()

    def test_prepare(self):
        rows = [sample(i) for i in range(768)]
        view = dict(fit=rows[:512], dev=rows[512:])
        parts = prepare(view)
        self.assertEqual(parts["dev"][0].tokens, rows[512]["tokens"])
        self.assertEqual([u.layer for u in UNITS], [0, 1, 3, 18, 33])
        self.assertEqual({(u.gate.row, u.gate.block, u.down.row, u.down.block) for u in UNITS},
                         {(199, 9, 23, 7)})
        self.assertEqual([p.document_id for p in parts["fit"]], [str(i) for i in range(512)])

    def test_resume_and_normalization(self):
        docs = [Prefix(str(i), sample(i)["tokens"]) for i in range(16)]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            known = collect(Teacher(), docs[:8], [UNIT], 11)
            teacher = Teacher()
            with patch.object(teacher, "forward", wraps=teacher.forward) as forward:
                first = capture(teacher, docs[:8], (UNIT,), 11, "fit", out, "run")
                self.assertEqual(forward.call_count, 1)
            self.assertEqual(known.sample_ids, first.sample_ids)
            np.testing.assert_allclose(known.matrix(UNIT), first.matrix(UNIT), atol=1e-13, rtol=1e-11)
            whole = capture(Teacher(), docs, (UNIT,), 11, "fit", out, "run")
            self.assertTrue(all(d.weight == 1/16 for d in whole.sample_ids))
            np.testing.assert_allclose(whole.matrix(UNIT)[:8] * np.sqrt(2), known.matrix(UNIT))
            resumed = capture(None, docs, (UNIT,), 11, "fit", out, "run")
            np.testing.assert_array_equal(whole.matrix(UNIT), resumed.matrix(UNIT))
            for bad_docs, run in ((docs, "other"), (docs[::-1], "run")):
                with self.assertRaises(ValueError):
                    capture(None, bad_docs, (UNIT,), 11, "fit", out, run)
            path = next(out.glob("*.npz"))
            with np.load(path) as data:
                damaged = dict(data)
            damaged["values"][0] *= -1
            np.savez(path, **damaged)
            with self.assertRaises(ValueError):
                capture(None, docs, (UNIT,), 11, "fit", out, "run")

    def test_seed_domains(self):
        seeds = {shard_seed(11, split, j) for split in ("fit", "dev") for j in range(64)}
        self.assertEqual(len(seeds), 128)
        self.assertEqual(shard_seed(11, "fit", 0), 11)
        self.assertNotEqual(shard_seed(11, "dev", 0), shard_seed(29, "dev", 0))
