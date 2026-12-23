import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

spec = importlib.util.spec_from_file_location("ember_generate", Path(__file__).parent / "reference/ember_generate.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


class TestGreedy(unittest.TestCase):
    def test_scoring(self):
        item = {"answer": "reason #### 1,000"}
        scored = gen.grade_math(item, "#### 1,000.\n\nQuestion: 123")
        self.assertTrue(scored["strict"] and scored["flexible"])
        scored = gen.grade_math(item, "#### 1. Sorry 1000.")
        self.assertFalse(scored["strict"])
        self.assertTrue(scored["flexible"])

    def test_schedule(self):
        prompts = [[3, 5], [8, 4, 2]]
        out = gen.stagger(prompts, lambda rows: [r[-1]+1 for r in rows],
                          4, lambda ids: ids[-1] == 4)
        self.assertEqual(out, [[6, 7, 8, 9], [3, 4]])
        self.assertEqual(gen.stagger([[0]], lambda _: [0], 5, lambda _: False), [[]])

    def test_resume(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "rows.jsonl"
            row = '{"i":1,"run":"abc"}\n'
            p.write_text(row)
            self.assertEqual(gen.resume(p, "abc", [1,2]), {1})
            with self.assertRaises(ValueError):
                gen.resume(p, "bad", [1,2])
            p.write_text(row * 2)
            with self.assertRaises(ValueError):
                gen.resume(p, "abc", [1,2])

    @unittest.skipUnless((gen.ROOT / "source/runs/mac_eval/decode.py").is_file(), "Local Ember sources required")
    def test_upstream_cpu_decode(self):
        import sys
        import torch
        old_path = sys.path.copy()
        self.addCleanup(setattr, sys, "path", old_path)
        sys.path.insert(0, str(gen.ROOT / "source/runs/mac_eval"))
        import mac_lm
        import decode
        from moe_llm.config import tiny

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(2026)
            opts = dict(mac_lm.CPU_OVERRIDES, moe_impl="bmm", attn_rope=False, residual="block_attnres")
            model = mac_lm.MoELLM(tiny(**opts)).eval()
            prompts = [[153, 22, 280, 350], [59, 113, 320, 36, 19, 80]]
            init = decode.prefill(model, [0, 100, 250, 6, 47])

            def step(rows):
                h, _ = model.hidden(torch.tensor(rows))
                return model.lm_head(h[:, -1]).float().argmax(-1).tolist()

            with decode.session(gen.expand_cache(init, len(prompts))):
                got = gen.stagger(prompts, step, 4, lambda _: False)
            ref = [decode.generate_ids(model, q, 4, init=init) for q in prompts]
            self.assertEqual(got, ref)
