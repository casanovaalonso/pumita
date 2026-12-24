"""Synthetic offline tests for the Qwen4 development-only task export."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.trellis_hip import qwen_task_data as data


def arc(labels="1234", key="3"):
    return {"id": "q", "question": "Which?", "answerKey": key,
            "choices": {"label": list(labels), "text": list("wxyz"[:len(labels)])}}


def encode(text):
    if text.endswith((" A", " B", " C", " D")):
        return list(text[:-2].encode()) + [256 + ord(text[-1])]
    return list(text.encode())


class TaskDataTests(unittest.TestCase):
    def test_numeric_labels_map_by_position(self):
        question = data.arc_question(arc())
        self.assertEqual(question.answer, 2)
        self.assertEqual(question.id, "arc_challenge:q")
        self.assertIn("C. y\nD. z\nAnswer:", question.prompt())
        self.assertIsNone(data.arc_question(arc("ABC", "A")))
        for bad in [arc("AABC", "A"), arc(key="5")]:
            with self.assertRaises(ValueError):
                data.arc_question(bad)

    def test_prompt_has_no_answer_and_single_exact_continuations(self):
        question = data.arc_question(arc())
        row = data.record(question, encode)
        self.assertEqual(set(row), {"id", "task", "tokens", "answer", "choices"})
        self.assertEqual(row["tokens"], list(question.prompt().encode()))
        self.assertEqual(row["choices"], [encode(" " + c)[0] for c in "ABCD"])
        for invalid in [lambda s: list(s.encode()),
                        lambda s: [99] if s.endswith("Answer: B") else encode(s)]:
            with self.assertRaises(ValueError):
                data.record(question, invalid)

    def test_strata_no_truncation_and_overlap(self):
        def q(i, text):
            return data.Question("mmlu", str(i), "math", text, list("abcd"), 0)
        pool = [q(0, "x" * 800), q(1, "eligible"), q(2, "another"), q(3, "third")]
        first = data.sample(pool, 2, encode, set(), set())
        self.assertEqual(first, data.sample(pool[::-1], 2, encode, set(), set()))
        self.assertEqual(len(first[0]), 2)
        self.assertTrue(all(len(r["tokens"]) <= 503 for r in first[0]))
        with self.assertRaises(ValueError):
            data.sample(pool, 4, encode, set(), set())
        with self.assertRaises(ValueError):
            data.sample(pool, 1, encode, set(), data.spans(encode(pool[1].prompt())))

    def test_normalized_question_exclusion_and_exact_span_boundaries(self):
        question = data.arc_question(arc())
        with self.assertRaises(ValueError):
            data.sample([question], 1, encode, {"which?"}, set())
        self.assertEqual(len(data.spans(list(range(31)))), 0)
        self.assertEqual(len(data.spans(list(range(32)))), 1)
        self.assertEqual(len(data.spans(list(range(33)))), 2)

    def test_locked_export_rejects_changes(self):
        with self.assertRaises(ValueError):
            data.lock_inputs([{"id": "mmlu:123"}], "0" * 64)

    def test_expanded_panel_contains_entire_smoke_panel(self):
        def q(i, text):
            return data.Question("mmlu", str(i), "math", text, list("abcd"), 0)
        pools = {"math": [q(i, str(i)) for i in range(20)],
                 "history": [q(100+i, str(i)) for i in range(20)]}
        smoke, _ = data.panel(pools, encode, set(), set(), False)
        expanded, _ = data.panel(pools, encode, set(), set(), True)
        self.assertEqual(len(smoke), 4)
        self.assertEqual(len(expanded), 16)
        self.assertEqual(expanded[:4], smoke)

    def test_write_once_verify_and_detect_tampering(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "pilot"
            data.export(out, b"example", {"a": 1}, verify=False)
            data.export(out, b"example", {"a": 1}, verify=True)
            with self.assertRaises(FileExistsError):
                data.export(out, b"change", {}, verify=False)
            with self.assertRaises(ValueError):
                data.export(out, b"change", {"a": 1}, verify=True)


if __name__ == "__main__":
    unittest.main()
