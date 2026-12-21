"""Synthetic source projections only. No datasets or answer columns."""
import unittest
from collections import Counter

from evaluation.task_sampling import largest_remainder, sample_gsm8k, sample_mmlu


def mmlu(i):
    return dict(id=f"mmlu-{i}", origin=f"cais/mmlu/all/test/{i}",
                question=f"Question {i}?", subject=f"s{i % 57:02d}", choices=list("ABCD"))


def gsm(i):
    return dict(id=f"g{i}", origin=f"problem-{i}", question=f"Number {i}?")


def previous():
    return [dict(category="mmlu256", id=mmlu(i)["id"], origin=mmlu(i)["origin"],
                 question=mmlu(i)["question"]) for i in range(256)]


class SamplingTests(unittest.TestCase):
    def test_exact_remainders_and_ties(self):
        self.assertEqual(largest_remainder({"b": 3, "c": 2, "a": 3}, 4),
                         {"a": 2, "b": 1, "c": 1})
        self.assertEqual(largest_remainder({"b": 10**20+1, "a": 10**20}, 1),
                         {"a": 0, "b": 1})
        for counts, n in (({"a": 1}, 2), ({"a": True}, 1), ({"a": 1}, False), ({}, 1)):
            with self.assertRaises(ValueError):
                largest_remainder(counts, n)

    def test_mmlu_stratified(self):
        rows = [mmlu(i) for i in range(256+57*40)]
        a = sample_mmlu(rows, previous(), 11)
        self.assertEqual(len(set(r["id"] for r in a)), 2048)
        self.assertEqual(Counter(r["subject"] for r in a),
                         {f"s{i:02d}": 36 if i < 53 else 35 for i in range(57)})
        self.assertEqual(a, sample_mmlu(reversed(rows), previous(), 11))
        self.assertNotEqual({r["id"] for r in a},
                            {r["id"] for r in sample_mmlu(rows, previous(), 29)})
        self.assertEqual(len(sample_mmlu(rows, previous(), 11, 2050)), 2050)
        self.assertTrue(all(r["text"].endswith("D. D\nAnswer:") for r in a))

    def test_mmlu_excludes_identity_and_permuted_questions(self):
        rows = [mmlu(i) for i in range(256, 2304)]
        rows += [dict(mmlu(3000), id="mmlu-2"),
                 dict(mmlu(3001), origin=mmlu(3)["origin"]),
                 dict(mmlu(3002), question="  QUESTION   ４? ", choices=list("DCBA")),
                 dict(mmlu(3003), origin=mmlu(3002)["origin"])]
        chosen = sample_mmlu(rows, previous(), 11)
        self.assertEqual({r["id"] for r in chosen}, {f"mmlu-{i}" for i in range(256, 2304)})

    def test_gsm_problem_components(self):
        rows = [gsm(i) for i in range(1027)]
        rows += [dict(gsm(2000), origin="problem-0"),
                 dict(gsm(2001), question="NUMBER   2000?"),
                 dict(gsm(2002), origin="problem-2001"),
                 dict(gsm(2003), origin="problem-1")]
        history = [dict(id="g0"), dict(origin="problem-2"), dict(question="Number 3?")]
        chosen = sample_gsm8k(rows, history, 47)
        self.assertEqual(len(chosen), 1024)
        self.assertEqual({r["origin"] for r in chosen},
                         {"problem-1"} | {f"problem-{i}" for i in range(4, 1027)})
        self.assertEqual(chosen, sample_gsm8k(reversed(rows), history, 47))
        self.assertTrue(all(r["text"].startswith(r["question"]+"\nEnd your") for r in chosen))

    def test_gsm_seed_and_size(self):
        rows = [gsm(i) for i in range(1200)]
        a = sample_gsm8k(rows, [], 11, 1100)
        b = sample_gsm8k(rows, [], 29, 1100)
        self.assertEqual(len({r["id"] for r in a}), 1100)
        self.assertNotEqual({r["id"] for r in a}, {r["id"] for r in b})
        self.assertEqual(a, sample_gsm8k(reversed(rows), [], 11, 1100))

    def test_fails_closed(self):
        rows = [mmlu(i) for i in range(256, 2400)]
        for pool, history, n in ((rows, previous()[:-1], 2048), (rows, previous(), 2047),
                                 (rows[:-100], previous(), 2048),
                                 ([r for r in rows if r["subject"] != "s01"], previous(), 2048),
                                 (rows, previous()[:-1] + previous()[:1], 2048)):
            with self.assertRaises(ValueError):
                sample_mmlu(pool, history, 11, n)
        for n in (1023, 1025):
            with self.assertRaises(ValueError):
                sample_gsm8k(map(gsm, range(1024)), [], 11, n)
        for sample, row in ((sample_mmlu, mmlu(1)), (sample_gsm8k, gsm(1))):
            with self.assertRaisesRegex(ValueError, "projection"):
                sample([dict(row, answer=None)], previous(), 11)

    def test_zero_hamilton_quota(self):
        rows = [dict(mmlu(i+256), subject=f"s{i % 56:02d}") for i in range(56*80)]
        rows.append(dict(mmlu(5000), subject="rare"))
        quotas = largest_remainder(Counter(r["subject"] for r in rows), 2048)
        self.assertEqual(quotas["rare"], 0)
        self.assertEqual(sum(quotas.values()), 2048)
        with self.assertRaisesRegex(ValueError, "zero quota"):
            sample_mmlu(rows, previous(), 11)

    def test_ambiguous_aliases_and_boolean_indices(self):
        for bad in (dict(gsm(1030), id=True), dict(gsm(1030), origin=False)):
            with self.assertRaises(ValueError):
                sample_gsm8k([bad, *map(gsm, range(1024))], [], 11)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            sample_gsm8k([dict(gsm(1030), id=" G2 "), *map(gsm, range(1024))], [], 11)
        rows = [mmlu(i) for i in range(256, 2400)]
        rows.append(dict(mmlu(3000), question=rows[0]["question"], subject="s01"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            sample_mmlu(rows, previous(), 11)
