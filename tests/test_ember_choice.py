import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class ChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(Path(__file__).parent/"reference"), "tools", *sys.path]):
            import ember_choice
            cls.scoring = ember_choice

    def test_normalization_and_ties(self):
        rows = [([([0],[1],[-2.]),([0],[2],[-3.])],[1,3],1,True)]
        self.assertEqual(self.scoring.summarize(rows,"arc_easy")["correct"], 0)
        self.assertEqual(self.scoring.summarize(rows,"arc_challenge")["correct"], 1)
        rows[0][0][0][2][0] = -3.
        self.assertEqual(self.scoring.summarize(rows,"winogrande")["correct"], 1)
        self.assertEqual(self.scoring.summarize(rows,"piqa")["correct"], 0)

    def test_subject_prefix(self):
        common = self.scoring.shared_length
        self.assertEqual(common([[0,1,2],[0,1,4],[0,1,3]]),2)
        self.assertEqual(common([[0,1],[0,1,2]]),1)
        self.assertEqual(common([[0,1,2]]),2)

    def test_mmlu(self):
        import types
        tok = object()

        def mmlu(scorer, count):
            self.assertIs(scorer.tok, tok)
            return scorer.next_token([[0, i] for i in range(12)],[1,2,3,4])

        bench = types.SimpleNamespace(mmlu=mmlu, read_jsonl=lambda *_:
                                     [dict(subject="first",answer=1)]*11 + [dict(subject="second",answer=2)])
        items = list(self.scoring.questions(bench,tok,"mmlu"))
        self.assertEqual([x[-1] for x in items], [True]*10+[False,True])
        self.assertEqual(items[11][0][0], ([0,11],[1,2,3,4]))

    def test_missing_score(self):
        with self.assertRaises(ValueError):
            self.scoring.summarize([([([0],[1],[float("nan")])],[1],0,True)],"piqa")
