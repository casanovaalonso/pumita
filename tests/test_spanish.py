import re
import unittest

from evaluation.spanish import score_spanish, spanish_manifest


class SpanishTests(unittest.TestCase):
    def test_manifest(self):
        manifest = spanish_manifest()
        self.assertEqual(manifest, spanish_manifest())
        self.assertEqual(manifest["split"], "dev")
        rows = manifest["rows"]
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({row["id"] for row in rows}), 50)
        self.assertEqual(len({row["question"] for row in rows}), 50)
        self.assertEqual({row["domain"] for row in rows}, {"local_es"})
        self.assertTrue(all(row["question"].endswith("Devuelve solo la respuesta.") for row in rows))

    def test_arithmetic_independently(self):
        cases = [row for row in spanish_manifest()["rows"] if row["id"].startswith("es-calc-")]
        self.assertEqual(len(cases), 20)
        expected = [17, 26, 22, 21, 33, 5, 23, 24, 84, 99,
                    96, 132, 72, 81, 56, 90, 12, 14, 11, 13]
        self.assertEqual([int(row["answer"]) for row in cases], expected)
        for row in cases:
            self.assertRegex(row["question"], re.compile(r"[0-9]"))

    def test_text_comparison(self):
        self.assertTrue(score_spanish(" \nQ-03\t", "Q-03"))
        for output in ("q-03", "Q-3", "Q -03", "Respuesta: Q-03", "Q-03\nQ-03"):
            with self.subTest(output=output):
                self.assertFalse(score_spanish(output, "Q-03"))


if __name__ == "__main__":
    unittest.main()
