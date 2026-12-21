import json
import unittest

from evaluation.granite_statistics import summarize


class GraniteStatisticsTests(unittest.TestCase):
    def data(self):
        return {k: [v] * 64 for k, v in
                dict(base=2., independent=1., joint=.5, random=1.5, shuffled=1.8).items()}

    def test_constant_and_rule(self):
        result = summarize(self.data())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["differences"]["joint-independent"]["mean"], -.5)
        self.assertEqual(result["differences"]["joint-independent"]["ci95"], [-.5, -.5])
        self.assertTrue(result["expand"])
        data = self.data()
        data["base"] = [.4] * 64
        self.assertFalse(summarize(data)["expand"])
        data["base"] = [.5] * 64
        self.assertTrue(summarize(data)["expand"])
        data["independent"] = [.5] * 64
        self.assertFalse(summarize(data)["expand"])

    def test_reject_invalid(self):
        for bad in (float("nan"), float("inf"), -.1):
            data = self.data()
            data["joint"][2] = bad
            with self.assertRaises(ValueError):
                summarize(data)
        data = self.data()
        data["base"].pop()
        with self.assertRaises(ValueError):
            summarize(data)
        del data["base"]
        with self.assertRaises(ValueError):
            summarize(data)

    def test_paired_reproducible(self):
        data = self.data()
        data["independent"] = [float(i) for i in range(64)]
        data["joint"] = [i + .25 for i in range(64)]
        result = summarize(data)
        self.assertEqual(result, summarize(data))
        self.assertEqual(result["differences"]["joint-independent"]["ci95"], [.25, .25])
