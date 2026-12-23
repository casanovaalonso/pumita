"""Paired reporting must reject mismatched inputs and unaccounted overhead."""
from copy import deepcopy
import json
import unittest
from quality_report import check_sushi, check_run, REFERENCE, SUSHI_SHA


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads(REFERENCE.read_bytes())["layers"][2]
        self.data = deepcopy(self.ref)
        self.data["variants"] = {"circular": self.data["variants"]["adaptive_rank"]}
        self.data.update(hip={"circular":[2.,16.]}, cpu_transform={"circular":.01},
                         decoder_sha256="ab"*32, dll_sha256="cd"*32)

    def test_bad_evaluation(self):
        check_run(self.data, self.ref, ("circular",))
        self.data["dev_routes_sha256"] = "33"*32
        with self.assertRaises(ValueError):
            check_run(self.data, self.ref, ("circular",))

    def test_bad_measurements(self):
        for key in ("bytes", "relative_l2", "mean_window"):
            data = deepcopy(self.data)
            data["variants"]["circular"][key] *= 2
            with self.assertRaises(ValueError):
                check_run(data, self.ref, ("circular",))

    def test_stray_timing(self):
        self.data["hip"]["input"] = [100., 100.]
        with self.assertRaises(ValueError):
            check_run(self.data, self.ref, ("circular",))

    def test_side_vectors(self):
        s = deepcopy(self.ref)
        s.update(s["variants"]["reset"])
        s.update(sha256=SUSHI_SHA)
        with self.assertRaises(ValueError):
            check_sushi(s, self.ref)
        s["bytes"] = 230424576
        check_sushi(s, self.ref)
        s["windows"][0] *= 2.
        with self.assertRaises(ValueError):
            check_sushi(s, self.ref)


if __name__ == "__main__":
    unittest.main()
