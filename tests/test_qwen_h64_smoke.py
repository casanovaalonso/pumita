"""Protocol failures must invalidate H64 generation even on exit code zero."""
import hashlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_h64_smoke as smoke


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(name="test", prompt=[1]*128, length=2,
                         sha256=hashlib.sha256(struct.pack("<2i", 0, 42)).hexdigest())
        self.data = (b"INFO quant=Trellis-H64-2.25 expert_slots=10240 spill_experts=0 spec=1\n"
                     b"READY 1024 stop\nRESUME 0\nPP 128 128 34 44\nREUSED 0\nT 0\nT 42\n"
                     b"DONE 2 128 100 1 length 0 0 0 0 0 0 0 0.0 128 0 2\n")

    def exercise(self, data, code=0):
        self.child = Mock(stdout=io.BytesIO(data), stdin=io.BytesIO())
        self.child.wait.return_value = code
        with patch.object(smoke, "cases", return_value=[self.case]):
            return smoke.exercise(self.child, io.BytesIO())

    def test_locked_fixture(self):
        cases = smoke.cases()
        self.assertEqual([len(c["prompt"]) for c in cases], [128]*5)
        self.assertEqual([c["length"] for c in cases], [64]+[512]*4)
        self.assertTrue(all(0 <= i < 248320 for c in cases for i in c["prompt"]))

    def test_d275_fixture_is_independent_and_matches_published_hashes(self):
        import json
        rows = smoke.cases("d275")
        published = json.loads((Path(__file__).resolve().parents[1] /
                                "results/qwen4-caldera/d275.json").read_text())
        self.assertEqual([len(c["prompt"]) for c in rows], [128]*5)
        self.assertEqual([c["length"] for c in rows], [64]+[512]*4)
        self.assertEqual([c["sha256"] for c in rows[1:]],
                         published["models"]["d275"]["generated_ids_le_i32_sha256"])
        self.assertNotEqual(smoke.FIXTURE_SHA256, smoke.D275_FIXTURE_SHA256)
        self.assertNotEqual(rows, smoke.cases())

    def test_d275_requires_its_own_info_and_rejects_uniform_info(self):
        mixed = self.data.replace(b"quant=Trellis-H64-2.25", b"quant=Trellis-H64-Mixed-Down")
        for data, pack, valid in ((mixed, "d275", True), (self.data, "d275", False),
                                  (mixed, "uniform", False), (self.data, "uniform", True),
                                  (mixed.replace(b"quant=Trellis-H64-Mixed-Down", b"quant=Trellis-H64-Mixed-Down quant=Trellis-H64-2.25"), "d275", False)):
            child = Mock(stdout=io.BytesIO(data), stdin=io.BytesIO())
            child.wait.return_value = 0
            with self.subTest(pack=pack, valid=valid), patch.object(smoke, "cases", return_value=[self.case]):
                if valid:
                    self.assertEqual(smoke.exercise(child, io.BytesIO(), pack=pack)[0]["count"], 2)
                else:
                    with self.assertRaises(ValueError):
                        smoke.exercise(child, io.BytesIO(), pack=pack)

    def test_history_is_authenticated_against_selected_pack(self):
        other = dict(self.case, sha256=smoke.ids_sha256([0, 41]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"server.out"
            path.write_bytes(self.data)
            with patch.object(smoke, "cases", side_effect=lambda pack="uniform":
                              [self.case] if pack == "uniform" else [other]):
                self.assertEqual(smoke.authenticated_history(path, pack="uniform"), {"test": [0, 42]})
                with self.assertRaisesRegex(ValueError, "Unauthenticated historical IDs"):
                    smoke.authenticated_history(path, pack="d275")
                path.write_bytes(self.data.replace(b"T 42", b"T 41"))
                self.assertEqual(smoke.authenticated_history(path, pack="d275"), {"test": [0, 41]})
                with self.assertRaisesRegex(ValueError, "Unauthenticated historical IDs"):
                    smoke.authenticated_history(path, pack="uniform")
                mixed = self.data.replace(b"quant=Trellis-H64-2.25", b"quant=Trellis-H64-Mixed-Down")
                child = Mock(stdout=io.BytesIO(mixed), stdin=io.BytesIO())
                with self.assertRaises(smoke.ParityError) as caught:
                    smoke.exercise(child, io.BytesIO(), path, pack="d275")
                self.assertEqual(caught.exception.diagnostic["first_difference"],
                                 dict(step=1, observed_id=42, expected_id=41))

    def test_info_requires_consistent_values_and_ignores_other_lines(self):
        for field, wrong in ((b"quant", b"other"), (b"expert_slots", b"1"),
                             (b"spill_experts", b"1"), (b"spec", b"2")):
            contradiction = self.data.replace(b"READY 1024 stop", b"INFO " + field + b"=" + wrong + b"\nREADY 1024 stop")
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.exercise(contradiction)
        duplicate = self.data.replace(b"READY 1024 stop", b"INFO quant=Trellis-H64-2.25 expert_slots=10240 spill_experts=0 spec=1\nREADY 1024 stop")
        self.assertEqual(self.exercise(duplicate)[0]["count"], 2)
        outside_info = self.data.replace(b"INFO quant=", b"NOTICE quant=")
        with self.assertRaises(ValueError):
            self.exercise(outside_info)
        ignored = self.data.replace(b"READY 1024 stop", b"NOTICE expert_slots=1 spec=99\nREADY 1024 stop")
        self.assertEqual(self.exercise(ignored)[0]["count"], 2)

    def test_runtime_family(self):
        self.assertFalse(smoke.valid_runtime(["70226.2"]))
        self.assertTrue(smoke.valid_runtime(["70253.21"]))
        for bad in ([], ["60450.10"], ["60551.38"], ["70126.2"], ["70253.20"], ["70253.21"]*2, ["70226.2"]*2):
            self.assertFalse(smoke.valid_runtime(bad))

    def test_single_zero_is_legal(self):
        self.assertEqual(self.exercise(self.data)[0]["count"], 2)
        self.assertTrue(self.child.stdin.getvalue().endswith(b"\nQUIT\n"))

    def test_fail_closed(self):
        for old, new in ((b"T 42", b"T 0"), (b"T 42", b"T -1"), (b"T 42", b"T 41"),
                         (b"T 42", b"ERR dropped"), (b"T 42", b"T 42\nT 7"),
                         (b"100 1 length", b"100 nan length"), (b"REUSED 0", b"REUSED 1"),
                         (b"length", b"stop"), (b"128 0 2", b"128 1 2"),
                         (b"spec=1", b"spec=2"), (b"spill_experts=0", b"spill_experts=1")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.exercise(self.data.replace(old, new))
        for data, code in ((self.data, 1), (self.data+b"T 1\n", 0), (self.data[:100], 0)):
            with self.assertRaises(ValueError):
                self.exercise(data, code)


    def test_hash_only_failure_does_not_invent_token_evidence(self):
        with self.assertRaises(smoke.ParityError) as caught:
            self.exercise(self.data.replace(b"T 42", b"T 41"))
        diagnostic = caught.exception.diagnostic
        self.assertIsNone(diagnostic["first_difference"])
        self.assertFalse(diagnostic["historical_ids_available"])
        self.assertEqual(diagnostic["expected_sha256"], self.case["sha256"])
        self.assertEqual(diagnostic["sha256"], smoke.ids_sha256([0, 41]))
        self.assertIsNone(diagnostic["first_length_error"])
        self.assertFalse(diagnostic["all_zero"])

    def test_exact_difference_and_lengths(self):
        done = self.data.splitlines()[-1].decode().split()
        for ids, step, observed, expected, length_error in (
                ([0, 41], 1, 41, 42, None),
                ([0], 1, None, 42, 1),
                ([0, 42, 7], 2, 7, None, 2),
                ([], 0, None, 0, 0),
                ([0, 0], 1, 0, 42, None)):
            with self.subTest(ids=ids), self.assertRaises(smoke.ParityError) as caught:
                smoke.checked_reply(self.case, ids, done, [0, 42])
            diagnostic = caught.exception.diagnostic
            self.assertEqual(diagnostic["first_difference"],
                             dict(step=step, observed_id=observed, expected_id=expected))
            self.assertEqual(diagnostic["first_length_error"], length_error)
            self.assertEqual(diagnostic["all_zero"], bool(ids) and not any(ids))
            self.assertEqual(diagnostic["sha256"], smoke.ids_sha256(ids))

    def test_authenticate_history_file_and_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.out"
            path.write_bytes(self.data)
            with patch.object(smoke, "cases", return_value=[self.case]):
                for source in (path, Path(directory)):
                    self.assertEqual(smoke.authenticated_history(source), {"test": [0, 42]})
                    child = Mock(stdout=io.BytesIO(self.data.replace(b"T 42", b"T 41")),
                                 stdin=io.BytesIO())
                    with self.assertRaises(smoke.ParityError) as caught:
                        smoke.exercise(child, io.BytesIO(), source)
                    self.assertEqual(caught.exception.diagnostic["first_difference"],
                                     dict(step=1, observed_id=41, expected_id=42))
                for data in (self.data.replace(b"T 42", b"T 41"),
                             self.data.replace(b"T 42", b"T 42 17"),
                             self.data.replace(b"T 42", b"T -1"),
                             self.data.replace(b"T 42\n", b""),
                             self.data.replace(b"DONE", b"MISSING"),
                             self.data + b"T 5\n", self.data + self.data):
                    path.write_bytes(data)
                    with self.subTest(data=data), self.assertRaises(ValueError):
                        smoke.authenticated_history(path)

    def test_untrusted_ids_cannot_be_a_diagnostic_oracle(self):
        with self.assertRaisesRegex(ValueError, "Unauthenticated historical IDs"):
            smoke.parity_diagnostic(self.case, [0, 41], [0, 41])

    def test_extra_token_has_length_evidence(self):
        with self.assertRaises(smoke.ParityError) as caught:
            self.exercise(self.data.replace(b"T 42", b"T 42\nT 7"))
        self.assertEqual(caught.exception.diagnostic["first_length_error"], 2)
        self.assertEqual(caught.exception.diagnostic["observed_count"], 3)

    def test_report_preserves_failed_request_diagnostic(self):
        diagnostic = smoke.parity_diagnostic(self.case, [0, 41], [0, 42])
        child = Mock()
        child.__enter__ = Mock(return_value=child)
        child.__exit__ = Mock(return_value=False)
        child.wait.return_value = 0
        with tempfile.TemporaryDirectory() as directory:
            engine = Path(directory) / "engine"
            engine.write_bytes(b"not executed")
            out = Path(directory) / "report"
            with patch.object(smoke.subprocess, "Popen", return_value=child), \
                    patch.object(smoke, "Timer"), \
                    patch.object(smoke, "exercise", side_effect=smoke.ParityError("mismatch", diagnostic)):
                with self.assertRaises(smoke.ParityError):
                    smoke.smoke([str(engine)], directory, {"HIP_VISIBLE_DEVICES": "0"}, out)
            report = smoke.json.loads((out / "result.json").read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(report["parity_failure"], diagnostic)
