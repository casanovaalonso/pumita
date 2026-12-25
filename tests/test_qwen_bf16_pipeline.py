"""Exercise the isolated H64 workers with synthetic files and no accelerator."""
from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_bf16_run as runner


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()
        self.args = Namespace(encoder=self.out/"custom encoder", encoder_device="1",
                              hip=self.out/"hip", teacher_runtime=self.out/"teacher",
                              corpus_export=self.out/"export", check_inputs=True, batch=16)
        self.args.teacher_runtime.mkdir()
        self.header = self.args.hip/"include/hip/hip_version.h"
        self.header.parent.mkdir(parents=True)
        self.header.write_text("#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n")
        for path in (self.args.encoder/"trellis_tiled.dll", self.args.hip/"bin"/"amdhip64_7.dll"):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture")

    def test_export_preflight_does_not_scan_weights(self):
        with patch.object(runner, "call") as call, patch.object(runner, "verify_inventory") as scan:
            runner.run(self.args, self.out, self.out)
        scan.assert_not_called()
        call.assert_called_once()
        self.assertEqual(call.call_args.args[2:], ("--verify-export", "--out", self.args.corpus_export))

    def test_reject_other_sdk_before_starting_a_worker(self):
        for major, minor in [(6, 4), (7, 1), (7, 20)]:
            self.header.write_text(f"#define HIP_VERSION_MAJOR {major}\n#define HIP_VERSION_MINOR {minor}\n")
            with self.subTest(major=major, minor=minor), patch.object(runner, "call") as call, \
                    self.assertRaisesRegex(ValueError, "HIP SDK"):
                runner.prepare_inputs(self.args, self.out)
            call.assert_not_called()

    def test_source_mode_and_separate_environments(self):
        self.args.corpus_export = None
        with patch.object(runner, "call") as call, patch.dict(os.environ, HIP_VISIBLE_DEVICES="9"):
            teacher, enc, corpus, _ = runner.prepare_inputs(self.args, self.out)
        call.assert_called_once_with("qwen_bf16_corpus.py", teacher, "--verify", "--out", corpus)
        self.assertEqual(corpus, self.out/"corpus")
        self.assertNotIn("HIP_VISIBLE_DEVICES", teacher)
        self.assertEqual(teacher["PYTHONPATH"].split(os.pathsep)[0], str(self.args.teacher_runtime))
        self.assertEqual(enc["HIP_VISIBLE_DEVICES"], "1")
        self.assertEqual(enc["PYTHONPATH"], str(runner.SCRIPTS))
        self.assertEqual(enc["PATH"].split(os.pathsep)[0], str(self.args.hip/"bin"))

    def test_reject_invalid_paths_and_ordinal(self):
        for key, value in (("encoder", self.out), ("hip", self.out),
                           ("teacher_runtime", self.out/"missing"), ("encoder_device", "1,0")):
            with self.subTest(key=key), patch.object(self.args, key, value), \
                    patch.object(runner, "call") as call, self.assertRaises(ValueError):
                runner.prepare_inputs(self.args, self.out)
            call.assert_not_called()

    def test_forward_and_encoder_receive_custom_paths(self):
        self.args.check_inputs = False
        (self.out/"capture").mkdir()
        (self.out/"banks").mkdir()
        calls = []

        def collect(name, env, *args):
            calls.append(name)
            if name == "qwen_bf16_forward.py":
                self.assertEqual(args[args.index("--corpus")+1], self.args.corpus_export)
            if name == "qwen_bf16_encode.py":
                self.assertEqual(args[args.index("--encoder")+1], self.args.encoder)
                layer = args[args.index("--layer")+1]
                (self.out/"banks"/f"layer-{layer:02}.json").write_text(
                    json.dumps({"bank_sha256": f"{layer:064x}", "unseen": []}))

        with patch.object(runner, "call", side_effect=collect), patch.object(runner, "log"), \
                patch.object(runner, "check_chain", side_effect=[0, 40]), \
                patch.object(runner, "verify_inventory", return_value={"complete": True}):
            runner.run(self.args, self.out, self.out)
        self.assertEqual(calls, ["qwen_bf16_corpus.py", "qwen_bf16_forward.py"] +
                         ["qwen_bf16_forward.py", "qwen_bf16_encode.py"]*40)
        layers = json.loads((self.out/"banks/manifest.json").read_bytes())["layers"]
        self.assertEqual(len(layers), 40)


if __name__ == "__main__":
    unittest.main()
