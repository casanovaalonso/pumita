import os
import unittest
from unittest.mock import patch

from reference import ember_safe_grade as grade


class CodeGradingTests(unittest.TestCase):
    def test_upstream_filter(self):
        self.assertTrue(grade.unsafe("humaneval", "import sys"))
        self.assertFalse(grade.unsafe("mbpp", "import sys"))
        self.assertTrue(grade.unsafe("mbpp", "import os"))

    def test_no_host_execution(self):
        with patch.object(grade.subprocess, "run") as call:
            call.return_value.returncode = 125
            with self.assertRaises(RuntimeError):
                grade.isolated("print(179)")
            cmd = call.call_args.args[0]
            self.assertEqual(cmd[0], "docker")
            for flag in ("--network=none", "--read-only", "--cap-drop=ALL",
                         "--pull=never", "--user=65534:65534"):
                self.assertIn(flag, cmd)
            self.assertNotIn("print(179)", cmd)
            self.assertEqual(call.call_args.kwargs["input"], b"print(179)")

    def test_reject_incomplete_and_duplicate_rows(self):
        data = [{"task_id": 11}, {"task_id": 12}]
        result = dict(task="mbpp", task_id=11, i=0, completion="pass")
        for rows in ([result], [result, result]):
            with self.assertRaises(ValueError):
                grade.align("mbpp", data, rows)

    @unittest.skipUnless(os.getenv("EMBER_DOCKER_TEST"), "requires local Docker image")
    def test_container(self):
        self.assertEqual(grade.isolated("assert 2+2 == 4"), "pass")
        self.assertEqual(grade.isolated("assert False"), "fail")
        self.assertEqual(grade.isolated("raise SystemExit(0)"), "fail")
        self.assertEqual(grade.isolated("import os; assert os.getuid()==65534"), "pass")
