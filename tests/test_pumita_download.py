"""Offline terminal feedback and resumable official-weight download checks."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

from pumita.cli import main
from pumita.runtime import local
from pumita.runtime._download_progress import DownloadProgress
from pumita.storage import read


class Terminal(io.StringIO):
    def isatty(self):
        return True


class Response:
    def __init__(self, chunks, *, status=200, headers=None):
        self.chunks = iter(chunks)
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self, size):
        chunk = next(self.chunks, b"")
        if isinstance(chunk, BaseException):
            raise chunk
        return chunk


class DownloadFeedbackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.payload = b"sample-data!"
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.enterContext(patch.dict(local.PACKS, {"2.75": ("d275", len(self.payload), self.sha, "revision")}))
        self.enterContext(patch.dict(os.environ, PUMITA_HOME=str(self.root), PUMITA_CALDERA=""))
        self.dest = self.root / "model.basalt"

    def test_interruption_then_resume_preserves_bytes_and_reports_offset(self):
        terminal = Terminal()
        first = Response([self.payload[:6], IncompleteRead(b"discarded")])
        with redirect_stderr(terminal), patch.object(local, "urlopen", return_value=first):
            with self.assertRaisesRegex(ValueError, "Transfer interrupted"):
                local.download("2.75", self.dest)
        part = self.dest.with_suffix(".partial")
        self.assertEqual(part.read_bytes(), self.payload[:6])
        self.assertFalse(self.dest.exists())
        receipt = self.dest.with_name(self.dest.name + ".download.json")
        self.assertEqual((read(receipt)["status"], read(receipt)["received"]), ("interrupted", 6))
        self.assertIn("Downloading qwen4:2.75: 0 / 12 bytes", terminal.getvalue())
        self.assertIn("Interrupted qwen4:2.75: 6 / 12 bytes", terminal.getvalue())
        self.assertNotIn("Verified", terminal.getvalue())
        terminal = Terminal()
        remaining = Response([self.payload[6:]], status=206, headers={"Content-Range": "bytes 6-11/12"})
        with redirect_stderr(terminal), patch.object(local, "urlopen", return_value=remaining) as get:
            self.assertEqual(local.download("2.75", self.dest), self.dest)
        self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=6-")
        self.assertEqual(self.dest.read_bytes(), self.payload)
        self.assertEqual(read(receipt)["status"], "verified")
        self.assertIn("Resuming qwen4:2.75: 6 / 12 bytes (50.0%)", terminal.getvalue())
        self.assertIn("Verifying SHA-256", terminal.getvalue())
        self.assertIn("Verified qwen4:2.75: 12 / 12 bytes (100.0%)", terminal.getvalue())

    def test_periodic_feedback_is_throttled_and_overwrites_one_terminal_line(self):
        terminal = Terminal()
        now = [0.0]
        progress = DownloadProgress("model", 1000, 0, stream=terminal, clock=lambda: now[0])
        for i in range(1, 101):
            now[0] = i / 10
            progress.update(i * 10)
        progress.verifying()
        progress.finish()
        text = terminal.getvalue()
        # Initial display, two timed updates, hash phase and verified completion.
        self.assertEqual(text.count("\r"), 5)
        self.assertEqual(text.count("\n"), 2)
        self.assertIn("500 / 1,000 bytes (50.0%)", text)

    def test_ctrl_c_and_timeout_report_recovery_even_with_redirected_output(self):
        for error, cause in ((KeyboardInterrupt(), "Ctrl+C"), (TimeoutError("timed out"), "timed out")):
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as home:
                output, errors = io.StringIO(), io.StringIO()
                with (patch.dict(os.environ, PUMITA_HOME=home), patch.object(local, "preflight"),
                      patch.object(local, "urlopen", return_value=Response([self.payload[:6], error])),
                      redirect_stdout(output), redirect_stderr(errors)):
                    self.assertEqual(main(["install", "2.75"]), 1)
                self.assertEqual(output.getvalue(), "")
                weights = Path(home) / "weights"
                part, = weights.glob("*.partial")
                receipt, = weights.glob("*.download.json")
                self.assertEqual(part.read_bytes(), self.payload[:6])
                self.assertEqual((read(receipt)["status"], read(receipt)["received"]), ("interrupted", 6))
                self.assertIn(cause, errors.getvalue())
                self.assertIn(str(part.resolve()), errors.getvalue())
                self.assertIn("install qwen4:2.75", errors.getvalue())
                self.assertNotIn("active", read(Path(home) / "config.json"))

    def test_unreachable_server_does_not_claim_to_have_saved_a_file(self):
        terminal = Terminal()
        with redirect_stderr(terminal), patch.object(local, "urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaisesRegex(ValueError, "timed out.*install qwen4:2.75"):
                local.download("2.75", self.dest)
        self.assertNotIn("preserved", terminal.getvalue())
        self.assertFalse(self.dest.with_suffix(".partial").exists())

    def test_redirected_stderr_is_silent_and_cli_stdout_remains_json(self):
        output, error = io.StringIO(), io.StringIO()
        with (redirect_stdout(output), redirect_stderr(error),
              patch.object(local, "preflight"),
              patch.object(local, "urlopen", return_value=Response([self.payload]))):
            self.assertEqual(main(["install", "qwen4:2.75"]), 0)
        self.assertEqual(error.getvalue(), "")
        self.assertEqual(json.loads(output.getvalue())["sha256"], self.sha)
        self.assertNotIn("Downloading", output.getvalue())

    def test_interactive_download_keeps_cli_stdout_json(self):
        output, error = io.StringIO(), Terminal()
        with (redirect_stdout(output), redirect_stderr(error),
              patch.object(local, "preflight"),
              patch.object(local, "urlopen", return_value=Response([self.payload]))):
            self.assertEqual(main(["install", "2.75"]), 0)
        self.assertEqual(json.loads(output.getvalue())["sha256"], self.sha)
        self.assertIn("Downloading", error.getvalue())
        self.assertIn("Verified", error.getvalue())

    def test_failed_hash_is_not_reported_as_verified_or_retried(self):
        terminal = Terminal()
        with redirect_stderr(terminal), patch.object(local, "urlopen", return_value=Response([b"x" * 12])):
            with self.assertRaisesRegex(ValueError, "hash verification"):
                local.download("2.75", self.dest)
        self.assertIn("Verification failed", terminal.getvalue())
        self.assertNotIn("Verified qwen4", terminal.getvalue())
        with patch.object(local, "urlopen", side_effect=AssertionError("No retry")):
            with self.assertRaisesRegex(ValueError, "Previous download failed"):
                local.download("2.75", self.dest)

    def test_offline_complete_partial_reports_verification_without_network(self):
        self.dest.with_suffix(".partial").write_bytes(self.payload)
        terminal = Terminal()
        with redirect_stderr(terminal), patch.object(local, "urlopen", side_effect=AssertionError("No network")):
            local.download("2.75", self.dest, offline=True)
        self.assertEqual(self.dest.read_bytes(), self.payload)
        self.assertIn("Verifying SHA-256", terminal.getvalue())
        self.assertIn("Verified", terminal.getvalue())

    def test_broken_terminal_does_not_break_the_transfer(self):
        class BrokenTerminal(Terminal):
            def write(self, text):
                raise OSError("terminal closed")

        with redirect_stderr(BrokenTerminal()), patch.object(local, "urlopen", return_value=Response([self.payload])):
            self.assertEqual(local.download("2.75", self.dest), self.dest)
        self.assertEqual(self.dest.read_bytes(), self.payload)

    def test_closed_terminal_is_silent_and_does_not_break_the_transfer(self):
        terminal = Terminal()
        terminal.close()
        with redirect_stderr(terminal), patch.object(local, "urlopen", return_value=Response([self.payload])):
            self.assertEqual(local.download("2.75", self.dest), self.dest)
        self.assertEqual(self.dest.read_bytes(), self.payload)


if __name__ == "__main__":
    unittest.main()
