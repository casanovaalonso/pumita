"""CPU-only protocol tests for the two-turn local chat example."""

import importlib.util
import io
import json
import unittest
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/chat.py"
spec = importlib.util.spec_from_file_location("pumita_chat_example", EXAMPLE)
chat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat)


def event(value):
    return b"data: " + json.dumps(value).encode() + b"\n\n"


def chunk(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def fixtures():
    models = {"object": "list", "data": [{"id": "qwen4"}]}
    first = {"choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
             "usage": {"completion_tokens": 3}}
    stream = (event(chunk({"role": "assistant"})) + event(chunk({"content": "Good"}))
              + event(chunk({"content": "bye!"})) + event(chunk(finish="stop")) + b"data: [DONE]\n\n")
    return models, first, stream


class FakeOpener:
    def __init__(self, models, first, stream):
        self.replies = [json.dumps(models).encode(), json.dumps(first).encode(), stream]
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        return io.BytesIO(self.replies.pop(0))


class ChatExampleTests(unittest.TestCase):
    def test_two_turns_with_history_and_complete_stream(self):
        opener = FakeOpener(*fixtures())
        output = io.StringIO()
        chat.run(8081, output=output, opener=opener)
        self.assertIn("Hello!", output.getvalue())
        self.assertIn("Goodbye!", output.getvalue())
        self.assertEqual(len(opener.calls), 3)
        self.assertEqual([r.full_url for r, _ in opener.calls], [
            "http://127.0.0.1:8081/v1/models", "http://127.0.0.1:8081/v1/chat/completions",
            "http://127.0.0.1:8081/v1/chat/completions"])
        first = json.loads(opener.calls[1][0].data)
        second = json.loads(opener.calls[2][0].data)
        self.assertEqual(first["model"], "qwen4")
        self.assertEqual(first["max_tokens"], chat.MAX_TOKENS)
        self.assertFalse(first["stream"])
        self.assertTrue(second["stream"])
        self.assertEqual(second["messages"][:2], first["messages"] + [{"role": "assistant", "content": "Hello!"}])
        self.assertEqual(second["messages"][2]["role"], "user")
        self.assertTrue(all(timeout == chat.TIMEOUT for _, timeout in opener.calls))

    def test_refuses_missing_model_and_oversized_first_completion(self):
        models, first, stream = fixtures()
        with self.assertRaisesRegex(ValueError, "advertise"):
            chat.run(8081, output=io.StringIO(), opener=FakeOpener({"data": []}, first, stream))
        first["usage"]["completion_tokens"] = chat.MAX_TOKENS + 1
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            chat.run(8081, output=io.StringIO(), opener=FakeOpener(models, first, stream))
        for port in (0, 65536):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, "Port"):
                chat.run(port, output=io.StringIO(), opener=FakeOpener(models, first, stream))

    def test_stream_errors_limits_and_incomplete_closure(self):
        samples = (
            (event(chunk({"content": "Hi"})), "before \\[DONE\\]"),
            (event({"error": {"message": "engine failed"}}), "engine failed"),
            (event(chunk({"content": "Hi"})) + b"data: [DONE]\n\n", "finish reason"),
            (b"data: " + b"x" * (chat.MAX_LINE + 1) + b"\n\n", "size limit"),
        )
        for stream, expected in samples:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                chat.stream_answer(io.BytesIO(stream), io.StringIO())

    def test_length_reason_is_visible(self):
        models, first, stream = fixtures()
        first["choices"][0]["finish_reason"] = "length"
        stream = stream.replace(b'"finish_reason": "stop"', b'"finish_reason": "length"')
        output = io.StringIO()
        chat.run(8081, output=output, opener=FakeOpener(models, first, stream))
        self.assertEqual(output.getvalue().count("token or context limit"), 2)


if __name__ == "__main__":
    unittest.main()
