"""Two-turn local chat using only the Python standard library."""

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_BYTES = 1_048_576
MAX_LINE = 65_536
MAX_TOKENS = 128
TIMEOUT = 180


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(opener, base, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    return opener.open(Request(base + path, data=data, headers=headers), timeout=TIMEOUT)


def read_json(response):
    raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("JSON response exceeds the 1 MiB limit")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    if "error" in value:
        raise ValueError(f"Server error: {value['error']}")
    return value


def choice(value):
    choices = value.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected exactly one completion choice")
    return choices[0]


def completion(messages, *, stream=False):
    return dict(model="qwen4", messages=messages, max_tokens=MAX_TOKENS, temperature=0, stream=stream)


def stream_answer(response, output):
    """Consume bounded SSE events and require a finish reason and [DONE]."""
    total, data, pieces, finish = 0, [], [], None
    while True:
        raw = response.readline(MAX_LINE + 1)
        if not raw:
            raise ValueError("Stream ended before [DONE]")
        total += len(raw)
        if len(raw) > MAX_LINE or total > MAX_BYTES:
            raise ValueError("SSE response exceeds the size limit")
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith(":"):
            continue
        if line:
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            continue
        if not data:
            continue
        payload = "\n".join(data)
        data = []
        if payload == "[DONE]":
            if finish not in ("stop", "length") or not "".join(pieces).strip():
                raise ValueError("Stream ended without content and a valid finish reason")
            return "".join(pieces), finish
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise ValueError("Expected an SSE JSON object")
        if "error" in value:
            raise ValueError(f"Server stream error: {value['error']}")
        item = choice(value)
        delta = item.get("delta", {})
        if not isinstance(delta, dict):
            raise ValueError("Invalid stream delta")
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str):
                raise ValueError("Invalid stream content")
            pieces.append(content)
            print(content, end="", flush=True, file=output)
        reason = item.get("finish_reason")
        if reason is not None:
            if finish is not None or reason not in ("stop", "length"):
                raise ValueError(f"Unexpected stream finish reason: {reason}")
            finish = reason


def run(port, *, output=sys.stdout, opener=None):
    if not 1 <= port <= 65535:
        raise ValueError("Port must be in 1..65535")
    base = f"http://127.0.0.1:{port}"
    opener = opener or build_opener(ProxyHandler({}), NoRedirect())
    with request(opener, base, "/v1/models") as response:
        models = read_json(response).get("data")
    if not isinstance(models, list) or not any(isinstance(m, dict) and m.get("id") == "qwen4" for m in models):
        raise ValueError("The local server did not advertise model qwen4")
    history = [dict(role="user", content="Say hello in one short sentence.")]
    with request(opener, base, "/v1/chat/completions", completion(history)) as response:
        result = read_json(response)
    item = choice(result)
    message = item.get("message")
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str) or not message["content"].strip()
            or item.get("finish_reason") not in ("stop", "length")):
        raise ValueError("Invalid first completion")
    usage = result.get("usage")
    if isinstance(usage, dict) and "completion_tokens" in usage:
        count = usage["completion_tokens"]
        if type(count) is not int or not 0 <= count <= MAX_TOKENS:
            raise ValueError("First completion exceeded max_tokens")
    print("Assistant:", message["content"], file=output)
    if item["finish_reason"] == "length":
        print("First answer reached the token or context limit.", file=output)
    history.extend([dict(role="assistant", content=message["content"]),
                    dict(role="user", content="Now say goodbye in one short sentence.")])
    print("Assistant (stream): ", end="", flush=True, file=output)
    with request(opener, base, "/v1/chat/completions", completion(history, stream=True)) as response:
        _, finish = stream_answer(response, output)
    print(file=output)
    if finish == "length":
        print("Second answer reached the token or context limit.", file=output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args(argv)
    try:
        run(args.port)
    except HTTPError as exc:
        print(f"HTTP error {exc.code}: {exc.read(4096).decode('utf-8', errors='replace')}", file=sys.stderr)
        return 1
    except (OSError, URLError, ValueError, UnicodeError) as exc:
        print(f"Local chat failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
