"""Check one registered official pack from an installed CLI on a loopback port."""

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", required=True, choices=["2.25", "2.75"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (args.out / "server.log").open("xb") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "pumita.cli",
                "serve",
                "--pack",
                args.pack,
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=args.out,
        )
        try:
            end = time.monotonic() + 240
            while proc.poll() is None and time.monotonic() < end:
                try:
                    with urlopen(url + "/", timeout=3) as page:
                        if page.status == 200 and page.read():
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"Local server did not start, see {args.out}")
            body = dict(
                model="qwen4",
                messages=[dict(role="user", content="Say hello in one short sentence.")],
                max_tokens=64,
                temperature=0,
            )
            req = Request(
                url + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=180) as reply:
                data = json.load(reply)
            (args.out / "reply.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip() or not content.strip("! \r\n"):
                raise ValueError(f"Unexpected answer, see {args.out}")
            print(args.pack, content)
            example = Path(__file__).resolve().parents[1] / "examples/chat.py"
            with (args.out / "chat-example.log").open("xb") as example_log:
                subprocess.run(
                    [sys.executable, "-I", "-B", str(example), "--port", str(port)],
                    stdout=example_log, stderr=subprocess.STDOUT, timeout=420, check=True,
                )
        finally:
            # Only the test's own process tree, even if the request times out.
            if proc.poll() is None:
                root = psutil.Process(proc.pid)
                children = root.children(recursive=True)
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                proc.terminate()
                _, alive = psutil.wait_procs(children, timeout=10)
                for child in alive:
                    child.kill()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
