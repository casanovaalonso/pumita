"""Start a private llama-server, request a greedy completion, then shut it down."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


def smoke(server, model, prompt, device):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [server, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-c", "256", "-b", "64", "-ub", "32", "-np", "1", "--no-warmup",
            "--fit", "off", "--device", device, "-ngl", "all" if device != "none" else "0"]
    with subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with {proc.returncode}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError("Server did not become ready")
            data = json.dumps(dict(prompt=prompt, n_predict=12, temperature=0, ignore_eos=True)).encode()
            request = urllib.request.Request(url + "/completion", data, {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            if result["tokens_predicted"] != 12:
                raise RuntimeError("Incomplete generation")
            print(json.dumps({"model": str(model), "tokens": result["tokens_predicted"],
                              "content": result["content"]}))
        finally:
            proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--server", default="build/amd-fork-serve/bin/llama-server.exe")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--device", default="Vulkan0")
    smoke(**vars(parser.parse_args()))
