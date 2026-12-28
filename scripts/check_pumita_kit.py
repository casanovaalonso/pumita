"""Exercise two clean, offline Windows installs without model weights, with an optional CPU-only path."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_pumita  # noqa: E402
import pumita_docs  # noqa: E402


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mock_chat(work, env, invoke):
    """Use the packaged HTTP server with a scripted engine on a private loopback port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    python = str(work / ".venv/Scripts/python.exe")
    command = [python, "-I", "-B", "caldera/serve/server.py", "--mock-engine", "--alias", "qwen4",
               "--host", "127.0.0.1", "--port", port]
    client = build_opener(ProxyHandler({}))
    with (work.parent / "mock.log").open("xb") as log:
        proc = subprocess.Popen(command, env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT)
        try:
            end = time.monotonic() + 40
            while proc.poll() is None and time.monotonic() < end:
                try:
                    with client.open(f"http://127.0.0.1:{port}/", timeout=2) as page:
                        if page.status == 200 and b"<html" in page.read().lower():
                            break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Local mock server did not start. See {work.parent / 'mock.log'}")
            cli = str(work / ".venv/Scripts/pumita.exe")
            for action in ("chat", "serve"):
                label = f"occupied-{action}"
                invoke(label, [cli, action, "--port", port], expected=1, as_json=False)
                error = (work.parent / f"{label}.err").read_bytes()
                if f"127.0.0.1:{port}".encode() not in error or b"--port" not in error:
                    raise ValueError(f"{action} did not explain how to recover from an occupied port")
            # The original listener must still serve both turns after the failed launches.
            invoke("mock-chat", [python, "examples/chat.py", "--port", port], as_json=False)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


def check(base, kit, sdk, python, row):
    base.mkdir()
    with ZipFile(kit) as archive:
        if not any(n.startswith("Pumita/dependencies/") for n in archive.namelist()):
            raise ValueError("Build with --wheelhouse for offline testing")
        bundle_pumita.members(archive)
        row["local_links"] = pumita_docs.check_zip(archive)
        records = archive.read("Pumita/SHA256SUMS").decode().splitlines()
        expected = set(archive.namelist()) - {"Pumita/SHA256SUMS"}
        for record in records:
            checksum, path = record.split("  ", 1)
            name = "Pumita/" + path
            if name not in expected or hashlib.sha256(archive.read(name)).hexdigest() != checksum:
                raise ValueError(f"Bad checksum record for {path}")
            expected.remove(name)
        if expected:
            raise ValueError("Incomplete kit checksums")
        row["files_checked"] = len(records)
        archive.extractall(base)
    work = base / "Pumita"
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("PUMITA_", "PYTHON", "VIRTUAL_ENV", "ROCM_", "HIP_", "PIP_")
    )}
    env.update(PIP_NO_INDEX="1", PIP_CONFIG_FILE=os.devnull, HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="2")

    def invoke(label, command, *, expected=0, as_json=True):
        begin = time.monotonic()
        with (base / f"{label}.out").open("xb") as stdout, (base / f"{label}.err").open("xb") as stderr:
            proc = subprocess.run(command, env=env, cwd=work, stdout=stdout, stderr=stderr, timeout=300)
        row["commands"].append(dict(name=label, seconds=time.monotonic() - begin, exit=proc.returncode))
        if proc.returncode != expected:
            raise RuntimeError(f"{label} exited with {proc.returncode}, see {base}")
        if as_json:
            return json.loads((base / f"{label}.out").read_bytes())

    if sdk is None:
        env.update(PUMITA_HOME=str(work / ".pumita"), HIP_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
        invoke("venv", [python, "-I", "-m", "venv", ".venv"], as_json=False)
        pip = [str(work / ".venv/Scripts/python.exe"), "-I", "-m", "pip"]
        invoke("dependencies", [*pip, "install", "--no-index", "--find-links", "dependencies",
                                "--require-hashes", "-r", "pumita-chat-win.lock"], as_json=False)
        wheel, = work.glob("pumita-*.whl")
        invoke("wheel", [*pip, "install", "--no-index", "--no-deps", wheel], as_json=False)
        invoke("dependency-check", [*pip, "check"], as_json=False)
        cli = [str(work / ".venv/Scripts/pumita.exe")]
    else:
        setup = ["pwsh", "-NoProfile", "-File", "./setup.ps1", "-Sdk", str(sdk), "-Python", str(python)]
        cli = [str(work / "pumita.cmd")]
        invoke("setup", setup, as_json=False)
        doctor = invoke("doctor", [*cli, "doctor"])
        if not doctor["devices"] or doctor["active"] is not None or doctor["models"]:
            raise ValueError("Expected a supported device and an independent, empty model registry")
    models = invoke("models", [*cli, "models"])
    for key in ("2.25", "2.75"):
        if models[key]["name"] != "qwen4:" + key or models[key]["status"] != "unregistered":
            raise ValueError(f"Unexpected installed catalog entry {key}")
        label = "missing-" + key
        invoke(label, [*cli, "install", models[key]["name"], "--offline"], expected=1, as_json=False)
        if b"Offline:" not in (base / f"{label}.err").read_bytes():
            raise ValueError("Missing offline pack should produce an explicit diagnostic")
    for command in pumita_docs.planner((work / "START.md").read_text(encoding="utf-8")):
        data = invoke(command[0], [*cli, *command])
        if command[0] == "plan":
            pumita_docs.check_plan(data)
    if sdk is None:
        mock_chat(work, env, invoke)
        return
    encode = [*cli, "quantize", "demo", "--dataset", "captures", "--calibration", "stats.json",
              "--bpw", "2.75", "--encoder-dir", "encoders", "--output", "demo-out"]
    first = invoke("quantize", encode)
    manifest = work / "demo-out/manifest.json"
    before = digest(manifest)
    invoke("setup-again", setup, as_json=False)
    second = invoke("resume", encode)
    if first != second or before != digest(manifest):
        raise ValueError("Reinstall or resume changed the archive")
    result = invoke("verify", [*cli, "verify", "demo-out"])
    if not result["verified"] or result["experts"] != 8 or result["loaded"] or result["regression"]:
        raise ValueError("Unexpected intermediate archive verification")
    row.update(manifest_sha256=before, fingerprint=first["fingerprint"], experts=result["experts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path, help="Trusted, locally built kit")
    parser.add_argument("--sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sdk", type=Path, help="Run real setup and the HIP encoder checks")
    mode.add_argument("--cpu-only", action="store_true", help="Install wheels directly and run mock HTTP only")
    parser.add_argument("--out", required=True, type=Path, help="Fresh folder outside either checkout")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        parser.error("Use Windows CPython 3.12")
    if digest(args.kit) != args.sha256.lower():
        parser.error("Kit checksum mismatch")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(kit_sha256=args.sha256, passed=False, model_loaded=False, reboot=False, installs=[])
    report.update(cpu_only=args.cpu_only, mock_engine=args.cpu_only, setup_script=not args.cpu_only)
    sdk = None if args.cpu_only else args.sdk.resolve(strict=True)
    try:
        for name in ("install-A", "install B"):
            row = dict(name=name, commands=[])
            report["installs"].append(row)
            check(output / name, args.kit, sdk, sys._base_executable, row)
        a, b = report["installs"]
        if not args.cpu_only and a["manifest_sha256"] != b["manifest_sha256"]:
            raise ValueError("The two verified expert manifests differ")
        report["passed"] = True
    finally:
        (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output / "result.json")


if __name__ == "__main__":
    main()
