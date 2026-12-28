"""Exercise two clean, offline Windows installs and HIP quantization without model weights."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(base, kit, sdk, python, row):
    base.mkdir()
    with ZipFile(kit) as archive:
        if not any(n.startswith("Pumita/dependencies/") for n in archive.namelist()):
            raise ValueError("Build with --wheelhouse for offline testing")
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
    invoke("example", [*cli, "example", "demo", "--dataset", "captures"])
    invoke("inspect", [*cli, "inspect", "demo"])
    invoke("calibrate", [*cli, "calibrate", "demo", "--dataset", "captures", "--output", "stats.json"])
    invoke("plan", [*cli, "plan", "stats.json", "--bpw", "2.75"])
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
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Fresh folder outside either checkout")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        parser.error("Use Windows CPython 3.12")
    if digest(args.kit) != args.sha256.lower():
        parser.error("Kit checksum mismatch")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(kit_sha256=args.sha256, passed=False, model_loaded=False, reboot=False, installs=[])
    try:
        for name in ("install-A", "install B"):
            row = dict(name=name, commands=[])
            report["installs"].append(row)
            check(output / name, args.kit, args.sdk.resolve(strict=True), sys._base_executable, row)
        a, b = report["installs"]
        if a["manifest_sha256"] != b["manifest_sha256"]:
            raise ValueError("The two verified expert manifests differ")
        report["passed"] = True
    finally:
        (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output / "result.json")


if __name__ == "__main__":
    main()
