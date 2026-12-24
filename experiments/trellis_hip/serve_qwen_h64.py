"""Start the tested local Qwen4 H64 Basalt stdio server on this Windows RX 9070 XT."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
ENGINE = BUILD / "h64-pinned/H.exe"
MODEL = BUILD / "qwen4-bf16-full/Qwen4-35B-A3B-Trellis-H64.basalt"
HIP = Path("C:/Program Files/AMD/ROCm/6.4/bin")
CONTROL = BUILD / "h64-candidate-src/data/profiles/qwen4exp-40x256.prof"
FREQUENCY = ROOT / "results/qwen4-caldera/h64-frequency.prof"
DIGESTS = {
    ENGINE: "93a6f6a69b801d3f65433e59bce4f1adb710ca85c3f88fa0b9c24442b7025dc4",
    ENGINE.with_name("amdhip64_6.dll"): "5b22a1bb9d9aa5d4f69b524641a5115edb982c2b605f12195364e977b9927f26",
    HIP / "hipblaslt.dll": "6ee8b606dd230c6fd7158236ad2d1931e9f386ca7190b389ce57662911b3074d",
    Path("C:/Windows/System32/amd_comgr_2.dll"): "d87712e17d919fdca84ae005e319d119ed45ca62e03cd0641b255f47584e1e20",
    CONTROL: "ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b",
    FREQUENCY: "cf3d8f1ef47fa05a28e37450821ef5f10a17850f20a7f3472c9611fdd16aba9a",
    MODEL: "26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3",
}


def command(control=False):
    return [str(ENGINE), "--serve", "--model", str(MODEL), "--gpu", "0",
            "--expert-profile", str(CONTROL if control else FREQUENCY),
            "--max-context", "1024", "--prompt-cache", "0", "--spec", "0",
            "--ple-io", "direct", "--eos-ids", "248319"]


def verify(control, verify_model):
    if MODEL.stat().st_size != 25322475195:
        raise ValueError(f"Unexpected H64 pack size: {MODEL}")
    for path, expected in DIGESTS.items():
        if path == (FREQUENCY if control else CONTROL) or (path == MODEL and not verify_model):
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unverified H64 input: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="Use the shipped A profile for comparison")
    parser.add_argument("--verify-model", action="store_true", help="Also hash all 25 GB before launch")
    args = parser.parse_args()
    verify(args.control, args.verify_model)
    env = dict(os.environ, HIP_VISIBLE_DEVICES="1", PATH=str(HIP) + os.pathsep + os.environ["PATH"])
    return subprocess.call(command(args.control), cwd=BUILD / "h64-candidate-src", env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
