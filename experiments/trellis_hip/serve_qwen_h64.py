"""Serve Qwen4 H64 with a local Caldera HIP 7.2 build (--local). Historical HIP 6.4 runs require --legacy-64."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from qwen_hip_sdk import check_sdk

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
ENGINE = BUILD / "h64-pinned/H.exe"
MODEL = BUILD / "qwen4-bf16-full/Qwen4-35B-A3B-Trellis-H64.basalt"
# Legacy replay inputs. Local builds use the caller-supplied SDK.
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


MODEL_SIZE = 25322475195


def command(control=False):
    return serve_command(ENGINE, MODEL, CONTROL if control else FREQUENCY, 0)


def serve_command(engine, model, profile, gpu):
    return [str(engine), "--serve", "--model", str(model), "--gpu", str(gpu),
            "--expert-profile", str(profile),
            "--max-context", "1024", "--prompt-cache", "0", "--spec", "0",
            "--ple-io", "direct", "--eos-ids", "248319"]


def verify_size(model):
    if model.stat().st_size != MODEL_SIZE:
        raise ValueError(f"Unexpected H64 pack size: {model}")


def verify_digest(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unverified H64 input: {path}")


def verify(control, verify_model):
    verify_size(MODEL)
    for path, expected in DIGESTS.items():
        if path == (FREQUENCY if control else CONTROL) or (path == MODEL and not verify_model):
            continue
        verify_digest(path, expected)


def local_launch(args):
    engine = args.engine.resolve(strict=True)
    model = args.model.resolve(strict=True)
    profile = args.profile.resolve(strict=True)
    hip = args.hip_bin.resolve(strict=True)
    cwd = args.cwd.resolve(strict=True) if args.cwd else engine.parent
    if not cwd.is_dir() or not hip.is_dir():
        raise ValueError("Expected directories for --cwd and --hip-bin")
    runtime = check_sdk(hip)
    blas = hip / "libhipblaslt.dll"
    if not blas.is_file() or not blas.stat().st_size:
        raise ValueError(f"Missing or empty HIP dependency: {blas}")
    for library in (runtime, blas):
        adjacent = engine.parent / library.name
        # Windows checks System32 before PATH. Bind HIP locally as in the pinned run.
        if library == runtime and not adjacent.is_file():
            raise ValueError(f"Place the SDK copy beside the executable: {adjacent}")
        if adjacent.is_file() and not adjacent.samefile(library):
            with library.open("rb") as stream:
                verify_digest(adjacent, hashlib.file_digest(stream, "sha256").hexdigest())
    devices = args.hip_visible_devices.split(",")
    if any(not item.isascii() or not item.isdecimal() for item in devices):
        raise ValueError("Expected comma-separated HIP device indices")
    if len(set(map(int, devices))) != len(devices) or not 0 <= args.gpu < len(devices):
        raise ValueError("Expected unique visible devices and a valid logical --gpu index")
    digest = args.engine_sha256.lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Expected a 64-digit hexadecimal --engine-sha256")
    verify_size(model)
    verify_digest(engine, digest)
    verify_digest(profile, DIGESTS[CONTROL if args.control else FREQUENCY])
    verify_digest(model, DIGESTS[MODEL])
    return serve_command(engine, model, profile, args.gpu), cwd, hip, args.hip_visible_devices


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--control", action="store_true", help="Use the shipped A profile for comparison")
    parser.add_argument("--verify-model", action="store_true", help="Also hash all 25 GB before launch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", type=Path, help="Record a 5-request regression in a new directory")
    mode.add_argument("--check-only", action="store_true", help="Verify inputs without starting Caldera")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--local", action="store_true", help="Use a HIP 7.2 Caldera build and hash the pack")
    target.add_argument("--legacy-64", action="store_true", help="Reproduce the original pinned HIP 6.4 setup")
    local = parser.add_argument_group("local build")
    local.add_argument("--engine", type=Path)
    local.add_argument("--engine-sha256")
    local.add_argument("--model", type=Path)
    local.add_argument("--profile", type=Path)
    local.add_argument("--hip-bin", type=Path, help="HIP 7.2 SDK bin directory")
    local.add_argument("--hip-visible-devices")
    local.add_argument("--gpu", type=int, help="Logical index into the visible devices")
    local.add_argument("--cwd", type=Path, help="Caldera working directory (default: engine directory)")
    args = parser.parse_args()
    required = (args.engine, args.engine_sha256, args.model, args.profile,
                args.hip_bin, args.hip_visible_devices, args.gpu)
    if args.local:
        if None in required:
            parser.error("--local requires all local build options except --cwd")
        argv, cwd, hip, visible = local_launch(args)
    else:
        if any(value is not None for value in (*required, args.cwd)):
            parser.error("Local build options require --local")
        verify(args.control, args.verify_model or args.check_only or args.smoke is not None)
        argv, cwd, hip, visible = command(args.control), BUILD / "h64-candidate-src", HIP, "1"

    if args.check_only:
        print("H64 inputs verified", file=sys.stderr)
        return 0
    env = dict(os.environ, HIP_VISIBLE_DEVICES=visible, PATH=str(hip) + os.pathsep + os.environ["PATH"])
    if args.local:
        env.update(HIP_PATH=str(hip.parent), ROCM_PATH=str(hip.parent))
    if args.smoke:
        from qwen_h64_smoke import smoke
        return smoke(argv, cwd, env, args.smoke, legacy=args.legacy_64)
    return subprocess.call(argv, cwd=cwd, env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
