"""Serve a pinned Qwen4 H64 pack with a local Caldera HIP 7.2.1 build."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from .qwen_hip_sdk import check_sdk

MODEL, CONTROL, FREQUENCY = "model", "control", "frequency"
SDK_DLLS = {
    "amdhip64_7.dll": "ae72615dfaa133f71210e3c46eb6414818413445cb91a58c17f9d125059adb40",
    "libhipblaslt.dll": "5230784003cb8083dc786c74a31e02ba8c9ec4204c31b8c62a44cd5f800ceeca",
    "amd_comgr0702.dll": "2ff49a5f98fd994038df49ca8887167d3fb7297e0d44b07db845f527588fe3e1",
}
D275 = "d275"
DIGESTS = {
    D275: "e1eed0da8419714b5cfad3271d80eaf62e1b830138e1f6350db9f32d417bce23",
    CONTROL: "ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b",
    FREQUENCY: "cf3d8f1ef47fa05a28e37450821ef5f10a17850f20a7f3472c9611fdd16aba9a",
    MODEL: "26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3",
}


MODEL_SIZE = 25322475195
D275_SIZE = 27337869216


def serve_command(engine, model, profile, gpu, *, pack=MODEL):
    argv = [
        str(engine),
        "--serve",
        "--model",
        str(model),
        "--gpu",
        str(gpu),
        "--expert-profile",
        str(profile),
        "--max-context",
        "1024",
        "--prompt-cache",
        "0",
        "--spec",
        "0",
        "--ple-io",
        "direct",
    ]
    if pack == D275:
        return argv + ["--prefill", "256", "--eos-ids", "248046"]  # Qwen4 <|im_end|>
    return argv + ["--eos-ids", "248319"]


def verify_size(model, pack=MODEL):
    if model.stat().st_size != (D275_SIZE if pack == D275 else MODEL_SIZE):
        raise ValueError(f"Unexpected H64 pack size: {model}")


def verify_digest(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unverified H64 input: {path}")


def verify_libraries(engine, hip):
    runtime = check_sdk(hip)
    blas = hip / "libhipblaslt.dll"
    if not blas.is_file() or not blas.stat().st_size:
        raise ValueError(f"Missing or empty HIP dependency: {blas}")
    for name, expected in SDK_DLLS.items():
        library = hip / name
        verify_digest(library, expected)
        adjacent = engine.parent / library.name
        # Windows checks System32 before PATH. Bind HIP locally as in the pinned run.
        if library == runtime and not adjacent.is_file():
            raise ValueError(f"Place the SDK copy beside the executable: {adjacent}")
        if adjacent.is_file() and not adjacent.samefile(library):
            verify_digest(adjacent, expected)


def launch_environment(hip, visible):
    return dict(
        os.environ,
        HIP_VISIBLE_DEVICES=visible,
        HIP_PATH=str(hip.parent),
        ROCM_PATH=str(hip.parent),
        PATH=str(hip) + os.pathsep + os.environ["PATH"],
    )


def evaluation_device():
    device = os.environ.get("HIP_VISIBLE_DEVICES", "")
    if not device.isascii() or not device.isdecimal():
        raise ValueError("Select exactly one physical HIP device by ordinal")
    return device


def evaluation_environment(engine):
    device = evaluation_device()
    if not os.environ.get("HIP_PATH"):
        raise ValueError("Set HIP_PATH to the ROCm 7.2.1 SDK")
    hip = Path(os.environ["HIP_PATH"]).resolve() / "bin"
    verify_libraries(engine, hip)
    return launch_environment(hip, device)


def local_launch(args):
    engine = args.engine.resolve(strict=True)
    model = args.model.resolve(strict=True)
    profile = args.profile.resolve(strict=True)
    hip = args.hip_bin.resolve(strict=True)
    cwd = args.cwd.resolve(strict=True) if args.cwd else engine.parent
    if not cwd.is_dir() or not hip.is_dir():
        raise ValueError("Expected directories for --cwd and --hip-bin")
    verify_libraries(engine, hip)
    devices = args.hip_visible_devices.split(",")
    if any(not item.isascii() or not item.isdecimal() for item in devices):
        raise ValueError("Expected comma-separated HIP device indices")
    if len(set(map(int, devices))) != len(devices) or not 0 <= args.gpu < len(devices):
        raise ValueError("Expected unique visible devices and a valid logical --gpu index")
    digest = args.engine_sha256.lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Expected a 64-digit hexadecimal --engine-sha256")
    pack = D275 if args.pack == D275 else MODEL
    verify_size(model, pack)
    verify_digest(engine, digest)
    verify_digest(profile, DIGESTS[CONTROL if args.control else FREQUENCY])
    verify_digest(model, DIGESTS[pack])
    return serve_command(engine, model, profile, args.gpu, pack=pack), cwd, hip, args.hip_visible_devices


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--control", action="store_true", help="Use the shipped A profile for comparison")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", type=Path, help="Record a 5-request regression in a new directory")
    mode.add_argument("--check-only", action="store_true", help="Verify inputs without starting Caldera")
    parser.add_argument("--local", action="store_true", required=True, help="Local HIP 7.2.1 build")
    parser.add_argument(
        "--historical-stdout",
        type=Path,
        help="Optional archived server.out for first differing IDs during --smoke",
    )
    local = parser.add_argument_group("local build")
    local.add_argument("--engine", type=Path)
    local.add_argument("--engine-sha256")
    local.add_argument("--model", type=Path)
    local.add_argument(
        "--pack",
        choices=("uniform", D275),
        default="uniform",
        help="Expected official pack (default: uniform H64)",
    )
    local.add_argument("--profile", type=Path)
    local.add_argument("--hip-bin", type=Path, help="HIP 7.2.1 SDK bin directory")
    local.add_argument("--hip-visible-devices")
    local.add_argument("--gpu", type=int, help="Logical index into the visible devices")
    local.add_argument("--cwd", type=Path, help="Caldera working directory (default: engine directory)")
    args = parser.parse_args()
    required = (
        args.engine,
        args.engine_sha256,
        args.model,
        args.profile,
        args.hip_bin,
        args.hip_visible_devices,
        args.gpu,
    )
    if args.pack == D275 and args.smoke and not args.control:
        parser.error("D275 --smoke requires the pinned --control profile")
    if args.historical_stdout is not None and not args.smoke:
        parser.error("--historical-stdout requires --smoke")
    if None in required:
        parser.error("--local requires all local build options except --cwd")
    argv, cwd, hip, visible = local_launch(args)

    if args.check_only:
        print("H64 inputs verified", file=sys.stderr)
        return 0
    env = launch_environment(hip, visible)
    if args.smoke:
        from .qwen_h64_smoke import smoke

        if args.pack == D275:
            # The independent fixed-panel fixture used this stop ID. Normal D275
            # serving keeps Qwen4's 248046 end-of-message ID.
            argv[argv.index("--eos-ids") + 1] = "248319"
        return smoke(argv, cwd, env, args.smoke, historical_stdout=args.historical_stdout, pack=args.pack)
    return subprocess.call(argv, cwd=cwd, env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
