"""Local release check for a trusted pair of clean Pumita and Caldera sources."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pumita.storage import read  # noqa: E402

CPU = (
    "expert_layout_test",
    "trellis_h64_cpu",
    "trellis_h64_mode",
    "qwen4exp_mapped_picks_test",
    "qwen4exp_pin_plan_test",
)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision(folder):
    def git(*args):
        return subprocess.check_output(["git", "-C", folder, *args], text=True).strip()

    return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caldera", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True, help="Output of build_pumita.ps1")
    parser.add_argument("--out", type=Path, required=True, help="Fresh evidence directory")
    parser.add_argument("--gpu", type=int, help="Physical HIP ordinal. Omit for CPU checks only.")
    args = parser.parse_args()
    caldera, build = args.caldera.resolve(), args.build.resolve()
    native = build / "caldera-build"
    table = ROOT / "formats/trellis-h64-v1/levels.f32le"
    cfg = read(native / "h64-config.json")
    report = dict(
        pumita=revision(ROOT),
        caldera=revision(caldera),
        gpu=args.gpu,
        passed=False,
        checks=[],
        engine_sha256=cfg["engine_sha256"],
    )
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PUMITA_TEST_CALDERA=str(caldera))
    for k in ("PUMITA_TEST_TABLE", "PUMITA_TEST_ENCODER_DIR"):
        env.pop(k, None)

    def invoke(name, command, timeout=180):
        stage = {"test": name, "passed": False}
        report["checks"].append(stage)
        start = time.monotonic()
        with (args.out / (name + ".log")).open("xb") as log:
            subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout
            )
        stage.update(passed=True, seconds=time.monotonic() - start)

    try:
        # Distinguish an empty selection or a non-HIP configure from a passing suite.
        cache = (native / "CMakeCache.txt").read_text().splitlines()
        for setting in (
            "BASALT_BACKEND:STRING=HIP",
            "BASALT_H64_DECODE:STRING=AUTO",
            "BASALT_HIP_ARCHES:STRING=gfx1201",
        ):
            if setting not in cache:
                raise ValueError(f"Missing native build setting {setting}")
        if (
            "BASALT_H64_DECODE=4" not in (native / "build.ninja").read_text()
            or checksum(caldera / "bin/basalt.exe") != cfg["engine_sha256"]
            or checksum(caldera / "CMakeLists.txt") != cfg["cmake_sha256"]
            or checksum(native / "CMakeCache.txt") != cfg["cache_sha256"]
            or checksum(ROOT / "native/hip/build_qwen_caldera.py") != cfg["recipe_sha256"]
        ):
            raise ValueError("Reconfigure and rebuild both projects for H64 mode 4")
        for path, digest in read(native / "h64-build.json").items():
            if checksum(Path(path)) != digest:
                raise ValueError(f"Changed native input {path}")
        encoders = build / "encoders"
        native_report = read(build / "pumita-native.json")
        if checksum(ROOT / "scripts/build_pumita.ps1") != native_report["recipe_sha256"]:
            raise ValueError("Changed native build recipe")
        for name, digest in native_report["files"].items():
            if checksum(encoders / name) != digest:
                raise ValueError(f"Changed encoder input {name}")
        if not (caldera / "tools/convert/pumita_moe.py").is_file():
            raise ValueError("Missing Pumita converter")
        if args.gpu is not None:
            if args.gpu < 0:
                raise ValueError("Expected physical HIP ordinal")
            env.update(
                HIP_VISIBLE_DEVICES=str(args.gpu),
                PUMITA_TEST_TABLE=str(table),
                PUMITA_TEST_ENCODER_DIR=str(encoders),
            )
        for test in CPU:
            invoke(
                test,
                ["ctest", "--test-dir", native, "-R", f"^{test}$", "--no-tests=error", "--output-on-failure"],
            )
        invoke(
            "library",
            [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                "test_pumita*.py",
                "-v",
            ],
        )
        log = (args.out / "library.log").read_text(errors="replace")
        for case in ["test_actual_subprocess_preserves_dense_and_writes_h64_v7"] + (
            ["test_swiglu_and_projections", "test_small_roundtrip_and_repeatability"]
            if args.gpu is not None
            else []
        ):
            if not any(case in line and line.rstrip().endswith("ok") for line in log.splitlines()):
                raise ValueError(f"Required test was not run: {case}")
        if args.gpu is not None:
            for name in ("gdn_hip_rounding", "trellis_h64_parity", "trellis_h64_grouped"):
                invoke(name, [native / (name + ".exe"), *([table] if name == "trellis_h64_parity" else [])])
        report["passed"] = True
    finally:
        (args.out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.out / "result.json")


if __name__ == "__main__":
    main()
