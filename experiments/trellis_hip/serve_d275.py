"""Start one local Pumita 2.75 server on a single RX 9070 XT with memory supervision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

from qwen_hip_sdk import check_sdk

MODEL = "824b1df765aba14693e58b6e9163131bf7d93abdc9f2751703ec167aa69b18db"
BANK = "e856dc9859e2451f9de97774ed0f602357e7feac27e2094c5094b992d2345e7e"
EXPERTS = "ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b"
# Windows commit headroom, available physical RAM, maximum initial VRAM use (MiB).
LIMITS = {"dflash2": (23552, 8192, 3500), "plain": (21760, 8192, 3500),
          "mtp": (23040, 8192, 3500), "64k": (21680, 8800, 2700)}


def verify(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected file size: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def verify_build(caldera, build, sdk):
    config = json.loads((build / "h64-config.json").read_bytes())
    files = json.loads((build / "h64-build.json").read_bytes())
    engine = caldera / "bin/basalt.exe"
    if config["d275_prefill"] is not True or config["cpu_avx2"] is not False:
        raise ValueError("Rebuild with --d275-prefill and the standard CPU path")
    if files[str(engine)] != config["engine_sha256"]:
        raise ValueError("Build records disagree on the engine hash")
    verify(engine, config["engine_sha256"])
    runtime = check_sdk(sdk / "bin")
    for dll in (runtime, runtime.with_name("libhipblaslt.dll"), runtime.with_name("amd_comgr0702.dll")):
        verify(dll, files[str(dll)])
    verify(engine.with_name(runtime.name), files[str(runtime)])
    return engine


def environment(a):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("BASALT_", "LAB_MTP_", "PYTHON"))
           and k not in {"ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"}}
    env.update(HIP_VISIBLE_DEVICES=str(a.gpu), HIP_PATH=str(a.sdk), ROCM_PATH=str(a.sdk),
               PATH=str(a.sdk / "bin") + os.pathsep + env["PATH"], PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1")
    return env


def require_strict_reader(engine, env):
    # Caldera handles --list-flags before touching the GPU. An older reader
    # must never be treated as a successful strict-mode preflight.
    result = subprocess.run([engine, "--list-flags"], env=env, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=30)
    if result.returncode or "--require-full-experts" not in result.stdout.split():
        raise ValueError("Rebuild Caldera with support for --require-full-experts")


def prepare(a, engine, env):
    profile = a.caldera / "data/profiles/qwen4exp-40x256.prof"
    verify(profile, EXPERTS)
    print(f"Checking {a.model.name}...", flush=True)
    verify(a.model, MODEL, 27337869990)
    env = env.copy()
    long_prompt = a.profile == "64k"
    flags = ["--engine-bin", str(engine), "--model", str(a.model), "--host", "127.0.0.1",
             "--port", str(a.port), "--alias", "qwen4", "--gpu", "0", "--expert-profile", str(profile),
             "--max-context", "70144" if long_prompt else "1024", "--prefill", "256",
             "--prompt-cache", "1" if long_prompt else "0", "--suffix-draft", "0",
             "--ple-io", "direct", "--mmap-experts", "--kv", "fp16",
             "--require-full-experts", "--expert-cache", "auto", "--adapt-swaps", "0",
             "--adapt-every", "0"]
    if a.profile == "mtp":
        bank = a.model.with_name("cal.bin")
        verify(bank, BANK, 226492416)
        env["BASALT_QWEN4_MTP_BANK"] = str(bank)
        flags += ["--spec", "4", "--drafter", "mtp", "--mtp-max-t", "4"]
    elif a.profile == "dflash2":
        flags += ["--spec", "8", "--drafter", "dflash2"]
    else:
        flags += ["--spec", "0"]
    if long_prompt:
        flags += ["--ple-row-cache", "131072", "--checkpoint-pool-mib", "200",
                  "--conversation-cache-mib", "0", "--conversation-cache-disk-mib", "0",
                  "--conversation-cache-min-tokens", "1048576", "--turn-token", "-1",
                  "--prompt-cache-root", "0"]
    return flags, env


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=LIMITS, default="dflash2")
    parser.add_argument("--gpu", type=int, required=True, help="Physical RX 9070 XT ordinal from hipInfo")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--caldera", type=Path, default=Path("../caldera"))
    parser.add_argument("--build", type=Path, default=Path("build/caldera-h64-hip721"))
    parser.add_argument("--model", type=Path, default=Path("weights/mtp/Pumita-2.75-official-MTP.basalt"))
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-only", action="store_true", help="Check files, telemetry and resources without serving")
    checks.add_argument("--check-files", action="store_true", help="Verify artifacts only, without probing GPU or memory")
    a = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize < 2**32 or sys.implementation.name != "cpython":
        parser.error("Use 64-bit CPython on Windows")
    if not os.environ.get("HIP_PATH") or a.gpu < 0 or not 1 <= a.port <= 65535:
        parser.error("Set HIP_PATH, select one GPU and use a port in 1..65535")
    import qwen_radeon_guard as guard

    a.caldera, a.build, a.model = (p.resolve(strict=True) for p in (a.caldera, a.build, a.model))
    a.sdk = Path(os.environ["HIP_PATH"]).resolve(strict=True)
    if not (a.caldera / "serve/server.py").is_file():
        parser.error("Expected Caldera's serve/server.py")
    volumes = {p.anchor for p in (a.caldera, a.model, guard.SYSTEM, Path(tempfile.gettempdir()))}
    with guard.exclusive_job() as job:
        engine = verify_build(a.caldera, a.build, a.sdk)
        env = environment(a)
        require_strict_reader(engine, env)
        if a.check_files:
            prepare(a, engine, env)
            print("Files and reader capability verified. GPU, memory and model loading were not checked.")
            return 0
        with guard.telemetry(volumes, a.gpu, env) as sample:
            guard.admit(sample, *LIMITS[a.profile])
            flags, env = prepare(a, engine, env)
            with socket.socket() as port:
                port.bind(("127.0.0.1", a.port))
            guard.admit(sample, *LIMITS[a.profile])
            if a.check_only:
                print("Files, GPU identity, counters, headroom and port checked. Server was not started.")
                return 0
            print(f"Starting {a.profile} at http://127.0.0.1:{a.port}/ (Ctrl+C to stop)", flush=True)
            return guard.supervise(job, sample, flags, a.caldera, env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, AttributeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Cannot run supervised Pumita: {exc}")
