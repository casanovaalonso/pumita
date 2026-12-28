"""Manage pinned official packs and explicitly trusted local Qwen4 packs."""

import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from urllib.request import Request, urlopen

from ..storage import atomic, canonical, digest, read
from . import serve_qwen_h64 as reader
from .qwen_h64_smoke import smoke
from .qwen_hip_sdk import check_sdk

PACKS = {
    "2.25": (
        "uniform",
        reader.MODEL_SIZE,
        reader.DIGESTS[reader.MODEL],
        "44417fb084ab5f0c48e40c7c23231a4e2ea079b8",
    ),
    "2.75": (
        "d275",
        reader.D275_SIZE,
        reader.DIGESTS[reader.D275],
        "9e708489955a6a05e8de3a15028e3c99ff9ecf8a",
    ),
}
PACK_CHOICES = (*PACKS, "local")


def local_record(value):
    """Local trust is explicit and never substitutes an official pack hash."""
    if (
        not isinstance(value, dict)
        or value.get("origin") != "local"
        or value.get("pack") != "d275"
        or not isinstance(value.get("file"), str)
        or not value["file"]
        or type(value.get("bytes")) is not int
        or value["bytes"] < 1
        or not isinstance(value.get("sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", value["sha256"])
    ):
        raise ValueError("Invalid local pack registration; use install local --file PATH --sha256 HEX")
    return value


def home():
    return Path(os.environ.get("PUMITA_HOME", Path.home() / ".pumita")).resolve()


def load_config(path):
    if not path.exists():
        return {"models": {}}
    try:
        config = read(path)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid configuration JSON at {path}: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("models", {}), dict):
        raise ValueError(f"Invalid configuration at {path}: expected an object with a models object")
    if config.get("sdk") is not None and not isinstance(config["sdk"], str):
        raise ValueError(f"Invalid configuration at {path}: sdk must be a path string")
    config.setdefault("models", {})
    for key in ("caldera", "engine_sha256"):
        if config.get(key) is not None and (not isinstance(config[key], str) or not config[key]):
            raise ValueError(f"Invalid configuration at {path}: {key} must be a nonempty string")
    if config.get("device") is not None and (type(config["device"]) is not int or config["device"] < 0):
        raise ValueError(f"Invalid configuration at {path}: device must be a nonnegative integer")
    if config.get("active") is not None and config["active"] not in PACK_CHOICES:
        raise ValueError(f"Invalid configuration at {path}: unknown active pack")
    for name, value in config["models"].items():
        if name == "local":
            local_record(value)
        elif name not in PACKS or not isinstance(value, str) or not value:
            raise ValueError(f"Invalid configuration at {path}: invalid model registration {name!r}")
    return config


def model_states(config):
    """Report file presence and size without claiming content verification."""
    result = {}
    for name, value in config["models"].items():
        record = local_record(value) if name == "local" else None
        file = record["file"] if record else value
        expected = record["bytes"] if record else PACKS[name][1]
        path = Path(file)
        if not path.exists():
            state = "missing"
        elif not path.is_file():
            state = "not_file"
        elif path.stat().st_size != expected:
            state = "wrong_size"
        else:
            state = "present_unverified"
        result[name] = dict(file=file, status=state, hash_verified=False)
    return result


def hip_root():
    path = home() / "config.json"
    previous = load_config(path).get("sdk")
    if previous or os.environ.get("HIP_PATH"):
        sdk = Path(previous or os.environ["HIP_PATH"]).resolve(strict=True)
    else:
        try:
            path = subprocess.check_output(
                [sys.executable, "-I", "-m", "rocm_sdk", "path", "--root"],
                text=True,
                timeout=90,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError("Set HIP_PATH to the ROCm 7.2.1 development SDK") from exc
        sdk = Path(path.strip()).resolve(strict=True)
    check_sdk(sdk / "bin")
    return sdk


def engine_env(sdk, device):
    env = reader.launch_environment(sdk / "bin", str(device))
    for k in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        env.pop(k, None)
    return env


def devices(sdk):
    env = engine_env(sdk, 0)
    for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        env.pop(k, None)
    output = subprocess.check_output([str(sdk / "bin/hipInfo.exe")], text=True, env=env, timeout=30)
    found = {}
    for part in re.split(r"(?m)^device#\s+", output)[1:]:
        ordinal = int(part.split()[0])
        fields = dict(re.findall(r"(?m)^(\w+):[ \t]+([^\r\n]+)", part))
        if fields.get("gcnArchName", "").startswith("gfx1201") and "9070 XT" in fields.get("Name", ""):
            found[ordinal] = {
                k: fields[k].strip() for k in ("Name", "pciBusID", "pciDomainID", "pciDeviceID")
            }
    return found


def select_device(sdk, requested):
    options = devices(sdk)
    if requested is None and len(options) == 1:
        return next(iter(options))
    if requested not in options:
        raise ValueError(f"Select a supported physical ordinal with --device. RX 9070 XT devices: {options}")
    return requested


def download(name, dest):
    """Resume only a matching range. Never overwrite an existing pack."""
    _, size, sha, commit = PACKS[name]
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".partial")
    offset = part.stat().st_size if part.exists() else 0
    if not 0 <= offset <= size:
        raise ValueError(f"Unexpected partial download length at {part}")
    if offset < size:
        if shutil.disk_usage(dest.parent).free < size - offset:
            raise ValueError(f"Not enough space to download {size - offset} bytes")
        url = f"https://huggingface.co/casanovalonso/{dest.stem}/resolve/{commit}/{dest.name}"
        req = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urlopen(req, timeout=90) as response:
            if offset and (
                response.status != 206
                or response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}"
            ):
                raise ValueError(f"Server did not resume at byte {offset}. Preserved {part}")
            with part.open("ab") as stream:
                while data := response.read(4 << 20):
                    if stream.tell() + len(data) > size:
                        raise ValueError("Model exceeds published size")
                    stream.write(data)
    if part.stat().st_size != size or digest(part) != sha:
        raise ValueError(f"Download failed size or hash verification. Inspect {part}")
    part.rename(dest)
    return dest


def install(args, config):
    supplied_sha = getattr(args, "sha256", None)
    if args.pack == "local":
        if (
            not args.file
            or not isinstance(supplied_sha, str)
            or not re.fullmatch("[0-9a-fA-F]{64}", supplied_sha)
        ):
            raise ValueError("install local requires --file PATH and --sha256 with 64 hexadecimal digits")
        model = args.file.resolve(strict=True)
        if not model.is_file() or model.stat().st_size < 1:
            raise ValueError("Expected a nonempty local Qwen4 2.75 pack file")
        pack, size, sha = "local Qwen4 2.75", model.stat().st_size, supplied_sha.lower()
    else:
        if supplied_sha is not None:
            raise ValueError("--sha256 is only valid for install local; official pack hashes are pinned")
        pack, size, sha, _ = PACKS[args.pack]
        target = home() / "weights" / f"Qwen4-35B-A3B-Pumita-{args.pack}bpw.basalt"
        previous = config["models"].get(args.pack)
        if args.file:
            model = args.file
        elif previous and Path(previous).exists():
            model = Path(previous)
        elif target.exists():
            model = target
        elif previous:
            raise FileNotFoundError(f"Registered pack is missing: {previous}; managed copy is also missing: {target}")
        else:
            model = download(args.pack, target)
        model = model.resolve(strict=True)
    if model.stat().st_size != size or digest(model) != sha:
        raise ValueError(f"Wrong size or SHA-256 for {pack}: {model}")
    if getattr(args, "sdk", None):
        sdk = args.sdk.resolve(strict=True)
        check_sdk(sdk / "bin")
        config["sdk"] = str(sdk)
    if args.caldera:
        root = args.caldera.resolve(strict=True)
        engine = root / "bin/basalt.exe"
        if not (root / "serve/server.py").is_file():
            raise ValueError("Expected the Caldera directory including serve/server.py")
        reader.verify_digest(root / "data/profiles/qwen4exp-40x256.prof", reader.DIGESTS[reader.CONTROL])
        engine_hash = digest(engine)
        if not (engine.parent / "amdhip64_7.dll").exists():
            sdk = Path(config["sdk"]) if config.get("sdk") else hip_root()
            lib = sdk / "bin/amdhip64_7.dll"
            reader.verify_digest(lib, reader.SDK_DLLS[lib.name])
            with lib.open("rb") as src, (engine.parent / lib.name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
        reader.verify_libraries(engine, (Path(config["sdk"]) if config.get("sdk") else hip_root()) / "bin")
        config.update(caldera=str(root), engine_sha256=engine_hash)
    config["models"][args.pack] = (
        dict(file=str(model), bytes=size, sha256=sha, origin="local", pack="d275")
        if args.pack == "local"
        else str(model)
    )
    config["active"] = args.pack
    if args.device is not None:
        config["device"] = args.device
    atomic(home() / "config.json", canonical(config))
    result = dict(installed=str(model), sha256=sha, caldera=config.get("caldera"))
    if args.pack == "local":
        result.update(origin="local", official=False, regression="No pinned oracle for this local pack")
    return result


def add_commands(command):
    command("doctor", "Check HIP 7.2.1, supported devices and free storage")
    command("models", "List official packs and explicitly registered local packs")
    p = command("install", "Download or register a verified Qwen4 pack and select it")
    p.add_argument("pack", choices=PACK_CHOICES)
    p.add_argument("--sdk", type=Path, help="Remember the verified ROCm 7.2.1 development root")
    p.add_argument("--file", type=Path, help="Reuse an existing pack, including legacy names")
    p.add_argument("--sha256", help="Required expected digest for install local; official hashes stay pinned")
    p.add_argument("--caldera", type=Path, help="Trusted built Caldera root with bin/ and serve/")
    p.add_argument("--device", type=int)
    for name in ("chat", "serve", "verify", "benchmark"):
        p = command(
            name,
            {
                "chat": "Start the local browser chat",
                "serve": "Start the local HTTP API",
                "verify": "Verify a raw MoE directory or run a five-request pack regression",
                "benchmark": "Time the pinned regression, including parity checks",
            }[name],
        )
        p.add_argument("--pack", choices=PACK_CHOICES)
        p.add_argument("--device", type=int)
        if name == "verify":
            p.add_argument("source", nargs="?", type=Path, help="Intermediate MoE folder (CPU only)")
        if name in ("chat", "serve"):
            p.add_argument("--port", type=int, default=8080)


def run(args):
    conf = home() / "config.json"
    cfg = load_config(conf)
    if args.action == "models":
        states = model_states(cfg)
        result = {
            name: dict(
                bytes=values[1],
                file=cfg["models"].get(name),
                active=cfg.get("active") == name,
                origin="official",
                official=True,
                status=states[name]["status"] if name in states else "unregistered",
                hash_verified=False,
            )
            for name, values in PACKS.items()
        }
        if "local" in cfg["models"]:
            record = local_record(cfg["models"]["local"])
            result["local"] = dict(
                bytes=record["bytes"],
                file=record["file"],
                sha256=record["sha256"],
                active=cfg.get("active") == "local",
                origin="local",
                official=False,
                label="Custom local Qwen4 2.75",
                regression="No pinned oracle",
                status=states["local"]["status"],
                hash_verified=False,
            )
        return result
    if args.action == "install":
        return install(args, cfg)
    name = getattr(args, "pack", None) or cfg.get("active")
    if name == "local" and args.action in ("verify", "benchmark"):
        raise ValueError(
            "Local packs have no pinned regression oracle; verify/benchmark requires an official pack. "
            "Select --pack 2.25 or --pack 2.75 explicitly."
        )
    sdk = hip_root()
    if args.action == "doctor":
        cards = devices(sdk)
        if not cards:
            raise ValueError("No supported RX 9070 XT detected")
        info = dict(
            sdk=str(sdk),
            devices=cards,
            free_bytes=shutil.disk_usage(home().anchor).free,
            caldera=cfg.get("caldera"),
            active=cfg.get("active"),
            models=model_states(cfg),
        )
        if cfg.get("caldera"):
            root = Path(cfg["caldera"])
            engine = root / "bin/basalt.exe"
            reader.verify_libraries(engine, sdk / "bin")
            reader.verify_digest(engine, cfg["engine_sha256"])
            reader.verify_digest(root / "data/profiles/qwen4exp-40x256.prof", reader.DIGESTS[reader.CONTROL])
            info["engine_verified"] = True
        return info
    if name not in cfg["models"] or not cfg.get("caldera"):
        if name == "local":
            raise ValueError("Use pumita install local --file PATH --sha256 HEX --caldera PATH first")
        raise ValueError("Use pumita install 2.75 --caldera PATH first")
    root = Path(cfg["caldera"])
    if name == "local":
        record = local_record(cfg["models"][name])
        model = Path(record["file"])
        pack, size, sha = record["pack"], record["bytes"], record["sha256"]
    else:
        model = Path(cfg["models"][name])
        pack, size, sha, _ = PACKS[name]
    engine, profile = root / "bin/basalt.exe", root / "data/profiles/qwen4exp-40x256.prof"
    if model.stat().st_size != size:
        raise ValueError(f"Invalid pack length: {model}")
    reader.verify_digest(model, sha)
    device = select_device(sdk, args.device if args.device is not None else cfg.get("device"))
    env = engine_env(sdk, device)
    reader.verify_libraries(engine, sdk / "bin")
    reader.verify_digest(engine, cfg["engine_sha256"])
    reader.verify_digest(profile, reader.DIGESTS[reader.CONTROL])
    if args.action in ("chat", "serve"):
        if not 1 <= args.port <= 65535:
            raise ValueError("Expected a TCP port in 1..65535")
        command = [
            str(engine),
            "serve",
            str(model),
            "--python",
            sys.executable,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--gpu",
            "0",
            "--expert-profile",
            str(profile),
            "--max-context",
            "1024",
            "--prefill",
            "256",
            "--prompt-cache",
            "0",
            "--spec",
            "0",
            "--ple-io",
            "direct",
            "--alias",
            "qwen4",
        ]
        if args.action == "chat":
            command.append("--open")
        subprocess.run(command, env=env, cwd=root, check=True)
        return
    command = reader.serve_command(engine, model, profile, 0, pack=pack)
    command[command.index("--eos-ids") + 1] = "248319"  # Fixed panel, including D275.
    out = home() / "checks" / f"{name}-{time.time_ns()}"
    print(f"Evidence: {out}", file=sys.stderr)
    with redirect_stdout(sys.stderr):
        smoke(command, engine.parent, env, out, pack=pack)
    if args.action == "benchmark":
        lines = (out / "server.out").read_text().splitlines()
        done = [line.split() for line in lines if line.startswith("DONE ")][1:]
        seconds = sum(float(row[4]) for row in done) / 1000
        result = dict(
            panel="four requests after warm-up",
            pack=name,
            decode_seconds=seconds,
            tokens_per_second=sum(int(row[1]) for row in done) / seconds,
        )
        atomic(out / "timing.json", canonical(result))
        return result
    return dict(verified=True, evidence=str(out))
