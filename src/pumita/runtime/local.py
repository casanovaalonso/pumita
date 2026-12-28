"""Manage pinned official packs and explicitly trusted local Qwen4 packs."""

import errno
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from contextlib import redirect_stdout
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from ..storage import atomic, canonical, digest, read
from . import catalog
from . import serve_qwen_h64 as reader
from ._download_progress import DownloadProgress
from .qwen_h64_smoke import smoke
from .qwen_hip_sdk import check_sdk

PACKS = catalog.PACKS
PACK_CHOICES = catalog.CHOICES
LOOPBACK = "127.0.0.1"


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
    normalized = {}
    for key, value in config["models"].items():
        name = catalog.normalize(key)
        if name in normalized and normalized[name] != value:
            raise ValueError("Conflicting registrations for a model alias")
        normalized[name] = value
    config["models"] = normalized
    if config.get("active") is not None:
        config["active"] = catalog.normalize(config["active"])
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


def download(name, dest, *, offline=False):
    """Resume a pinned artifact; failed hashes are preserved and never redownloaded."""
    identity = catalog.download_identity(name)
    size, sha = identity["bytes"], identity["sha256"]
    if dest.exists():
        if not dest.is_file() or dest.stat().st_size != size or digest(dest) != sha:
            raise ValueError(f"Existing pack failed size or SHA-256 verification: {dest}")
        return dest
    part = dest.with_suffix(".partial")
    journal = dest.with_name(dest.name + ".download.json")
    if journal.exists():
        previous = read(journal)
        if (not isinstance(previous, dict) or previous.get("schema") != "pumita-download-v1"
                or previous.get("identity") != identity
                or previous.get("status") not in ("downloading", "interrupted", "verified", "failed_hash")
                or type(previous.get("received")) is not int or previous["received"] < 0):
            raise ValueError(f"Download identity changed; preserved {part} and {journal}")
        if previous.get("status") == "failed_hash":
            raise ValueError(f"Previous download failed hash verification; inspect {part} and {journal}")
    offset = part.stat().st_size if part.exists() else 0
    if not 0 <= offset <= size:
        raise ValueError(f"Unexpected partial download length at {part}")
    if offline and offset < size:
        raise FileNotFoundError(f"Offline: verified pack unavailable; preserved partial download at {part}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    def record(status):
        atomic(journal, canonical(dict(schema="pumita-download-v1", identity=identity, status=status,
                                       received=part.stat().st_size if part.exists() else 0)))

    if offset < size and shutil.disk_usage(dest.parent).free < size - offset:
        raise ValueError(f"Not enough space to download {size - offset} bytes")
    progress = DownloadProgress(identity["model"], size, offset)
    if offset < size:
        record("downloading")
        req = Request(identity["url"], headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with urlopen(req, timeout=90) as response:
                expected_range = f"bytes {offset}-{size - 1}/{size}"
                if (offset and (response.status != 206 or response.headers.get("Content-Range") != expected_range)
                        or not offset and response.status != 200):
                    raise ValueError(f"Server did not resume at byte {offset}. Preserved {part}")
                length = response.headers.get("Content-Length")
                if length is not None and (not length.isdecimal() or int(length) != size - offset):
                    raise ValueError("Download response length does not match the pinned artifact")
                with part.open("ab") as stream:
                    while data := response.read(4 << 20):
                        if stream.tell() + len(data) > size:
                            raise ValueError("Model exceeds published size")
                        stream.write(data)
                        progress.update(stream.tell())
        except (HTTPException, OSError, KeyboardInterrupt) as exc:
            record("interrupted")
            progress.interrupted()
            cause = "Ctrl+C" if isinstance(exc, KeyboardInterrupt) else str(exc)
            saved = f" Partial file: {part}." if part.exists() else ""
            raise ValueError(
                f"Transfer interrupted ({cause}).{saved} Retry install {identity['model']} to resume."
            ) from exc
        except ValueError:
            record("interrupted")
            progress.interrupted()
            raise
    if part.stat().st_size != size:
        record("interrupted")
        progress.interrupted()
        raise ValueError(f"Download incomplete. Preserved {part}. Retry install {identity['model']} to resume.")
    progress.verifying()
    if digest(part) != sha:
        record("failed_hash")
        progress.invalid()
        raise ValueError(f"Download failed size or hash verification. Inspect {part}")
    record("verified")
    part.rename(dest)
    progress.finish()
    return dest


def preflight(config, caldera=None, sdk=None, *, for_download=False, device=None, probe=False):
    """Check local prerequisites before transferring weights; no engine compatibility is inferred."""
    root_value = caldera or os.environ.get("PUMITA_CALDERA") or config.get("caldera")
    if not root_value:
        raise ValueError("Pass --caldera or set PUMITA_CALDERA before downloading a model")
    root = Path(root_value).resolve(strict=True)
    engine = root / "bin/basalt.exe"
    if not engine.is_file() or not engine.stat().st_size or not (root / "serve/server.py").is_file():
        raise ValueError("Expected the Caldera directory including bin/basalt.exe and serve/server.py")
    sdk_value = sdk or config.get("sdk") or os.environ.get("HIP_PATH")
    sdk_root = Path(sdk_value).resolve(strict=True) if sdk_value else hip_root()
    runtime = check_sdk(sdk_root / "bin")
    reader.verify_digest(root / "data/profiles/qwen4exp-40x256.prof", reader.DIGESTS[reader.CONTROL])
    engine_hash = digest(engine)
    if config.get("caldera") == str(root) and config.get("engine_sha256"):
        reader.verify_digest(engine, config["engine_sha256"])
    adjacent = engine.parent / runtime.name
    if not probe and not adjacent.exists():
        reader.verify_digest(runtime, reader.SDK_DLLS[runtime.name])
        temp = NamedTemporaryFile(dir=engine.parent, delete=False)
        candidate = Path(temp.name)
        try:
            with temp, runtime.open("rb") as src:
                shutil.copyfileobj(src, temp)
            reader.verify_digest(candidate, reader.SDK_DLLS[runtime.name])
            candidate.rename(adjacent)
        finally:
            candidate.unlink(missing_ok=True)
    reader.verify_libraries(engine, sdk_root / "bin", require_adjacent=not probe)
    if for_download:
        config["device"] = select_device(sdk_root, device if device is not None else config.get("device"))
    config.update(caldera=str(root), engine_sha256=engine_hash, sdk=str(sdk_root), catalog_version=catalog.VERSION)
    return config


def install(args, config):
    name = catalog.normalize(args.pack)
    checked = False
    supplied_sha = getattr(args, "sha256", None)
    if name == "local":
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
        pack, size, sha, _ = PACKS[name]
        target = home() / "weights" / catalog.filename(name)
        previous = config["models"].get(name)
        if args.file:
            model = args.file
        elif previous and Path(previous).exists():
            model = Path(previous)
        elif target.exists():
            model = target
        elif previous:
            raise FileNotFoundError(f"Registered pack is missing: {previous}; managed copy is also missing: {target}")
        else:
            offline = getattr(args, "offline", False)
            if offline and (not target.with_suffix(".partial").exists()
                            or target.with_suffix(".partial").stat().st_size != size):
                raise FileNotFoundError(f"Offline: pack is not installed: {target}")
            preflight(config, getattr(args, "caldera", None), getattr(args, "sdk", None),
                      for_download=not offline, device=args.device)
            checked = True
            atomic(home() / "config.json", canonical(config))
            model = download(name, target, offline=offline)
        model = model.resolve(strict=True)
    if model.stat().st_size != size or digest(model) != sha:
        raise ValueError(f"Wrong size or SHA-256 for {pack}: {model}")
    if getattr(args, "sdk", None):
        sdk = args.sdk.resolve(strict=True)
        check_sdk(sdk / "bin")
        config["sdk"] = str(sdk)
    if not checked and (getattr(args, "caldera", None) or os.environ.get("PUMITA_CALDERA")):
        preflight(config, getattr(args, "caldera", None), getattr(args, "sdk", None))
    config["models"][name] = (
        dict(file=str(model), bytes=size, sha256=sha, origin="local", pack="d275")
        if name == "local"
        else str(model)
    )
    config["active"] = name
    config["catalog_version"] = catalog.VERSION
    if args.device is not None:
        config["device"] = args.device
    atomic(home() / "config.json", canonical(config))
    result = dict(installed=str(model), sha256=sha, caldera=config.get("caldera"))
    if name == "local":
        result.update(origin="local", official=False, regression="No pinned oracle for this local pack")
    return result


def add_commands(command):
    command("doctor", "Check HIP 7.2.1, supported devices and free storage")
    command("models", "List official packs and explicitly registered local packs")
    p = command("install", "Download or register a verified Qwen4 pack and select it")
    p.add_argument("pack", choices=PACK_CHOICES)
    p.add_argument("--offline", action="store_true", help="Use local files only; never download weights")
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
            p.add_argument("--mode", choices=("integrity", "load", "regression"),
                           help="Check bytes, start the engine, or compare pinned IDs (default for packs)")
        if name in ("chat", "serve"):
            p.add_argument("--port", type=int, default=8080, help="Local TCP port (default: 8080)")


def _check_port(port):
    """Mirror Caldera's bind policy before hashing weights. The server still owns the final bind."""
    if not 1 <= port <= 65535:
        raise ValueError("Expected a TCP port in 1..65535")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if os.name == "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((LOOPBACK, port))
    except OSError as exc:
        reason = "already in use" if exc.errno == errno.EADDRINUSE else str(exc)
        example = 8082 if port != 8082 else 8083
        raise ValueError(
            f"Cannot bind {LOOPBACK}:{port} ({reason}). Choose a free port, e.g. --port {example}."
        ) from exc


def _verified_model(cfg, name):
    if name not in cfg["models"]:
        if name == "local":
            raise ValueError("Use pumita install local --file PATH --sha256 HEX --caldera PATH first")
        raise ValueError(f"Use pumita install qwen4:{name or '2.75'} first")
    if name == "local":
        record = local_record(cfg["models"][name])
        model = Path(record["file"])
        pack, size, sha = record["pack"], record["bytes"], record["sha256"]
    else:
        model = Path(cfg["models"][name])
        pack, size, sha, _ = PACKS[name]
    if model.stat().st_size != size:
        raise ValueError(f"Invalid pack length: {model}")
    reader.verify_digest(model, sha)
    return model, pack, sha


def run(args):
    conf = home() / "config.json"
    cfg = load_config(conf)
    if args.action in ("chat", "serve"):
        _check_port(args.port)
    if args.action == "models":
        states = model_states(cfg)
        result = {
            name: dict(
                name=catalog.OFFICIAL[name]["name"],
                catalog_version=catalog.VERSION,
                sha256=values[2],
                revision=values[3],
                engine_requirements={**catalog.ENGINE_REQUIREMENTS, "codecs": catalog.OFFICIAL[name]["codecs"]},
                engine_compatibility="not_probed",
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
    selected = getattr(args, "pack", None) or cfg.get("active")
    name = catalog.normalize(selected) if selected is not None else None
    mode = getattr(args, "mode", None) or "regression"
    if name == "local" and (args.action == "benchmark" or (args.action == "verify" and mode == "regression")):
        raise ValueError(
            "Local packs have no pinned regression oracle. Use --mode integrity or --mode load. "
            "Select --pack 2.25 or --pack 2.75 explicitly."
        )
    if args.action == "verify" and mode == "integrity":
        model, _, sha = _verified_model(cfg, name)
        return dict(verified=True, mode=mode, pack=name, official=name != "local", file=str(model),
                    sha256=sha, loaded=False, regression=False)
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
        if not cfg.get("caldera") and os.environ.get("PUMITA_CALDERA"):
            checked = preflight(dict(cfg), sdk=sdk, probe=True)
            info.update(caldera=checked["caldera"], engine_sha256=checked["engine_sha256"],
                        engine_verified=False, engine_compatibility="not_probed")
        elif cfg.get("caldera"):
            root = Path(cfg["caldera"])
            engine = root / "bin/basalt.exe"
            reader.verify_libraries(engine, sdk / "bin")
            reader.verify_digest(engine, cfg["engine_sha256"])
            reader.verify_digest(root / "data/profiles/qwen4exp-40x256.prof", reader.DIGESTS[reader.CONTROL])
            info["engine_verified"] = True
        return info
    if not cfg.get("caldera") or not cfg.get("engine_sha256"):
        raise ValueError("Missing registered engine identity. Run pumita install with --caldera PATH first")
    root = Path(cfg["caldera"])
    model, pack, sha = _verified_model(cfg, name)
    engine, profile = root / "bin/basalt.exe", root / "data/profiles/qwen4exp-40x256.prof"
    device = select_device(sdk, args.device if args.device is not None else cfg.get("device"))
    env = engine_env(sdk, device)
    reader.verify_libraries(engine, sdk / "bin")
    reader.verify_digest(engine, cfg["engine_sha256"])
    reader.verify_digest(profile, reader.DIGESTS[reader.CONTROL])
    if args.action in ("chat", "serve"):
        command = [
            str(engine),
            "serve",
            str(model),
            "--python",
            sys.executable,
            "--host",
            LOOPBACK,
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
        smoke(command, engine.parent, env, out, pack=pack, load_only=mode == "load")
    if args.action == "benchmark":
        report = read(out / "result.json")
        done = report["requests"][1:]
        seconds = sum(row["decode_seconds"] for row in done)
        if len(done) != 4 or seconds <= 0:
            raise ValueError("Expected four timed responses after warm-up")
        result = dict(
            panel="four requests after warm-up",
            comparison=False,
            pack=name,
            sha256=sha,
            startup_seconds=report["startup_seconds"],
            requests=done,
            decode_seconds=seconds,
            tokens_per_second=sum(row["count"] for row in done) / seconds,
            evidence=str(out),
        )
        atomic(out / "timing.json", canonical(result))
        return result
    return dict(verified=True, mode=mode, pack=name, official=name != "local", loaded=True,
                regression=mode == "regression", sha256=sha, evidence=str(out))
