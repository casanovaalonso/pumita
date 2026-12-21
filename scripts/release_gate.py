"""P06 simulation only. This module has no publication or command execution path."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZIP_STORED, ZipFile


BASE = "qwen3-8b-base"
E = "fisher-e"
MAX_BYTES = 1 << 20
COMMON_FILES = {"core.zip", "reader.dll", "runs.json", "inventory.json", "notices.txt",
                "limitations.md", "reproduce.md", "prior-reader.bin", "known.bin"}
COMMON_RUNS = set("""format clean_build static_analysis cpu oracles synthetic negative shaders
                     vulkan reader_parity stability clean_install offline_conversion
                     independent_reproduction license_review rollback p05""".split())
E_RUNS = {"rocm", "fit", "authorized_evaluation", "v06", "method_review"}
LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, names, context):
    require(type(obj) is dict, f"{context} must be an object")
    missing, extra = set(names) - obj.keys(), obj.keys() - set(names)
    require(not missing and not extra, f"{context} missing {sorted(missing)}, unexpected {sorted(extra)}")


def digest(data):
    return sha256(data).hexdigest()


def subject(obj):
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode())


def parse(data, name):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"{name} duplicate key {key}")
            obj[key] = value
        return obj

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    except ValueError as exc:
        raise ValueError(f"{name} invalid JSON ({exc})") from exc


def timestamp(value, name):
    require(type(value) is str and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value),
            f"{name} requires UTC YYYY-MM-DDTHH:MM:SSZ")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} invalid date") from exc


def expected_files(profile):
    require(profile in (BASE, E), "unsupported profile")
    return COMMON_FILES | ({"decision.json", "card.md", "fit.bin"} if profile == E else set())


def read_small(path):
    require(not path.is_symlink() and path.is_file() and path.resolve() == path,
            f"{path.name} missing or linked file")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    require(0 < len(data) <= MAX_BYTES, f"{path.name} outside simulation size limits")
    return data


def load_report(path):
    """Read only fixed sibling names. Never interpret a manifest value as a path."""
    path = Path(path)
    path = path.parent.resolve(strict=True) / path.name
    manifest = parse(read_small(path), path.name)
    require(isinstance(manifest, dict) and manifest.get("schema") == "p06-simulation-v1",
            "expected p06-simulation-v1")
    require(isinstance(manifest.get("target"), dict), "missing target")
    names = expected_files(manifest["target"].get("profile"))
    return {"manifest": manifest, "files": {name: read_small(path.parent / name) for name in sorted(names)}}


def token(value, label):
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", value)
            and value.casefold() not in {"unknown", "none", "pending", "skipped", "null", "tbd"},
            f"{label} missing or invalid")


def check_target(target, profile):
    fields(target, "profile source reader_commit format system gpu device_uuid driver binaries zip_sha256".split(),
           "target")
    require(target["profile"] == profile, "profile mismatch")
    require(target["system"] == "Windows x64" and target["gpu"] == "AMD Radeon RX 9070 XT",
            "unsupported hardware target")
    require(target["format"] == "Trellis2", "incompatible reader format")
    require(re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", target["driver"]), "invalid driver")
    for field, size in (("source", 40), ("reader_commit", 40), ("device_uuid", 32)):
        value = target[field]
        require(re.fullmatch(r"[0-9a-f]+", value) and len(value) == size and int(value, 16),
                f"invalid {field}")
    names = {"quant-amd.exe", "reader.dll"} | ({"fit.bin"} if profile == E else set())
    fields(target["binaries"], names, "target binaries")


def check_inventory(files, target, key):
    inv = parse(files["inventory.json"], "inventory.json")
    fields(inv, "target_sha256 status publishable blockers notices_sha256 components".split(), "inventory")
    require(inv["status"] == "approved" and inv["publishable"] is True and inv["blockers"] == [],
            "inventory must be publishable, approved and free of blockers")
    require(inv["target_sha256"] == key, "inventory target mismatch")
    require(inv["notices_sha256"] == digest(files["notices.txt"]), "notices mismatch")
    binaries = target["binaries"]
    fields(inv["components"], binaries, "SBOM")
    require(target["zip_sha256"] == digest(files["core.zip"]), "core.zip target mismatch")
    raw = files["core.zip"]
    require(raw.startswith(b"PK\x03\x04") and raw[-22:-18] == b"PK\x05\x06"
            and raw.endswith(b"\0\0"), "expected ordinary ZIP without prefix, comment or suffix")
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        require(len(entries) == 1 and entries[0].filename == "quant-amd.exe",
                "unexpected, missing or duplicate ZIP members")
        entry = entries[0]
        require(entry.compress_type == ZIP_STORED and not entry.flag_bits & 1
                and 0 < entry.file_size == entry.compress_size <= MAX_BYTES
                and entry.orig_filename == entry.filename and (entry.external_attr >> 28) in (0, 8),
                "invalid simulation ZIP entry")
        executable = archive.read(entry)
    for name in binaries:
        component = inv["components"][name]
        fields(component, "version sha256 license redistribution".split(), name)
        token(component["version"], f"{name} version")
        require(component["license"] in LICENSES and component["redistribution"] == "approved",
                f"{name} license or redistribution not approved")
        content = executable if name == "quant-amd.exe" else files[name]
        require(digest(content) == component["sha256"] == binaries[name],
                f"{name} binary SHA-256 mismatch")


def check_runs(files, key, profile, reviewed, now):
    runs = parse(files["runs.json"], "runs.json")
    fields(runs, COMMON_RUNS | (E_RUNS if profile == E else set()), "runs")
    ids = set()
    for name, run in runs.items():
        required = {"target_sha256", "status", "completed_at", "valid_until", "run_id"}
        if name == "rollback":
            required.update(("prior_format", "reader_sha256", "expected_sha256", "observed_sha256"))
        fields(run, required, name)
        token(run["run_id"], f"{name} run_id")
        identifier = run["run_id"].casefold()
        require(identifier not in ids, f"{name} reused run_id")
        ids.add(identifier)
        require(run["status"] == "passed", f"{name} execution did not pass")
        require(run["target_sha256"] == key, f"{name} target mismatch")
        completed = timestamp(run["completed_at"], f"{name}.completed_at")
        until = timestamp(run["valid_until"], f"{name}.valid_until")
        require(completed <= reviewed <= now < until, f"{name} stale or outside review window")
    rollback = runs["rollback"]
    token(rollback["prior_format"], "prior format")
    require(files["prior-reader.bin"] != files["reader.dll"], "rollback requires a different reader")
    require(rollback["reader_sha256"] == digest(files["prior-reader.bin"])
            and rollback["expected_sha256"] == rollback["observed_sha256"] == digest(files["known.bin"]),
            "rollback reader or known sample mismatch")


def validate(report, profile):
    now = datetime.now(timezone.utc)
    names = expected_files(profile)
    fields(report, ["manifest", "files"], "report")
    manifest, files = report["manifest"], report["files"]
    fields(manifest, "schema target owner owner_decision valid_until review sha256".split(), "manifest")
    require(manifest["schema"] == "p06-simulation-v1", "expected p06-simulation-v1")
    target = manifest["target"]
    check_target(target, profile)
    key = subject(target)
    fields(files, names, "files")
    fields(manifest["sha256"], names, "sha256")
    for name, data in files.items():
        require(type(data) is bytes and 0 < len(data) <= MAX_BYTES, f"{name} invalid simulation file")
        require(digest(data) == manifest["sha256"][name], f"{name} SHA-256 mismatch")
        if name.endswith((".md", ".txt")):
            require(any(c.isprintable() and not c.isspace() for c in data.decode("utf-8")),
                    f"{name} empty document")
    review = manifest["review"]
    fields(review, "reviewer reviewed_at decision subject_sha256".split(), "review")
    token(manifest["owner"], "owner")
    token(review["reviewer"], "reviewer")
    require(manifest["owner"].casefold() != review["reviewer"].casefold(), "review must be independent")
    require(review["decision"] == manifest["owner_decision"] == "approved", "approval missing")
    reviewed = timestamp(review["reviewed_at"], "reviewed_at")
    require(reviewed <= now < timestamp(manifest["valid_until"], "valid_until"), "review expired or future")
    require(review["subject_sha256"] == subject({k: v for k, v in manifest.items() if k != "review"}),
            "review subject mismatch")
    check_runs(files, key, profile, reviewed, now)
    check_inventory(files, target, key)
    if profile == E:
        decision = parse(files["decision.json"], "decision.json")
        fields(decision, "target_sha256 confirmatory method product card_sha256".split(), "decision")
        require(decision["confirmatory"] is True and decision["method"] == decision["product"] == "approved",
                "E requires confirmatory method and product approvals")
        require(decision["target_sha256"] == key and decision["card_sha256"] == digest(files["card.md"]),
                "V06 card or target mismatch")


INVALID = (ValueError, TypeError, OSError, BadZipFile, NotImplementedError, RecursionError, OverflowError)


def can_promote(report, profile):
    """Boolean decision within the simulated contract. Never authorizes publication."""
    try:
        validate(report, profile)
    except INVALID:
        return False
    return True
