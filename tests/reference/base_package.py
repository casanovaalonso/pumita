"""Verify and hold the native P04 base product for development checks."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re

from evaluation.manifest import file_digest
from evaluation.paired_windows import _hold_candidates


_TABLE = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
_COUNTS = {"trellis2": 102, "q4_0": 6, "q8_0": 146, "f32": 145}
_DIGESTS = {"input_sha256", "model_sha256", "table_sha256", "ggml_base_sha256",
            "h64_sha256", "beam_sha256"}


def _reference():
    root = Path(__file__).resolve().parents[2]
    return json.loads((root/"docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key in package report")
    return result


def _hex(value, size):
    return (isinstance(value, str) and len(value) == size
            and re.fullmatch("[0-9a-f]+", value) is not None and int(value, 16) != 0)


@contextmanager
def open_package(package, report_sha256):
    """Keep the supplied report and its model read-only through the whole run.

    The external report pin binds the converter-specific shader and DLL hashes.
    No identity is inferred from binaries found on the evaluation machine.
    """
    if not _hex(report_sha256, 64):
        raise ValueError("external report SHA-256 required")
    package = Path(package).resolve(strict=True)
    files = {"base": package/"model.gguf", "report": package/"report.json"}
    if any(not path.is_file() or path.is_symlink() for path in files.values()):
        raise ValueError("expected regular package files")
    with _hold_candidates(files) as locked:
        if locked != files:
            raise ValueError("unexpected package path")
        raw = locked["report"].read_bytes()
        if sha256(raw).hexdigest() != report_sha256:
            raise ValueError("untrusted package report")
        report = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        reference = _reference()
        if (not isinstance(report, dict)
                or set(report) != _DIGESTS | {"profile", "encoder", "bytes", "gpu_uuid", "tensors"}
                or report["profile"] != "qwen3-8b-base" or report["encoder"] != "h64-beam4-q4"
                or not all(_hex(report[key], 64) for key in _DIGESTS)
                or report["input_sha256"] != reference["bf16_sha256"]
                or report["model_sha256"] in (reference["bf16_sha256"], reference["control_sha256"])
                or report["table_sha256"] != _TABLE or not _hex(report["gpu_uuid"], 32)
                or report["tensors"] != _COUNTS or any(type(n) is not int for n in report["tensors"].values())
                or type(report["bytes"]) is not int or report["bytes"] <= 0):
            raise ValueError("invalid base package report")
        model = locked["base"]
        if model.stat().st_size != report["bytes"] or file_digest(model) != report["model_sha256"]:
            raise ValueError("base model size or SHA-256 mismatch")
        yield model, report
