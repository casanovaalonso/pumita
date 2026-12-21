"""Read the pinned fit/dev view without opening a source stream or a test split."""
import hashlib
import json
from pathlib import Path
import re

from .data import DOMAINS, FIELDS, RULE, TOKENIZER
from .manifest import digest

_ENTRY = (set(FIELDS) - {"text"}) | {
    "original_sha256", "normalized_sha256", "document_tokens_sha256", "tokens_sha256",
    "tokenizer_revision", "start", "tokens", "sampling"}


def catalog():
    path = Path(__file__).resolve().parents[1] / "experiments/fisher/sources.json"
    return json.loads(path.read_bytes())


def validate_view(view, lock):
    """Also check the handoff contract independently of the approved file digest."""
    if (lock.get("status") != "approved_for_evaluation"
            or not re.fullmatch("[0-9a-f]{64}", lock.get("approved_manifest_sha256", ""))
            or digest(view) != lock.get("approved_view_sha256")):
        raise ValueError("unapproved development view")
    if (set(view) != {"fit", "dev", "hashes"}
            or set(view["hashes"]) != {"fit", "dev", "test", "tasks", "sources"}
            or view["hashes"] != lock.get("hashes")
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in view["hashes"].values())):
        raise ValueError("unexpected handoff fields or hashes")
    seen = {key: set() for key in ("id", "origin", "tokens_sha256")}
    for split, count in (("fit", 512), ("dev", 256)):
        rows = view[split]
        if len(rows) != count or digest(rows) != view["hashes"][split]:
            raise ValueError("incomplete or altered partition")
        for i, row in enumerate(rows):
            tokens = row["tokens"]
            if (set(row) != _ENTRY or row["sampling"] != RULE
                    or row["domain"] != DOMAINS[i % len(DOMAINS)]
                    or row["tokenizer_revision"] != TOKENIZER
                    or len(tokens) != 256 or digest(tokens) != row["tokens_sha256"]
                    or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)):
                raise ValueError("invalid stratum, tokenizer or window")
            for key, values in seen.items():
                value = row[key]
                if not isinstance(value, str) or not value.strip() or value in values:
                    raise ValueError(f"missing or repeated {key}")
                values.add(value)


def load_view(path):
    lock = catalog()
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock.get("approved_view_sha256"):
        raise ValueError("wrong development view digest")
    view = json.loads(raw)
    validate_view(view, lock)
    return view
