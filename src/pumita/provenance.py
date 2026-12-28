"""Versioned content receipts for publishable artifacts; labels are not identities."""

import re

from .storage import digest, fingerprint

FORMAT = "pumita-moe-v1"
TABLE_SHA256 = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
BLOCK_FORMAT = "circular-h64-fp16-v1+signed-q4-fp16-v1"


def sha256(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 content identity")
    return value


def source_receipt(value, identity):
    if not isinstance(value, dict) or set(value) != {"checkpoint", "router_sha256", "capture_identity"}:
        raise ValueError("Publishable calibration requires verified checkpoint, router and captures")
    checkpoint = value["checkpoint"]
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError("Missing checkpoint content hashes")
    for name, checksum in checkpoint.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Invalid checkpoint artifact name")
        sha256(checksum)
    sha256(value["router_sha256"])
    if not isinstance(identity, str) or re.fullmatch(r"(?:[a-z0-9-]+:)?[0-9a-f]{64}", identity) is None:
        raise ValueError("Capture identity must contain a SHA256 content digest")
    if value["capture_identity"] != identity:
        raise ValueError("Capture identity does not match calibration")
    return value


def encoder_receipt(files, identity):
    """Hash the actual selected encoder binaries, not a caller-supplied label."""
    if not isinstance(files, dict) or not files:
        raise ValueError("Publishable quantization requires actual encoder artifact files")
    artifacts = {name: digest(path) for name, path in files.items()}
    record = dict(artifacts=artifacts, recipe="pumita-ldlq-v1", identity=sha256(identity))
    validate_encoder(record)
    return record


def validate_encoder(value):
    if not isinstance(value, dict) or set(value) != {"artifacts", "recipe", "identity"}:
        raise ValueError("Missing encoder content receipt")
    if value["recipe"] != "pumita-ldlq-v1" or not isinstance(value["artifacts"], dict):
        raise ValueError("Unsupported encoder recipe")
    artifacts = value["artifacts"]
    if not artifacts or any(not isinstance(name, str) or not name for name in artifacts):
        raise ValueError("Missing encoder artifact hashes")
    for checksum in artifacts.values():
        sha256(checksum)
    sha256(value["identity"])
    if value["identity"] != fingerprint(dict(artifacts=artifacts, recipe=value["recipe"])):
        raise ValueError("Encoder identity does not bind artifact hashes and recipe")


def validate_run(run):
    if run.get("usage", "experimental") != "publishable":
        raise ValueError(
            "Experimental artifact cannot be published; recapture and quantize with --publishable"
        )
    if run.get("format") != FORMAT or run.get("block_format") != BLOCK_FORMAT:
        raise ValueError("Unsupported publishable artifact format")
    if run.get("table_sha256") != TABLE_SHA256:
        raise ValueError("Publishable artifact requires the pinned H64 table")
    stats = run["calibration"]
    if not isinstance(stats, dict) or stats.get("usage") != "publishable":
        raise ValueError("Experimental calibration cannot be published")
    source = source_receipt(stats.get("provenance"), stats["identity"])
    if run.get("router_sha256") != source["router_sha256"]:
        raise ValueError("Router identity disagrees with calibration")
    validate_encoder(run.get("encoder_provenance"))
    if run["encoder"] != run["encoder_provenance"]["identity"]:
        raise ValueError("Encoder identity disagrees with content receipt")
