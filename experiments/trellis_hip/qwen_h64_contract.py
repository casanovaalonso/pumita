"""Check a complete Qwen4 H64 bank export with the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import re

FORMAT = "trellis-h64-circular-v1"
BASE_HEADER = "e4a5e833d00a5ab76a8179b61ea30707bae0999deb68bd9b3a9ca4d1a17d2700"
TABLE_SHA256 = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
LEVELS = Path(__file__).resolve().parents[2] / "formats/trellis-h64-v1/levels.f32le"
LAYERS, EXPERTS, WIDTH, MID = 40, 256, 2048, 512
MATRIX_BYTES = WIDTH * MID // 64 * 18
BANK_BYTES = EXPERTS * 3 * MATRIX_BYTES


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def validate_manifest(data):
    if (not isinstance(data, dict) or data.get("format") != FORMAT
            or data.get("table_sha256") != TABLE_SHA256
            or data.get("base_header_sha256") != BASE_HEADER):
        raise ValueError("Invalid H64 manifest or incompatible base/table")
    layers = data.get("layers")
    if (not isinstance(layers, dict) or set(layers) != {str(i) for i in range(LAYERS)}
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                   for v in layers.values())):
        raise ValueError("Expected one SHA-256 per H64 layer")


def reference(folder):
    # Parse and hash the same bytes. Duplicate bindings must never override a layer.
    raw = (folder/"manifest.json").read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_object)
    validate_manifest(data)
    return data, hashlib.sha256(raw).hexdigest()


def verify_export(folder, *, expected_manifest=None, table=LEVELS):
    manifest, receipt = reference(folder)
    if expected_manifest is not None and receipt != expected_manifest:
        raise ValueError("Unexpected manifest SHA-256")
    if table.stat().st_size != 4096 * 4 or digest(table) != TABLE_SHA256:
        raise ValueError("Unexpected H64 level table")
    for layer in range(LAYERS):
        path = folder / f"layer-{layer:02}.bin"
        if path.stat().st_size != BANK_BYTES or digest(path) != manifest["layers"][str(layer)]:
            raise ValueError(f"Invalid bank length or SHA-256: {path}")
    return dict(format=FORMAT, manifest_sha256=receipt, table_sha256=TABLE_SHA256,
                layers=LAYERS, experts=LAYERS*EXPERTS, bank_bytes=BANK_BYTES,
                total_bytes=LAYERS*BANK_BYTES, pinned=expected_manifest is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--banks", type=Path, required=True)
    parser.add_argument("--table", type=Path, default=LEVELS)
    parser.add_argument("--manifest-sha256", help="Trusted digest from an independent release record")
    args = parser.parse_args()
    print(json.dumps(verify_export(args.banks, expected_manifest=args.manifest_sha256,
                                   table=args.table), indent=2))
