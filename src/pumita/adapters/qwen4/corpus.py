"""Verify the frozen Qwen4 calibration and evaluation windows offline."""

import argparse
from hashlib import sha256
from pathlib import Path

from pumita.storage import digest, loads

from ._captures import FIT_SHA256

# Pin the exact canonical write_once output, including tokenizer metadata,
# domain order, exclusion claims, source digests and both split descriptors.
EXPORT_MANIFEST_SHA256 = "fccb8115a1a92507c4cb08962dbe8c2886f642132b080803c701e39f0217d7aa"
EXPECTED = {
    "fit": FIT_SHA256,
    "eval": "46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84",
}


def _verify_files(path, manifest_hash, expected):
    """Check identity of the three exported files without reconstructing the sources."""
    root = Path(path)
    manifest = root / "manifest.json"
    raw = manifest.read_bytes()
    actual = sha256(raw).hexdigest()
    if actual != manifest_hash:
        raise ValueError(f"{manifest}: expected SHA-256 {manifest_hash}, got {actual}")
    report = loads(raw)
    for name, windows in (("fit", 1024), ("eval", 2048)):
        payload = root / f"{name}.i32"
        expected_size = windows * 256 * 4
        size = payload.stat().st_size
        if size != expected_size:
            raise ValueError(f"{payload}: expected {expected_size} bytes, got {size}")
        actual = digest(payload)
        if actual != expected[name]:
            raise ValueError(f"{payload}: expected SHA-256 {expected[name]}, got {actual}")
    return report


def verify_export(path):
    return _verify_files(path, EXPORT_MANIFEST_SHA256, EXPECTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    try:
        verify_export(args.corpus)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Verified Qwen4 corpus", EXPORT_MANIFEST_SHA256)


if __name__ == "__main__":
    main()
