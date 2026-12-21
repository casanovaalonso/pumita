"""Export an isolated, byte-exact M05 replay tree from the local Git commit.

The original Windows checkout had mixed line endings. Recreate only those
breaks, then check every recorded digest before creating the destination.
Never edit a checkout or retag a capture. No model or dataset is exported.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
LEDGER = "docs/validacion-amd/m05-fuentes-20261221.json"
PIN = "84742d2acc46000da79c495e3fcb03f4677e17a1f00e8ae7d1cdb6f36ddaa061"
PATHS = ("tools/*.py", "evaluation/*.py", "tests/reference/*.py", "experiments/fisher/*.json",
         "docs/validacion-amd/protocolo-v0.json", LEDGER)


def restore(raw, metadata):
    parts = raw.replace(b"\r\n", b"\n").split(b"\n")
    marked = metadata["crlf_lines"]
    if marked == "all":
        marked = list(range(1, len(parts)))
    if (not isinstance(marked, list)
            or not all(type(i) is int and 1 <= i < len(parts) for i in marked)
            or marked != sorted(set(marked))):
        raise ValueError("Invalid line-ending ledger")
    for i in marked:
        parts[i-1] += b"\r"
    restored = b"\n".join(parts)
    if sha256(restored).hexdigest() != metadata["sha256"]:
        raise ValueError("Source differs from frozen M05 bytes")
    return restored


def export(snapshot, out):
    files = {}
    seen = set()
    with ZipFile(io.BytesIO(snapshot)) as archive:
        ledger = archive.read(LEDGER)
        if sha256(ledger).hexdigest() != PIN:
            raise ValueError("Unexpected M05 ledger digest")
        pins = json.loads(ledger)
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = item.filename
            if (not re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
                    or any(not p or p.endswith(".") for p in name.split("/"))
                    or name.casefold() in seen):
                raise ValueError("Unexpected Git archive path")
            seen.add(name.casefold())
            data = archive.read(item)
            files[name] = restore(data, pins[name]) if name in pins else data
    if not pins or not pins.keys() <= files.keys():
        raise ValueError("Missing pilot source")
    out.mkdir()
    for name, data in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            target.write(data)
    return len(pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    snapshot = subprocess.check_output(["git", "archive", "--format=zip", commit, "--", *PATHS],
                                       cwd=ROOT)
    print(json.dumps({"commit": commit, "verified_inputs": export(snapshot, args.out)}))


if __name__ == "__main__":
    main()
