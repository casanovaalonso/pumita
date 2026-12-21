"""Lossless sparse storage for same-size, pre-audited M05 D/E products.

The caller supplies trusted A0/product digests and verifies the V03 mask,
arm and search evidence. Keep the returned delta SHA-256 outside this file.
All integers are little endian. An 80-byte header contains magic/version,
uint64 file size and two binary SHA-256 digests. Until EOF, each record is
a uint64 offset, uint16 byte count and literal replacement bytes. Records
are maximal runs of changed bytes, strictly increasing and disjoint.
"""

from contextlib import contextmanager
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from struct import Struct
from tempfile import NamedTemporaryFile

from evaluation.manifest import file_digest


_MAGIC = b"M05DEv1\0"
_HEADER = Struct("<8sQ32s32s")
_RANGE = Struct("<QH")
_LIMIT = 160 * 3 * 16  # M05 pilot units, blocks per unit, code bytes per block
_MAX_DELTA = _HEADER.size + _LIMIT * (_RANGE.size + 1)
_CHUNK = 4 << 20


def _pin(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256")
    return bytes.fromhex(value)


@contextmanager
def _publish(out, expected):
    """Same-volume staging, readback and no-replace publication in a trusted directory."""
    if os.path.lexists(out):
        raise FileExistsError(out)
    temp = NamedTemporaryFile(dir=out.parent, suffix=".partial", delete=False)
    path = Path(temp.name)
    identity = os.fstat(temp.fileno())
    try:
        with temp:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
        if (not os.path.samestat(identity, path.lstat()) or file_digest(path) != expected
                or not os.path.samestat(identity, path.lstat())):
            raise ValueError("failed staged file verification")
        if os.name == "nt":
            os.rename(path, out)  # On Windows this refuses to replace an existing path.
        else:
            os.link(path, out)
    finally:
        try:
            if os.path.samestat(identity, path.lstat()):
                path.unlink()
        except FileNotFoundError:
            pass


def _differences(start, old, new):
    # Fast byte comparisons skip unchanged chunks. Inspect individual bytes
    # only in changed 4 KiB pages, even if changes are gigabytes apart.
    if old == new:
        return
    for i in range(0, len(old), 4096):
        a, b = old[i:i+4096], new[i:i+4096]
        if a != b:
            for j, (before, after) in enumerate(zip(a, b, strict=True)):
                if before != after:
                    yield start + i + j, after


def create(parent: Path, candidate: Path, *, parent_sha256: str, candidate_sha256: str,
           out: Path) -> str:
    """Compare each input once and publish only after both external pins match."""
    if os.path.lexists(out):
        raise FileExistsError(out)
    a, b = _pin(parent_sha256), _pin(candidate_sha256)
    original, target = sha256(), sha256()
    runs = []
    changed = 0
    with parent.open("rb") as source, candidate.open("rb") as product:
        size = os.fstat(source.fileno()).st_size
        if not size or size != os.fstat(product.fileno()).st_size:
            raise ValueError("M05 products must have the same nonzero size")
        for start in range(0, size, _CHUNK):
            count = min(_CHUNK, size - start)
            old, new = source.read(count), product.read(count)
            if len(old) != count or len(new) != count:
                raise ValueError("truncated input during delta creation")
            original.update(old)
            target.update(new)
            for offset, byte in _differences(start, old, new):
                changed += 1
                if changed > _LIMIT:
                    raise ValueError("exceeded M05 code-byte budget")
                if not runs or offset != runs[-1][0] + len(runs[-1][1]):
                    runs.append((offset, bytearray()))
                runs[-1][1].append(byte)
        if source.read(1) or product.read(1) or original.digest() != a or target.digest() != b:
            raise ValueError("input size or SHA-256 mismatch")

    data = bytearray(_HEADER.pack(_MAGIC, size, a, b))
    for offset, payload in runs:
        data.extend(_RANGE.pack(offset, len(payload)))
        data.extend(payload)
    digest = sha256(data).hexdigest()
    with _publish(out, digest) as temp:
        temp.write(data)
    return digest


def _load(delta, delta_sha256, parent_sha256, candidate_sha256):
    external = _pin(delta_sha256)
    a, b = _pin(parent_sha256), _pin(candidate_sha256)
    with delta.open("rb") as stream:
        raw = stream.read(_MAX_DELTA + 1)
    if not _HEADER.size <= len(raw) <= _MAX_DELTA or sha256(raw).digest() != external:
        raise ValueError("invalid delta size or SHA-256")
    magic, size, original, target = _HEADER.unpack_from(raw)
    if magic != _MAGIC or not size or a != original or b != target:
        raise ValueError("invalid M05 delta header or model pins")

    runs = []
    cursor, end, changed = _HEADER.size, -1, 0
    while cursor < len(raw):
        if len(raw) - cursor < _RANGE.size:
            raise ValueError("truncated delta record")
        offset, length = _RANGE.unpack_from(raw, cursor)
        cursor += _RANGE.size
        changed += length
        end_next = offset + length
        if (not length or offset <= end or end_next > size
                or changed > _LIMIT or cursor + length > len(raw)):
            raise ValueError("invalid or noncanonical delta range")
        runs.append((offset, raw[cursor:cursor+length]))
        cursor += length
        end = end_next
    return size, runs


def _replay(parent, size, runs, parent_sha256, candidate_sha256, output=None):
    original, target = sha256(), sha256()
    index = 0
    with parent.open("rb") as source:
        if os.fstat(source.fileno()).st_size != size:
            raise ValueError("parent size mismatch")
        buffer = bytearray(min(size, _CHUNK))
        for start in range(0, size, _CHUNK):
            chunk = memoryview(buffer)[:min(size - start, _CHUNK)]
            if source.readinto(chunk) != len(chunk):
                raise ValueError("truncated parent")
            original.update(chunk)
            stop = start + len(chunk)
            while index < len(runs) and runs[index][0] < stop:
                offset, payload = runs[index]
                end = offset + len(payload)
                lo, hi = max(start, offset), min(stop, end)
                old = chunk[lo-start:hi-start]
                new = payload[lo-offset:hi-offset]
                if any(x == y for x, y in zip(old, new, strict=True)):
                    raise ValueError("delta includes unchanged bytes")
                old[:] = new
                if end > stop:
                    break
                index += 1
            target.update(chunk)
            if output is not None:
                output.write(chunk)
        if (source.read(1) or index != len(runs) or original.hexdigest() != parent_sha256
                or target.hexdigest() != candidate_sha256):
            raise ValueError("M05 replay size or SHA-256 mismatch")


def verify(parent: Path, delta: Path, *, delta_sha256: str, parent_sha256: str,
           candidate_sha256: str) -> None:
    """Hash the original and the reconstructed product in a single pass."""
    size, runs = _load(delta, delta_sha256, parent_sha256, candidate_sha256)
    _replay(parent, size, runs, parent_sha256, candidate_sha256)


def restore(parent: Path, delta: Path, *, delta_sha256: str, parent_sha256: str,
            candidate_sha256: str, out: Path) -> None:
    """Publish a new, readback-verified full product. Never replace a file."""
    size, runs = _load(delta, delta_sha256, parent_sha256, candidate_sha256)
    with _publish(out, candidate_sha256) as temp:
        _replay(parent, size, runs, parent_sha256, candidate_sha256, temp)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify M05 model bytes only. Supply --out to restore them. "
                                     "Use archive_products to audit capture and fit evidence.")
    parser.add_argument("--archive", required=True, type=Path, help="Path to archive.json")
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=["D", "E"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    payload = args.archive.read_bytes()
    if sha256(payload).digest() != _pin(args.archive_sha256):
        raise ValueError("archive SHA-256 mismatch")
    metadata = json.loads(payload)
    if metadata["schema"] not in ("m05-archive-v1", "m05-archive-v2"):
        raise ValueError("unsupported archive")
    entry = metadata["products"][args.arm]
    delta = args.archive.with_name(args.arm + ".delta")
    pins = dict(parent_sha256=metadata["parent_sha256"], delta_sha256=entry["delta_sha256"],
                candidate_sha256=entry["sha256"])
    if args.out is None:
        verify(args.parent, delta, **pins)
    else:
        restore(args.parent, delta, out=args.out, **pins)
    print(json.dumps(dict(arm=args.arm, model_sha256=entry["sha256"], restored=args.out is not None)))


if __name__ == "__main__":
    main()
