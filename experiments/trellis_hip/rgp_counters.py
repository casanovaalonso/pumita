"""Read the uncompressed DerivedSpmCtr v1 records seen in local RGP captures.

This is a narrow reader for the observed RDF v3 layout. Counter samples
include the capture boundaries and are not filtered to a single event.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct


def counters(data):
    if len(data) < 32 or data[:8] != b"AMD_RDF ":
        raise ValueError("Missing AMD RDF header")
    version, offset, size = struct.unpack_from("<I4xQQ", data, 8)
    if version != 3 or offset < 32 or size % 64 or offset+size > len(data):
        raise ValueError("Unsupported or incomplete RDF index")
    result = []
    for pos in range(offset, offset+size, 64):
        tag, flags, v, head, hs, start, length, _ = struct.unpack_from("<16sII5Q", data, pos)
        if tag.rstrip(b"\0") != b"DerivedSpmCtr":
            continue
        if flags or v != 1 or hs != 24 or head < 32 or head+hs > start or start+length > offset:
            raise ValueError("Unsupported derived counter record")
        group, ident, children, unit, name_size, desc_size = struct.unpack_from("<6I", data, head)
        values = length - children*4 - name_size - desc_size
        if values <= 0 or values % 8 or not name_size:
            raise ValueError("Invalid sample count")
        samples = [v for (v,) in struct.iter_unpack("<d", memoryview(data)[start:start+values])]
        if not all(map(math.isfinite, samples)):
            raise ValueError("Non-finite sample")
        label = start+values+children*4
        name = data[label:label+name_size].decode()
        description = data[label+name_size:start+length].decode()
        result.append(dict(group=group, id=ident, unit=unit, name=name,
                           description=description, samples=samples))
    if not result:
        raise ValueError("No derived SPM counters. Enable counter collection in RDP.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    data = args.trace.read_bytes()
    print(json.dumps(dict(sha256=sha256(data).hexdigest(), counters=counters(data)),
                     allow_nan=False))
