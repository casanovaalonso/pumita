"""Build test inputs from Caldera source data and the fork's FP32 table."""
import ast
import hashlib
from pathlib import Path
import re
import sys

import numpy as np


def halves(x):
    a = (x & 65535).astype("<u2").view("<f2")
    b = (x >> 16).astype("<u2").view("<f2")
    return (a + b) * np.float16(4096)


def main(caldera, levels, output):
    source = caldera.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(source) + source).hexdigest() == "66ca67172a03803a6d726bc2fc96b3e444d495fd"
    rows = ast.literal_eval("(" + source.decode().split("PAIR_ROWS = (", 1)[1].split("\n)", 1)[0] + "\n)")
    grid = np.array(re.findall(r"([-+\d.]+e[-+]\d+)f", levels.read_text()), dtype="<f4")
    assert hashlib.sha256(grid.tobytes()).hexdigest() == "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
    assert len(rows) == 21
    with output.open("wb") as stream:
        grid.tofile(stream)
        for multiplier, rotation, m0, m1 in rows:
            x = np.arange(65536, dtype="<u4") * np.uint32(multiplier)
            y = (x << rotation) | (x >> (32 - rotation))
            ref = np.stack([halves(x & m0), halves(y & m1)], axis=1)
            assert np.isfinite(ref).all()
            if rotation == 19:
                m1 = ((m1 << 16) | (m1 >> 16)) & 0xffffffff
            else:
                assert rotation == 3
            np.array([multiplier, m0, m1], dtype="<u4").tofile(stream)
            ref.tofile(stream)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
