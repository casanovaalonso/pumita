"""Run one persistent Sushi encoder over the same Qwen4 projections."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter as clock

import numpy as np
from qwen_layer import inputs, weights, moments, evaluate, SIZE, WIDTH, MID, N, NAMES

BYTES = SIZE + 2 * (WIDTH + MID)


def encode(proc, root, name, n, m):
    dest = "encoded.tmp"
    h = "hidden" if name == "down" else "input"
    task = [name + ".tmp", h + ".tmp", dest, n, m, 42, name]
    print(*task, sep="\t", file=proc.stdin, flush=True)
    status = proc.stderr.readline()
    time = re.search(r"quant_us=(\d+)", status)
    if not time:
        raise RuntimeError(status or f"Encoder stopped with {proc.poll()}")
    packed = (root / dest).read_bytes()
    if len(packed) != BYTES:
        raise ValueError("Incorrect PAIR1 size")
    return packed, int(time[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "trace", "out", "exe", "caldera"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--one", action="store_true")
    opts = parser.parse_args()
    import sys
    sys.path.insert(0, str(opts.caldera.resolve()))
    data = inputs(opts)
    x, ids, _, banks, counts, _, one = data
    root = opts.out
    selected = [one] if opts.one else list(range(N))
    tag = "stq-one" if opts.one else "stq-layer"
    log = root / (tag + "-jobs.jsonl")
    records = []
    with subprocess.Popen([str(opts.exe.resolve()), "--manifest", "-"], cwd=root,
                          stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        try:
            with log.open("w") as timings, (root / (tag + ".bin")).open("wb") as stream:
                for j, e in enumerate(selected):
                    a = clock()
                    w = weights(banks, e)
                    g, d = moments(x, ids, e, w)
                    host = clock() - a
                    for name, arr in zip(("input", "hidden"), (g, d)):
                        (arr / np.float32(counts[e])).tofile(root / (name + ".tmp"))
                    for name, arr in zip(NAMES, w):
                        arr.tofile(root / (name + ".tmp"))
                    if j == 0:
                        warm, us = encode(proc, root, "gate", WIDTH, MID)
                        print("Warmup", us)
                    for name, arr in zip(NAMES, w):
                        packed, us = encode(proc, root, name, arr.shape[1], arr.shape[0])
                        if j == 0 and name == "gate" and warm != packed:
                            raise ValueError("Warmup and timed gate differ")
                        if e == one and packed != (root / "one" / f"cpu-{name}.bin").read_bytes():
                            raise ValueError("Sushi CPU mismatch")
                        stream.write(packed)
                        record = dict(expert=e, name=name, quant_us=us, sha256=sha256(packed).hexdigest(),
                                      host_s=host if name == "gate" else 0.)
                        records.append(record)
                        print(json.dumps(record), file=timings, flush=True)
                    stream.flush()
                    print(e, sum(r["quant_us"] for r in records) / 1e6)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(proc.stderr.read())
    packed = np.fromfile(root / (tag + ".bin"), "u1").reshape(len(selected), 3, BYTES)
    result = dict(seconds=sum(r["quant_us"] for r in records) / 1e6, sha256=sha256(packed).hexdigest(),
                  host_s=sum(r["host_s"] for r in records), bytes=packed.nbytes,
                  exe_sha256=sha256(opts.exe.read_bytes()).hexdigest(),
                  dll_sha256=sha256((root / "sushi_gpu.dll").read_bytes()).hexdigest())
    (root / (tag + ".json")).write_text(json.dumps(result, indent=2))
    evaluate(opts, data, selected, packed, tag)


if __name__ == "__main__":
    main()
