"""Experimental output-channel refit of existing Qwen4 reset blocks on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from qwen_layer import TRAIN, N, SIZE, inputs, weights, hidden, decode_our, evaluate


def row_gains(x, source, quant):
    """Minimize the ridge-weighted reconstruction loss with one gain per output row."""
    y, z = x @ source.T, x @ quant.T
    ridge = .05 * np.sum(x*x, dtype="d") / x.shape[1]
    num = np.sum(y*z, axis=0, dtype="d") + ridge * np.sum(source*quant, axis=1, dtype="d")
    den = np.sum(z*z, axis=0, dtype="d") + ridge * np.sum(quant*quant, axis=1, dtype="d")
    gain = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    return np.clip(gain, .8, 1.2).astype("f")


def main():
    from evaluation.ember_joint import fold_rows
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "trace", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    opts = parser.parse_args()
    data = inputs(opts)
    x, ids, _, banks, _, _, _ = data
    path = opts.out / "our-layer-reset.bin"
    packed = np.fromfile(path, "u1").reshape(N, 3, SIZE)
    meta = json.loads(path.with_suffix(".json").read_bytes())
    original = sha256(packed).hexdigest()
    if meta["search"] != "reset" or original != meta["sha256"]:
        raise ValueError("Expected the reset Viterbi control")
    codes = packed.reshape(-1, 18)[:, 2:]
    before = sha256(codes.tobytes()).hexdigest()
    changed = 0
    start = perf_counter()
    for e in range(N):
        w = weights(banks, e)
        a = x[np.nonzero(ids[:TRAIN] == e)[0]]
        h = hidden(a, *w[:2])
        for payload, matrix, sample in zip(packed[e], w, (a, a, h)):
            q = decode_our(payload, matrix.shape)
            gain = row_gains(sample, matrix, q)
            scales = payload.reshape(-1, 18)[:, :2].view("<u2")
            prior = scales.copy()
            fold_rows(payload.reshape(len(matrix), -1), gain, high=False)
            changed += int(np.count_nonzero(prior != scales))
        if e % 32 == 0:
            print("Refitted", e)
    elapsed = perf_counter() - start
    if sha256(codes.tobytes()).hexdigest() != before:
        raise ValueError("Scale refit changed codes")
    report = dict(source_sha256=original, sha256=sha256(packed).hexdigest(), code_sha256=before,
                  scales_changed=changed, scales_total=len(codes), cpu_refit_s=elapsed)
    print(report)
    (opts.out / "our-layer-reset-refit.json").write_text(json.dumps(report, indent=2))
    evaluate(opts, data, list(range(N)), packed, "our-layer-reset-refit")


if __name__ == "__main__":
    main()
