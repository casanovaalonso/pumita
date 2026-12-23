"""Compare Ember preparation with and without host normalization."""
import argparse
from hashlib import file_digest, sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from compare_ember import inputs, moment
from hip_encoder import HipEncoder
from qwen3_trellis import levels


def measure(worker, baseline, raw, counts, gram, weights, rounds):
    baseline.prepare_batch(gram)
    lower = baseline.read_lower()
    expected = baseline.encode_batch(weights)
    worker.prepare_moments(raw, counts)
    np.testing.assert_array_equal(worker.read_lower(), lower)
    np.testing.assert_array_equal(worker.encode_batch(weights), expected)
    arms = {
        "precomputed": lambda: baseline.prepare_batch(gram),
        "host": lambda: baseline.prepare_batch(moment(raw, counts)),
        "device": lambda: worker.prepare_moments(raw, counts),
    }
    orders = list(permutations(arms))
    samples = {key: [] for key in arms}
    for i in range(rounds):
        for key in orders[i % len(orders)]:
            start = perf_counter()
            arms[key]()
            mid = perf_counter()
            result = (worker if key == "device" else baseline).encode_batch(weights)
            end = perf_counter()
            np.testing.assert_array_equal(result, expected)
            samples[key].append([(mid-start)*1000, (end-mid)*1000, (end-start)*1000])
    return dict(raw_sha256=sha256(raw.tobytes()).hexdigest(),
                lower_sha256=sha256(lower.tobytes()).hexdigest(),
                packed_sha256=sha256(expected.tobytes()).hexdigest(),
                raw_bytes=raw.nbytes, gram_bytes=gram.nbytes, rounds_ms=samples,
                median_ms={k: list(map(median, zip(*v))) for k, v in samples.items()})


def run(dll, path, history, rounds, previous):
    if rounds <= 0 or rounds % 6:
        raise ValueError("Use full cycles of six orders")
    report = dict(dll_sha256=sha256(dll.read_bytes()).hexdigest(), numpy=np.__version__,
                  timing_columns=["prepare", "encode", "total"])
    table = levels()
    previous = previous or dll
    report["previous_sha256"] = sha256(previous.read_bytes()).hexdigest()
    with path.open("rb") as stream:
        report["capture_sha256"] = file_digest(stream, "sha256").hexdigest()
    with np.load(path) as capture:
        for key, gram, weights, _, counts, recipe in inputs(path, history, table):
            with HipEncoder(dll, weights.shape[2], 1024, table, batch_size=32) as worker, \
                    HipEncoder(previous, weights.shape[2], 1024, table, batch_size=32) as baseline:
                report[key] = measure(worker, baseline, capture[key], counts, gram, weights, rounds)
            report["recipe"] = recipe
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--history", type=Path, default=Path("build/ember-2b/ldlq01"))
    parser.add_argument("--rounds", type=int, default=18)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
