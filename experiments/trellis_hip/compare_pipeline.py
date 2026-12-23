"""Verify and time independent Ember expert schedules without inference."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np
from compare_ember import inputs
from hip_encoder import HipEncoder
from hip_resident import hashes, resident
from qwen3_trellis import levels


def compare(paths, raw, counts, weights, table, expected, rounds):
    refs = expected["packed_sha256"], expected["lower_sha256"]
    if sha256(raw).hexdigest() != expected["raw_sha256"]:
        raise ValueError("Unexpected calibration sums")
    size, rows, n = weights.shape
    with ExitStack() as stack:
        old = stack.enter_context(HipEncoder(paths["baseline"], n, rows, table, batch_size=size))

        def upload():
            old.prepare_moments(raw, counts)
            return old.encode_batch(weights)

        if hashes(upload(), old.read_lower()) != refs:
            raise ValueError("Historical reference failed")
        start = clock()
        bank = stack.enter_context(resident(paths["pipeline"], raw, counts, weights, table))
        upload_ms = (clock()-start)*1000
        start = clock()
        choice, trials = bank.tune(reference=refs, repeats=4, expected_replays=20)
        tuning_ms = (clock()-start)*1000
        arms = {"upload": upload}
        tests = {"resident": (32,1,False), "serial16": (16,1,False),
                 "double16": (16,2,False), "graphs16": (16,2,True),
                 "graphs32": (32,1,True), "selected": choice,
                 "compact": (32,1,False), "wave": (32,1,False)}
        for key, config in tests.items():
            current = bank
            if key in ("compact", "wave"):
                current = stack.enter_context(resident(paths[key], raw, counts, weights, table))
            replay = stack.enter_context(current.schedule(*config))
            if hashes(*replay(snapshot=True)) != refs:
                raise ValueError(f"{key} changed factors or bytes")
            arms[key] = replay
        times = {key: [] for key in arms}
        keys = list(arms)
        for i in range(rounds):
            pos = i % len(keys)
            order = keys[pos:]+keys[:pos]
            for key in order if i//len(keys)%2 == 0 else order[::-1]:
                start = clock()
                packed = arms[key]()
                times[key].append((clock()-start)*1000)
                if sha256(packed).hexdigest() != refs[0]:
                    raise ValueError(f"Mismatch in {key}, round {i}")
        return dict(reference=refs, bank_upload_ms=upload_ms, bank_bytes=raw.nbytes+weights.nbytes,
                    tuning_ms=tuning_ms, tuning=trials, schedules=tests, rounds_ms=times,
                    median_ms={key: median(v) for key, v in times.items()})


def run(path, history, root, rounds):
    if rounds < 18 or rounds % 18:
        raise ValueError("Use full cycles of 18 rounds")
    paths = {name: root/folder/"trellis_tiled.dll" for name, folder in
             dict(baseline="moments", pipeline="pipeline", compact="compact", wave="wave").items()}
    report = dict(sha256={name: sha256(p.read_bytes()).hexdigest() for name, p in paths.items()})
    expected = json.loads(Path("results/trellis-amd/ember-moments.json").read_bytes())
    table = levels()
    with np.load(path) as capture:
        for key, _, weights, _, counts, recipe in inputs(path, history, table):
            report[key] = compare(paths, capture[key], counts, weights, table, expected[key], rounds)
            report["recipe"] = recipe
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--history", type=Path, default=Path("build/ember-2b/ldlq01"))
    parser.add_argument("--root", type=Path, default=Path("build/trellis-hip"))
    parser.add_argument("--rounds", type=int, default=18)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
