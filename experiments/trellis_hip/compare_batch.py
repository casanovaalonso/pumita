"""Independent dense SmolLM2 projections only. No routing or model forward."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np
from compare import MODEL, REV, digest
from hip_encoder import HipEncoder
from qwen3_trellis import levels
from smol_ldlq_bench import load_weights


LAYERS = (0, 1, 14, 29, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25)


def fixtures():
    # Match layer 0 in compare.py and other layers in other_layers.py.
    first = np.random.default_rng(42)
    data = {}
    for width, names in [(576, ("gate", "up")), (1536, ("down",))]:
        grams, weights = [], []
        for layer in LAYERS:
            rng = first if layer == 0 else np.random.default_rng(1200 + layer + width)
            x = rng.standard_normal((1024, width))
            grams.append(x.T @ x / len(x))
            weights.append(np.concatenate([load_weights(MODEL, name, layer) for name in names]))
        data[width] = (np.ascontiguousarray(grams), np.ascontiguousarray(weights))
    return data


def split(output):
    for i, layer in enumerate(LAYERS[:len(output[576])]):
        yield f"{layer}.gate", output[576][i][:1536]
        yield f"{layer}.up", output[576][i][1536:]
        yield f"{layer}.down", output[1536][i]


def benchmark(dll, table, data, size, rounds, reference):
    with ExitStack() as stack:
        sessions = {"serial": {}}
        if size > 1:
            sessions["batched"] = {}
        for arm, workers in sessions.items():
            for width, (_, w) in data.items():
                opts = {} if arm == "serial" else {"batch_size": size}
                workers[width] = stack.enter_context(HipEncoder(dll, width, w.shape[1], table, **opts))

        def trial(arm):
            outputs = {}
            prepare = 0.
            start = clock()
            for width, worker in sessions[arm].items():
                g, w = data[width]
                if arm == "serial":
                    outputs[width] = []
                    for i in range(size):
                        tick = clock()
                        worker.prepare_gram(g[i])
                        prepare += clock() - tick
                        outputs[width].append(worker.encode(w[i]))
                else:
                    tick = clock()
                    worker.prepare_batch(g[:size])
                    prepare += clock() - tick
                    outputs[width] = worker.encode_batch(w[:size])
            elapsed = clock() - start
            for width, values in outputs.items():
                rows = data[width][1].shape[1]
                if len(values) != size or any(v.shape != (rows, width//64*18) or
                                               v.dtype != np.uint8 for v in values):
                    raise ValueError(f"Malformed {arm} output for {width}")
            for name, result in split(outputs):
                if name not in reference:
                    if arm != "serial":
                        raise RuntimeError("Missing serial reference")
                    reference[name] = result.copy()
                np.testing.assert_array_equal(result, reference[name], err_msg=f"{arm} {size} {name}")
            return dict(prepare=prepare*1000, encode=(elapsed-prepare)*1000,
                        total=elapsed*1000, per_layer=elapsed*1000/size)

        warmup = {arm: trial(arm) for arm in sessions}
        records = [{arm: trial(arm) for arm in (reversed(sessions) if i%2 else sessions)}
                   for i in range(rounds)]
        medians = {arm: {k: median(r[arm][k] for r in records) for k in warmup[arm]}
                   for arm in sessions}
        return dict(layers=LAYERS[:size], warmup_ms=warmup, rounds_ms=records, median_ms=medians)


def run(dll, rounds):
    if rounds < 2 or rounds % 2:
        raise ValueError("Expected a positive even round count")
    table, data, reference = levels(), fixtures(), {}
    report = dict(revision=REV, numpy=np.__version__, dll_sha256=sha256(dll.read_bytes()).hexdigest(),
                  table_sha256=digest(table), synthetic_rows=1024, layers=LAYERS,
                  gram_sha256={n: [digest(a) for a in g] for n, (g, _) in data.items()})
    report["cases"] = {size: benchmark(dll, table, data, size, rounds, reference)
                       for size in (1, 2, 4, 8, 16)}
    report["serial_sha256"] = {k: digest(v) for k, v in reference.items()}
    report["bit_exact"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
