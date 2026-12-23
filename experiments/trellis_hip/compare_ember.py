"""Time a fixed workload of 32 routed Ember experts using cached moments."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from hip_encoder import HipEncoder
from qwen3_trellis import init_device, levels
from compare import GPU, parity
from quant_amd.gguf_encoder import prepare_gram, encode_resident, encode


def moment(raw, counts):
    gram = raw.astype(np.float64) / counts[:, None, None]
    other = gram.swapaxes(1, 2)
    if not np.all(np.linalg.norm(gram-other, axis=(1, 2)) <=
                  1e-5*np.linalg.norm(gram, axis=(1, 2))):
        raise ValueError("Invalid Ember moment")
    return (gram+other)*0.5


def inputs(path, history, table):
    meta = json.loads((history / "fit.json").read_bytes())
    candidate = history / "candidates/0.npz"
    plan = json.loads((history / "candidates/plan.json").read_bytes())
    if sha256(candidate.read_bytes()).hexdigest() != plan["files"][0]:
        raise ValueError("Archived candidate hash mismatch")
    with np.load(path) as data, np.load(candidate) as old:
        counts = data["counts"]
        np.testing.assert_array_equal(counts, meta["counts"][0])
        recipe = json.loads(old["recipe"].item())
        if (data["revision"].item() != meta["weights"] or data["fit"].item() != meta["fit"]
                or recipe["calibration"] != sha256((history / "fit.json").read_bytes()).hexdigest()
                or recipe["levels"] != sha256(table.tobytes()).hexdigest()):
            raise ValueError("Wrong Ember reference")
        if data["stats_hash"].item() != meta["files"]["stats0.npz"]:
            raise ValueError("Recaptured moments differ from the original calibration")
        recipe.update(stats_sha256=data["stats_hash"].item(), archive_sha256=plan["files"][0],
                      weights=meta["weights"], fit=meta["fit"])
        for key, names in (("first", ["gate", "up"]), ("last", ["down"])):
            weights = np.concatenate([data[name] for name in names], axis=2)
            weights = np.ascontiguousarray(weights.swapaxes(1, 2))
            archived = np.stack([np.concatenate([old[f"{i}.w_{name}"] for name in names])
                                 for i in range(32)])
            yield key, moment(data[key], counts), weights, archived, counts, recipe


def measure(dll, table, gram, weights, archived, rounds):
    sizes = [1, 4, 8, 16, 32]
    rows, width = weights.shape[1:]
    with ExitStack() as stack:
        encoders = {b: stack.enter_context(HipEncoder(dll, width, rows, table, batch_size=b))
                    for b in sizes}

        def trial(b):
            encoder = encoders[b]
            blocks = []
            start = perf_counter()
            for i in range(0, 32, b):
                # Match ember_candidates.factor's fixed damping for every expert.
                encoder.prepare_batch(gram[i:i+b])
                blocks.append(encoder.encode_batch(weights[i:i+b]))
            elapsed = (perf_counter()-start)*1000
            return elapsed, np.concatenate(blocks)

        _, reference = trial(1)
        for b in sizes[1:]:
            np.testing.assert_array_equal(trial(b)[1], reference)
        times = {b: [] for b in sizes}
        for j in range(rounds):
            k = j % len(sizes)
            order = sizes[k:]+sizes[:k]
            for b in (order if j//len(sizes)%2 == 0 else order[::-1]):
                elapsed, result = trial(b)
                np.testing.assert_array_equal(result, reference)
                times[b].append(elapsed)
    return reference, dict(times_ms=times, median_ms={b: median(t) for b, t in times.items()},
                hip_vs_archive=parity(reference, archived),
                gram_sha256=sha256(gram.tobytes()).hexdigest(),
                weights_sha256=sha256(weights.tobytes()).hexdigest())


def check_vulkan(vk, gram, weights, table, reference, archived):
    device = init_device(GPU, dll=str(vk.resolve()))
    resident, host = [], []
    try:
        for g, w in zip(gram, weights, strict=True):
            factor = prepare_gram(g)
            parts = np.split(w, 2 if w.shape[1] == 1024 else 1)
            for dest, fn in ((resident, encode_resident), (host, encode)):
                dest.append(np.concatenate([fn(device, p, table, factor) for p in parts]))
    finally:
        device.close()
    return dict(resident_vs_hip=parity(np.stack(resident), reference),
                host_vs_archive=parity(np.stack(host), archived))


def run(dll, path, history, rounds, vk):
    if rounds < 10 or rounds % 10:
        raise ValueError("Use full cycles of ten rounds")
    table = levels()
    report = dict(dll_sha256=sha256(dll.read_bytes()).hexdigest(), rounds=rounds)
    for key, gram, weights, archived, counts, recipe in inputs(path, history, table):
        reference, report[key] = measure(dll, table, gram, weights, archived, rounds)
        if vk:
            report["vk_sha256"] = sha256(vk.read_bytes()).hexdigest()
            report[key].update(check_vulkan(vk, gram, weights, table, reference, archived))
        report.update(counts=counts.tolist(), archive_recipe=recipe)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--vk", type=Path)
    parser.add_argument("--history", type=Path, default=Path("build/ember-2b/ldlq01"))
    parser.add_argument("--rounds", type=int, default=20)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
