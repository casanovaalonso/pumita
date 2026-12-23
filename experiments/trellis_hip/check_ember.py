"""Strict resident Vulkan parity and paired HIP timings for Ember block 1."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from compare_ember import inputs
from compare import GPU, parity
from hip_encoder import HipEncoder
from quant_amd.gguf_encoder import prepare_gram, encode_resident
from qwen3_trellis import init_device, levels
from trellis import decode, inverse


def row_error(raw, table, weights, gram):
    reconstructed = inverse(decode(raw.reshape(-1, 18), table)[2].reshape(1, -1))
    error = reconstructed[0] - weights
    return float(error @ gram @ error)


def measure(libs, gram, weights, table, rounds):
    n = weights.shape[-1]
    with ExitStack() as stack:
        workers = {key: stack.enter_context(HipEncoder(path, n, 1024, table, batch_size=32))
                   for key, path in libs.items()}

        def trial(worker):
            start = perf_counter()
            worker.prepare_batch(gram)
            mid = perf_counter()
            result = worker.encode_batch(weights)
            end = perf_counter()
            return result, [(mid-start)*1000, (end-mid)*1000, (end-start)*1000]

        ref = {key: trial(worker)[0] for key, worker in workers.items()}
        times = {key: [] for key in workers}
        for i in range(rounds):
            for key in (reversed(workers) if i % 2 else workers):
                result, elapsed = trial(workers[key])
                np.testing.assert_array_equal(result, ref[key])
                times[key].append(elapsed)
    return ref, dict(rounds_ms=times, median_ms={key: list(map(median, zip(*rows)))
                                                for key, rows in times.items()})


def run(dll, path, vk, baseline, history, rounds, original_vk):
    if rounds < 2 or rounds % 2:
        raise ValueError("Expected an even number of rounds")
    libs = {"candidate": dll}
    if baseline:
        libs["baseline"] = baseline
    table = levels()
    report = dict(timing_columns=["prepare", "encode", "total"],
                  binaries={key: sha256(p.read_bytes()).hexdigest()
                            for key, p in dict(libs, vulkan=vk).items()})
    for label, lib in (("resident", vk), ("original", original_vk)):
        if lib:
            report[label] = {p.name: sha256(p.read_bytes()).hexdigest() for p in
                             (lib, lib.parent/"trellis_encode.spv", lib.parent/"ldlq_step.spv")}
    for key, g, w, archived, _, recipe in inputs(path, history, table):
        outputs, case = measure(libs, g, w, table, rounds)
        def replay(lib):
            device = init_device(GPU, dll=str(lib.resolve()))
            try:
                return np.stack([encode_resident(device, wi, table, prepare_gram(gi))
                                 for wi, gi in zip(w, g, strict=True)])
            finally:
                device.close()

        resident = replay(vk)
        if original_vk:
            outputs["original_vk"] = replay(original_vk)
        case["weights_sha256"] = sha256(w.tobytes()).hexdigest()
        case["gram_sha256"] = sha256(g.tobytes()).hexdigest()
        case["resident_sha256"] = sha256(resident.tobytes()).hexdigest()
        case["vs_resident"] = {name: parity(out, resident) for name, out in outputs.items()}
        case["vs_archive"] = parity(outputs["candidate"], archived)
        changed = np.logical_or.reduce([out != resident for out in outputs.values()])
        case["changed_rows"] = []
        for e, row in np.argwhere(changed.any(axis=2)):
            blocks = np.flatnonzero(changed[e, row].reshape(-1, 18).any(axis=1))
            losses = {name: row_error(a[e, row], table, w[e, row], g[e])
                      for name, a in dict(outputs, resident=resident, archive=archived).items()}
            case["changed_rows"].append(dict(expert=int(e), row=int(row), blocks=blocks.tolist(),
                                             calibration_mse=losses))
        report[key] = case
        report["recipe"] = recipe
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dll", "path", "vk"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--original-vk", type=Path)
    parser.add_argument("--history", type=Path, default=Path("build/ember-2b/ldlq01"))
    parser.add_argument("--rounds", type=int, default=20)
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if any(stats["changed_blocks"] for key in ("first", "last")
           for name, stats in result[key]["vs_resident"].items() if name != "original_vk"):
        raise SystemExit(1)
