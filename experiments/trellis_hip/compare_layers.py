"""Compare schedules on three verified routed layers. No forward pass."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np
from ember_multi import ROOT, identity, load
from hip_resident import encode_layers, hashes, resident
from qwen3_trellis import levels


def checked(values, reference, key, block):
    if identity(values) != reference[str(block)][key]["inputs"]:
        raise ValueError(f"Different inputs at {block}/{key}")
    return values


def verify(output, factors, reference, key, first):
    for i in range(len(output)//32):
        sl = slice(i*32, (i+1)*32)
        expected = reference[str(first+i)][key]["reference"]
        if sha256(output[sl]).hexdigest() != expected[0]:
            raise ValueError(f"Packed mismatch at {first+i}/{key}")
        if factors is not None and list(hashes(output[sl], factors[sl])) != expected:
            raise ValueError(f"Factor mismatch at {first+i}/{key}")


def replay_layers(dll, key, reference, batch, streams):
    n = 1024 if key == "first" else 512
    windows = []
    def get(i):
        return checked(load(i+1, key), reference, key, i+1)
    for i, count, depth, result in encode_layers(dll, levels(), get, 3, 32, n, 1024,
                                                 batch, streams, snapshot=True):
        verify(*result, reference, key, i+1)
        windows.append((i, count, depth))
    return windows


def measure(key, reference, configs, rounds):
    layers = [checked(load(b, key), reference, key, b) for b in (1,2,3)]
    values = tuple(np.concatenate(a) for a in zip(*layers))
    del layers
    times, setup, runs = {}, {}, {}
    with ExitStack() as stack:
        banks = {}
        for name, (dll, batch, streams) in configs.items():
            if dll not in banks:
                banks[dll] = stack.enter_context(resident(dll, *values, levels()))
            start = clock()
            replay = stack.enter_context(banks[dll].schedule(batch, streams))
            setup[name] = (clock()-start)*1000
            verify(*replay(True), reference, key, 1)
            runs[name], times[name] = replay, []
        keys = list(runs)
        for i in range(rounds):
            pos = i % len(keys)
            order = keys[pos:]+keys[:pos]
            for name in order if i//len(keys)%2 == 0 else order[::-1]:
                start = clock()
                output = runs[name]()
                times[name].append((clock()-start)*1000)
                verify(output, None, reference, key, 1)
    return dict(setup_ms=setup, samples_ms=times,
                median_ms={name: median(t) for name, t in times.items()})


def benchmark(candidate=None, dll=ROOT/"multi/trellis_tiled.dll"):
    reference = json.loads(Path("results/trellis-amd/ember-multi.json").read_bytes())
    configs = {f"streams{s}": (dll,16,s) for s in range(1,5)}
    if candidate:
        configs = dict(previous=(dll,16,3), candidate=(candidate,16,3))
    report = dict(sha256={name: sha256(p.read_bytes()).hexdigest() for name,(p,_,_) in configs.items()},
                  schedules={name: [b,s] for name,(_,b,s) in configs.items()})
    for key in ("first", "last"):
        if not candidate:
            report[key+"_windows"] = replay_layers(dll, key, reference, 16, 4)
        report[key] = measure(key, reference, configs, 16)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--dll", type=Path, default=ROOT/"multi/trellis_tiled.dll")
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2, allow_nan=False))
