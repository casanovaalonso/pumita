"""Three-way comparison using identical resident Vulkan feedback."""
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
from time import perf_counter as clock

import numpy as np
from hip_gram import HipGram
from quant_amd import gguf_encoder as cpu
from qwen3_trellis import init_device, levels
from smol_ldlq_bench import load_weights


def prior(gram):
    """Reproduce the previous full-matrix comparison on valid fixtures."""
    if not np.isfinite(gram).all() or not np.allclose(gram, gram.T, rtol=1e-5, atol=1e-12):
        raise ValueError("Invalid fixture")
    transformed = cpu._rotate(cpu._rotate(gram).T).T
    transformed.flat[::len(gram)+1] += cpu._ridge(transformed.diagonal(), 0.05)
    lower = np.linalg.cholesky(transformed)
    del transformed
    return cpu._pack_factor(lower)


def run(hip, vulkan):
    model = Path("data/agent_lab/hf/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/"
                 "12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors")
    matrices = {k: load_weights(model, k) for k in ("gate", "up", "down")}
    rng = np.random.default_rng(42)
    grams = {}
    for n in (576, 1536):
        x = rng.standard_normal((1024, n))
        grams[n] = x.T @ x / len(x)
    table = levels()
    report = {"numpy": np.__version__, "rounds_ms": [],
              "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__), hip, vulkan, Path(cpu.__file__))}}
    ref = {n: prior(g) for n, g in grams.items()}
    with ExitStack() as stack:
        device = init_device("AMD Radeon RX 9070 XT", dll=str(vulkan.resolve()))
        stack.callback(device.close)
        expected = {k: cpu.encode(device, w, table, ref[w.shape[1]])
                    for k, w in matrices.items()}
        report["packed_sha256"] = {k: sha256(v).hexdigest() for k, v in expected.items()}
        start = clock()
        sessions = {n: stack.enter_context(HipGram(hip, n)) for n in grams}
        report["hip_setup_ms"] = (clock()-start)*1000
        methods = {"prior": prior, "tiled": cpu.prepare_gram,
                   "hip": lambda g: sessions[len(g)].prepare_gram(g)}

        def trial(method):
            factors = {}
            start = clock()
            factors[576] = methods[method](grams[576])
            middle = clock()
            factors[1536] = methods[method](grams[1536])
            ready = clock()
            output = {k: cpu.encode_resident(device, w, table, factors[w.shape[1]])
                      for k, w in matrices.items()}
            stop = clock()
            for n, factor in factors.items():
                for field, a in vars(factor).items():
                    if a.tobytes() != getattr(ref[n], field).tobytes():
                        raise AssertionError((method, n, field))
            for k, v in output.items():
                np.testing.assert_array_equal(v, expected[k])
            return dict(width576=(middle-start)*1000, width1536=(ready-middle)*1000,
                        prepare=(ready-start)*1000, encode=(stop-ready)*1000,
                        total=(stop-start)*1000)

        report["warmup_ms"] = {m: trial(m) for m in methods}
        for order in list(permutations(methods))*2:
            report["rounds_ms"].append({m: trial(m) for m in order})
        report["median_ms"] = {
            m: {k: float(np.median([r[m][k] for r in report["rounds_ms"]]))
                for k in report["warmup_ms"][m]} for m in methods}
    return report


if __name__ == "__main__":
    print(json.dumps(run(*map(Path, sys.argv[1:])), indent=2))
