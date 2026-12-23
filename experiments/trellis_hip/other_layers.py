"""Spot-check previously unused SmolLM2 projections with new synthetic Grams."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import numpy as np
from compare import GPU, MODEL, REV, digest, parity
from hip_encoder import HipEncoder
from qwen3_trellis import init_device, levels
from quant_amd.gguf_encoder import prepare_gram, encode, encode_resident
from smol_ldlq_bench import load_weights


def check(hip, vk):
    table = levels()
    report = dict(revision=REV, hip_sha256=digest(np.frombuffer(hip.read_bytes(), "u1")), cases=[])
    with ExitStack() as stack:
        device = init_device(GPU, dll=str(vk.resolve()))
        stack.callback(device.close)
        for width, names in [(576, ("gate", "up")), (1536, ("down",))]:
            session = stack.enter_context(HipEncoder(hip, width, 1536, table))
            for layer in (1, 14, 29):
                seed = 1200 + layer + width
                x = np.random.default_rng(seed).standard_normal((1024, width))
                gram = x.T @ x / len(x)
                session.prepare_gram(gram)
                factor = prepare_gram(gram)
                for name in names:
                    w = load_weights(MODEL, name, layer)
                    ref = encode(device, w, table, factor)
                    got = session.encode(w)
                    resident = encode_resident(device, w, table, factor)
                    variants = {}
                    for trial in range(100):
                        if trial:
                            if trial % 2:
                                session.prepare_gram(gram)
                            got = session.encode(w)
                        key = digest(got)
                        if key not in variants:
                            variants[key] = dict(vulkan=parity(got, resident),
                                                 host=parity(got, ref), count=0)
                        variants[key]["count"] += 1
                    report["cases"].append(dict(layer=layer, name=name, seed=seed,
                                                expected=digest(ref), resident=digest(resident),
                                                variants=list(variants.values())))
    return report


if __name__ == "__main__":
    report = check(*map(Path, sys.argv[1:]))
    print(json.dumps(report, indent=2))
    if any(v["host"]["changed_blocks"] or v["vulkan"]["changed_blocks"]
           for c in report["cases"] for v in c["variants"]):
        raise SystemExit(1)
