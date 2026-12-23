"""Run layer 1 down in fresh processes, with and without Vulkan activity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


def child(dll, vk):
    import numpy as np
    from compare import MODEL, GPU, load_weights, levels, digest, init_device
    from hip_encoder import HipEncoder
    from quant_amd.gguf_encoder import prepare_gram, encode
    from contextlib import ExitStack

    w = load_weights(MODEL, "down", 1)
    x = np.random.default_rng(2737).standard_normal((1024, 1536))
    gram = x.T @ x / len(x)
    table = levels()
    with ExitStack() as stack:
        if vk:
            device = init_device(GPU, dll=str(vk.resolve()))
            stack.callback(device.close)
        session = stack.enter_context(HipEncoder(dll, 1536, 1536, table))
        session.prepare_gram(gram)
        if vk:
            encode(device, w, table, prepare_gram(gram))
        first = digest(session.encode(w))
        repeat = digest(session.encode(w))
        session.prepare_gram(gram)
        return [first, repeat, digest(session.encode(w))]


def run(args):
    control = json.loads(Path("results/trellis-amd/smol-hip-other-layers.json").read_bytes())
    ref = next(c["resident"] for c in control["cases"] if c["layer"] == 1 and c["name"] == "down")
    results = []
    for i in range(args.runs):
        cmd = [sys.executable, "-B", __file__, str(args.dll), "--child"]
        if args.vulkan and i % 2:
            cmd.extend(["--vulkan", str(args.vulkan)])
        start = time.perf_counter()
        output = subprocess.check_output(cmd, timeout=90)
        values = json.loads(output)
        results.append(dict(interleaved="--vulkan" in cmd, seconds=time.perf_counter()-start,
                            hashes=values, passed=values == [ref]*3))
    return dict(dll=sha256(args.dll.read_bytes()).hexdigest(), expected=ref,
                passed=sum(r["passed"] for r in results), runs=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dll", type=Path)
    p.add_argument("--vulkan", type=Path)
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        print(json.dumps(child(args.dll, args.vulkan)))
    else:
        if args.runs < 1:
            p.error("Expected positive run count")
        report = run(args)
        print(json.dumps(report, indent=2))
        sys.exit(report["passed"] != args.runs)
