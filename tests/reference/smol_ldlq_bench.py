"""Compare two local encoder revisions on isolated BF16 projections."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from qwen3_trellis import init_device, levels
from quant_amd import gguf_encoder


def load_weights(path, name, layer=0):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        record = json.loads(f.read(size))[f"model.layers.{layer}.mlp.{name}_proj.weight"]
        assert record["dtype"] == "BF16"
        a, b = record["data_offsets"]
        f.seek(8 + size + a)
        raw = f.read(b - a)
    values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return values.reshape(record["shape"])


def measure(module, device, table, weights, grams, resident=False):
    encode = module.encode_resident if resident else module.encode
    times, outputs = {}, {}
    start = perf_counter_ns()
    factors = {k: module.prepare_gram(g) for k, g in grams.items()}
    last = perf_counter_ns()
    times["prepare"] = last - start
    for name, matrix in weights.items():
        outputs[name] = encode(device, matrix, table, factors[matrix.shape[1]])
        now = perf_counter_ns()
        times[name] = now - last
        last = now
    times["encode"] = last - start - times["prepare"]
    times["total"] = last - start
    return {k: v / 1e6 for k, v in times.items()}, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--gpu", default="AMD Radeon RX 9070 XT")
    parser.add_argument("--dll", type=Path, default=Path("build/nano_vulkan/Release/nano_vulkan.dll"))
    parser.add_argument("--model", type=Path, default=Path(
        "data/agent_lab/hf/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/"
        "12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors"))
    parser.add_argument("--resident", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    spec = importlib.util.spec_from_file_location("baseline", args.baseline)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    modules = {"baseline": old, "candidate": gguf_encoder}

    weights = {k: load_weights(args.model, k) for k in ("gate", "up", "down")}
    rng = np.random.default_rng(42)
    grams = {}
    for cols in sorted({w.shape[1] for w in weights.values()}):
        x = rng.standard_normal((1024, cols))
        grams[cols] = x.T @ x / len(x)
    table = levels()
    report = {"numpy": np.__version__, "gpu": args.gpu, "rounds_ms": [],
              "dll": hashlib.sha256(args.dll.read_bytes()).hexdigest()}
    report["resident"] = args.resident
    report["baseline_sha256"] = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
    device = init_device(args.gpu, dll=str(args.dll.resolve()))
    try:
        _, ref = measure(old, device, table, weights, grams)
        report["packed_sha256"] = {k: hashlib.sha256(v).hexdigest() for k,v in ref.items()}
        report["transfers"] = {}
        for i in range(args.rounds+1):
            times = {}
            for name in list(modules)[::1 if i%2 else -1]:
                inputs = (modules[name], device, table, weights, grams,
                          args.resident and name == "candidate")
                if i == 0:
                    with patch.object(device, "read", wraps=device.read) as read, \
                         patch.object(device, "send", wraps=device.send) as send, \
                         patch.object(device, "flush", wraps=device.flush) as flush:
                        _, got = measure(*inputs)
                        report["transfers"][name] = dict(
                            reads=read.call_count, sends=send.call_count, flushes=flush.call_count,
                            upload_bytes=sum(c.args[1] for c in send.call_args_list),
                            download_bytes=sum(4*c.args[1] for c in read.call_args_list))
                else:
                    times[name], got = measure(*inputs)
                for k, expected in ref.items():
                    np.testing.assert_array_equal(got[k], expected)
            if i:
                report["rounds_ms"].append(times)
    finally:
        device.close()
    report["median_ms"] = {
        m: {k: float(np.median([r[m][k] for r in report["rounds_ms"]])) for k in times[m]}
        for m in modules}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
