"""Experimental Qwen4 U2 encoders. Use a fresh output directory for each run."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from codec import encode, unpack
from hip_cli import run_and_exit
from pack import digest, materialize, official, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trellis_hip"))
from qwen_bf16_encode import bf16, read_capture, routed_rows
from qwen_bf16_shards import layer_weights, load_inventory
from qwen_h64 import hidden


def record(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def draft(args):
    from qwen4_mtp_encode import checkpoint, routes

    source, _, _, inputs = checkpoint(args.caldera, args.source)

    def tensor(name):
        p, offset, dtype, shape, _ = source.t["mtp.layers.0.mlp." + name]
        assert dtype == "BF16"
        return np.memmap(p, mode="r", dtype="<u2", offset=offset, shape=tuple(shape))

    gu = tensor("experts.gate_up_proj")
    down = tensor("experts.down_proj")
    x, rows, counts = routes(args.trace, tensor("gate.weight"))
    output = args.out / "mtp-u2.bin"
    tmp = output.with_suffix(".partial")
    with tmp.open("xb") as f:
        for i in range(256):
            train = bf16(x[rows[i]])
            g = bf16(gu[i])
            h = hidden(train, g[:512], g[512:])
            for a, w in [(train, g), (h, bf16(down[i]))]:
                q, labels, scales = encode(w, a)
                if not (np.isfinite(q).all() and np.isfinite(scales).all() and (scales > 0).all()):
                    raise ValueError(f"Bad MTP output for expert {i}")
                raw = labels.tobytes() + scales.tobytes()
                assert np.array_equal(unpack(raw, *w.shape), q)
                f.write(raw)
            assert f.tell() == (i + 1) * 884736
            print("MTP expert", i, flush=True)
    tmp.rename(output)
    record(
        output.with_suffix(".json"),
        dict(
            sha256=digest(output),
            fit=digest(args.trace),
            revision=inputs["revision"],
            counts=counts.tolist(),
            library=digest(HERE / "blocks.dll"),
        ),
    )


def trunk(args):
    import torch
    from vertical import Encoder, input_tensor, make

    if args.control and digest(args.control) != official:
        raise ValueError("The base pack must be the pinned 2.25 MTP rebuild")
    inv = load_inventory(args.source, args.inventory)
    identity = {
        name: digest(HERE / name)
        for name in (
            "vertical.dll",
            "vertical.hip",
            "vertical.py",
            "codec.py",
            "solver_gpu.py",
            "encode.py",
        )
    }
    identity["inventory"] = digest(args.inventory)
    with torch.inference_mode():
        op = Encoder()
        try:
            for layer in range(40) if args.layer is None else [args.layer]:
                x, ids, meta = read_capture(args.capture, inv, layer)
                inp, rows = input_tensor(x), routed_rows(ids)
                gu, down, _ = layer_weights(args.source, inv, layer)
                for first in (0, 128):
                    sl = slice(first, first + 128)
                    op.extra = []
                    raw = make(op, gu[sl], down[sl], rows[sl], inp)
                    assert raw.shape == (128, 3, 294912) and raw.dtype == np.uint8
                    path = args.out / f"{layer:02}-{first:03}.bin"
                    with path.open("xb") as f:
                        f.write(raw)
                    assert digest(path) == sha(raw)
                    record(
                        path.with_suffix(".json"),
                        dict(
                            layer=layer,
                            first=first,
                            count=128,
                            meta=meta,
                            identity=identity,
                            results=op.extra,
                            sha256=sha(raw),
                        ),
                    )
                    print(path.name, sha(raw), flush=True)
                del inp
                torch.cuda.empty_cache()
        finally:
            op.close()
    if args.control:
        result = materialize(args.control, args.out, args.out / "Pumita-2.25-U2.basalt", identity)
        record(args.out / "pack.json", result)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so numerical checks are enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for name, run, paths in (
        ("mtp", draft, ["caldera", "trace"]),
        ("trunk", trunk, ["inventory", "capture"]),
    ):
        p = modes.add_parser(name)
        p.set_defaults(run=run)
        for arg in ["source", "out", *paths]:
            p.add_argument("--" + arg, type=Path, required=True)
        if name == "trunk":
            opt = p.add_mutually_exclusive_group()
            opt.add_argument("--layer", type=int, choices=range(40))
            opt.add_argument(
                "--control", type=Path, help="Build a complete pack from the 2.25 control"
            )
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.run is trunk:
        run_and_exit(trunk, args)
    args.run(args)


if __name__ == "__main__":
    main()
