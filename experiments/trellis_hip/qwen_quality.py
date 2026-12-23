"""Isolated fixed-rate comparisons against the frozen adaptive ranking study."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter as clock
import numpy as np

from balance import balance
from input_basis import bridge, change_basis
from output_rotation import inverse
from quality_report import SUSHI_SHA, SUITES, check_sushi
from qwen_layer import decode_stq
from qwen_three import (BASE, ROOT, N, WIDTH, MID, SIZE, BATCH, TABLE, decoder, load_layer, projections,
                        encode, score, open_encoders, check_repeat, decode, decoder_path)
from qwen_widths import verify, digest
from three_report import SHARED, match, validate

CLOSED = ("circular", "refined")
MODES = SUITES["basis"] + CLOSED
REFERENCE = ROOT / "results/trellis-amd/qwen4-three-layers.json"


def verify_table(table):
    verify(sha256(table).hexdigest() ==
           "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f",
           "The FP32 reader table differs from the frozen study")


def restore(name, w):
    verify(name in MODES, "Unknown basis")
    if name in ("output", "dual"):
        w = inverse(w)
    return bridge(w) if name in ("input", "dual") else w


def unpack(name, block):
    def read(data, width):
        return restore(name, decode(data, width, circular=name in CLOSED))
    return read(block[:2], WIDTH), read(block[2:], MID)


def unpack_pair(name, block):
    verify(name == "pair1" and block.shape == (3, SIZE+2*(WIDTH+MID)) and
           block.dtype == np.uint8, "Missing PAIR1 side vectors")
    gu = np.concatenate([decode_stq(b, (MID, WIDTH)) for b in block[:2]])
    return gu, decode_stq(block[2], (WIDTH, MID))


def rescore_pair(opts):
    """CPU only. Reuse the pinned layer-33 pack with the new reference capture."""
    verify(opts.pair is not None and digest(opts.pair) == SUSHI_SHA, "Unexpected PAIR1 pack")
    packed = np.memmap(opts.pair, mode="r", dtype="u1").reshape(N, 3, SIZE+2*(WIDTH+MID))
    info, banks, _, dev = load_layer(opts, 33)
    stats = score({"pair1": packed}, dev, banks, unpack=unpack_pair)
    info.update(stats["variants"]["pair1"], reference_sha256=stats["reference_sha256"])
    ref = json.loads(REFERENCE.read_bytes())["layers"][2]
    check_sushi(info, ref)
    with (opts.out/"sushi-33-fresh.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)


def run(opts, layer):
    path = opts.out / f"{opts.suite}-{layer}.json"
    verify(not path.exists(), "Use a fresh output directory")
    ref = next(x for x in json.loads(REFERENCE.read_bytes())["layers"] if x["layer"] == layer)
    info, banks, train, dev = load_layer(opts, layer)
    for k in SHARED:
        if k in info:
            verify(info[k] == ref[k], "Changed input " + k)
    circular = opts.suite in CLOSED
    modes = SUITES[opts.suite]
    packed = {key: np.empty((N, 3, SIZE), "u1") for key in modes}
    timings = {key: np.zeros(2) for key in modes}
    extra = {key: 0. for key in modes}
    start = clock()
    host = 0.
    with ExitStack() as stack:
        flag = 3 if opts.suite == "refined" else 1
        sessions, dll = open_encoders(stack, opts.encoder, flag, circular=circular)
        for offset in range(0, N, BATCH):
            group = range(offset, offset+BATCH)
            tick = clock()
            w, d, gram, raw, samples, _, _ = projections(banks, group, train)
            counts = np.array(list(map(len, samples)))
            host += clock()-tick
            for name in modes:
                tick = clock()
                gu, down, g, h = w, d, gram, raw
                if name in ("input", "dual"):
                    gu, g = change_basis(w, gram)
                    down, h = change_basis(d, raw)
                elif name == "balance":
                    gu, down, h = balance(w, d, raw)
                    # Preserve the identity prior in the absence of observations.
                    h[counts == 0] = raw[counts == 0]
                extra[name] += clock()-tick
                for session, matrix, moment, cols in (
                        (sessions[0], gu, g, slice(0,2)), (sessions[1], down, h, slice(2,3))):
                    flags = dict(device_adaptive=True, output_h128=name in ("output","dual"))
                    result, times = encode(session, matrix, moment, counts, **flags)
                    if offset == 0:
                        check_repeat(result, encode(session, matrix, moment, counts, **flags)[0])
                    packed[name][offset:offset+BATCH,cols] = result
                    timings[name] += times
            print("Encoded", layer, offset + BATCH, round(clock()-start, 2))
    info.update(hip={k: v.tolist() for k,v in timings.items()}, cpu_transform=extra,
                unpack_moments=host, dll_sha256=dll, decoder_sha256=digest(decoder_path()))
    info.update(score(packed, dev, banks, unpack=unpack))
    match(info, ref)
    for variant in info["variants"].values():
        validate(variant, info["energy"])
    with path.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--old", type=Path, default=ROOT/"build/q4-trace")
    p.add_argument("--fresh", type=Path, default=BASE/"fresh")
    p.add_argument("--encoder", type=Path)
    p.add_argument("--pair", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", choices=[*SUITES, "pair1"], required=True)
    p.add_argument("--layers", type=int, nargs="+", choices=[3,18,33])
    args = p.parse_args()
    if args.suite == "pair1":
        if not args.pair or args.layers or args.encoder:
            p.error("PAIR1 needs --pair and only supports the archived layer 33")
        args.out.mkdir(exist_ok=True, parents=True)
        rescore_pair(args)
        raise SystemExit(0)
    if not args.encoder or args.pair:
        p.error("The Trellis suites require --encoder without --pair")
    verify_table(TABLE)
    # Resolve the selected ABI before opening the model or allocating HIP memory.
    try:
        decoder(args.suite in CLOSED)
    except (AttributeError, OSError) as exc:
        p.error(f"Set QWEN_DECODE to the matching study_decode.dll ({exc})")
    args.out.mkdir(exist_ok=True, parents=True)
    for layer in args.layers or (33,3,18):
        run(args, layer)
