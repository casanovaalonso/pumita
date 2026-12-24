"""Layer 3 only. BF16 expert weights with frozen Q4_K_M input captures."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from time import perf_counter

import numpy as np
from qwen_three import (ROOT, BASE, BATCH, TABLE, TRAIN, FRESH, N, WIDTH, MID, SIZE,
                        encode, open_encoders, check_repeat, moment, hidden, routing,
                        decode, metrics, accumulate, decoder_path, verify, digest)

SHARD = "9f0e53b093e383e5094d78776288912ddd6f22cb455ae11911167e207d6f6561"
HEADER = "e4a5e833d00a5ab76a8179b61ea30707bae0999deb68bd9b3a9ca4d1a17d2700"
LEVELS = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"


def bf16(x):
    return (x.astype("<u4") << 16).view("<f4")


def weights(path):
    verify(digest(path) == SHARD, "Expected the original BF16 shard 13")
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offset = f.tell()

    def tensor(name, shape):
        meta = header["model.language_model.layers.3.mlp.experts." + name]
        lo, hi = meta["data_offsets"]
        verify(meta["dtype"] == "BF16" and tuple(meta["shape"]) == shape
               and hi - lo == 2 * np.prod(shape), "Wrong expert geometry")
        return np.memmap(path, mode="r", offset=offset+lo, shape=shape, dtype="<u2")

    return tensor("gate_up_proj", (N, 2*MID, WIDTH)), tensor("down_proj", (N, WIDTH, MID))


def router(path):
    # The dense sections precede the large embedding and expert sections.
    with path.open("rb") as f:
        h = f.read(65536)
        verify(sha256(h).hexdigest() == HEADER, "Wrong STQ header")
        sections = {k.rstrip(b"\0").decode(): (offset, size, checksum)
                    for k, offset, size, checksum in (
                        struct.unpack_from("<64sQQ32s", h, 64+i*128)
                        for i in range(struct.unpack_from("<I", h, 12)[0]))}

        def read(name):
            start, size, checksum = sections[name]
            f.seek(start)
            data = f.read(size)
            verify(sha256(data).digest() == checksum, "Incomplete or invalid " + name)
            return data

        row, = [line.split() for line in read("dense.index").decode().splitlines()
                if line.startswith("blk.3.ffn_gate_inp.weight ")]
        pos, size = map(int, row[3:5])
        verify(row[2] == "4" and size == N*WIDTH*2, "Wrong router type")
        return bf16(np.frombuffer(read("dense"), "<u2", count=N*WIDTH, offset=pos).reshape(N, WIDTH))


def captures(path):
    r = router(path)
    ref = json.loads((ROOT/"results/trellis-amd/qwen4-three-layers.json").read_bytes())["layers"][0]
    x = np.fromfile(ROOT/"build/q4-trace/3.f32", "<f4", count=TRAIN*WIDTH).reshape(TRAIN, WIDTH)
    y = np.fromfile(BASE/"fresh/3.f32", "<f4").reshape(FRESH, WIDTH)
    i, _ = routing(x, r)
    j, p = routing(y, r)
    fingerprints = {key+"_sha256": sha256(a).hexdigest() for key, a in (
        ("router", r), ("train", x), ("evaluation", y),
        ("train_routes", i.astype("<u2")), ("dev_routes", j.astype("<u2")), ("dev_prob", p))}
    for key, val in fingerprints.items():
        verify(val == ref[key], "Unexpected " + key)
    verify(np.all(np.bincount(i.ravel(), minlength=N)), "Missing calibration routes")
    return x, i, y, j, p, fingerprints


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def probe_inputs(x, ids, y, j):
    # First held-out input per expert. Two experts have no evaluation routes.
    return np.stack([y[np.nonzero(j == e)[0][0]] if (j == e).any()
                     else x[np.nonzero(ids == e)[0][0]] for e in range(N)])


def quantize(args):
    verify(sha256(TABLE).hexdigest() == LEVELS, "Wrong codebook")
    gu, down = weights(args.shard)
    x, ids, y, j, _, hashes = captures(args.base)
    print("Verified BF16, dense router, captures and top-eight routes")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    probe_inputs(x, ids, y, j).tofile(out/"inputs.f32")
    j.astype("<i4").tofile(out/"routes.i32")
    bank = np.empty((N, 3, SIZE), "u1")
    counts = np.bincount(ids.ravel(), minlength=N)
    costs = np.zeros(2)
    start = perf_counter()
    with ExitStack() as stack:
        sessions, dll = open_encoders(stack, args.encoder, 3, circular=True)
        for offset in range(0, N, BATCH):
            group = slice(offset, offset+BATCH)
            w, d = bf16(gu[group]), bf16(down[group])
            g = np.empty((BATCH, WIDTH, WIDTH), "f")
            h = np.empty((BATCH, MID, MID), "f")
            for k in range(BATCH):
                a = x[np.nonzero(ids == offset+k)[0]]
                g[k] = moment(a)
                h[k] = moment(hidden(a, w[k,:MID], w[k,MID:]))
            for s, weight, gram, cols in ((sessions[0], w, g, slice(0,2)),
                                          (sessions[1], d, h, slice(2,3))):
                def run():
                    return encode(s, weight, gram, counts[group], device_adaptive=True)
                payload, cost = run()
                costs += cost
                if offset == 0:
                    check_repeat(payload, run()[0])
                bank[group, cols] = payload
            print("Encoded", offset+BATCH, round(perf_counter()-start, 2))
    elapsed = perf_counter()-start
    bank.tofile(out/"layer-03.bin")
    write_json(out/"manifest.json", dict(format="trellis-h64-circular-v1", table_sha256=LEVELS,
               base_header_sha256=HEADER, layers={"3": sha256(bank).hexdigest()}))
    write_json(out/"run.json", dict(shard_sha256=SHARD, encoder_sha256=dll, layer=3,
               source="BF16", captures="Q4_K_M", train=TRAIN, evaluation=FRESH,
               active_eval=len(np.unique(j)), calibration_counts=counts.tolist(),
               bank_bytes=bank.nbytes, seconds_with_moments_and_first_batch_repeat=elapsed,
               prepare_seconds=costs[0], encode_seconds=costs[1], **hashes))
    print("Bank", sha256(bank).hexdigest(), "HIP prepare/encode", costs)


def check_fixture(out, caldera):
    sys.path.insert(0, str(caldera.resolve()/"tools"/"convert"))
    import trellis_h64 as h
    expected = h.read_manifest(out, check_layer=3)["3"]
    verify(json.loads((out/"manifest.json").read_bytes())["base_header_sha256"] == HEADER,
           "Wrong STQ header fingerprint")
    verify(digest(out/"layer-03.bin") == expected, "Bank changed")
    verify((out/"layer.basalt").stat().st_size >= h.HEADER_BYTES, "Incomplete fixture")
    pack = h.ModelFile(str(out/"layer.basalt"))
    verify(set(pack.names()) == {"meta", "experts.layout", "experts"}
           and all(pack.verify(k) for k in pack.names()), "Invalid fixture sections")
    meta = json.loads(pack.read("meta"))
    verify(meta.get("fixture") is True and meta.get("source_layer") == 3
           and meta.get("format") == h.FORMAT and meta.get("source_sha256") == expected
           and meta.get("table_sha256") == LEVELS, "Wrong fixture provenance")
    verify(pack.read("experts.layout") == h.layout_text(layer_count=1)
           and sha256(pack.read("experts")).hexdigest() == expected, "Wrong packed expert bank")


def score(args):
    out = args.out
    check_fixture(out, args.caldera)
    gu, down = weights(args.shard)
    x, train_ids, test, ids, probs, hashes = captures(args.base)
    verify(sha256(TABLE).hexdigest() == LEVELS, "Wrong table")
    bank = np.memmap(out/"layer-03.bin", mode="r", dtype="u1").reshape(N, 3, SIZE)
    routes = np.memmap(out/"routed.f32", mode="r", dtype="<f4").reshape(FRESH, 8, WIDTH)
    verify(np.array_equal(ids, np.fromfile(out/"routes.i32", "<i4").reshape(ids.shape)), "Routes changed")
    probes = np.fromfile(out/"inputs.f32", "<f4").reshape(N, WIDTH)
    verify(np.array_equal(probes, probe_inputs(x, train_ids, test, ids)), "Probe inputs changed")
    actual = np.fromfile(out/"output.f32", "<f4").reshape(N, WIDTH)
    ref = np.zeros_like(test, dtype="d")
    candidate = np.zeros_like(ref)
    native = np.zeros_like(ref)
    worst = probe_max = sum_err = energy = 0.
    # Compare every route before weighting, including tiny router probabilities.
    for e in range(N):
        i, s = np.nonzero(ids == e)
        a = np.vstack([probes[e], test[i]]).astype("d")
        w, d = bf16(gu[e]).astype("d"), bf16(down[e]).astype("d")
        y = hidden(a, w[:MID], w[MID:]) @ d.T
        wq = decode(bank[e,:2], WIDTH, circular=True).astype("d")
        dq = decode(bank[e,2], MID, circular=True).astype("d")
        z = hidden(a, wq[:MID], wq[MID:]) @ dq.T
        hip = routes[i,s].astype("d")
        if len(i):
            verify(np.array_equal(hip[0], actual[e]), f"Inconsistent first route at expert {e}")
        diff = np.abs(hip-z[1:])
        pe = np.abs(z[0]-actual[e])
        verify(np.all(pe <= 2e-6 + 2e-6*np.abs(z[0])), f"Probe mismatch at expert {e}")
        verify(np.all(diff <= 2e-6 + 2e-6*np.abs(z[1:])), f"Route mismatch at expert {e}")
        worst = max(worst, diff.max(initial=0.))
        probe_max = max(probe_max, pe.max())
        sum_err += np.sum(diff**2)
        energy += np.sum(z[1:]**2)
        for total, values in ((ref, y[1:]), (candidate, z[1:]), (native, hip)):
            accumulate(total, i, probs[i,s], values)
        if e % 32 == 31:
            print("Checked", e+1, "worst", worst)
    result = dict(bf16_vs_hip=metrics(ref, native), bf16_vs_decoder=metrics(ref, candidate),
                  decoder_vs_hip=metrics(candidate, native), probe_max_abs=probe_max,
                  routes_max_abs=worst, routes_relative_l2=float(np.sqrt(sum_err/energy)),
                  decoder_sha256=digest(decoder_path()), captures=hashes, routes=int(ids.size),
                  sha256={k:digest(out/k) for k in ("layer.basalt", "inputs.f32", "output.f32",
                                                  "routes.i32", "routed.f32", "layer-03.bin")})
    verify(result["routes_relative_l2"] < 1e-5, "Excessive error in grouped decode")
    write_json(out/"quality.json", result)
    for k in ("bf16_vs_hip", "bf16_vs_decoder", "decoder_vs_hip"):
        print(k, {key:v for key,v in result[k].items() if key != "windows"})
    print("Probe max", probe_max, "Route max", worst, "Route relative L2", result["routes_relative_l2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--caldera", type=Path, default=ROOT/"build/caldera-fork")
    parser.add_argument("--encoder", type=Path, default=BASE.parent/"qwen-quality/refined")
    parser.add_argument("--score", action="store_true", help="compare Caldera route dumps to BF16 and the serial decoder")
    args = parser.parse_args()
    (score if args.score else quantize)(args)
