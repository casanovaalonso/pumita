"""Fixed-rate ablations on three isolated Qwen4 routed expert banks."""
import argparse
from contextlib import ExitStack
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter as clock

import gguf
import numpy as np
from down_target import compensate
from hip_encoder import HipEncoder
from local_gain import fit_expert, fit_mixture
from qwen_layer import (TRAIN, WIDTH, MID, N, SIZE, NAMES, routing, hidden, weights,
                        accumulate, errors, window_errors, levels, check_repeat)
from qwen_widths import digest, verify

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "build/trellis-hip/qwen-three"
TRAIN_HASH = {
    3: "5f99f27a4a2b12568494b7bbd75080ca10b9bf179a9333f5135496f2934eaa93",
    18: "0e5aeaf9e2d4f0adc16c4ff6da2410fcd79217c52701010ded3c21cc0d0fae09",
    33: "767212618de2ae6246ee5d4c6d39030251280b8f10843897d61e83b13a3bb509",
}
TABLE = np.ascontiguousarray(levels(), dtype="f")
BATCH = 16
FRESH = 48 * 256


def decoder_path():
    return Path(os.environ.get("QWEN_DECODE", BASE/"study_decode.dll")).resolve()


@lru_cache(maxsize=2)
def decoder(circular=False):
    lib = ct.CDLL(str(decoder_path()))
    fn = lib.decode_circular_bank if circular else lib.decode_bank
    fn.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_void_p)
    fn.restype = ct.c_int
    return fn


def decode(packed, width, *, circular=False):
    packed = np.ascontiguousarray(packed)
    if packed.dtype != np.uint8 or width not in (MID, WIDTH) or packed.size % (18*(width//64)):
        raise ValueError("Invalid packed rows")
    y = np.empty((packed.size//(18*(width//64)), width), "f")
    if decoder(circular)(packed.ctypes.data, TABLE.ctypes.data, len(y), width, y.ctypes.data):
        raise ValueError("Invalid scale")
    return y


def moment(x):
    return x.T @ x if len(x) else np.eye(x.shape[1], dtype="f")


def metrics(ref, candidate):
    windows = window_errors(ref, candidate)
    return dict(**errors(ref, candidate), windows=windows, mean_window=mean(windows))


def load_layer(opts, layer):
    path = opts.fresh / "manifest.json"
    verify(digest(path) == "3bd294b14111ef6e208c355f96ff188e92f3ebaf81ab051ea4edda58c17bf1e7",
           "Unexpected evaluation manifest")
    manifest = json.loads(path.read_bytes())
    for i, row in enumerate(manifest):
        verify(row["sha256"] == digest(opts.fresh/f"{i}.txt"), "Unexpected evaluation text")
    x = np.fromfile(opts.old/f"{layer}.f32", "<f4", count=TRAIN*WIDTH).reshape(TRAIN, WIDTH)
    verify(sha256(x).hexdigest() == TRAIN_HASH[layer], "Unexpected calibration input")
    test = np.fromfile(opts.fresh/f"{layer}.f32", "<f4").reshape(FRESH, WIDTH)
    verify(np.isfinite(test).all(), "Nonfinite fresh capture")
    prefix = f"blk.{layer}.ffn_"
    tensors = {t.name.removeprefix(prefix): t for t in gguf.GGUFReader(opts.model).tensors
               if t.name.startswith(prefix)}
    router = tensors["gate_inp.weight"].data
    banks = [tensors[name+"_exps.weight"] for name in NAMES]
    types = [t.tensor_type.name for t in banks]
    verify(types == ["Q4_K", "Q4_K", "Q6_K" if layer == 3 else "Q4_K"], "Wrong source types")
    verify(router.shape == (N, WIDTH) and router.dtype == np.float32, "Wrong router")
    ids, prob = routing(x, router)
    dev_ids, dev_prob = routing(test, router)
    counts = np.bincount(ids.ravel(), minlength=N)
    visits = np.bincount(dev_ids.ravel(), minlength=N)
    info = dict(layer=layer, model=opts.model.name, train=TRAIN, evaluation=FRESH,
                train_sha256=TRAIN_HASH[layer], evaluation_sha256=sha256(test).hexdigest(),
                manifest_sha256=digest(path), router_sha256=sha256(router).hexdigest(),
                train_routes_sha256=sha256(ids.astype("<u2")).hexdigest(),
                dev_routes_sha256=sha256(dev_ids.astype("<u2")).hexdigest(),
                dev_prob_sha256=sha256(dev_prob).hexdigest(), types=types,
                banks_sha256=[sha256(t.data).hexdigest() for t in banks],
                unseen=np.flatnonzero(counts == 0).tolist(), unseen_visits=int(visits[counts == 0].sum()),
                active_eval=int((visits > 0).sum()))
    return info, banks, (x, ids, prob), (test, dev_ids, dev_prob)


def projections(banks, group, train):
    x, ids, prob = train
    w = np.empty((BATCH, 2*MID, WIDTH), "f")
    d = np.empty((BATCH, WIDTH, MID), "f")
    gram = np.empty((BATCH, WIDTH, WIDTH), "f")
    raw = np.empty((BATCH, MID, MID), "f")
    samples, teacher, probs = [], [], []
    for j, e in enumerate(group):
        w[j,:MID], w[j,MID:], d[j] = weights(banks, e)
        i, s = np.nonzero(ids == e)
        a = x[i]
        h = hidden(a, w[j,:MID], w[j,MID:])
        gram[j], raw[j] = moment(a), moment(h)
        samples.append(a)
        teacher.append(h)
        probs.append(prob[i, s])
    return w, d, gram, raw, samples, teacher, probs


def correction(gate_up, d, samples, teacher):
    target = np.empty_like(d)
    raw = np.empty((len(d), MID, MID), "f")
    for j, a in enumerate(samples):
        if len(a):
            gu = decode(gate_up[j], WIDTH)
            h = hidden(a, gu[:MID], gu[MID:])
            target[j], raw[j] = compensate(d[j], teacher[j], h)
        else:
            target[j], raw[j] = d[j], np.eye(MID)
    return target, raw


def encode(session, w, gram, counts, refit=False, adaptive=False, device_adaptive=False,
           output_h128=False):
    start = clock()
    n = counts.clip(min=1)
    if adaptive:
        normalized = gram.astype("d") / n[:, None, None]
        session.prepare_batch((normalized + normalized.swapaxes(1,2)) * .5, samples=n)
    else:
        session.prepare_moments(gram, n, adaptive=device_adaptive)
    t = clock()
    packed = session.encode_batch(w, refit=refit, output_h128=output_h128)
    done = clock()
    return packed.reshape(BATCH, -1, SIZE), np.array([t-start, done-t])


def open_encoders(stack, directory, flag, *, circular=False):
    dll = directory / "trellis_tiled.dll"
    pair = [stack.enter_context(HipEncoder(dll, n, rows, TABLE, batch_size=BATCH, circular=circular))
            for n, rows in ((WIDTH, 2*MID), (MID, WIDTH))]
    lib = pair[0].lib
    verify(pair[0].search_mode == (2 if circular else 1) and
           getattr(lib, "trellis_ablation", lambda: 0)() == flag,
           f"Wrong HIP mode in {directory}")
    return pair, digest(dll)


def score(packed, dev, banks, *, unpack=None):
    x, ids, prob = dev
    reference = np.zeros_like(x, dtype="d")
    candidates = {name: np.zeros_like(reference) for name in packed}
    for e in range(N):
        i, s = np.nonzero(ids == e)
        if not len(i):
            continue
        a, p = x[i], prob[i,s]
        g, u, d = weights(banks, e)
        accumulate(reference, i, p, hidden(a, g, u) @ d.T)
        for name, payload in packed.items():
            if unpack is None:
                gu = decode(payload[e,:2], WIDTH)
                down = decode(payload[e,2], MID)
            else:
                gu, down = unpack(name, payload[e])
            accumulate(candidates[name], i, p, hidden(a, gu[:MID], gu[MID:]) @ down.T)
        if e % 64 == 63:
            print("Scored", e+1)
    report = {}
    for key, arr in candidates.items():
        m = metrics(reference, arr)
        m["sha256"] = sha256(packed[key]).hexdigest()
        m["bytes"] = packed[key].nbytes
        report[key] = m
        print(key, m["relative_l2"], m["mean_window"])
    energy = np.sum(reference.reshape(-1, WIDTH*256)**2, axis=1)
    return dict(reference_sha256=sha256(reference).hexdigest(),
                energy=(energy/energy.sum()).tolist(), variants=report)


EVAL_HASH = {
    3: "2e749927b983a954467fad0e6c571b7a36c3f97bde1c7cfc54f9b505cbc56f72",
    18: "646d8b0f0614e2b240ec24c5b43a3b8757ef3cba700826631395d880f9478f34",
    33: "b4e42da3c34ef3cbc71b3b163405e770cb091e6b86c1084e82600d26f0b618ea",
}


def run(opts, layer):
    path = opts.out / f"{opts.suite}-{layer}.json"
    verify(not path.exists(), "Use a fresh output directory")
    info, banks, train, dev = load_layer(opts, layer)
    verify(info["evaluation_sha256"] == EVAL_HASH[layer], "Unexpected fresh trace")
    print("Layer", layer, "unseen", info["unseen"], "types", info["types"])
    if opts.suite == "down":
        modes = {"reset": 0, "gain": 0, "down": 0}
    elif opts.suite == "search":
        modes = {"rank": 1, "refine": 2, "both": 3, "combined": 3, "student_gram": 3, "adaptive": 0}
    else:
        modes = {"device_adaptive": 0, "adaptive_rank": 1, "adaptive_both": 3}
    packed = {key: np.empty((N, 3, SIZE), "u1") for key in modes}
    if opts.suite == "search":
        packed["joint"] = np.empty_like(packed["combined"])
        info["accepted_joint"] = 0
    timings = {key: np.zeros(2) for key in modes}
    host = 0.
    extra = {}
    start = clock()
    with ExitStack() as stack:
        sessions, builds = {}, {}
        for mode in sorted(set(modes.values())):
            directory = [opts.reset, opts.base/"rank", opts.base/"refine", opts.base/"both"][mode]
            if opts.suite == "device":
                directory = opts.base / ("device-" + ("reset", "rank", "refine", "both")[mode])
            sessions[mode], builds[mode] = open_encoders(stack, directory, mode)
        for offset in range(0, N, BATCH):
            group = range(offset, offset+BATCH)
            tick = clock()
            w, d, gram, raw, samples, teacher, probs = projections(banks, group, train)
            counts = np.array(list(map(len, samples)))
            host += clock()-tick
            cache = {}
            student_gram = None
            for name, mode in modes.items():
                gu_enc, down_enc = sessions[mode]
                flags = dict(refit=name=="gain", adaptive=name=="adaptive", device_adaptive=opts.suite=="device")
                reuse = {"down": "reset", "combined": "both", "student_gram": "both"}.get(name)
                if reuse:
                    gu, first = cache[reuse]
                    if name == "student_gram":
                        verify(student_gram is not None, "Missing student Gram control")
                        target, h = d, student_gram
                    else:
                        tick = clock()
                        target, student_gram = correction(gu, d, samples, teacher)
                        h = student_gram
                        extra[name] = extra.get(name, 0.) + clock()-tick
                else:
                    gu, first = encode(gu_enc, w, gram, counts, **flags)
                    target, h = d, raw
                    if not offset:
                        check_repeat(gu, encode(gu_enc, w, gram, counts, **flags)[0])
                down, second = encode(down_enc, target, h, counts, **flags)
                if not offset:
                    check_repeat(down, encode(down_enc, target, h, counts, **flags)[0])
                cache[name] = gu, first
                timings[name] += first + second
                out = packed[name][offset:offset+BATCH]
                out[:,:2], out[:,2:] = gu, down
                if name == "gain":
                    ctrl = packed["reset"][offset:offset+BATCH]
                    check_repeat(ctrl.reshape(-1,18)[:,2:], out.reshape(-1,18)[:,2:])
            if opts.suite == "search":
                tick = clock()
                for j, e in enumerate(group):
                    target = teacher[j] @ d[j].T
                    packed["joint"][e], ok = fit_expert(packed["combined"][e], samples[j],
                                                        probs[j], target, decode)
                    info["accepted_joint"] += int(ok)
                extra["joint"] = extra.get("joint", 0.) + clock()-tick
            print("Encoded", offset+BATCH, round(clock()-start, 2))
    if opts.suite == "search":
        check_repeat(packed["combined"].reshape(-1,18)[:,2:], packed["joint"].reshape(-1,18)[:,2:])
        tick = clock()
        packed["mixture"], info["mixture_ratio"] = fit_mixture(packed["joint"], train, banks, decode)
        extra["mixture"] = clock()-tick
        print("Joint accepted", info["accepted_joint"], "mixture SSE ratio", info["mixture_ratio"])
    if layer == 33 and opts.suite == "down":
        previous = json.loads((ROOT/"results/trellis-amd/qwen4-layer33-viterbi.json").read_bytes())
        for name, prior in (("reset", "reset"), ("gain", "reset_gain")):
            verify(sha256(packed[name]).hexdigest() == previous["variants"][prior]["timing"]["sha256"],
                   "Layer 33 calibration control changed: "+name)
    info.update(hip={k: v.tolist() for k,v in timings.items()}, cpu_target=extra, unpack_moments=host,
                dll_sha256={k: builds[v] for k,v in modes.items()}, wall_encode=clock()-start)
    if opts.suite == "device":
        # Recompute the entire adaptive control. A matching payload makes a
        # second decode unnecessary, including on the unseen expert.
        adaptive = packed.pop("device_adaptive")
        info["device_control_sha256"] = sha256(adaptive).hexdigest()
    info["decoder_sha256"] = digest(decoder_path())
    info.update(score(packed, dev, banks))
    info["wall_including_score"] = clock()-start
    with path.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--old", type=Path, default=ROOT/"build/q4-trace")
    parser.add_argument("--fresh", type=Path, default=BASE/"fresh")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--reset", type=Path, default=BASE.parent/"fast-reset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", choices=list(TRAIN_HASH), default=[33,3,18])
    parser.add_argument("--suite", choices=["down", "search", "device"], required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for layer in args.layers:
        run(args, layer)
