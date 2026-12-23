"""Isolated routed MoE benchmark for the Qwen4 35B layer-33 capture."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter as clock

import gguf
import numpy as np
from hip_encoder import HipEncoder
from qwen3_trellis import levels
import trellis

TRAIN, TEST, WIDTH, MID, N = 16384, 6144, 2048, 512, 256
NAMES = ("gate", "up", "down")
SIZE = WIDTH * MID * 18 // 64
TRACE_SHA = "bf782387904082c6fbb7f63c3b8aacecf6f534cad10c2fa7a149a1054d0b033f"


def routing(x, router, k=8):
    logits = x @ router.T
    ids = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    z = np.take_along_axis(logits, ids, axis=1)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return ids, p / p.sum(axis=1, keepdims=True)


def hidden(x, gate, up):
    v = x @ gate.T
    return (v / (1 + np.exp(-np.clip(v, -80, 80)))) * (x @ up.T)


def accumulate(out, indices, probs, y):
    out[indices] += probs[:, None] * y


def errors(ref, cand):
    a, b = ref.astype("d").ravel(), cand.astype("d").ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (np.isfinite(na + nb) and na > 0 and nb > 0):
        raise ValueError("Invalid output")
    return dict(relative_l2=float(np.linalg.norm(a - b) / na), cosine=float(a @ b / (na * nb)))


def check_repeat(a, b):
    if not np.array_equal(a, b):
        raise ValueError(f"{np.count_nonzero(a != b)} mismatched bytes")


def window_errors(ref, cand):
    windows = len(ref) // 256
    return [errors(a, b)["relative_l2"] for a, b in zip(np.split(ref, windows), np.split(cand, windows))]


def inputs(opts):
    x = np.fromfile(opts.trace, "<f4").reshape(TRAIN + TEST, WIDTH)
    if sha256(x).hexdigest() != TRACE_SHA:
        raise ValueError("Unexpected layer-33 capture")
    q = gguf.GGUFReader(opts.model)
    t = {a.name: a for a in q.tensors if a.name.startswith("blk.33.")}
    router = t["blk.33.ffn_gate_inp.weight"].data
    if router.shape != (N, WIDTH) or router.dtype != np.float32:
        raise ValueError("Expected 256 FP32 router rows")
    ids, p = routing(x, router)
    banks = [t[f"blk.33.ffn_{name}_exps.weight"] for name in NAMES]
    if any(b.tensor_type != gguf.GGMLQuantizationType.Q4_K or tuple(b.shape) != shape
           for b, shape in zip(banks, [(WIDTH, MID, N)] * 2 + [(MID, WIDTH, N)])):
        raise ValueError("Expected Q4_K experts")
    counts = np.bincount(ids[:TRAIN].ravel(), minlength=N)
    visits = np.bincount(ids[TRAIN:].ravel(), minlength=N)
    if len(counts) != N or counts.min() < 1:
        raise ValueError("Missing calibration data")
    one = int(np.argmin(abs(counts - np.median(counts))))
    if not visits[one]:
        raise ValueError("No test visits to the median expert")
    print("Representative", one, counts[one], visits[one], "test routes", ids[TRAIN])
    return x, ids, p, banks, counts, visits, one


def weights(banks, e):
    return [gguf.quants.dequantize(t.data[e], t.tensor_type) for t in banks]


def moments(x, ids, e, w):
    sel = np.nonzero(ids[:TRAIN] == e)[0]
    a = x[sel]
    h = hidden(a, *w[:2])
    return a.T @ a, h.T @ h


def export(opts, data):
    x, ids, _, banks, counts, visits, one = data
    path = opts.out / "one"
    path.mkdir(exist_ok=True)
    w = weights(banks, one)
    g, d = moments(x, ids, one, w)
    for name, a in zip(NAMES, w):
        a.tofile(path / (name + ".bin"))
    for name, a in zip(("input", "hidden"), (g, d)):
        (a / np.float32(counts[one])).tofile(path / (name + ".bin"))
    import stq
    with (opts.out / "sushi_lut.bin").open("wb") as f:
        stq.pair_decode(np.arange(65536, dtype="u4"), 36).view("<f2").astype("<f4").tofile(f)
        stq.tensor_core_perm().astype("<u4").tofile(f)
    print("Export complete", one)


def prepare_group(data, group):
    x, ids, _, banks, _, _, _ = data
    batch = len(group)
    w = [np.empty((batch, m, n), "f") for m, n in ((2 * MID, WIDTH), (WIDTH, MID))]
    gram = [np.empty((batch, n, n), "f") for n in (WIDTH, MID)]
    for j, e in enumerate(group):
        raw = weights(banks, e)
        w[0][j, :MID], w[0][j, MID:], w[1][j] = raw
        gram[0][j], gram[1][j] = moments(x, ids, e, raw)
    return w, gram


def validate_destination(path, control, in_memory):
    binary = path.with_suffix(".bin")
    if in_memory and binary.exists():
        raise ValueError("Existing payload would be stale. Use a fresh output directory.")
    if control:
        for dst in (binary, path.with_suffix(".json"), path.with_name(path.name + "-quality.json")):
            if dst.resolve() == control.resolve() or (dst.exists() and dst.samefile(control)):
                raise ValueError("Output would overwrite the control")


def read_payload(path):
    report = json.loads(path.with_suffix(".json").read_bytes())
    packed = np.fromfile(path.with_suffix(".bin"), "u1")
    if sha256(packed).hexdigest() != report["sha256"]:
        raise ValueError("Stale payload or wrong timing report")
    return packed


def encode(opts, data, selected, path):
    x, ids, _, banks, counts, _, one = data
    batch = min(16, len(selected))
    validate_destination(path, opts.control, opts.in_memory)
    packed = np.empty((len(selected), 3, SIZE), "u1")
    elapsed = np.zeros((opts.repeats, 2, 2))
    host = 0.
    with ExitStack() as stack:
        enc = [stack.enter_context(HipEncoder(opts.dll.resolve(), n, m, levels(), batch_size=batch,
                                             circular=opts.search == "circular"))
               for n, m in ((WIDTH, 2 * MID), (MID, WIDTH))]
        if enc[0].search_mode != ("beam", "reset", "circular").index(opts.search):
            raise ValueError("DLL does not match the requested search")
        for start in range(0, len(selected), batch):
            tick = clock()
            group = selected[start:start + batch]
            w, gram = prepare_group(data, group)
            host += clock() - tick
            for r in range(-int(start == 0), opts.repeats):
                for i, session in enumerate(enc):
                    a = clock()
                    session.prepare_moments(gram[i], counts[group])
                    b = clock()
                    coded = session.encode_batch(w[i], output_h128=opts.output_h128, refit=opts.refit)
                    c = clock()
                    dst = packed[start:start + batch, (slice(0, 2) if i == 0 else slice(2, 3))]
                    if r >= 0:
                        elapsed[r, i] += (b-a, c-b)
                    if r > 0 or (r == 0 and start == 0):
                        check_repeat(dst, coded.reshape(dst.shape))
                    else:
                        dst[:] = coded.reshape(dst.shape)
            print("HIP", group[-1], elapsed.sum(axis=(1, 2)))
    report = dict(experts=selected, search=opts.search, refit=opts.refit, output_h128=opts.output_h128,
                  warm_batch=batch, seconds=elapsed.sum(axis=(1, 2)).tolist(),
                  prep_encode_seconds=elapsed.tolist(), unpack_moments_s=host, bytes=packed.nbytes,
                  sha256=sha256(packed).hexdigest(), dll_sha256=sha256(opts.dll.read_bytes()).hexdigest())
    if opts.control:
        original = np.memmap(opts.control, mode="r", dtype="u1").reshape(-1, 18)
        actual = packed.reshape(-1, 18)
        check_repeat(original[:, 2:], actual[:, 2:])
        report.update(control_sha256=sha256(original).hexdigest(),
                      changed_scales=int(np.count_nonzero(np.any(original[:, :2] != actual[:, :2], axis=1))))
    if not opts.in_memory:
        packed.tofile(path.with_suffix(".bin"))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return packed


def decode_circular(blocks, table):
    """Prepend the final five symbols so the first window wraps within its own row."""
    states, scales, decoded = trellis.decode(blocks, table)
    state = states[:, -1] & 1023
    for i in range(5):
        symbol = (blocks[:, 2+i//4] >> (2*(i%4))) & 3
        state = (state*4 + symbol) & 4095
        decoded[:, i] = table[state] * scales.view("<f2").astype("f")
    return decoded


def decode_our(payload, shape, circular=False):
    blocks = payload.reshape(-1, 18)
    y = decode_circular(blocks, levels()) if circular else trellis.decode(blocks, levels())[2]
    return trellis.inverse(y.reshape(shape)).astype("f")


def decode_stq(payload, shape):
    import stq
    m, n = shape
    raw = np.frombuffer(payload, "<u2")
    code = raw[:SIZE // 2].reshape(n // 16, m // 16, 36)
    it, ot = code.shape[:2]
    pair_major = code.reshape(it, ot // 2, 2, 36).transpose(1, 0, 2, 3).copy()
    check_repeat(code, stq.pair_major_to_pack(pair_major, it, ot, 36))
    side = raw[SIZE // 2:].view("<f2")
    if side.size != n + m:
        raise ValueError("Bad side vectors")
    return stq.weight(code, side[:n], side[n:], 36).T.astype("f")


def evaluate(opts, data, selected, packed, tag):
    x, ids, p, banks, counts, visits, _ = data
    ref = np.zeros((TEST, WIDTH), "d")
    candidate = np.zeros_like(ref)
    weight_sums = np.zeros((3, 2))
    for j, e in enumerate(selected):
        w = weights(banks, e)
        quant = [decode_our(a, b.shape, "-circular" in tag) if tag.startswith("our")
                 else decode_stq(a, b.shape) for a, b in zip(packed[j], w, strict=True)]
        if tag.endswith("-h128"):
            from output_rotation import inverse
            quant = [inverse(np.ascontiguousarray(q)) for q in quant]
        for k, (src, dst) in enumerate(zip(w, quant)):
            weight_sums[k] += np.sum((src - dst)**2, dtype="d"), np.sum(src**2, dtype="d")
        i, slot = np.nonzero(ids[TRAIN:] == e)
        if i.size:
            a = x[TRAIN:][i]
            for out, mats in ((ref, w), (candidate, quant)):
                y = hidden(a, *mats[:2]) @ mats[2].T
                accumulate(out, i, p[TRAIN + i, slot], y)
        if j % 32 == 0:
            print("Scored", j+1)
    report = dict(experts=selected, train_routes=int(counts[selected].sum()), test_routes=int(visits[selected].sum()),
                  active_test=int(np.count_nonzero(visits[selected])), trace_sha256=sha256(x).hexdigest(),
                  model=opts.model.name, model_bytes=opts.model.stat().st_size,
                  weights_relative_l2=np.sqrt(weight_sums[:, 0] / weight_sums[:, 1]).tolist(),
                  routed=errors(ref, candidate), sha256=sha256(packed).hexdigest(), bytes=packed.nbytes)
    if len(selected) == N:
        energy = np.sum(ref.reshape(TEST // 256, -1) ** 2, axis=1)
        report.update(window_relative_l2=window_errors(ref, candidate),
                      reference_energy_share=(energy / energy.sum()).tolist(),
                      reference_sha256=sha256(ref).hexdigest(),
                      routes_sha256=sha256(ids.astype("<u2")).hexdigest(),
                      bank_sha256=[sha256(t.data).hexdigest() for t in banks])
    print(tag, report["routed"], report["weights_relative_l2"])
    (opts.out / (tag + "-quality.json")).write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    for arg in ("model", "trace", "out", "dll", "caldera"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mode", choices=["export", "our", "score", "stq"], required=True)
    parser.add_argument("--one", action="store_true")
    parser.add_argument("--search", choices=["beam", "reset", "circular"], default="beam")
    parser.add_argument("--refit", action="store_true", help="Fit output-channel gains in HIP")
    parser.add_argument("--control", type=Path, help="Require byte-identical codes to this pre-refit payload")
    parser.add_argument("--in-memory", action="store_true", help="Save measurements without a binary payload")
    parser.add_argument("--output-h128", action="store_true", help="Experimental signed output transform")
    parser.add_argument("--repeats", type=int, default=3)
    opts = parser.parse_args()
    if opts.control and (not opts.refit or opts.mode != "our"):
        parser.error("Control verification requires --refit --mode our")
    if opts.refit and (opts.mode not in ("our", "score") or opts.output_h128):
        parser.error("Refit requires the original output basis")
    if opts.in_memory and opts.mode != "our":
        parser.error("In-memory mode requires an encode run")
    if opts.search != "beam" and (opts.mode not in ("our", "score") or opts.output_h128):
        parser.error("Use Viterbi only with standard input rotation in our/score modes")
    if opts.output_h128 and opts.mode not in ("our", "score"):
        parser.error("Output H128 applies only to our experimental payloads")
    if opts.repeats < 2:
        parser.error("Use two or more repeats")
    sys.path.insert(0, str(opts.caldera.resolve()))
    opts.out.mkdir(exist_ok=True, parents=True)
    data = inputs(opts)
    if opts.mode == "export":
        return export(opts, data)
    selected = [data[-1]] if opts.one else list(range(N))
    tag = ("stq" if opts.mode == "stq" else "our") + ("-one" if opts.one else "-layer")
    if opts.output_h128:
        tag += "-h128"
    if opts.search != "beam":
        tag += "-" + opts.search
    if opts.refit:
        tag += "-gain"
    if opts.mode == "our":
        packed = encode(opts, data, selected, opts.out / tag)
    else:
        width = SIZE + (2 * (WIDTH + MID) if opts.mode == "stq" else 0)
        path = opts.out / tag
        raw = read_payload(path) if opts.mode == "score" else np.fromfile(path.with_suffix(".bin"), "u1")
        packed = raw.reshape(len(selected), 3, width)
    evaluate(opts, data, selected, packed, tag)


if __name__ == "__main__":
    main()
