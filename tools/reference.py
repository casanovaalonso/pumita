"""CPU reference through the branch sum for layer 5 ShortcutMoE. Decode local experts, including controls 0 and 511, and record each stage in FP32 and approximate BF16 using arch.py rounding points. Inputs are synthetic and normalized. CUDA parity is unverified."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

RECORD_BYTES = 1582592
NUM_EXPERTS = 512
RECORD0_SHA256 = "0b0bac196432f6ddce11a0561708eae48f7c39682975b0fe1a37c70af4afb00e"
DIM, LATENT, HIDDEN = 3072, 768, 4096
TOP_K, ROUTED_SCALE, CLAMP, EPS = 10, 3.16, 16.0, 1e-5
SHARED_SEEDS = {"w1": 4189132692, "w2": 970585288}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _save_tensor(out_dir, rel, tensor):
    if not torch.isfinite(tensor).all():
        raise AssertionError(f"{out_dir}/{rel}: nonfinite value")
    path = Path(out_dir) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if tensor.dtype == torch.bfloat16:
        data = tensor.contiguous().view(torch.uint16).numpy().tobytes(order="C")
        dtype = "BF16"
    elif tensor.dtype == torch.float16:
        data = tensor.contiguous().numpy().tobytes(order="C")
        dtype = "F16"
    else:
        data = tensor.detach().to(torch.float32).contiguous().numpy().tobytes(order="C")
        dtype = "F32"
    path.write_bytes(data)
    return {"file": str(path.relative_to(out_dir)), "shape": list(tensor.shape),
            "dtype": dtype, "bytes": len(data), "sha256": _sha256(data)}


def _bf16_file(path, dtype, shape):
    """Read raw BF16/F16/F32 elements or U8 bytes."""
    raw = Path(path).read_bytes()
    if dtype == torch.bfloat16:
        return torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(shape).clone()
    if dtype == torch.float16:
        return torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(shape).clone()
    if dtype == torch.float32:
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).clone()
    if dtype == torch.uint8:
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).clone()
    raise ValueError(f"unsupported raw dtype: {dtype}")


def _rms_normalize(x):
    return x / x.float().square().mean().sqrt().clamp_min(1e-12)


def make_cases(shared_w1):
    """Normalize the six synthetic cases to unit RMS except for zero inputs."""
    cases = {}
    for seed in (42, 43, 44):
        g = torch.Generator().manual_seed(seed)
        cases[f"seed{seed}"] = {
            "shortcut": _rms_normalize(torch.randn(DIM, generator=g)),
            "shared_input": _rms_normalize(torch.randn(DIM, generator=g)),
            "note": f"randn normalized to unit RMS, generator {seed}"}
    cases["zeros"] = {"shortcut": torch.zeros(DIM), "shared_input": torch.zeros(DIM),
                      "note": "both inputs are zero"}
    s = torch.zeros(DIM); s[0] = 1.0
    sh = torch.zeros(DIM); sh[1234] = 1.0
    cases["impulse"] = {"shortcut": _rms_normalize(s), "shared_input": _rms_normalize(sh),
                        "note": "impulse: shortcut pos 0 amp 1, shared_input pos 1234 amp 1, then unit RMS"}
    # The largest row norm maximizes positive preactivation at unit RMS.
    shared_w1 = shared_w1.float()
    row = shared_w1.norm(dim=1).argmax().item()
    cases["saturation"] = {
        "shortcut": (1 - 2 * (torch.arange(DIM) % 2)).float(),
        "shared_input": _rms_normalize(shared_w1[row]),
        "note": (f"shortcut alternates +1 and -1 starting at index 0. shared_input "
                 f"contains row {row} of the shared FP32 W1 at unit RMS")}
    return cases


def _check_shared_saturation(preactivation):
    tanh = torch.tanh(preactivation.float() / CLAMP)
    threshold = 0.99
    count = (tanh >= threshold).sum().item()
    peak = tanh.max().item()
    if count == 0:
        raise AssertionError(f"saturation: peak tanh {peak:.6g}, threshold {threshold}")
    return {"threshold": threshold, "positive_saturated_count": count,
            "max_tanh": peak, "max_preactivation": preactivation.max().item()}


def verify_expert0(data_dir, codecs):
    """Run the tools/check_rtr2.py checks offline."""
    table = torch.load(Path(data_dir) / "codebooks.pt", map_location="cpu",
                       weights_only=True)["rtr2"].float()
    with open(Path(data_dir) / "experts_layer_05.bin", "rb") as f:
        data = f.read(RECORD_BYTES)
    if _sha256(data) != RECORD0_SHA256:
        raise ValueError("unexpected local record 0")
    records = torch.frombuffer(bytearray(data), dtype=torch.uint8)[None]
    parts = iter(codecs.batch_parts(records, 768, 4096, "rtr2"))
    torch.manual_seed(42)
    results = []
    for matrix in codecs.decode_batch(records, 768, 4096, "rtr2", table=table):
        n = matrix.shape[-1]
        x = torch.randn(1, n)
        expected = matrix[0] @ x[0]
        words = next(parts)[0].long() & 0xffffffff
        shifts = 2 * torch.arange(n - 1, -1, -1)
        i, s = shifts // 32, shifts % 32
        padded = torch.nn.functional.pad(words, (0, 1))
        indices = ((words[:, i] >> s) | (padded[:, i + 1] << (32 - s))) & 4095
        torch.testing.assert_close(indices, codecs.unpack_periodic_trellis_u32(words.int(), n, (2,)))
        actual = (table[indices] @ codecs.rotate(x)[0]) * next(parts)[0].float()
        err = ((expected - actual).norm() / expected.norm()).item()
        results.append({"n": int(n), "relative_l2": err})
        if not err < 1e-5:
            raise ArithmeticError(f"expert 0: excessive error {err}")
    return results


def _read_record(data_dir, expert_id):
    if not 0 <= expert_id < NUM_EXPERTS:
        raise ValueError(f"expert outside 0-{NUM_EXPERTS - 1}: {expert_id}")
    with open(Path(data_dir) / "experts_layer_05.bin", "rb") as f:
        f.seek(expert_id * RECORD_BYTES)
        data = f.read(RECORD_BYTES)
    if len(data) != RECORD_BYTES:
        raise ValueError(f"short record {expert_id}: {len(data)} bytes")
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)[None]


def _load_dense(data_dir, arch_dtype):
    def load(name, dtype, shape):
        return _bf16_file(Path(data_dir) / name, dtype, shape)
    return {
        "gate": load("layers.5.gate.weight", torch.bfloat16, [512, DIM]),
        "bias": load("layers.5.router_biases", torch.float32, [512]),
        "down": load("layers.5.routed_expert_down_proj.weight", torch.bfloat16, [LATENT, DIM]),
        "norm": load("layers.5.routed_expert_norm.weight", torch.bfloat16, [LATENT]),
        "up": load("layers.5.routed_expert_up_proj.weight", torch.bfloat16, [DIM, LATENT]),
    }


def _shared_matrices(data_dir, codecs, table, dtype):
    def decode(name_codes, name_scales, shape, seed):
        codes = _bf16_file(Path(data_dir) / name_codes, torch.uint8, shape)
        scales = _bf16_file(Path(data_dir) / name_scales, torch.float16, [shape[0]])
        return codecs.decode_dense_matrix(
            {"rate": "lm8", "shape": shape, "seed": seed, "codes": codes, "scales": scales},
            dtype=dtype, table=table)
    return (decode("layers.5.shared_experts.w1.weight.codes",
                   "layers.5.shared_experts.w1.weight.scales", [HIDDEN, DIM], SHARED_SEEDS["w1"]),
            decode("layers.5.shared_experts.w2.weight.codes",
                   "layers.5.shared_experts.w2.weight.scales", [DIM, HIDDEN], SHARED_SEEDS["w2"]))


def run_case(name, case, data_dir, arch, codecs, tables, weights, shared, precision, out_dir):
    dt = torch.float32 if precision == "fp32" else torch.bfloat16
    stage = {}
    def save(rel, t):
        stage[rel] = _save_tensor(out_dir, rel, t)
    shortcut = case["shortcut"].to(dt)
    shared_in = case["shared_input"].to(dt)
    save("inputs/shortcut", shortcut)
    save("inputs/shared_input", shared_in)
    # ---- routed branch
    logits = F.linear(shortcut.float(), weights["gate"].float())
    save("routed/logits", logits)
    ids, coef = arch.routing(logits, weights["bias"], TOP_K, ROUTED_SCALE)
    ids = ids.reshape(-1); coef = coef.reshape(-1)
    if ids.numel() != TOP_K or len(set(ids.tolist())) != TOP_K or not all(0 <= int(i) < NUM_EXPERTS for i in ids):
        raise AssertionError(f"{name}: invalid IDs {ids.tolist()}")
    if coef.numel() != TOP_K or not abs(float(coef.sum()) - ROUTED_SCALE) <= 1e-5:
        raise AssertionError(f"{name}: coefficient sum {float(coef.sum())}")
    stage["routed/ids"] = ids.tolist()
    save("routed/coefficients", coef.to(torch.float32))
    latent = F.linear(shortcut, weights["down"].to(dt))
    save("routed/latent", latent)
    outputs = []
    for pos, eid in enumerate(ids.tolist()):
        records = _read_record(data_dir, int(eid))
        gen = codecs.decode_batch(records, LATENT, HIDDEN, "rtr2",
                                  table=tables["rtr2"], dtype=dt)
        w1 = next(gen)[0]; w2 = next(gen)[0]
        h = F.linear(latent, w1)
        save(f"routed/experts/{pos:02d}_{int(eid)}/w1", h)
        act = arch.clamped_relu2(h, CLAMP, routed=True)
        save(f"routed/experts/{pos:02d}_{int(eid)}/activation", act)
        out_e = F.linear(act, w2)
        save(f"routed/experts/{pos:02d}_{int(eid)}/w2", out_e)
        outputs.append(out_e)
    # read controls 0 and 511 from the bank without mixing them
    for ctrl in (0, 511):
        _read_record(data_dir, ctrl)
    stacked = torch.stack(outputs)  # router order
    mixture = (stacked.float() * coef.float()[:, None]).sum(0).to(dt)
    save("routed/mixture", mixture)
    normed = arch.rms_norm(mixture, weights["norm"], EPS)
    save("routed/normed", normed)
    routed_out = F.linear(normed, weights["up"].to(dt))
    save("routed/output", routed_out)
    # ---- shared branch (shared_input only)
    w1s, w2s = shared
    h = F.linear(shared_in, w1s)
    save("shared/w1", h)
    act = arch.clamped_relu2(h, CLAMP, routed=False)
    save("shared/activation", act)
    shared_out = F.linear(act, w2s)
    save("shared/output", shared_out)
    # ---- FP32 sum before residuals
    total = routed_out.float() + shared_out.float()
    if name == "zeros" and (routed_out.any() or shared_out.any()):
        raise AssertionError("zero inputs require zero output from each branch before summation")
    save("sum", total)
    if not torch.isfinite(total).all():
        raise AssertionError(f"{name}: nonfinite sum")
    entry = {"case": name, "precision": precision, "note": case["note"], "stages": stage}
    if name == "saturation":
        entry["shared_saturation"] = _check_shared_saturation(h)
    return entry


def _stage_hashes(entry, prefix):
    return {k: v["sha256"] for k, v in entry["stages"].items()
            if k.startswith(prefix) and isinstance(v, dict)}


def check_branch_independence(data_dir, arch, codecs, tables, weights, cases,
                              shared, precision, base_entry):
    """Compare with the existing seed 42 reference."""
    import tempfile
    base, other = cases["seed42"], cases["seed43"]
    with tempfile.TemporaryDirectory() as td:
        def _run(label, case):
            return run_case(label, case, data_dir, arch, codecs, tables,
                            weights, shared, precision, Path(td) / label)
        shared_only = _run("shared_only", {"shortcut": base["shortcut"],
                                           "shared_input": other["shared_input"],
                                           "note": "only shared_input changes"})
        shortcut_only = _run("shortcut_only", {"shortcut": other["shortcut"],
                                               "shared_input": base["shared_input"],
                                               "note": "only shortcut changes"})
    assert _stage_hashes(base_entry, "routed/") == _stage_hashes(shared_only, "routed/"), \
        "changing shared_input affected the routed branch"
    assert base_entry["stages"]["routed/ids"] == shared_only["stages"]["routed/ids"]
    assert _stage_hashes(base_entry, "shared/") != _stage_hashes(shared_only, "shared/"), \
        "changing shared_input did not affect the shared branch"
    assert _stage_hashes(base_entry, "shared/") == _stage_hashes(shortcut_only, "shared/"), \
        "changing shortcut affected the shared branch"
    assert _stage_hashes(base_entry, "routed/") != _stage_hashes(shortcut_only, "routed/"), \
        "changing shortcut did not affect the routed branch"
    return {f"{precision}/seed42": "ok"}


def _validate_cases(root, index, hashes):
    expected = {f"{p}/{c}" for p in ("fp32", "bf16")
                for c in ("seed42", "seed43", "seed44", "zeros", "impulse", "saturation")}
    cases = index.get("cases", {})
    if set(cases) != expected:
        raise AssertionError(f"{root}: missing or extra cases {sorted(expected ^ set(cases))}")
    for key, entry in cases.items():
        stages = entry["stages"]
        ids = stages.get("routed/ids", [])
        if (len(ids) != TOP_K or len(set(ids)) != TOP_K
                or any(type(i) is not int or not 0 <= i < NUM_EXPERTS for i in ids)):
            raise AssertionError(f"{key}/routed/ids: {ids}")
        paths = {"inputs/shortcut", "inputs/shared_input", "routed/logits",
                 "routed/coefficients", "routed/latent", "routed/mixture",
                 "routed/normed", "routed/output", "shared/w1",
                 "shared/activation", "shared/output", "sum"}
        paths.update(f"routed/experts/{pos:02d}_{eid}/{op}"
                     for pos, eid in enumerate(ids) for op in ("w1", "activation", "w2"))
        if set(stages) != paths | {"routed/ids"}:
            raise AssertionError(f"{key}: stage mismatch {sorted((set(stages) - {'routed/ids'}) ^ paths)}")
        for rel in sorted(paths):
            meta = stages[rel]
            name = f"{key}/{rel}"
            if (Path(meta["file"]).as_posix() != rel or name not in hashes
                    or hashes[name] != meta["sha256"]
                    or (root / name).stat().st_size != meta["bytes"]):
                raise AssertionError(f"{root}: {name} missing or inconsistent with the index")


def compare_generations(dir_a, dir_b):
    """Compare two runs by relative name and SHA-256.

    Compare numeric files by digest and index.json by content,
    ignoring runtime paths (data_dir, lamq).
    """
    def hashes(root):
        root = Path(root)
        return {p.relative_to(root).as_posix(): _sha256(p.read_bytes())
                for p in sorted(root.rglob("*")) if p.is_file() and p != root / "index.json"}
    ha, hb = hashes(dir_a), hashes(dir_b)
    differing = sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))
    meta_diff = []
    try:
        ia = json.loads((Path(dir_a) / "index.json").read_text(encoding="utf-8"))
        ib = json.loads((Path(dir_b) / "index.json").read_text(encoding="utf-8"))
        _validate_cases(Path(dir_a), ia, ha)
        _validate_cases(Path(dir_b), ib, hb)
        for key in ("data_dir", "lamq"):
            ia.pop(key, None); ib.pop(key, None)
        if ia != ib:
            meta_diff.append("index.json (content excluding runtime paths)")
    except FileNotFoundError as exc:
        meta_diff.append(f"missing index.json: {exc}")
    report = {"ok": not differing and not meta_diff, "files": len(ha),
              "differing_files": differing, "metadata_differences": meta_diff}
    if not report["ok"]:
        raise AssertionError(f"run mismatch: {report}")
    return report


def generate(data_dir, lamq_root, out):
    sys.path.insert(0, str(lamq_root))
    from runtime_cuda.mistral5 import arch, codecs
    tables_all = torch.load(Path(data_dir) / "codebooks.pt", map_location="cpu", weights_only=True)
    tables = {"rtr2": tables_all["rtr2"].float(), "lm8": tables_all["lm8"].float()}
    expert0 = verify_expert0(data_dir, codecs)
    weights = _load_dense(data_dir, None)
    # load controls 0 and 511 once without mixing
    _read_record(data_dir, 0); _read_record(data_dir, 511)
    index = {"data_dir": str(data_dir), "lamq": str(lamq_root),
             "expert0": expert0, "cases": {}}
    for precision, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        shared = _shared_matrices(data_dir, codecs, tables["lm8"], dt)
        if precision == "fp32":
            cases = make_cases(shared[0])
        for name, case in cases.items():
            out_dir = Path(out) / precision / name
            entry = run_case(name, case, data_dir, arch, codecs, tables, weights,
                             shared, precision, out_dir)
            index["cases"][f"{precision}/{name}"] = entry
            print(precision, name, "ids=", entry["stages"].get("routed/ids"),
                  "sum finite")
            if name == "zeros" and not torch.allclose(
                    torch.frombuffer(bytearray((out_dir / "sum").read_bytes()), dtype=torch.float32),
                    torch.zeros(DIM)):
                raise AssertionError("zero inputs must sum to zero")
        index.setdefault("branch_independence", {}).update(check_branch_independence(
            data_dir, arch, codecs, tables, weights, cases, shared, precision,
            index["cases"][f"{precision}/seed42"]))
    (Path(out) / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/l5")
    ap.add_argument("--lamq", default=os.environ.get(
        "LAMQ_AUDIT", os.path.join(os.path.expandvars("%TEMP%"), "lamq-audit")))
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="compare existing runs and exit")
    args = ap.parse_args()
    if args.compare:
        print(json.dumps(compare_generations(args.compare[0], args.compare[1]), indent=2))
        sys.exit(0)
    if not args.out:
        ap.error("--out is required without --compare")
    generate(args.data, args.lamq, args.out)
