"""M05 complementary PyTorch diagnostic. Never use as a llama.cpp quality result."""

import argparse
from copy import copy
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from amd_q2 import rotate
from evaluation.development import load_view
from evaluation.manifest import digest, file_digest, write_once
from evaluation.replay import ROWS
from ldlq_gguf import TABLE
from qwen3_fisher_study import PLAN
from .device import certify_device
from .model import Model, PROJS, TYPE, ffn_key
from .recipe import development_recipe
from .resources import peak_working_set
from .units import load_units

TRIPLES = tuple(product(range(4), repeat=3))
ROOT = Path(__file__).resolve().parents[2]


def pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unrecognized digest for {path.name}")
    return json.loads(raw)


def compare(costs, losses):
    """Delta from slot zero. Spearman uses average ranks and excludes the baseline."""
    s, k = (np.asarray_chkfinite(a, dtype=np.float64) for a in (costs, losses))
    if s.ndim != 1 or len(s) < 2 or k.shape != s.shape:
        raise ValueError("Unaligned local KL and costs")
    ds, dk = s - s[0], k - k[0]
    winner = int(s.argmin())
    trials = np.abs(dk) > 1e-12

    def ranks(a):
        _, ix, counts = np.unique(a[1:], return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - .5 * counts)[ix] - len(ix)/2

    a, b = ranks(ds), ranks(dk)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return dict(winner=winner, best_kl_index=int(k.argmin()), regret=float(k[winner]-k.min()),
                delta_s=ds.tolist(), delta_kl=dk.tolist(), selected_kl=float(k[winner]),
                sign_s=np.sign(ds).astype(int).tolist(), sign_kl=np.sign(dk).astype(int).tolist(),
                sign_matches=int(np.sum(np.sign(ds[trials]) == np.sign(dk[trials]))),
                sign_trials=int(trials.sum()), spearman=float(a @ b / denom) if denom else None,
                mean_abs_delta_error=float(np.mean(np.abs(ds[1:] - dk[1:]))))


def _decode(teacher, parent, unit, codes):
    if codes.dtype != np.uint8 or codes.shape != (3, 4, 18):
        raise ValueError("Expected three four-entry Trellis2 banks")
    scales = codes[:, 0, :2].copy().view("<f2")
    if (np.any(codes[:, :, :2] != codes[:, :1, :2]) or np.any(scales <= 0)
            or not np.isfinite(scales).all()):
        raise ValueError("Invalid or changed scale")
    decoded = parent.decode(codes.reshape(12, 18), TYPE.TRELLIS2).reshape(3, 4, 64)
    rows = []
    for i, p in enumerate(PROJS):
        key = ffn_key(unit.layer, p)
        b = getattr(unit, p)
        t = parent.tensors[key]
        start = b.block * 18
        if (t.tensor_type != TYPE.TRELLIS2 or teacher.tensors[key].tensor_type != TYPE.BF16
                or not np.array_equal(t.data[b.row, start:start+18], codes[i, 0])):
            raise ValueError("Incompatible teacher or original A0 block")
        row = teacher.weight(key, slice(b.row, b.row+1))
        rows.append(rotate(row).reshape(-1, 64)[b.block])
    errors = decoded.cpu().numpy().astype("<f8") - torch.stack(rows).cpu().numpy()[:, None]
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite block error")
    return decoded, errors


def _suffix(parent, unit, cache):
    # All modified tensors are newly decoded in RAM/VRAM. No writes to GGUF.
    model = copy(parent)
    weights = {}
    mutable = {ffn_key(unit.layer, p) for p in PROJS}

    def weight(key, rows=slice(None)):
        if key not in mutable and not cache:
            return parent.weight(key, rows)
        idx = (key, rows.start, rows.stop, rows.step)
        if idx not in weights:
            weights[idx] = parent.weight(key, rows)
        return weights[idx]

    model.weight = weight
    return model


def _logits(model, hidden):
    z = model.logits(hidden[:, ROWS])
    if z.dtype != torch.float32 or z.shape[:2] != (len(hidden), len(ROWS)):
        raise ValueError("Expected 127 FP32 logit rows per document")
    return z


def _kl64(log_p, q):
    """Full vocabulary, bounded temporary storage and FP64 reduction by document."""
    if log_p.shape != q.shape:
        raise ValueError("Vocabularies differ")
    sums = []
    for lp, z in zip(log_p.split(16, 1), q.split(16, 1), strict=True):
        lq = z.log_softmax(-1, dtype=torch.float64)
        sums.append((lp.exp() * (lp-lq)).sum((1, 2)))
    return torch.stack(sums).sum(0) / len(ROWS)


@torch.inference_mode()
def measure(teacher, parent, ids, unit, codes, *, cache=True, expected_bank=None):
    if ids.shape != (4, 256) or ids.dtype != torch.long:
        raise ValueError("Expected the four fixed 256-token windows")
    decoded, errors = _decode(teacher, parent, unit, codes)
    bank_hash = sha256(codes.tobytes()+errors.tobytes()).hexdigest()
    if expected_bank is not None and bank_hash != expected_bank:
        raise ValueError("Decoded errors differ from the pinned predictive bank")
    log_p = _logits(teacher, teacher.forward(ids)).log_softmax(-1, dtype=torch.float64)
    baseline = _logits(parent, parent.forward(ids))
    # Recompute the prefix independently. Never reuse post-perturbation states.
    prefix = parent.embedding(ids)
    for layer in range(unit.layer):
        prefix = parent.layer(prefix, layer)
    model = _suffix(parent, unit, cache)
    blocks = []
    for p in PROJS:
        b = getattr(unit, p)
        w = model.weight(ffn_key(unit.layer, p))
        blocks.append(w[b.row, b.block*64:(b.block+1)*64])
    values = []
    for triple in TRIPLES:
        for i, slot in enumerate(triple):
            blocks[i].copy_(decoded[i, slot])
        x = prefix
        for layer in range(unit.layer, parent.depth):
            x = model.layer(x, layer)
        z = _logits(model, x)
        if not values:
            original_difference = float((z-baseline).abs().max())
            if original_difference != 0:
                raise ValueError("Slot zero does not reproduce the full A0 forward")
            del baseline
        values.append(_kl64(log_p, z))
        del z
    losses = torch.stack(values).cpu().numpy()
    if not np.isfinite(losses).all() or losses.min() < -1e-12:
        raise FloatingPointError("Invalid local KL")
    norm = np.linalg.norm(errors[np.arange(3), np.array(TRIPLES)].reshape(64, 192), axis=1)
    return dict(targets=ids.shape[0]*len(ROWS), document_kl=losses.tolist(),
                kl=losses.mean(axis=1).tolist(), norms=norm.tolist(),
                bank_hash=bank_hash,
                max_original_logit_difference=original_difference)


def _spec():
    plan = json.loads((ROOT / "experiments/fisher/ablation.json").read_bytes())
    if digest(plan) != PLAN:
        raise ValueError("Unregistered local KL plan")
    return plan["local_kl"]


def load_case(*, summary, summary_sha256, cost_sha256, mask, mask_sha256, view):
    """Check all externally pinned artifacts before accessing a model."""
    spec = _spec()
    report = pinned(summary, summary_sha256)
    if (report["plan_sha256"] != PLAN or report["status"] != "fit_only"
            or report["materializable"] is not True or report["view_sha256"] != digest(view)
            or report["records_sha256"] != cost_sha256):
        raise ValueError("Wrong or incomplete M05 fit summary")
    pins = report["pins"]
    ref = development_recipe()["local_reference"]
    expected = dict(seed=spec["seed"], n=spec["n"], rank=spec["rank"],
                    eligible_units_sha256=mask_sha256, fit_sha256=digest(view["fit"][:spec["n"]]),
                    dev_sha256=digest(view["dev"]), calibration_fit_sha256=digest(view["fit"]),
                    bf16_sha256=ref["bf16_sha256"], parent_sha256=ref["control_sha256"])
    if any(pins[k] != v for k, v in expected.items()):
        raise ValueError("Wrong calibration, view or model")
    units = load_units(mask, mask_sha256)
    calibration = pinned(mask, mask_sha256)["calibration"]
    if (calibration["n"], calibration["seed"], calibration["fit_sha256"]) != (16, 11, pins["calibration_fit_sha256"]):
        raise ValueError("Wrong mask calibration")
    raw = (summary.parent / "records.jsonl").read_bytes()
    lines = raw.splitlines()
    if sha256(raw).hexdigest() != cost_sha256 or len(lines) != len(units):
        raise ValueError("Cost log changed")
    index = spec["unit_index"]
    record, unit = json.loads(lines[index]), units[index]
    if (record["unit"] != asdict(unit) or record["pins"] != pins or record["status"] != "scored"
            or record["table_sha256"] != TABLE or unit.layer != 33):
        raise ValueError("Wrong selected unit")
    codes = bytes.fromhex(record["families"][spec["bank"]]["codes_hex"])
    bank = np.frombuffer(codes, "u1").reshape(3, 4, 18)
    arms = {name: record["arms"][name] for name in ("D", "E")}
    for arm in arms.values():
        costs = np.asarray_chkfinite(arm["costs"], dtype=np.float64)
        if (costs.shape != (spec["tuples"],) or tuple(arm["indices"]) != TRIPLES[int(costs.argmin())]
                or arm["family"] != spec["bank"] or arm["mask_hash"] != mask_sha256
                or arm["prefix_hash"] != pins["draws_sha256"]
                or arm["bank_hash"] != arms["D"]["bank_hash"]):
            raise ValueError("Inconsistent D/E bank, draws or costs")
    return unit, bank, arms


def run(*, view, teacher, parent, out, gpu, **evidence):
    start = time.perf_counter()
    if out.exists():
        raise FileExistsError(out)
    data = load_view(view)
    unit, codes, arms = load_case(view=data, **evidence)
    ref = development_recipe()["local_reference"]
    if file_digest(teacher) != ref["bf16_sha256"] or file_digest(parent) != ref["control_sha256"]:
        raise ValueError("Unregistered teacher or A0")
    spec = _spec()
    docs = [data["dev"][i] for i in spec["dev_indices"]]
    ids = torch.tensor([d["tokens"] for d in docs], dtype=torch.long, device="cpu")
    device = certify_device(gpu)
    target = f"cuda:{device.hip_index}"
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats(device.hip_index)
    bf, a0 = Model(teacher, target), Model(parent, target)
    if sha256(a0.table.cpu().numpy().tobytes()).hexdigest() != TABLE:
        raise ValueError("LUT mismatch")
    # Three decoded FP32 layers plus the chunked vocabulary head occupy ~4.6 GiB.
    # On a crowded device retain only layer 33's FFN and stream the other weights.
    cache = torch.cuda.mem_get_info(device.hip_index)[0] >= 10 * 2**30
    observed = measure(bf, a0, ids, unit, codes, cache=cache, expected_bank=arms["D"]["bank_hash"])
    scores = {name: compare(arm["costs"], observed["kl"]) for name, arm in arms.items()}
    for name, row in scores.items():
        idx = row["winner"]
        if not np.isclose(observed["norms"][idx], arms[name]["error_norm"], rtol=1e-12, atol=1e-12):
            raise ValueError("Winner norm mismatch")
    torch.cuda.synchronize(device.hip_index)
    report = dict(scope="M05 single-unit PyTorch diagnostic with the rest of A0 fixed",
                  backend="PyTorch ROCm", torch=torch.__version__, device=asdict(device),
                  forward_dtype="float32", log_softmax_and_reduction="float64", cache_suffix=cache,
                  plan_sha256=PLAN, spec=spec, unit=asdict(unit), view_sha256=digest(data),
                  pins={k: v for k, v in evidence.items() if k.endswith("_sha256")},
                  teacher_sha256=ref["bf16_sha256"], parent_sha256=ref["control_sha256"],
                  document_ids=[d["id"] for d in docs], rows=ROWS, triples=TRIPLES,
                  arms=scores, observation=observed, wall_seconds=time.perf_counter() - start,
                  peak_working_set_bytes=peak_working_set(),
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device.hip_index),
                  torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device.hip_index))
    return write_once(out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "summary", "mask", "teacher", "parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("summary-sha256", "mask-sha256", "cost-sha256"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--gpu", default="auto")
    print("diagnostic_sha256", run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
