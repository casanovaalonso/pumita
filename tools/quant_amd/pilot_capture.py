"""M05 fit-only predictive gradients and last-causal-token H64 inputs."""
import argparse
from dataclasses import asdict, dataclass, replace
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch

import qwen3_transfer as m03
from amd_q2 import rotate
from evaluation.development import load_view
from evaluation.manifest import digest, file_digest, write_once
from .batch_capture import collect_batch
from .device import certify_device
from .model import Model, PROJS
from .resources import peak_working_set
from .sensitivity import Prefix
from .units import load_units

PROTOCOL = m03.ROOT / "docs/validacion-amd/protocolo-v0.json"
DESIGN = json.loads(PROTOCOL.read_bytes())
TEACHER = DESIGN["local_reference"]["bf16_sha256"]
SIZES = DESIGN["method"]["n_fit_documents"]
SEEDS = DESIGN["method"]["development_seeds"]


@dataclass(frozen=True)
class PilotCapture:
    units: tuple
    seed: int
    eligible_units_sha256: str
    calibration_fit_sha256: str
    traces_sha256: str
    sample_ids: tuple
    _fits: dict
    _scores: np.ndarray
    _inputs: np.ndarray

    def fit_hash(self, n):
        if type(n) is not int or n not in self._fits:
            raise ValueError("Invalid nested fit size")
        return self._fits[n]

    def prefix_hash(self, n):
        self.fit_hash(n)
        draws = [asdict(replace(d, weight=1/n)) for d in self.sample_ids[:n]]
        return digest(dict(seed=self.seed, draws=draws))

    def matrix(self, unit, n):
        self.fit_hash(n)
        return self._scores[self.units.index(unit), :n] / np.sqrt(n)

    def activations(self, unit, n):
        self.fit_hash(n)
        return self._inputs[self.units.index(unit), :n].copy()


class _Paired:
    """Tap only the selected causal row during M03's layer recomputation."""
    def __init__(self, model, units, positions):
        self.model = model
        self.positions = positions
        self.units = units
        self.inputs = {}

    def __getattr__(self, name):
        return getattr(self.model, name)

    def layer(self, x, i, gains, observe):
        if observe is None:
            return self.model.layer(x, i, gains, observe)
        local = [u for u in self.units if u.layer == i]

        def tap(p, z, y):
            observe(p, z, y)
            with torch.no_grad():
                rows = z[range(len(z)), self.positions]
                selected = rotate(rows).view(len(rows), -1, 64)[:, [getattr(u, p).block for u in local]]
                self.inputs[i, p] = selected.transpose(0, 1).cpu().numpy()

        return self.model.layer(x, i, gains, tap)


def _positions(seed):
    # One integer and one CDF variate per draw, checked against collect_batch below.
    rng = np.random.default_rng(seed)
    positions = []
    for _ in range(8):
        positions.append(int(rng.integers(128, 255)))
        rng.random()
    return positions


def _save(path, model, docs, units, seed, run, positions):
    paired = _Paired(model, units, positions)
    bank = collect_batch(paired, docs, units, seed)
    if [d.position for d in bank.sample_ids] != positions:
        raise ValueError("Sampler mismatch")
    values = np.stack([f.values for f in bank.fragments])
    layers = dict.fromkeys(u.layer for u in units)
    inputs = np.concatenate([np.concatenate([paired.inputs[i, p] for p in PROJS], axis=2)
                             for i in layers]).astype("<f8")
    if not np.isfinite(inputs).all():
        raise FloatingPointError("Invalid activation")
    context = dict(run=run, seed=seed, units=[asdict(u) for u in units],
                   documents=digest([asdict(doc) for doc in docs]))
    meta = dict(context=context, draws=[asdict(d) for d in bank.sample_ids],
                values_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                activations_sha256=hashlib.sha256(inputs.tobytes()).hexdigest())
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    with tmp.open("xb") as stream:
        np.savez(stream, values=values, activations=inputs, metadata=json.dumps(meta), checksum=digest(meta))
    if sys.platform == "win32":
        tmp.rename(path)
    else:
        path.hardlink_to(tmp)
        tmp.unlink()


def _load(path, docs, units, seed, run, positions):
    draws, values = m03._shard(None, docs, units, seed, path, run)
    if any(d.weight != 1/8 or type(d.label) is not int or not 0 <= d.label < 151936
           or type(d.position) is not int or d.position != pos
           for d, pos in zip(draws, positions, strict=True)):
        raise ValueError("Mismatched pilot draw")
    with np.load(path, allow_pickle=False) as archive:
        inputs = archive["activations"]
        meta = json.loads(archive["metadata"].item())
        if (inputs.dtype != "<f8" or inputs.shape != (len(units), 8, 192)
                or not np.isfinite(inputs).all()
                or hashlib.sha256(inputs.tobytes()).hexdigest() != meta["activations_sha256"]):
            raise ValueError("Activation checksum mismatch")
    scores = values.reshape(len(units), 3, 8, 64).transpose(0, 2, 1, 3).reshape(len(units), 8, 192)
    return draws, scores, inputs


def _validate(view, mask, mask_sha256, seed, n):
    if type(seed) is not int or seed not in SEEDS or type(n) is not int or n not in SIZES:
        raise ValueError("Outside M05 development grid")
    units = load_units(mask / "units.json", mask_sha256)
    calibration = json.loads((mask / "units.json").read_bytes())["calibration"]
    report = json.loads((mask / "run.json").read_bytes())
    expected = dict(gguf=TEACHER, eligible_units_sha256=mask_sha256,
                    view_sha256=digest(view), protocol_sha256=file_digest(PROTOCOL),
                    calibration_sha256=digest(view["fit"][:16]))
    if (calibration != dict(fit_sha256=digest(view["fit"]), n=16, seed=11,
                            traces_sha256=report["traces_sha256"])
            or any(report[k] != v for k, v in (expected | calibration).items())):
        raise ValueError("Mask is not bound to this fit split")
    return units, report


def _pin(path, obj, *, read_only):
    if read_only or path.exists():
        if file_digest(path) != digest(obj):
            raise ValueError(f"Pilot capture mismatch: {path.name}")
    else:
        write_once(path, obj)


def capture(model, *, view, mask, mask_sha256, seed, n, out, identity=None):
    """Use a validated V01 view. With model=None require all cached shards."""
    units, report = _validate(view, mask, mask_sha256, seed, n)
    files = [Path(__file__), Path(m03.__file__), m03.ROOT/"tools/amd_q2.py",
             m03.ROOT/"tools/qwen3_calibrate.py",
             *(Path(__file__).with_name(k + ".py") for k in
               ("model", "finetune", "sensitivity", "batch_capture", "units"))]
    context = dict(seed=seed, mask_sha256=mask_sha256, m04_sha256=digest(report),
                   teacher=TEACHER, fit_sha256=report["fit_sha256"], x="last_causal_token_H64",
                   torch=torch.__version__, numpy=np.__version__, device=identity,
                   sources={p.name: file_digest(p) for p in files})
    if not out.exists():
        if model is None:
            raise FileNotFoundError(out)
        out.mkdir(parents=True)
        write_once(out/"run.json", context)
    if file_digest(out/"run.json") != digest(context):
        raise ValueError("Pilot context mismatch")
    run = digest(context)
    scores = np.empty((len(units), n, 192), dtype="<f8")
    inputs = np.empty_like(scores)
    draws, shards = [], {}
    for j in range(n//8):
        start = time.monotonic()
        part = slice(8*j, 8*j+8)
        docs = [Prefix(row["id"], row["tokens"]) for row in view["fit"][part]]
        subseed = m03.shard_seed(seed, "fit", j)
        positions = _positions(subseed)
        path = out / f"fit-{j:03d}.npz"
        if not path.exists():
            if model is None:
                raise FileNotFoundError(path)
            _save(path, model, docs, units, subseed, run, positions)
        samples, scores[:, part], inputs[:, part] = _load(path, docs, units, subseed, run, positions)
        shards[path.name] = file_digest(path)
        draws.append(samples)
        if (j == 1 and seed == 11 and
                digest([[asdict(d) for d in group] for group in draws]) != report["draws_sha256"]):
            raise ValueError("M04 draws differ")
        print(f"fit {8*j+8}/{n} seed {subseed} {time.monotonic()-start:.2f}s", flush=True)
    samples = tuple(replace(d, weight=1/n) for group in draws for d in group)
    if len({d.document_id for d in samples}) != n or len({d.prefix_sha256 for d in samples}) != n:
        raise ValueError("Repeated document or prefix")
    fits = {k: digest(view["fit"][:k]) for k in SIZES if k <= n}
    scores.flags.writeable = inputs.flags.writeable = False
    result = PilotCapture(units, seed, mask_sha256, report["fit_sha256"], report["traces_sha256"],
                          samples, fits, scores, inputs)
    for k in fits:
        index = dict(run_sha256=run, n=k, fit_sha256=fits[k], draws_sha256=result.prefix_hash(k),
                     shards=dict(list(shards.items())[:k//8]))
        _pin(out / f"index-{k:03d}.json", index, read_only=model is None)
    return result


def load_capture(*, view, mask, mask_sha256, seed, n, out, index_sha256):
    """CPU replay with a pinned external index and an already approved V01 view."""
    if file_digest(out / f"index-{n:03d}.json") != index_sha256:
        raise ValueError("Unrecognized M05 index")
    identity = json.loads((out / "run.json").read_bytes())["device"]
    return capture(None, view=view, mask=mask, mask_sha256=mask_sha256,
                   seed=seed, n=n, out=out, identity=identity)


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "mask", "gguf", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mask-sha256", required=True)
    parser.add_argument("--seed", type=int, default=11, choices=SEEDS)
    parser.add_argument("--n", type=int, default=16, choices=SIZES)
    parser.add_argument("--gpu", default="auto")
    args = parser.parse_args()
    view = load_view(args.view)
    _validate(view, args.mask, args.mask_sha256, args.seed, args.n)
    if file_digest(args.gguf) != TEACHER:
        raise ValueError("Expected reference BF16")
    device = certify_device(args.gpu)
    identity = asdict(device)
    identity["vulkan"].pop("budget_bytes", None)
    cached = sum((args.out / f"fit-{j:03d}.npz").is_file() for j in range(args.n//8))
    # certify_device binds the current adapter. Measure elapsed occupancy, including
    # CPU work while the model is resident. This is not summed kernel execution time.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    device_start = time.perf_counter()
    model = None
    try:
        model = Model(args.gguf, device=f"cuda:{device.hip_index}")
        capture(model, view=view, mask=args.mask, mask_sha256=args.mask_sha256, seed=args.seed,
                n=args.n, out=args.out, identity=identity)
    finally:
        del model
        gc.collect()
        torch.cuda.synchronize()
        device_seconds = time.perf_counter() - device_start
        torch.cuda.empty_cache()
    index = file_digest(args.out / f"index-{args.n:03d}.json")
    cost = dict(n=args.n, seed=args.seed, index_sha256=index, resumed=bool(cached),
                cached_shards=cached, captured_shards=args.n//8 - cached,
                device_seconds=device_seconds, device=identity,
                torch_max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
                torch_max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_working_set_bytes=peak_working_set(), wall_seconds=time.perf_counter()-start)
    path = args.out / f"cost-{uuid.uuid4().hex}.json"
    print("cost", path, "sha256", write_once(path, cost))
    print("index_sha256", index)


if __name__ == "__main__":
    main()
