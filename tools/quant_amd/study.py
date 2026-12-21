"""M05 CPU study of one frozen Qwen3 unit. The caller verifies full GGUF pins."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import re
from time import perf_counter
from types import MappingProxyType

import numpy as np
import torch

from ldlq_gguf import TABLE
from .ablation import Run, audit, build_families, evaluate
from .candidates import CandidateUnit
from .model import PROJS
from .recipe import development_recipe, recipe_sha256
from .sensitivity import Unit
from .units import _manifest


_RECIPE = development_recipe()
_RECIPE_HASH = recipe_sha256(_RECIPE)
_FAMILY = {arm: data["bank"] for arm, data in _RECIPE["algorithm"].items() if arm != "A0"}
_SIGNS = (1, -1, 1)


def _stream_seed(seed, unit):
    """Derive independently per unit, preserving the registered seed in pins."""
    stream = np.random.SeedSequence([seed, unit.layer, unit.gate.row,
                                     unit.gate.block, unit.down.row])
    return int(stream.generate_state(1, dtype=np.uint64)[0])


@dataclass(frozen=True)
class StudyPins:
    seed: int
    n: int
    rank: int
    fit_sha256: str
    draws_sha256: str
    calibration_fit_sha256: str
    eligible_units_sha256: str
    parent_sha256: str
    bf16_sha256: str
    dev_sha256: str | None = None

    def check(self, capture):
        method = _RECIPE["method"]
        reference = _RECIPE["local_reference"]
        for value, key in ((self.seed, "development_seeds"), (self.n, "n_fit_documents"),
                           (self.rank, "ranks")):
            if type(value) is not int or value not in method[key]:
                raise ValueError(f"Outside the registered grid: {key}")
        for key, value in asdict(self).items():
            if key.endswith("_sha256") and not (key == "dev_sha256" and value is None):
                if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value) or value == "0"*64:
                    raise ValueError(f"Invalid digest: {key}")
        if (self.parent_sha256 != reference["control_sha256"]
                or self.bf16_sha256 != reference["bf16_sha256"]):
            raise ValueError("Wrong A0 or BF16 pin")
        if self.dev_sha256 in (self.fit_sha256, self.calibration_fit_sha256):
            raise ValueError("Development digest matches fit")
        if (self.seed != capture.seed or self.fit_sha256 != capture.fit_hash(self.n)
                or self.draws_sha256 != capture.prefix_hash(self.n)
                or self.calibration_fit_sha256 != capture.calibration_fit_sha256
                or (self.n == 512 and self.calibration_fit_sha256 != self.fit_sha256)
                or self.eligible_units_sha256 != capture.eligible_units_sha256):
            raise ValueError("Capture differs from external study pins")
        # M04 calibration is fixed independently of the current M05 grid cell.
        mask = _manifest(capture.units, self.calibration_fit_sha256, 16, 11, capture.traces_sha256)
        if sha256(mask).hexdigest() != self.eligible_units_sha256:
            raise ValueError("Changed unit mask or calibration")


@dataclass(frozen=True)
class UnitStudy:
    unit: Unit
    pins: StudyPins
    numerical_rank: int
    original: bytes
    banks: Mapping
    runs: Mapping[str, Run]
    searches: Mapping
    source_rows_sha256: str
    diagonal_sha256: str
    wall_seconds: float

    def bank(self, arm):
        return self.banks[_FAMILY[arm]]

    def outputs(self, arm):
        """Independent V03 log from the encoder boundary, in gate/up/down order."""
        return self.searches[_FAMILY[arm]]

    def payload(self, arm):
        if arm == "A0":
            return np.frombuffer(self.original, dtype=np.uint8).reshape(3, 18)
        return self.bank(arm).codes[np.arange(3), self.runs[arm].indices]

    def record(self):
        """JSON-ready local evidence. No model-wide quality or resource claims."""
        arms = {"A0": dict(payload_hex=self.original.hex(), searches=0, tuples=0, accepted=False)}
        expected_families = set(_FAMILY.values()) if self.numerical_rank else set()
        if (type(self.numerical_rank) is not int or len(self.original) != 54
                or set(self.banks) != expected_families or set(self.searches) != expected_families
                or bool(self.runs) != bool(self.numerical_rank)):
            raise ValueError("Inconsistent search budget or no-signal status")
        if self.numerical_rank:
            if (not self.pins.rank < self.numerical_rank <= min(self.pins.n, 192)
                    or self.banks.seed != _stream_seed(self.pins.seed, self.unit)):
                raise ValueError("Inconsistent seed or numerical rank")
            audit(self.runs)
        for arm, run in self.runs.items():
            bank = self.bank(arm)
            payload = self.payload(arm).tobytes()
            error = bank.errors[np.arange(3), run.indices].ravel()
            if (run.error_norm != float(np.linalg.norm(error)) or run.unique_counts != bank.unique_counts
                    or run.changed_weights != bank.changed_weights(run.indices)):
                raise ValueError("Selected error or code counts differ from the bank")
            if (run.mask_hash != self.pins.eligible_units_sha256 or run.prefix_hash != self.pins.draws_sha256
                    or run.rank != self.pins.rank or run.seed != self.banks.seed
                    or run.gradient_hash != self.banks.gradient_hash
                    or run.activation_hash != self.banks.activation_hash
                    or run.bank_hash != sha256(bank.codes.tobytes() + bank.errors.tobytes()).hexdigest()
                    or run.original_hash != sha256(self.original + bank.errors[:, 0].tobytes()).hexdigest()
                    or run.scale_hash != sha256(bank.codes[:, 0, :2].tobytes()).hexdigest()):
                raise ValueError("Run differs from the frozen unit inputs")
            fallback = sum(bank.fallbacks)
            arms[arm] = dict(asdict(run), family=_FAMILY[arm], accepted=payload != self.original,
                             payload_hex=payload.hex(), changed_bytes=sum(a != b for a, b in zip(payload, self.original)),
                             searches=3*(3-fallback), fallback_blocks=fallback, tuples=run.evaluations)
        families = {}
        for name, bank in self.banks.items():
            log = self.searches[name]
            expected = tuple(None if fallback else codes[1:].tobytes()
                             for fallback, codes in zip(bank.fallbacks, bank.codes))
            if log != expected or bank.codes[:, 0].tobytes() != self.original:
                raise ValueError("Encoder log or original differs from candidate bytes")
            families[name] = dict(codes_hex=bank.codes.tobytes().hex(), removed_ranks=bank.removed_ranks,
                                  outputs_hex=[None if x is None else x.hex() for x in log])
        return dict(schema="m05-unit-v1", unit=asdict(self.unit), pins=asdict(self.pins),
                    recipe_sha256=_RECIPE_HASH, table_sha256=TABLE, diagonal_sha256=self.diagonal_sha256,
                    source_rows_sha256=self.source_rows_sha256, numerical_rank=self.numerical_rank,
                    status="scored" if self.numerical_rank else "no_signal_keep_Q",
                    physical_searches=sum(3 for log in self.searches.values() for x in log if x is not None),
                    payload_bytes=len(self.original), signs=_SIGNS, families=families, arms=arms,
                    wall_seconds=self.wall_seconds)


def study_unit(unit: Unit, candidate: CandidateUnit, capture, *, pins: StudyPins) -> UnitStudy:
    """Consume one aligned BF16/A0 triple and one verified M03 capture prefix."""
    start = perf_counter()
    pins.check(capture)
    if unit not in capture.units or tuple(getattr(unit, p).block for p in PROJS) != candidate.blocks:
        raise ValueError("Unit outside the frozen mask or wrong H64 blocks")
    if type(candidate.rank) is not int or candidate.rank != pins.rank:
        raise ValueError("Unmatched rank")
    if sha256(np.asarray(candidate.table, dtype="<f4").tobytes()).hexdigest() != TABLE:
        raise ValueError("Unpinned Trellis2 LUT")
    rows = sha256()
    for row, width in zip(candidate.rows, (4096, 4096, 12288), strict=True):
        if (row.device.type != "cpu" or row.dtype != torch.bfloat16 or row.shape != (width,)
                or not torch.isfinite(row).all()):
            raise ValueError("Expected complete BF16 CPU rows")
        rows.update(row.contiguous().view(torch.uint8).numpy())
    original = candidate.original
    if original.shape != (3, 18) or original.dtype != np.uint8:
        raise ValueError("Expected three original Trellis2 blocks")
    scales = original[:, :2].copy().view("<f2")
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid A0 scale")
    diagonal = np.asarray_chkfinite(candidate.diagonal, dtype="<f4")
    if diagonal.shape != (3, 64) or np.any(diagonal < 0):
        raise ValueError("Invalid search diagonal")
    g = np.asarray_chkfinite(capture.matrix(unit, pins.n), dtype="<f8")
    x = np.asarray_chkfinite(capture.activations(unit, pins.n), dtype="<f8")
    if g.shape != (pins.n, 192) or x.shape != g.shape:
        raise ValueError("Expected one gradient and last-token activation per prefix")
    if not np.array_equal(x[:, :64], x[:, 64:128]):
        raise ValueError("Gate and up must share the same H64 input block")
    numerical_rank = int(np.linalg.matrix_rank(g))
    logs = {}

    def on_search(family, block, proposals):
        entries = logs.setdefault(family, [])
        if block != len(entries) or (proposals is not None and
                                     (type(proposals) is not bytes or len(proposals) != 54)):
            raise ValueError("Invalid encoder callback")
        entries.append(proposals)

    if numerical_rank:
        if pins.rank >= numerical_rank:
            raise ValueError("Requested rank reaches the measured rank")
        seed = _stream_seed(pins.seed, unit)
        banks = build_families(candidate, g, x, seed, on_search=on_search)
        runs = evaluate(banks, g, pins.rank, _SIGNS, mask_hash=pins.eligible_units_sha256,
                        prefix_hash=pins.draws_sha256)
    else:
        banks, runs = MappingProxyType({}), {}
    result = UnitStudy(unit, pins, numerical_rank, original.tobytes(), banks,
                       MappingProxyType(runs), MappingProxyType({k: tuple(v) for k, v in logs.items()}),
                       rows.hexdigest(), sha256(diagonal.tobytes()).hexdigest(), perf_counter() - start)
    result.record()
    return result
