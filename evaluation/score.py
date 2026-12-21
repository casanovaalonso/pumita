"""V02 paired predictions. The mask indexes output rows, not target tokens."""
from dataclasses import asdict, dataclass
import hashlib
import math
import re

import numpy as np


_ROWS = list(range(128, 255))
_MASK = np.zeros(256, bool)
_MASK[_ROWS] = True


@dataclass(frozen=True)
class WindowScore:
    count: int
    kl_sum: float
    teacher_nll_sum: float
    candidate_nll_sum: float
    top1_agreement: int
    teacher_hits: int
    candidate_hits: int


def _validate(p, q, ids, mask):
    if (not all(type(x) in (np.ndarray, np.memmap) and x.ndim == 2 and x.dtype.kind == "f"
                for x in (p, q)) or p.shape != q.shape or p.shape[0] != len(_ROWS)
            or not 2 <= p.shape[1] <= 2**31):
        raise ValueError("expected aligned floating logits [127, vocabulary]")
    if type(ids) not in (np.ndarray, np.memmap) and (
            type(ids) not in (list, tuple, range) or any(type(i) is not int for i in ids)):
        raise ValueError("expected integer token IDs")
    ids = np.asarray(ids)
    if (ids.shape != (256,) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= p.shape[1]):
        raise ValueError("expected 256 in-vocabulary token IDs")
    if type(mask) not in (np.ndarray, np.memmap) and (
            type(mask) not in (list, tuple) or any(type(i) not in (bool, np.bool_) for i in mask)):
        raise ValueError("expected plain boolean mask")
    mask = np.asarray(mask)
    if mask.dtype != bool or not np.array_equal(mask, _MASK):
        raise ValueError("expected boolean output mask 128..254")
    return ids


def _log_probs(rows):
    x = rows.astype(np.float64, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite logits")
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return x


def score_window(teacher_logits, candidate_logits, ids, mask) -> WindowScore:
    """Score rows 128..254 against IDs 129..255 at temperature one.

    Arrays alone carry no vocabulary or row identity. Use DocumentScores.add
    with trusted metadata for files. Ties use the first vocabulary index.
    """
    ids = _validate(teacher_logits, candidate_logits, ids, mask)
    kl, teacher, candidate = [], [], []
    agreement = teacher_hits = candidate_hits = 0
    for start in range(0, len(_ROWS), 16):
        block = slice(start, start + 16)
        target = ids[129:][block]
        ix = np.arange(len(target)), target
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            lp = _log_probs(teacher_logits[block])
            lq = _log_probs(candidate_logits[block])
            kl.append(float((np.exp(lp) * (lp - lq)).sum()))
            teacher.append(float(-lp[ix].sum()))
            candidate.append(float(-lq[ix].sum()))
        a, b = teacher_logits[block].argmax(1), candidate_logits[block].argmax(1)
        agreement += int(np.count_nonzero(a == b))
        teacher_hits += int(np.count_nonzero(a == target))
        candidate_hits += int(np.count_nonzero(b == target))
    return WindowScore(len(_ROWS), math.fsum(kl), math.fsum(teacher), math.fsum(candidate),
                       agreement, teacher_hits, candidate_hits)


def _check_meta(meta, doc_id, logits, ids_hash):
    if (not isinstance(meta, dict) or meta.get("doc_id") != doc_id
            or type(meta.get("vocab_size")) is not int or meta["vocab_size"] != logits.shape[1]
            or not isinstance(meta.get("rows"), list) or meta["rows"] != _ROWS
            or any(type(i) is not int for i in meta["rows"])):
        raise ValueError("document, vocabulary size or row mismatch")
    for key in ("ids_sha256", "vocab_sha256", "model_sha256", "logits_sha256"):
        if not isinstance(meta.get(key), str) or not re.fullmatch("[0-9a-f]{64}", meta[key]):
            raise ValueError(f"invalid {key}")
    if logits.dtype != "<f4" or not logits.flags.c_contiguous:
        raise ValueError("expected C-contiguous little-endian FP32 logits")
    if meta["ids_sha256"] != ids_hash or meta["logits_sha256"] != hashlib.sha256(logits).hexdigest():
        raise ValueError("token or logits digest mismatch")


def _ppl_metrics(teacher, candidate):
    """Keep the log even if the corresponding positive FP64 value is unavailable."""
    errors = {}
    result = {"ppl_errors": errors}
    for key, value in (("teacher_ppl", teacher), ("candidate_ppl", candidate),
                       ("ppl_ratio", candidate - teacher)):
        result["log_" + key] = value
        try:
            linear = math.exp(value)
        except OverflowError:
            errors[key] = "fp64_overflow"
            linear = None
        if linear == 0:
            errors[key] = "fp64_underflow"
            linear = None
        result[key] = linear
    return result


class DocumentScores:
    """One model pair. Keep only scalar scores and return one JSON record per add."""

    def __init__(self):
        self._scores = {}
        self._pair = None

    def add(self, doc_id, teacher_logits, candidate_logits, ids, mask, teacher_meta, candidate_meta):
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in self._scores:
            raise ValueError("empty or duplicate document ID")
        ids = _validate(teacher_logits, candidate_logits, ids, mask)
        ids_hash = hashlib.sha256(ids.astype("<i4")).hexdigest()
        for meta, x in ((teacher_meta, teacher_logits), (candidate_meta, candidate_logits)):
            _check_meta(meta, doc_id, x, ids_hash)
        pair = dict(vocab_sha256=teacher_meta["vocab_sha256"], vocab_size=teacher_logits.shape[1],
                    teacher_model_sha256=teacher_meta["model_sha256"],
                    candidate_model_sha256=candidate_meta["model_sha256"])
        if (pair["vocab_sha256"] != candidate_meta["vocab_sha256"]
                or self._pair is not None and pair != self._pair):
            raise ValueError("vocabulary or model pair mismatch")
        score = score_window(teacher_logits, candidate_logits, ids, mask)
        self._pair = pair
        self._scores[doc_id] = score
        return dict(doc_id=doc_id, ids_sha256=ids_hash, **pair, **asdict(score),
                    teacher_logits_sha256=teacher_meta["logits_sha256"],
                    candidate_logits_sha256=candidate_meta["logits_sha256"])

    def metrics(self):
        if not self._scores:
            raise ValueError("no documents")
        scores = self._scores.values()
        n = sum(s.count for s in scores)
        teacher = math.fsum(s.teacher_nll_sum for s in scores) / n
        candidate = math.fsum(s.candidate_nll_sum for s in scores) / n
        return dict(documents=len(scores), count=n, mean_kl=math.fsum(s.kl_sum for s in scores)/n,
                    teacher_mean_nll=teacher, candidate_mean_nll=candidate,
                    **_ppl_metrics(teacher, candidate),
                    top1_agreement=sum(s.top1_agreement for s in scores)/n,
                    teacher_accuracy=sum(s.teacher_hits for s in scores)/n,
                    candidate_accuracy=sum(s.candidate_hits for s in scores)/n)
