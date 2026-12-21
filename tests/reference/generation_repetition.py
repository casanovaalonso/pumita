"""Read-only V04 development audit. No text decoding, model access or rescoring.

A suffix is periodic at lag p if every token after its first p tokens equals
the token p positions earlier. Require at least 16 tokens and three periods.
Take maximum length (partial final cycles allowed), then minimum p. This
detects exact suffixes only, not approximate repetition or cycles broken
before the last content token. Exclude terminal EOS from sequence metrics.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import struct
from types import SimpleNamespace

import task_smoke as smoke
from evaluation.manifest import digest
from evaluation.task_runner import _trace


# Snapshot identities of the two development reports only.
PINS = {
    "v04-es-21": "71d02025cba67b3f62e8d2d47c7437342f032fcdc288850ea7b9d4e55ef30c50",
    "v04-smoke-21": "590319e607b9295e90baac4d6b15868081cdec4af0cd52572148cfaf7e389ac4",
}


def periodic_tail(ids):
    best = (0, 0)
    n = len(ids)
    for lag in range(1, n//3 + 1):
        length = lag
        while length < n and ids[n-length-1] == ids[n-length-1+lag]:
            length += 1
        if length >= max(16, 3*lag) and length > best[0]:
            best = length, lag
    return best


def _range(values):
    return dict(min=min(values), median=median(values), max=max(values)) if values else None


def _internal_repeat(seq):
    """Two identical non-overlapping spans of 32 IDs anywhere in the generation."""
    first = {}
    for i in range(len(seq)-31):
        if i - first.setdefault(seq[i:i+32], i) >= 32:
            return True
    return False


def measure(rows, eos):
    """Report per-sequence distinct n-gram fractions, omitting sequences shorter than n."""
    if type(eos) is not int or not 0 <= eos < smoke.VOCAB_SIZE:
        raise ValueError("invalid EOS")
    content, lengths, periods = [], [], Counter()
    stops = 0
    internal = 0
    for row in rows:
        ids = row["generated_ids"]
        if (len(ids) != row["token_count"] or not 1 <= len(ids) <= smoke.MAX_NEW_TOKENS
                or any(type(t) is not int or not 0 <= t < smoke.VOCAB_SIZE for t in ids)
                or eos in ids[:-1]):
            raise ValueError("invalid generation trace")
        stopped = ids[-1] == eos
        if (row["stop_reason"] != ("eos" if stopped else "length")
                or (not stopped and len(ids) != smoke.MAX_NEW_TOKENS)
                or row["status"] not in (("correct", "incorrect", "invalid") if stopped else ("truncated",))):
            raise ValueError("inconsistent stop contract")
        stops += stopped
        seq = tuple(ids[:-1] if stopped else ids)
        content.append(seq)
        length, lag = periodic_tail(seq)
        if length:
            lengths.append(length)
            periods[str(lag)] += 1
        elif _internal_repeat(seq):
            internal += 1
    result = dict(observations=len(rows), eos=stops, truncated=len(rows)-stops,
                  unique_sequences=len(set(content)), distinct_tokens=_range([len(set(s)) for s in content]),
                  content_tokens=sum(map(len, content)), periodic=len(lengths), periods=dict(periods),
                  periodic_tokens=sum(lengths), tail_length_if_periodic=_range(lengths),
                  nonperiodic_with_disjoint_repeat_32=internal,
                  tail_at_least_128=sum(n >= 128 for n in lengths))
    for n in (1, 4):
        fractions = []
        for seq in content:
            size = len(seq) - n + 1
            if size > 0:
                fractions.append(len({seq[i:i+n] for i in range(size)}) / size)
        result[f"distinct_{n}"] = _range(fractions)
    return result


def _verify_binary(folder, runtime, records, manifest):
    """Match the stored IDs with QG01, then rebuild QO01 including prompt echo and empty KV."""
    raw = (folder/"input.bin").read_bytes()
    expected = struct.pack("<4s6i", b"QG01", len(records), runtime["eos_id"], *smoke.PILOT_OPTION_IDS)
    if not raw.startswith(expected):
        raise ValueError("unexpected input header")
    wire = bytearray(struct.pack("<4s2i", b"QO01", len(records), runtime["context"]))
    offset = len(expected)
    for index, (q, r) in enumerate(zip(manifest["rows"], records, strict=True)):
        kind, count, size = struct.unpack_from("<3i", raw, offset)
        offset += 12
        if kind != int(q["domain"] != "mmlu") or not 1 <= count <= 40960 or size < 1:
            raise ValueError("unexpected task header")
        ids = struct.unpack_from(f"<{count}i", raw, offset)
        offset += 4*count
        if (raw[offset:offset+size] != smoke.render_prompt(q).encode() or digest(ids) != r["tokens_sha256"]
                or r["domain"] != q["domain"] or r["parser_version"] != smoke.PARSER_VERSION):
            raise ValueError("unexpected prompt or parser")
        offset += size
        wire += smoke._wire_record(index, q, ids, r)
    if offset != len(raw) or wire != (folder/"output.bin").read_bytes():
        raise ValueError("binary trace mismatch")


def inspect(folder):
    if folder.name not in PINS:
        raise ValueError("only the two pinned development runs are supported")
    pin = PINS[folder.name]
    smoke._verify(folder/"comparison.json", pin)
    comparison = json.loads((folder/"comparison.json").read_bytes())
    spanish = folder.name == "v04-es-21"
    arms = ["a0"] if spanish else ["a0", "bf16"]
    orders = ("forward", "reverse")
    if (comparison["suite"] != ("local_es" if spanish else "synthetic")
            or set(comparison["runs"]) != {f"{arm}-{order}" for arm in arms for order in orders}):
        raise ValueError("unexpected development runs")
    source, oracle = smoke.examples(spanish)
    smoke._verify(folder/"oracle.json", digest(oracle))
    presets = smoke._models(smoke.ROOT/"build")  # Reads protocol metadata only.
    groups, changes, pairs = {}, 0, 0
    eos = None
    for arm in arms:
        _, model, layers = presets[arm]
        combined, forward = [], {}
        for order in orders:
            rows = source["rows"] if order == "forward" else source["rows"][::-1]
            manifest = dict(source, rows=rows)
            smoke._verify(folder/f"{order}.json", digest(manifest))
            name = f"{arm}-{order}"
            directory = folder/name
            expected = comparison["runs"][name]
            smoke._verify(directory/"summary.json", expected["summary_sha256"])
            config = dict(model_sha256=model, manifest_sha256=digest(manifest), layers=layers)
            records, runtime, summary = smoke._read(directory/"records.jsonl", manifest, config)
            if (runtime["files"]["tokenizer"] != smoke.TOKENIZER
                    or (eos is not None and eos != runtime["eos_id"])
                    or smoke._counts(records) != expected["tasks"] or summary["tasks"] != expected["tasks"]
                    or sum(r["token_count"] for r in records) != expected["generated_tokens"]):
                raise ValueError("inconsistent run metadata")
            eos = runtime["eos_id"]
            backend = SimpleNamespace(device=runtime["device"], identity=runtime["identity"], eos=eos)
            _trace((directory/"reader.log").read_text(encoding="utf-8", errors="replace"),
                   backend, layers, runtime["context"])
            _verify_binary(directory, runtime, records, manifest)
            for record in records:
                if record["domain"] == "mmlu":
                    continue
                combined.append(record)
                if order == "forward":
                    forward[record["id"]] = record["generated_ids"]
                else:
                    changes += forward[record["id"]] != record["generated_ids"]
        pairs += len(forward)
        groups[arm] = measure(combined, eos)
    return dict(comparison_sha256=pin, observations=2*pairs, unique_model_prompts=pairs,
                order_changes=changes, by_model=groups)


if __name__ == "__main__":
    print(json.dumps({name: inspect(smoke.ROOT/"results/runs"/name) for name in PINS},
                     sort_keys=True, indent=2, allow_nan=False))
