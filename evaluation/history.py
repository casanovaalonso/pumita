"""Replay local pre-V01 input selection on CPU. Never export questions or documents."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .manifest import digest, file_digest, write_once


def checked_digest(path, expected=None):
    value = file_digest(path)
    if expected is not None and value != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return value


def match_tokens(actual, expected, name):
    if np.asarray(actual).dtype.kind not in "iu" or not np.array_equal(actual, expected):
        raise ValueError(f"Historical token mismatch: {name}")


def validate_mmlu(report, indices, data_sha, inputs_sha, subjects):
    expected = dict(rows=indices, seed=0, prompt_tokens=29791, dataset_sha256=data_sha,
                    inputs_sha256=inputs_sha, subjects=subjects)
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Historical MMLU mismatch")


def _grams(ids):
    return {tuple(ids[i:i+32]) for i in range(len(ids)-31)}


def _english(tables, tok, history):
    # Reproduce tools/qwen3_calibrate.py, including the separator and domain truncation.
    streams = []
    for source, field, count in (("general", "text", 32), ("math", "text", 16),
                                 ("docs", "whole_func_string", 16)):
        key = {"general": "metadata", "math": "url", "docs": "repository_name"}[source]
        ids = []
        for batch in tables[source].iter_batches(batch_size=64, columns=[field, key]):
            for row in batch.to_pylist():
                text = row[field]
                if not text:
                    continue
                tokens = tok.encode(text, add_special_tokens=False).ids
                history.append(dict(category="calibration", id=f"cal-{source}-{len(ids)}",
                                    origin=row[key]["url"] if source == "general" else row[key], text=text, tokens=tokens))
                ids.extend(tok.encode(text[:6000], add_special_tokens=False).ids[:256] + [151643])
                if len(ids) >= count*6*256:
                    break
            if len(ids) >= count*6*256:
                break
        streams.append(np.array(ids[:count*6*256]).reshape(count*6, 256))

    # Replay tests/qwen3_quality.py against the *base* calibration.
    seen = _grams(np.concatenate([g[:len(g)//6] for g in streams]).ravel().tolist())
    texts = []
    for source, field in (("general", "text"), ("math", "text"),
                          ("docs", "func_documentation_string"), ("docs", "func_code_string")):
        table = tables[source]
        key = {"general": "metadata", "math": "url", "docs": "repository_name"}[source]
        selected = 0
        for group in range(table.num_row_groups-1, 0, -1):
            for row in table.read_row_group(group, columns=[field, key]).to_pylist():
                text = row[field]
                if not text or len(text) < 850:
                    continue
                ids = tok.encode(text[:6000], add_special_tokens=False).ids
                if len(ids) < 260 or _grams(ids[:260]) & seen:
                    continue
                history.append(dict(category="windows", id=f"eval-{len(texts)}",
                                    origin=row[key]["url"] if source == "general" else row[key], text=text,
                                    tokens=tok.encode(text, add_special_tokens=False).ids))
                texts.append(tok.decode(ids[:258]))
                seen.update(_grams(ids[:258]))
                selected += 1
                if selected == 4:
                    break
            if selected == 4:
                break
        if selected != 4:
            raise ValueError(f"Missing evaluation documents: {source}/{field}")
    return streams, "\n\n".join(texts)


def _mmlu(root, tok, history, check, report):
    path = root / "build/mmlu-all-test.parquet"
    data_sha = check(path, "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7")
    table = pq.read_table(path, columns=["question", "choices", "subject"])
    indices = sorted(random.Random(0).sample(range(len(table)), 256))
    rows = table.take(indices).to_pylist()
    subjects = [row["subject"] for row in rows]
    lines = ["256 747 362 425 356 422"]
    for index, row in zip(indices, rows, strict=True):
        subject = row["subject"].replace("_", " ")
        header = f"The following are multiple choice questions (with answers) about {subject}."
        options = [f"{k}. {v}" for k, v in zip("ABCD", row["choices"], strict=True)]
        text = "\n".join([header, "", row["question"], *options, "Answer:"])
        tokens = tok.encode(text, add_special_tokens=False).ids
        lines.append(" ".join(map(str, [index, len(tokens), *tokens])))
        history.append(dict(category="mmlu256", id=f"mmlu-{index}", origin=f"cais/mmlu/all/test/{index}",
                            question=row["question"], text=text, tokens=tokens))
    inputs_sha = hashlib.sha256(("\n".join(lines)+"\n").encode()).hexdigest()
    for suffix in ("", "-FisherPilot", "-JointPilot"):
        name = f"qwen3-mmlu-256{suffix}"
        check(root / "build" / name / "inputs.txt", inputs_sha)
        validate_mmlu(report(name), indices, data_sha, inputs_sha, subjects)


def _record_stream(history, category, name, tokens, count, **metadata):
    if len(tokens) < 256*count:
        raise ValueError(f"Truncated input: {name}")
    history.append(dict(category=category, id=name, tokens=tokens, **metadata))
    for i in range(count):
        history.append(dict(category=category, id=f"{name}-chunk-{i}",
                            tokens=tokens[i*256:(i+1)*256]))


def _historical_readme(raw):
    expected = "d0e184a8b4a08bf7aa6f2fea7336aea75e71ac1d27cebe89d409b9e2f68d1d21"
    restored = raw if b"\r" in raw else raw.replace(b"\n", b"\r\n")
    if hashlib.sha256(restored).hexdigest() != expected:
        raise ValueError("Historical README mismatch")
    return restored


def build_history(root=Path(".")):
    root = Path(root)
    history, files = [], {}

    def check(path, expected=None):
        value = checked_digest(path, expected)
        files[path.relative_to(root).as_posix()] = value
        return value

    def report(name):
        path = root / "results/trellis-amd" / (name+".json")
        check(path)
        return json.loads(path.read_bytes())

    build = root / "build"
    tokenizer = build / "Qwen3-8B/tokenizer.json"
    revision = check(tokenizer, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4")
    tok = Tokenizer.from_file(str(tokenizer))
    _mmlu(root, tok, history, check, report)
    tables = {}
    for name in ("general", "math", "docs"):
        path = root / "data/english" / (name+".parquet")
        check(path)
        tables[name] = pq.ParquetFile(path)
    streams, heldout = _english(tables, tok, history)
    scale = report("qwen3-calibration-scale")
    quality = [report(name) for name in ("qwen3-quality", "qwen3-joint-quality",
                                        "qwen3-fisher-control-ppl", "qwen3-optimize-ppl")]
    for mult, suffix, model in ((1, "", "LDLQ"), (3, "-x3", "LDLQ49k"), (6, "-x6", "LDLQ98k")):
        path = build / f"qwen3-calibration{suffix}-ids.npy"
        check(path, scale["calibration"][model]["sha256"])
        ids = np.concatenate([g[:len(g)*mult//6] for g in streams])
        match_tokens(np.load(path, allow_pickle=False), ids, model)
        _record_stream(history, "calibration", model, ids.ravel().tolist(), len(ids))

    for category, path in (("readme", root / "refs/qwen3-ppl/README.md.fixture"), ("windows", build / "qwen3-eval/heldout.txt")):
        raw = path.read_bytes()
        if category == "readme":
            raw = _historical_readme(raw)
        # Pin the original PPL input bytes, independent of checkout line endings.
        actual = hashlib.sha256(raw).hexdigest()
        if actual != scale[path.name.removesuffix(".fixture")]["sha256"]:
            raise ValueError(f"Historical SHA256 mismatch: {path.name}")
        # The frozen evidence digest includes the original path as well as the bytes.
        key = path.name.removesuffix(".fixture") if category == "readme" else path.relative_to(root).as_posix()
        files[key] = actual
        if any(q[path.name.removesuffix(".fixture")]["sha256"] != scale[path.name.removesuffix(".fixture")]["sha256"] for q in quality):
            raise ValueError(f"Different historical PPL input: {path.name}")
        text = raw.decode("utf8")
        tokens = tok.encode(text, add_special_tokens=False).ids
        count = 4 if category == "readme" else 16
        _record_stream(history, category, path.name.removesuffix(".fixture"), tokens, count, text=text)
        if category == "windows" and text != heldout:
            raise ValueError("Different evaluation selection")
        # The Python validation script uses universal newlines, llama.cpp reads bytes.
        if "\r" in text:
            lf = text.replace("\r\n", "\n")
            _record_stream(history, category, path.name.removesuffix(".fixture")+"-lf",
                           tok.encode(lf, add_special_tokens=False).ids, count, text=lf)
    dev = np.array(tok.encode(heldout, add_special_tokens=False).ids[:4096]).reshape(16, 256)
    joint_sha = report("qwen3-joint-quality")["ids_sha256"]
    pilots = report("qwen3-optimize-pilot")
    for name in ("KLpilot", "SeqPilot", "FisherPilot", "JointPilot"):
        if pilots[name]["run"]["ids_sha256"] != joint_sha:
            raise ValueError(f"Pilot inputs changed: {name}")
    for folder, sizes, category in (("qwen3-sum", (24, 12, 12), "parent"),
                                    ("qwen3-null", (8, 4, 4), "pilot")):
        path = build / folder / "ids.npy"
        check(path, joint_sha if category == "parent" else None)
        rng = np.random.default_rng(42)
        train = [g[rng.choice(len(g), n, replace=False)] for g, n in zip(streams, sizes)]
        batch = np.concatenate([*train, dev])
        match_tokens(np.load(path, allow_pickle=False), batch, folder)
        for i, ids in enumerate(batch):
            history.append(dict(category=category, id=f"{folder}-{i}", tokens=ids.tolist()))
            if category == "parent":
                history.append(dict(category="pilot", id=f"optimize-{i}", tokens=ids.tolist()))
    prompt = report("qwen3-decode")["prompt"]
    if prompt != "Los tres primeros números primos son":
        raise ValueError("Different decode prompt")
    history.append(dict(category="capability", id="decode", text=prompt,
                        tokens=tok.encode(prompt, add_special_tokens=False).ids))
    reports = {}
    for category in sorted({row["category"] for row in history}):
        rows = [r for r in history if r["category"] == category]
        reports[category] = dict(category=category, files=files, count=len(rows),
                                 tokens=sum(len(r["tokens"]) for r in rows), rows_sha256=digest(rows))
    return dict(history=history, history_evidence={k: digest(v) for k,v in reports.items()},
                tokenizer_revision=revision, reports=reports)


if __name__ == "__main__":
    import uuid
    result = build_history()
    out = Path("results/runs") / ("v01-history-" + uuid.uuid4().hex)
    out.mkdir(parents=True, exist_ok=False)
    for category, report in result["reports"].items():
        write_once(out / (category + ".json"), report)
        print(category, report["count"], report["tokens"])
    print(out, write_once(out / "index.json", result["history_evidence"]))
