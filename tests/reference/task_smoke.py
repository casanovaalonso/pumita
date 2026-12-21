"""Run original development tasks twice, in opposite orders, on one GGUF at a time."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.data import TOKENIZER
from evaluation.manifest import digest, file_digest, write_once
from evaluation.spanish import spanish_manifest
from evaluation.task_runner import run_tasks
from evaluation.tasks import MAX_NEW_TOKENS, PARSER_VERSION, PILOT_OPTION_IDS, VOCAB_SIZE, render_prompt

if __package__:
    from . import base_package
else:
    import base_package


# Each pair shares a hand-worked integer. The choice key is zero based.
_CASES = (
    ("addition", "What is 9 plus 8?", [17, 18, 16, 1], 0,
     "Mira packs 9 blue pins and 8 red pins. How many pins does she pack?",
     "9 + 8 = 17", 17),
    ("subtraction", "What is 21 minus 13?", [7, 8, 9, 34], 1,
     "A rack holds 21 mugs. Eli removes 13. How many mugs remain?",
     "21 - 13 = 8", 8),
    ("multiplication", "What is the product of 7 and 6?", [13, 36, 42, 48], 2,
     "Six shelves each hold 7 jars. How many jars are there in total?",
     "6 x 7 = 42", 42),
    ("division", "What is 72 divided by 8?", [8, 10, 64, 9], 3,
     "Nora divides 72 beads equally among 8 bags. How many beads go in each bag?",
     "72 / 8 = 9", 9),
    ("signed_change", "Starting at 4, move 7 units left on the number line. Where do you land?",
     [3, -3, 11, -11], 1,
     "The temperature is 4 degrees Celsius. It drops 7 degrees. What is the new temperature in Celsius?",
     "4 - 7 = -3", -3),
    ("zero", "What is the difference between two equal integers?", [1, -1, 0, 2], 2,
     "A tray holds 18 rolls. All 18 are sold. How many rolls remain?",
     "18 - 18 = 0", 0),
    ("place_value", "Which number is five times 250?", [125, 1500, 1000, 1250], 3,
     "Each of 5 reels holds 250 metres of tape. How many metres of tape are there?",
     "5 x 250 = 1250", 1250),
    ("percentage", "What is 25 percent of 60?", [15, 25, 30, 45], 0,
     "A quarter of 60 labels are gold. How many are gold?",
     "60 / 4 = 15", 15),
    ("two_steps", "What is 4 times 7 minus 5?", [8, 33, 23, 28], 2,
     "Four boxes each contain 7 pens. Jun gives away 5 pens. How many pens are left?",
     "4 x 7 - 5 = 23", 23),
    ("elapsed_time", "How many minutes pass from 09:54 to 10:06 on the same day?", [52, 12, 6, 48], 1,
     "A short concert runs from 2:54 pm until 3:06 pm the same day. How many minutes does it last?",
     "(60 - 54) + 6 = 12", 12),
)


def examples(local_es=False):
    """Keep the manual oracle outside the reader payload."""
    if local_es:
        manifest = spanish_manifest()
        oracle = {row["id"]: dict(category=row["id"].split("-")[1], expected=row["answer"])
                  for row in manifest["rows"]}
        if len(oracle) != 50:
            raise ValueError("expected 50 local diagnostics")
        return manifest, oracle
    rows, oracle = [], {}
    for i, (category, choice, options, key, story, work, value) in enumerate(_CASES, 1):
        pair = f"p{i:02d}"
        if options[key] != value or len(set(options)) != 4:
            raise ValueError("choice key contradicts oracle")
        rows.extend([dict(id=f"{pair}-m", domain="mmlu", subject="elementary_mathematics",
                          question=choice, choices=list(map(str, options)), answer=key),
                     dict(id=f"{pair}-g", domain="gsm8k", question=story, answer=f"#### {value:,}")])
        for row in rows[-2:]:
            oracle[row["id"]] = dict(pair=pair, category=category, work=work, expected=value)
    return dict(split="synthetic", rows=rows), oracle


def _models(build):
    pin = json.loads((ROOT/"docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]
    return {"a0": (build/"Qwen3-8B-FisherPilot.gguf", pin["control_sha256"], 37),
            "bf16": (build/"Qwen3-8B-BF16.gguf", pin["bf16_sha256"], 34)}


def _verify(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"altered run artifact: {path.name}")


def _read(path, manifest, config):
    directory = path.parent
    summary = json.loads((directory/"summary.json").read_bytes())
    for name, field in (("runtime.json", "runtime"), ("records.jsonl", "records"),
                        ("output.bin", "output"), ("reader.log", "log")):
        _verify(directory/name, summary[field+"_sha256"])
    runtime = json.loads((directory/"runtime.json").read_bytes())
    _verify(directory/"input.bin", runtime["input_sha256"])
    for key in ("manifest_sha256", "model_sha256", "layers"):
        if runtime[key] != config[key]:
            raise ValueError(f"runtime mismatch: {key}")
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [r["id"] for r in records] != [q["id"] for q in manifest["rows"]]:
        raise ValueError("incomplete or misordered observations")
    return records, runtime, summary


def _diff(a, b, fields):
    return sorted(k for k in fields if k not in a or k not in b or digest(a[k]) != digest(b[k]))


def _counts(records):
    totals = {}
    for domain in {r["domain"] for r in records}:
        rows = [r for r in records if r["domain"] == domain]
        counts = {s: sum(r["status"] == s for r in rows) for s in
                  ("correct", "incorrect", "invalid", "truncated")}
        if sum(counts.values()) != len(rows):
            raise ValueError("unscored observation")
        totals[domain] = dict(counts, count=len(rows), accuracy=counts["correct"]/len(rows))
    return totals


def _tokenizer(build):
    from tokenizers import Tokenizer
    raw = (build/"Qwen3-8B/tokenizer.json").read_bytes()
    if sha256(raw).hexdigest() != TOKENIZER:
        raise ValueError("unapproved tokenizer")
    return Tokenizer.from_str(raw.decode("utf-8"))


def _reference_answer(ids, tokenizer, domain):
    """Decode independently. Never drop unassigned IDs or tolerate a second marker."""
    if not ids or any(tokenizer.id_to_token(t) is None for t in ids):
        return None
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if domain == "local_es":
        return text.strip() or None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or any(line.lstrip().startswith("####") for line in lines[:-1]):
        return None
    final = lines[-1]
    if not re.fullmatch(r"#### -?(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)", final):
        return None
    return int(final[5:].replace(",", ""))


def _check_answer(row, record, oracle, eos, tokenizer):
    """Derive the prediction directly from the raw option scores or generated IDs."""
    if row["domain"] == "mmlu":
        logits = record["option_logits"]
        if len(logits) != 4 or any(type(v) is not float or not math.isfinite(v) for v in logits):
            return ["option_logits"]
        index = max(range(4), key=logits.__getitem__)
        expected = dict(prediction=index, stop_reason="choices", token_count=0)
        value = int(row["choices"][index])
    else:
        ids = record["generated_ids"]
        if (not 1 <= len(ids) <= MAX_NEW_TOKENS or eos in ids[:-1]
                or any(type(t) is not int or not 0 <= t < VOCAB_SIZE for t in ids)
                or (ids[-1] != eos and len(ids) != MAX_NEW_TOKENS)):
            return ["generated_ids"]
        stopped = ids[-1] == eos
        expected = dict(token_count=len(ids), stop_reason="eos" if stopped else "length")
        value = _reference_answer(ids[:-1], tokenizer, row["domain"]) if stopped else None
        if value is None:
            expected.update(status="invalid" if stopped else "truncated", prediction=None)
            return _diff(expected, record, expected)
        expected["prediction"] = value
    expected["status"] = "correct" if value == oracle["expected"] else "incorrect"
    return _diff(expected, record, expected)


def _compare(report, arm, left, right, *, across=False):
    common = {"id", "domain", "parser_version", "template_sha256", "tokens_sha256",
              "prompt_sha256", "prompt_count"}
    for key, a in left.items():
        b = right[key]
        fields = (set(a) | set(b)) - {"manifest_sha256"}
        changes = _diff(a, b, common if across else fields)
        if changes:
            report["discrepancies"].append(dict(comparison=arm, id=key, fields=changes))
        if across:
            changes = _diff(a, b, fields - common - {"model_sha256"})
            if changes:
                report["model_differences"].append(dict(comparison=arm, id=key, fields=changes))


def _wire_record(index, row, ids, record):
    """Reconstruct the native ABI independently of the task runner's parser."""
    kind = int(row["domain"] != "mmlu")
    reason = {"choices": 0, "eos": 1, "length": 2}[record["stop_reason"]]
    header = struct.pack("<5i", index, kind, -1, reason, record["token_count"])
    echo = struct.pack(f"<{len(ids)}i", *ids)
    if kind:
        generated = record["generated_ids"]
        return header + echo + struct.pack(f"<{len(generated)}i", *generated)
    return header + echo + struct.pack("<4f", *record["option_logits"])


def run(out, models, *, local_es=False, build=ROOT/"build", gpu="auto",
        package=None, report_sha256=None):
    if "base" in models:
        if tuple(models) != ("base",) or local_es or package is None or report_sha256 is None:
            raise ValueError("base requires a standalone synthetic run with --package and --report-sha256")
        with base_package.open_package(Path(package), report_sha256) as (model, source):
            audit = dict(arm="base", report_sha256=report_sha256, report=source, layers=37)
            presets = {"base": (model, source["model_sha256"], 37)}
            selector = "uuid:" + source["gpu_uuid"] if gpu == "auto" else gpu
            return _execute(out, models, presets, False, build, selector, audit)
    if package is not None or report_sha256 is not None:
        raise ValueError("package options are exclusive to --models base")
    presets = _models(build)
    if not models or len(set(models)) != len(models) or not set(models) <= presets.keys():
        raise ValueError("expected distinct model names")
    return _execute(out, models, presets, local_es, build, gpu, None)


def _execute(out, models, presets, local_es, build, gpu, audit):
    forward, oracle = examples(local_es)
    reverse = dict(forward, rows=forward["rows"][::-1])
    tokenizer = _tokenizer(build)
    options = [tokenizer.encode(" " + c, add_special_tokens=False).ids for c in "ABCD"]
    if options != [[t] for t in PILOT_OPTION_IDS]:
        raise ValueError("option labels do not match the pinned tokenizer")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(suite="local_es" if local_es else "synthetic", runs={}, discrepancies=[],
                  model_differences=[], oracle_sha256=write_once(out/"oracle.json", oracle))
    if audit is not None:
        report["package_sha256"] = write_once(out/"package.json", audit)
    manifests = {"forward": forward, "reverse": reverse}
    hashes = {k: write_once(out/f"{k}.json", v) for k, v in manifests.items()}
    baseline = None
    for arm in models:
        model, pin, layers = presets[arm]
        observations = {}
        for order, manifest in manifests.items():
            name = f"{arm}-{order}"
            config = dict(out=out/name, build=build, gpu=gpu, layers=layers,
                          manifest_sha256=hashes[order], model_sha256=pin)
            path = run_tasks(model, manifest, config)
            records, runtime, summary = _read(path, manifest, config)
            if runtime["files"].get("tokenizer") != TOKENIZER:
                report["discrepancies"].append(dict(comparison=name, fields=["tokenizer"]))
            if runtime["option_ids"] != list(PILOT_OPTION_IDS):
                report["discrepancies"].append(dict(comparison=name, fields=["option_ids"]))
            # Keep the original runtime.json intact. Only available memory varies by run.
            runtime["details"]["adapter"]["vulkan"].pop("budget_bytes", None)
            observations[order] = {r["id"]: r for r in records}
            report["runs"][name] = dict(tasks=summary["tasks"], summary_sha256=digest(summary),
                                        generated_tokens=sum(r["token_count"] for r in records))
            if _counts(records) != summary["tasks"]:
                report["discrepancies"].append(dict(comparison=name, fields=["counts"]))
            wire = bytearray(struct.pack("<4s2i", b"QO01", len(records), runtime["context"]))
            for index, (q, r) in enumerate(zip(manifest["rows"], records, strict=True)):
                text = render_prompt(q)
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                expected = dict(parser_version=PARSER_VERSION, model_sha256=pin, domain=q["domain"],
                                manifest_sha256=hashes[order],
                                prompt_sha256=sha256(text.encode()).hexdigest(),
                                tokens_sha256=digest(ids), prompt_count=len(ids))
                fields = _diff(expected, r, expected)
                fields.extend(_check_answer(q, r, oracle[q["id"]], runtime["eos_id"], tokenizer))
                try:
                    wire.extend(_wire_record(index, q, ids, r))
                except (KeyError, OverflowError, TypeError, struct.error):
                    fields.append("QO01")
                if fields:
                    report["discrepancies"].append(dict(comparison=name, id=q["id"], fields=fields))
            if wire != (path.parent/"output.bin").read_bytes():
                report["discrepancies"].append(dict(comparison=name, fields=["output.bin"]))
            if baseline is None:
                baseline = runtime
            else:
                changed = _diff(baseline, runtime, ("context", "device", "identity", "files",
                                                     "eos_id", "option_ids", "split", "details"))
                if changed:
                    report["discrepancies"].append(dict(comparison=name, fields=changed))
        _compare(report, arm, observations["forward"], observations["reverse"])
        if arm == models[0]:
            reference = observations["forward"]
        else:
            _compare(report, f"{models[0]}-{arm}", reference, observations["forward"], across=True)
    if audit is not None:
        _verify(out/"package.json", report["package_sha256"])
    report["passed"] = not report["discrepancies"]
    write_once(out/"comparison.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("a0", "bf16", "base"), default=["a0"])
    parser.add_argument("--package", type=Path, help="P04 model.gguf and report.json directory for base only")
    parser.add_argument("--report-sha256", help="Trusted external SHA-256 of report.json for base only")
    parser.add_argument("--local-es", action="store_true", help="Run the separate 50-question Spanish suite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=ROOT/"build")
    parser.add_argument("--gpu", default="auto")
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result["runs"], indent=2))
    print("order or input discrepancies", len(result["discrepancies"]))
    raise SystemExit(0 if result["passed"] else 1)
