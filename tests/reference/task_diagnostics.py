"""Read-only CPU audit of a completed local_es smoke directory. Publish aggregates only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import task_smoke as smoke
from evaluation import task_runner
from evaluation.manifest import digest, write_once


ORDERS = ("forward", "reverse")


def _aggregate(records):
    rows = list(records)
    return dict(smoke._counts(rows)["local_es"],
                eos=sum(r["stop_reason"] == "eos" for r in rows),
                generated_tokens=sum(r["token_count"] for r in rows))


def _differences(left, right, labels):
    pairs = [(r, right[k]) for k, r in left.items()]
    return dict(count=len(pairs),
                different=sum(a["generated_ids"] != b["generated_ids"] for a, b in pairs),
                prediction_changed=sum(a["prediction"] != b["prediction"] for a, b in pairs),
                status_changed=sum(a["status"] != b["status"] for a, b in pairs),
                stop_changed=sum(a["stop_reason"] != b["stop_reason"] for a, b in pairs),
                **{f"{labels[0]}_only_correct": sum(a["status"] == "correct" != b["status"] for a, b in pairs),
                   f"{labels[1]}_only_correct": sum(b["status"] == "correct" != a["status"] for a, b in pairs)})


def _audit_rows(folder, manifest, oracle, runtime, records, tokenizer):
    """Verify QG01 and QO01 against the original prompts and the generated tokens."""
    eos = runtime["eos_id"]
    options = list(smoke.PILOT_OPTION_IDS)
    if (runtime["option_ids"] != options or runtime["split"] != "dev"
            or runtime["files"]["tokenizer"] != smoke.TOKENIZER
            or type(eos) is not int or not 0 <= eos < smoke.VOCAB_SIZE):
        raise ValueError("unexpected reader contract")
    request = bytearray(struct.pack("<4s6i", b"QG01", len(records), eos, *options))
    wire = bytearray(struct.pack("<4s2i", b"QO01", len(records), runtime["context"]))
    longest = 0
    for i, (q, r) in enumerate(zip(manifest["rows"], records, strict=True)):
        prompt = smoke.render_prompt(q)
        text = prompt.encode()
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        longest = max(longest, len(ids))
        expected = dict(domain="local_es", parser_version=smoke.PARSER_VERSION,
                        model_sha256=runtime["model_sha256"], manifest_sha256=runtime["manifest_sha256"],
                        prompt_sha256=sha256(text).hexdigest(), tokens_sha256=digest(ids),
                        prompt_count=len(ids), template_sha256=digest("{question}"))
        if (smoke._diff(expected, r, expected)
                or smoke._check_answer(q, r, oracle[q["id"]], eos, tokenizer)):
            raise ValueError("inconsistent observation")
        request += struct.pack("<3i", 1, len(ids), len(text))
        request += struct.pack(f"<{len(ids)}i", *ids) + text
        wire += smoke._wire_record(i, q, ids, r)
    if (runtime["context"] != ((longest + smoke.MAX_NEW_TOKENS + 255)//256)*256
            or request != (folder/"input.bin").read_bytes()
            or wire != (folder/"output.bin").read_bytes()):
        raise ValueError("binary trace does not match local diagnostics")


def _reference_eos(build, tokenizer):
    lock = json.loads((smoke.ROOT/"experiments/fisher/pilot-window.json").read_bytes())
    raw = (build/"Qwen3-8B/config.json").read_bytes()
    if sha256(raw).hexdigest() != lock["source_sha256"]["config.json"]:
        raise ValueError("unapproved HF configuration")
    eos = json.loads(raw)["eos_token_id"]
    if type(eos) is not int or not 0 <= eos < smoke.VOCAB_SIZE:
        raise ValueError("invalid pinned EOS")
    token = tokenizer.id_to_token(eos)
    if not token or tokenizer.token_to_id(token) != eos:
        raise ValueError("EOS absent from pinned tokenizer")
    return eos


def summarize(run, *, comparison_sha256, models, build=smoke.ROOT/"build"):
    raw = (run/"comparison.json").read_bytes()
    fingerprint = sha256(raw).hexdigest()
    if comparison_sha256 != fingerprint:
        raise ValueError("unexpected comparison digest")
    comparison = json.loads(raw)
    if comparison["suite"] != "local_es":
        raise ValueError("expected local_es suite only")
    presets = smoke._models(build)
    arms = tuple(models)
    if (not arms or len(set(arms)) != len(arms) or not set(arms) <= presets.keys()
            or set(comparison["runs"]) != {f"{a}-{o}" for a in arms for o in ORDERS}):
        raise ValueError("expected both orders for every model")
    manifest, oracle = smoke.examples(True)
    manifests = dict(forward=manifest, reverse=dict(manifest, rows=manifest["rows"][::-1]))
    smoke._verify(run/"oracle.json", digest(oracle))
    if comparison["oracle_sha256"] != digest(oracle):
        raise ValueError("oracle mismatch")
    for order, source in manifests.items():
        smoke._verify(run/f"{order}.json", digest(source))
    tokenizer = smoke._tokenizer(build)
    eos = _reference_eos(build, tokenizer)
    audit = dict(discrepancies=[], model_differences=[])
    metrics, observations, orders, differences = {}, {}, {}, {}
    baseline = None
    for arm in arms:
        _, model_sha, layers = presets[arm]
        observations[arm] = {}
        for order, source in manifests.items():
            name = f"{arm}-{order}"
            folder = run/name
            config = dict(model_sha256=model_sha, layers=layers, manifest_sha256=digest(source))
            expected = comparison["runs"][name]
            smoke._verify(folder/"summary.json", expected["summary_sha256"])
            records, runtime, summary = smoke._read(folder/"records.jsonl", source, config)
            if runtime["eos_id"] != eos:
                raise ValueError("runtime EOS differs from pinned tokenizer and configuration")
            backend = SimpleNamespace(device=runtime["device"], identity=runtime["identity"], eos=eos)
            log = (folder/"reader.log").read_text(encoding="utf-8", errors="replace")
            task_runner._trace(log, backend, layers, runtime["context"])
            if "device lost" in log.lower() or "vk_error_device_lost" in log.lower():
                raise ValueError("reader lost device")
            _audit_rows(folder, source, oracle, runtime, records, tokenizer)
            runtime["details"]["adapter"]["vulkan"].pop("budget_bytes", None)
            if baseline is None:
                baseline = runtime
            elif smoke._diff(baseline, runtime, ("context", "device", "identity", "files",
                                                "eos_id", "option_ids", "split", "details")):
                raise ValueError("execution configuration changed")
            counts = _aggregate(records)
            actual = dict(tasks=smoke._counts(records), generated_tokens=counts["generated_tokens"],
                          summary_sha256=digest(summary))
            if digest(expected) != digest(actual) or digest(summary["tasks"]) != digest(actual["tasks"]):
                raise ValueError("summary mismatch")
            groups = {g: _aggregate(r for r in records if oracle[r["id"]]["category"] == g)
                      for g in ("fmt", "extract", "calc")}
            metrics[name] = dict(all=counts, groups=groups, model_sha256=model_sha,
                                 manifest_sha256=digest(source), summary_sha256=digest(summary),
                                 records_sha256=summary["records_sha256"], runtime_sha256=summary["runtime_sha256"],
                                 input_sha256=runtime["input_sha256"], output_sha256=summary["output_sha256"])
            observations[arm][order] = {r["id"]: r for r in records}
        pair = observations[arm]["forward"], observations[arm]["reverse"]
        smoke._compare(audit, arm, *pair)
        orders[arm] = _differences(*pair, ORDERS)
    if len(arms) == 2:
        for order in ORDERS:
            differences[order] = _differences(observations["a0"][order], observations["bf16"][order],
                                               ("a0", "bf16"))
        # Canonical JSON sorts keys. Recover the producer's arm order from the comparison label.
        label = "a0-bf16"
        if comparison["model_differences"]:
            label = comparison["model_differences"][0]["comparison"]
            if label not in ("a0-bf16", "bf16-a0"):
                raise ValueError("invalid arm comparison")
        a, b = label.split("-")
        smoke._compare(audit, label, observations[a]["forward"], observations[b]["forward"], across=True)
    for key in audit:
        if sorted(map(digest, audit[key])) != sorted(map(digest, comparison[key])):
            raise ValueError("discrepancies differ from observations")
    if comparison["passed"] is not (not audit["discrepancies"]):
        raise ValueError("repeatability flag mismatch")
    return dict(suite="local_es", comparison_sha256=fingerprint, oracle_sha256=digest(oracle),
                tokenizer_sha256=smoke.TOKENIZER, parser_version=smoke.PARSER_VERSION,
                repeatable=comparison["passed"], runs=metrics, order_differences=orders,
                model_differences=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=smoke.ROOT/"build")
    parser.add_argument("--comparison-sha256", required=True, help="Trusted external SHA-256 of comparison.json")
    parser.add_argument("--models", nargs="+", choices=("a0", "bf16"), required=True)
    args = parser.parse_args()
    result = summarize(args.run, build=args.build, comparison_sha256=args.comparison_sha256, models=args.models)
    print(write_once(args.out, result))
    raise SystemExit(0 if result["repeatable"] else 1)
