"""Export an aggregate Qwen4 development checkpoint from saved scores on CPU."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from qwen_caldera_eval import EVAL
from qwen_task_data import EXPANDED_SHA, OUT, ROOT, SMOKE_SHA
from qwen_task_report import compare


def release(inputs, runs, checkpoint):
    if checkpoint not in (178, 712):
        raise ValueError("Expected checkpoint 178 or 712")
    # Only the full comparison requires all three completion receipts.
    interim = checkpoint == 178
    result = compare(inputs, runs, 178 if interim else None)
    if result["scored"] != checkpoint or result["runs"]["stq"]["inputs_sha256"] != EXPANDED_SHA:
        raise ValueError("Expected the expanded development panel")
    models = {}
    for name, pair, side in (("stq", "stq_to_mixed", "reference"),
                             ("h64", "h64_to_mixed", "reference"),
                             ("mixed", "h64_to_mixed", "candidate")):
        tasks = {}
        for task, stats in result["comparisons"][pair].items():
            n, accuracy = stats["count"], stats[side + "_accuracy"]
            tasks[task] = dict(correct=round(n * accuracy), count=n, accuracy=accuracy)

        speed = result["decode_tps"].get(name)
        if not speed or not isfinite(speed) or speed <= 0:
            raise ValueError(f"Missing or invalid timing for {name}")
        folder = runs / name
        timing = (folder / f"generation-{checkpoint}.json").read_bytes()
        probe = json.loads(timing)
        rows = probe["runs"]
        if (probe["prompts_sha256"] != EVAL or len(rows) != 4
                or any(r["prompt"] != 128 or r["generated"] != 64 or r["reused"]
                       or not r["decode_ms"] > 0 for r in rows)
                or speed != 256000 / sum(r["decode_ms"] for r in rows)):
            raise ValueError(f"Inconsistent timing for {name}")
        scores = (folder / "scores.jsonl").read_bytes().splitlines(keepends=True)
        models[name] = dict(model_sha256=result["runs"][name]["model_sha256"],
                            scores_sha256=sha256(b"".join(scores[:checkpoint])).hexdigest(),
                            timing_sha256=sha256(timing).hexdigest(),
                            decode_tps=speed, tasks=tasks)
    return dict(schema=1, panel="development", checkpoint=checkpoint,
                scope="interim_prefix" if interim else "full_including_178",
                scored_inputs_sha256=SMOKE_SHA if interim else EXPANDED_SHA,
                engine_sha256=result["runs"]["stq"]["engine_sha256"],
                timing=dict(prefixes=4, prefix_length=128, generated_per_prefix=64,
                            corpus_sha256=EVAL),
                models=models, comparisons=result["comparisons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=OUT / "expanded/inputs.jsonl")
    parser.add_argument("--runs", type=Path, default=ROOT / "build/qwen4-importance/tasks")
    parser.add_argument("--checkpoint", type=int, required=True, choices=(178, 712))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = release(args.inputs, args.runs, args.checkpoint)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode())
    else:
        print(text)
